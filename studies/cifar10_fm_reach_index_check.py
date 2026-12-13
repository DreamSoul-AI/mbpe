from collections import Counter
from hashlib import sha256
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch
import json
import sys

import numpy as np
import psutil
import torch

from cifar10_bpe_fit_exposure import encode, table
from cifar10_fm_endpoint_conditional import decode
from cifar10_fm_reach_index import ReachIndex
from cifar10_fm_sample_shards import generate, pilot, read, sha, store_atomic
from rust_bpe_bytes import decode_rows


ROOT = Path("tmp/2026-12-04-cifar-rust-reach")
ARCHIVE = ROOT.parent / "2026-12-04-cifar-endpoint-conditional" / "run"
PREVIOUS = ROOT.parent / "2026-12-04-cifar-end2end-cost"
VOCAB = ROOT.parent / "2026-12-02-cifar-bpe-fit80" / "verified" / "fit80-bpe.json"
LIBRARY = ROOT / "reach_index.dll"
SEEDS = (291203, 291204, 291205)
OFFSETS = (0, 1, 3, 5)


def elapsed(fn):
    t0 = perf_counter()
    result = fn()
    return result, perf_counter() - t0


def digest(value):
    return sha256(value.tobytes()).hexdigest()


def measure(old, new, rounds):
    times = {"reference": [], "rust_index": []}
    outputs = {}
    for i in range(rounds):
        pair = [("reference", old), ("rust_index", new)]
        if i % 2:
            pair.reverse()
        for name, work in pair:
            outputs[name], wall = elapsed(work)
            times[name].append(wall)
    return outputs, times


def check_small():
    widths = np.array([3, 1, 3, 1])
    target = 5
    index = ReachIndex(LIBRARY, widths, (1, 2, 3, 4, 5), target)
    with patch.object(pilot, "SIZE", target):
        reach = pilot.reachability(widths, 5)
        for size in range(1, 6):
            for extra in range(min(target - size + 1, index.masks.shape[1])):
                remaining = size + extra - widths
                allowed = np.flatnonzero(
                    (remaining >= 0) & (remaining <= target) &
                    reach[size-1, remaining.clip(0, target)]
                )
                np.testing.assert_array_equal(allowed, index.allowed[index.masks[size-1, extra]])

    class FakeUniform:
        def __init__(self, *values):
            self.values = iter(values)
            self.draws = 0

        def random(self):
            self.draws += 1
            return next(self.values)

    index = ReachIndex(LIBRARY, np.ones(3, dtype=int), (1,), 1)
    r = FakeUniform(.5)
    # Underflow in earlier terms and a draw exactly on the positive CDF boundary.
    np.testing.assert_array_equal(index.sample(np.array([[-1000, 0, 0]]), r), [2])
    assert r.draws == 1
    np.testing.assert_array_equal(index.sample(np.array([[-1000, 0, 0]]), FakeUniform(0.)), [1])
    index = ReachIndex(LIBRARY, np.array([1, 3]), (2,), 5)
    r = FakeUniform()
    try:
        index.sample(np.zeros((2, 2)), r)
    except ValueError as exc:
        assert "No feasible token at 0, 5 bytes left" == str(exc) and r.draws == 0
    else:
        raise AssertionError("Infeasible token sequence accepted")


def archived_panel():
    cases = []
    source = read(ARCHIVE / "report.json")["results"]
    for seed in SEEDS:
        for sample in (0, 1):
            name = f"{seed}-bpe80-{sample}"
            directory = ARCHIVE / name
            bound = read(directory / "receipt.json")
            assert bound == source[name] and bound["identity_replayed_exactly"]
            assert bound["identity"]["vocab_sha256"] == sha(VOCAB)
            assert sha(directory / "logits.npy") == bound["logits_sha256"]
            assert sha(directory / "paired.npz") == bound["paired_sha256"]
            center = np.load(directory / "logits.npy", allow_pickle=False)
            assert center.shape == tuple(bound["shape"]) and center.dtype == np.float32
            with np.load(directory / "paired.npz", allow_pickle=False) as data:
                ids = data["original_ids"]
            cases.append((name, bound, center, ids))
    return cases


def check_decoded(loaded, ids):
    tokenizer, words, shared_to_native, _ = loaded
    raw = pilot.pixel_rows(words, ids)
    native = decode_rows(tokenizer, [shared_to_native[ids]], pilot.SIZE, 256)[0]
    np.testing.assert_array_equal(raw, native)
    canonical = encode(loaded, native[None])[0]
    np.testing.assert_array_equal(pilot.pixel_rows(words, canonical), raw)
    return decode(words, ids), canonical


def compare(scores, seed, widths, reach, index, rounds):
    def reference():
        return pilot.feasible_sample(scores, widths, reach, seed)

    def candidate():
        r = np.random.default_rng(seed)
        ids = index.sample(scores, r)
        return ids, r.bit_generator.state

    result, clock = measure(reference, candidate, rounds)
    new, state = result["rust_index"]
    np.testing.assert_array_equal(result["reference"], new)
    expected = np.random.default_rng(seed)
    expected.random(len(scores))
    assert expected.bit_generator.state == state
    return new, clock


def stats(clock):
    return {key: [min(rows), median(rows), max(rows)] for key, rows in clock.items()}


def whole_path(words, widths, index):
    prepared = PREVIOUS / "prepared" / "manifest.json"
    frozen = read(prepared)
    assert frozen["vocab_sha256"] == sha(VOCAB) and not frozen["formal_reference_and_outputs_read"]
    slot = frozen["slots"]["bpe80-38"]
    checkpoint = Path(slot["path"])
    assert sha(checkpoint) == slot["sha256"]
    assert sha(checkpoint.parent / "protocol.json") == slot["protocol_sha256"]
    packet = torch.load(checkpoint, map_location="cpu", weights_only=True)
    network = pilot.Endpoint(len(words))
    network.load_state_dict(packet["state"]["model"], strict=True)
    model = network.eval()
    calls = 0

    def count_forward(_module, _inputs, output):
        nonlocal calls
        calls += 1
        assert output.stride(2) == 1 and output.stride(1) == output.shape[2]

    counter = model.register_forward_hook(count_forward)
    items = frozen["pairs"][:2]
    reach = pilot.reachability(widths, max(i["bpe_length"] for i in items))
    old = {"reach": reach}
    new = {"reach": None, "endpoint": index.endpoint(words, decode)}
    outputs, traces = {}, []
    for round_index in range(4):
        order = [("reference", old), ("rust_index", new)]
        if round_index % 2:
            order.reverse()
        for item in items:
            name = item["identity"]
            for arm, kw in order:
                timings = {}
                answer, duration = elapsed(lambda: generate(model, words, identities=[item], timings=timings, **kw)[0])
                row, ids, free, rgb = answer
                assert row["failure"] is None
                assert digest(rgb) == frozen["expected_cpu_pixels"]["bpe80-38"][name]
                traces.append({"identity": name, "arm": arm, "round": round_index,
                    "wall_s": duration, **timings})
                if name in outputs:
                    for actual, wanted in zip(answer[1:], outputs[name][1:]):
                        np.testing.assert_array_equal(actual, wanted)
                else:
                    outputs[name] = answer
                if round_index == 0:
                    store_atomic(ROOT / f"{name}-{arm}.npz", item, answer)
    counter.remove()
    return traces, {"manifest_sha256": sha(prepared), "checkpoint_sha256": sha(checkpoint),
                    "actual_flow_step_calls": calls}


def main():
    process = psutil.Process()
    process.nice(psutil.IDLE_PRIORITY_CLASS)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    check_small()
    cases = archived_panel()
    loaded = table(VOCAB)
    words = loaded[1]
    widths = np.array([len(word) for word in words])
    standard_sizes = tuple(len(scores) for _, _, scores, _ in cases)
    live = read(PREVIOUS / "prepared" / "manifest.json")["pairs"][:2]
    sizes = standard_sizes + tuple(x["bpe_length"] for x in live)
    builds = []
    for _ in range(5):
        index, setup = elapsed(lambda: ReachIndex(LIBRARY, widths, sizes, pilot.SIZE))
        builds.append(setup)
    reach, reach_setup = elapsed(lambda: pilot.reachability(widths, max(sizes)))
    with np.load(VOCAB.parent / "streams.npz", allow_pickle=False) as streams:
        service_sizes = tuple(map(int, np.unique(streams["fit80_lengths"])))
    service_index, service_setup = elapsed(lambda: ReachIndex(LIBRARY, widths, service_sizes, pilot.SIZE))
    service = {"count_of_observed_lengths": len(service_sizes),
        "length_range": [min(service_sizes), max(service_sizes)],
        "build_s": service_setup, "arrays_bytes": service_index.allocation_bytes,
        "dense_reference_bytes": (max(service_sizes) + 1) * (pilot.SIZE + 1)}
    del service_index
    rows, trend = [], {"reference": [], "rust_index": []}
    for name, bound, scores, old_ids in cases:
        # Normal Conv1d transpose is strided. Copy once outside the timer to model that input.
        scores, copy_time = elapsed(lambda: np.asfortranarray(scores))
        assert scores.flags.f_contiguous
        for offset in OFFSETS:
            seed = bound["identity"]["constraint_seed"] + offset
            ids, clock = compare(scores, seed, widths, reach, index, 4)
            if offset == 0:
                np.testing.assert_array_equal(ids, old_ids)
            rgb, canonical = check_decoded(loaded, ids)
            for arm, vals in clock.items():
                trend[arm].extend(vals)
            rows.append({"identity": name, "seed": seed, "slots": len(scores), "logits_sha256": bound["logits_sha256"],
                         "fortran_copy_setup_s": copy_time, "input_strides": scores.strides,
                         "ids_sha256": digest(ids), "rgb_sha256": digest(rgb), "canonical_sha256": digest(canonical),
                "canonical_slots": len(canonical), "fixture_strided_copy_s": copy_time, "clock": clock})
    base = cases[0][2]
    pressure = []
    for size in (1536, 3072):
        logits = np.asfortranarray(np.resize(base, (size, base.shape[1])))
        stress = ReachIndex(LIBRARY, widths, (size,), pilot.SIZE)
        reach, setup = elapsed(lambda: pilot.reachability(widths, size))
        ids, clock = compare(logits, 291203, widths, reach, stress, 4)
        check_decoded(loaded, ids)
        pressure.append({"slots": size, "extra_bytes": pilot.SIZE - size, "clock": clock,
                         "reference_reach_bytes": reach.nbytes, "reference_build_s": setup,
                         "index_bytes": stress.allocation_bytes})
    endpoints, endpoint_inputs = whole_path(words, widths, index)
    report = {"build_s": builds, "reference_reach_setup_s": reach_setup,
        "width_counts": dict(sorted(Counter(map(int, widths)).items())), "archived": rows, "paired_clock": stats(trend),
        "index_arrays_bytes": index.allocation_bytes,
        "index_views_python_bytes": sum(map(sys.getsizeof, index.allowed)) + sys.getsizeof(index.allowed),
        "reference_reach_bytes": (max(sizes) + 1) * (pilot.SIZE + 1),
        "pressure": pressure, "fit_length_service": service,
        "endpoints": endpoints, "endpoint_inputs": endpoint_inputs,
        "source_sha256": sha(Path(__file__)), "library_sha256": sha(LIBRARY), "words_sha256": sha(VOCAB),
        "final_process_peak_working_set": process.memory_info().peak_wset,
        "explicit_logits_copy_in_candidate": False, "formal_reference_or_unseen_output_read": False}
    (ROOT / "bench.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    print(json.dumps({key: report[key] for key in ("build_s", "paired_clock", "index_arrays_bytes",
        "reference_reach_bytes", "pressure", "endpoint_inputs")}), flush=True)


if __name__ == "__main__":
    main()
