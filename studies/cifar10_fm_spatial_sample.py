"""Verify six-byte endpoint constraints with the existing CPU flow and Rust index."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import psutil
import torch

from cifar10_bpe_fit_exposure import table
from cifar10_fm_reach_index import ReachIndex
from cifar10_fm_sample_shards import generate, load, pilot, read, sha, store_atomic
from cifar10_lossless_vq_bpe import scan
from rust_bpe_bytes import decode_rows


SOURCE = Path("tmp/2026-12-04-cifar-spatial512/run")
LIBRARY = Path("tmp/2026-12-04-cifar-rust-reach/reach_index.dll")
PLAN = Path("docs/计划 Plan/研究专题 Research Topics/CIFAR-10 生成 Scaling Law.md")
SEGMENT, TARGET, CLASSES = 6, 3072, 768
WEIGHT_SEED, FLOW_SEED = 419200601, 419200610
FIT_ORDER = (0, 26, 53, 79)


class ProjectionError(ValueError):
    def __init__(self, reason, slot, remaining):
        super().__init__(f"{reason} at slot {slot}, {remaining} bytes left")
        self.reason, self.slot, self.remaining = reason, slot, remaining


class SegmentSupport:
    """Reuse Rust candidate ID groups with a compact mask for segment feasibility."""

    def __init__(self, index, span=SEGMENT):
        if span < 1 or index.target % span or index.minimum != 1:
            raise ValueError("Expected whole segments and one-byte support")
        lengths = [int(shift) + 1 for shift in np.unique(index.shifts)]
        if max(lengths) > span:
            raise ValueError("A vocabulary width exceeds the shared segment")
        reachable = [{0}]
        for room in range(1, span + 1):
            counts = {1 + n for width in lengths if width <= room for n in reachable[room - width]}
            if counts != set(range(min(counts), room + 1)):
                raise ValueError("Need a continuous suffix count range for the segment")
            reachable.append(counts)
        lower = np.array([min(count) for count in reachable], dtype=np.uint8)
        requirements = {
            (room, group): 1 + int(lower[room - width]) - int(lower[room])
            for room in range(1, span + 1) for group, width in enumerate(lengths) if width <= room
        }
        margin_limit = max(requirements.values())
        masks = np.zeros((span, max(lengths), margin_limit + 1), dtype=np.uint8)
        for (room, group), margin in requirements.items():
            masks[room - 1, lengths[group] - 1:, margin:] |= 1 << group
        self.span, self.lower, self.masks = span, lower, masks

    def mask(self, slots, remaining):
        slack = remaining - slots
        if slots < 1 or remaining < 1 or slack < 0:
            return 0
        room = (remaining - 1) % self.span + 1
        full_segments = (remaining - room) // self.span
        minimum = full_segments * int(self.lower[self.span]) + int(self.lower[room])
        margin = slots - minimum
        if margin < 0:
            return 0
        _, byte_bins, slot_bins = self.masks.shape
        return self.masks[room - 1, min(slack, byte_bins - 1), min(margin, slot_bins - 1)]


def total_mask(index, slots, remaining):
    extra = remaining - slots * index.minimum
    if not 0 <= extra < index.masks.shape[1]:
        return 0
    return index.masks[slots - 1, extra]


def project(logits, index, rng, segment=None):
    if logits.ndim != 2 or logits.dtype.kind != "f":
        raise ValueError("Endpoint expects a floating-point class matrix")
    size, classes = logits.shape
    if classes != len(index.shifts) or not 0 < size <= len(index.masks):
        raise ValueError("Logits outside the indexed shape")
    output = np.empty(size, dtype=np.int64)
    remaining = index.target
    for i, scores in enumerate(logits):
        slots = size - i
        mask = total_mask(index, slots, remaining) if segment is None else segment.mask(slots, remaining)
        allowed = index.allowed[mask]
        if not allowed.size:
            raise ProjectionError("unreachable", i, remaining)
        log_weights = scores[allowed].astype(np.float64)
        peak = log_weights.max()
        if peak == -np.inf:
            raise ProjectionError("zero_mass", i, remaining)
        if not np.isfinite(peak):
            raise ProjectionError("nonfinite_logits", i, remaining)
        cdf = np.exp(log_weights - peak).cumsum()
        token = allowed[cdf.searchsorted(rng.random() * cdf[-1], side="right")]
        output[i] = token
        remaining -= int(index.shifts[token]) + index.minimum
    if remaining:
        raise AssertionError("Projection accepted a nonempty byte budget")
    return output


def geometry(ids, widths, span=SEGMENT):
    ends = np.cumsum(widths[ids])
    starts = ends - widths[ids]
    crossed = (ends - 1) // span != starts // span
    cuts = np.flatnonzero(ends % span == 0) + 1
    return int(np.count_nonzero(crossed)), cuts


def cases():
    class CountingRandom:
        def __init__(self):
            self.draws = 0

        def random(self):
            self.draws += 1
            return .5

    widths = np.array([1, 2, 3, 4, 6])
    length = ReachIndex(LIBRARY, widths, (1, 3), 12)
    segmented = SegmentSupport(length)
    logits = np.zeros((3, 5), dtype=np.float64)
    logits[:, 3] = 30
    plain = project(logits, length, CountingRandom())
    spatial = project(logits, length, CountingRandom(), segmented)
    assert widths[plain].tolist() == [4, 4, 4] and geometry(plain, widths)[0] == 1
    assert widths[spatial].tolist() == [4, 2, 6] and geometry(spatial, widths)[0] == 0
    logits.fill(-np.inf)
    first_mass = logits.copy()
    first_mass[0, -1] = 0
    invalid = first_mass.copy()
    invalid[1, 2] = np.inf
    outcomes = []
    for scores, reason, slot in ((np.zeros((1, 5)), "unreachable", 0),
                                 (logits, "zero_mass", 0), (first_mass, "zero_mass", 1),
                                 (invalid, "nonfinite_logits", 1)):
        rng = CountingRandom()
        try:
            project(scores, length, rng, segmented)
        except ProjectionError as error:
            assert (error.reason, error.slot, rng.draws) == (reason, slot, slot)
            outcomes.append({"reason": reason, "slot": slot, "random_draws": rng.draws})
        else:
            raise AssertionError("Invalid synthetic path accepted")
    symbol = ReachIndex(LIBRARY, np.ones(2, dtype=int), (7, 12), 12)
    control = np.tile([-1000., 0.], (12, 1))
    one = project(control, symbol, CountingRandom())
    two = project(control, symbol, CountingRandom(), SegmentSupport(symbol))
    np.testing.assert_array_equal(one, two)
    assert np.all(one == 1)
    rng = CountingRandom()
    try:
        project(control[:7], symbol, rng, SegmentSupport(symbol))
    except ProjectionError as error:
        assert (error.reason, error.slot, rng.draws) == ("unreachable", 0, 0)
        outcomes.append({"reason": error.reason, "slot": error.slot, "random_draws": rng.draws,
                         "case": "seven slots cannot cover twelve bytes with only one-byte words"})
    else:
        raise AssertionError("Accepted an endpoint that cannot finish its complete segments")
    return {"synthetic_failures": outcomes, "one_byte_control_slots": len(one),
            "total_only_lengths": widths[plain].tolist(), "segment_lengths": widths[spatial].tolist()}


def decode(book, ids):
    codec, words, native_order, _ = book
    raw = decode_rows(codec, [native_order[ids]], TARGET, 256)[0]
    np.testing.assert_array_equal(raw, pilot.pixel_rows(words, ids))
    rgb = np.ascontiguousarray(pilot.pixels(raw))
    np.testing.assert_array_equal(raw, scan(rgb.transpose(2, 0, 1)[None])[0])
    return rgb


def dropped_mass(scores, ids, index, spatial):
    remaining = TARGET
    mass = []
    for i, token in enumerate(ids):
        slots = len(ids) - i
        old = int(total_mask(index, slots, remaining))
        new = int(spatial.mask(slots, remaining))
        assert new & old == new
        if old != new:
            all_scores = scores[i, index.allowed[old]].astype(np.float64)
            removed_scores = scores[i, index.allowed[old ^ new]].astype(np.float64)
            peak = all_scores.max()
            mass.append(float(np.exp(removed_scores-peak).sum() / np.exp(all_scores-peak).sum()))
        remaining -= int(index.shifts[token]) + 1
    return {"different_slots": len(mass), "slots": len(ids), "mass_mean_all_slots": sum(mass)/len(ids),
            "mass_mean_if_changed": float(np.mean(mass)) if mass else 0., "mass_max": max(mass, default=0.)}


def write(path, data):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)


def run(out):
    out.mkdir(parents=True, exist_ok=False)
    for folder in ("logits", "length", "segment", "cuts"):
        (out / folder).mkdir()
    lock, before = read(SOURCE / "fit-lock.json"), read(SOURCE / "report.json")
    vocab = SOURCE / "spatial-512.json"
    assert lock["candidate_sha256"] == sha(vocab) and before["advancement"]
    assert before["streams_sha256"] == sha(SOURCE / "streams.npz")
    assert before["fit_lock_sha256"] == sha(SOURCE / "fit-lock.json")
    with np.load(SOURCE / "streams.npz", allow_pickle=False) as streams:
        lengths = np.sort(streams["spatial_fit_lengths"])
        assert len(lengths) == len(lock["fit"]) == 80
    identities = [{"identity": f"spatial-dev-{i:02d}", "flow_seed": FLOW_SEED + 2*i,
                   "constraint_seed": FLOW_SEED + 2*i+1, "bpe_length": int(lengths[rank])}
                  for i, rank in enumerate(FIT_ORDER)]
    book = table(vocab)
    widths = np.asarray(list(map(len, book[1])))
    assert len(widths) == CLASSES and len(book[3]) == 512 and np.unique(widths).tolist() == [1, 2, 3, 4, 6]
    torch.manual_seed(WEIGHT_SEED)
    model = pilot.Endpoint(CLASSES).cpu().eval()
    weights = out / "test-weights.pt"
    torch.save(model.state_dict(), weights)
    frozen_plan = out / "frozen-plan.md"
    frozen_plan.write_bytes(PLAN.read_bytes())
    protocol = {"identities": identities, "initialization": "untrained seeded Endpoint(768)", "weight_seed": WEIGHT_SEED,
                "test_weights_sha256": sha(weights), "vocab_sha256": sha(vocab), "library_sha256": sha(LIBRARY),
                "source_sha256": sha(Path(__file__)), "plan_sha256": sha(frozen_plan),
                "width_rank_indices": FIT_ORDER, "segment": SEGMENT, "target": TARGET,
                "timed_replay_rounds": 5, "warmup_rounds": 2, "steps": pilot.STEPS,
                "candidate_order": "ascending shared ID", "sampling": "per-slot reachable-mask and float64 CDF",
                "formal_or_sealed_read": False, "raw_source_images_read": False}
    write(out / "protocol.json", protocol)
    small = cases()
    start = perf_counter()
    index = ReachIndex(LIBRARY, widths, tuple(row["bpe_length"] for row in identities), TARGET)
    base_setup = perf_counter() - start
    start = perf_counter()
    spatial = SegmentSupport(index)
    segment_setup = perf_counter() - start
    shapes = []
    handle = model.register_forward_hook(lambda _, args, output: shapes.append(list(output.shape)))
    samples = []
    for item in identities:
        name = item["identity"]
        size = item["bpe_length"]
        pair, timing = {}, {}
        captured = {}
        shapes.clear()

        def endpoint(scores, free, item, timings):
            captured["scores"] = scores
            for arm, mode in (("length", None), ("segment", spatial)):
                rng = np.random.default_rng(item["constraint_seed"])
                tick = perf_counter()
                failure = None
                try:
                    ids = project(scores, index, rng, mode)
                except ProjectionError as error:
                    failure = error.reason
                    ids = np.empty(0, dtype=np.int64)
                constraint = perf_counter() - tick
                cross, cuts = geometry(ids, widths)
                rgb = np.empty(0, dtype=np.uint8)
                tick = perf_counter()
                if failure is None:
                    try:
                        rgb = decode(book, ids)
                    except (ValueError, AssertionError):
                        failure = "pixel_decode"
                decode_s = perf_counter() - tick
                check_s = 0.
                if failure is None and arm == "segment":
                    tick = perf_counter()
                    try:
                        np.testing.assert_array_equal(np.cumsum(widths[ids])[cuts-1],
                                                      np.arange(SEGMENT, TARGET+1, SEGMENT))
                        assert cross == 0
                        codec, _, native_order, _ = book
                        pieces = np.split(native_order[ids], cuts[:-1])
                        restored = decode_rows(codec, pieces, SEGMENT, 256).ravel()
                        np.testing.assert_array_equal(restored, scan(rgb.transpose(2, 0, 1)[None])[0])
                    except (ValueError, AssertionError):
                        failure, rgb = "segment_readback", np.empty(0, dtype=np.uint8)
                    check_s = perf_counter() - tick
                pair[arm] = ({"failure": failure, "free_bytes": int(widths[free].sum()), "crossings": cross,
                              "decoded_bytes": int(widths[ids].sum()), "rng_state": rng.bit_generator.state,
                              "first_projection_s": constraint, "first_decode_s": decode_s,
                              "segment_readback_s": check_s}, ids, free, rgb)
                np.save(out / "cuts" / f"{name}-{arm}.npy", cuts)
                timings["constraint_s"] += constraint
                timings["decode_s"] += decode_s
            return pair["segment"]

        normal = generate(model, book[1], None, [item], endpoint=endpoint, timings=timing, device="cpu")[0]
        assert len(shapes) == pilot.STEPS == 16 and all(shape == [1, CLASSES, size] for shape in shapes)
        assert normal is pair["segment"]
        scores = captured["scores"]
        log_path = out / "logits" / f"{name}.npy"
        np.save(log_path, scores)
        archived = {}
        for arm, result in pair.items():
            path = out / arm / f"{name}.npz"
            meta = {**item, "arm": arm, "width": size, "vocab_sha256": protocol["vocab_sha256"],
                    "protocol_sha256": sha(out / "protocol.json"), "logits_sha256": sha(log_path)}
            store_atomic(path, meta, result)
            back, ids, free, rgb = load(path, meta)
            assert all(np.array_equal(a, b) for a, b in zip((ids, free, rgb), result[1:], strict=True))
            archived[arm] = {**back, "file_sha256": sha(path)}
        if any(result[0]["failure"] is not None for result in pair.values()):
            samples.append({"identity": name, "arms": archived, "shared_flow_s": timing["flow_s"]})
            continue
        legacy_rng = np.random.default_rng(item["constraint_seed"])
        old_ids = index.sample(scores, legacy_rng)
        np.testing.assert_array_equal(old_ids, pair["length"][1])
        assert legacy_rng.bit_generator.state == pair["length"][0]["rng_state"] == pair["segment"][0]["rng_state"]
        timings_by_arm = {"length": [], "segment": []}
        for cycle in range(7):
            order = [("length", None), ("segment", spatial)]
            if cycle % 2:
                order.reverse()
            for arm, mode in order:
                rng = np.random.default_rng(item["constraint_seed"])
                tick = perf_counter()
                ids = project(scores, index, rng, mode)
                spent = perf_counter() - tick
                np.testing.assert_array_equal(ids, pair[arm][1])
                assert rng.bit_generator.state == pair[arm][0]["rng_state"]
                if cycle >= 2:
                    timings_by_arm[arm].append(spent)
        length_ids, segment_ids = pair["length"][1], pair["segment"][1]
        samples.append({"identity": name, "arms": archived, "shared_flow_s": timing["flow_s"],
                        "flow_steps": len(shapes), "flow_logits_shape": shapes[-1],
                        "logits_bytes": scores.nbytes, "legacy_length_id_and_rng_equal": True,
                        "changed_token_positions": int(np.count_nonzero(length_ids != segment_ids)),
                        "changed_rgb_bytes": int(np.count_nonzero(pair["length"][3] != pair["segment"][3])),
                        "paired_mask_diagnostics": dropped_mass(scores, segment_ids, index, spatial),
                        "projection_replay_s": timings_by_arm})
    handle.remove()
    success = sum(row["arms"]["segment"]["failure"] is None for row in samples)
    passing = success == len(identities) == len(samples) and all(
        row.get("legacy_length_id_and_rng_equal") for row in samples)
    comparable = [row for row in samples if "projection_replay_s" in row]
    cost = ({arm: median(median(s["projection_replay_s"][arm]) for s in comparable)
             for arm in ("length", "segment")} if comparable else {})
    result = {"engineering_gate": passing, "target": TARGET, "attempts": len(identities), "segment_success": success,
              "samples": samples, "small_controls": small, "index_setup_s": {"rust_length": base_setup,
                  "segment_increment": segment_setup}, "index_bytes": {"shared_id_and_shifts": index.ids.nbytes + index.shifts.nbytes,
                  "length_table": index.masks.nbytes, "segment_addition": spatial.masks.nbytes + spatial.lower.nbytes},
              "projection_median_of_identity_medians_s": cost, "optimizer_updates": 0}
    write(out / "report.json", result)
    print("Spatial endpoint", passing, "success", success, "projection seconds", cost, flush=True)
    if not passing:
        raise SystemExit(1)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    run(cli.parse_args().out)
