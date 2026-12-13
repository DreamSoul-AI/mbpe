"""Replay real CIFAR-10 flows with scoped reuse of the early refresh buffer."""

from argparse import ArgumentParser
import hashlib
import inspect
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import psutil
import torch
from torch import nn

import cifar10_fm_endpoint24 as source
import cifar10_fm_sample_shards as sampler
from cifar10_fm_terminal_position_chunks import (
    ARCHIVE, SEEDS, exact_dense, independent_rgb, original, read, sha, HIGH,
)


ROOT = Path("tmp/2026-12-08-cifar-refresh-buffer")
ROWS = 512
CONFIGS = {
    "dense": {},
    "retire": {"release_early_logits": True},
    "rewrite": {"release_early_logits": True, "early_softmax_block_rows": ROWS},
}


def digest(value):
    array = value.detach().numpy() if torch.is_tensor(value) else value
    return hashlib.sha256(array.tobytes()).hexdigest()


class Trace(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model
        self.forward_rows = []
        self.draws = []
        self.storage_ref = None

    def forward(self, x, t, active):
        pending = self.storage_ref
        live = lambda: pending is not None and not torch.UntypedStorage._expired(pending)
        previous_on_entry = live()
        self.current_state = x
        logits = self.model(x, t, active)
        storage = logits.untyped_storage()
        self.forward_rows.append({
            "step": int(t[0] * 16), "state": digest(x), "logits": digest(logits),
            "bytes": storage.nbytes(), "previous_at_forward_entry": previous_on_entry,
            "previous_at_new_output": live(),
        })
        ref = storage._weak_ref()
        self.storage_ref = ref
        if pending is not None:
            torch.UntypedStorage._free_weak_ref(pending)
        return logits

    def close(self):
        if self.storage_ref is not None:
            torch.UntypedStorage._free_weak_ref(self.storage_ref)
            self.storage_ref = None

    def instrument(self, fn):
        def draw(probabilities, count, *, generator):
            old_rng = digest(generator.get_state())
            ids = fn(probabilities, count, generator=generator)
            self.draws.append({
                "step": self.forward_rows[-1]["step"], "rows": probabilities.size(0),
                "classes": probabilities.size(1), "contiguous": probabilities.is_contiguous(),
                "strides": list(probabilities.stride()), "probabilities": digest(probabilities),
                "dtype": str(probabilities.dtype), "count": count, "seed": generator.initial_seed(),
                "before": old_rng, "after": digest(generator.get_state()), "ids": digest(ids),
            })
            return ids
        return draw


def run_branch(model, words, items, arm, mode):
    trace = Trace(model)
    endpoint_rows = []
    widths = np.asarray([len(word) for word in words], dtype=np.int64)

    def endpoint(logits, free, item, timings):
        ids, z = exact_dense(logits, widths, original.TARGET, [item["constraint_seed"]])[3:5]
        rgb = independent_rgb(words, ids)[0]
        endpoint_rows.append({"logits": digest(logits), "log_z": z})
        return {"failure": None, "free_bytes": int(widths[free].sum())}, ids[0], free, rgb

    start = perf_counter()
    try:
        with patch.object(torch, "multinomial", trace.instrument(torch.multinomial)):
            result = sampler.generate(
                trace, words, None, items, endpoint=endpoint if arm == "bpe" else None,
                finite_scan_block_rows=ROWS, release_refresh_scores=True,
                **CONFIGS[mode],
            )
    finally:
        trace.close()
    return result, {
        "forward": trace.forward_rows, "draws": trace.draws,
        "endpoint": endpoint_rows, "diagnostic_cpu_s": perf_counter() - start,
    }


def same(baseline, candidate):
    assert baseline["draws"] == candidate["draws"]
    assert baseline["endpoint"] == candidate["endpoint"]
    for old, new in zip(baseline["forward"], candidate["forward"], strict=True):
        for key in ("step", "state", "logits", "bytes"):
            assert old[key] == new[key], key
    assert all(row["previous_at_forward_entry"] for row in baseline["forward"][1:])
    assert not any(row["previous_at_forward_entry"] for row in candidate["forward"])
    assert all(row["previous_at_new_output"] for row in baseline["forward"][1:])
    assert not any(row["previous_at_new_output"] for row in candidate["forward"])


def account(trace):
    full = trace["forward"][0]["bytes"]
    categories = trace["draws"][0]["classes"]
    early = [row["rows"] for row in trace["draws"] if row["step"] < 15]
    late = max(row["rows"] for row in trace["draws"] if row["step"] == 15)
    refresh = max(early) * categories * 4
    tile = min(max(early), ROWS) * categories * 4
    terminal_scores = late * categories * 4
    # multinomial scratch is a separate opaque allocation in this trace.
    # Include simultaneously live tensors at each verified stage.
    stage = {
        "early_forward_dense": 2 * full,
        "early_forward_retire": full,
        "early_softmax_dense": full + 2 * refresh,
        "early_softmax_rewrite": full + refresh + tile,
        "early_multinomial_external_common": full + refresh,
        "late_softmax_common": full + 2 * terminal_scores,
        "late_multinomial_external_common": full + terminal_scores,
    }
    old = max(stage["early_forward_dense"], stage["early_softmax_dense"], stage["late_softmax_common"])
    new = max(stage["early_forward_retire"], stage["early_softmax_rewrite"], stage["late_softmax_common"])
    return {
        "dense_logits_bytes": full, "max_refresh_rows_before_last": max(early),
        "last_refresh_rows_max": late, "max_tile_bytes": tile,
        "explicit_stage_bytes": stage, "explicit_chain_lower_bound_dense": old,
        "explicit_chain_lower_bound_rewrite": new, "explicit_chain_reduction_fraction": (old-new)/old,
    }


def pair(out, model, words, items, arm, name):
    results = {}
    for mode in CONFIGS:
        packets, trace = run_branch(model, words, items, arm, mode)
        assert all(packet[0]["failure"] is None for packet in packets)
        if mode == "dense":
            saved = packets
        else:
            same(results["dense"], trace)
            for a, b in zip(saved, packets, strict=True):
                assert a[0] == b[0]
                for left, right in zip(a[1:], b[1:], strict=True):
                    np.testing.assert_array_equal(left, right)
        for packet in packets:
            np.testing.assert_array_equal(independent_rgb(words, [packet[1]])[0], packet[3])
        results[mode] = trace
    archive_readback = False
    if arm == "bpe" and len(items) == 1:
        item = items[0]
        file = ARCHIVE/"objects"/f"{item['identity']}.npz"
        assert sha(file) == item["old_sha256"]
        with np.load(file, allow_pickle=False) as old:
            np.testing.assert_array_equal(saved[0][1], old["ids"][1, 0])
            np.testing.assert_array_equal(saved[0][3], old["rgb"][1, 0])
            assert digest(old["before_end"][None]) == results["rewrite"]["forward"][15]["state"]
            assert digest(old["logits"]) == results["rewrite"]["endpoint"][0]["logits"]
        archive_readback = True
    arrays = {f"{key}_{i}": packet[index] for i, packet in enumerate(saved)
              for index, key in enumerate(("ids", "free", "rgb"), 1)}
    np.savez_compressed(out/"objects"/f"{name}.npz", **arrays)
    row = {"arm": arm, "identities": [i["identity"] for i in items],
           "archive_readback": archive_readback, "traces": results, "account": account(results["dense"]),
           "output_sha256": sha(out/"objects"/f"{name}.npz")}
    print(arm, name, "identical", len(results["dense"]["draws"]), "calls", flush=True)
    return row


class ReusedReadout(nn.Module):
    """Shares a strided buffer across calls. PAD can be deliberately nonfinite."""
    def __init__(self, invalid=False):
        super().__init__()
        self.invalid = invalid
        self.values = None
        self.alias_checks = 0

    def forward(self, x, t, active):
        if self.values is None:
            self.values = torch.empty((x.size(0), x.size(1), 514))
        else:
            assert digest(self.values[..., ::2]) == self.last
            self.alias_checks += 1
        view = self.values[..., ::2]
        view.copy_(torch.arange(257, dtype=torch.float32) / 64)
        view[~active] = torch.nan
        if self.invalid:
            view[0] = torch.inf
        self.last = digest(view)
        return view.transpose(1, 2)


def boundaries(items):
    words = [bytes([i]) for i in range(256)] + [b"\0\0"]
    cases = [
        dict(items[0], bpe_length=3, flow_seed=35),
        dict(items[1], bpe_length=8, flow_seed=36),
    ]
    result = []
    for invalid in (False, True):
        checks = []
        outcomes = []
        for mode in CONFIGS:
            model = ReusedReadout(invalid)
            invocations = []

            def endpoint(scores, free, item, _timings):
                # At final handoff even these deliberately strided logits stay original.
                assert digest(model.values[..., ::2]) == model.last
                np.testing.assert_array_equal(scores[0], np.arange(257, dtype=np.float32) / 64)
                invocations.append((item["identity"], digest(scores), digest(free)))
                return ({"failure": None}, free, free, np.empty(0, dtype=np.uint8))

            packets = sampler.generate(model, words, None, cases, endpoint=endpoint,
                                       finite_scan_block_rows=ROWS, release_refresh_scores=True,
                                       **CONFIGS[mode])
            checks.append(model.alias_checks)
            outcomes.append((invocations, [x[0] for x in packets]))
        assert checks == [15, 15, 15] and outcomes[0] == outcomes[1] == outcomes[2]
        assert len(outcomes[0][0]) == 2-int(invalid)
        if invalid:
            assert outcomes[0][1][0]["failure"] == "nonfinite_logits"
        result.append({"invalid_active": invalid, "traces": checks, "outcome": outcomes[0]})
    for value in (0, -1, True, 0.5):
        try:
            sampler.generate(None, words, None, cases, early_softmax_block_rows=value)
        except ValueError as exc:
            assert "Early softmax block" in str(exc)
        else:
            raise AssertionError("Invalid block size accepted")
    return result


def run(out):
    (out/"objects").mkdir(parents=True, exist_ok=False)
    fixed = read(ARCHIVE/"manifest.json")
    assert not fixed["reference_loaded"] and not fixed["official_manifest_accessed"]
    words, _, vocab_sha, length_sha = source.vocab_and_lengths()
    assert vocab_sha == fixed["vocabulary_sha256"] and length_sha == fixed["fitting_lengths_sha256"]
    file = HIGH/"raw.pt"
    meta = fixed["checkpoints"][str(SEEDS[0])]
    assert sha(file) == read(Path(meta["path"]).parent/"protocol.json")["comparators"]["raw"]["weight_sha256"]
    raw = original.pilot.Endpoint(1280)
    raw.head = nn.Conv1d(24, 256, 1)
    raw.load_state_dict(torch.load(file, map_location="cpu", weights_only=True))
    raw.eval()
    configs = {}
    for seed in SEEDS:
        shard = read(ARCHIVE/f"shard-{seed}.json")
        assert shard["manifest_sha256"] == sha(ARCHIVE/"manifest.json")
        configs[seed] = [dict(identity=name, bpe_length=row["bpe_length"], flow_seed=row["flow_seed"],
                              constraint_seed=row["endpoint_seeds"][0],
                              old_sha256=shard["records"][name]["sha256"])
                         for name, row in fixed["rows"].items() if row["training_seed"] == seed]
        assert len(configs[seed]) == 6
    bindings = [Path(__file__), Path(inspect.getsourcefile(inspect.unwrap(sampler.generate))),
                Path(original.__file__), ARCHIVE/"manifest.json", file, ROOT/"protocol.md"]
    for seed in SEEDS:
        row = fixed["checkpoints"][str(seed)]
        bindings.extend((Path(row["path"]), Path(row["path"]).parent/"protocol.json", ARCHIVE/f"shard-{seed}.json"))
    source.save_json(out/"manifest.json", {"sources": {str(x): sha(x) for x in bindings}, "rows": configs,
                                         "variant_options": CONFIGS, "block_rows": ROWS, "device": "cpu"})
    probes = boundaries(configs[SEEDS[0]])
    rows = []
    for seed, items in configs.items():
        model = source.load_fixed(fixed["checkpoints"][str(seed)], fixed, seed)
        for item in items:
            rows.append(pair(out, model, words, [item], "bpe", item["identity"]))
        if seed == SEEDS[0]:
            rows.append(pair(out, model, words, items[:2], "bpe", "bpe-ragged-b2"))
    for item in configs[SEEDS[0]]:
        rows.append(pair(out, raw, words[:256], [item], "raw", f"raw-{item['identity']}"))
    nominate = all(r["account"]["explicit_chain_reduction_fraction"] >= .1 for r in rows)
    source.save_json(out/"report.json", {"rows": rows, "boundary_probes": probes, "formal_reference_read": False,
                                       "nominate_cuda": nominate, "gpu_executed": False})
    print("GPU candidate:", nominate, flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    torch.set_num_threads(1)
    with torch.inference_mode():
        run(args.out)
