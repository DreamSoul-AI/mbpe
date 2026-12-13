"""Audit conditional CDF intervals and fail-closed, same-draw whole-refresh fallback."""

from argparse import ArgumentParser
from pathlib import Path
from unittest.mock import patch

import numpy as np
import psutil
import torch
from torch import nn

import cifar10_fm_refresh_inverse_cdf as study


ROOT = Path("tmp/2026-12-08-cifar-cdf-fallback")
PREVIOUS = study.ROOT/"run-r01"
ORIGINAL_ROWS = study.row_blocks
CDF_SLACK = 2.0 ** -28


class ConditionalEnvelope:
    """Diagnostic only. The backend's pointwise and exp contracts are unverified."""

    def __init__(self, head):
        weights = head.weight.detach().numpy().astype(np.float64)
        bias = head.bias.detach().numpy().astype(np.float64)
        self.valid = (
            head.weight.dtype == torch.float32 and head.bias.dtype == torch.float32
            and weights.shape[1:] == (24, 1) and weights.shape[0] <= 1280
            and bounded_fp32(weights) and bounded_fp32(bias)
        )
        self.max_weight = np.abs(weights).max()
        self.max_bias = np.abs(bias).max()

    def radius(self, hidden, scores):
        if (not self.valid or hidden.dtype != torch.float32 or scores.dtype != np.float32
                or not bounded_fp32(hidden.numpy()) or not np.isfinite(scores).all()):
            return None
        if np.abs(scores).max() > 511.0:
            return None
        hmax = np.abs(hidden.numpy().astype(np.float64)).max(axis=1).ravel()
        # Two binary32 maxima multiply exactly in binary64. 32 bounds the 24
        # products. The upward steps protect the additions in this envelope.
        scale = np.nextafter(32 * hmax * self.max_weight + self.max_bias, np.inf)
        difference = np.nextafter(scale * (2.0 ** -17) + (2.0 ** -115), np.inf)
        if (difference > 0.5).any():
            return None
        return np.nextafter(4 * difference + CDF_SLACK, np.inf)


def bounded_fp32(values):
    mag = np.abs(values)
    return bool(np.isfinite(mag).all() and
                ((mag == 0) | ((mag >= 2.0 ** -126) & (mag <= 2.0 ** 16))).all())


def certainly_same(cdf, ids, uniform, radius):
    """Return rows whose categorical interval contains the draw under the model."""
    if radius is None:
        return np.zeros(len(ids), dtype=bool)
    row = np.arange(len(ids))
    total = cdf[:, -1]
    low = cdf[row, (ids-1).clip(min=0)] / total
    high = cdf[row, ids] / total
    left = np.nextafter(low + radius, np.inf)
    right = np.nextafter(high - radius, -np.inf)
    return (uniform > 0) & ((ids == 0) | (left < uniform)) & (
        (ids == cdf.shape[1]-1) | (uniform < right)
    )


class Replay:
    """Keep the audited sampler's state clock and replace only the early readout."""

    def __init__(self, head, batch_size, witnesses):
        self.assumption = ConditionalEnvelope(head)
        self.batch_size = batch_size
        self.witnesses = {w["step"]: w for w in witnesses}
        self.steps = []
        self.negatives = []

    def probe(self, head, feature, positions, uniform):
        picks = np.empty(len(positions), dtype=np.int64)
        safe = np.empty(len(positions), dtype=bool)
        largest = 0
        for start in range(0, len(positions), study.BLOCK):
            stop = min(start + study.BLOCK, len(positions))
            pos = positions[start:stop]
            scores, features = study.gather_project(head, feature, pos)
            try:
                ids, cdf = study.inverse_rows(scores, uniform[start:stop])
            except ValueError:
                picks[start:stop] = -1
                safe[start:stop] = False
                del scores
                continue
            radius = self.assumption.radius(feature.index_select(2, pos), scores)
            picks[start:stop] = ids
            safe[start:stop] = certainly_same(cdf, ids, uniform[start:stop], radius)
            if radius is not None:
                largest = max(largest, float(radius.max()))
            del scores, cdf
        return picks, safe, largest

    def __call__(self, head, feature, positions, uniform, dense_scores, block):
        if dense_scores is not None or block != study.BLOCK:
            raise AssertionError("Unexpected generation path for certified refresh")
        inferred_step, sample = divmod(len(self.steps), self.batch_size)
        ids, safe, radius = self.probe(head, feature, positions, uniform)
        reference = ORIGINAL_ROWS(head, feature, positions, uniform, None, max(1, len(positions)))
        # Fail closed. Nothing in the Torch/NumPy runtime verifies the
        # rounding assumptions fixed for this diagnostic interval.
        changed = ids != reference[0]
        if (changed & safe).any():
            raise AssertionError("Observed failure even under the modeled interval")
        self.steps.append({
            "step": inferred_step, "sample": sample, "rows": len(positions),
            "uniform_sha256": study.digest(uniform), "trusted_contract": False,
            "fallback": bool(len(positions)), "conditional_would_fallback": not safe.all(),
            "conditional_uncertain_rows": int((~safe).sum()),
            "candidate_vs_reference_ids_changed": int(changed.sum()),
            "conditional_max_cdf_radius": radius, "fallback_matrix": reference[3],
        })
        if sample == 0 and inferred_step in self.witnesses:
            self.check_witness(head, feature, positions, uniform, self.witnesses[inferred_step])
        # This exact array goes into the unchanged model update. Returning the
        # reference hashes also binds the fallback shape to the archived path.
        return reference

    def check_witness(self, head, feature, positions, uniform, witness):
        row, = np.flatnonzero(positions.numpy() == witness["refresh_position"])
        draws = uniform.copy()
        assert draws[row] == witness["frozen_uniform"]
        draws[row] = witness["uniform"]
        sparse, safe, radius = self.probe(head, feature, positions, draws)
        dense, _, _, charges = ORIGINAL_ROWS(head, feature, positions, draws, None, len(positions))
        assert dense[row] != sparse[row] and not safe[row]
        assert [int(dense[row]), int(sparse[row])] == witness["picks"]
        self.negatives.append({
            "step": witness["step"], "position": witness["refresh_position"], "uniform": float(draws[row]),
            "reference_id": int(dense[row]), "split_id": int(sparse[row]), "returned_id": int(dense[row]),
            "conditional_detected": True, "strict_fallback": True, "full_shape": [len(positions), head.out_channels],
            "same_draw_sha256": study.digest(draws), "reference_charges": charges,
            "largest_cdf_radius": radius,
        })


def controls():
    cdf = np.array([[.25, .5, 1.]] * 4)
    mask = certainly_same(cdf, np.array([0, 1, 2, 0]), np.array([.24, .3, .51, 0.]),
                          np.full(4, .01))
    assert mask.tolist() == [False, True, False, False]
    assert not certainly_same(cdf, np.arange(4), np.full(4, .15), None).any()
    return {"query_results": mask.tolist(), "unproved_interval_all_fallback": True}


def summarize(row, trace, replay):
    steps = replay.steps
    actual_peak = []
    conditional_peak = []
    tiles = row["traces"]["split-all"]["early_account"]
    for item in steps:
        k = item["step"]
        resident = trace["early_account"][k]["hidden_bytes"]
        matrices = item["fallback_matrix"]
        actual_peak.append(resident + max((m["score_bytes"] + m["hidden_gather_bytes"] for m in matrices), default=0))
        if item["conditional_would_fallback"]:
            conditional_peak.append(actual_peak[-1])
        else:
            conditional_peak.append(resident + max((m["score_bytes"] + m["hidden_gather_bytes"]
                                                    for m in tiles[k]["chunks"]), default=0))
    terminal_bytes = study.budget(trace)["terminal_scores_and_hidden_bound"] + 512*24*4
    reference_early = row["cost"]["refresh"]["early_explicit_tensor_max"]
    assert max(actual_peak) == reference_early
    actual = max(max(actual_peak), terminal_bytes)
    always_fallback = sum(s["fallback"] for s in steps)
    eligible = sum(s["rows"] > 0 for s in steps)
    return {
        "step_examples": eligible, "actual_fallback_step_examples": always_fallback,
        "conditional_fallback_step_examples": sum(s["conditional_would_fallback"] for s in steps),
        "rows": sum(s["rows"] for s in steps),
        "conditional_fallback_rows": sum(s["rows"] for s in steps if s["conditional_would_fallback"]),
        "conditional_uncertain_rows": sum(s["conditional_uncertain_rows"] for s in steps),
        "changed_ids_without_fallback": sum(s["candidate_vs_reference_ids_changed"] for s in steps),
        "fallback_projected_rows": sum(s["rows"] for s in steps if s["fallback"]),
        "additional_diagnostic_projection_rows": sum(s["rows"] for s in steps),
        "largest_cpu_fallback_cdf_bytes": max(m["cpu_cdf_bytes"] for s in steps for m in s["fallback_matrix"]),
        "reference_same_terminal_peak_bound_bytes": max(reference_early, terminal_bytes),
        "actual_peak_bound_bytes": actual,
        "conditional_peak_bound_bytes": max(max(conditional_peak), terminal_bytes),
        "terminal_host_dp_bytes": study.budget(trace)["terminal_host_dp_max"],
    }


def run(out):
    (out/"objects").mkdir(parents=True, exist_ok=False)
    baseline = study.read(PREVIOUS/"report.json")
    bound = study.read(PREVIOUS/"boundary-witnesses.json")
    assert bound["main_report_sha256"] == study.sha(PREVIOUS/"report.json")
    prior_manifest = study.read(PREVIOUS/"manifest.json")
    assert all(study.sha(Path(path)) == value for path, value in prior_manifest["sha256"].items())
    frozen = study.read(study.ARCHIVE/"manifest.json")
    words, _, vocab, lengths = study.source.vocab_and_lengths()
    assert vocab == frozen["vocabulary_sha256"] and lengths == frozen["fitting_lengths_sha256"]
    models = {seed: study.source.load_fixed(frozen["checkpoints"][str(seed)], frozen, seed) for seed in study.SEEDS}
    raw = study.original.pilot.Endpoint(1280)
    raw.head = nn.Conv1d(24, 256, 1)
    raw.load_state_dict(torch.load(study.HIGH/"raw.pt", map_location="cpu", weights_only=True))
    raw.eval()
    study.source.save_json(out/"manifest.json", {"sources": {str(p): study.sha(p) for p in (
        Path(__file__), ROOT/"protocol.md", PREVIOUS/"report.json", PREVIOUS/"manifest.json",
        PREVIOUS/"boundary-witnesses.json", Path(study.__file__),
    )}, "torch_build": torch.__config__.show(), "numpy_version": np.__version__,
        "numpy_cpu_features": {k: bool(v) for k,v in np._core._multiarray_umath.__cpu_features__.items()},
        "verified_rounding_contract": False, "device": "cpu"})
    results = []
    for row in baseline["results"]:
        name, items = row["name"], row["rows"]
        is_raw = name.startswith("raw-")
        model = raw if is_raw else models[items[0]["seed"]]
        vocabulary = words[:256] if is_raw else words
        replay = Replay(model.head, len(items), bound["witnesses"].get(name, []))
        with patch.object(study, "row_blocks", replay):
            packets, trace = study.generate(model, vocabulary, items, "split-all")
        full = row["traces"]["refresh"]
        assert all(trace[k] == full[k] for k in ("initial", "early", "preterminal"))
        npz = PREVIOUS/"objects"/f"{name}.npz"
        assert study.sha(npz) == row["object_sha256"]
        with np.load(npz, allow_pickle=False) as old:
            for i, ((ids, rgb), t) in enumerate(zip(packets, trace["terminal"]["rows"], strict=True)):
                np.testing.assert_array_equal(ids, old[f"refresh_ids_{i}"])
                np.testing.assert_array_equal(rgb, old[f"refresh_rgb_{i}"])
                assert t["endpoint_rng_after"] == full["terminal"]["rows"][i]["endpoint_rng_after"]
        assert len(replay.negatives) == len(bound["witnesses"].get(name, []))
        target = out/"objects"/f"{name}.npz"
        np.savez_compressed(target, **{f"{key}_{i}": image[k] for i, image in enumerate(packets)
                                      for k, key in enumerate(("ids", "rgb"))})
        cost = summarize(row, trace, replay)
        results.append({"name": name, "examples": len(items), "object_sha256": study.sha(target),
                        "cost": cost, "steps": replay.steps, "witnesses": replay.negatives})
        print(name, cost["actual_fallback_step_examples"], cost["conditional_fallback_step_examples"],
              "fallback step-examples", flush=True)
    assert sum(len(r["witnesses"]) for r in results) == 6
    study.source.save_json(out/"report.json", {"rows": results, "fixtures": controls(),
        "rows_bound": len(results), "verified_rounding_contract": False, "nominate_device": False,
        "device": "cpu", "formal_reference_read": False})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    torch.set_num_threads(1)
    with torch.inference_mode():
        run(args.out)
