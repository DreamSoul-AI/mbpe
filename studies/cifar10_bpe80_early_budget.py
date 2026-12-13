"""Measure whether early length conditioning relieves a real BPE flow endpoint."""

import argparse
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np
import psutil
import torch
from torch import nn

import cifar10_bpe80_rank5_rgb8 as panel
import cifar10_bpe80_rank5_tail as tail
import cifar10_fm_endpoint_conditional as conditional
from cifar10_fm_cost_ledger import read, sha
from cifar10_fm_length_template import PLAN, save
from cifar10_fm_sample_shards import generate, pilot


ARCHIVE = Path("tmp/2026-12-07-cifar-bpe-rank5-tail/run")
SECTION = "### 倒数第二步的真实刷新字节预算"
TARGET = pilot.SIZE
EARLY = pilot.STEPS - 2
RARE_NATS = 50


class Replay(nn.Module):
    """Recover the actual refresh mask and check the RNG mirror against each state."""

    def __init__(self, model, key, classes):
        super().__init__()
        self.model = model
        self.step = 0
        self.rng = torch.Generator(device="cpu").manual_seed(key["flow_seed"])
        self.shadow = torch.randint(classes, (key["bpe_length"],), generator=self.rng)
        self.early = None
        self.last = None

    def forward(self, state, time, active):
        assert len(state) == 1 and active.all() and time.item() == self.step / pilot.STEPS
        assert torch.equal(state[0], self.shadow)
        logits = self.model(state, time, active)
        rows = logits[0].T
        if self.step <= EARLY:
            refresh = torch.rand(len(self.shadow), generator=self.rng) < 1 / (pilot.STEPS - self.step)
            scores = rows[refresh]
            if self.step == EARLY:
                self.early = (self.shadow.numpy().copy(), refresh.numpy().copy(), scores.numpy().copy())
            if len(scores):
                self.shadow[refresh] = torch.multinomial(scores.softmax(1), 1, generator=self.rng).ravel()
        else:
            self.last = rows.contiguous().numpy().copy()
        self.step += 1
        return logits


def measure(grouped, lengths, target):
    """Return probability diagnostics, even when the integer target has no mass."""
    count = len(grouped)
    expectation = float((np.exp(grouped) @ lengths).sum())
    lower = count * int(lengths[0])
    upper = count * int(lengths[-1])
    row = {"target": target, "slots": count, "min": lower, "max": upper,
           "unconditioned_expected_bytes": expectation, "dp_s": 0.0, "dp_bytes": 0,
           "nats": None, "failure": None}
    if not lower <= target <= upper:
        row["failure"] = "outside_length_bounds"
        return row, None
    start = perf_counter()
    try:
        table = conditional.suffix(grouped, lengths - lengths[0], target - lower)
    except ValueError:
        row.update(failure="zero_length_mass", dp_s=perf_counter() - start)
        return row, None
    row.update(nats=max(0.0, -float(table[0, target - lower])),
               dp_s=perf_counter() - start, dp_bytes=table.nbytes)
    return row, table


def length_rows(scores, widths):
    if len(scores):
        logp, grouped, lengths, _ = conditional.prepare(scores, widths, len(scores))
        return logp, grouped, lengths
    return np.empty_like(scores), np.empty((0, len(np.unique(widths)))), np.unique(widths)


def choose_early(logp, widths, table, extra, seed):
    """Couple the exact proposal with an unconstrained inverse-CDF draw."""
    rng = np.random.default_rng(seed)
    unconditioned = np.empty(len(logp), dtype=np.int64)
    for i, row in enumerate(logp):
        cdf = np.exp(row - row.max()).cumsum()
        unconditioned[i] = np.searchsorted(cdf, rng.random() * cdf[-1], side="right")
    if table is None:
        return None, unconditioned
    ids = conditional.exact_sample(logp, widths - widths.min(), table, extra, seed)
    return ids, unconditioned


@torch.inference_mode()
def last_forward(model, state):
    values = torch.from_numpy(state)[None, :]
    active = torch.ones_like(values, dtype=torch.bool)
    time = torch.full((1,), (pilot.STEPS - 1) / pilot.STEPS)
    return model(values, time, active)[0].T.contiguous().numpy()


def synthetic():
    lengths = np.array([1, 3])
    p = np.log([[.7, .3], [.4, .6]])
    target = 8 - 4  # Two untouched tokens contribute four bytes.
    positive, table = measure(p, lengths, target)
    paths = [s for s in product(range(2), repeat=2) if sum(lengths[list(s)]) == target]
    expected = sum(np.exp(p[np.arange(2), list(s)].sum()) for s in paths)
    np.testing.assert_allclose(np.exp(-positive["nats"]), expected, atol=1e-15, rtol=0)
    assert choose_early(p, lengths, table, 2, 17)[0].sum() == 1
    assert measure(p, lengths, 3)[0]["failure"] == "zero_length_mass"
    assert measure(p, lengths, 7)[0]["failure"] == "outside_length_bounds"
    assert measure(p[:0], lengths, 0)[0]["nats"] == 0
    assert measure(p[:0], lengths, 1)[0]["failure"] == "outside_length_bounds"
    return {"enumerated_mass": expected, "interior_gap_rejected": True,
            "out_of_bounds_rejected": True, "empty_refresh_checked": True}


def one(model, words, widths, reach, key, name, out, prior):
    began = perf_counter()
    replay = Replay(model, key, len(words))
    status, ids, free, rgb = generate(replay, words, reach, [key])[0]
    assert status["failure"] is None and replay.step == pilot.STEPS
    archived_logits = ARCHIVE / "logits" / f"{name}.npy"
    archived_path = ARCHIVE / "paths" / f"{name}.npz"
    assert sha(archived_logits) == prior["logits_sha256"]
    assert sha(archived_path) == prior["path_sha256"]
    np.testing.assert_array_equal(replay.last, np.load(archived_logits, allow_pickle=False))
    with np.load(archived_path, allow_pickle=False) as old:
        for field, observed in (("native_ids", ids), ("free", free), ("native_rgb", rgb)):
            np.testing.assert_array_equal(old[field], observed)
    before, refresh, scores = replay.early
    baseline_state = replay.shadow.numpy().copy()
    np.testing.assert_array_equal(baseline_state[~refresh], before[~refresh])
    fixed = int(widths[before[~refresh]].sum())
    p, early_group, lengths = length_rows(scores, widths)
    early, dp = measure(early_group, lengths, TARGET - fixed)
    extra = TARGET - fixed - len(p) * int(lengths[0])
    sample_start = perf_counter()
    seed = np.random.SeedSequence([key["constraint_seed"], EARLY + 1])
    sampled, control = choose_early(p, widths, dp, extra, seed)
    early["sample_and_control_s"] = perf_counter() - sample_start
    baseline = {"nats": -prior["condition_log_probability"],
                "dp_bytes": prior["dp_bytes"], "dp_s": prior["dp_seconds"]}
    result = {**key, "early": early, "baseline": baseline, "fixed_bytes": fixed,
              "refreshed": int(refresh.sum()), "unchanged": int((~refresh).sum()),
              "pre15_bytes": int(widths[before].sum()),
              "native15_bytes": int(widths[baseline_state].sum()),
              "legal_source_hash": prior["logits_sha256"], "paths": {}}
    arrays = {"before": before, "refresh": refresh, "native15": baseline_state, "early_group": early_group,
              "lengths": lengths, "early_scores": scores}
    # The baseline Z is reused from the bitwise-identical final logits above.
    for label, new_ids in (("matched", control), ("early_budget", sampled)):
        if new_ids is None:
            continue
        state = before.copy()
        state[refresh] = new_ids
        state_bytes = int(widths[state].sum())
        if label == "early_budget":
            assert state_bytes == TARGET
        start = perf_counter()
        scores16 = last_forward(model, state)
        forward_s = perf_counter() - start
        prep_start = perf_counter()
        _, grouped, _ = length_rows(scores16, widths)
        prep_s = perf_counter() - prep_start
        final, _ = measure(grouped, lengths, TARGET)
        final.update(state_bytes=state_bytes, forward_s=forward_s, prepare_s=prep_s)
        assert final["failure"] is None
        result["paths"][label] = final
        arrays[f"{label}_state"] = state
        arrays[f"{label}_last_group"] = grouped
    path = out / "paths" / f"{name}.npz"
    np.savez(path, **arrays)
    result.update(archive_sha256=sha(path), elapsed_s=perf_counter() - began)
    return result


def gate(rows):
    supported = [r for r in rows if r["early"]["nats"] is not None]
    early = np.array([r["early"]["nats"] for r in supported])
    base = np.array([r["baseline"]["nats"] for r in supported])
    modified = np.array([r["paths"]["early_budget"]["nats"] for r in supported])
    matched = np.array([r["paths"]["matched"]["nats"] for r in supported])
    rare = int((early > RARE_NATS).sum())
    result = {"n": len(rows), "n_supported": len(supported), "n_rare": rare, "pass": False}
    if len(supported):
        result.update(median_early=float(np.median(early)), median_baseline=float(np.median(base)),
                      median_new_final=float(np.median(modified)),
                      median_matched_final=float(np.median(matched)),
                      median_delta_final=float(np.median(modified - base)),
                      median_fraction_change=float(np.median((modified - base) / base)),
                      median_delta_total=float(np.median(early + modified - base)),
                      median_delta_vs_matched=float(np.median(modified - matched)),
                      n_final_improved=int((modified < base).sum()))
        result["pass"] = (len(supported) >= 11 and rare <= 3 and result["median_delta_final"] <= -1
                          and result["median_fraction_change"] <= -.1 and result["median_delta_total"] <= 0)
    return result


def endpoints(out, records, states, words, widths, reference, classes):
    reader = panel.ViTForImageClassification.from_pretrained(str(panel.ASSET), local_files_only=True).eval()
    processor = panel.ViTImageProcessor.from_pretrained(str(panel.ASSET), local_files_only=True)
    alt_features = {}
    endpoint_rows = {}
    for seed in panel.SEEDS:
        models = panel.make_models(states[seed][0], seed)
        alt_features[seed] = {}
        for arm in panel.LABELS:
            cell = f"{seed}_{arm}"
            rgbs, results = [], []
            for i, key in enumerate(records[cell]):
                name = f"seed{seed}-{arm}-{i:02}"
                result = {"identity": key["identity"], "failure": key["early"]["failure"]}
                results.append(result)
                if result["failure"] is not None:
                    continue
                with np.load(out / "paths" / f"{name}.npz", allow_pickle=False) as path:
                    scores = last_forward(models[arm], path["early_budget_state"])
                start = perf_counter()
                logp, grouped, lengths = length_rows(scores, widths)
                stats, table = measure(grouped, lengths, TARGET)
                np.testing.assert_allclose(stats["nats"], key["paths"]["early_budget"]["nats"])
                ids = conditional.exact_sample(logp, widths - widths.min(), table,
                                               TARGET - len(logp) * int(widths.min()), key["constraint_seed"])
                rgb = conditional.decode(words, ids)
                old_path = ARCHIVE / "paths" / f"{name}.npz"
                with np.load(old_path, allow_pickle=False) as old:
                    original_tail = tail.tail(words, old["exact_ids"])
                np.savez(out / f"endpoint-{name}.npz", ids=ids, rgb=rgb)
                result.update(legal_bytes=int(widths[ids].sum()), flat_tail=tail.tail(words, ids),
                              baseline_flat_tail=original_tail, final_sample_decode_s=perf_counter() - start)
                rgbs.append(rgb)
            endpoint_rows[cell] = results
            if len(rgbs) == len(results):
                alt_features[seed][arm] = panel.features(np.stack(rgbs), reader, processor)
    if any(len(x) != len(panel.LABELS) for x in alt_features.values()):
        return {"endpoints": endpoint_rows, "quality": None}
    with np.load(ARCHIVE / "exact-features.npz", allow_pickle=False) as old:
        np.testing.assert_array_equal(old["reference"], reference)
        base = {seed: {a: old[f"seed{seed}_{a}"] for a in panel.LABELS} for seed in panel.SEEDS}
    quality = {arm: panel.paired_scores({s: {"baseline": base[s][arm], "early": alt_features[s][arm]}
               for s in panel.SEEDS}, reference, classes, "baseline", "early")[0] for arm in panel.LABELS}
    quality["rank5_minus_dense"] = panel.paired_scores(alt_features, reference, classes, "dense", "rank5")[0]
    return {"endpoints": endpoint_rows, "quality": quality}


def run(out):
    start = perf_counter()
    manifest, keys, reference, words, states = panel.inputs()
    original = read(ARCHIVE / "protocol.json")
    assert not original["formal_data_read"] and keys == original["keys"]
    assert {str(s): x[1] for s, x in states.items()} == original["states"]
    widths = np.array(list(map(len, words)))
    reach = pilot.reachability(widths, max(k["bpe_length"] for k in keys))
    frozen = out / "frozen-plan.md"
    frozen.write_text(SECTION + PLAN.read_text(encoding="utf-8").split(SECTION, 1)[1].split("\n### ", 1)[0],
                      encoding="utf-8")
    save(out / "protocol.json", {"plan": sha(frozen), "source": sha(Path(__file__)),
         "baseline_protocol": sha(ARCHIVE / "protocol.json"), "baseline_report": sha(ARCHIVE / "report.json"),
         "normal_sampler": sha(Path(generate.__code__.co_filename)), "keys": keys, "states": original["states"],
         "rare_nats": RARE_NATS, "step_zero_based": EARLY, "formal_data_read": False})
    checks = synthetic()
    (out / "paths").mkdir()
    records = {}
    for seed in panel.SEEDS:
        models = panel.make_models(states[seed][0], seed)
        for arm in panel.LABELS:
            cell = f"{seed}_{arm}"
            original_rows = read(ARCHIVE / f"cell-{cell}.json")
            for key, row in zip(keys, original_rows, strict=True):
                assert all(row[k] == v for k, v in key.items())
            records[cell] = [one(models[arm], words, widths, reach, key, f"seed{seed}-{arm}-{i:02}",
                                 out, row) for i, (key, row) in enumerate(zip(keys, original_rows, strict=True))]
            save(out / f"cell-{cell}.json", records[cell])
            print(cell, gate(records[cell]), flush=True)
    gates = {cell: gate(rows) for cell, rows in records.items()}
    passed = all(g["pass"] for g in gates.values())
    output = (endpoints(out, records, states, words, widths, reference, np.array(manifest["reference"]["classes"]))
              if passed else {"endpoints": None, "quality": None})
    save(out / "report.json", {"checks": checks, "cells": gates, "passed": passed, **output,
         "complete": True, "formal_data_read": False, "seconds": perf_counter() - start})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    args.out.mkdir(parents=True, exist_ok=False)
    run(args.out)
