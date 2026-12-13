"""Measure four fixed KMNIST inputs under natural and common B8 widths."""

import argparse
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import numpy as np
import psutil
import torch
from torch.nn import functional as F

import independent_window_source as source
import kmnist_window_factor as factor
from kmnist_window_factor_score import score_paths


def cost(run):
    protocol = factor.protocol_for(run)
    dictionaries = factor.dictionaries()
    rows = {arm: factor.load_panel(run, protocol, "dev", arm) for arm in factor.ARMS}
    groups, _ = source.open_roles(factor.OLDER, witness=factor.OLDER / "independent-admission.json")
    order, _, _, _, _, _, geometry = factor.REFERENCE.tiled(factor.TILE)
    images = groups["dev"][:, order]
    raw = rows["raw"]
    seed, batches, repeats = factor.SEEDS[0], 96, 12
    starts = np.linspace(0, len(raw["rows"])//factor.BATCH-1, batches, dtype=int)*factor.BATCH
    paths, heads = {}, {}
    for arm in factor.ARMS:
        path, _, _ = score_paths(run, protocol, seed, arm)
        paths[arm] = torch.load(path, weights_only=True)
        head = factor.model_for(arm, seed, dictionaries[arm]).eval()
        head.load_state_dict(paths[arm])
        heads[arm] = head

    def build(arm, start):
        stop = start + factor.BATCH
        panel = {key: raw[key][start:stop] for key in factor.KEYS}
        observed = factor.REFERENCE.visible(images, panel["rows"], panel["cuts"])
        mode = "raw" if arm == "raw" else "diff"
        streams = factor.CODECS.encode(observed, panel["cuts"], mode, dictionaries[arm],
                                       factor.dependencies(arm, geometry))
        panel["ids"], panel["lengths"] = factor.CODECS.pack(streams)
        return factor.prior.WINDOW_STUDY.tensor_batch(panel, 0)

    natural, fixed = {}, {}
    max_tap_error = 0
    max_nll_change = 0.
    with torch.no_grad():
        for arm in factor.ARMS:
            natural[arm], fixed[arm] = [], []
            for start in starts:
                actual = build(arm, int(start))
                expected = factor.prior.WINDOW_STUDY.tensor_batch(rows[arm], int(start))
                for value, want in zip(actual, expected, strict=True):
                    torch.testing.assert_close(value, want, rtol=0, atol=0)
                ids, _, cut, labels = expected
                padded = F.pad(ids, (0, factor.WINDOW - ids.shape[1]), value=factor.CODECS.PAD)
                head = heads[arm]
                got = head.tap_values(padded, cut)
                want = head.tap_values(ids, cut)
                max_tap_error = max(max_tap_error, int((got-want).abs().max()))
                torch.testing.assert_close(got, want, rtol=0, atol=0)
                baseline = head(ids, cut)
                forced = head(padded, cut)
                torch.testing.assert_close(forced, baseline, rtol=0, atol=1e-5)
                max_nll_change = max(max_nll_change, (forced-baseline).abs().max().item())
                natural[arm].append((ids, cut, labels))
                fixed[arm].append((padded, cut, labels))
    phases = ("fresh_observation_to_tensor", "prepared_natural_forward", "fresh_observation_to_forward",
              "prepared_common_width_forward", "common_width_exact_taps", "prepared_natural_update")
    timing = {phase: {arm: [] for arm in factor.ARMS} for phase in phases}
    for cycle in range(repeats):
        offset = cycle % len(factor.ARMS)
        rotated = factor.ARMS[offset:] + factor.ARMS[:offset]
        for phase in phases:
            for arm in rotated:
                head = heads[arm]
                if phase == "prepared_natural_update":
                    head.load_state_dict(paths[arm])
                    optimizer = torch.optim.AdamW(head.parameters(), lr=.001)
                    begin = perf_counter_ns()
                    for ids, cut, labels in natural[arm]:
                        optimizer.zero_grad(set_to_none=True)
                        loss = F.nll_loss(head(ids, cut), labels)
                        loss.backward()
                        optimizer.step()
                    elapsed = perf_counter_ns()-begin
                    assert torch.isfinite(loss)
                    head.load_state_dict(paths[arm])
                else:
                    with torch.no_grad():
                        begin = perf_counter_ns()
                        if phase == "fresh_observation_to_tensor":
                            for start in starts:
                                build(arm, int(start))
                        elif phase == "prepared_natural_forward":
                            for ids, cut, _ in natural[arm]:
                                head(ids, cut)
                        elif phase == "fresh_observation_to_forward":
                            for start in starts:
                                ids, _, cut, _ = build(arm, int(start))
                                head(ids, cut)
                        elif phase == "prepared_common_width_forward":
                            for ids, cut, _ in fixed[arm]:
                                head(ids, cut)
                        else:
                            for ids, cut, _ in fixed[arm]:
                                head.tap_values(ids, cut)
                        elapsed = perf_counter_ns()-begin
                timing[phase][arm].append(elapsed)
    result = {phase: {"median_ms_per_batch": {arm: median(times)/batches/1e6 for arm, times in costs.items()},
                      "median_targets_per_second": {arm: factor.BATCH*batches*1e9/median(times)
                                                    for arm, times in costs.items()},
                      "paired_ratio_to_raw": {arm: median(a/b for a,b in zip(times, costs["raw"], strict=True))
                                              for arm, times in costs.items()}}
              for phase, costs in timing.items()}
    source.write_json(run / "cpu-cost.json", {
        "cpu": psutil.Process().cpu_affinity(), "threads": torch.get_num_threads(),
        "seed": seed, "batches": batches, "repeats": repeats, "batch_starts": starts.tolist(),
        "targets_per_round": batches*factor.BATCH, "time_ns": timing, "results": result,
        "natural_word_positions": {arm: sum(ids.numel() for ids, _, _ in batch) for arm, batch in natural.items()},
        "common_width_word_positions": factor.WINDOW*factor.BATCH*batches,
        "same_value_tap_error": max_tap_error, "extra_pad_max_logp_change": max_nll_change,
        "training_update_sample": "isolated benchmark with reset fitted parameters; excluded from scientific fits",
        "model_and_image_loading_timed": False,
    })
    print({phase: result[phase]["median_ms_per_batch"] for phase in phases}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu", type=int, required=True)
    parser.add_argument("--run", type=Path, default=factor.RUN)
    args = parser.parse_args()
    psutil.Process().cpu_affinity([args.cpu])
    factor.REFERENCE.history.configure_cpu()
    torch.use_deterministic_algorithms(True)
    cost(args.run)
