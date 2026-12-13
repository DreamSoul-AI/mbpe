"""Replay precisely the same words and raw taps with the frozen integer kernel."""

import argparse
from dataclasses import replace
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import numpy as np
import psutil
import torch

import independent_window_source as source
import kmnist_window_factor as factor
from kmnist_window_factor_score import score_paths
import mnist_window_cold_codec as native


def direct_routes(routes):
    left, selected, relative, ranges, slots = routes
    plain = []
    left = np.full_like(left, -1)
    selected = np.full_like(selected, -1)
    ranges = np.zeros_like(ranges)
    for cut, points in enumerate(relative[factor.WINDOW:], factor.WINDOW):
        offsets = np.unique(points[(points >= 0) & (points < factor.TAIL)])
        selected[cut, :len(offsets)] = offsets
        ranges[cut, 0] = len(plain)
        for tap, point in enumerate(points, 1):
            if 0 <= point < factor.TAIL:
                plain.append(int(np.searchsorted(offsets, point)))
            ranges[cut, tap] = len(plain)
    return left, selected, relative, ranges, np.asarray(plain, dtype=slots.dtype)


@torch.inference_mode()
def measure(run, output):
    protocol = factor.protocol_for(run)
    dictionary = factor.dictionaries()
    seed = factor.SEEDS[0]
    panels = {arm: factor.load_panel(run, protocol, "dev", arm) for arm in factor.ARMS}
    raw = panels["raw"]
    groups, _ = source.open_roles(factor.OLDER, witness=factor.OLDER / "independent-admission.json")
    images = groups["dev"][:, factor.REFERENCE.tiled(factor.TILE)[0]]
    library = native.RUN / native.LIBRARY
    fingerprint = source.metadata(native.RUN / "artifact-sha256.json")[library.as_posix()]
    factor.checked_file(Path("."), library, fingerprint)

    kernels, setup = {}, {}
    for arm in factor.ARMS[1:]:
        start = perf_counter_ns()
        fast = native.Kernel.create(library, dictionary["diff"] if arm == "left" else dictionary[arm])
        if arm == "direct":
            fast = replace(fast, routes=direct_routes(fast.routes))
        if arm == "left":
            ranks, products, ids, widths, words = fast.rules
            fast = replace(fast, rules=(np.full_like(ranks, native.NO_RANK), products, ids, widths, words))
        kernels[arm] = fast
        setup[arm] = {"ns": perf_counter_ns()-start, **fast.shared_bytes}
    reference, accelerated = {}, {}
    for arm in factor.ARMS:
        path, _, _ = score_paths(run, protocol, seed, arm)
        state = torch.load(path, weights_only=True)
        model = factor.model_for(arm, seed, dictionary[arm]).eval()
        model.load_state_dict(state)
        reference[arm] = model
        optimized = model if arm == "raw" else native.ColdReadout(dictionary[arm]).eval()
        optimized.load_state_dict(state)
        accelerated[arm] = optimized

    def build(arm, start):
        sl = slice(start, start+factor.BATCH)
        cuts = raw["cuts"][sl]
        observed = factor.REFERENCE.visible(images, raw["rows"][sl], cuts)
        if arm == "raw":
            tokens, lengths = factor.CODECS.pack(factor.CODECS.encode(observed, cuts, arm))
            taps = None
        else:
            tokens, lengths, taps = kernels[arm].block(observed, cuts)
        ids, lengths, cuts, _ = factor.prior.WINDOW_STUDY.tensor_batch(
            {"ids": tokens, "lengths": lengths, "cuts": cuts, "labels": raw["labels"][sl]}, 0)
        return ids, lengths, cuts, None if taps is None else torch.from_numpy(taps.astype(np.int64))

    def forward(arm, ids, cuts, taps):
        model = accelerated[arm]
        if arm == "raw":
            return model(ids, cuts)
        model.block_taps = taps
        try:
            return model(ids, cuts)
        finally:
            model.block_taps = None

    max_error = {arm: 0. for arm in factor.ARMS}
    for arm in factor.ARMS:
        for start in range(0, len(raw["rows"]), factor.BATCH):
            ids, lengths, cuts, taps = build(arm, start)
            expect = factor.prior.WINDOW_STUDY.tensor_batch(panels[arm], start)
            for got, want in zip((ids, lengths, cuts), expect[:3], strict=True):
                torch.testing.assert_close(got, want, rtol=0, atol=0)
            if taps is not None:
                torch.testing.assert_close(taps, reference[arm].tap_values(ids, cuts), rtol=0, atol=0)
            actual = forward(arm, ids, cuts, taps)
            expected = reference[arm](ids, cuts)
            torch.testing.assert_close(actual, expected, rtol=0, atol=2e-6)
            max_error[arm] = max(max_error[arm], (actual-expected).abs().max().item())
    batches, repeats = 96, 16
    starts = np.linspace(0, len(raw["rows"])//factor.BATCH-1, batches, dtype=int)*factor.BATCH
    durations = {arm: [] for arm in factor.ARMS}
    words = {arm: sum(factor.prior.WINDOW_STUDY.tensor_batch(panels[arm], int(j))[0].numel() for j in starts)
             for arm in factor.ARMS}
    for repeat in range(repeats):
        shift = repeat % len(factor.ARMS)
        for arm in factor.ARMS[shift:] + factor.ARMS[:shift]:
            begin = perf_counter_ns()
            for start in starts:
                ids, _, cuts, taps = build(arm, int(start))
                forward(arm, ids, cuts, taps)
            durations[arm].append(perf_counter_ns()-begin)
    ratio = {arm: median(a/b for a,b in zip(times, durations["raw"], strict=True))
             for arm, times in durations.items()}
    result = {"seed": seed, "library_sha256": fingerprint, "batches_per_round": batches, "repeats": repeats,
              "positions_per_round": words, "actual_targets_verified": len(raw["rows"]), "max_logp_error": max_error,
              "verified_exact": ("word IDs", "actual right-pad widths", "decoded tap values"),
              "setup_outside_clock": setup, "ns_per_round": durations,
              "median_ms_per_batch": {arm: median(times)/batches/1e6 for arm, times in durations.items()},
              "paired_ratio_to_raw": ratio, "cpu": psutil.Process().cpu_affinity(), "threads": torch.get_num_threads()}
    source.write_json(output, result)
    print(result, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu", type=int, required=True)
    parser.add_argument("--run", type=Path, default=factor.RUN)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    psutil.Process().cpu_affinity([args.cpu])
    factor.REFERENCE.history.configure_cpu()
    torch.use_deterministic_algorithms(True)
    measure(args.run, args.output or args.run / "native-cost.json")
