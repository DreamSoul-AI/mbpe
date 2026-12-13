"""Verify the generic head on the remaining already registered cuts of the same images."""

import argparse
from pathlib import Path

import numpy as np
import psutil
import torch

import fixed_position_long_dense as archive
import generic_window_data as inputs
import generic_window_eval as evaluation


DATA = inputs.DATA
ARMS = ("raw", "bpe", "delta", "tail")
PAIRS = {"bpe-raw": ("raw", "bpe"), "delta-raw": ("raw", "delta"), "bpe-delta": ("delta", "bpe"),
         "raw-mask": ("raw", "raw-mask"), "bpe-mask": ("bpe", "bpe-mask"), "delta-mask": ("delta", "delta-mask"),
         "raw-fitted-tail": ("raw", "tail"), "bpe-fitted-tail": ("bpe", "tail")}


def remaining(previous, name):
    folder = previous / "dense-remainder"
    receipt = DATA.files.read(folder / "frozen.json")
    DATA.check_path(previous / "gate.json", receipt["primary_gate_sha256"])
    old = receipt["results"][name]
    path = DATA.check_path(folder / f"{name}.npz", old["sha256"])
    with np.load(path, allow_pickle=False) as contents:
        meta = {key: contents[key] for key in inputs.META}
        raw, bpe = (contents[key] for key in ("raw-ids", "short-ids"))
    primary, _, _ = inputs.panel(previous, name, "dev")
    location, protocol, _ = inputs.source(previous)
    images, _ = inputs.prior.frozen_inputs(name, "dev", location, protocol)
    expected = archive.remaining(name, location, images, primary)
    for key, value in meta.items():
        np.testing.assert_array_equal(value, expected[key])
    for offset in range(0, len(raw), DATA.CHUNK):
        region = slice(offset, offset + DATA.CHUNK)
        observed = inputs.prior.CODECS.windows(images, meta["rows"][region], meta["cuts"][region])
        np.testing.assert_array_equal(raw[region], observed)
    return meta, {"raw": raw, "bpe": bpe, "tail": raw[:, -inputs.TAIL:]}, old["sha256"]


def evaluate(run, name, previous):
    output = run / "dense" / name
    output.mkdir(exist_ok=False, parents=True)
    meta, streams, digest = remaining(previous, name)
    ctx = inputs.prior.context(name)
    classes = evaluation.images_by_class(previous, name)
    streams["delta"] = inputs.unmerged(ctx, streams["raw"], meta["cuts"], streams["bpe"])
    costs = {arm: inputs.positions(stream) for arm, stream in streams.items()}
    by_seed = {}
    for seed in DATA.SEEDS:
        case = {}
        for arm in ARMS:
            head = evaluation.load_head(run, name, seed, arm, ctx)
            case[arm], paid = evaluation.score(head, meta, streams[arm])
            assert paid == costs[arm]["paid"]
            if arm != "tail":
                case[f"{arm}-mask"], masked_paid = evaluation.score(head, meta, streams[arm], mask_old=True)
                assert paid == masked_paid
            print(name, seed, arm, paid, flush=True)
        by_seed[seed] = case
        DATA.write_arrays(output / f"{seed}.npz", **meta, **case)
    report = dict(source_sha256=digest, costs=costs,
                  by_seed={str(seed): evaluation.summarize(values, PAIRS, meta, classes, seed)
                           for seed, values in by_seed.items()},
                  seed_mean=evaluation.summarize(evaluation.merged(by_seed), PAIRS, meta, classes, 94109),
                  score_shas={str(seed): DATA.digest(output / f"{seed}.npz") for seed in DATA.SEEDS})
    DATA.files.save(output / "report.json", report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=DATA.DATASETS)
    parser.add_argument("--run", type=Path, default=inputs.RUN)
    parser.add_argument("--cpu", type=int)
    args = parser.parse_args()
    if args.cpu is not None:
        psutil.Process().cpu_affinity([args.cpu])
    inputs.prior.HISTORY.configure_cpu()
    torch.use_deterministic_algorithms(True)
    previous, _ = inputs.qualified(args.run)
    evaluate(args.run, args.dataset, previous)


if __name__ == "__main__":
    main()
