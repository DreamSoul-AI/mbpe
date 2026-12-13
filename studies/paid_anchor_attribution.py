"""Separate an exposed value's fixed-weight effect from the weights learned with it."""

import argparse
from pathlib import Path

import numpy as np
import psutil
import torch

import generic_window_data as generic
import generic_window_eval as evaluation
import paid_anchor_data as inputs
import paid_anchor_eval as scoring
import paid_anchor_fit as fitting
import raw_bpe_factor_data as direct
import raw_bpe_factor_eval as archive


DATA = inputs.DATA


def attribution(values, meta, side, classes, name):
    raw = {key: arr.astype(np.float64) for key, arr in values.items()}
    changes = {}
    for arm in inputs.ARMS:
        changes[f"{arm}-total"] = raw[arm] - raw["direct"]
        changes[f"{arm}-read"] = raw[arm] - raw[f"{arm}-drop"]
        changes[f"{arm}-weight"] = raw[f"{arm}-drop"] - raw["direct"]
    changes["between-total"] = raw["above"] - raw["foil"]
    changes["between-read"] = changes["above-read"] - changes["foil-read"]
    changes["between-weight"] = raw["above-drop"] - raw["foil-drop"]
    for case in (*inputs.ARMS, "between"):
        np.testing.assert_allclose(changes[f"{case}-total"], changes[f"{case}-read"] + changes[f"{case}-weight"], rtol=0, atol=2e-14)
    scopes = scoring.scopes(meta, side)
    if name == "mnist":
        zero = (side["above"] == 0) & (side["foil"] == 0)
        scopes.update(eligible_both_zero=meta["cross"] & zero, eligible_nonzero=meta["cross"] & ~zero)
    report = {}
    for key, keep in scopes.items():
        if not keep.any():
            continue
        null = np.zeros(keep.sum(), dtype=np.float64)
        rows = meta["rows"][keep]
        report[key] = {pair: evaluation.paired.stats(null, diff[keep], rows, classes, 36224) for pair, diff in changes.items()}
    return report


def arr(path):
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def main_values(run, name, seed, meta):
    paired = arr(run / "paired" / f"{name}-{seed}.npz")
    for key in generic.META:
        np.testing.assert_array_equal(meta[key], paired[key])
    result = {key: paired[key] for key in ("direct", *inputs.ARMS)}
    for arm in inputs.ARMS:
        place = fitting.folder(run, name, seed, arm)
        rec = DATA.files.read(place / "score.json")
        values = arr(DATA.check_path(place / "scores.npz", rec["scores_sha256"]))
        np.testing.assert_array_equal(result[arm], values["full"])
        result[f"{arm}-drop"] = values["drop"]
    return result


def dense_values(run, name, seed, ctx, meta, side, output):
    folder = run / "dense" / name
    current = arr(folder / f"{seed}.npz")
    for key in generic.META:
        np.testing.assert_array_equal(current[key], meta[key])
    result = {key: current[key] for key in ("direct", *inputs.ARMS)}
    masked = np.full(len(meta["rows"]), inputs.PAD, dtype=np.uint16)
    for arm in inputs.ARMS:
        values, paid = scoring.score(scoring.load(run, name, seed, ctx, arm), meta, masked)
        cost = DATA.files.read(folder / "report.json")["positions"][arm]
        assert paid == cost
        invalid = side[arm] == inputs.PAD
        np.testing.assert_array_equal(values[invalid], result[arm][invalid])
        result[f"{arm}-drop"] = values
    DATA.write_arrays(output / f"{seed}.npz", **{k: meta[k] for k in DATA.KEYS}, **result)
    return result


def run_one(run, name, *, dense):
    gate, source, old_gate, _, legacy, manifest = inputs.checked(run)
    place = run / "attribution" / name / ("dense" if dense else "main")
    place.mkdir(parents=True)
    if dense:
        prefix = source / "dense" / name
        ancestor = DATA.files.read(archive.owned(prefix / "report.json", manifest))
        file = DATA.check_path(archive.owned(prefix / "packet.npz", manifest), ancestor["packet_sha256"])
        meta = arr(file)
        local = run / "dense" / name
        side = arr(DATA.check_path(local / "side.npz", DATA.files.read(local / "report.json")["side_sha256"]))
        ctx = direct.context(source, name, old_gate)
        results = {s: dense_values(run, name, s, ctx, meta, side, place) for s in DATA.SEEDS}
    else:
        meta, side = inputs.read_case(run, name, "dev", gate, source, old_gate)
        results = {s: main_values(run, name, s, meta) for s in DATA.SEEDS}
    classes = evaluation.images_by_class(legacy, name)
    out = dict(seed_mean=attribution(evaluation.merged(results), meta, side, classes, name),
               by_seed={str(j): attribution(v, meta, side, classes, name) for j, v in results.items()})
    DATA.files.save(place / "report.json", out)
    print(name, "dense" if dense else "main", {k: round(v["delta"], 6) for k, v in out["seed_mean"]["cross"].items()}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=DATA.DATASETS)
    parser.add_argument("--dense", action="store_true")
    parser.add_argument("--cpu", type=int)
    parser.add_argument("--run", type=Path, default=inputs.RUN)
    args = parser.parse_args()
    if args.cpu is not None:
        psutil.Process().cpu_affinity([args.cpu])
    generic.prior.HISTORY.configure_cpu()
    torch.use_deterministic_algorithms(True)
    run_one(args.run, args.dataset, dense=args.dense)
