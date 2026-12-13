"""Evaluate fixed geometry hints against the same original-byte targets and word axis."""

import argparse
from pathlib import Path

import numpy as np
import psutil
import torch

import generic_window_data as generic
import generic_window_eval as evaluation
import raw_bpe_factor_data as direct
import raw_bpe_factor_eval as archive
import span_hint_data as inputs
import span_hint_fit as fitting


DATA, ARMS = inputs.DATA, inputs.ARMS
CONTRASTS = {"above-foil": ("foil", "above"), "above-direct": ("direct", "above"),
             "foil-direct": ("direct", "foil"), "above-raw": ("raw", "above"), "foil-raw": ("raw", "foil")}
DIAGNOSTICS = {f"{arm}-{change}": (arm, f"{arm}-{change}")
               for arm in ARMS for change in ("drop", "swap", "half")}
DIAGNOSTICS.update({f"{arm}-drop-direct": ("direct", f"{arm}-drop") for arm in ARMS})


def fitted(run, source, manifest, registry, name, seed, ctx, arm, *, coordinate=None, gain=fitting.GAIN, half=False):
    path = fitting.folder(run, name, seed, arm)
    receipt = DATA.files.read(path / "fit.json")
    training = registry["boards"][f"{name}-train-{seed}"]
    expected = dict(steps=fitting.base.TOTAL_STEPS[name], paid=training["positions"]["paid"],
                    targets=training["positions"]["targets"], bpe_packet_sha256=training["bpe_packet_sha256"],
                    witness_sha256=training["file_sha256"], gain=fitting.GAIN, parameters=124096,
                    initial_sha256=DATA.digest(fitting.initial(source, manifest, name, seed)))
    if any(receipt[key] != value for key, value in expected.items()) or receipt["adamw_steps"] != [expected["steps"]]:
        raise ValueError(f"The fitted model does not match the registered training contract: {path}")
    key = "half" if half else "model"
    head = fitting.make(ctx, coordinate or arm, seed, gain=gain).eval()
    head.load_state_dict(torch.load(DATA.check_path(path / f"{key}.pt", receipt[f"{key}_sha256"]), weights_only=True))
    return head


def scopes(packet, marks):
    supported = marks["above"] >= 0
    distinct = marks["above"] != marks["foil"]
    return {"all": np.ones(len(supported), dtype=bool), "cross": packet["cross"], "strong": packet["strong"],
            "distinct": distinct, "strong_distinct": packet["strong"] & distinct,
            "coincident": supported & ~distinct, "absent": ~supported}


def estimates(values, contrasts, packet, classes, masks, seed):
    report = {}
    for scope, keep in masks.items():
        if not keep.any():
            continue
        rows = packet["rows"][keep]
        _, class_counts = np.unique(classes[np.unique(rows)], return_counts=True)
        board = {}
        for comparison, (earlier, later) in contrasts.items():
            item = evaluation.paired.stats(values[earlier][keep], values[later][keep], rows, classes, seed)
            if class_counts.max() < 2:
                item.update(paired_image_ci95=None, interval_reason="no class has two participating images")
            board[comparison] = item
        report[scope] = board
    return report


def summarize(values, packet, classes, masks, contrasts):
    by_seed = {str(seed): estimates(group, contrasts, packet, classes, masks, seed) for seed, group in values.items()}
    pooled = estimates(evaluation.merged(values), contrasts, packet, classes, masks, 70130)
    direction = all(board["cross"]["above-foil"]["delta"] < 0 for board in by_seed.values())
    limits = {scope: all(board[scope]["above-raw"]["paired_image_ci95"][1] < evaluation.MARGIN
                         for board in (pooled, *by_seed.values())) for scope in ("all", "cross", "strong")}
    return dict(seed_mean=pooled, by_seed=by_seed, above_over_foil_pass=direction and
                pooled["cross"]["above-foil"]["paired_image_ci95"][1] < 0, above_noninferiority=limits)


def archived_scores(path, manifest, packet):
    with np.load(archive.owned(path, manifest), allow_pickle=False) as old:
        for key in generic.META:
            np.testing.assert_array_equal(packet[key], old[key])
        return {arm: old[arm] for arm in ("raw", "direct")}


def assess(run, name, dense=False):
    registry, source, old_gate, _, previous, manifest = inputs.checked(run)
    ctx = direct.context(source, name, old_gate)
    classes = evaluation.images_by_class(previous, name)
    if dense:
        reference = source / "dense" / name
        old_report = DATA.files.read(archive.owned(reference / "report.json", manifest))
        packet_path = DATA.check_path(archive.owned(reference / "packet.npz", manifest), old_report["packet_sha256"])
        with np.load(packet_path, allow_pickle=False) as old:
            packet = {key: old[key] for key in old.files}
        marks = inputs.witness(ctx, packet, inputs.public_coordinates(ctx))
        output = run / "dense" / name
    else:
        reference = source / "four-cells"
        old_report = DATA.files.read(archive.owned(source / "report.json", manifest))[name]
        packet, marks = inputs.read_case(run, name, "dev", registry, source, old_gate)
        output = run / "paired" / name
    output.mkdir(parents=True, exist_ok=True)
    if not all((fitting.folder(run, name, seed, arm) / "fit.json").is_file() for seed in DATA.SEEDS for arm in ARMS):
        raise FileNotFoundError(f"All four fitted arm receipts are required before scoring {name}")
    costs = inputs.evidence(packet, marks)
    position = costs["positions"]
    assert position == old_report["positions"]["direct"]
    contrasts = {**CONTRASTS, **(DIAGNOSTICS if not dense else {})}
    scores = {}
    receipts = {}
    for seed in DATA.SEEDS:
        old_path = reference / (f"{seed}.npz" if dense else f"{name}-{seed}.npz")
        values = archived_scores(old_path, manifest, packet)
        for arm in ARMS:
            settings = {arm: {}}
            if not dense:
                other = next(option for option in ARMS if option != arm)
                settings.update({f"{arm}-swap": {"coordinate": other}, f"{arm}-drop": {"gain": 0.},
                                 f"{arm}-half": {"half": True}})
            for case, options in settings.items():
                head = fitted(run, source, manifest, registry, name, seed, ctx, arm, **options)
                values[case], paid = evaluation.score(head, packet, packet["ids"])
                assert paid == position["paid"]
            if not dense:
                equal = marks["above"] == marks["foil"]
                absent = marks["above"] < 0
                np.testing.assert_array_equal(values[arm][equal], values[f"{arm}-swap"][equal])
                np.testing.assert_array_equal(values[arm][absent], values[f"{arm}-drop"][absent])
        scores[seed] = values
        result = output / f"{seed}.npz"
        arrays = {**{key: packet[key] for key in generic.META}, **marks,
                  **{f"nll_{key}": value for key, value in values.items()}}
        if result.exists():
            # Resume an interrupted evaluation only if the preserved evidence is exactly reproducible.
            with np.load(result, allow_pickle=False) as previous:
                assert set(previous.files) == set(arrays)
                for key, value in arrays.items():
                    np.testing.assert_array_equal(previous[key], value)
        else:
            DATA.write_arrays(result, **arrays)
        receipts[str(seed)] = DATA.digest(result)
        print(name, seed, "dense" if dense else "main", paid, flush=True)
    masks = scopes(packet, marks)
    report = summarize(scores, packet, classes, masks, contrasts)
    report.update(costs=costs, raw_positions=old_report["positions"]["raw"],
                  counts={scope: int(keep.sum()) for scope, keep in masks.items()}, scores_sha256=receipts,
                  contrast_is_later_minus_earlier=contrasts, same_images_different_targets=dense,
                  registration_sha256=DATA.digest(run / "inputs.json"), scored_at_utc=DATA.files.utc())
    DATA.files.save(output / "report.json", report)
    for key in ("all", "cross", "distinct"):
        print(key, {contrast: report["seed_mean"][key][contrast]["delta"] for contrast in CONTRASTS}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("main", "dense"))
    parser.add_argument("dataset", choices=DATA.DATASETS)
    parser.add_argument("--run", type=Path, default=inputs.RUN)
    parser.add_argument("--cpu", type=int)
    args = parser.parse_args()
    if args.cpu is not None:
        psutil.Process().cpu_affinity([args.cpu])
    generic.prior.HISTORY.configure_cpu()
    torch.use_deterministic_algorithms(True)
    assess(args.run, args.dataset, args.phase == "dense")
