"""Score the two in-word reads and the archived position/value controls on common targets."""

import argparse
from pathlib import Path

import numpy as np
import psutil
import torch

import generic_window_data as generic
import generic_window_eval as scoring
import paid_anchor_data as paid
import raw_bpe_factor_data as direct
import raw_bpe_factor_eval as archive
import span_hint_data as span
import span_hint_eval as paired
import word_tap_fit as fitting
import word_tap_head as model
import word_tap_inputs as inputs


DATA, ARMS = inputs.DATA, inputs.ARMS
CONTRASTS = {**paired.CONTRASTS, "above-hint": ("hint_above", "above"), "foil-hint": ("hint_foil", "foil"),
             "above-paid": ("paid_above", "above"), "foil-paid": ("paid_foil", "foil")}
INTERVENTIONS = {f"{arm}-{setting}": (arm, f"{arm}-{setting}")
                 for arm in ARMS for setting in ("off", "swap", "half")}
INTERVENTIONS.update({f"{arm}-off-direct": ("direct", f"{arm}-off") for arm in ARMS})


def load(run, name, seed, ctx, arm, registry, *, address=None, inject=True, half=False):
    target = fitting.folder(run, name, seed, arm)
    receipt = DATA.files.read(target / "fit.json")
    board = registry["boards"][f"{name}-train-{seed}"]
    expectation = dict(steps=model.base.TOTAL_STEPS[name], adamw_steps=[model.base.TOTAL_STEPS[name]], parameters=124096,
                       paid=board["positions"]["paid"], targets=board["positions"]["targets"], packet_sha256=board["packet_sha256"],
                       initial_sha256=registry["head_qualification"][name][str(seed)]["initial_sha256"])
    if any(receipt[k] != v for k, v in expectation.items()):
        raise ValueError(f"The fitted checkpoint does not match the registered run: {target}")
    key = "half" if half else "model"
    weights = DATA.check_path(target / f"{key}.pt", receipt[f"{key}_sha256"])
    head = model.make(ctx, address or arm, seed, inject=inject).eval()
    head.load_state_dict(torch.load(weights, weights_only=True))
    return head


def archived_packet(name, registry, old, manifests, *, dense):
    if dense:
        path = archive.owned(direct.RUN / "dense" / name / "packet.npz", manifests[direct.RUN])
        with np.load(path, allow_pickle=False) as load_:
            packet = {key: load_[key] for key in load_.files}
        old_side = archive.owned(paid.RUN / "dense" / name / "side.npz", manifests[paid.RUN])
        with np.load(old_side, allow_pickle=False) as saved:
            for field in generic.META:
                np.testing.assert_array_equal(packet[field], saved[field])
            side = {k: saved[k] for k in set(saved.files) - set(generic.META)}
    else:
        paid_gate = DATA.files.read(archive.owned(paid.RUN / "inputs.json", manifests[paid.RUN]))
        nameplate = registry["boards"][f"{name}-dev"]
        assert old["boards"][f"{name}-dev"]["sha256"] == nameplate["packet_sha256"]
        packet, side = paid.read_case(paid.RUN, name, "dev", paid_gate, direct.RUN, old)
        assert generic.positions(packet["ids"]) == nameplate["positions"]
    return packet, side


def old_scores(name, seed, packet, manifests, *, dense):
    common = f"dense/{name}/{seed}.npz" if dense else f"four-cells/{name}-{seed}.npz"
    values = paired.archived_scores(direct.RUN / common, manifests[direct.RUN], packet)
    for root, label, rel, prefix in ((span.RUN, "hint", f"dense/{name}/{seed}.npz" if dense else f"paired/{name}/{seed}.npz", "nll_"),
                                      (paid.RUN, "paid", f"dense/{name}/{seed}.npz" if dense else f"paired/{name}-{seed}.npz", "")):
        with np.load(archive.owned(root / rel, manifests[root]), allow_pickle=False) as reference:
            for key in generic.META:
                np.testing.assert_array_equal(packet[key], reference[key])
            for key in ("raw", "direct"):
                np.testing.assert_array_equal(values[key], reference[prefix + key])
            values.update({f"{label}_{arm}": reference[prefix + arm] for arm in ARMS})
    return values


def scopes(packet, side):
    active = side["above"] != direct.PAD
    np.testing.assert_array_equal(active, packet["cross"])
    same_word = side["above_owner"] == side["foil_owner"]
    same_byte = side["above"] == side["foil"]
    equal = same_word & same_byte
    return dict(all=np.ones_like(active), cross=active, strong=packet["strong"], distinct=active & ~equal,
                same_word_different_byte=active & same_word & ~same_byte, same_word_same_byte=active & equal,
                separate_words=active & ~same_word, different_bytes=active & ~same_byte, absent=~active)


def assess(run, name, *, dense=False):
    registry, old, previous, manifests = inputs.frozen(run)
    ctx = direct.context(direct.RUN, name, old)
    packet, side = archived_packet(name, registry, old, manifests, dense=dense)
    if dense:
        inputs.check_read({arm: model.make(ctx, arm, DATA.SEEDS[0]) for arm in ARMS}, packet, side)
    note = (paid.RUN / "dense" / name / "report.json") if dense else paid.RUN / "report.json"
    old_positions = DATA.files.read(archive.owned(note, manifests[paid.RUN]))
    if not dense:
        old_positions = old_positions[name]
    paid_positions = old_positions["positions"]
    position = generic.positions(packet["ids"])
    assert position["paid"] == paid_positions["direct"]
    assert paid_positions["above"] == paid_positions["foil"] == position["paid"] + len(packet["rows"])
    classes = scoring.images_by_class(previous, name)
    masks = scopes(packet, side)
    out = run / ("dense" if dense else "paired") / name
    if not all((fitting.folder(run, name, seed, arm) / "fit.json").is_file() for seed in DATA.SEEDS for arm in ARMS):
        raise FileNotFoundError(f"Fitted receipts are required for all seeds and arms before scoring {name}")
    out.mkdir(parents=True, exist_ok=True)
    values, checks = {}, {}
    identical = (side["above_owner"] == side["foil_owner"]) & (side["above"] == side["foil"])
    for seed in DATA.SEEDS:
        estimates = old_scores(name, seed, packet, manifests, dense=dense)
        for arm in ARMS:
            settings = {arm: {}}
            if not dense:
                other = next(a for a in ARMS if a != arm)
                settings.update({f"{arm}-off": {"inject": False}, f"{arm}-swap": {"address": other}, f"{arm}-half": {"half": True}})
            for key, args in settings.items():
                head = load(run, name, seed, ctx, arm, registry, **args)
                estimates[key], physical = scoring.score(head, packet, packet["ids"])
                assert physical == position["paid"]
            if not dense:
                np.testing.assert_array_equal(estimates[arm][identical], estimates[f"{arm}-swap"][identical])
                np.testing.assert_array_equal(estimates[arm][masks["absent"]], estimates[f"{arm}-off"][masks["absent"]])
        values[seed] = estimates
        path = out / f"{seed}.npz"
        arrays = {**{key: packet[key] for key in generic.META}, **{key: side[key] for key in side if key not in generic.META},
                  **{f"nll_{key}": result for key, result in estimates.items()}}
        if path.exists():
            with np.load(path, allow_pickle=False) as saved:
                assert set(saved.files) == set(arrays)
                for key, value in arrays.items():
                    np.testing.assert_array_equal(saved[key], value)
        else:
            DATA.write_arrays(path, **arrays)
        checks[str(seed)] = DATA.digest(path)
        print(name, seed, "dense" if dense else "main", physical, flush=True)
    pairs = CONTRASTS if dense else {**CONTRASTS, **INTERVENTIONS}
    result = paired.summarize(values, packet, classes, masks, pairs)
    result.update(positions=position, references=paid_positions, score_shas=checks,
                  counts={key: int(keep.sum()) for key, keep in masks.items()}, same_images_different_cuts=dense,
                  scored_at=DATA.files.utc())
    DATA.files.save(out / "report.json", result)
    for region in ("all", "cross", "strong", "distinct", "same_word_different_byte"):
        if region in result["seed_mean"]:
            print(region, {key: (item["delta"], item["paired_image_ci95"]) for key, item in result["seed_mean"][region].items()
                           if key in CONTRASTS}, flush=True)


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
    assess(args.run, args.dataset, dense=args.phase == "dense")
