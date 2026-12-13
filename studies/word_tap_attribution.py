"""Separate using the byte within a fitted head from fitting a different head."""

import argparse
from pathlib import Path

import numpy as np
import psutil
import torch

import generic_window_data as generic
import generic_window_eval as scoring
import raw_bpe_factor_data as direct
import raw_bpe_factor_eval as archive
import span_hint_eval as paired
import word_tap_eval as evaluation
import word_tap_head as model
import word_tap_inputs as inputs


DATA, ARMS = inputs.DATA, inputs.ARMS


def decompose(values):
    products = {}
    for arm in ARMS:
        complete = values[arm].astype(np.float64)
        disabled = values[f"{arm}-off"].astype(np.float64)
        on = complete - disabled
        fitted = disabled - values["direct"]
        total = complete - values["direct"]
        np.testing.assert_allclose(on + fitted, total, rtol=0, atol=1e-14)
        products.update({f"{arm}-on": on, f"{arm}-weight": fitted, f"{arm}-total": total,
                         f"{arm}-swap-effect": values[f"{arm}-swap"].astype(np.float64) - complete})
    for mode in ("on", "weight", "total"):
        products[f"above-minus-foil-{mode}"] = products[f"above-{mode}"] - products[f"foil-{mode}"]
    products["zero"] = np.zeros_like(products["above-on"])
    return products


def geometry(ctx, packet, info):
    spans = ctx.widths()
    both = info["above"] != direct.PAD
    sizes = {}
    rows = np.arange(len(both))
    for arm in ARMS:
        owners = info[f"{arm}_owner"].clip(min=0)
        token = packet["ids"][rows, owners]
        sizes[arm] = np.where(both, spans[token], 0)
    extremes = {"both_literal": both & (sizes["above"] == 1) & (sizes["foil"] == 1),
                "both_merged": both & (sizes["above"] > 1) & (sizes["foil"] > 1),
                "mixed_length": both & ((sizes["above"] == 1) != (sizes["foil"] == 1))}
    assert sum(int(case.sum()) for case in extremes.values()) == int(both.sum())
    extremes.update({f"{arm}_inside_word": both & (info[f"{arm}_offset"] + 1 < sizes[arm]) for arm in ARMS})
    return {**evaluation.scopes(packet, info), **extremes}


def representation(head, packet, info, arm):
    active = info[arm] != direct.PAD
    rows = np.flatnonzero(active)
    owner = info[f"{arm}_owner"][rows]
    ids = packet["ids"][rows, owner].astype(np.int64)
    values = info[arm][rows].astype(np.int64)
    with torch.no_grad():
        base = head.token.weight[head.lookup[ids]]
        extra = head.token.weight[values]
        total = base + extra
        scale = extra.norm(dim=1) / base.norm(dim=1)
        change = torch.nn.functional.cosine_similarity(base, total, dim=1)
    lengths = head.span[ids].numpy()
    output = {}
    for scope, keep in {"literal": lengths == 1, "merged": lengths > 1}.items():
        if keep.any():
            output[scope] = dict(n=int(keep.sum()), embedding_addition_to_original_norm=np.quantile(scale.numpy()[keep], [.1, .5, .9]).tolist(),
                                 original_vs_updated_cosine=np.quantile(change.numpy()[keep], [.1, .5, .9]).tolist())
    if (lengths == 1).any():
        torch.testing.assert_close(base[lengths == 1], extra[lengths == 1], rtol=0, atol=0)
    return output


def run_case(run, name, *, dense=False):
    registry, old, ancestor, manifests = inputs.frozen(run)
    ctx = direct.context(direct.RUN, name, old)
    packet, info = evaluation.archived_packet(name, registry, old, manifests, dense=dense)
    scopes = geometry(ctx, packet, info)
    size = generic.positions(packet["ids"])["paid"]
    classes = scoring.images_by_class(ancestor, name)
    loc = run / ("dense" if dense else "paired") / name
    receipt = DATA.files.read(loc / "report.json")
    output = run / "attribution" / ("dense" if dense else "main") / name
    output.mkdir(parents=True)
    fitted, frozen, embedding = {}, {}, {}
    for seed in DATA.SEEDS:
        file = DATA.check_path(loc / f"{seed}.npz", receipt["score_shas"][str(seed)])
        with np.load(file, allow_pickle=False) as raw:
            for key in generic.META:
                np.testing.assert_array_equal(packet[key], raw[key])
            values = {k[4:]: raw[k] for k in raw.files if k.startswith("nll_")}
        if dense:
            identity = (info["above_owner"] == info["foil_owner"]) & (info["above"] == info["foil"])
            for arm in ARMS:
                other = next(candidate for candidate in ARMS if candidate != arm)
                for suffix, opts in (("off", {"inject": False}), ("swap", {"address": other})):
                    head = evaluation.load(run, name, seed, ctx, arm, registry, **opts)
                    values[f"{arm}-{suffix}"], positions = scoring.score(head, packet, packet["ids"])
                    assert positions == size
                np.testing.assert_array_equal(values[arm][identity], values[f"{arm}-swap"][identity])
                np.testing.assert_array_equal(values[arm][scopes["absent"]], values[f"{arm}-off"][scopes["absent"]])
        fitted[seed] = decompose(values)
        result = {"direct": values["direct"]}
        embedding[str(seed)] = {}
        if not dense:
            source = archive.training.target(direct.RUN, name, seed)
            checkpoint = archive.owned(source / "model.pt", manifests[direct.RUN])
            original = torch.load(checkpoint, weights_only=True)
            for arm in ARMS:
                head = model.make(ctx, arm, seed).eval()
                head.load_state_dict(original)
                result[arm], positions = scoring.score(head, packet, packet["ids"])
                assert positions == size
                actual = evaluation.load(run, name, seed, ctx, arm, registry)
                embedding[str(seed)][arm] = {"archived_weights": representation(head, packet, info, arm),
                                             "fitted_weights": representation(actual, packet, info, arm)}
            frozen[seed] = result
        DATA.write_arrays(output / f"{seed}.npz", **{key: packet[key] for key in generic.META},
                          **{f"fitted_{key}": value for key, value in fitted[seed].items()},
                          **{f"frozen_{key}": value for key, value in result.items()})
    score_gaps = {name: ("zero", name) for name in next(iter(fitted.values())) if name != "zero"}
    pooled = paired.estimates(scoring.merged(fitted), score_gaps, packet, classes, scopes, 95711)
    old = (paired.estimates(scoring.merged(frozen), {"above-foil": ("foil", "above"),
            "above-direct": ("direct", "above"), "foil-direct": ("direct", "foil")}, packet, classes, scopes, 95712)
           if frozen else None)
    DATA.files.save(output / "report.json", dict(fitted_decomposition=pooled, zero_update_frozen_direct=old,
                    embedding=embedding, actual_positions=size, same_development_images=dense))
    print(name, "dense" if dense else "main", {key: value["delta"] for key, value in pooled["cross"].items()}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=DATA.DATASETS)
    parser.add_argument("--run", type=Path, default=inputs.RUN)
    parser.add_argument("--dense", action="store_true")
    parser.add_argument("--cpu", type=int)
    args = parser.parse_args()
    if args.cpu is not None:
        psutil.Process().cpu_affinity([args.cpu])
    generic.prior.HISTORY.configure_cpu()
    torch.use_deterministic_algorithms(True)
    run_case(args.run, args.dataset, dense=args.dense)
