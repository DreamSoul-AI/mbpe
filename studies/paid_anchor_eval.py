"""Score matched anchor arms, geometric ablations, and the same-image dense board."""

import argparse
from pathlib import Path

import numpy as np
import psutil
import torch
from torch.nn import functional as F

import generic_window_data as generic
import generic_window_eval as evaluation
import paid_anchor_data as inputs
import paid_anchor_fit as fitting
import raw_bpe_factor_data as direct
import raw_bpe_factor_eval as archive


DATA, ARMS, PAD, BATCH = inputs.DATA, inputs.ARMS, inputs.PAD, inputs.BATCH
PAIRS = {"above-foil": ("foil", "above"), "above-direct": ("direct", "above"), "foil-direct": ("direct", "foil"),
         "above-raw": ("raw", "above"), "foil-raw": ("raw", "foil")}
INTERVENTIONS = {f"{arm}-{case}": (arm, f"{arm}-{case}")
                 for arm in ARMS for case in ("drop", "swap-value", "swap-coordinate", "swap-both")}


def load(run, name, seed, ctx, learned, *, coordinate=None, half=False):
    loc = fitting.folder(run, name, seed, learned)
    fit = DATA.files.read(loc / "fit.json")
    if fit["steps"] != fitting.base.TOTAL_STEPS[name] or fit["adamw_steps"] != [fit["steps"]]:
        raise ValueError("The anchor fit did not reach its declared update budget")
    key = "half" if half else "model"
    path = DATA.check_path(loc / f"{key}.pt", fit[f"{key}_sha256"])
    head = fitting.make(ctx, coordinate or learned, seed).eval()
    head.load_state_dict(torch.load(path, weights_only=True))
    return head


@torch.no_grad()
def score(head, packet, side_value):
    n = len(packet["rows"])
    out = np.empty(n, dtype=np.float32)
    consumed = 0
    for begin in range(0, n, BATCH):
        ids, cut, label, paid = fitting.batch(packet, side_value, begin)
        out[begin:begin + BATCH] = F.cross_entropy(head(ids, cut), label, reduction="none").numpy()
        consumed += paid
    if not np.isfinite(out).all():
        raise FloatingPointError("A calibrated anchor model returned nonfinite original-byte NLL")
    return out, consumed


def scopes(meta, side):
    actual = side["above"] != PAD
    different = side["above"] != side["foil"]
    inside_merge = side["above_span"] > 1
    return dict(all=np.ones(len(actual), dtype=bool), cross=meta["cross"], strong=meta["strong"],
                no_anchor=~actual, distinct_values=actual & different, equal_values=actual & ~different,
                above_merged=actual & inside_merge, above_literal=actual & ~inside_merge,
                above_not_endpoint=actual & (side["above_offset"] < side["above_span"] - 1))


def stats(scores, pairs, meta, classes, side, seed):
    conditions = scopes(meta, side)
    results = {}
    for group, keep in conditions.items():
        if not keep.any():
            continue
        owners = np.unique(meta["rows"][keep])
        _, counts = np.unique(classes[owners], return_counts=True)
        results[group] = {}
        for pair, (a, b) in pairs.items():
            item = evaluation.paired.stats(scores[a][keep], scores[b][keep], meta["rows"][keep], classes, seed)
            if counts.max() < 2:
                item["paired_image_ci95"] = None
                item["interval_reason"] = "no class contains two eligible images to resample"
            results[group][pair] = item
    return results


def summarize(seeds, packet, side, classes):
    case = {str(seed): stats(group, PAIRS, packet, classes, side, seed) for seed, group in seeds.items()}
    pooled = stats(evaluation.merged(seeds), PAIRS, packet, classes, side, 85188)
    direction = all(results["cross"]["above-foil"]["delta"] < 0 for results in case.values())
    established = direction and pooled["cross"]["above-foil"]["paired_image_ci95"][1] < 0
    limits = {scope: all(board[scope]["above-raw"]["paired_image_ci95"][1] < 0.01
                       for board in (pooled, *case.values())) for scope in ("all", "cross", "strong")}
    return dict(by_seed=case, seed_mean=pooled, added_value_primary_pass=established, above_noninferiority=limits)


def historic(source, old, manifest, name, seed, packet, gate, run):
    direct_loc = archive.training.target(source, name, seed)
    old_fit = DATA.files.read(archive.owned(direct_loc / "fit.json", manifest))
    for arm in ARMS:
        loc = fitting.folder(run, name, seed, arm)
        reported = DATA.files.read(loc / "fit.json")
        ordered = gate["boards"][f"{name}-train-{seed}"]
        assert reported["initial_sha256"] == old_fit["initial_sha256"]
        assert reported["steps"] == old_fit["steps"] and reported["targets"] == old_fit["targets"]
        assert reported["base_packet_sha256"] == old_fit["role_sha256"] == ordered["direct_packet_sha256"]
        assert reported["side_packet_sha256"] == ordered["file_sha256"]
        assert reported["paid"] == old_fit["paid"] + reported["targets"]
    scores = archive.owned(source / "four-cells" / f"{name}-{seed}.npz", manifest)
    with np.load(scores, allow_pickle=False) as item:
        for field in generic.META:
            np.testing.assert_array_equal(packet[field], item[field])
        original = {arm: item[arm] for arm in ("raw", "direct")}
    baseline = evaluation.read_scores(old, name, seed, packet, ("raw",))
    p = DATA.files.read(archive.owned(direct_loc / "score.json", manifest))
    data_path = archive.owned(direct_loc / "scores.npz", manifest)
    with np.load(DATA.check_path(data_path, p["scores_sha256"]), allow_pickle=False) as file:
        np.testing.assert_array_equal(original["raw"], baseline["raw-full"])
        np.testing.assert_array_equal(original["direct"], file["full"])
        return original, {"raw-half": baseline["raw-half"], "direct-half": file["half"]}


def score_main(run):
    gate, source, old_gate, old, legacy, manifest = inputs.checked(run)
    destination = run / "paired"
    destination.mkdir()
    report = {}
    positions = DATA.files.read(archive.owned(source / "report.json", manifest))
    for name in DATA.DATASETS:
        ctx = direct.context(source, name, old_gate)
        packet, side = inputs.read_case(run, name, "dev", gate, source, old_gate)
        classes = evaluation.images_by_class(legacy, name)
        n = len(packet["rows"])
        null = np.full(n, PAD, dtype=np.uint16)
        equal = side["above"] == side["foil"]
        seed_scores, diagnostics, half_all = {}, {}, {}
        spend = gate["boards"][f"{name}-dev"]["positions"]["with_anchor"]
        for seed in DATA.SEEDS:
            seed_scores[seed], half_all[seed] = historic(source, old, manifest, name, seed, packet, gate, run)
            diagnostics[seed] = {}
            for arm in ARMS:
                other = "foil" if arm == "above" else "above"
                heads = {k: load(run, name, seed, ctx, arm, coordinate=k) for k in ARMS}
                options = {"full": (heads[arm], side[arm]), "drop": (heads[arm], null),
                           "swap-value": (heads[arm], side[other]), "swap-coordinate": (heads[other], side[arm]),
                           "swap-both": (heads[other], side[other]),
                           "half": (load(run, name, seed, ctx, arm, half=True), side[arm])}
                results, paid = {}, {}
                for label, (head, values) in options.items():
                    results[label], paid[label] = score(head, packet, values)
                assert set(paid.values()) == {spend}
                np.testing.assert_array_equal(results["full"][equal], results["swap-value"][equal])
                np.testing.assert_array_equal(results["swap-coordinate"][equal], results["swap-both"][equal])
                seed_scores[seed][arm] = results["full"]
                diagnostics[seed].update({f"{arm}-{key}": values for key, values in results.items()})
                diagnostics[seed][arm] = results["full"]
                half_all[seed][f"{arm}-half"] = results["half"]
                case = fitting.folder(run, name, seed, arm)
                file = case / "scores.npz"
                DATA.write_arrays(file, **{key: packet[key] for key in DATA.KEYS}, **results)
                DATA.files.save(case / "score.json", dict(scores_sha256=DATA.digest(file), paid=paid, targets=n))
            DATA.write_arrays(destination / f"{name}-{seed}.npz", **{k: packet[k] for k in generic.META},
                              **seed_scores[seed], **half_all[seed])
        result = summarize(seed_scores, packet, side, classes)
        result["interventions"] = stats(evaluation.merged(diagnostics), INTERVENTIONS, packet, classes, side, 52624)
        half = {label: (f"{a}-half", f"{b}-half") for label, (a, b) in PAIRS.items()}
        result["half_step"] = stats(evaluation.merged(half_all), half, packet, classes, side, 38121)
        costs = positions[name]["positions"]
        result["positions"] = dict(raw=costs["raw"]["paid"], direct=costs["direct"]["paid"], above=spend, foil=spend)
        result["counts"] = {key: int(keep.sum()) for key, keep in scopes(packet, side).items()}
        report[name] = result
        print(name, result["added_value_primary_pass"], result["above_noninferiority"],
              {k: round(v["delta"], 6) for k, v in result["seed_mean"]["cross"].items()}, flush=True)
    DATA.files.save(run / "report.json", report)


def score_dense(run, name):
    gate, source, old_gate, _, legacy, manifest = inputs.checked(run)
    ctx = direct.context(source, name, old_gate)
    language = source / "dense" / name
    before = DATA.files.read(archive.owned(language / "report.json", manifest))
    path = DATA.check_path(archive.owned(language / "packet.npz", manifest), before["packet_sha256"])
    with np.load(path, allow_pickle=False) as saved:
        packet = {field: saved[field] for field in saved.files}
    side = inputs.auxiliary(ctx, packet["ids"], packet)
    cost = inputs.paid_from_stream(packet["ids"], side["above"] != PAD)
    assert cost["paid"] == before["positions"]["direct"]["paid"]
    loc = run / "dense" / name
    loc.mkdir(parents=True)
    DATA.write_arrays(loc / "side.npz", **{k: packet[k] for k in generic.META}, **side)
    classes = evaluation.images_by_class(legacy, name)
    by_seed = {}
    for seed in DATA.SEEDS:
        path = archive.owned(language / f"{seed}.npz", manifest)
        with np.load(path, allow_pickle=False) as previous:
            for key in generic.META:
                np.testing.assert_array_equal(packet[key], previous[key])
            result = {arm: previous[arm] for arm in ("raw", "direct")}
        for arm in ARMS:
            head = load(run, name, seed, ctx, arm)
            result[arm], spend = score(head, packet, side[arm])
            assert spend == cost["with_anchor"]
        by_seed[seed] = result
        DATA.write_arrays(loc / f"{seed}.npz", **{key: packet[key] for key in generic.META}, **result)
        print(name, seed, cost["with_anchor"], flush=True)
    final = summarize(by_seed, packet, side, classes)
    final["positions"] = {"raw": before["positions"]["raw"]["paid"], "direct": cost["paid"],
                          "above": cost["with_anchor"], "foil": cost["with_anchor"]}
    final["counts"] = {key: int(keep.sum()) for key, keep in scopes(packet, side).items()}
    final["side_sha256"] = DATA.digest(loc / "side.npz")
    DATA.files.save(loc / "report.json", final)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("main", "dense"))
    parser.add_argument("--run", type=Path, default=inputs.RUN)
    parser.add_argument("--dataset", choices=DATA.DATASETS)
    parser.add_argument("--cpu", type=int)
    args = parser.parse_args()
    if args.cpu is not None:
        psutil.Process().cpu_affinity([args.cpu])
    generic.prior.HISTORY.configure_cpu()
    torch.use_deterministic_algorithms(True)
    if args.phase == "main":
        score_main(args.run)
    elif args.dataset is not None:
        score_dense(args.run, args.dataset)
    else:
        parser.error("An explicit dataset is required for the dense evaluation")
