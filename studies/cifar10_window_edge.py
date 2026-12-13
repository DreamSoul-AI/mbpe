"""Explain a localized frozen-BPE NLL difference on the original development panel."""

import argparse
from collections import defaultdict
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn.functional import nll_loss

import cifar10_window_coverage as previous
import cifar10_window_coverage_checks as checks


RUN = Path("tmp/2026-11-30-cifar10-window-edge")
PRIOR = previous.RUN
ARMS, SEEDS = previous.ARMS[1:], previous.SEEDS
rules, codecs, history, study = previous.rules, previous.codecs, previous.history, previous.study
window, BATCH = study.window, study.BATCH
MODES = ("full", "drop_above", "zero_pool", "both")
SCORE_LIMIT = 35 * 60


def prior_groups():
    archived = history.read_json(PRIOR/"artifact-sha256.json")
    sources = sorted(PRIOR.glob("frozen-group-*.npz"))
    if len(sources) != 8:
        raise ValueError("The previous eight complete 50-image groups are required")
    for path in sources:
        if history.digest_file(path) != archived[path.as_posix()]:
            raise ValueError(f"Previous prediction archive changed: {path}")
    weights = history.read_json(rules.PRIOR/"artifact-sha256.json")
    for seed in SEEDS:
        path = rules.PRIOR/f"diff-{seed}/checkpoint.pt"
        if history.digest_file(path) != weights[path.as_posix()]:
            raise ValueError("A frozen model checkpoint changed")
    return sources


def neighbors(cuts):
    taps, channel, y, x = (value.numpy() for value in history.layout())
    above = taps[cuts, window.routing.ABOVE]
    cross = cuts-above == 186
    observed = above[cross]
    target = cuts[cross]
    np.testing.assert_array_equal(channel[target], channel[observed])
    np.testing.assert_array_equal(x[target], x[observed])
    np.testing.assert_array_equal(y[target]-1, y[observed])
    public = np.empty((3, 32, 32), dtype=np.int64)
    public[channel, y, x] = np.arange(codecs.GRID)
    sibling = np.zeros_like(cuts)
    sibling[cross] = public[channel[observed], y[observed], x[observed]^1]
    first = cuts-codecs.WINDOW
    relative = np.where(cross, above-first, 0)
    sibling = np.where(cross, sibling-first, 0)
    if not ((sibling[cross] >= 0) & (sibling[cross] < codecs.OLD)).all():
        raise ValueError("The horizontal control must be an observed older byte")
    return cross, relative, sibling


def span_owner(ids, dictionary, relative, sibling):
    alphabet = np.zeros(codecs.PAD+1, dtype=np.int16)
    alphabet[:256] = 1
    for symbol, word in dictionary.items():
        alphabet[symbol] = len(word)
    widths = alphabet[ids]
    ends = np.cumsum(widths, axis=1, dtype=np.int16)
    if not (ends[:, -1] == codecs.WINDOW).all():
        raise ValueError("An input stream does not expand to the observed window")
    rows = np.arange(len(ids))
    owner = (ends <= relative[:, None]).sum(1)
    sibling_owner = (ends <= sibling[:, None]).sum(1)
    stop = ends[rows, owner]
    start = stop-widths[rows, owner]
    return ids[rows, owner], start, stop, owner == sibling_owner


def target_pairs(packet):
    changed = packet["changed"]
    length, paid = packet["length-frequency"], packet["paid-frequency"]
    eligible = (changed & packet["cross"] & (length == packet["length-coverage"])
                & (paid == packet["paid-coverage"]))
    groups = defaultdict(lambda: ([], []))
    for i in np.flatnonzero(eligible):
        key = (packet["rows"][i], packet["cuts"][i] % codecs.BLOCK, packet["above-changed"][i],
               length[i]//8, paid[i]//8)
        groups[key][int(packet["edge"][i])].append(i)
    strong, low = [], []
    for controls, cases in groups.values():
        count = min(len(controls), len(cases))
        strong.extend(cases[:count])
        low.extend(controls[:count])
    return np.array(strong, dtype=np.int64), np.array(low, dtype=np.int64)


def prepare_group(path, encoders, images, geometry, selected, new_tokens):
    frozen = history.read_pack(path)
    rows, cuts, labels = (frozen[name] for name in ("rows", "cuts", "labels"))
    if not np.isin(rows, selected).all() or (cuts[1:] < cuts[:-1]).sum() != len(np.unique(rows))-1:
        raise ValueError("The batch is outside the frozen role or no longer ascending per image")
    np.testing.assert_array_equal(labels, images[rows, cuts])
    visible = codecs.windows(images, rows, cuts)
    cross, above, sibling = neighbors(cuts)
    edge = cross & (np.abs(visible[np.arange(len(rows)), above].astype(np.int16)
                          - visible[np.arange(len(rows)), sibling].astype(np.int16)) >= 33)
    np.testing.assert_array_equal(edge, frozen["edge"])
    packet = {"rows": rows, "cuts": cuts, "labels": labels, "cross": cross, "edge": edge,
              "above": above, "sibling": sibling}
    data = {}
    for arm in ARMS:
        data[arm] = previous.encode(visible, rows, cuts, labels, encoders[arm], geometry)
        ids, lengths = (data[arm][key] for key in ("ids", "lengths"))
        shape = frozen[f"shape-{arm}"]
        np.testing.assert_array_equal(lengths, frozen[f"lengths-{arm}"])
        np.testing.assert_array_equal(shape[:, 0], BATCH)
        np.testing.assert_array_equal(shape[:, 1], lengths.reshape(-1, BATCH).max(1))
        packet[f"ids-{arm}"], packet[f"length-{arm}"] = ids, lengths
        packet[f"paid-{arm}"] = np.repeat(shape[:, 1], BATCH)
        owner, start, stop, same = span_owner(ids, encoders[arm].words, above, sibling)
        for key, value in (("owner", owner), ("start", start), ("stop", stop), ("same-control-owner", same)):
            packet[f"{key}-{arm}"] = value
        packet[f"new-above-{arm}"] = cross & np.isin(owner, new_tokens[arm])
        packet[f"interior-{arm}"] = cross & (start < above)
        for seed in SEEDS:
            packet[f"full-{arm}-{seed}"] = frozen[f"{arm}-{seed}"]
    packet["changed"] = previous.different(data["frequency"], data["coverage"])
    np.testing.assert_array_equal(packet["changed"], frozen["different-frequency"])
    packet["above-changed"] = cross & np.any(
        [packet[f"{key}-coverage"] != packet[f"{key}-frequency"] for key in ("owner", "start", "stop")], axis=0)
    strong, low = target_pairs(packet)
    packet["match-strong"], packet["match-low"] = strong, low
    return packet


def delta(packet, mode):
    return np.stack([packet[f"{mode}-coverage-{seed}"].astype(np.float64) - packet[f"{mode}-frequency-{seed}"]
                     for seed in SEEDS])


def average_effect(values, rows, classes):
    return window.subset_delta(values, np.zeros_like(values), rows, np.ones(len(rows), bool), classes)


def scope(values, rows, keep, classes, length, paid):
    if not keep.any():
        return {"targets": 0}
    selected = values[:, keep]
    distinct = rows[keep]
    mean = selected.mean(0)
    return {"targets": len(mean), "images": len(np.unique(distinct)),
            "per_target": float(mean.mean()), "contribution": float(mean.sum()/len(rows)),
            "nll_sum": float(mean.sum()), "active_delta": int(length[keep].sum()),
            "padded_delta": int(paid[keep].sum()),
            "conditional_image_delta": average_effect(mean, distinct, classes),
            "by_seed_mean": {seed: float(x.mean()) for seed, x in zip(SEEDS, selected, strict=True)}}


def concentration(values, rows):
    counts = np.bincount(rows)
    contributions = np.bincount(rows, weights=values.mean(0), minlength=len(counts))
    emitted = np.flatnonzero(counts)
    order = emitted[np.argsort(-np.abs(contributions[emitted]), kind="stable")]
    trimmed = order[:int(np.ceil(.05*len(emitted)))]
    keep = ~np.isin(rows, trimmed)
    total = np.abs(contributions).sum()
    return {"images": len(emitted), "trimmed_images": len(trimmed), "left_targets": int(keep.sum()),
            "max_five_percent_absolute_share": float(np.abs(contributions[trimmed]).sum()/total) if total else 0.,
            "mean_without_max_5pct": float(values[:, keep].mean()),
            "positive_image_count": int(np.count_nonzero(contributions > 0)),
            "negative_image_count": int(np.count_nonzero(contributions < 0))}


def partitions(packet, values, classes):
    rows, cross, edge = (packet[key] for key in ("rows", "cross", "edge"))
    length = packet["length-coverage"] - packet["length-frequency"]
    paid = packet["paid-coverage"] - packet["paid-frequency"]
    totals = {"all": np.ones(len(rows), bool), "strong": edge, "cross_other": cross & ~edge,
              "other": ~cross}
    outcome = {key: scope(values, rows, mask, classes, length, paid) for key, mask in totals.items()}
    if sum(outcome[key]["padded_delta"] for key in ("strong", "cross_other", "other")) != int(paid.sum()):
        raise ValueError("Actual batch positions do not add across the primary partition")
    np.testing.assert_allclose(sum(outcome[key]["nll_sum"] for key in ("strong", "cross_other", "other")),
                               values.mean(0).sum(), atol=1e-10, rtol=0)
    new_f, new_c = (packet[f"new-above-{arm}"] for arm in ARMS)
    owner = packet["above-changed"]
    ownership = {"owner_shared": ~owner, "owner_changed_no_new": owner & ~(new_f | new_c),
                 "new_frequency_only": owner & new_f & ~new_c, "new_coverage_only": owner & new_c & ~new_f,
                 "new_both": owner & new_c & new_f}
    outcome["strong_changed"] = scope(values, rows, edge & packet["changed"], classes, length, paid)
    outcome["by_above_word"] = {group: {key: scope(values, rows, mask & condition, classes, length, paid)
                               for key, condition in ownership.items()}
                               for group, mask in {"strong": edge, "cross_other": cross & ~edge}.items()}
    outcome["edge_by_active_delta"] = {key: scope(values, rows, edge & condition, classes, length, paid)
                                      for key, condition in {"saved": length < 0, "equal": length == 0,
                                                             "extra": length > 0}.items()}
    outcome["edge_by_paid_delta"] = {key: scope(values, rows, edge & condition, classes, length, paid)
                                    for key, condition in {"saved": paid < 0, "equal": paid == 0,
                                                           "extra": paid > 0}.items()}
    outcome["strong_concentration"] = concentration(values[:, edge], rows[edge])
    return outcome


def merge_part(packets, keys):
    return {name: np.concatenate([p[name] for p in packets]) for name in keys}


def matched_result(packets, modes, classes):
    result = {}
    for mode in modes:
        strong, low, rows, owners = [], [], [], []
        active, padded, active_low, padded_low = [], [], [], []
        for p in packets:
            hi, lo = p["match-strong"], p["match-low"]
            values = delta(p, mode)
            strong.append(values[:, hi])
            low.append(values[:, lo])
            np.testing.assert_array_equal(p["rows"][hi], p["rows"][lo])
            rows.append(p["rows"][hi])
            owners.append(p["above-changed"][hi])
            active.append(p["length-frequency"][hi])
            padded.append(p["paid-frequency"][hi])
            active_low.append(p["length-frequency"][lo])
            padded_low.append(p["paid-frequency"][lo])
        rows = np.concatenate(rows)
        if not len(rows):
            raise ValueError("No supported matched edge controls at equal actual widths")
        cases, controls = (np.concatenate(x, axis=1) for x in (strong, low))
        changed = np.concatenate(owners)
        result[mode] = {"pairs": len(rows), "images": len(np.unique(rows)), "actual_same_width_across_arms": True,
                        "between_edge_and_control_lengths": [float(np.concatenate(active).mean()),
                                                             float(np.concatenate(active_low).mean())],
                        "between_edge_and_control_padded": [float(np.concatenate(padded).mean()),
                                                            float(np.concatenate(padded_low).mean())]}
        for name, sample in (("strong", cases), ("control", controls), ("interaction", cases-controls)):
            result[mode][name] = {"all": average_effect(sample.mean(0), rows, classes),
                                  "per_target_delta": float(sample.mean()),
                                  "by_seed": {seed: average_effect(sample[index], rows, classes)["mean_image_delta"]
                                              for index, seed in enumerate(SEEDS)}}
            for label, subset in (("owner_shared", ~changed), ("owner_changed", changed)):
                if subset.any():
                    result[mode][name][label] = {"targets": int(subset.sum()),
                        "paired": average_effect(sample.mean(0)[subset], rows[subset], classes)}
        result[mode]["strong_concentration"] = concentration(cases, rows)
    return result


def pack_report(run, packets, classes):
    keys = ("rows", "cross", "edge", "changed", "above-changed",
            *(f"{name}-{arm}" for arm in ARMS for name in ("length", "paid", "new-above")))
    merged = merge_part(packets, keys)
    natural = np.concatenate([delta(p, "full") for p in packets], axis=1)
    book = partitions(merged, natural, classes)
    matched = matched_result(packets, ("full",), classes)
    history.save_json(run/"contributions.json", book)
    history.save_json(run/"matches.json", matched)
    history.event("window_edge.partition_complete", targets=len(merged["rows"]),
                  matches=matched["full"]["pairs"], images=matched["full"]["images"])


def prepare(run):
    locked, classes, images, geometry, encoders = checks.context(PRIOR)
    selected = locked["selected_rows"]
    new = {arm: [item["id"] for item in checks.roster(locked, arm)] for arm in ARMS}
    sources = prior_groups()
    output, tokens = [], {}
    for source in sources:
        started = time.monotonic()
        packet = prepare_group(source, encoders, images, geometry, selected, new)
        number = source.stem.rsplit("-", 1)[1]
        token_path = run/f"inputs-{number}.npz"
        meta_path = run/f"partition-{number}.npz"
        np.savez_compressed(token_path, **{k: packet.pop(k) for k in tuple(packet) if k.startswith("ids-")})
        np.savez_compressed(meta_path, **packet)
        tokens[number] = {p.name: history.digest_file(p) for p in (token_path, meta_path)}
        output.append(packet)
        history.event("window_edge.pack_group", group=number, seconds=time.monotonic()-started,
                      edge=int(packet["edge"].sum()), matched=len(packet["match-strong"]))
    if set(np.concatenate([p["rows"] for p in output])) != set(selected):
        raise ValueError("Prepared groups do not cover exactly the allowed selection identities")
    pack_report(run, output, classes)
    history.save_json(run/"inputs.json", {"groups": tokens, "selection_identities": len(selected),
                       "upstream_vocabularies_sha256": locked["vocabularies_sha256"]})


@torch.no_grad()
def evaluate(data, model, modes):
    results = {mode: np.empty(len(data["labels"]), dtype=np.float32) for mode in modes}
    shape = []
    memory_width = model.core.byte.embedding_dim

    def zero_memory(_module, args):
        features = args[0]
        pooled = torch.zeros_like(features[:, -memory_width:])
        return (torch.cat((features[:, :-memory_width], pooled), dim=1),)

    for start in range(0, len(data["labels"]), BATCH):
        ids, _, cuts, labels = window.tensor_batch(data, start)
        stop = start+BATCH
        shape.append(ids.shape)
        if "full" in modes:
            results["full"][start:stop] = nll_loss(model(ids, cuts), labels, reduction="none").numpy()
        if "drop_above" in modes:
            results["drop_above"][start:stop] = nll_loss(model(ids, cuts, drop_above=True), labels, reduction="none").numpy()
        if "zero_pool" in modes or "both" in modes:
            handle = model.core.combine.register_forward_pre_hook(zero_memory)
            try:
                for mode in ("zero_pool", "both"):
                    if mode in modes:
                        results[mode][start:stop] = nll_loss(model(ids, cuts, drop_above=mode=="both"), labels,
                                                             reduction="none").numpy()
            finally:
                handle.remove()
    for values in results.values():
        if not np.isfinite(values).all():
            raise FloatingPointError("A model intervention produced nonfinite original-byte NLL")
    return results, np.asarray(shape)


def prepared_group(run, number, hashes):
    values = {}
    for key, expected in hashes.items():
        path = run/key
        if history.digest_file(path) != expected:
            raise ValueError(f"A frozen intervention packet changed in group {number}")
        values.update(history.read_pack(path))
    return values


def data_for(packet, arm):
    return {**{key: packet[key] for key in ("rows", "cuts", "labels")},
            "ids": packet[f"ids-{arm}"], "lengths": packet[f"length-{arm}"]}


def report_replay(run, packets, classes, filename="intervention-report.json"):
    rows = np.concatenate([p["rows"] for p in packets])
    cross, edge, changed, owner = (np.concatenate([p[key] for p in packets])
                                   for key in ("cross", "edge", "changed", "above-changed"))
    scopes = {"overall": np.ones(len(rows), bool), "edge": edge, "edge_owner_change": edge & owner,
              "edge_owner_shared": edge & ~owner, "cross_other": cross & ~edge, "noncross": ~cross,
              "edge_unchanged": edge & ~changed}
    differences = {mode: np.concatenate([delta(p, mode) for p in packets], axis=1) for mode in MODES}
    for mode in ("zero_pool", "both"):
        if np.max(np.abs(differences[mode]), initial=0.) > 1e-5:
            raise ValueError("The same exact taps produced different predictions without pooling")
    np.testing.assert_allclose(differences["full"][:, ~cross], differences["drop_above"][:, ~cross],
                               atol=1e-5, rtol=0)
    differences["explicit_above_interaction"] = differences["full"]-differences["drop_above"]
    actual = {name: np.concatenate([p[f"{name}-coverage"]-p[f"{name}-frequency"] for p in packets])
              for name in ("length", "paid")}
    table = {}
    for mode, values in differences.items():
        table[mode] = {label: scope(values, rows, mask, classes, actual["length"], actual["paid"])
                       for label, mask in scopes.items()}
    matched = matched_result(packets, MODES, classes)
    natural = matched["full"]
    admitted = (natural["images"] >= 150 and natural["strong"]["all"]["one_sided_upper_95"] < 0
                and all(v < 0 for v in natural["strong"]["by_seed"].values())
                and natural["strong_concentration"]["mean_without_max_5pct"] < 0)
    history.save_json(run/filename, {"targets": len(rows), "images": len(np.unique(rows)),
        "delta_by_path": table, "matched": matched, "hold_structure_hypothesis": admitted and len(np.unique(rows))==400,
        "completed_main_panel": len(np.unique(rows))==400,
        "arm_position_delta_identical_across_reads": int(actual["paid"].sum()),
        "max_without_pool": {mode: float(np.max(np.abs(differences[mode]))) for mode in ("zero_pool", "both")}})


def replay(run):
    locked, classes, _images, geometry, encoders = checks.context(PRIOR)
    panel = history.read_json(run/"inputs.json")
    if locked["vocabularies_sha256"] != panel["upstream_vocabularies_sha256"]:
        raise ValueError("Tokenizer bytes changed after the preparation lock")
    models = previous.model_bank({arm: encoders[arm] for arm in ARMS}, geometry)
    start = time.monotonic()
    out = []
    for number, hashes in panel["groups"].items():
        if time.monotonic()-start >= SCORE_LIMIT:
            break
        tick = time.monotonic()
        p = prepared_group(run, number, hashes)
        packet = {name: p[name] for name in ("rows", "cuts", "labels", "edge", "cross", "changed", "above-changed",
                  "match-strong", "match-low", *(f"{key}-{arm}" for key in ("length", "paid") for arm in ARMS))}
        for (arm, seed), model in models.items():
            result, shape = evaluate(data_for(p, arm), model, MODES)
            np.testing.assert_array_equal(shape[:, 1], p[f"paid-{arm}"][::BATCH])
            np.testing.assert_array_equal(shape[:, 0], BATCH)
            np.testing.assert_allclose(result["full"], p[f"full-{arm}-{seed}"], atol=1e-5, rtol=0)
            packet.update({f"{mode}-{arm}-{seed}": value for mode, value in result.items()})
            history.event("window_edge.forward_passes", group=number, arm=arm, seed=seed,
                          targets=len(result["full"]), seconds=time.monotonic()-tick)
        np.savez_compressed(run/f"intervention-{number}.npz", **packet)
        out.append(packet)
        history.event("window_edge.replay_group", group=number, seconds=time.monotonic()-tick)
    if not out:
        raise ValueError("No complete intervention group ran")
    report_replay(run, out, classes)


def summarize(run):
    _, identities, _, _ = rules.identity_rows()
    classes = np.array([entry["label"] for entry in identities])
    paths = sorted(run.glob("intervention-*.npz"))
    if not paths:
        raise ValueError("The frozen four-way replay has no finished group")
    report_replay(run, [history.read_pack(path) for path in paths], classes, "intervention-report-accounted.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    stages = {"prepare": prepare, "replay": replay, "summarize": summarize}
    parser.add_argument("stage", choices=stages)
    parser.add_argument("--run", type=Path, default=RUN)
    args = parser.parse_args()
    history.configure_cpu()
    stages[args.stage](args.run)


if __name__ == "__main__":
    main()
