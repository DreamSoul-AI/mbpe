"""Test why a locked BPE continuation changes frozen next-byte likelihood."""

import argparse
from pathlib import Path
import time

import numpy as np
import torch

import cifar10_window_coverage as coverage


RUN, ARMS, SEEDS = coverage.RUN, coverage.ARMS, coverage.SEEDS
codecs, history, rules, study = coverage.codecs, coverage.history, coverage.rules, coverage.study
SCALES = (32, 64)


def final_report(run):
    latest = sorted(run.glob("frozen-report-*.json"))
    if not latest:
        raise ValueError("The original frozen forward pass has not completed")
    return history.read_json(latest[-1]), latest[-1]


def decision(run):
    locked = history.read_json(run/"locked.json")
    gates = {"coverage": locked["coverage_gate"]}
    filename = None
    if gates["coverage"]:
        final, filename = final_report(run)
        frequency, parent = (final["comparisons"][arm] for arm in ("frequency", "parent"))
        gates |= {
            "unchanged_nll": max(frequency["max_unchanged"], parent["max_unchanged"]) <= 1e-5,
            "both_seeds_improve": all(value < 0 for value in frequency["by_seed"].values()),
            "overall_superiority": frequency["all"]["paired"]["one_sided_upper_95"] < 0,
            "strong_edge_guard": frequency["strong_edge"]["paired"]["one_sided_upper_95"] <= .01,
            "padded_positions": final["arms"]["coverage"]["positions"] <= final["arms"]["frequency"]["positions"],
            "improves_over_parent": parent["all"]["paired"]["mean_image_delta"] < 0,
        }
    report = {"gates": gates, "passed": all(gates.values()), "frozen_report": filename.name if filename else None,
              "frozen_report_sha256": history.digest_file(filename) if filename else None}
    history.save_json(run/"decision.json", report)
    history.event("window_coverage.decision", **report)


def context(run):
    locked = history.read_json(run/"locked.json")
    if not locked["coverage_gate"]:
        raise ValueError("No candidate met the locked support minima")
    if history.digest_file(coverage.OLD_RUN/"roles.json") != locked["role_sha256"]:
        raise ValueError("The locked selection identities changed")
    _, identities, positions, _ = rules.identity_rows()
    np.testing.assert_array_equal(positions, locked["selected_rows"])
    classes = np.array([item["label"] for item in identities])
    return locked, classes, rules.dev_images(), codecs.geometry(), coverage.locked_codecs(run, locked)


def roster(locked, arm):
    return [locked["candidates"][i] for i in locked["orders"][arm]]


def measure(data, model):
    nll, shape = study.odds(data, model)
    paid = int(shape.prod(1).sum())
    account = codecs.position_account(data["ids"], data["lengths"], "diff")
    if paid != account["actual_padded"]:
        raise ValueError("Forward and token accounting disagree")
    return nll, shape


def scale(run):
    locked, classes, images, geometry, encoders = context(run)
    parent = encoders["parent"]
    alternatives = {f"{arm}-{size}": coverage.vocabulary(parent, roster(locked, arm)[:size])
                    for size in SCALES for arm in ARMS[1:]}
    models = coverage.model_bank(alternatives, geometry)
    groups = sorted(run.glob("frozen-group-*.npz"))
    if not groups:
        raise ValueError("The locked full-panel comparison must run before nested budget checks")
    output_groups = []
    for file in groups:
        tick = time.monotonic()
        source = history.read_pack(file)
        cut = source["cuts"]
        selected = ((cut//codecs.BLOCK + cut%codecs.BLOCK) % 2) == 0
        rows, cuts, labels = (source[key][selected] for key in ("rows", "cuts", "labels"))
        np.testing.assert_array_equal(images[rows, cuts], labels)
        if not np.isin(rows, locked["selected_rows"]).all():
            raise ValueError("An image from outside the selection role entered a budget check")
        actual = codecs.windows(images, rows, cuts)
        saved = {"rows": rows, "cuts": cuts, "labels": labels, "edge": source["edge"][selected]}
        for size in SCALES:
            data = {arm: coverage.encode(actual, rows, cuts, labels, alternatives[f"{arm}-{size}"], geometry)
                    for arm in ARMS[1:]}
            saved[f"changed-{size}"] = coverage.different(data["coverage"], data["frequency"])
            for arm, branch in data.items():
                name = f"{arm}-{size}"
                for seed in SEEDS:
                    saved[f"{name}-{seed}"], saved[f"{name}-shape"] = measure(branch, models[name, seed])
        output_groups.append(saved)
        np.savez_compressed(run/f"scale-{file.stem.rsplit('-', 1)[-1]}.npz", **saved)
        history.event("window_coverage.scale_group", file=file.name, targets=len(rows),
                      seconds=time.monotonic()-tick)
    rows, edge = (np.concatenate([group[key] for group in output_groups]) for key in ("rows", "edge"))
    summaries = {}
    for size in SCALES:
        nll = {arm: np.stack([np.concatenate([group[f"{arm}-{size}-{seed}"] for group in output_groups])
                             for seed in SEEDS]).astype(np.float64) for arm in ARMS[1:]}
        changed = np.concatenate([group[f"changed-{size}"] for group in output_groups])
        left, right = nll["coverage"], nll["frequency"]
        summaries[size] = {
            "coverage": coverage.support(rows, edge, changed),
            "comparison": {label: coverage.scope_summary(left.mean(0), right.mean(0), rows, mask, classes)
                           for label, mask in {"all": np.ones(len(rows), bool), "edge": edge,
                                               "changed": changed}.items()},
            "by_seed": {seed: float((left[i]-right[i]).mean()) for i, seed in enumerate(SEEDS)},
            "positions": {arm: sum(int(g[f"{arm}-{size}-shape"].prod(1).sum()) for g in output_groups)
                          for arm in ARMS[1:]},
            "unchanged_max": float(np.max(np.abs((left-right)[:, ~changed]), initial=0.)),
        }
    history.save_json(run/"scale-report.json", summaries)


def fixed_panel(run, locked):
    path = run/"coverage-panel.npz"
    if history.digest_file(path) != locked["panel_sha256"]:
        raise ValueError("The pre-score sparse coverage panel changed")
    arrays = history.read_pack(path)
    shared = {key: arrays[key] for key in ("rows", "cuts", "labels")}
    data = {arm: {**shared, **{key: arrays[f"{arm}-{key}"] for key in ("ids", "lengths")}}
            for arm in ARMS}
    return arrays, data


@torch.no_grad()
def exact_tap_count(data, models):
    count = 0
    for offset in range(0, len(data["parent"]["labels"]), study.BATCH):
        taps = {}
        for arm, panel in data.items():
            ids, _, cuts, _ = study.window.tensor_batch(panel, offset)
            taps[arm] = models[arm, SEEDS[0]].tap_values(ids, cuts)
        for arm in ARMS[1:]:
            if not torch.equal(taps[arm], taps["parent"]):
                raise ValueError("The same observed byte slot differed across tokenizations")
        count += taps["parent"].numel()
    return count


def zero_memory(model, data):
    width = model.core.byte.embedding_dim

    def replace(_module, inputs):
        value = inputs[0]
        return (torch.cat((value[:, :-width], torch.zeros_like(value[:, -width:])), dim=1),)

    handle = model.core.combine.register_forward_pre_hook(replace)
    try:
        return measure(data, model)[0]
    finally:
        handle.remove()


def mechanism(run):
    locked, classes, images, geometry, encoders = context(run)
    arrays, data = fixed_panel(run, locked)
    rows, cuts, labels, edge = (arrays[key] for key in ("rows", "cuts", "labels", "edge"))
    np.testing.assert_array_equal(images[rows, cuts], labels)
    actual = codecs.windows(images, rows, cuts)
    models = coverage.model_bank(encoders, geometry)
    taps = exact_tap_count(data, models)
    changed = coverage.different(data["coverage"], data["frequency"])
    output = {key: arrays[key] for key in ("rows", "cuts", "labels", "edge")}
    for name in ARMS:
        for seed in SEEDS:
            model = models[name, seed]
            output[f"natural-{name}-{seed}"] = measure(data[name], model)[0]
            output[f"zero-{name}-{seed}"] = zero_memory(model, data[name])
    pooling = {}
    for mode in ("natural", "zero"):
        lhs = np.stack([output[f"{mode}-coverage-{seed}"] for seed in SEEDS]).astype(np.float64)
        rhs = np.stack([output[f"{mode}-frequency-{seed}"] for seed in SEEDS]).astype(np.float64)
        pooling[mode] = {"affected": coverage.scope_summary(lhs.mean(0), rhs.mean(0), rows, changed, classes),
                         "maximum_abs_score_difference": float(np.max(np.abs(lhs-rhs)))}
    if pooling["zero"]["maximum_abs_score_difference"] > 1e-5:
        raise ValueError("Equal observed byte taps still produced different scores without token pooling")
    frequency = set(locked["orders"]["frequency"])
    exclusive = [i for i in locked["orders"]["coverage"] if i not in frequency][:4]
    diagnostics = {}
    for i in exclusive:
        rule = locked["candidates"][i]
        code = rule["id"]
        diagnostics[code] = {}
        for name, entries, reference in (
            ("alone", [rule], "parent"),
            ("removed", [item for item in roster(locked, "coverage") if item["id"] != code], "coverage"),
        ):
            vocab = coverage.vocabulary(encoders["parent"], entries)
            recut = coverage.encode(actual, rows, cuts, labels, vocab, geometry)
            affected = coverage.different(recut, data[reference])
            for seed in SEEDS:
                model = study.window.routing.TokenReadout("diff", vocab, geometry).eval()
                model.load_state_dict(study.weights(seed))
                output[f"{name}-{code}-{seed}"] = measure(recut, model)[0]
            lhs = np.stack([output[f"{name}-{code}-{seed}"] for seed in SEEDS]).astype(np.float64).mean(0)
            rhs = np.stack([output[f"natural-{reference}-{seed}"] for seed in SEEDS]).astype(np.float64).mean(0)
            if name == "removed":
                lhs, rhs = rhs, lhs
            diagnostics[code][name] = {"changed": coverage.support(rows, edge, affected),
                "whole": coverage.scope_summary(lhs, rhs, rows, np.ones(len(rows), bool), classes),
                "changed_nll": coverage.scope_summary(lhs, rhs, rows, affected, classes)}
        history.event("window_coverage.rule_context_complete", rule_id=code)
    history.save_json(run/"mechanism-report.json", {"matched_tap_values": taps, "pooling": pooling,
                      "rules": diagnostics})
    np.savez_compressed(run/"mechanism-scores.npz", **output)


def order_check(run):
    locked, classes, images, geometry, encoders = context(run)
    ordered = sorted(locked["orders"]["coverage"])
    reordered = coverage.vocabulary(encoders["parent"], [locked["candidates"][i] for i in ordered])
    if reordered.words != encoders["coverage"].words:
        raise ValueError("The order control changed the selected word set")
    reordered.tokenizer.save(str(run/"coverage-frequency-order-1152.json"))
    bank = coverage.model_bank({"reordered": reordered}, geometry)
    groups = sorted(run.glob("frozen-group-*.npz"))
    if not groups:
        raise ValueError("The order check requires the base study's frozen forward passes")
    packets = []
    for file in groups:
        tick = time.monotonic()
        panel = history.read_pack(file)
        rows, cuts, labels = (panel[key] for key in ("rows", "cuts", "labels"))
        if not np.isin(rows, locked["selected_rows"]).all():
            raise ValueError("An image from outside the selection role entered an order check")
        np.testing.assert_array_equal(images[rows, cuts], labels)
        observed = codecs.windows(images, rows, cuts)
        original = coverage.encode(observed, rows, cuts, labels, encoders["coverage"], geometry)
        recut = coverage.encode(observed, rows, cuts, labels, reordered, geometry)
        packet = {key: panel[key] for key in ("rows", "cuts", "labels", "edge")}
        packet["different"] = coverage.different(recut, original)
        packet["original_shape"] = panel["shape-coverage"]
        packet["frequency_shape"] = panel["shape-frequency"]
        for seed in SEEDS:
            packet[f"original-{seed}"] = panel[f"coverage-{seed}"]
            packet[f"frequency-{seed}"] = panel[f"frequency-{seed}"]
            packet[f"reordered-{seed}"], packet["reordered_shape"] = measure(recut, bank["reordered", seed])
        np.savez_compressed(run/f"order-{file.stem.rsplit('-', 1)[-1]}.npz", **packet)
        packets.append(packet)
        history.event("window_coverage.order_group", file=file.name, seconds=time.monotonic()-tick)
    rows, edge, changed = (np.concatenate([packet[name] for packet in packets])
                           for name in ("rows", "edge", "different"))
    values = {arm: np.stack([np.concatenate([part[f"{arm}-{seed}"] for part in packets]) for seed in SEEDS])
              .astype(np.float64).mean(0) for arm in ("original", "frequency", "reordered")}
    final = {"changed": coverage.support(rows, edge, changed),
             "padded": {arm: sum(int(part[f"{arm}_shape"].prod(1).sum()) for part in packets)
                        for arm in ("original", "frequency", "reordered")},
             "vs_original": {name: coverage.scope_summary(values["reordered"], values["original"], rows, mask, classes)
                             for name, mask in {"all": np.ones(len(rows), bool), "edge": edge, "changed": changed}.items()},
             "vs_frequency": coverage.scope_summary(values["reordered"], values["frequency"], rows,
                                                     np.ones(len(rows), bool), classes),
             "max_unchanged": float(np.max(np.abs((values["reordered"]-values["original"])[~changed]), initial=0.))}
    history.save_json(run/"order-report.json", final)


def representation_check(run):
    locked, classes, images, geometry, encoders = context(run)
    encoders = {arm: encoders[arm] for arm in ARMS[1:]}
    models = {policy: coverage.model_bank(encoders, geometry) for policy in ("mean", "left", "right")}
    for side, policy in enumerate(("left", "right")):
        for (arm, _seed), model in models[policy].items():
            for item in roster(locked, arm):
                model.representative[item["id"]] = model.representative[item["pair"][side]]
    packets = []
    for file in sorted(run.glob("frozen-group-*.npz")):
        tick = time.monotonic()
        original = history.read_pack(file)
        cut = original["cuts"]
        keep = ((cut//codecs.BLOCK + cut%codecs.BLOCK) % 2) == 0
        rows, cuts, labels = (original[key][keep] for key in ("rows", "cuts", "labels"))
        if not np.isin(rows, locked["selected_rows"]).all():
            raise ValueError("An image outside the registered selection role entered initialization comparison")
        np.testing.assert_array_equal(labels, images[rows, cuts])
        data = {arm: coverage.tokenized(images, rows, cuts, codec, geometry) for arm, codec in encoders.items()}
        packet = {key: original[key][keep] for key in ("rows", "cuts", "labels", "edge", "different-frequency")}
        for arm, branch in data.items():
            for seed in SEEDS:
                for policy, pair in models.items():
                    packet[f"{policy}-{arm}-{seed}"], shapes = measure(branch, pair[arm, seed])
                    if f"shape-{arm}" in packet:
                        np.testing.assert_array_equal(shapes, packet[f"shape-{arm}"])
                    packet[f"shape-{arm}"] = shapes
                packet[f"grouping-{arm}-{seed}"] = np.max(np.abs(packet[f"mean-{arm}-{seed}"]
                                                                - original[f"{arm}-{seed}"][keep]))
        np.savez_compressed(run/f"representative-{file.stem.rsplit('-', 1)[-1]}.npz", **packet)
        packets.append(packet)
        history.event("window_coverage.representative_group", file=file.name, seconds=time.monotonic()-tick)
    if not packets:
        raise ValueError("The representation check requires the base study's frozen forward passes")
    rows, edge, changed = (np.concatenate([packet[name] for packet in packets])
                           for name in ("rows", "edge", "different-frequency"))
    result = {"positions": {arm: sum(int(part[f"shape-{arm}"].prod(1).sum()) for part in packets)
                            for arm in encoders}, "comparisons": {},
              "different_batch_max": {arm: max(float(part[f"grouping-{arm}-{seed}"])
                                                for part in packets for seed in SEEDS) for arm in encoders}}
    for policy in models:
        nll = {arm: np.stack([np.concatenate([part[f"{policy}-{arm}-{seed}"] for part in packets])
                             for seed in SEEDS]).astype(np.float64) for arm in encoders}
        left, right = nll["coverage"], nll["frequency"]
        result["comparisons"][policy] = {
            name: coverage.scope_summary(left.mean(0), right.mean(0), rows, mask, classes)
            for name, mask in {"all": np.ones(len(rows), bool), "edge": edge, "changed": changed}.items()}
        result["comparisons"][policy]["same_flow_max"] = float(np.max(np.abs((left-right)[:, ~changed]), initial=0.))
    history.save_json(run/"representative-report.json", result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    stages = {"decision": decision, "scale": scale, "mechanism": mechanism, "order": order_check,
              "representative": representation_check}
    parser.add_argument("stage", choices=stages)
    parser.add_argument("--run", type=Path, default=RUN)
    args = parser.parse_args()
    history.configure_cpu()
    stages[args.stage](args.run)


if __name__ == "__main__":
    main()
