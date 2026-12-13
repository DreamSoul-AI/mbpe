"""Replay coordinate-specific attention pooling interventions without changing the token axis."""

import argparse
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn.functional import nll_loss

import cifar10_window_edge as edge


ARMS, SEEDS, BATCH = edge.ARMS, edge.SEEDS, edge.BATCH
history, window, codecs = edge.history, edge.window, edge.codecs
MASKS = ("above", "sibling")


def attention_memory(model, query, ids, cuts, relative=None):
    core = model.core
    valid = ids != codecs.PAD
    width = model.width[ids]
    ends = width.cumsum(1)
    start = (ends-width.sign()).clamp(0, codecs.WINDOW-1)+(cuts-codecs.WINDOW)[:, None]
    embeddings = core.byte(model.representative[ids]).masked_fill(~valid[:, :, None], 0.)
    key = core.attention(query)[:, :, None].contiguous()
    logits = torch.bmm(embeddings, key).squeeze(2)*.25
    lag = (core.row[cuts, None]-core.row[start]).clamp(0, 32)
    channel = (core.channel[cuts, None]-core.channel[start]) % 3
    logits += core.row_bias(lag).squeeze(2)+core.channel_bias(channel).squeeze(2)
    if relative is not None:
        living = relative >= 0
        owners = torch.searchsorted(ends.contiguous(), relative[:, None].clamp_min(0), right=True).squeeze(1)
        valid[torch.where(living)[0], owners[living]] = False
    weights = logits.masked_fill(~valid, torch.finfo(logits.dtype).min).softmax(1).masked_fill(~valid, 0.)
    return torch.bmm(weights[:, None, :], embeddings).squeeze(1)


def coordinate_hook(model, ids, cuts, relative, check_natural=False):
    width = model.core.byte.embedding_dim

    def replace(_module, args):
        values = args[0]
        query, observed = values[:, :-width], values[:, -width:]
        if check_natural:
            recreated = attention_memory(model, query, ids, cuts)
            torch.testing.assert_close(observed, recreated, atol=1e-6, rtol=0)
        return (torch.cat((query, attention_memory(model, query, ids, cuts, relative)), dim=1),)

    return replace


@torch.no_grad()
def mask_token_pool(packet, model, arm, sample_batches):
    data = edge.data_for(packet, arm)
    output = {name: np.empty(len(sample_batches)*BATCH, dtype=np.float32) for name in MASKS}
    shapes = []
    for step, batch in enumerate(sample_batches):
        start = int(batch)*BATCH
        ids, _, cuts, labels = window.tensor_batch(data, start)
        shapes.append(ids.shape)
        lo, hi = step*BATCH, (step+1)*BATCH
        below = packet["cross"][start:start+BATCH]
        for name, values in output.items():
            location = torch.from_numpy(np.where(below, packet[name][start:start+BATCH], -1).astype(np.int64))
            handle = model.core.combine.register_forward_pre_hook(
                coordinate_hook(model, ids, cuts, location, check_natural=step==0))
            try:
                values[lo:hi] = nll_loss(model(ids, cuts), labels, reduction="none").numpy()
            finally:
                handle.remove()
    for value in output.values():
        if not np.isfinite(value).all():
            raise FloatingPointError("Pool-owner masking produced nonfinite original-byte NLL")
    shape = np.asarray(shapes)
    np.testing.assert_array_equal(shape[:, 0], BATCH)
    np.testing.assert_array_equal(shape[:, 1], packet[f"paid-{arm}"][sample_batches*BATCH])
    return output, shape


def control_scope(values, rows, mask, classes):
    zero = np.zeros(len(rows), np.int64)
    result = edge.scope(values, rows, mask, classes, zero, zero)
    return {name: value for name, value in result.items() if name not in ("active_delta", "padded_delta")}


def owner_summary(run, partial, classes):
    keys = ("rows", "edge", "cross", "above-changed", "owner_control_same",
            *(f"{mode}-{arm}-{seed}" for mode in ("full", *MASKS) for arm in ARMS for seed in SEEDS))
    values = edge.merge_part(partial, keys)
    rows, strong, cross, changed, same = (values[key] for key in keys[:5])
    natural, above, sibling = (edge.delta(values, mode) for mode in ("full", *MASKS))
    np.testing.assert_allclose(above[:, same], sibling[:, same], atol=1e-5, rtol=0)
    contrast = {"full": natural, "above": above, "sibling": sibling,
                "above_loss_of_advantage": above-natural, "control_loss_of_advantage": sibling-natural,
                "above_vs_control": above-sibling}
    scopes = {"strong": strong, "strong_owners_changed": strong & changed,
              "strong_both_coordinates_same_word": strong & same,
              "strong_coordinates_separable": strong & ~same, "weak_cross": cross & ~strong}
    summary = {mode: {name: control_scope(data, rows, mask, classes) for name, mask in scopes.items()}
               for mode, data in contrast.items()}
    paid = {arm: sum(int(packet[f"shape-{arm}"].prod(1).sum()) for packet in partial) for arm in ARMS}
    history.save_json(run/"pool-owner-report.json", {"targets_sent": len(rows), "images": len(np.unique(rows)),
                      "paid_positions": paid, "reports": summary})


def owner_check(run):
    _locked, classes, _, geometry, encoders = edge.checks.context(edge.PRIOR)
    panel = history.read_json(run/"inputs.json")
    models = edge.previous.model_bank({arm: encoders[arm] for arm in ARMS}, geometry)
    partial = []
    for name, hashes in panel["groups"].items():
        start = time.monotonic()
        original = edge.prepared_group(run, name, hashes)
        sample_batches = np.flatnonzero(original["edge"].reshape(-1, BATCH).any(1))
        selected = (sample_batches[:, None]*BATCH+np.arange(BATCH)).ravel()
        packet = {key: original[key][selected] for key in ("rows", "cuts", "labels", "edge", "cross",
                                                            "above-changed")}
        packet["owner_control_same"] = np.logical_and.reduce(
            [original[f"same-control-owner-{arm}"][selected] for arm in ARMS]) & packet["cross"]
        for (arm, seed), model in models.items():
            result, shape = mask_token_pool(original, model, arm, sample_batches)
            packet[f"shape-{arm}"] = shape
            packet[f"full-{arm}-{seed}"] = original[f"full-{arm}-{seed}"][selected]
            packet.update({f"{mode}-{arm}-{seed}": values for mode, values in result.items()})
        np.savez_compressed(run/f"pool-owner-{name}.npz", **packet)
        partial.append(packet)
        history.event("window_edge.owner_group", group=name, targets=len(selected), seconds=time.monotonic()-start)
    owner_summary(run, partial, classes)


@torch.no_grad()
def common_memory_replay(packet, sample_batches, bank, seed):
    data = {arm: edge.data_for(packet, arm) for arm in ARMS}
    collected = {key: [] for key in ("full", "recomputed_drop", "fixed_drop")}
    max_equal = 0.
    for batch in sample_batches:
        start = int(batch)*BATCH
        ids, _, cuts, labels = window.tensor_batch(data["frequency"], start)
        freq, cov = (bank[arm, seed] for arm in ARMS)
        dimension = freq.core.byte.embedding_dim
        memory = []

        def capture(_module, args):
            memory.append(args[0][:, -dimension:].detach().clone())

        handle = freq.core.combine.register_forward_pre_hook(capture)
        try:
            original = freq(ids, cuts)
        finally:
            handle.remove()
        recomputed = freq(ids, cuts, drop_above=True)
        collected["full"].append(nll_loss(original, labels, reduction="none").numpy())
        collected["recomputed_drop"].append(nll_loss(recomputed, labels, reduction="none").numpy())

        def donor(_module, args):
            return (torch.cat((args[0][:, :-dimension], memory[0]), dim=1),)

        freq_handle = freq.core.combine.register_forward_pre_hook(donor)
        cov_handle = cov.core.combine.register_forward_pre_hook(donor)
        try:
            cov_ids, _, other_cuts, other_labels = window.tensor_batch(data["coverage"], start)
            torch.testing.assert_close(cuts, other_cuts, rtol=0, atol=0)
            torch.testing.assert_close(labels, other_labels, rtol=0, atol=0)
            torch.testing.assert_close(original, cov(cov_ids, cuts), atol=1e-5, rtol=0)
            left = freq(ids, cuts, drop_above=True)
            right = cov(cov_ids, cuts, drop_above=True)
            max_equal = max(max_equal, (right-left).abs().max().item())
            torch.testing.assert_close(left, right, atol=1e-5, rtol=0)
            collected["fixed_drop"].append(nll_loss(left, labels, reduction="none").numpy())
        finally:
            freq_handle.remove()
            cov_handle.remove()
    return {name: np.concatenate(value) for name, value in collected.items()}, max_equal


def donor_check(run):
    _locked, classes, _, geometry, encoders = edge.checks.context(edge.PRIOR)
    panel = history.read_json(run/"inputs.json")
    name, hashes = next(iter(panel["groups"].items()))
    packet = edge.prepared_group(run, name, hashes)
    owners = np.unique(packet["rows"])
    first = [packet["rows"][np.flatnonzero(np.isin(packet["rows"], owners[classes[owners] == label]))[0]]
             for label in range(10)]
    batches = np.flatnonzero((np.isin(packet["rows"], first) & packet["cross"]).reshape(-1, BATCH).any(1))
    use = (batches[:, None]*BATCH + np.arange(BATCH)).ravel()
    bank = edge.previous.model_bank({arm: encoders[arm] for arm in ARMS}, geometry)
    arrays = {key: packet[key][use] for key in ("rows", "cuts", "labels", "edge", "cross")}
    largest = {}
    for seed in SEEDS:
        new, largest[seed] = common_memory_replay(packet, batches, bank, seed)
        np.testing.assert_allclose(new["full"], packet[f"full-frequency-{seed}"][use], atol=1e-5, rtol=0)
        arrays.update({f"{key}-{seed}": value for key, value in new.items()})
    np.savez_compressed(run/"common-memory.npz", **arrays)
    only_tap = np.stack([arrays[f"fixed_drop-{seed}"]-arrays[f"full-{seed}"] for seed in SEEDS]).astype(np.float64)
    total = np.stack([arrays[f"recomputed_drop-{seed}"]-arrays[f"full-{seed}"] for seed in SEEDS]).astype(np.float64)
    result = {"targets": len(use), "images": len(first), "max_same_memory_logits_delta": largest,
              "effect": {scope: {name: control_scope(values, arrays["rows"], mask, classes)
                                 for name, values in {"tap_only": only_tap, "tap_plus_pool": total,
                                                      "pool_propagation": total-only_tap}.items()}
                         for scope, mask in {"edge": arrays["edge"], "other_cross": arrays["cross"]&~arrays["edge"]}.items()}}
    history.save_json(run/"common-memory-report.json", result)
    history.event("window_edge.common_memory", targets=len(use), images=len(first), max_logits=largest)


def containing_words(ids, encoder, queries):
    dictionary = np.zeros(codecs.PAD+1, dtype=np.int16)
    dictionary[:256] = 1
    for symbol, expansion in encoder.words.items():
        dictionary[symbol] = len(expansion)
    widths = dictionary[ids]
    ends = np.cumsum(widths, axis=1, dtype=np.int16)
    if not (ends[:, -1] == codecs.WINDOW).all():
        raise ValueError("A dependency route does not expand to the complete observed window")
    row_base = np.arange(len(ids), dtype=np.int64)[:, None]*(codecs.WINDOW+1)
    flat_owners = np.searchsorted((ends+row_base).ravel(), row_base+queries, side="right")
    right = ends.ravel()[flat_owners]
    return ids.ravel()[flat_owners], right-widths.ravel()[flat_owners], right


def dependency_ledger(run):
    _locked, classes, _, geometry, encoders = edge.checks.context(edge.PRIOR)
    terms = window.routing.dependency_terms(*geometry).numpy()
    panel = history.read_json(run/"inputs.json")
    groups, panel_targets = [], 0
    for number, hashes in panel["groups"].items():
        packet = edge.prepared_group(run, number, hashes)
        panel_targets += len(packet["rows"])
        cross = packet["cross"]
        cuts = packet["cuts"][cross]
        above = terms[cuts, packet["above"][cross]]
        sibling = terms[cuts, packet["sibling"][cross]]
        queries = np.concatenate((above, sibling), axis=1)
        actual = queries >= 0
        if not np.all((queries[actual] >= 0) & (queries[actual] < codecs.OLD)):
            raise ValueError("A color or left dependency escaped the observed old segment")
        left, right = [containing_words(packet[f"ids-{arm}"][cross], encoders[arm],
                                        np.maximum(queries, 0)) for arm in ARMS]
        changed = np.any([a != b for a, b in zip(left, right, strict=True)], axis=0) & actual
        own = changed[:, :above.shape[1]].any(1)
        either = changed.any(1)
        direct = packet["above-changed"][cross]
        if np.any(direct & ~own) or np.any(own & ~either):
            raise ValueError("The direct, routed and paired-edge address sets are not nested")
        extracted = {name: packet[name][cross] for name in ("rows", "cuts", "edge", "changed")}
        extracted.update({"direct": direct, "above_dependencies": own, "either_endpoint": either,
                          "deltas": edge.delta(packet, "full")[:, cross],
                          "active": (packet["length-coverage"]-packet["length-frequency"])[cross],
                          "paid": (packet["paid-coverage"]-packet["paid-frequency"])[cross]})
        groups.append(extracted)
        np.savez_compressed(run/f"dependencies-{number}.npz", **extracted)
        history.event("window_edge.dependency_group", group=number, cross=int(cross.sum()))
    values = np.concatenate([group["deltas"] for group in groups], axis=1)
    names = ("rows", "edge", "changed", "direct", "above_dependencies", "either_endpoint", "active", "paid")
    merged = edge.merge_part(groups, names)
    rows, strong, changed, direct, above, either, active, paid = (merged[name] for name in names)
    types = {"direct_above": direct, "above_dependency_only": above & ~direct,
             "other_endpoint_dependency_only": either & ~above,
             "outside_endpoint_dependencies": changed & ~either, "same_stream": ~changed}
    outcome = {name: {key: edge.scope(values, rows, condition & mask, classes, active, paid)
                      for key, condition in types.items()}
               for name, mask in {"strong": strong, "weak_cross": ~strong}.items()}
    for values in outcome.values():
        for result in values.values():
            if result["targets"]:
                result["full_panel_contribution"] = result["nll_sum"]/panel_targets
    history.save_json(run/"dependency-report.json", {"full_panel_targets": panel_targets, "cross_targets": len(rows),
                                                     "ranges": outcome})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    stages = {"pool_owner": owner_check, "common_memory": donor_check, "dependencies": dependency_ledger}
    parser.add_argument("stage", choices=tuple(stages))
    parser.add_argument("--run", type=Path, default=edge.RUN)
    args = parser.parse_args()
    history.configure_cpu()
    stages[args.stage](args.run)


if __name__ == "__main__":
    main()
