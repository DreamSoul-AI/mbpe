"""Attribute paid padding and describe prediction by real word spans in the older prefix."""

import argparse
from pathlib import Path

import numpy as np

import generic_window_data as earlier
import generic_window_dense as earlier_dense
import generic_window_eval as evaluation
import raw_bpe_factor_data as inputs


DATA = inputs.DATA


def geometry(ctx, ids, cuts, cross):
    count = len(ids)
    found = np.zeros(count, dtype=np.int16)
    offset = np.zeros(count, dtype=np.int16)
    widths = ctx.widths()
    for start in range(0, count, DATA.CHUNK):
        selected = slice(start, start + DATA.CHUNK)
        cut = cuts[selected]
        spans = widths[ids[selected]]
        ends = np.cumsum(spans, axis=1, dtype=np.int16)
        previous = ends - spans
        if not np.all(ends[:, -1] == inputs.WINDOW):
            raise ValueError("An analysis packet does not cover exactly 192 original bytes")
        measured = cross[selected]
        y, x, c = ctx.rows[cut], ctx.cols[cut], ctx.channels[cut]
        above = ctx.coordinates[c, np.maximum(y - 1, 0), x] - (cut - inputs.WINDOW)
        if np.any(measured & ((above < 0) | (above >= inputs.WINDOW - inputs.TAIL) | (y == 0))):
            raise ValueError("A cross-block row must have its true upper byte in the older observed segment")
        contains = (previous <= above[:, None]) & (above[:, None] < ends)
        if not np.all(contains[measured].sum(1) == 1):
            raise ValueError("An observed upper byte must be owned by exactly one token")
        column = contains.argmax(axis=1)
        ix = np.arange(len(cut))
        found[selected] = np.where(measured, spans[ix, column], 0)
        offset[selected] = np.where(measured, ends[ix, column] - 1 - above, 0)
    return found, offset


def panel_billing(ids):
    active = (ids != inputs.PAD).sum(1)
    group_width = active.reshape(-1, inputs.BATCH).max(1)
    registered = earlier.positions(ids)
    return dict(**registered, mean_real_words=float(active.mean()),
                b8_batches=len(group_width), b8_batches_width_192=int((group_width == inputs.WINDOW).sum()),
                padding=registered["paid"] - registered["active"],
                fraction_unchanged_targets=float((active == inputs.WINDOW).mean()),
                batch_width_counts={str(int(k)): int(n) for k, n in zip(*np.unique(group_width, return_counts=True), strict=True)})


def load_pair(folder, name=None):
    values = []
    for seed in DATA.SEEDS:
        file = folder / (f"{seed}.npz" if name is None else f"{name}-{seed}.npz")
        with np.load(file, allow_pickle=False) as source:
            values.append({key: source[key] for key in (*earlier.META, "raw", "direct", "delta", "bpe", "direct-masked")})
    for key in earlier.META:
        np.testing.assert_array_equal(values[0][key], values[1][key])
    return values[0], {key: (values[0][key].astype(np.float64) + values[1][key]) / 2
                       for key in ("raw", "direct", "delta", "bpe", "direct-masked")}


def summarize_groups(meta, scopes, values, classes):
    contrasts = {"direct_raw": ("raw", "direct"), "difference_bpe_direct": ("direct", "bpe"),
                 "direct_history": ("direct", "direct-masked")}
    out = {}
    for group, fit in scopes.items():
        count = int(fit.sum())
        if count == 0:
            continue
        out[group] = {name: evaluation.paired.stats(values[a][fit], values[b][fit], meta["rows"][fit], classes, 86424)
                      for name, (a, b) in contrasts.items()}
        images = np.unique(meta["rows"][fit])
        n_in_class = np.unique(classes[images], return_counts=True)[1]
        if n_in_class.max() < 2:
            for estimate in out[group].values():
                estimate.update(paired_image_ci95=None, interval_reason="no class contains two eligible images to resample")
    return out


def analyze(run, name, previous, gate, out, *, dense=False):
    if dense:
        place = run / "dense" / name
        _, streams, _ = earlier_dense.remaining(previous, name)
        report = DATA.files.read(place / "report.json")
        path = DATA.check_path(place / "packet.npz", report["packet_sha256"])
        with np.load(path, allow_pickle=False) as file:
            direct_ids, length = file["ids"], file["lengths"]
        meta, values = load_pair(place)
    else:
        packet = inputs.case(run, name, "dev", gate)
        _, streams, _ = earlier.panel(previous, name, "dev")
        direct_ids, length = packet["ids"], packet["lengths"]
        meta, values = load_pair(run / "four-cells", name)
    ctx = inputs.context(run, name, gate)
    dctx = earlier.prior.context(name)
    raw_span, raw_end_gap = geometry(ctx, direct_ids, meta["cuts"], meta["cross"])
    diff_span, diff_end_gap = geometry(dctx, streams["bpe"], meta["cuts"], meta["cross"])
    where = np.flatnonzero(meta["cross"])
    c = ctx.channels[meta["cuts"][where]]
    y, x = ctx.rows[meta["cuts"][where]], ctx.cols[meta["cuts"][where]]
    point = ctx.coordinates[c, y - 1, x] - (meta["cuts"][where] - inputs.WINDOW)
    above = np.zeros(len(raw_span), dtype=np.uint8)
    above[where] = streams["raw"][where, point]
    scopes = {"direct-no-merge": length == inputs.WINDOW, "direct-some-merge": length < inputs.WINDOW,
              "cross-direct-span-1": raw_span == 1, "cross-direct-span-2-4": (raw_span >= 2) & (raw_span <= 4),
              "cross-direct-span-at-least-5": raw_span >= 5}
    for level, values_mask in (("upper-zero", above == 0), ("upper-nonzero", above != 0)):
        scopes[f"cross-{level}-direct-singleton"] = (raw_span == 1) & values_mask
        scopes[f"cross-{level}-direct-merged"] = (raw_span >= 2) & values_mask
    stats = summarize_groups(meta, scopes, values, evaluation.images_by_class(previous, name))
    panel = "dense" if dense else "main"
    DATA.write_arrays(out / f"{name}-{panel}.npz", **{key: meta[key] for key in earlier.META},
                      raw_bpe_upper_span=raw_span, difference_bpe_upper_span=diff_span, upper_value=above, direct_length=length,
                      raw_bpe_end_gap=raw_end_gap, difference_bpe_end_gap=diff_end_gap)
    return dict(group_stats=stats, cross_direct_merged=int((raw_span >= 2).sum()),
                cross_difference_merged=int((diff_span >= 2).sum()),
                cross_direct_word_internal=int((raw_end_gap > 0).sum()), cross_difference_word_internal=int((diff_end_gap > 0).sum()),
                costs={"direct": panel_billing(direct_ids), "raw": panel_billing(streams["raw"]), "bpe": panel_billing(streams["bpe"])})


def run_study(run):
    gate, _, prior = inputs.checked(run)
    out = run / "spans"
    out.mkdir()
    result = {}
    for name in DATA.DATASETS:
        train = {}
        for seed in DATA.SEEDS:
            role = f"train-{seed}"
            packet = inputs.case(run, name, role, gate)
            _, old_streams, _ = earlier.panel(prior, name, role)
            train[str(seed)] = {"direct": panel_billing(packet["ids"]), "raw": panel_billing(old_streams["raw"]),
                                "bpe": panel_billing(old_streams["bpe"])}
        result[name] = dict(training=train, main=analyze(run, name, prior, gate, out),
                            dense=analyze(run, name, prior, gate, out, dense=True))
        for board in ("main", "dense"):
            print(name, board, result[name][board]["cross_direct_merged"], result[name][board]["cross_difference_merged"], flush=True)
    DATA.files.save(out / "report.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=inputs.RUN)
    args = parser.parse_args()
    earlier.prior.HISTORY.configure_cpu()
    run_study(args.run)
