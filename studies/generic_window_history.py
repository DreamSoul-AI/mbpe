"""Localize use of older observed pixels without adding a model input readout."""

import argparse
from pathlib import Path

import numpy as np
import torch

import generic_window_data as inputs
import generic_window_eval as evaluation


DATA = inputs.DATA
HALF = (inputs.WINDOW - inputs.TAIL) // 2


def upper_index(ctx, cuts):
    c, y, x = (axis[cuts] for axis in (ctx.channels, ctx.rows, ctx.cols))
    upper = ctx.coordinates[c, np.maximum(y - 1, 0), x]
    return np.where(y > 0, upper - (cuts - inputs.WINDOW), -1)


def left_chain(links, index):
    result = []
    while index >= 0:
        result.append(int(index))
        earlier = links[index]
        if earlier >= index:
            raise ValueError("A difference dependency must refer to an earlier coordinate")
        index = earlier
    return result


def test_read_path(ctx, meta, streams):
    active = np.flatnonzero(meta["cross"])
    cuts = meta["cuts"][active]
    upper = upper_index(ctx, cuts)
    if np.any((upper < 0) | (upper >= inputs.WINDOW - inputs.TAIL)):
        raise ValueError("The registered cross-block rows must place the true upper byte in the older segment")
    encoded = streams["bpe"][active]
    lengths = (encoded != inputs.PAD).sum(1) - inputs.TAIL
    earlier = [row[:n] for row, n in zip(encoded, lengths, strict=True)]
    expansions = inputs.prior.CODECS.expand_all(earlier, ctx.dictionary.words, inputs.WINDOW - inputs.TAIL)
    residual_count, word_count, within, single = (np.empty(len(active), dtype=np.int16) for _ in range(4))
    left, green = ctx.base_geometry
    required = {}
    for cut, point in zip(cuts, upper, strict=True):
        if cut in required:
            continue
        chain = left_chain(left[cut], point)
        green_source = green[cut, point]
        chain.extend(left_chain(left[cut], green_source))
        required[cut] = chain
    for i, (old, value_ptr, cut, point, seq) in enumerate(zip(expansions, active, cuts, upper, earlier, strict=True)):
        dependency = required[cut]
        if int(old[dependency].sum()) % 256 != int(streams["raw"][value_ptr, point]):
            raise ValueError("The exact difference closure did not recover the declared original upper byte")
        word_sizes = np.asarray([len(ctx.dictionary.words[int(token)]) for token in seq])
        owner = np.repeat(np.arange(len(seq)), word_sizes)
        word_id = owner[point]
        residual_count[i] = len(dependency)
        word_count[i] = len(set(owner[dependency]))
        within[i] = (word_sizes.cumsum()[word_id] - 1) - point
        single[i] = word_sizes[word_id] == 1
    return dict(target_index=active, upper_offset=upper, residuals=residual_count,
                words=word_count, end_distance=within, singleton=single.astype(bool))


def replaced_halves(ctx, previous, name, meta, streams):
    location, protocol, _ = inputs.source(previous)
    images, _ = inputs.prior.frozen_inputs(name, "dev", location, protocol)
    if len(images) % 2:
        raise ValueError("The fixed half-roster donor requires an even roster")
    donors = (meta["rows"] + len(images) // 2) % len(images)
    start = meta["cuts"] - inputs.WINDOW
    windows = {}
    for name, a, b in (("earliest", 0, HALF), ("nearest", HALF, 2 * HALF)):
        changed = streams["raw"].copy().astype(np.uint8)
        changed[:, a:b] = images[donors[:, None], start[:, None] + np.arange(a, b)]
        np.testing.assert_array_equal(changed[:, -inputs.TAIL:], streams["tail"])
        encoded, _ = inputs.wide_bpe(ctx, changed, meta["cuts"])
        inverse, _, _, _ = inputs.prior.decode(ctx, encoded, meta["cuts"], "short", ctx.widths())
        np.testing.assert_array_equal(inverse[:, -inputs.WINDOW:], changed)
        residual = inputs.unmerged(ctx, changed, meta["cuts"], encoded)
        windows[name] = {"raw": changed, "bpe": encoded, "delta": residual}
    return windows


def one_dataset(run, name, previous, output):
    meta, streams, _ = inputs.panel(previous, name, "dev")
    classes = evaluation.images_by_class(previous, name)
    ctx = inputs.prior.context(name)
    cells = test_read_path(ctx, meta, streams)
    replacement = replaced_halves(ctx, previous, name, meta, streams)
    variants = ("raw", "bpe", "delta")
    pairs = {f"{arm}-{group}": (f"{arm}-true", f"{arm}-{group}") for arm in variants for group in replacement}
    by_seed = {}
    fixed = np.full(len(meta["rows"]) // inputs.BATCH, inputs.WINDOW)
    required_cost = len(meta["rows"]) * (inputs.WINDOW + 1)
    if len(set(cells["upper_offset"] // HALF)) != 1:
        raise ValueError("Interpretation of the fixed halves needs two separate upper-neighbor strata")
    for seed in DATA.SEEDS:
        observed = evaluation.read_scores(run, name, seed, meta, variants)
        tracked = {}
        for arm in variants:
            head = evaluation.load_head(run, name, seed, arm, ctx)
            meaning = streams[arm] if arm in streams else inputs.unmerged(ctx, streams["raw"], meta["cuts"], streams["bpe"])
            reference, common = evaluation.score(head, meta, meaning, width=fixed)
            assert common == required_cost
            np.testing.assert_allclose(reference, observed[f"{arm}-full"], rtol=0, atol=2e-5)
            tracked[f"{arm}-true"] = reference
            for part, changed in replacement.items():
                tracked[f"{arm}-{part}"], paid = evaluation.score(head, meta, changed[arm], width=fixed)
                assert paid == common
        by_seed[seed] = tracked
        DATA.write_arrays(output / f"{name}-{seed}.npz", **meta, **tracked)
    aggregated = evaluation.merged(by_seed)
    analyses = evaluation.summarize(aggregated, pairs, meta, classes, 71304)
    groups = {"cross": np.ones(len(cells["target_index"]), dtype=bool),
              "strong": meta["strong"][cells["target_index"]], "one-token": cells["words"] == 1,
              "multiple-tokens": cells["words"] > 1}
    reads = {}
    for label, selected in groups.items():
        if not selected.any():
            continue
        rows = cells["target_index"][selected]
        reads[label] = dict(targets=len(rows), average_residuals=float(cells["residuals"][selected].mean()),
                            average_bpe_words=float(cells["words"][selected].mean()),
                            max_bpe_words=int(cells["words"][selected].max()),
                            inside_rate=float((cells["end_distance"][selected] > 0).mean()),
                            bpe_raw_nll=evaluation.paired.stats(aggregated["raw-true"][rows], aggregated["bpe-true"][rows],
                                                                  meta["rows"][rows], classes, 71803))
    DATA.write_arrays(output / f"{name}-read-path.npz", **cells)
    return dict(histories=analyses, upper_half="earliest" if cells["upper_offset"][0] < HALF else "nearest",
                paid_per_arm=required_cost, read_path=reads)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=inputs.RUN)
    args = parser.parse_args()
    inputs.prior.HISTORY.configure_cpu()
    torch.use_deterministic_algorithms(True)
    previous, _ = inputs.qualified(args.run)
    folder = args.run / "history"
    folder.mkdir()
    output = {}
    for name in DATA.DATASETS:
        result = one_dataset(args.run, name, previous, folder)
        output[name] = result
        print(name, result["upper_half"], {k: v["cross"]["delta"] for k, v in result["histories"].items()},
              result["read_path"]["cross"]["average_bpe_words"], flush=True)
    DATA.files.save(folder / "report.json", output)


if __name__ == "__main__":
    main()
