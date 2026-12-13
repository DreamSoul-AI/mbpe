"""Read out the four models on the same earlier-history interventions."""

import argparse
from pathlib import Path

import numpy as np
import torch

import generic_window_data as earlier
import generic_window_eval as evaluation
import raw_bpe_factor_data as inputs
import raw_bpe_factor_eval as factors


DATA = inputs.DATA


def frozen_pairs(old, name, manifest):
    by_seed = {}
    for seed in DATA.SEEDS:
        source = factors.owned(old / "matched-pixel" / f"{name}-{seed}.npz", manifest)
        with np.load(source, allow_pickle=False) as saved:
            by_seed[seed] = {k: saved[k] for k in saved.files}
    common = (*earlier.META, "upper_offset", "foil_offset", "initial_value", "replacement")
    reference = {k: by_seed[DATA.SEEDS[0]][k] for k in common}
    for key in reference:
        np.testing.assert_array_equal(reference[key], by_seed[DATA.SEEDS[1]][key])
    return reference, by_seed


def revised(ctx, meta, streams, paired):
    keys = meta["rows"] * 4096 + meta["cuts"]
    allowed = paired["rows"] * 4096 + paired["cuts"]
    order = np.argsort(keys)
    positions = order[np.searchsorted(keys[order], allowed)]
    assert len(np.unique(positions)) == len(allowed) and paired["cross"].all()
    for key in earlier.META:
        np.testing.assert_array_equal(meta[key][positions], paired[key])
    raw = streams["raw"].astype(np.uint8)
    variant = {}
    for label, coordinate in (("above", paired["upper_offset"]), ("foil", paired["foil_offset"])):
        assert np.all((coordinate >= 0) & (coordinate < inputs.WINDOW - inputs.TAIL))
        np.testing.assert_array_equal(raw[positions, coordinate], paired["initial_value"])
        altered = raw.copy()
        altered[positions, coordinate] = paired["replacement"]
        np.testing.assert_array_equal((altered != raw).sum(1), np.isin(np.arange(len(keys)), positions))
        np.testing.assert_array_equal(altered[:, -inputs.TAIL:], streams["tail"])
        ids, lengths = factors.packed_remaining(ctx, altered)
        variant[label] = (ids, lengths)
    return positions, variant


def token_signature(packet, lengths):
    real = packet[packet != inputs.PAD]
    spans = lengths[real]
    ends = spans.cumsum()
    assert ends[-1] == inputs.WINDOW
    return np.repeat(np.column_stack((real, ends - spans, ends)), spans, axis=0)


def mechanism(run, name, old, previous, gate, manifest, output):
    reference, former = frozen_pairs(old, name, manifest)
    meta, streams, _ = earlier.panel(previous, name, "dev")
    normal = inputs.case(run, name, "dev", gate)
    ctx = inputs.context(run, name, gate)
    selected, variants = revised(ctx, meta, streams, reference)
    shape = np.full(len(meta["rows"]) // inputs.BATCH, inputs.WINDOW)
    span = ctx.widths()
    base = np.stack([token_signature(row, span) for row in normal["ids"][selected]])
    changes = {}
    for label, (ids, _) in variants.items():
        recomputed = np.stack([token_signature(row, span) for row in ids[selected]])
        touched = np.any(recomputed != base, axis=2)
        assert not touched[:, -inputs.TAIL:].any()
        changes[label] = dict(mean_retokenized_old_bytes=float(touched.sum(1).mean()), maximum=int(touched.sum(1).max()))
    new_scores = {}
    whole_mask, decomposed = {}, {}
    difference_ctx = earlier.prior.context(name)
    single_residual = earlier.unmerged(difference_ctx, streams["raw"], meta["cuts"], streams["bpe"])
    for seed in DATA.SEEDS:
        head = factors.loaded(run, name, seed, ctx)
        values = {}
        for label, (ids, _) in variants.items():
            values[label], paid = evaluation.score(head, meta, ids, width=shape)
            assert paid == len(meta["rows"]) * (inputs.WINDOW + 1)
        new_scores[seed] = {f"direct-{key}": item[selected] for key, item in values.items()}
        for arm in ("raw", "delta", "bpe"):
            for case in ("above", "foil"):
                key = f"{arm}-{case}"
                new_scores[seed][key] = former[seed][key]
        DATA.write_arrays(output / f"{name}-{seed}.npz", **reference, **new_scores[seed])
        frozen = evaluation.read_scores(old, name, seed, meta, ("raw", "delta", "bpe"))
        for arm in ("raw", "delta", "bpe"):
            whole_mask.setdefault(seed, {})[arm] = frozen[f"{arm}-masked"].astype(np.float64) - frozen[f"{arm}-full"]
        local = training_path(run, name, seed)
        with np.load(local, allow_pickle=False) as saved:
            for key in DATA.KEYS:
                np.testing.assert_array_equal(saved[key], meta[key])
            whole_mask[seed]["direct"] = saved["masked"].astype(np.float64) - saved["full"]
            native_direct = saved["full"]
        series = {}
        for arm, trained, compressed, singleton, original_fit, old_full in (
                ("direct", head, normal["ids"], streams["raw"], frozen["raw-full"], native_direct),
                ("bpe", evaluation.load_head(old, name, seed, "bpe", difference_ctx), streams["bpe"], single_residual,
                 frozen["delta-full"], frozen["bpe-full"])):
            intact, paid_a = evaluation.score(trained, meta, compressed, width=shape)
            split, paid_b = evaluation.score(trained, meta, singleton, width=shape)
            assert paid_a == paid_b == len(meta["rows"]) * (inputs.WINDOW + 1)
            np.testing.assert_allclose(intact, old_full, rtol=0, atol=2e-5)
            series.update({f"{arm}-intact": intact, f"{arm}-split": split, f"{arm}-literal-fit": original_fit})
        decomposed[seed] = series
        DATA.write_arrays(output / f"{name}-{seed}-split.npz", **meta, **series)
    by_condition = evaluation.merged(new_scores)
    classes = evaluation.images_by_class(previous, name)
    cut_pair = {arm: (f"{arm}-foil", f"{arm}-above") for arm in factors.CELLS}
    matched = evaluation.summarize(by_condition, cut_pair, reference, classes, 52963)
    whole = evaluation.merged(whole_mask)
    whole["zero"] = np.zeros(len(meta["rows"]), dtype=np.float64)
    contrast = {arm: ("zero", arm) for arm in factors.CELLS}
    contrast.update(direct_minus_raw=("raw", "direct"), difference_at_merge=("direct", "bpe"))
    masking = evaluation.summarize(whole, contrast, meta, classes, 94814)
    effects = {f"{arm}-{label}": (f"{arm}-{a}", f"{arm}-{b}") for arm in ("direct", "bpe")
               for label, a, b in (("total", "literal-fit", "intact"), ("segmentation", "split", "intact"),
                                   ("fit", "literal-fit", "split"))}
    split_report = evaluation.summarize(evaluation.merged(decomposed), effects, meta, classes, 71383)
    return dict(matched=matched, full_early_mask=masking, covered_targets=len(selected), retokenized=changes,
                splitting=split_report)


def training_path(run, name, seed):
    path = factors.training.target(run, name, seed)
    sha = DATA.files.read(path / "score.json")["scores_sha256"]
    return DATA.check_path(path / "scores.npz", sha)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=inputs.RUN)
    args = parser.parse_args()
    earlier.prior.HISTORY.configure_cpu()
    torch.use_deterministic_algorithms(True)
    gate, old, previous = inputs.checked(args.run)
    _, manifest = inputs.prior_manifest(old)
    destination = args.run / "history"
    destination.mkdir()
    report = {}
    for name in DATA.DATASETS:
        report[name] = mechanism(args.run, name, old, previous, gate, manifest, destination)
        print(name, {k: round(v["all"]["delta"], 5) for k, v in report[name]["matched"].items()}, flush=True)
    DATA.files.save(destination / "report.json", report)


if __name__ == "__main__":
    main()
