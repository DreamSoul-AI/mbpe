"""Paired original-byte losses and history controls for the fixed-window token query."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

import fixed_window_wall_score as paired
import generic_window_data as inputs
import generic_window_head as model


DATA = inputs.DATA
MARGIN = 0.01
CONDITIONS = {
    "bpe-raw": ("raw-full", "bpe-full"),
    "bpe-raw-half": ("raw-half", "bpe-half"),
    "raw-mask": ("raw-full", "raw-masked"),
    "bpe-mask": ("bpe-full", "bpe-masked"),
    "raw-fitted-tail": ("raw-full", "tail-full"),
    "bpe-fitted-tail": ("bpe-full", "tail-full"),
    "raw-minus-marginal": ("fit-marginal", "raw-full"),
    "bpe-minus-marginal": ("fit-marginal", "bpe-full"),
    "tail-minus-marginal": ("fit-marginal", "tail-full"),
}


def arm_path(run, name, seed, arm):
    return run / f"{name}-{seed}-{arm}"


def load_head(run, name, seed, arm, ctx, *, half=False):
    path = arm_path(run, name, seed, arm)
    receipt = DATA.files.read(path / "fit.json")
    if receipt["steps"] != model.TOTAL_STEPS[name] or receipt["adamw_steps"] != [receipt["steps"]]:
        raise ValueError(f"Incomplete fitted model in {path}")
    key = "half" if half else "model"
    checkpoint = DATA.check_path(path / f"{key}.pt", receipt[f"{key}_sha256"])
    head = model.initialized(ctx, seed).eval()
    head.load_state_dict(torch.load(checkpoint, weights_only=True))
    return head


@torch.no_grad()
def score(head, metadata, stream, *, mask_old=False, width=None):
    cuts, labels = metadata["cuts"], metadata["labels"]
    output = np.empty(len(cuts), dtype=np.float32)
    paid = 0
    for start in range(0, len(cuts), inputs.BATCH):
        limit = None if width is None else int(width[start // inputs.BATCH])
        ids, cut, y, positions = model.batch(stream, cuts, labels, start, mask_old=mask_old, padded_width=limit)
        end = start + inputs.BATCH
        output[start:end] = F.cross_entropy(head(ids, cut), y, reduction="none").numpy()
        paid += positions
    if not np.isfinite(output).all():
        raise FloatingPointError("The same original target received a nonfinite probability")
    return output, paid


def widths(stream):
    counts = (stream != inputs.PAD).sum(1)
    return counts.reshape(-1, inputs.BATCH).max(1)


def summarize(values, comparison, metadata, classes, bootstrap_seed, *, additional=None):
    n = len(metadata["rows"])
    scopes = {"all": np.ones(n, dtype=bool), "cross": metadata["cross"], "strong": metadata["strong"]}
    if additional is not None:
        scopes["changed"] = additional
    return {pair: {group: paired.stats(values[a][selected], values[b][selected], metadata["rows"][selected],
                                       classes, bootstrap_seed + i)
                   for i, (group, selected) in enumerate(scopes.items())}
            for pair, (a, b) in comparison.items()}


def images_by_class(previous, name):
    location, _, _ = inputs.source(previous)
    identities = DATA.files.read(location / name / "identities.json")["dev"]
    return np.asarray([row.get("label", 0) for row in identities], dtype=np.int64)


def merged(by_seed):
    return {key: np.stack([value[key] for value in by_seed.values()]).mean(0, dtype=np.float64)
            for key in next(iter(by_seed.values()))}


def base_scores(run, name, *, delta=False):
    previous, gate = inputs.qualified(run)
    meta, streams, _ = inputs.panel(previous, name, "dev")
    ctx = inputs.prior.context(name)
    arms = inputs.BASE_ARMS
    if delta:
        streams["delta"] = inputs.unmerged(ctx, streams["raw"], meta["cuts"], streams["bpe"])
        arms = ("delta",)
    dev_cost = gate["roles"][f"{name}-dev"]["costs"]
    for seed in DATA.SEEDS:
        for arm in arms:
            directory = arm_path(run, name, seed, arm)
            head = load_head(run, name, seed, arm, ctx)
            half = load_head(run, name, seed, arm, ctx, half=True)
            values, paid = {}, {}
            values["full"], paid["full"] = score(head, meta, streams[arm])
            values["half"], paid["half"] = score(half, meta, streams[arm])
            assert paid["full"] == paid["half"] == dev_cost["raw" if arm == "delta" else arm]["paid"]
            if arm != "tail":
                values["masked"], paid["masked"] = score(head, meta, streams[arm], mask_old=True)
                crop, paid["crop"] = score(head, meta, streams["tail"])
                torch.testing.assert_close(torch.from_numpy(crop), torch.from_numpy(values["masked"]), rtol=0, atol=2e-5)
                assert paid["masked"] == paid["full"] and paid["crop"] == dev_cost["tail"]["paid"]
            else:
                crop = values["full"]
            result = directory / "scores.npz"
            DATA.write_arrays(result, **{key: meta[key] for key in DATA.KEYS}, **values, cropped=crop)
            DATA.files.save(directory / "score.json", dict(paid=paid, scores_sha256=DATA.digest(result),
                             max_crop_nll_error=float(np.max(np.abs(crop - values.get("masked", crop)))), at_utc=DATA.files.utc()))
            print(name, seed, arm, paid, flush=True)


def read_scores(run, name, seed, metadata, arms):
    result = {}
    for arm in arms:
        directory = arm_path(run, name, seed, arm)
        proof = DATA.files.read(directory / "score.json")
        path = DATA.check_path(directory / "scores.npz", proof["scores_sha256"])
        with np.load(path, allow_pickle=False) as assays:
            for key in DATA.KEYS:
                np.testing.assert_array_equal(assays[key], metadata[key])
            for key in set(assays.files) - set(DATA.KEYS):
                result[f"{arm}-{key}"] = assays[key]
    return result


def report(run, *, dataset=None, delta=False):
    previous, gate = inputs.qualified(run)
    out = {}
    for name in DATA.DATASETS:
        if dataset is not None and dataset != name:
            continue
        meta, _, _ = inputs.panel(previous, name, "dev")
        classes = images_by_class(previous, name)
        engines = ("raw", "bpe", "delta") if delta else inputs.BASE_ARMS
        values = {seed: read_scores(run, name, seed, meta, engines) for seed in DATA.SEEDS}
        for seed, scored in values.items():
            training, _, _ = inputs.panel(previous, name, f"train-{seed}")
            counts = np.bincount(training["labels"], minlength=256) + 1
            scored["fit-marginal"] = -np.log(counts[meta["labels"]] / counts.sum())
        comparisons = ({"bpe-raw": ("raw-full", "bpe-full"), "delta-raw": ("raw-full", "delta-full"),
                        "bpe-delta": ("delta-full", "bpe-full"), "delta-mask": ("delta-full", "delta-masked")}
                       if delta else CONDITIONS)
        estimates = {str(seed): summarize(scored, comparisons, meta, classes, seed) for seed, scored in values.items()}
        center = summarize(merged(values), comparisons, meta, classes, 91871)
        result = dict(seed_mean=center, by_seed=estimates, input_account=gate["roles"][f"{name}-dev"]["costs"],
                      uniform_nll=float(np.log(256)))
        if not delta:
            capability = {arm: all(item[f"{arm}-mask"]["cross"]["delta"] > 0 for item in estimates.values())
                          and center[f"{arm}-mask"]["cross"]["paired_image_ci95"][0] > 0
                          for arm in ("raw", "bpe")}
            intervals = [*estimates.values(), center]
            noninferior = {scope: all(item["bpe-raw"][scope]["paired_image_ci95"][1] < MARGIN for item in intervals)
                           for scope in ("all", "cross", "strong")}
            counts = result["input_account"]
            passed = all(capability.values()) and all(noninferior[s] for s in ("all", "cross"))
            passed &= counts["bpe"]["paid"] < counts["raw"]["paid"]
            result.update(capability=capability, noninferiority=noninferior, headline_pass=passed)
        out[name] = result
        print(name, {key: result[key] for key in ("capability", "noninferiority", "headline_pass") if key in result},
              {key: center[key]["all"]["delta"] for key in comparisons}, flush=True)
    if delta:
        DATA.files.save(run / f"delta-report-{dataset or 'both'}.json", out)
    else:
        DATA.files.save(run / "report.json", out)


def donor(run):
    previous, _ = inputs.qualified(run)
    destination = run / "donor"
    destination.mkdir()
    out = {}
    for name in DATA.DATASETS:
        meta, streams, _ = inputs.panel(previous, name, "dev")
        classes = images_by_class(previous, name)
        ctx = inputs.prior.context(name)
        donor_streams, rows = inputs.swapped(previous, name, meta, streams)
        changed = (donor_streams["raw"][:, :inputs.WINDOW - inputs.TAIL] != streams["raw"][:, :inputs.WINDOW - inputs.TAIL]).any(1)
        comparisons = {f"{arm}-donor": (f"{arm}-true", f"{arm}-donor") for arm in donor_streams}
        values, positions = {}, {}
        for seed in DATA.SEEDS:
            values[seed], positions[str(seed)] = {}, {}
            reference = read_scores(run, name, seed, meta, ("raw", "bpe"))
            for arm in donor_streams:
                head = load_head(run, name, seed, arm, ctx)
                fixed = np.full(len(rows) // inputs.BATCH, inputs.WINDOW)
                actual, alt = streams[arm], donor_streams[arm]
                actual_scores, common = score(head, meta, actual, width=fixed)
                donor_scores, common_donor = score(head, meta, alt, width=fixed)
                natural_donor, paid_donor = score(head, meta, alt)
                np.testing.assert_allclose(actual_scores, reference[f"{arm}-full"], rtol=0, atol=2e-5)
                np.testing.assert_allclose(donor_scores, natural_donor, rtol=0, atol=2e-5)
                assert common == common_donor == len(rows) * (inputs.WINDOW + 1)
                positions[str(seed)][arm] = dict(common=common, donor_natural=paid_donor,
                                                  true_natural=inputs.positions(actual)["paid"])
                values[seed][f"{arm}-true"] = actual_scores
                values[seed][f"{arm}-donor"] = donor_scores
            DATA.write_arrays(destination / f"{name}-{seed}.npz", **meta, donors=rows, changed=changed, **values[seed])
        out[name] = dict(by_seed={str(seed): summarize(group, comparisons, meta, classes, seed, additional=changed)
                                 for seed, group in values.items()},
                         seed_mean=summarize(merged(values), comparisons, meta, classes, 76191, additional=changed),
                         changed_targets=int(changed.sum()), costs=positions)
        print(name, int(changed.sum()), {k: v["cross"]["delta"] for k, v in out[name]["seed_mean"].items()}, flush=True)
    DATA.files.save(destination / "report.json", out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("score", "report", "donor"))
    parser.add_argument("--run", type=Path, default=inputs.RUN)
    parser.add_argument("--dataset", choices=DATA.DATASETS)
    parser.add_argument("--delta", action="store_true")
    args = parser.parse_args()
    inputs.prior.HISTORY.configure_cpu()
    torch.use_deterministic_algorithms(True)
    if args.phase == "score":
        for name in (args.dataset,) if args.dataset else DATA.DATASETS:
            base_scores(args.run, name, delta=args.delta)
    elif args.phase == "report":
        report(args.run, dataset=args.dataset, delta=args.delta)
    else:
        donor(args.run)


if __name__ == "__main__":
    main()
