"""Read back paired next-integer model scores with actual paid positions and parent intervals."""

import argparse
from pathlib import Path

import numpy as np

import irregular_domain_ar as ar
import irregular_domain_ar_data as data
import irregular_domain_codec as codec
import irregular_domain_study as study


def rows_at(run, role):
    receipt = study.read(run / f"seal-{role}.json")
    return study.read_lines(study.checked(run / f"targets-{role}.jsonl", receipt["target_sha256"]))


def common_center(row):
    return next((value for value, usable in zip(row["values"], row["accepted"], strict=True) if usable), 0)


def events(centers, targets):
    difference = targets - centers
    outside = np.abs(difference) > ar.WINDOW
    return np.where(outside, ar.ESCAPE_EVENT, difference + ar.WINDOW), outside


def exact_numpy(logits, centers, targets):
    """Use an independent array calculation for both the output event and signed-integer mass."""
    lower = np.maximum(codec.MIN_VALUE, centers - ar.WINDOW)
    upper = np.minimum(codec.MAX_VALUE, centers + ar.WINDOW)
    event_ids, outside = events(centers, targets)
    positions = centers[:, None] + np.arange(-ar.WINDOW, ar.WINDOW + 1, dtype=np.int64)[None, :]
    valid = (positions >= lower[:, None]) & (positions <= upper[:, None])
    masked = logits.astype(np.float64, copy=True)
    masked[:, :ar.ESCAPE_EVENT] = np.where(valid, masked[:, :ar.ESCAPE_EVENT], -np.inf)
    maximum = masked.max(axis=1)
    norm = maximum + np.log(np.exp(masked - maximum[:, None]).sum(axis=1))
    event = norm - masked[np.arange(len(centers)), event_ids]
    tail = outside * np.log(2**32 - (upper - lower + 1))
    return event, tail


def score_at(run, arm, seed, ordered):
    label = ar.label_for(arm, seed)
    receipt = study.read(run / f"score-{label}.json")
    file = study.checked(run / f"scores-{label}.npz", receipt["scores_sha256"])
    with np.load(file, allow_pickle=False) as loaded:
        arrays = {key: loaded[key] for key in loaded.files}
    order = arrays["order"]
    centers = np.asarray([common_center(ordered[i]) for i in order], dtype=np.int64)
    targets = np.asarray([ordered[i]["target"] for i in order], dtype=np.int64)
    if (not np.array_equal(centers, arrays["centers"]) or not np.array_equal(targets, arrays["targets"])
            or np.unique(order).size != len(ordered)):
        raise ValueError("actual head centers, target identities or schedule changed")
    event, tail = exact_numpy(arrays["logits"], centers, targets)
    np.testing.assert_allclose(event + tail, arrays["nll"], rtol=0, atol=1e-8)
    if arrays["batch_widths"].sum() * study.BATCH != receipt["actual_positions"]:
        raise ValueError("reported paid positions differ from actual B8 widths")
    arrays.update(event_NLL=event, uniform_tail=tail)
    return arrays


def scopes(rows):
    families = np.asarray([row["family"] for row in rows])
    fitted = np.isin(families, data.FIT_FAMILIES)
    return {"all": np.ones(len(rows), dtype=bool), "head_fitted_families": fitted,
            "head_held_families": ~fitted, **{family: families == family for family in study.FAMILIES}}


def intervals(diffs, parent):
    _, membership, counts = np.unique(parent, return_inverse=True, return_counts=True)
    group = np.bincount(membership, weights=diffs)
    selection = np.random.default_rng(781379).integers(0, len(group), size=(4096, len(group)))
    estimates = group[selection].sum(axis=1) / counts[selection].sum(axis=1)
    lo, high_one, hi = np.quantile(estimates, (.025, .95, .975)).tolist()
    return dict(mean=float(diffs.mean()), interval_95=[lo, hi], one_sided_upper_95=high_one,
                paired_mothers=len(group))


def details(scores, selector):
    selected = scores["nll"][selector]
    tail = scores["uniform_tail"][selector]
    outside = tail > 0
    within = selected[~outside]
    bill = selector.reshape(-1, study.BATCH)
    homogeneous = np.all(bill == bill[:, :1])
    paid = int(study.BATCH * scores["batch_widths"][bill[:, 0]].sum()) if homogeneous else None
    return dict(mean_nll=float(selected.mean()), total_targets=len(selected), outside_targets=int(outside.sum()),
                mean_event_nll=float(scores["event_NLL"][selector].mean()), mean_tail=float(tail.mean()),
                inside_mean_nll=float(within.mean()) if len(within) else None,
                active=int(scores["actual_lengths"][selector].sum()), paid=paid)


def input_reads(rows, selector):
    chosen = [row for row, valid in zip(rows, selector, strict=True) if valid]
    accepted = sum(sum(x["accepted"]) for x in chosen)
    reads = {}
    for arm in data.ARMS:
        record = [row["reads"][arm] for row in chosen]
        reads[arm] = dict(potential_within_cap=sum(sum(0 < n <= data.CAP for n in row["potential"]) for row in record),
                          observed_neighbours=sum(sum(n > 0 for n in row["potential"]) for row in record),
                          visited_original_values=sum(row["original_values"] for row in record),
                          touched_source_atoms=sum(row["source_atoms"] for row in record),
                          max_read_union=max(row["original_values"] for row in record))
    return dict(cases=len(chosen), present_common_taps=accepted, examples_with_taps=sum(any(row["accepted"]) for row in chosen),
                arms=reads)


def fit_only_prior(fit, rows):
    train_center = np.asarray([common_center(row) for row in fit], dtype=np.int64)
    train_targets = np.asarray([row["target"] for row in fit], dtype=np.int64)
    encoded, _ = events(train_center, train_targets)
    histogram = np.bincount(encoded, minlength=ar.EVENTS) + 1
    targets = np.asarray([row["target"] for row in rows], dtype=np.int64)
    centers = np.asarray([common_center(row) for row in rows], dtype=np.int64)
    logits = np.broadcast_to(np.log(histogram), (len(rows), ar.EVENTS))
    event, tail = exact_numpy(logits, centers, targets)
    order = {"all": np.ones(len(rows), dtype=bool), **scopes(rows)}
    return {scope: {"nll": float((event + tail)[select].mean()), "event_nll": float(event[select].mean())}
            for scope, select in order.items()}


def report(run):
    target_rows = rows_at(run, "development")
    summary = {"seeds": {}}
    for seed in ar.SEEDS:
        scores = {arm: score_at(run, arm, seed, target_rows) for arm in data.ARMS}
        order = scores[data.ARMS[0]]["order"]
        if any(not np.array_equal(order, s["order"]) for s in scores.values()):
            raise ValueError("actual development schedules differed")
        rows = [target_rows[i] for i in order]
        parent = np.asarray([row["parent"] for row in rows])
        subsets = scopes(rows)
        seen = {}
        for group, selector in subsets.items():
            per_arm = {arm: details(s, selector) for arm, s in scores.items()}
            pairs = {}
            for test, base in ((data.ARMS[2], data.ARMS[1]), (data.ARMS[2], data.ARMS[0]), (data.ARMS[1], data.ARMS[0])):
                result = intervals((scores[test]["nll"] - scores[base]["nll"])[selector], parent[selector])
                result["paid_saving"] = 1 - per_arm[test]["paid"] / per_arm[base]["paid"]
                pairs[f"{test}/{base}"] = result
            seen[group] = dict(arms=per_arm, paired=pairs, reads=input_reads(rows, selector))
        summary["seeds"][str(seed)] = seen
    summary["fit_only_event_prior"] = fit_only_prior(rows_at(run, "fit"), target_rows)
    study.save(run / "result.json", summary)


def report_short(run):
    from irregular_domain_ar_read_control import SHORT, short_label

    metadata = rows_at(run, "development")
    output = {}
    for seed in ar.SEEDS:
        scores, tickets = {}, {}
        for policy in ("common", "own"):
            for arm in data.ARMS:
                label = short_label(policy, arm, seed)
                receipt = study.read(run / f"short-{label}.json")
                path = study.checked(run / f"short-scores-{label}.npz", receipt["scores_sha256"])
                with np.load(path, allow_pickle=False) as loaded:
                    score = {key: loaded[key] for key in loaded.files}
                event, tail = exact_numpy(score["logits"], score["centers"], score["targets"])
                np.testing.assert_allclose(event + tail, score["nll"], atol=1e-8, rtol=0)
                score.update(event_NLL=event, uniform_tail=tail)
                scores[policy, arm] = score
                tickets[policy, arm] = receipt
        source = scores["common", "raw"]
        rows = [metadata[i] for i in source["order"]]
        parent = np.asarray([row["parent"] for row in rows])
        if (any(not np.array_equal(value["order"], source["order"])
                or not np.array_equal(value["targets"], source["targets"]) for value in scores.values())
                or len({part["training_order_sha256"] for part in tickets.values()}) != 1
                or len({part["initialization"] for part in tickets.values()}) != 1
                or {part["updates"] for part in tickets.values()} != {SHORT}):
            raise ValueError("short policies used different target or initialization budgets")
        for arm in data.ARMS:
            common, own = scores["common", arm], scores["own", arm]
            if (not np.array_equal(common["actual_lengths"], own["actual_lengths"])
                    or not np.array_equal(common["batch_widths"], own["batch_widths"])):
                raise ValueError("supplemental read policy changed the positions actually paid")
        if not np.array_equal(scores["own", "raw"]["centers"], scores["own", data.ARMS[2]]["centers"]):
            raise ValueError("bounded and original arms do not share the native center")
        groups = {}
        for group, selection in scopes(rows).items():
            arms = {f"{policy}/{arm}": details(value, selection) for (policy, arm), value in scores.items()}
            pairs = {arm: intervals((scores["own", arm]["nll"] - scores["common", arm]["nll"])[selection],
                                    parent[selection]) for arm in data.ARMS}
            between = intervals((scores["own", data.ARMS[2]]["nll"] - scores["own", "raw"]["nll"])[selection],
                                parent[selection])
            groups[group] = dict(arms=arms, own_minus_common=pairs, own_reset_minus_raw=between)
        output[str(seed)] = groups
    study.save(run / "short-result.json", output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=data.RUN)
    parser.add_argument("--short", action="store_true")
    args = parser.parse_args()
    data.pin()
    (report_short if args.short else report)(args.run)
