"""Independently replay and compare topology ablations at fixed BPE rules."""
import argparse
from hashlib import sha256
import itertools
import json
import os
from pathlib import Path

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np


def verified_affected(entry, split, target_indices, identities):
    rows = entry["images"][split]
    if [row["sha256"] for row in rows] != identities:
        raise ValueError("Encoded images do not match the frozen split")
    affected = np.zeros((len(rows), len(target_indices)), dtype=bool)
    expansion = entry["word_256_expands_to"]
    for index, row in enumerate(rows):
        raw = bytearray()
        first_end = None
        for token in row["ids"]:
            if token == 256:
                if expansion is None or len(expansion) != 2:
                    raise ValueError("Merged token requires a two-byte expansion")
                raw.extend(expansion)
                if first_end is None:
                    first_end = len(raw)
            else:
                raw.append(token)
        if len(raw) != 3072 or sha256(raw).hexdigest() != row["sha256"]:
            raise ValueError("Independent token replay changed an image")
        if len(row["ids"]) != row["positions"] or row["activation_bytes"] != 384 * row["positions"]:
            raise ValueError("Inconsistent full-image position accounting")
        if first_end is not None:
            affected[index] = target_indices >= first_end
    return affected


def paired_summary(difference, affected, draws):
    per_image = difference.mean(axis=1)
    intervals = np.percentile(per_image[draws].mean(axis=1), [2.5, 97.5])
    return {
        "mean_nats_per_sampled_byte": float(per_image.mean()),
        "image_bootstrap_interval": intervals.tolist(),
        "affected_targets": int(affected.sum()),
        "mean_nats_on_affected_targets": float(difference[affected].mean()) if affected.any() else None,
        "affected_images": int(affected.any(axis=1).sum()),
        "images_lower_nll": int(np.sum(per_image < -1e-5)),
        "images_higher_nll": int(np.sum(per_image > 1e-5)),
    }


def rank_agreement(receipt):
    candidates = [entry for entry in receipt["candidates"][1:]
                  if entry["score"]["affected_targets"] and entry["test"]["affected_targets"]]
    products = [
        (a["score"]["delta_nats"] - b["score"]["delta_nats"])
        * (a["test"]["delta_nats"] - b["test"]["delta_nats"])
        for a, b in itertools.combinations(candidates, 2)
    ]
    return {"concordant": sum(value > 0 for value in products),
            "discordant": sum(value < 0 for value in products), "ties": products.count(0)}


def selection_stability(receipt, draws):
    """Descriptive score-split resampling under the preregistered selection rule."""
    entries = receipt["candidates"][1:]
    rows = receipt["splits"]["score"]
    identities = [row["sha256"] for row in rows]
    indices = np.asarray(receipt["sampled_target_indices"], dtype=int)
    losses, savings, support = [], [], []
    for entry in entries:
        per_image = np.asarray(entry["score"]["per_image_target_nll"], dtype=float).mean(axis=1)
        positions = np.asarray([row["positions"] for row in entry["images"]["score"]])
        affected = verified_affected(entry, "score", indices, identities).any(axis=1)
        losses.append(per_image[draws].mean(axis=1))
        savings.append((3072 - positions)[draws].mean(axis=1))
        support.append(affected[draws].any(axis=1))
    eligible = (np.asarray(savings) >= 0.85 * savings[0]) & np.asarray(support)
    selected = np.argmin(np.where(eligible, losses, np.inf), axis=0)
    selected[~eligible.any(axis=0)] = len(entries)
    counts = np.bincount(selected, minlength=len(entries) + 1)
    return [{"pair": entry["pair"], "draws": int(count)} for entry, count in zip(entries, counts)] + [
        {"pair": None, "draws": int(counts[-1])}
    ]


def compare(control, intervention, factor="topology"):
    invariant = "adaptation" if factor == "topology" else "attention_topology"
    for key in ("model", "protocol", invariant, "sampled_target_indices", "splits", "frequency_choice"):
        if control[key] != intervention[key]:
            raise ValueError(f"Both conditions must share {key}")
    if factor == "topology":
        labels = [receipt["attention_topology"] for receipt in (control, intervention)]
    else:
        labels = ["fitted" if isinstance(receipt["adaptation"], dict) else "mean"
                  for receipt in (control, intervention)]
    if len(set(labels)) != 2:
        raise ValueError("Comparison requires two distinct conditions")
    conditions = list(zip(labels, (control, intervention), strict=True))
    target_indices = np.asarray(control["sampled_target_indices"], dtype=int)
    result = {
        "control": labels[0],
        "intervention": labels[1],
        "rank_agreement": {label: rank_agreement(receipt) for label, receipt in conditions},
        "frequency_choice": control["frequency_choice"],
        "loss_choices": {label: receipt["loss_choice"] for label, receipt in conditions},
        "splits": {},
    }
    rng = np.random.default_rng(191120)
    for split in ("score", "test"):
        identities = [item["sha256"] for item in control["splits"][split]]
        draws = rng.integers(len(identities), size=(10_000, len(identities)))
        if split == "score":
            result["score_selection_bootstrap"] = {
                label: selection_stability(receipt, draws) for label, receipt in conditions
            }
        rows = []
        for a, b in zip(control["candidates"], intervention["candidates"], strict=True):
            if (a["pair"] != b["pair"] or a["word_256_expands_to"] != b["word_256_expands_to"]
                    or a["images"][split] != b["images"][split]):
                raise ValueError("Topology conditions have different token streams")
            affected = verified_affected(a, split, target_indices, identities)
            values = [np.asarray(entry[split]["per_image_target_nll"]) for entry in (a, b)]
            for entry, nll in zip((a, b), values):
                if nll.shape != affected.shape or not np.isfinite(nll).all():
                    raise ValueError("Missing or invalid paired target loss")
                if entry[split]["affected_targets"] != affected.sum():
                    raise ValueError("Affected-target count cannot be replayed")
            control_nll, intervention_nll = values
            difference = intervention_nll - control_nll
            max_unmerged_difference = float(np.max(np.abs(difference[~affected]), initial=0))
            if max_unmerged_difference > 3e-4:
                raise ValueError("Topology changes an unmerged prefix")
            rows.append({
                "pair": a["pair"],
                "mean_positions": a[split]["mean_positions"],
                "control_delta_nats": a[split]["delta_nats"],
                "intervention_delta_nats": b[split]["delta_nats"],
                "max_unmerged_nll_difference": max_unmerged_difference,
                **paired_summary(difference, affected, draws),
            })
        result["splits"][split] = rows
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("control", type=Path)
    parser.add_argument("intervention", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--factor", choices=("topology", "adaptation"), default="topology")
    args = parser.parse_args()
    import psutil

    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS if os.name == "nt" else 19)
    receipts = [json.loads(path.read_text(encoding="utf-8")) for path in (args.control, args.intervention)]
    result = compare(*receipts, factor=args.factor)
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(result, file, allow_nan=False, indent=2)


if __name__ == "__main__":
    main()
