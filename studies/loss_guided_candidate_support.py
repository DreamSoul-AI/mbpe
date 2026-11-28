"""Freeze development support before fitting or testing a single BPE rule."""
import argparse
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path

from loss_guided_pretrained_study import encode, prepare, read_split, score as score_model


POOL_SIZE = 32
SCORE_LIMIT = 12
MIN_IMAGES = 6
MIN_TARGETS = 2048


def support(rows, pair):
    images = []
    for identity, raw in rows:
        ids = encode(raw, pair)
        first_end = ids.index(256) + 2 if 256 in ids else len(raw)
        images.append({"sha256": identity, "positions_saved": len(raw) - len(ids),
                       "affected_targets": len(raw) - first_end})
    return {"images": images, "positions_saved": sum(row["positions_saved"] for row in images),
            "affected_targets": sum(row["affected_targets"] for row in images),
            "affected_images": sum(row["affected_targets"] > 0 for row in images)}


def reasons(candidate, frequency, minimum_images, minimum_targets):
    score = candidate["score"]
    total = score["positions_saved"]
    reference = frequency["score"]["positions_saved"]
    return [
        message for failed, message in (
            (score["affected_images"] < minimum_images, "insufficient_affected_images"),
            (score["affected_targets"] < minimum_targets, "insufficient_affected_targets"),
            (5 * total < 4 * reference, "below_position_band"),
            (4 * total > 5 * reference, "above_position_band"),
        ) if failed
    ]


def screen(fit, score):
    counts = Counter(pair for _, raw in fit for pair in zip(raw, raw[1:]))
    pairs = sorted(counts, key=lambda pair: (-counts[pair], pair))[:POOL_SIZE]
    if not pairs:
        raise ValueError("No adjacent byte pair in development data")
    candidates = [
        {"pair": pair, "fit_frequency": counts[pair], "fit": support(fit, pair),
         "score": support(score, pair)}
        for pair in pairs
    ]
    for candidate in candidates:
        candidate["exclusion_reasons"] = reasons(candidate, candidates[0], MIN_IMAGES, MIN_TARGETS)
    eligible = [row for row in candidates if not row["exclusion_reasons"]]
    for row in eligible[SCORE_LIMIT:]:
        row["exclusion_reasons"].append("gpu_candidate_cap")
    selected = [row["pair"] for row in eligible[:SCORE_LIMIT]]
    stopped = None
    if candidates[0]["exclusion_reasons"]:
        stopped = "frequency_rule_lacks_development_support"
    elif len(selected) < 2:
        stopped = "no_alternative_meets_support_and_position_constraints"
    return {
        "pool_size": POOL_SIZE, "score_limit": SCORE_LIMIT, "minimum_affected_images": MIN_IMAGES,
        "minimum_affected_targets": MIN_TARGETS, "position_band": [0.8, 1.25],
        "frequency_choice": pairs[0], "eligible_pairs": selected, "stop_reason": stopped,
        "candidates": candidates,
        "sensitivity": {
            f"{images}/{targets}": [row["pair"] for row in candidates
                                    if not reasons(row, candidates[0], images, targets)]
            for images, targets in ((4, 1024), (8, 4096))
        },
    }


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    with path.open("x", encoding="utf-8") as out:
        json.dump(value, out, allow_nan=False)


def selection(development, screening):
    candidates = development["candidates"][1:]
    if [list(row["pair"]) for row in candidates] != screening["eligible_pairs"]:
        raise ValueError("Scored rules differ from frozen candidate eligibility")
    for row in candidates:
        expected = next(item["score"] for item in screening["candidates"] if item["pair"] == list(row["pair"]))
        measured = row["score"]
        positions = 3072 - expected["positions_saved"] / len(expected["images"])
        if (measured["affected_targets"] != expected["affected_targets"] or
                abs(measured["mean_positions"] - positions) > 1e-9):
            raise ValueError("Development neural and offline support do not agree")
    best = min(candidates, key=lambda row: row["score"]["nats_per_sampled_byte"])
    return {"frequency": screening["frequency_choice"], "loss": list(best["pair"])}


def frozen_paths(directory, manifest, names):
    paths = {name: directory / f"{name}.npz" for name in names}
    for name, path in paths.items():
        if digest(path) != manifest["splits"][name]["file_sha256"]:
            raise ValueError(f"Frozen file checksum differs: {name}")
    return paths


def run_stage(directory, checkpoint, device, stage):
    expected_files = ("development.json", "selection.json") if stage == "develop" else ("test-result.json",)
    if any((directory / name).exists() for name in expected_files):
        raise FileExistsError("Run outputs already exist")
    manifest_path = directory / "frozen-data.json"
    screening_path = directory / "screen.json"
    manifest = read_json(manifest_path)
    screening = read_json(screening_path)
    if screening["stop_reason"]:
        raise ValueError(screening["stop_reason"])
    split_name = "score" if stage == "develop" else "test"
    development_path = directory / "development.json"
    locked = {"data_sha256": digest(manifest_path), "screen_sha256": digest(screening_path)}
    if stage == "test":
        frozen = read_json(directory / "selection.json")
        locked["development_sha256"] = digest(development_path)
        for key, value in locked.items():
            if frozen[key] != value:
                raise ValueError(f"Selection seal changed: {key}")
        development = read_json(development_path)
        if frozen["selection"] != selection(development, screening):
            raise ValueError("Selection seal differs from development result")
    paths = frozen_paths(directory, manifest, ("fit", split_name))
    splits, receipt = prepare(paths, screening["eligible_pairs"])
    for name, rows in splits.items():
        if [identity for identity, _ in rows] != [row["sha256"] for row in manifest["splits"][name]["images"]]:
            raise ValueError(f"Frozen split manifest differs from rows: {name}")
    identities = [[row["sha256"] for row in part["images"]] for part in manifest["splits"].values()]
    if len(set(identity for part in identities for identity in part)) != sum(map(len, identities)):
        raise ValueError("Frozen manifest repeats an image")
    score_model(splits, receipt, checkpoint, device, 3072, "original", only_split=split_name)
    receipt["stage_inputs"] = locked
    if stage == "develop":
        choices = selection(receipt, screening)
        write_json(development_path, receipt)
        locked["development_sha256"] = digest(development_path)
        write_json(directory / "selection.json", {**locked, "selection": choices})
    else:
        for key in ("model", "protocol", "adaptation", "attention_topology", "sampled_target_indices"):
            if json.dumps(receipt[key], sort_keys=True) != json.dumps(development[key], sort_keys=True):
                raise ValueError(f"Test and development methods differ: {key}")
        receipt["selection_sha256"] = digest(directory / "selection.json")
        receipt["selection"] = frozen["selection"]
        write_json(directory / "test-result.json", receipt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("fit", "score", "output", "directory", "checkpoint"):
        parser.add_argument(f"--{name}", type=Path)
    parser.add_argument("--stage", choices=("screen", "develop", "test"), default="screen")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    import psutil

    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS if os.name == "nt" else 19)
    if args.stage != "screen":
        if not args.directory or not args.checkpoint:
            parser.error("--directory and --checkpoint are required for model stages")
        run_stage(args.directory, args.checkpoint, args.device, args.stage)
        return
    if not all((args.fit, args.score, args.output)):
        parser.error("--fit, --score and --output are required for screening")
    seen = set()
    result = screen(read_split(args.fit, seen), read_split(args.score, seen))
    with args.output.open("x", encoding="utf-8") as out:
        json.dump(result, out, indent=2)
    print("Frequency:", result["frequency_choice"], "eligible:", result["eligible_pairs"],
          "stop:", result["stop_reason"])


if __name__ == "__main__":
    main()
