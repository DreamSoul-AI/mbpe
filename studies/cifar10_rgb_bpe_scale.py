"""Extend the CIFAR-10 RGB pilot to 6,000 learning images and 600,000 rules."""

import cifar10_rgb_bpe_pilot as pilot

import argparse
from hashlib import sha256
import os
from pathlib import Path
import shutil
import threading
from types import SimpleNamespace

import numpy as np
import psutil

import raw_rgb_coverage_study as coverage
from rgb_capacity_study import digest_file, read_json, resource_receipt, save_json


BUDGETS = (65536, 200000, 400000, 600000)
METHODS = {"raw-row": ("raw", "row"), "raw-column": ("raw", "column"),
           "color-left-column": ("color", "column")}


def freeze(out, source, prior):
    old_split = read_json(prior / "split.json")
    pilot.freeze(out, source, learn_per_class=600)
    new_split = read_json(out / "split.json")
    old, new = old_split["splits"], new_split["splits"]
    if (new_split["sources"] != old_split["sources"] or new_split["seed"] != old_split["seed"]
            or new["holdout"] != old["holdout"]
            or digest_file(prior / "holdout.npz") != old["holdout"]["array_sha256"]):
        raise ValueError("previous and extended runs differ on source or held-out identities")
    nested = [row for label in range(10)
              for row in new["learn"]["samples"][label * 600:label * 600 + 100]]
    if nested != old["learn"]["samples"]:
        raise ValueError("previous learning panel is not nested by class and rank")
    learning = {row["sha256"] for row in new["learn"]["samples"]}
    holdout = {row["sha256"] for row in new["holdout"]["samples"]}
    if len(learning) != 6000 or len(holdout) != 1000 or learning & holdout:
        raise ValueError("extended learning split and holdout are not unique and disjoint")

    # The historical decoder checks CHW byte digests. Pin them to the pilot's HWC identities.
    directory = out / "coverage-inputs" / "cifar"
    directory.mkdir(parents=True)
    adapted = {}
    for name, key in (("learn", "6000"), ("holdout", "test")):
        path = out / f"{name}.npz"
        with np.load(path, allow_pickle=False) as data:
            images = data["images"]
        samples = []
        for image, row in zip(images, new[name]["samples"], strict=True):
            if pilot.image_sha(image) != row["sha256"]:
                raise ValueError("HWC split identity differs from array")
            samples.append({**row, "original_hwc_sha256": row["sha256"],
                            "sha256": sha256(image.tobytes()).hexdigest()})
        shutil.copyfile(path, directory / f"{key}.npz")
        adapted[key] = {"samples": samples, "array_sha256": digest_file(path)}
    save_json(directory.parent / "inputs.json", {"datasets": {"cifar": adapted}})
    save_json(out / "protocol.json", {
        "method_layouts": METHODS, "budgets": BUDGETS, "holdout_role": "previously evaluated paired panel",
        "split_sha256": digest_file(out / "split.json"), "prior_split_sha256": digest_file(prior / "split.json"),
        "coverage_inputs_sha256": digest_file(directory.parent / "inputs.json"),
        "learning_images": len(learning), "nested_learning_images": len(nested), "holdout_images": len(holdout),
        "bf16_bytes_per_position": 384, "extra_positions_per_image": 0, "resource": resource_receipt(),
    })


def method_args(out, name):
    transform, scan = METHODS[name]
    return SimpleNamespace(out=out / name, fixed_inputs=out / "coverage-inputs", dataset="cifar",
                           count=6000, extend=None, transform=transform, scan=scan,
                           spatial_order=0 if transform == "raw" else 1, spatial_direction="horizontal")


def check_inputs(out):
    protocol = read_json(out / "protocol.json")
    if (digest_file(out / "split.json") != protocol["split_sha256"]
            or digest_file(out / "coverage-inputs" / "inputs.json") != protocol["coverage_inputs_sha256"]):
        raise ValueError("frozen split or coverage manifest changed")
    return protocol


def fit(out, name, maximum):
    check_inputs(out)
    args = method_args(out, name)
    (args.out / "cifar").mkdir(parents=True, exist_ok=False)
    coverage.fit(args, budgets=tuple(n for n in BUDGETS if n <= maximum))


def seal(out):
    protocol = check_inputs(out)
    selected = {}
    failures = {}
    for name, (transform, scan) in METHODS.items():
        args = method_args(out, name)
        entries = read_json(args.out / "cifar" / "6000-fit.json")["models"]
        valid = {str(n): entries[str(n)] for n in BUDGETS if entries.get(str(n), {}).get("rules") == n}
        if not valid:
            raise ValueError(f"no requested budget was reached for {name}")
        failures[name] = [n for n in BUDGETS if str(n) not in valid]
        for row in valid.values():
            if digest_file(args.out / "cifar" / row["path"]) != row["sha256"]:
                raise ValueError(f"vocabulary changed after learning for {name}")
        save_json(args.out / "seal.json", {"inputs": protocol["coverage_inputs_sha256"],
                                           "dictionaries": {"cifar": {"6000": valid}},
                                           "transform": transform, "scan": scan, "spatial_order": args.spatial_order,
                                           "spatial_direction": args.spatial_direction})
        selected[name] = digest_file(args.out / "seal.json")
    save_json(out / "sealed.json", {"methods": selected, "missed_budgets": failures,
                                     "protocol_sha256": digest_file(out / "protocol.json")})


def run_parser_stage(out, name, stage):
    args = method_args(out, name)
    receipt = read_json(out / "sealed.json")
    if (digest_file(args.out / "seal.json") != receipt["methods"][name]
            or digest_file(out / "protocol.json") != receipt["protocol_sha256"]):
        raise ValueError("the frozen protocol or vocabulary seal changed")
    stage(args)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("freeze", "fit", "seal", "evaluate", "decode"))
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--source", type=Path)
    cli.add_argument("--prior", type=Path)
    cli.add_argument("--method", choices=METHODS)
    cli.add_argument("--max-rules", type=int, choices=BUDGETS, default=max(BUDGETS))
    args = cli.parse_args()
    if args.stage == "freeze" and (args.source is None or args.prior is None):
        cli.error("freeze requires --source and --prior")
    if args.stage in ("fit", "evaluate", "decode") and args.method is None:
        cli.error("fit, evaluate and decode require --method")

    process = psutil.Process()
    process.nice(psutil.IDLE_PRIORITY_CLASS)
    process.cpu_affinity(process.cpu_affinity()[:1])
    stop = threading.Event()

    def check_memory():
        available, rss = psutil.virtual_memory().available, process.memory_info().rss
        if available < pilot.MIN_FREE or rss > pilot.MAX_RSS:
            pilot.event("resource.stop", "Pilot memory threshold reached", stage_name=args.stage,
                        method=args.method, available=available, **resource_receipt())
            os._exit(75)

    def watch():
        while not stop.wait(0.5):
            check_memory()

    check_memory()
    threading.Thread(target=watch, daemon=True).start()
    pilot.event("stage.started", "Started extended CIFAR-10 stage", stage_name=args.stage,
                method=args.method, **resource_receipt())
    try:
        out = args.out.resolve()
        if args.stage == "freeze":
            freeze(out, args.source.resolve(), args.prior.resolve())
        elif args.stage == "fit":
            fit(out, args.method, args.max_rules)
        elif args.stage == "seal":
            seal(out)
        else:
            run_parser_stage(out, args.method, getattr(coverage, args.stage))
        pilot.event("stage.completed", "Completed extended CIFAR-10 stage", stage_name=args.stage,
                    method=args.method, **resource_receipt())
    finally:
        stop.set()


if __name__ == "__main__":
    main()
