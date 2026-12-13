"""Replay the trained MNIST window head under the other registered scan."""

import argparse
from pathlib import Path
import time

import numpy as np
import torch

import external_window_mnist as study


def run_cross(run):
    dictionary = study.vocab()
    data = {(tile, arm): study.locked(run, f"{tile}-dev-{arm}.npz") for tile in study.TILES for arm in study.ARMS}
    reference = data[4, "raw"]
    for packet in data.values():
        for key in ("rows", "pixels", "labels"):
            np.testing.assert_array_equal(packet[key], reference[key])
    rows = reference["rows"]
    classes = np.zeros(int(rows.max())+1, dtype=np.int64)
    joint = np.logical_and.reduce([study.locked(run, f"dev-flags-{tile}.npz")["cross"] for tile in study.TILES])
    subsets = {"all": np.ones(len(rows), dtype=bool), "joint_across": joint}
    result = {}
    for source, destination in ((4, 2), (2, 4)):
        label = f"{source}-to-{destination}"
        result[label] = {}
        for seed in study.SEEDS:
            transferred, native = {}, {}
            for arm in study.ARMS:
                start = time.monotonic()
                model = study.GrayReadout(arm, destination, dictionary, seed).eval()
                checkpoint = run/f"{source}-{seed}-{arm}"/"step-4000.pt"
                model.load_state_dict(torch.load(checkpoint, weights_only=True))
                transferred[arm] = study.checked_predictions(data[destination, arm], model, study.MODES)
                native[arm] = study.history.read_pack(run/f"{destination}-{seed}-{arm}"/"eval-4000.npz")
                for mode in study.MODES:
                    np.testing.assert_array_equal(transferred[arm][f"shape_{mode}"], native[arm][f"shape_{mode}"])
                np.savez_compressed(run/f"cross-{label}-{seed}-{arm}.npz", **transferred[arm])
                study.history.event("external_mnist.scan_transfer", source=source, destination=destination,
                                    seed=seed, arm=arm, seconds=time.monotonic()-start)
            quality = transferred["diff"]["full"].astype(np.float64) - transferred["raw"]["full"]
            normal = native["diff"]["full"].astype(np.float64) - native["raw"]["full"]
            result[label][seed] = {}
            for key, mask in subsets.items():
                if not mask.any():
                    raise ValueError("A registered geometry transfer scope has no targets")
                item = {"targets": int(mask.sum()), "fixed_weights_diff_minus_raw": study.window.subset_delta(
                            quality, np.zeros_like(quality), rows, mask, classes),
                        "geometry_fit_interaction": study.window.subset_delta(quality, normal, rows, mask, classes)}
                for arm in study.ARMS:
                    item[arm] = {name: study.window.subset_delta(transferred[arm][a], transferred[arm][b],
                                                                 rows, mask, classes)
                                 for name, a, b in (("older_history", "near96", "full"),
                                                      ("above", "drop_above", "full"))}
                result[label][seed][key] = item
    study.history.save_json(run/"cross-scan-weights.json", {"same_pixel_targets": len(rows),
                             "same_pixel_both_cross": int(joint.sum()), "results": result})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=study.RUN)
    args = parser.parse_args()
    study.history.configure_cpu()
    run_cross(args.run)


if __name__ == "__main__":
    main()
