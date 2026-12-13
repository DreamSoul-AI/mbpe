"""Compare equal-size fitting and development galleries on frozen CIFAR RGB8 outputs."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import psutil
from scipy.spatial.distance import cdist
import torch

import cifar10_bpe80_dense_terminal as dense
import cifar10_bpe80_two_seed_budget as two
import cifar10_fm_mmd_terms as stats
from cifar10_fm_blind_decision import frequencies
from cifar10_fm_cost_ledger import read, sha
from cifar10_fm_endpoint24 import vocab_and_lengths
from cifar10_fm_length_template import PLAN, save


ROOT = Path("tmp")
PAIRED = ROOT / "2026-12-07-cifar-bpe80-two-seed-budget/run"
NEAR = ROOT / "2026-12-04-cifar-fit-neighbor/run"
FIT_CATALOG = ROOT / "2026-11-30-cifar10-real-history/fit-identities.json"
SECTION = "### 预算收窄的拟合图库偏向"
SHIFTS = ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1))
SEEDS, N, CELLS = two.SEEDS, two.N, two.LABELS
GALLERIES = ("fit", "dev")


def inputs():
    origin, report = [read(PAIRED / f"{k}.json") for k in ("protocol", "report")]
    audit = read(PAIRED.parent / "audit/crosscheck.json")
    assert report["complete"] and not origin["formal_data_read"] and not report["formal_data_read"]
    assert audit["main_report_sha256"] == sha(PAIRED / "report.json") and not audit["formal_data_read"]
    assert audit["main_features_sha256"] == sha(PAIRED / "features.npz")
    assert audit["main_draws_sha256"] == sha(PAIRED / "draws.npz")
    near, prior = [read(NEAR / f"{k}.json") for k in ("manifest", "report")]
    assert not any(x[key] for x in (near, prior) for key in ("formal_reference_loaded", "formal_outputs_loaded"))
    assert prior["manifest_sha256"] == sha(NEAR / "manifest.json")
    assert prior["distance_sha256"] == sha(NEAR / "distance.npz")
    assert near["diagnostic"] == origin["reference"]["hashes"] and not set(near["fit"]) & set(near["diagnostic"])
    by_hash = {row["sha256"]: row["label"] for row in read(FIT_CATALOG)}
    labels = np.asarray([by_hash[h] for h in near["fit"]])
    classes = np.asarray(origin["reference"]["classes"])
    np.testing.assert_array_equal(labels, np.repeat(np.arange(10), 8))
    np.testing.assert_array_equal(classes, np.repeat(np.arange(10), 2))
    slices = np.arange(80).reshape(10, 4, 2).transpose(1, 0, 2).reshape(4, 20)
    with np.load(NEAR / "distance.npz", allow_pickle=False) as data:
        meta = json.loads(data["meta"].item())
        assert meta["fit_roles"] == near["fit"] and meta["development_roles"] == near["diagnostic"]
        feat_fit, ref = data["fit_feat"], data["dev_feat"]
        fit, dev = data["fit"][slices[0]], data["dev"]
    with np.load(PAIRED / "features.npz", allow_pickle=False) as data:
        np.testing.assert_array_equal(data["reference"], ref)
        board = {s: data[f"seed{s}"] for s in SEEDS}
    for images, hashes in ((fit, [near["fit"][i] for i in slices[0]]), (dev, near["diagnostic"])):
        assert images.shape == (20, 32, 32, 3) and images.dtype == np.uint8
        assert [dense.array_sha(img) for img in images] == hashes
    assert prior["thresholds"]["controls_ok"]
    return origin, report, prior, near, board, feat_fit[slices], ref, {"fit": fit, "dev": dev}, classes, slices


def read_rgb(words, cases):
    output = {}
    for seed in SEEDS:
        entries = []
        for power in (38, 40):
            case = cases[f"{seed}_{power}"]
            rows = [[], [], []]
            assert len(case["raw"]) == len(case["bpe"]) == N
            for raw, bpe, path in zip(case["raw"], case["bpe"], case["outputs"], strict=True):
                assert raw["failure"] is None and bpe["failure"] is None
                assert all(raw[k] == bpe[k] for k in dense.KEYS)
                with dense.source(raw) as image:
                    pix = image["rgb"]
                    two.check_rgb(words[:256], image["ids"], pix)
                    rows[0].append(pix)
                assert sha(Path(path)) == bpe[case["hash_key"]]
                with np.load(path, allow_pickle=False) as image:
                    for c, mode in enumerate(("native", "exact"), start=1):
                        pix, ids = image[f"{mode}_rgb"], image[f"{mode}_ids"]
                        assert len(ids) == bpe["bpe_length"]
                        two.check_rgb(words, ids, pix)
                        rows[c].append(pix)
            entries.extend(rows)
        output[seed] = np.asarray(entries, dtype=np.uint8)
        assert output[seed].shape == (6, N, 32, 32, 3)
    return output


def quantiles(row):
    return {str(q): float(np.quantile(row, q)) for q in (0, .25, .5, .75, .9, 1)}


def unit(samples):
    norms = np.linalg.norm(samples, axis=-1, keepdims=True)
    assert np.all(norms > 0)
    return samples / norms


def distance_matrices(query, gallery, qfeat, gfeat, cuts):
    shape = qfeat.shape[:2] + (len(gallery),)
    feat = np.clip(1 - unit(qfeat) @ unit(gfeat).T, 0, 2)
    rgb = query.reshape(-1, 3072).astype(np.float64) / 255
    shifted = []
    for dy, dx in SHIFTS:
        y, x = [np.clip(np.arange(32)-d, 0, 31) for d in (dy, dx)]
        moved = gallery[:, y[:, None], x[None, :], :]
        shifted.append(cdist(rgb, moved.reshape(len(moved), -1).astype(np.float64)/255, metric="sqeuclidean"))
    pix = np.sqrt(np.minimum.reduce(shifted).reshape(shape) / 3072)
    match = np.isin([dense.array_sha(i) for i in query.reshape(-1, 32, 32, 3)],
                    [dense.array_sha(i) for i in gallery]).reshape(shape[:2])
    near = (feat <= cuts["cosine"]) & (pix <= cuts["rgb"])
    return {"cosine": feat, "shifted_rmse": pix, "near_copy": near}, match


def query_values(matrices, w):
    keep = w[:, None, None, :] > 0
    return {"cosine": np.where(keep, matrices["cosine"], np.inf).min(axis=-1),
            "shifted_rmse": np.where(keep, matrices["shifted_rmse"], np.inf).min(axis=-1),
            "near_copy": (keep & matrices["near_copy"]).any(axis=-1)}


def summarize_distances(matrices, matches):
    summary = {}
    for i, cell in enumerate(CELLS):
        cosine = matrices["cosine"][i]
        rgb = matrices["shifted_rmse"][i]
        hit = matrices["near_copy"][i].any(axis=-1)
        sources, count = np.unique(np.argmin(cosine, axis=-1), return_counts=True)
        summary[cell] = {"n": len(matches[i]), "exact": int(matches[i].sum()), "near": int(hit.sum()),
            "cosine_mean": float(cosine.min(axis=-1).mean()), "cosine_quantiles": quantiles(cosine.min(axis=-1)),
            "pixel_rmse_mean": float(rgb.min(axis=-1).mean()), "pixel_rmse_quantiles": quantiles(rgb.min(axis=-1)),
            "feature_neighbor_ids": cosine.argmin(axis=-1).tolist(), "pixel_neighbor_ids": rgb.argmin(axis=-1).tolist(),
            "feature_neighbor_source_counts": {str(k): int(v) for k, v in zip(sources, count, strict=True)},
            "near_copy_ids_by_query": [np.flatnonzero(x).tolist() for x in matrices["near_copy"][i]]}
    return summary


def nearest(matrices, wg, wr):
    points = query_values(matrices, np.ones((1, wr.shape[1])))
    draws = query_values(matrices, wr)
    return {name: (p[0].mean(axis=-1), np.einsum("bci,bi->bc", draws[name], wg) / wg.sum(axis=1)[:, None])
            for name, p in points.items()}


def mmd_points(board, r):
    return dense.absolute(board, r, np.ones((1, board.shape[1])), np.ones((1, len(r))))[0]


def robustness(boards, galleries, ref, classes):
    out = {}
    removals = [(i, int(j)) for i, label in enumerate(classes) for j in np.flatnonzero(classes == label)]
    assert len(removals) == 40
    for seed, board in boards.items():
        dev = two.contrast(mmd_points(board, ref))
        own = [two.contrast(mmd_points(board, g)) for g in galleries]
        removed = []
        for i, j in removals:
            fit_j = two.contrast(mmd_points(board, np.delete(galleries[0], i, axis=0)))
            dev_j = two.contrast(mmd_points(board, np.delete(ref, j, axis=0)))
            removed.append({k: float(fit_j[k] - dev_j[k]) for k in ("native_gap_change", "exact_gap_change")})
        out[str(seed)] = {"comparison_gallery_indices": removals, "same_class_delete_one": removed,
                          "fixed_fit_panels": [{k: float(item[k] - dev[k]) for k in ("native_gap_change", "exact_gap_change")}
                                               for item in own]}
    return out


def role_effect(points, boot):
    return dense.estimates({k: points["fit"][k] - points["dev"][k] for k in points["fit"]},
                           {k: boot["fit"][k] - boot["dev"][k] for k in boot["fit"]})


def run(out):
    start = perf_counter()
    origin, old, prior, near, boards, fit_panels, ref, images, classes, indices = inputs()
    references = {"fit": fit_panels[0], "dev": ref}
    frozen = out / "frozen-plan.md"
    frozen.write_text(SECTION + PLAN.read_text(encoding="utf-8").split(SECTION, 1)[1].split("\n### ", 1)[0], encoding="utf-8")
    source_files = (PAIRED / "protocol.json", PAIRED / "report.json", PAIRED / "features.npz", PAIRED / "draws.npz",
                    NEAR / "distance.npz", NEAR / "manifest.json", NEAR / "report.json", FIT_CATALOG)
    save(out / "protocol.json", {"source": sha(Path(__file__)), "frozen_plan": sha(frozen),
          "bound": {str(p): sha(p) for p in source_files}, "fixed_fit_indices": indices.tolist(),
          "fit_hashes": [[near["fit"][i] for i in view] for view in indices], "dev_hashes": near["diagnostic"],
          "classes": classes.tolist(), "seeds": SEEDS, "n_per_cell": N, "draws": stats.DRAWS, "boot_seed": stats.BOOT_SEED,
          "prior_copy_thresholds": prior["thresholds"], "shifts": SHIFTS, "formal_data_read": False})
    words, _, _, _ = vocab_and_lengths()
    rgb = read_rgb(words, origin["cases"])
    rng = np.random.Generator(np.random.PCG64(stats.BOOT_SEED))
    wr_dev = frequencies(rng, classes, stats.DRAWS)
    weights = {s: frequencies(rng, np.zeros(N, dtype=np.uint8), stats.DRAWS) for s in SEEDS}
    wr = {"fit": frequencies(rng, classes, stats.DRAWS), "dev": wr_dev}
    boot = {}
    metrics, by_seed, contrast_points, contrast_draws = {}, {}, {}, {}
    with np.load(PAIRED / "draws.npz", allow_pickle=False) as archived:
        np.testing.assert_array_equal(wr_dev, archived["reference_weights"])
        for seed in SEEDS:
            wg = weights[seed]
            np.testing.assert_array_equal(wg, archived[f"seed{seed}_weights"])
            g, points, draws, nearest_points, nearest_draws, per_seed = boards[seed], {}, {}, {}, {}, {}
            metrics[str(seed)] = {}
            for role in GALLERIES:
                absolute, d = dense.absolute(g, references[role], wg, wr[role])
                p, b = two.contrast(absolute), two.contrast(d)
                points[role], draws[role] = p, b
                if role == "dev":
                    for name, expected in b.items():
                        np.testing.assert_allclose(expected, archived[f"seed{seed}_{name}"], atol=1e-12, rtol=0)
                    for cell, estimate in zip(CELLS, absolute, strict=True):
                        np.testing.assert_allclose(estimate, old["scores"]["seeds"][str(seed)]["mmd2"][cell], atol=1e-12, rtol=0)
                matrices, same = distance_matrices(rgb[seed], images[role], g, references[role], prior["thresholds"])
                metrics[str(seed)][role] = summarize_distances(matrices, same)
                near_effect = nearest(matrices, wg, wr[role])
                nearest_points[role] = {k: two.contrast(v[0]) for k,v in near_effect.items()}
                nearest_draws[role] = {k: two.contrast(v[1]) for k,v in near_effect.items()}
                per_seed[role] = {"mmd2": dict(zip(CELLS, absolute.tolist(), strict=True)), "contrasts": dense.estimates(p, b),
                                  "nearest_contrasts": {k:dense.estimates(nearest_points[role][k], nearest_draws[role][k])
                                                        for k in near_effect}}
                for k, v in b.items():
                    boot[f"seed{seed}_{role}_{k}"] = v
                for key, array in matrices.items():
                    boot[f"seed{seed}_{role}_{key}_matrix"] = array
            per_seed["role_interaction"] = role_effect(points, draws)
            per_seed["nearest_role_interaction"] = {
                k: role_effect({r: nearest_points[r][k] for r in GALLERIES}, {r: nearest_draws[r][k] for r in GALLERIES})
                for k in nearest_points["fit"]}
            by_seed[str(seed)] = per_seed
            contrast_points[seed], contrast_draws[seed] = points, draws
    pooled_points = {role: {k: np.mean([contrast_points[s][role][k] for s in SEEDS])
                            for k in contrast_points[SEEDS[0]][role]} for role in GALLERIES}
    pooled_draws = {role: {k: np.mean([contrast_draws[s][role][k] for s in SEEDS], axis=0)
                           for k in contrast_draws[SEEDS[0]][role]} for role in GALLERIES}
    pooled = role_effect(pooled_points, pooled_draws)
    checks = robustness(boards, fit_panels, ref, classes)
    key = "exact_gap_change"
    direction = np.sign(pooled[key]["point"])
    gates = {"same_direction": all(np.sign(by_seed[str(s)]["role_interaction"][key]["point"]) == direction for s in SEEDS),
             "conditional_interval_excludes_zero": pooled[key]["basic95"][0]*pooled[key]["basic95"][1] > 0,
             "fit_panels_stable": all(sum(np.sign(x[key]) == direction for x in row["fixed_fit_panels"]) >= 3
                                     for row in checks.values()),
             "reference_deletion_stable": all(all(np.sign(x[key]) == direction for x in row["same_class_delete_one"])
                                             for row in checks.values()),
             "nearest_supports_direction": any(all(np.sign(by_seed[str(s)]["nearest_role_interaction"][k][key]["point"])
                                                == direction for s in SEEDS) for k in ("cosine", "near_copy"))}
    np.savez_compressed(out / "draws-and-distances.npz", reference_fit_weights=wr["fit"], reference_dev_weights=wr["dev"],
                        **{f"seed{s}_identity_weights": w for s,w in weights.items()}, **boot)
    save(out / "report.json", {"verified_rgb8": sum(board.size//3072 for board in rgb.values()),
          "by_seed": by_seed, "nearest": metrics, "robustness": checks,
          "fixed_equal_mean_role_interaction": pooled,
          "fixed_equal_mean": {r:dense.estimates(pooled_points[r],pooled_draws[r]) for r in GALLERIES},
          "role_hypothesis_gates": gates, "role_hypothesis_pass": all(gates.values()),
          "low_budget_prior": {"fit_specific_material_effect": prior["fit_specific_material_effect"],
                               "thresholds": prior["thresholds"]},
          "formal_data_read": False, "seconds": perf_counter()-start})
    print("Exact role interaction", pooled[key], gates, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    args.out.mkdir(exist_ok=False)
    run(args.out)
