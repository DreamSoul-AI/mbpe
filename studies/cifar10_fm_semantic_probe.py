"""Qualify a frozen DeiT class-prototype probe before reading generated RGB8."""

from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter

import numpy as np
import psutil
import torch

import cifar10_fm_common_bands as bands


ROOT = Path("tmp/2026-12-11-cifar-semantic-probe")
HISTORY = Path("tmp/2026-11-30-cifar10-real-history")
MED = bands.budget.pair.med
METRIC = bands.METRIC
READ, SAVE, SHA = bands.READ, bands.SAVE, bands.SHA
VIEWS = ("rgb", "low", "detail")
SEEDS = bands.SEEDS
PANELS = bands.PANELS
LABELS = ("airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck")
SHUFFLE_SEED, DRAW_SEED, DRAWS = 291211303, 291211304, 1999


def real_inputs():
    folder = bands.marginal.factor.low
    source = folder / "inputs.npz"
    protocol = folder / "protocol.json"
    lock = READ(protocol)
    assert not lock["formal_data_read"] and lock["sources"][str(source)] == SHA(source)
    with np.load(source, allow_pickle=False) as data:
        fit = np.stack([MED.offset_inverse(row, 32, 32) for row in data["raw_fit"]])
        development = data["reference"]
    catalogs = tuple(HISTORY / f"{key}-identities.json" for key in ("fit", "dev"))
    ids = (lock["fit"], lock["reference"])
    labels = []
    for path, identity, images, count in zip(catalogs, ids, (fit, development), (8, 2), strict=True):
        rows = READ(path)
        lookup = {}
        for row in rows:
            identifier = row["sha256"]
            label = row["label"]
            if identifier in lookup and lookup[identifier] != label:
                raise ValueError("Label catalog has a conflicting RGB8 alias")
            lookup[identifier] = label
        assert list(map(MED.hash_array, images)) == identity
        lab = np.array([lookup[key] for key in identity], dtype=np.int64)
        assert np.array_equal(np.bincount(lab, minlength=10), np.full(10, count))
        labels.append(lab)
    assert len(set(sum(ids, []))) == 100 and labels[1].tolist() == lock["labels"]
    old = READ(bands.MARGINAL / "lock.json")
    assert old["fit"] == ids[0] and old["reference"] == ids[1] and not old["formal_or_sealed_read"]
    assets = METRIC.cover.ASSET
    paths = [assets / name for name in old["feature_assets"]]
    assert {p.name: SHA(p) for p in paths} == old["feature_assets"]
    sources = {str(p): SHA(p) for p in (source, protocol, *catalogs, *paths, Path(__file__), ROOT / "protocol.md")}
    return fit, development, *labels, {"fit": ids[0], "development": ids[1], "sources": sources}


def extractor():
    asset = str(METRIC.cover.ASSET)
    model = METRIC.ViTForImageClassification.from_pretrained(asset, local_files_only=True).eval()
    processor = METRIC.ViTImageProcessor.from_pretrained(asset, local_files_only=True)
    return lambda rgb: METRIC.cover.features(rgb, model, processor)


def normalized(x):
    value = np.asarray(x, dtype=np.float64)
    norm = np.linalg.norm(value, axis=1, keepdims=True)
    if not np.isfinite(norm).all() or (norm <= 0).any():
        raise ValueError("Empty or nonfinite feature norm")
    return value / norm


def fit_prototypes(features, labels):
    unit = normalized(features)
    center = unit.mean(axis=0)
    vectors = normalized(unit - center)
    return center, normalized(np.stack([vectors[labels == i].mean(axis=0) for i in range(10)]))


def ranks(features, head):
    center, prototypes = head
    cosine = normalized(normalized(features) - center) @ prototypes.T
    order = np.argsort(-cosine, axis=1, kind="stable")
    first, second = np.take_along_axis(cosine, order[:, :2], axis=1).T
    return order[:, 0], first, first - second


def calibrate(features, labels):
    keep = np.arange(len(labels))
    loo_rows = []
    for i in keep:
        other = keep != i
        loo_rows.append([result.item() for result in ranks(
            features[i:i + 1], fit_prototypes(features[other], labels[other]))])
    predicted, nearest, margin = np.array(loo_rows).T
    correct = predicted == labels
    if not correct.any():
        raise ValueError("No correct fitting-side leave-one-out examples")
    return fit_prototypes(features, labels), np.quantile(nearest[correct], .1), np.quantile(margin[correct], .1), {
        "correct": correct.tolist(), "predicted": predicted.astype(int).tolist(),
        "cosine": nearest.tolist(), "margin": margin.tolist(),
        "correct_by_class": np.bincount(labels[correct], minlength=10).tolist(),
    }


def predict(features, head, floor, gap):
    guess, confidence, margin = ranks(features, head)
    supported = (confidence >= floor) & (margin >= gap)
    return {"class": guess, "nearest_cosine": confidence, "margin": margin, "supported": supported}


def describe(x):
    accepted = np.where(x["supported"], x["class"], len(LABELS))
    raw = np.bincount(x["class"], minlength=10)
    counts = np.bincount(accepted, minlength=11)
    expected = np.r_[np.full(10, .1), 0]
    return {"n": len(accepted), "argmax_class_count": raw.tolist(), "supported_class_and_unknown_count": counts.tolist(),
            "supported_fraction": float(x["supported"].mean()),
            "supported_classes": int(np.count_nonzero(counts[:10])),
            "unknown_fraction": float(counts[-1] / len(accepted)),
            "total_variation_to_balanced": float(np.abs(counts / len(accepted) - expected).sum() / 2),
            "cosine_mean": float(x["nearest_cosine"].mean()), "margin_mean": float(x["margin"].mean())}


def with_labels(x, labels):
    correct = x["class"] == labels
    good = correct & x["supported"]
    matrix = np.zeros((10, 10), dtype=np.int64)
    np.add.at(matrix, (labels, x["class"]), 1)
    return describe(x) | {"labels": labels.tolist(), "correct": int(correct.sum()),
                         "correct_supported": int(good.sum()), "correct_by_class": matrix.diagonal().tolist(),
                         "raw_confusion": matrix.tolist(),
                         "unsupported_by_class": np.bincount(labels[~x["supported"]], minlength=10).tolist()}


def as_rows(predicts):
    return [{key: array[i].item() for key, array in predicts.items()} for i in range(len(predicts["class"]))]


def controls(development):
    rng = np.random.default_rng(SHUFFLE_SEED)
    transforms = np.stack([rng.permutation(1024) for _ in development])
    flat = development.reshape(-1, 1024, 3)
    shuffled = flat[np.arange(len(flat))[:, None], transforms]
    np.testing.assert_array_equal(shuffled[np.arange(len(flat))[:, None], np.argsort(transforms, axis=1)], flat)
    translated = np.pad(development, ((0, 0), (1, 1), (1, 1), (0, 0)), mode="reflect")[:, :32, :32, :]
    np.testing.assert_array_equal(translated[:, 1:, 1:], development[:, :-1, :-1])
    return {"original": development, "shuffle": shuffled.reshape(-1, 32, 32, 3), "translate": translated}


def mmd2(features, reference):
    gg, rr = METRIC.kernel(features, features), METRIC.kernel(reference, reference)
    gr = METRIC.kernel(features, reference)
    return float((gg.sum() - np.trace(gg)) / (len(gg) * (len(gg) - 1)) +
                 (rr.sum() - np.trace(rr)) / (len(rr) * (len(rr) - 1)) - 2 * gr.mean())


def passes(point):
    original, shuffle, translate = (point[key]["correct"] for key in ("original", "shuffle", "translate"))
    base = point["original"]
    return {"original_accuracy": original >= 12,
            "class_spread": sum(c > 0 for c in base["correct_by_class"]) >= 7,
            "correct_supported": base["correct_supported"] >= 8,
            "shuffle_drop": original - shuffle >= 5,
            "translation_accuracy": translate >= 10,
            "translation_stability": original - translate <= 3}


def qualify(out):
    start = perf_counter()
    out.mkdir(parents=True, exist_ok=False)
    fit, development, fit_labels, development_labels, lock = real_inputs()
    SAVE(out / "input-lock.json", lock | {"formal_or_sealed_read": False})
    read_features = extractor()
    fit_features = read_features(fit)
    head, floor, gap, loo = calibrate(fit_features, fit_labels)
    groups = controls(development)
    rgb_path = out / "probe-rgb8.npz"
    np.savez_compressed(rgb_path, fit=fit, **groups)
    saved, valid, scores = {}, {}, {}
    for view in VIEWS:
        points = {}
        features = {key: read_features(images if view == "rgb" else bands.split(images)[view])
                    for key, images in groups.items()}
        for key, vectors in features.items():
            prediction = predict(vectors, head, floor, gap)
            pixel = groups[key]
            points[key] = with_labels(prediction, development_labels) | {
                "mmd2_to_matched_development_view": mmd2(vectors, features["original"]),
                "rgb8_absolute_delta": float(np.abs(pixel.astype(np.int16) - development).mean()),
                "rgb8_changed_pixel_fraction": float(np.any(pixel != development, axis=-1).mean()),
                "per_image": as_rows(prediction),
            }
            saved[f"{view}__{key}"] = vectors
        valid[view] = passes(points)
        scores[view] = points
    archive = out / "probe-inputs.npz"
    np.savez_compressed(archive, fit=fit_features, fit_labels=fit_labels, development_labels=development_labels,
                        center=head[0], prototypes=head[1], **saved)
    eligible = [view for view, conditions in valid.items() if all(conditions.values())]
    SAVE(out / "qualification.json", {
        "views": scores, "gates": valid, "eligible_views": eligible,
        "generator_phase_authorized": "rgb" in eligible, "classes": LABELS,
        "fit_leave_one_out": loo, "cosine_floor": floor, "margin_floor": gap,
        "low_coverage_fit_classes": [i for i, n in enumerate(loo["correct_by_class"]) if n < 4],
        "feature_archive_sha256": SHA(archive), "rgb8_archive_sha256": SHA(rgb_path),
        "input_lock_sha256": SHA(out / "input-lock.json"), "elapsed_seconds": perf_counter() - start,
        "generated_inputs_opened": False, "formal_or_sealed_read": False,
    })
    print(f"Qualified views: {eligible}", flush=True)


def generation_data(panel, marginal_lock, budget_lock, words):
    keys = budget_lock["panels"][panel]
    independent = marginal_lock["panels"][panel]
    keys_without_codec = [{k: key[k] for k in ("identity", "flow_seed")} for key in keys]
    assert keys_without_codec == independent and len(set(k["flow_seed"] for k in keys)) == 12
    images, origins = {}, {}
    for seed in SEEDS:
        for arm in ("raw", "bpe", "med"):
            path, digest, parent = bands.archive_paths(budget_lock, panel, 38, seed, arm)
            loaded = bands.budget_images(path, keys, arm, words, digest, parent)
            name = f"38-{seed}-{arm}"
            images[name] = loaded[arm]
            origins[name] = {"archive": str(path), "sha256": SHA(path), "role": "trained",
                             "seed": seed, "budget_power": 38}
    for stem in ("iid-spatial", "iid-raw"):
        path = bands.MARGINAL / panel / f"{stem}.npz"
        images[stem], _ = bands.marginal.read_group(bands.MARGINAL, panel, stem, independent)
        origins[stem] = {"archive": str(path), "sha256": SHA(path), "role": "independent_marginal", "seed": None}
    return images, origins, keys_without_codec


def paired_effect(first, second):
    by_seed_panel = np.array([a - b for a, b in zip(first, second, strict=True)])
    assert by_seed_panel.shape[1:] == (2, 12)
    panels = by_seed_panel.mean(axis=0)
    rng = np.random.default_rng(DRAW_SEED)
    draws = np.mean([a[rng.integers(12, size=(DRAWS, 12))].mean(1) for a in panels], axis=0)
    limits = np.quantile(draws, [.025, .975])
    per_panel, per_seed = panels.mean(1), by_seed_panel.mean(axis=(1, 2))
    same = np.r_[limits, per_panel, per_seed]
    direction = "higher" if (same > 0).all() else "lower" if (same < 0).all() else "unresolved"
    return {"difference": float(panels.mean()), "interval95": limits.tolist(), "per_panel": per_panel.tolist(),
            "per_seed": per_seed.tolist(), "direction": direction, "identity_clusters": 24}


def contrasts(views):
    contrasts = {}
    for view, by_panel in views.items():
        def items(key):
            return np.stack([by_panel[p][key]["supported"].astype(np.float64) for p in PANELS])

        def split(arm):
            return [items(f"38-{s}-{arm}") for s in SEEDS]

        med_iid, rgb_iid = map(items, ("iid-spatial", "iid-raw"))
        contrasts[view] = {
            "bpe_minus_raw": paired_effect(split("bpe"), split("raw")),
            "med_minus_iid_med": paired_effect(split("med"), [med_iid] * len(SEEDS)),
            "iid_med_minus_iid_raw": paired_effect([med_iid], [rgb_iid]),
        }
    return contrasts


def analyze(out):
    started = perf_counter()
    qualification = READ(out / "qualification.json")
    if not qualification["generator_phase_authorized"]:
        raise ValueError("Original RGB8 development probe did not qualify")
    assert SHA(out / "probe-inputs.npz") == qualification["feature_archive_sha256"]
    assert SHA(out / "input-lock.json") == qualification["input_lock_sha256"]
    lock = READ(out / "input-lock.json")
    assert SHA(Path(__file__)) == lock["sources"][str(Path(__file__))]
    eligible = qualification["eligible_views"]
    with np.load(out / "probe-inputs.npz", allow_pickle=False) as archive:
        head = archive["center"], archive["prototypes"]
        reference = {view: archive[f"{view}__original"] for view in eligible}
    marginal = bands.marginal.locked(bands.MARGINAL)
    budget = bands.budget.locked(bands.BUDGET)
    assert lock["fit"] == marginal["fit"] == budget["fit"]
    assert lock["development"] == marginal["reference"] == budget["ref"]
    vocabulary = bands.budget.pair.WORDS
    assert SHA(vocabulary) in READ(bands.budget.PRIOR / "inputs-lock.json")["sources"].values()
    words = MED.baseline.table(vocabulary)[1]
    assert len(words) == 1280
    read_features = extractor()
    views = {v: {} for v in eligible}
    scores, identity_domains = {}, {}
    for panel in PANELS:
        images, sources, keys = generation_data(panel, marginal, budget, words)
        identity_domains[panel] = {key["identity"] for key in keys}
        physical, vectors = {}, {}
        for view in eligible:
            views[view][panel] = {}
            physical[view] = {}
            for arm, rgb in images.items():
                vectors[f"{view}__{arm}"] = read_features(rgb if view == "rgb" else bands.split(rgb)[view])
                x = vectors[f"{view}__{arm}"]
                pred = predict(x, head, qualification["cosine_floor"], qualification["margin_floor"])
                views[view][panel][arm] = pred
                physical[view][arm] = describe(pred) | {"per_image": as_rows(pred), "mmd2": mmd2(x, reference[view])}
        old = READ(bands.BUDGET / "report.json")["panels"][panel]["points"]
        old_iid = READ(bands.MARGINAL / "report.json")["panels"][panel]["all_points_mmd2"]
        old = old | {"iid-spatial": old_iid["spatial_iid"], "iid-raw": old_iid["raw_iid"]}
        errors = {arm: abs(physical["rgb"][arm]["mmd2"] - old[arm]) for arm in images}
        assert max(errors.values()) < 1e-5, errors
        archive = out / f"generated-{panel}-features.npz"
        np.savez_compressed(archive, **vectors)
        scores[panel] = {"identities": keys, "sources": sources, "features_sha256": SHA(archive),
                         "rgb8_sha256": {k: list(map(MED.hash_array, v)) for k, v in images.items()},
                         "scores": physical, "mmd2_replay_max_abs": max(errors.values())}
    assert identity_domains["main"].isdisjoint(identity_domains["supplement"])
    SAVE(out / "report.json", {"classes": LABELS, "views": eligible, "panels": scores,
         "paired_support_fraction": contrasts(views), "trained_budget_power": 38, "trained_seeds": SEEDS,
         "attempted": 192, "failed": 0, "unique_identity_clusters": 24,
         "elapsed_seconds": perf_counter() - started, "qualification_sha256": SHA(out / "qualification.json"),
         "formal_or_sealed_read": False, "trained_models": 0})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("qualify", "analyze"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    {"qualify": qualify, "analyze": analyze}[args.phase](args.out)
