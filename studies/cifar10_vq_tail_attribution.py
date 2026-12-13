"""Separate the original-byte tail from the older-prefix VQ representation."""

import argparse
from pathlib import Path
import shutil

import numpy as np
import torch

import cifar10_vq_tail_replication as rep


ar, vq, tail = rep.ar, rep.vq, rep.tail
REPLICA = Path("tmp/2026-11-30-vq-tail-replicate")
ARM = "rgb-tail"
REFERENCES = ("raw", "tail")
SEEDS = (tail.SEED, rep.SEED)
TRAINING_SHA = "18a56eee2cd71c299f448cd3c44bb9595e03db3f6a78ae5c72eb9eb4b171c0c1"
REPLICA_MANIFEST_SHA = "c878e9f20b1ed1392b954521377c177cc20a77207556331545cd2a3fc0303388"
EXTRA_PANELS = ("offset", "boundary")


def reference_dir(seed, arm):
    if seed == rep.SEED:
        return REPLICA/f"{seed}-{arm}"
    return (tail.SOURCE if arm == "raw" else rep.PREVIOUS)/tail.MODEL_DIR[arm]


def reference_score(seed, arm, panel):
    if panel == "dev":
        return reference_dir(seed, arm)/"dev-1000.npz"
    if seed == tail.SEED:
        return rep.PREVIOUS/f"dense-dense-{arm}.npz"
    return REPLICA/f"{panel}-{seed}-{arm}.npz"


def split_inputs(images, meta, frozen):
    rows, cuts = meta["rows"], meta["cuts"]
    older = np.maximum(cuts.astype(np.int64)//vq.BLOCK-1, 0)*vq.BLOCK
    prefixes = rep.raw_inputs(images, {"rows": rows, "cuts": older}, frozen)
    suffixes = [images[row, left:cut] for row, left, cut in zip(rows, older, cuts, strict=True)]
    tokens = [np.concatenate((part, suffix), dtype=np.uint16)
              for part, suffix in zip(prefixes, suffixes, strict=True)]
    return tokens, older, np.array([len(part) for part in prefixes], dtype=np.int64)


def reference_receipts(source, prior, launch, run):
    if ar.digest_file(Path(ar.__file__)) != TRAINING_SHA:
        raise ValueError("The shared optimizer entry changed")
    manifest = ar.read_json(tail.checked(REPLICA/"artifact-sha256.json", REPLICA_MANIFEST_SHA))
    prior2 = ar.read_json(tail.checked(REPLICA/"protocol.json", manifest["protocol.json"]))
    if (prior2["source_sha256"] != tail.FILE_SHA["protocol.json"] or prior["source_sha"] != tail.FILE_SHA
            or tuple(launch["steps"]) != ar.STEPS or launch["batch_size"] != vq.BATCH
            or launch["width"] != ar.WIDTH):
        raise ValueError("Reference contracts differ")
    provenance = {}
    for seed in SEEDS:
        weight = f"pixel-initial-{seed}.pt"
        original = tail.checked(tail.SOURCE/weight, launch["initial"][weight])
        shutil.copyfile(original, run/weight)
        common = torch.load(original, map_location="cpu", weights_only=True)
        for arm in REFERENCES:
            directory = reference_dir(seed, arm)
            zero = torch.load(directory/"checkpoint-0.pt", map_location="cpu", weights_only=True)
            result = ar.read_json(directory/"result.json")
            update_bounds = [(part["from_step"], part["step"]) for part in result["updates"]]
            if (tuple(update_bounds) != tuple(zip(ar.STEPS[:-1], ar.STEPS[1:], strict=True))
                    or zero.keys() != common.keys()
                    or not all(torch.equal(common[key], zero[key]) for key in common)
                    or result["parameters"] != sum(value.numel() for value in common.values())):
                raise ValueError(f"Unmatched reference: {seed}-{arm}")
            old_arm = source["arms"]["raw"] if arm == "raw" else prior["arms"]["tail"]
            for key in ("effective", "padded"):
                if sum(part[key] for part in result["updates"]) != old_arm["fit"][f"actual_{key}"]:
                    raise ValueError(f"Unmatched reference training positions: {seed}-{arm}")
            prior2_paths = manifest if seed == rep.SEED else {}
            for name in ("checkpoint-0.pt", "checkpoint-1000.pt", "result.json"):
                path = directory/name
                digest = ar.digest_file(path)
                check = prior2_paths.get(f"{seed}-{arm}/{name}")
                if check is not None and digest != check:
                    raise ValueError(f"Reference evidence changed: {path}")
                provenance[path.as_posix()] = digest
            panels = ("dev", "dense", *EXTRA_PANELS) if seed == rep.SEED else ("dev", "dense")
            for panel in panels:
                score = reference_score(seed, arm, panel)
                meta = tail.read_meta(run/"dense-schedule.npz") if panel == "dense" else tail.read_source_meta(source, panel)
                score_id = score.relative_to(REPLICA).as_posix() if seed == rep.SEED else None
                if score_id in manifest:
                    tail.checked(score, manifest[score_id])
                with np.load(score, allow_pickle=False) as data:
                    if any(not np.array_equal(data[key], meta[key]) for key in meta) or not np.isfinite(data["logits"]).all():
                        raise ValueError(f"Reference score changes the original targets: {score}")
                provenance[score.as_posix()] = ar.digest_file(score)
    return provenance


def prepare(run):
    vq.event("vq_tail_attribution.prepare_started")
    source = tail.source_settings()
    prior = ar.read_json(tail.checked(rep.PREVIOUS/"protocol.json", rep.PREVIOUS_PROTOCOL_SHA))
    launch = ar.read_json(tail.checked(tail.SOURCE/"ar-protocol.json", tail.FILE_SHA["ar-protocol.json"]))
    run.mkdir(exist_ok=True)
    protocol = run/"protocol.json"
    if protocol.exists():
        raise FileExistsError(protocol)
    for path in (ar.verify(tail.SOURCE, "schedule.npz", source),
                 tail.checked(rep.PREVIOUS/"dense-schedule.npz", rep.DENSE_SHA)):
        shutil.copyfile(path, run/path.name)
    refs = reference_receipts(source, prior, launch, run)
    stats = {}
    artifacts = ["schedule.npz", "dense-schedule.npz", *(f"pixel-initial-{seed}.pt" for seed in SEEDS)]
    for role in ("fit", "dev"):
        images, _ = tail.read_pixels(source, role)
        meta = tail.read_meta(run/"schedule.npz", f"{role}_")
        tail.verify_meta(images, meta)
        tokens, older, counts = split_inputs(images, meta, source)
        ids, lengths, stats[role] = tail.make_pack(tokens, meta, run)
        if not np.array_equal(lengths.astype(np.int64)-1, counts+meta["cuts"]-older):
            raise ValueError("Raw tail did not occupy one slot per byte")
        filename = f"{ARM}-{role}.npz"
        np.savez_compressed(run/filename, ids=ids, lengths=lengths, older=older, rgb_bpe_lengths=counts, **meta)
        artifacts.append(filename)
    full_meta = {"rows": np.arange(len(images)), "cuts": np.full(len(images), vq.GRID)}
    full, _, _ = split_inputs(images, full_meta, source)
    lengths = np.array([len(tokens) for tokens in full])
    filename = f"{ARM}-images.npz"
    np.savez_compressed(run/filename, ids=np.concatenate(full), offsets=np.r_[0, lengths.cumsum()])
    artifacts.append(filename)
    indices = np.arange(48)
    chosen_rows, chosen_cuts = meta["rows"][indices], meta["cuts"][indices]
    modified = images[chosen_rows].copy()
    for i, cut in enumerate(chosen_cuts):
        modified[i, cut:] ^= 255
    altered, _, _ = split_inputs(modified, {"rows": indices, "cuts": chosen_cuts}, source)
    if any(not np.array_equal(tokens[i], other) for i, other in zip(indices, altered, strict=True)):
        raise ValueError("An unobserved byte changed a model input")
    digests = {name: ar.digest_file(run/name) for name in artifacts}
    ar.save_json(protocol, {"arm": ARM, "seeds": SEEDS, "arms": {ARM: stats}, "sha256": digests,
                            "baseline_sha256": refs, "source_sha256": tail.FILE_SHA["protocol.json"],
                            "training_sha256": TRAINING_SHA, "block_bytes": vq.BLOCK,
                            "width": ar.WIDTH, "batch_size": vq.BATCH, "steps": ar.STEPS})
    ar.save_json(run/"ar-protocol.json", {"chosen": ARM, "initial": launch["initial"],
                                        "source_sha256": ar.digest_file(protocol)})
    vq.event("vq_tail_attribution.prepared", seeds=SEEDS, full_images=len(full),
             checked_unknown_suffixes=len(indices), fit_padded=stats["fit"]["actual_padded"],
             dev_padded=stats["dev"]["actual_padded"])


def evaluation_panel(run, panel):
    source = tail.source_settings()
    settings = ar.read_json(run/"protocol.json")
    pixels, _ = tail.read_pixels(source, "dev")
    schedule = ar.verify(run, "schedule.npz", settings)
    with np.load(schedule, allow_pickle=False) as contents:
        classes = contents["classes"]
    if panel == "dense":
        meta = tail.read_meta(ar.verify(run, "dense-schedule.npz", settings))
    else:
        meta = tail.read_source_meta(source, panel)
    rep.validate_panel(pixels, classes, meta)
    return pixels, classes, meta, source


def new_model(run, seed):
    model = ar.PixelGru()
    weights = run/f"{seed}-{ARM}"/"checkpoint-1000.pt"
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    return model.eval()


def score_panel(run, panel):
    seeds = SEEDS if panel == "dense" else (rep.SEED,)
    files = {seed: run/f"{panel}-{seed}-{ARM}.npz" for seed in seeds}
    if any(file.exists() for file in files.values()):
        raise FileExistsError(f"Existing score panel: {panel}")
    vq.event("vq_tail_attribution.score_started", panel=panel, seeds=seeds)
    images, _, meta, source = evaluation_panel(run, panel)
    tokens, older, bpe_lengths = split_inputs(images, meta, source)
    raw = int((meta["cuts"]-older).sum())
    if raw+int(bpe_lengths.sum()) != sum(map(len, tokens)):
        raise ValueError("Raw suffix and older BPE do not account for all content positions")
    rep.score_tokens(tokens, {seed: new_model(run, seed) for seed in seeds}, meta, files)
    vq.event("vq_tail_attribution.score_complete", panel=panel, original_tail_positions=raw,
             older_bpe_positions=int(bpe_lengths.sum()), targets=len(tokens))


def compare_arms(raw, rgb_tail, vq_tail, meta, classes):
    raw_tail_effect = rep.grade_pairs(raw, rgb_tail, meta, classes)
    vq_effect = rep.grade_pairs(rgb_tail, vq_tail, meta, classes)
    full_effect = rep.grade_pairs(raw, vq_tail, meta, classes)
    a, b, c = (result["paired"]["all"]["target_mean_delta"]
               for result in (raw_tail_effect, vq_effect, full_effect))
    if not np.isclose(a+b, c, rtol=0, atol=1e-10):
        raise ValueError("The two predicted byte effects do not add to the measured total")
    for piece in (raw_tail_effect, vq_effect, full_effect):
        upper = piece["paired"]["all"]["one_sided_upper_95"]
        piece["nll_noninferior"] = upper <= .01
        piece["nll_improved"] = upper < 0
        piece["padded_reduction"] = 1-piece["padded_ratio"]
    nlls = [tail.grade(path, meta)[0] for path in (raw, rgb_tail, vq_tail)]
    distance = nlls[1]-(nlls[0]+nlls[2])/2
    pointwise = np.abs(nlls[2]-nlls[1])
    rows = meta["rows"]
    counts = np.bincount(rows, minlength=len(classes))
    present = counts>0
    per_image = np.bincount(rows, weights=distance, minlength=len(classes))[present]/counts[present]
    midpoint = ar.paired_intervals(per_image, classes[present])
    return {"rgb_tail_vs_raw": raw_tail_effect, "vq_tail_vs_rgb_tail": vq_effect,
            "vq_tail_vs_raw": full_effect, "rgb_tail_fraction_of_total": a/c if c<0 else None,
            "rgb_tail_minus_midpoint": midpoint,
            "older_prefix_absolute_delta_median_p95_max":
                np.quantile(pointwise, [.5, .95, 1.]).tolist()}


def report(run, panel):
    _, classes, meta, _ = evaluation_panel(run, panel)
    settings = ar.read_json(run/"protocol.json")
    seeds = SEEDS if panel in {"dev", "dense"} else (rep.SEED,)
    results = {}
    for seed in seeds:
        old, composite = (reference_score(seed, arm, panel) for arm in REFERENCES)
        for path in (old, composite):
            tail.checked(path, settings["baseline_sha256"][path.as_posix()])
        baseline = (run/f"{seed}-{ARM}"/"dev-1000.npz" if panel == "dev"
                    else run/f"{panel}-{seed}-{ARM}.npz")
        results[seed] = compare_arms(old, baseline, composite, meta, classes)
    ar.save_json(run/f"report-{panel}.json", results)
    vq.event("vq_tail_attribution.reported", panel=panel, effects={
        seed: {pair: contrasts[pair]["paired"]["all"]["target_mean_delta"]
               for pair in ("rgb_tail_vs_raw", "vq_tail_vs_rgb_tail", "vq_tail_vs_raw")}
        for seed, contrasts in results.items()
    })


def cross_display(run):
    vq.event("vq_tail_attribution.cross_started")
    _, classes, meta, source = evaluation_panel(run, "dev")
    settings = ar.read_json(run/"protocol.json")
    old = reference_dir(rep.SEED, "raw")/"checkpoint-1000.pt"
    old = tail.checked(old, settings["baseline_sha256"][old.as_posix()])
    model = ar.PixelGru()
    model.load_state_dict(torch.load(old, map_location="cpu", weights_only=True))
    cases = {
        "raw-on-rgb-tail": (model.eval(), ar.verify(run, f"{ARM}-dev.npz", settings)),
        "rgb-tail-on-raw": (new_model(run, rep.SEED), ar.verify(tail.SOURCE, "raw-dev.npz", source)),
    }
    for name, (checkpoint, pack) in cases.items():
        rep.score_tokens(tail.read_packed(pack.parent, pack.name), {rep.SEED: checkpoint},
                         meta, {rep.SEED: run/f"cross-{name}.npz"})
    raw, rgb_tail = (reference_score(rep.SEED, "raw", "dev"), run/f"{rep.SEED}-{ARM}"/"dev-1000.npz")
    tail_display, raw_display = (run/f"cross-{name}.npz" for name in cases)
    variants = {
        "raw_model_tail_input_minus_raw_input": (raw, tail_display),
        "tail_model_tail_input_minus_raw_input": (raw_display, rgb_tail),
        "tail_training_minus_raw_training_on_tail_input": (tail_display, rgb_tail),
        "tail_training_minus_raw_training_on_raw_input": (raw, raw_display),
    }
    ar.save_json(run/"report-cross.json", {
        name: rep.grade_pairs(a, b, meta, classes) for name, (a, b) in variants.items()
    })
    vq.event("vq_tail_attribution.cross_complete", targets=len(meta["rows"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "fit", "score", "report", "cross"))
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument("--panel", choices=("dev", "dense", *EXTRA_PANELS))
    args = parser.parse_args()
    rep.configure_cpu()
    if args.action == "prepare":
        prepare(args.run)
    elif args.action == "fit" and args.seed is not None:
        ar.fit(args.run, args.seed, ARM, ar.read_json(args.run/"protocol.json"))
    elif args.action == "score" and args.panel in {"dense", *EXTRA_PANELS}:
        score_panel(args.run, args.panel)
    elif args.action == "report" and args.panel:
        report(args.run, args.panel)
    elif args.action == "cross":
        cross_display(args.run)
    else:
        parser.error("fit requires --seed. score and report require --panel.")


if __name__ == "__main__":
    main()
