"""Replicate the fixed raw-tail CIFAR-10 comparison from its second cold start."""

import argparse
from hashlib import sha256
from pathlib import Path
import shutil
import time

import numpy as np
import psutil
import torch
from tokenizers import Tokenizer

import cifar10_lossless_vq_ar as ar
import cifar10_lossless_vq_bpe as vq
import cifar10_vq_tail_ar as tail


PREVIOUS = Path("tmp/2026-11-29-vq-tail-01")
PREVIOUS_PROTOCOL_SHA = "2263cebcf6124aaa829031f28cb2ce8389d9976bab1b4c7a43bd419732b677e0"
SEED = 291150
ARMS = ("raw", "tail")
DENSE_SHA = "0a34bfe79a227ebf91c1e8412603dfec3d4d24490454d7b3269e4b274974bfb5"
PANELS = ("dev", "dense", "offset", "boundary", "new")


def prepare(run):
    frozen = tail.source_settings()
    prior_dir = tail.SOURCE
    old_launch = ar.read_json(tail.checked(prior_dir/"ar-protocol.json", tail.FILE_SHA["ar-protocol.json"]))
    previous = ar.read_json(tail.checked(PREVIOUS/"protocol.json", PREVIOUS_PROTOCOL_SHA))
    if (not previous["gate"] or previous["source_sha"] != tail.FILE_SHA
            or ar.digest_file(Path(ar.__file__)) != previous["training_entry_sha"]
            or old_launch["steps"] != list(ar.STEPS)
            or old_launch["width"] != ar.WIDTH or old_launch["batch_size"] != vq.BATCH):
        raise ValueError("Prior launch and representation gate do not match")
    weight = f"pixel-initial-{SEED}.pt"
    initialization = tail.checked(prior_dir/weight, old_launch["initial"][weight])
    schedule = ar.verify(prior_dir, "schedule.npz", frozen)
    dense = tail.checked(PREVIOUS/"dense-schedule.npz", DENSE_SHA)
    settings = {
        "seed": SEED, "batch_size": vq.BATCH, "steps": list(ar.STEPS), "width": ar.WIDTH,
        "learning_rate": .001, "source_sha256": tail.FILE_SHA["protocol.json"],
        "arms": {"raw": frozen["arms"]["raw"], "tail": previous["arms"]["tail"]},
    }
    files = {p.name: p for p in (initialization, schedule, dense)}
    for panel in ("fit", "dev", "offset", "boundary"):
        packed = f"tail-{panel}.npz"
        files[packed] = tail.checked(PREVIOUS/packed, previous["sha256"][packed])
        if panel != "boundary":
            packed = f"raw-{panel}.npz"
            files[packed] = ar.verify(prior_dir, packed, frozen)
    dev_ratio = settings["arms"]["tail"]["dev"]["actual_padded"] / settings["arms"]["raw"]["dev"]["actual_padded"]
    offset_ratio = (
        settings["arms"]["tail"]["offset"]["actual_padded"]
        / settings["arms"]["raw"]["offset"]["actual_padded"]
    )
    if dev_ratio > .95 or offset_ratio >= 1:
        raise ValueError("The matched inputs fail the position gate")
    fit_pixels, _ = tail.read_pixels(frozen, "fit")
    dev_pixels, _ = tail.read_pixels(frozen, "dev")
    tail.verify_meta(fit_pixels, tail.read_meta(schedule, "fit_"))
    tail.verify_meta(dev_pixels, tail.read_meta(schedule, "dev_"))
    tail.verify_meta(dev_pixels, tail.read_meta(dense))
    run.mkdir(exist_ok=True)
    protocol_path = run/"protocol.json"
    if protocol_path.exists():
        raise FileExistsError(protocol_path)
    settings["sha256"] = {name: ar.digest_file(path) for name, path in files.items()}
    for name, path in files.items():
        shutil.copyfile(path, run/name)
        ar.verify(run, name, settings)
    ar.save_json(protocol_path, settings)
    ar.save_json(run/"ar-protocol.json", {
        "chosen": "tail", "initial": {weight: old_launch["initial"][weight]},
        "source_sha256": ar.digest_file(protocol_path),
    })
    vq.event("vq_tail_replica.prepared", initial_sha=settings["sha256"][weight],
             dev_padded_ratio=dev_ratio, offset_padded_ratio=offset_ratio)


def configure_cpu():
    process = psutil.Process()
    process.nice(psutil.IDLE_PRIORITY_CLASS)
    process.cpu_affinity(process.cpu_affinity()[:1])
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if psutil.virtual_memory().available < 4 * 1024**3:
        raise RuntimeError("At least 4 GiB of available memory is required")


def validate_panel(images, classes, meta):
    rows, cuts, labels = (meta[k] for k in ("rows", "cuts", "labels"))
    if (classes.shape != (len(images),) or not rows.size
            or rows.shape != cuts.shape or rows.shape != labels.shape or rows.ndim != 1
            or rows.dtype.kind not in "iu" or cuts.dtype.kind not in "iu" or labels.dtype.kind not in "iu"
            or rows.min() < 0 or rows.max() >= len(images) or cuts.min() < 0 or cuts.max() >= vq.GRID
            or len(np.unique(rows * vq.GRID + cuts)) != len(rows)):
        raise ValueError("Invalid original image or distinct cut schedule")
    tail.verify_meta(images, meta)


def read_panel(run, panel, eligibility=None):
    frozen = tail.source_settings()
    config = ar.read_json(run/"protocol.json")
    if panel == "new":
        if eligibility is None:
            raise ValueError("New images require a pre-score identity audit receipt")
        receipt = ar.read_json(eligibility)
        if receipt.get("approved_for_development") is not True or receipt.get("origin_batch") != 2:
            raise ValueError("Unapproved new image role or source")
        pack = tail.checked(eligibility.parent/receipt["pack"], receipt["pack_sha256"])
        with np.load(pack, allow_pickle=False) as f:
            images, classes = f["images"], f["classes"]
            meta = {key: f[key] for key in ("rows", "cuts", "labels")}
            image_hashes = f["sha256"]
        if (images.shape != (200, 32, 32, 3) or images.dtype != np.uint8
                or np.bincount(classes.astype(int)).tolist() != [20]*10
                or len(set(image_hashes.tolist())) != len(images)
                or any(sha256(image.tobytes()).hexdigest() != digest
                       for image, digest in zip(images, image_hashes.tolist(), strict=True))):
            raise ValueError("New image identity, layout, or class balance changed")
        images = vq.scan(images.transpose(0, 3, 1, 2))
        cells = meta["rows"]*48 + (meta["cuts"]//(vq.GRID//4))*12 + meta["cuts"]%12
        if not np.array_equal(np.sort(cells), np.arange(9600)):
            raise ValueError("Expected each depth and offset once per new development image")
        codes = None
    else:
        images, codes = tail.read_pixels(frozen, "dev")
        with np.load(ar.verify(run, "schedule.npz", config), allow_pickle=False) as f:
            classes = f["classes"]
        if panel == "dense":
            meta = tail.read_meta(ar.verify(run, "dense-schedule.npz", config))
        else:
            meta = tail.read_source_meta(frozen, panel)
    validate_panel(images, classes, meta)
    return images, codes, classes, meta


def raw_inputs(images, meta, frozen):
    tokenizer = Tokenizer.from_file(str(ar.verify(tail.SOURCE, "raw-bpe.json", frozen)))
    remap, words = vq.token_table(tokenizer, 0, 256)
    observed = [images[row, :cut] for row, cut in zip(meta["rows"], meta["cuts"], strict=True)]
    tokens = vq.bpe_encode(tokenizer, remap, observed)
    for prefix, encoded in zip(observed, tokens, strict=True):
        if b"".join(words[i] for i in encoded) != bytes(prefix):
            raise ValueError("Direct BPE failed exact prefix recovery")
    return tokens


def vq_inputs(images, codes, meta, frozen, *, near=False):
    tools = tail.residual_tools(frozen)
    book, _, _, decoder = tools
    if codes is None:
        codes = vq.nearest(images.reshape(-1, tail.N_BLOCKS, vq.BLOCK), book)
    bank = tail.make_bank(images, codes, tools)
    original = tail.old_prefixes(bank, images, meta)
    recent, distal, selection = [], [], []
    for i, (ids, row, cut) in enumerate(zip(original, meta["rows"], meta["cuts"], strict=True)):
        prefix = images[row, :cut]
        recent_ids = tail.change_block(ids, prefix, decoder)
        if not near:
            recent.append(recent_ids)
            continue
        if cut >= vq.BLOCK*2:
            distal_ids = tail.change_block(ids, prefix, decoder, distance=2)
            if len(recent_ids) == len(distal_ids):
                selection.append(i)
                recent.append(recent_ids)
                distal.append(distal_ids)
    if near:
        return recent, distal, np.array(selection, dtype=np.int64)
    return recent


def model_for(run, seed, arm):
    if seed == SEED:
        path = run/f"{seed}-{arm}"/"checkpoint-1000.pt"
    elif arm == "raw":
        return tail.model_for(PREVIOUS, "raw")
    else:
        path = PREVIOUS/tail.MODEL_DIR["tail"]/"checkpoint-1000.pt"
    model = ar.PixelGru()
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model.eval()


@torch.inference_mode()
def score_tokens(tokens, models, meta, files):
    start = time.perf_counter()
    lengths = []
    batch_shapes = []
    logits = {seed: [] for seed in models}
    for begin in range(0, len(tokens), 4000):
        ids, encoded_lengths = vq.allocate(tokens[begin:begin+4000])
        lengths.append(encoded_lengths)
        for offset in range(0, len(ids), vq.BATCH):
            batch = slice(offset, offset+vq.BATCH)
            lens = torch.from_numpy(encoded_lengths[batch].astype(np.int64))
            tensor = torch.from_numpy(ids[batch, :int(lens.max())].astype(np.int64))
            batch_shapes.append(tensor.shape)
            for seed, model in models.items():
                logits[seed].append(model(tensor, lens).numpy())
    shapes = np.array(batch_shapes)
    lengths = np.concatenate(lengths)
    counts = vq.encoder_output_stats(tokens)
    effective = int(lengths.sum())
    padded = int(np.prod(shapes, axis=1).sum())
    if effective != len(tokens)+counts.sum() or padded < effective:
        raise ValueError("Input position accounting failed")
    for seed, chunks in logits.items():
        output = np.concatenate(chunks)
        if not np.isfinite(output).all() or files[seed].exists():
            raise ValueError("Score output is invalid or would overwrite evidence")
        np.savez(files[seed], logits=output, batch_shapes=shapes, lengths=lengths, **meta)
    kinds = ("raw_tokens", "code_tokens", "residual_literals", "residual_merges", "zero_run_tokens")
    tally = dict(zip(kinds, map(int, counts.sum(axis=0)), strict=True))
    vq.event("vq_tail_replica.scored", files=[str(path) for path in files.values()],
             targets=len(lengths), effective=effective, padded=padded, bos=len(lengths),
             padding=padded-effective, positions=tally,
             seconds=time.perf_counter()-start)


def score_panel(run, panel, arm, eligibility):
    if panel == "dev":
        raise ValueError("Use the recorded training evaluations for the main panel")
    seeds = (tail.SEED, SEED) if panel == "new" else (SEED,)
    files = {seed: run/f"{panel}-{seed}-{arm}.npz" for seed in seeds}
    if any(path.exists() for path in files.values()):
        raise FileExistsError("The scoring results already exist")
    vq.event("vq_tail_replica.score_started", panel=panel, arm=arm, seeds=seeds)
    images, codes, classes, meta = read_panel(run, panel, eligibility)
    frozen = tail.source_settings()
    if panel == "new":
        full = dict(rows=np.arange(len(images)), cuts=np.full(len(images), vq.GRID))
        if arm == "raw":
            raw_inputs(images, full, frozen)
        else:
            vq_inputs(images, codes, full, frozen)
        vq.event("vq_tail_replica.full_images_exact", images=len(classes), arm=arm)
    if arm == "raw":
        tokens = raw_inputs(images, meta, frozen)
    else:
        tokens = vq_inputs(images, codes, meta, frozen)
    score_tokens(tokens, {seed: model_for(run, seed, arm) for seed in seeds}, meta, files)


def score_near(run):
    vq.event("vq_tail_replica.near_started")
    images, codes, _, meta = read_panel(run, "dense")
    recent, distal, selection = vq_inputs(images, codes, meta, tail.source_settings(), near=True)
    model = {SEED: model_for(run, SEED, "tail")}
    same = {key: values[selection] for key, values in meta.items()}
    for name, tokens in (("recent", recent), ("distal", distal)):
        score_tokens(tokens, model, same, {SEED: run/f"near-{name}.npz"})
    vq.event("vq_tail_replica.near_complete", targets=len(selection))


def grade_pairs(raw, candidate, meta, classes):
    raw_nll, raw_padded = tail.grade(raw, meta)
    candidate_nll, candidate_padded = tail.grade(candidate, meta)
    rows, cuts = meta["rows"], meta["cuts"]
    delta = candidate_nll-raw_nll
    strata = {"all": np.ones(len(rows), dtype=bool), "boundary": (cuts > 0) & (cuts % 12 == 0),
              "partial": cuts % 12 > 0}
    strata.update({f"depth-{i}": cuts//(vq.GRID//4) == i for i in range(4)})
    strata.update({f"offset-{i}": cuts % 12 == i for i in range(12)})
    results = {}
    for name, subset in strata.items():
        count = np.bincount(rows[subset], minlength=len(classes))
        present = count > 0
        if not present.any():
            continue
        means = np.bincount(rows[subset], weights=delta[subset], minlength=len(classes))[present]/count[present]
        results[name] = {"targets": int(subset.sum()), "images": int(present.sum()),
                         "target_mean_delta": float(delta[subset].mean()), "images_improved": int((means<0).sum()),
                         **ar.paired_intervals(means, classes[present])}
    ratio = candidate_padded/raw_padded
    upper = results["all"]["one_sided_upper_95"]
    return {"raw_nll": float(raw_nll.mean()), "candidate_nll": float(candidate_nll.mean()),
            "raw_padded": raw_padded, "candidate_padded": candidate_padded, "padded_ratio": ratio,
            "passes_joint_noninferiority": ratio <= .95 and upper <= .01,
            "passes_joint_superiority": ratio <= .95 and upper < 0, "paired": results}


def report(run, panel, eligibility):
    images, _, classes, meta = read_panel(run, "dense" if panel == "near" else panel, eligibility)
    seeds = (tail.SEED, SEED) if panel == "new" else (SEED,)
    if panel == "near":
        baseline, candidate = (run/f"near-{name}.npz" for name in ("distal", "recent"))
        compared = tail.read_meta(baseline)
        validate_panel(images, classes, compared)
        keys = meta["rows"]*vq.GRID+meta["cuts"]
        chosen = compared["rows"]*vq.GRID+compared["cuts"]
        if len(np.unique(chosen)) != len(chosen) or not np.isin(chosen, keys).all():
            raise ValueError("The near match is outside the frozen panel")
        with np.load(baseline, allow_pickle=False) as a, np.load(candidate, allow_pickle=False) as b:
            if not np.array_equal(a["lengths"], b["lengths"]):
                raise ValueError("The near-end diagnostic requires equal effective input length")
        scores = {SEED: grade_pairs(baseline, candidate, compared, classes)}
    else:
        scores = {}
        for seed in seeds:
            a, b = (run/f"{seed}-{arm}"/"dev-1000.npz" if panel == "dev"
                    else run/f"{panel}-{seed}-{arm}.npz" for arm in ARMS)
            scores[seed] = grade_pairs(a, b, meta, classes)
    ar.save_json(run/f"report-{panel}.json", scores)
    vq.event("vq_tail_replica.reported", panel=panel, paired={seed: values["paired"]["all"] for seed, values in scores.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "fit", "score", "near", "report"))
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--arm", choices=ARMS)
    parser.add_argument("--panel", choices=(*PANELS, "near"))
    parser.add_argument("--eligibility", type=Path)
    args = parser.parse_args()
    configure_cpu()
    if args.action == "prepare":
        prepare(args.run)
    elif args.action == "fit":
        if not args.arm:
            parser.error("fit requires --arm")
        settings = ar.read_json(args.run/"protocol.json")
        ar.fit(args.run, SEED, args.arm, settings)
    elif args.action == "score" and args.arm and args.panel in PANELS:
        score_panel(args.run, args.panel, args.arm, args.eligibility)
    elif args.action == "near":
        score_near(args.run)
    elif args.action == "report" and args.panel:
        report(args.run, args.panel, args.eligibility)
    else:
        parser.error("score requires --panel and --arm. report requires --panel.")


if __name__ == "__main__":
    main()
