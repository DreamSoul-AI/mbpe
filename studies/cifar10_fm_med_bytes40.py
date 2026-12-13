"""Continue the two CPU RGB8/MED pairs to 2**40 and score three budgets."""

from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np
import psutil
import torch
from PIL import Image, ImageDraw

import cifar10_fm_med_bytes38 as previous


base = previous.base
ROOT = Path("tmp/2026-12-08-cifar-med-byte-flow40")
ARCHIVES = {36: previous.LOW, 38: previous.ROOT / "run-r01"}
TARGET = 2**40
STOP = 3386
PREVIOUS = previous.STOP
STEP_FLOP = previous.STEP_FLOP
ARMS, SEEDS = base.ARMS, base.SEEDS
read, save = previous.read, previous.save


def load_state(path, sha, seed, count):
    assert base.sha(path) == sha
    state = torch.load(path, map_location="cpu", weights_only=True)
    assert state["seed"] == seed and state["device"] == "cpu"
    assert state["total"] == count * STEP_FLOP and len(state["trace"]) == count
    assert torch.equal(state["rng"], previous.verify_rng_and_batches(seed, state["trace"]))
    model = base.flow.pilot.Endpoint(256)
    model.load_state_dict(state["model"], strict=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
    optimizer.load_state_dict(state["optimizer"])
    assert len(optimizer.param_groups) == 1 and optimizer.param_groups[0]["lr"] == .001
    assert len(optimizer.state) == len(list(model.parameters()))
    for parameter in model.parameters():
        moments = optimizer.state[parameter]
        assert parameter.isfinite().all() and int(moments["step"]) == count
        for key in ("exp_avg", "exp_avg_sq"):
            assert moments[key].shape == parameter.shape and moments[key].isfinite().all()
    return state


def preflight(out):
    inputs = ARCHIVES[36] / "inputs.npz"
    old_lock = base.locked(ARCHIVES[36])
    lock38 = previous.locked(ARCHIVES[38])
    assert old_lock["identity"] == lock38["identity"] and len(old_lock["identity"]) == 12
    assets = base.metric.cover.ASSET
    gallery_path = base.metric.cover.GALLERY / "manifest.json"
    gallery = read(gallery_path)
    assert not gallery["formal_reference_or_output_read"] and gallery["ref_keys"] == old_lock["reference"]
    assert all(base.sha(assets / p) == h for p, h in gallery["feature_assets"].items())
    sources = [Path(__file__), ROOT / "protocol.md", inputs, gallery_path]
    sources.extend(assets / p for p in gallery["feature_assets"])
    sources.extend(Path(module.__file__) for module in (previous, base, base.flow, base.med, base.metric, base.shards))
    with np.load(inputs, allow_pickle=False) as packet:
        raw = np.stack([base.med.offset_inverse(row, 32, 32) for row in packet["raw_fit"]])
        assert list(map(base.med.hash_array, raw)) == old_lock["fit"]
        assert list(map(base.med.hash_array, packet["reference"])) == old_lock["reference"]
        np.testing.assert_array_equal(base.domains(raw, "med"), packet["med_fit"])
        recovered = np.stack([base.med.restore(base.med.offset_inverse(row, 32, 32), "med")
                              for row in packet["med_fit"]])
        np.testing.assert_array_equal(recovered, raw)
    state_shas = {}
    for level, folder in ARCHIVES.items():
        report = read(folder / "report.json")
        assert not report["formal_data_read"] and base.sha(folder / "features.npz") == report["features_sha256"]
        sources.extend(folder / name for name in ("report.json", "features.npz"))
        for seed in SEEDS:
            for arm in ARMS:
                stem = folder / "samples" / f"{seed}-{arm}"
                sample = read(stem.with_suffix(".json"))
                assert sample["attempted"] == sample["successes"] == 12 and sample["steps"] == 16
                assert all(all(r[k] == v for k, v in identity.items()) for r, identity in
                           zip(sample["rows"], old_lock["identity"], strict=True))
                assert base.sha(stem.with_suffix(".npz")) == sample["samples_sha256"]
                sources.extend((stem.with_suffix(".json"), stem.with_suffix(".npz")))
    for seed in SEEDS:
        torch.manual_seed(seed)
        model = base.flow.pilot.Endpoint(256)
        assert sum(base.flow.cost(model, 2 * base.WIDTH).values()) == STEP_FLOP
        pair_path = ARCHIVES[38] / "train" / f"{seed}-pair.json"
        pair = read(pair_path)
        assert pair["root_lock_sha256"] == base.sha(ARCHIVES[38] / "resume-lock.json")
        assert pair["same_steps_shapes_data_and_noise"]
        sources.append(pair_path)
        for arm in ARMS:
            key = f"{seed}-{arm}"
            path = ARCHIVES[38] / "train" / f"{key}.pt"
            digest = pair["cases"][arm]["checkpoint_sha256"]
            state = load_state(path, digest, seed, PREVIOUS)
            assert state["initial"] == base.flow.overlay(model)
            trace = read(path.with_suffix(".json"))["trace"]
            assert previous.same_trace(trace, state["trace"])
            assert previous.same_trace(trace[:previous.OLD_STEPS],
                                       read(ARCHIVES[36] / "train" / f"{key}.json")["trace"])
            sources.extend((path, path.with_suffix(".json")))
            state_shas[key] = digest
    budget = base.flow.CompleteBudget(TARGET)
    while budget.fits_closer(STEP_FLOP):
        budget.commit(STEP_FLOP)
    budget.check()
    assert budget.steps == STOP and budget.total == STOP * STEP_FLOP
    out.mkdir(parents=True, exist_ok=False)
    save(out / "lock.json", {"sources": {str(p): base.sha(p) for p in sources}, "state_shas": state_shas,
         "inputs": str(inputs), "identity": old_lock["identity"], "reference": old_lock["reference"],
         "labels": old_lock["labels"], "target": TARGET, "steps": STOP, "total": budget.total,
         "host_available_bytes": psutil.virtual_memory().available, "formal_data_read": False})
    print("preflight", STOP, budget.total, len(state_shas), "states; 80 exact MED round trips", flush=True)


def locked(out):
    lock = read(out / "lock.json")
    assert not lock["formal_data_read"] and lock["target"] == TARGET and lock["steps"] == STOP
    assert all(base.sha(Path(p)) == h for p, h in lock["sources"].items())
    return lock


def train(out, seed, arm):
    lock = locked(out)
    assert psutil.virtual_memory().available >= 4 * 2**30
    folder = out / "train"
    folder.mkdir(exist_ok=True)
    key = f"{seed}-{arm}"
    path = folder / f"{key}.pt"
    assert not path.exists() and not path.with_suffix(".json").exists()
    parent = lock["state_shas"][key]
    state = load_state(ARCHIVES[38] / "train" / f"{key}.pt", parent, seed, PREVIOUS)
    with np.load(lock["inputs"], allow_pickle=False) as packet:
        rows = packet[f"{arm}_fit"]
    capture = {}
    _, init, trace, total, seconds, _, _ = base.flow.train(rows, 256, 256, torch.device("cpu"), TARGET,
        seed=seed, resume=state, capture=capture, schedule=map(np.array, base.batches(seed, 80)),
        step_noise=lambda i: previous.noise_seed(seed, i))
    assert init == state["initial"] and total == lock["total"] and len(trace) == STOP
    assert previous.same_trace(trace[:PREVIOUS], state["trace"])
    assert torch.equal(capture["rng"], previous.verify_rng_and_batches(seed, trace))
    pending = path.with_suffix(".pending")
    torch.save(capture, pending)
    digest = base.sha(pending)
    load_state(pending, digest, seed, STOP)
    pending.replace(path)
    save(path.with_suffix(".json"), {"seed": seed, "arm": arm, "initial": init,
         "steps": STOP, "new_steps": STOP - PREVIOUS, "total": total, "increment": total - state["total"],
         "active_and_paid": STOP * 2 * base.WIDTH, "train_seconds": seconds, "parent_sha256": parent,
         "checkpoint_sha256": digest, "lock_sha256": base.sha(out / "lock.json"), "trace": trace})
    print(seed, arm, len(trace), total, round(seconds, 3), flush=True)


def summarize(feature_sets, ref, labels, seeds):
    rng = np.random.default_rng(base.CALIBRATION)
    gw = base.metric.frequencies(rng, np.zeros(12, dtype=np.uint8), 999)
    rw = base.metric.frequencies(rng, labels, 999)
    values = {}
    for level, matrix in feature_sets.items():
        for seed in seeds:
            for arm in ARMS:
                probe = base.metric.Decomposition(matrix[f"{seed}_{arm}"], ref, ref)
                deletions = base.metric.deletion(probe, len(labels), labels, unbiased=True)
                values[level, seed, arm] = np.concatenate((probe.evaluate(unbiased=True)[0, :1],
                    probe.evaluate(gw, rw, unbiased=True)[:, 0], *(v[:, 0] for v in deletions.values())))
    keys = list(deletions)
    sizes = [len(deletions[k]) for k in keys]

    def details(row):
        return {**base.summarize(row[0], row[1:1000]), "deletions": dict(zip(keys,
                (v.tolist() for v in np.split(row[1000:], np.cumsum(sizes)[:-1])), strict=True))}

    per_seed = {}
    aggregate = {}
    for seed in seeds:
        results = {}
        for level in feature_sets:
            a, b = (values[level, seed, arm] for arm in ARMS)
            results.update({f"{level}_raw": a, f"{level}_med": b, f"{level}_gap": b - a})
        for low, high in ((36, 38), (38, 40)):
            results[f"{high}_minus_{low}"] = results[f"{high}_gap"] - results[f"{low}_gap"]
        for key, value in results.items():
            aggregate.setdefault(key, []).append(value)
        per_seed[seed] = {k: details(v) for k, v in results.items()}
    mean = {key: details(np.mean(rows, axis=0)) for key, rows in aggregate.items()}
    retained = tuple(seeds) == SEEDS and all(row["40_gap"]["estimate"] < 0 and
        row["40_gap"]["conditional_95_basic"][1] < 0 for row in per_seed.values())
    direction = {}
    for key in ("38_minus_36", "40_minus_38"):
        signs = [row[key]["estimate"] for row in per_seed.values()]
        low, high = mean[key]["conditional_95_basic"]
        direction[key] = "narrowed" if tuple(seeds) == SEEDS and min(signs) > 0 and low > 0 else (
            "widened" if tuple(seeds) == SEEDS and max(signs) < 0 and high < 0 else "unresolved")
    return {"runs": per_seed, "means": mean, "retained": retained, "direction": direction}


def evaluate(out, seeds):
    lock = locked(out)
    samples = out / "samples"
    samples.mkdir(exist_ok=False)
    reports = {}
    tile, margin = 48, 145
    sheet = Image.new("RGB", (margin + 12 * tile, 36 + 6 * len(seeds) * tile), "white")
    draw = ImageDraw.Draw(sheet)
    draw.text((8, 8), "CIFAR-10 CPU | Joint RGB8 development identities", fill="black")
    for seed in seeds:
        trace = {}
        for arm in ARMS:
            key = f"{seed}-{arm}"
            path = out / "train" / f"{key}.pt"
            record = read(path.with_suffix(".json"))
            assert record["parent_sha256"] == lock["state_shas"][key]
            assert record["lock_sha256"] == base.sha(out / "lock.json")
            state = load_state(path, record["checkpoint_sha256"], seed, STOP)
            trace[arm] = state["trace"]
            assert previous.same_trace(trace[arm], record["trace"])
            model = base.flow.pilot.Endpoint(256)
            model.load_state_dict(state["model"], strict=True)
            reports[key] = base.generate(model.eval(), lock, out, seed, arm)
        for a, b in zip(trace["raw"], trace["med"], strict=True):
            assert all(a[k] == b[k] for k in previous.WORK_KEYS)
    all_valid = all(len(rows) == 12 and all(r["failure"] is None for r in rows) for rows in reports.values())
    report = {"lock_sha256": base.sha(out / "lock.json"), "samples": reports, "all_valid": all_valid,
              "formal_data_read": False, "seeds": seeds}
    if not all_valid:
        save(out / "report.json", report)
        return
    metric = base.metric
    assets = str(metric.cover.ASSET)
    model = metric.ViTForImageClassification.from_pretrained(assets, local_files_only=True).eval()
    processor = metric.ViTImageProcessor.from_pretrained(assets, local_files_only=True)
    with np.load(lock["inputs"], allow_pickle=False) as packet:
        ref = metric.cover.features(packet["reference"], model, processor)
    labels = np.asarray(lock["labels"])
    vectors = {36: {}, 38: {}, 40: {}}
    stripes = {}
    for level, folder in ARCHIVES.items():
        with np.load(folder / "features.npz", allow_pickle=False) as packet:
            np.testing.assert_array_equal(ref, packet["reference"])
            vectors[level] = {k: packet[k] for k in packet.files if k not in ("reference", "labels")}
    panels = ((s, level, arm) for s in seeds for level in vectors for arm in ARMS)
    for panel, (seed, level, arm) in enumerate(panels):
        key = f"{seed}-{arm}"
        path = (ARCHIVES.get(level, out) / "samples" / key).with_suffix(".npz")
        receipt = read(path.with_suffix(".json"))
        assert base.sha(path) == receipt["samples_sha256"]
        with np.load(path, allow_pickle=False) as packet:
            rgb = np.stack([packet[f"rgb_{i:02d}"] for i in range(12)])
            assert list(map(base.med.hash_array, rgb)) == [r["rgb_sha256"] for r in receipt["rows"]]
            for i, image in enumerate(rgb):
                np.testing.assert_array_equal(base.domains(image[None], arm)[0], packet[f"ids_{i:02d}"])
                thumb = Image.fromarray(image).resize((tile, tile), Image.Resampling.NEAREST)
                sheet.paste(thumb, (margin + i * tile, 36 + panel * tile))
        draw.text((8, 45 + panel * tile), f"{seed}  2^{level}  {arm.upper()}", fill="black")
        if level == 40:
            vectors[level][f"{seed}_{arm}"] = metric.cover.features(rgb, model, processor)
        px = rgb.astype(np.float64)
        stripes[f"{level}_{key}"] = {"adjacent_rows": np.abs(np.diff(px, axis=1)).mean((1, 2, 3)).tolist(),
            "adjacent_cols": np.abs(np.diff(px, axis=2)).mean((1, 2, 3)).tolist(),
            "row_means": np.abs(np.diff(px.mean(axis=2), axis=1)).mean((1, 2)).tolist(),
            "col_means": np.abs(np.diff(px.mean(axis=1), axis=1)).mean((1, 2)).tolist()}
    sheet.save(out / "paired-rgb8.png")
    np.savez_compressed(out / "features.npz", reference=ref, labels=labels, **vectors[40])
    result = summarize(vectors, ref, labels, seeds)
    for seed, row in result["runs"].items():
        old_row = read(ARCHIVES[38] / "report.json")["score"]["runs"][str(seed)]
        for level in ARCHIVES:
            np.testing.assert_allclose(row[f"{level}_gap"]["estimate"], old_row[str(level)]["med_minus_raw"]["estimate"],
                                       rtol=0, atol=1e-12)
    save(out / "report.json", {**report, "score": result, "stripes": stripes,
         "features_sha256": base.sha(out / "features.npz")})
    print(json.dumps({"retained": result["retained"], "direction": result["direction"],
          "means": {k: v["estimate"] for k, v in result["means"].items()}}), flush=True)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--phase", choices=("preflight", "train", "evaluate"), required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--seed", type=int, choices=SEEDS)
    cli.add_argument("--arm", choices=ARMS)
    args = cli.parse_args()
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    torch.set_num_threads(1)
    if args.phase == "preflight":
        preflight(args.out)
    elif args.phase == "train":
        if args.seed is None or args.arm is None:
            cli.error("train requires --seed and --arm")
        train(args.out, args.seed, args.arm)
    else:
        evaluate(args.out, SEEDS if args.seed is None else (args.seed,))
