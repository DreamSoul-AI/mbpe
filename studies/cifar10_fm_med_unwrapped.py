"""Run the fixed full signed MED residual control in continuous pixel flow."""

from argparse import ArgumentParser
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import psutil
import torch
from PIL import Image, ImageDraw

import cifar10_fm_med_continuous as prior


ROOT = Path("tmp/2026-12-08-cifar-med-cont-unwrapped")
CONTROL = prior.ROOT / "run-r01"
base, flow, med = prior.base, prior.continuous, prior.base.med
read, save, sha = prior.read, prior.save, prior.base.sha
SEEDS, STOP, COST, TARGET = prior.SEEDS, prior.STOP, prior.COST, prior.TARGET
CPU = torch.device("cpu")


def encode(image):
    r, g, b = image.transpose(2, 0, 1)
    basis = np.stack((g, r - g, b - g), axis=-1).astype(np.int16)
    d = basis.copy()
    d[0, 1:] -= basis[0, :-1]
    d[1:, 1:] -= med.med(basis[1:, :-1], basis[:-1, 1:], basis[:-1, :-1])
    return d


def decode(d, strict):
    if d.shape != (32, 32, 3) or not np.issubdtype(d.dtype, np.signedinteger):
        raise ValueError("Invalid MED residual shape or type")
    if np.any((d < -255) | (d > 255)):
        raise ValueError("Residual outside the signed alphabet")
    grid = np.empty_like(d, dtype=np.int16)
    low = np.zeros(3, dtype=np.int64)
    high = np.zeros(3, dtype=np.int64)

    def checked(value):
        low[:] += np.count_nonzero(value < 0, axis=0)
        high[:] += np.count_nonzero(value > 255, axis=0)
        if strict and (np.any(low) or np.any(high)):
            raise ValueError("Reconstructed color coordinate outside RGB8 basis")
        return value.clip(0, 255)

    grid[:, 0] = checked(d[:, 0])
    for x in range(1, 32):
        grid[0, x] = checked((grid[0, x - 1] + d[0, x])[None])[0]
    for diag in range(2, 63):
        y = np.arange(max(1, diag - 31), min(diag - 1, 31) + 1)
        x = diag - y
        pred = med.med(grid[y, x - 1], grid[y - 1, x], grid[y - 1, x - 1])
        grid[y, x] = checked(pred + d[y, x])
    g, r, b = grid.astype(np.uint8).transpose(2, 0, 1)
    return np.stack((g + r, g, g + b), axis=-1), low.tolist(), high.tolist()


def quantize(values):
    if not torch.isfinite(values).all():
        raise ValueError("Nonfinite continuous endpoint")
    return (values.clamp(-1, 1) * 255).round().to(torch.int16).numpy()


def distribution(rows):
    full = rows.astype(np.float64)
    mod = ((rows.astype(np.int16) + 128) % 256) - 128
    alias = (rows < -128) | (rows > 127)
    return {"positions": rows.size, "min": int(rows.min()), "max": int(rows.max()),
            "aliases": int(alias.sum()), "alias_per_grid_channel": alias.sum(axis=(0, 1, 2)).tolist(),
            "per_image_aliases": alias.reshape(len(rows), -1).sum(1).tolist(),
            "mean_abs_scaled": float(np.abs(full / 255).mean()),
            "mean_abs_scaled_mod": float(np.abs((mod + .5) / 127.5).mean())}


def faults(images):
    checks = []
    for i, image in enumerate(images):
        full = encode(image)
        mod = med.residual(image, "med")
        for y, x in base.FAULTS:
            delta = -1 if full[y, x, 0] == 255 or image[y, x, 1] == 255 else 1
            damaged, wrapped, raw = full.copy(), mod.copy(), image.copy()
            damaged[y, x, 0] += delta
            wrapped[y, x, 0] = (int(wrapped[y, x, 0]) + delta) % 256
            raw[y, x, 1] = int(raw[y, x, 1]) + delta
            rebuilt, low, high = decode(damaged, strict=False)
            arms = {"raw": raw, "med": med.restore(wrapped, "med"), "unwrapped": rebuilt}
            traces = {}
            for arm, rgb in arms.items():
                diff = np.any(rgb != image, axis=2)
                distance = np.abs(np.argwhere(diff) - [y, x]).sum(axis=1)
                assert not diff[:y].any() and not diff[y, :x].any()
                traces[arm] = {"changed_pixels": int(diff.sum()),
                               "max_l1": int(distance.max()) if distance.size else 0}
            checks.append({"index": i, "coordinate": [y, x], "delta": delta, "arms": traces,
                           "low": low, "high": high})
    return checks


def preflight(out):
    previous = prior.locked(CONTROL)
    report = read(CONTROL / "report.json")
    assert report["all_valid"] and not report["formal_data_read"]
    assert report["lock_sha256"] == sha(CONTROL / "lock.json")
    assert report["features_sha256"] == sha(CONTROL / "features.npz")
    old_audit = prior.ROOT / "audit" / "independent-scoring-r01.json"
    assert sha(CONTROL / "report.json") in read(old_audit).values()
    codepoints = torch.arange(-255, 256, dtype=torch.float32)
    np.testing.assert_array_equal(quantize(codepoints / 255), codepoints.numpy())
    np.testing.assert_array_equal(quantize(torch.tensor([-10., 10.])), [-255, 255])
    with np.testing.assert_raises(ValueError):
        quantize(torch.tensor([float("nan"), float("inf")]))
    illegal = np.zeros((32, 32, 3), dtype=np.int16)
    illegal[0, 0, 0] = -1
    with np.testing.assert_raises(ValueError):
        decode(illegal, strict=True)
    _, low, high = decode(illegal, strict=False)
    assert low == [1, 0, 0] and high == [0, 0, 0]
    sources = [Path(__file__), ROOT / "protocol.md", CONTROL / "lock.json", CONTROL / "features.npz",
               CONTROL / "report.json", old_audit]
    for seed in SEEDS:
        for arm in prior.ARMS:
            stem = CONTROL / "samples" / f"{seed}-{arm}"
            receipt = read(stem.with_suffix(".json"))
            assert receipt["steps"] == 16 and receipt["attempted"] == receipt["successes"] == 12
            assert receipt["sha256"] == sha(stem.with_suffix(".npz"))
            assert all(all(row[k] == v for k, v in identity.items()) for row, identity in
                       zip(receipt["rows"], previous["identity"], strict=True))
            train = CONTROL / "train" / f"{seed}-{arm}"
            assert read(train.with_suffix(".json"))["checkpoint_sha256"] == sha(train.with_suffix(".pt"))
            sources.extend((stem.with_suffix(".json"), stem.with_suffix(".npz"),
                            train.with_suffix(".json"), train.with_suffix(".pt")))
    out.mkdir(parents=True, exist_ok=False)
    with np.load(previous["inputs"], allow_pickle=False) as packet:
        fit = np.stack([prior.pixels(row, "raw") for row in packet["raw_fit"]])
        ref = packet["reference"]
        assert list(map(med.hash_array, fit)) == previous["fit"]
        assert list(map(med.hash_array, ref)) == previous["reference"]
        encoded = {role: np.stack([encode(img) for img in array]) for role, array in (("fit", fit), ("ref", ref))}
        for rows, images in ((encoded["fit"], fit), (encoded["ref"], ref)):
            for d, original in zip(rows, images, strict=True):
                np.testing.assert_array_equal(quantize(torch.from_numpy(d).float() / 255), d)
                restored, low, high = decode(d, strict=True)
                assert not any(low + high)
                np.testing.assert_array_equal(original, restored)
                np.testing.assert_array_equal((d & 255).astype(np.uint8), med.residual(original, "med"))
        signed = out / "signed.npz"
        np.savez_compressed(signed, fit=np.stack([med.scan(d) for d in encoded["fit"]]))
        diag = out / "mechanism.json"
        save(diag, {"distribution": {role: distribution(rows) for role, rows in encoded.items()},
                    "faults": faults(ref), "strict_round_trips": len(fit) + len(ref)})
    save(out / "lock.json", {"sources": {str(p): sha(p) for p in (*sources, signed, diag)},
         "fit": previous["fit"], "reference": previous["reference"], "labels": previous["labels"],
         "identity": previous["identity"], "steps": STOP, "total": STOP * COST,
         "host_available_bytes": psutil.virtual_memory().available, "formal_data_read": False})
    print("100 strict RGB8 round trips; 511 signed symbols; 80 matched fault locations", flush=True)


def locked(out):
    lock = read(out / "lock.json")
    assert all(sha(Path(p)) == h for p, h in lock["sources"].items())
    prior.locked(CONTROL)
    return lock


def train(out, seed):
    lock = locked(out)
    assert psutil.virtual_memory().available >= 4 * 2**30
    folder = out / "train"
    folder.mkdir(exist_ok=True)
    saved = folder / f"{seed}-unwrapped.pt"
    assert not saved.exists()
    with np.load(out / "signed.npz", allow_pickle=False) as packet:
        clean = torch.from_numpy(packet["fit"]).float() / 255
    capture = {}
    with patch.object(flow, "SEED", seed), patch.object(flow.flow, "groups",
            lambda count: map(np.array, base.batches(seed, count))):
        _, trace, info = flow.train(clean, CPU, TARGET, capture=capture)
    assert info["steps"] == lock["steps"] and info["flop"] == lock["total"]
    serial_trace = json.loads(json.dumps(trace))
    for arm in prior.ARMS:
        ref = CONTROL / "train" / f"{seed}-{arm}.pt"
        old = torch.load(ref, map_location=CPU, weights_only=True)
        old_trace = read(ref.with_suffix(".json"))["trace"]
        assert old["steps"] == STOP and old["total"] == capture["total"]
        assert torch.equal(old["rng"], capture["rng"])
        assert all(all(a[k] == b[k] for k in ("rows", "shapes", "terms", "cumulative"))
                   for a, b in zip(serial_trace, old_trace, strict=True))
    torch.save(capture, saved)
    save(saved.with_suffix(".json"), {**info, "seed": seed, "trace": trace, "sha256": sha(saved),
                                     "lock_sha256": sha(out / "lock.json")})
    print(seed, info["steps"], info["flop"], info["train_s"], flush=True)


@torch.inference_mode()
def sample(model, lock, folder, seed):
    records, arrays = [], {}
    controls = CONTROL / "samples" / f"{seed}-raw.npz"
    with np.load(controls, allow_pickle=False) as previous:
        for i, identity in enumerate(lock["identity"]):
            tag = f"{i:02d}"
            rng = torch.Generator(device=CPU).manual_seed(identity["flow_seed"])
            source = torch.randn((1, 3072), generator=rng)
            np.testing.assert_array_equal(source[0].numpy(), previous[f"source_{tag}"])
            started = perf_counter()
            endpoint = flow.euler(model, source, 16)[0]
            row = {**identity, "index": i, "failure": None, "integration_s": perf_counter() - started}
            arrays[f"source_{tag}"], arrays[f"endpoint_{tag}"] = source[0].numpy(), endpoint.numpy()
            try:
                ids = quantize(endpoint)
                d = med.offset_inverse(ids, 32, 32)
                rgb, low, high = decode(d, strict=False)
                clipped = sum(low + high)
                assert np.count_nonzero(encode(rgb) != d) == clipped
                modulo = med.restore((d & 255).astype(np.uint8), "med")
                arrays[f"ids_{tag}"] = ids
                arrays[f"rgb_{tag}"] = rgb
                arrays[f"modulo_{tag}"] = modulo
                row.update(rgb_sha256=med.hash_array(rgb), quant_low=int((endpoint < -1).sum()),
                           quant_high=int((endpoint > 1).sum()), pred_low=low, pred_high=high,
                           strict_legal=clipped == 0, decoded_difference_pixels=int(np.any(rgb != modulo, axis=2).sum()),
                           abs_endpoint=float(endpoint.abs().mean()), max_endpoint=float(endpoint.abs().max()))
            except (AssertionError, ValueError) as exc:
                row["failure"] = str(exc) or type(exc).__name__
            records.append(row)
    file = folder / f"{seed}-unwrapped.npz"
    np.savez_compressed(file, **arrays)
    save(file.with_suffix(".json"), {"rows": records, "steps": 16, "sha256": sha(file),
         "attempted": len(records), "successes": sum(r["failure"] is None for r in records)})
    return records


def scores(tables, reference, labels):
    names = ("raw", "med", "unwrapped", "modulo_readout")
    rng = np.random.default_rng(base.CALIBRATION)
    gw = base.metric.frequencies(rng, np.zeros(12, dtype=np.uint8), 999)
    rw = base.metric.frequencies(rng, labels, 999)
    runs, pool = {}, {}
    for seed in SEEDS:
        vals = {}
        for arm in names:
            probe = base.metric.Decomposition(tables[f"{seed}_{arm}"], reference, reference)
            deleted = base.metric.deletion(probe, len(labels), labels, unbiased=True)
            vals[arm] = np.concatenate((probe.evaluate(unbiased=True)[0, :1],
                probe.evaluate(gw, rw, unbiased=True)[:, 0], *(row[:, 0] for row in deleted.values())))
        for left, right in (("med", "raw"), ("unwrapped", "med"), ("unwrapped", "raw"), ("unwrapped", "modulo_readout")):
            vals[f"{left}_minus_{right}"] = vals[left] - vals[right]
        for key, row in vals.items():
            pool.setdefault(key, []).append(row)
        runs[seed] = vals

    def summarize(data):
        edges = np.cumsum([len(row) for row in deleted.values()])[:-1]
        return {key: {**base.summarize(row[0], row[1:1000]), "deletions": dict(zip(deleted,
            (v.tolist() for v in np.split(row[1000:], edges)), strict=True))} for key, row in data.items()}

    runs = {key: summarize(values) for key, values in runs.items()}
    mean = summarize({key: np.mean(rows, axis=0) for key, rows in pool.items()})
    intervals = [row["unwrapped_minus_med"]["conditional_95_basic"] for row in runs.values()]
    return {"runs": runs, "means": mean, "both_improved": max(hi for _, hi in intervals) < 0}


def evaluate(out):
    lock = locked(out)
    samples = out / "samples"
    samples.mkdir()
    runs = {}
    for seed in SEEDS:
        saved = out / "train" / f"{seed}-unwrapped.pt"
        meta = read(saved.with_suffix(".json"))
        assert meta["lock_sha256"] == sha(out / "lock.json") and meta["sha256"] == sha(saved)
        weights = torch.load(saved, map_location=CPU, weights_only=True)
        assert weights["total"] == lock["total"] and weights["steps"] == STOP
        model = flow.Velocity()
        model.load_state_dict(weights["model"], strict=True)
        runs[seed] = sample(model.eval(), lock, samples, seed)
    valid = all(len(rows) == 12 and all(row["failure"] is None for row in rows) for rows in runs.values())
    report = {"samples": runs, "all_valid": valid, "formal_data_read": False,
              "lock_sha256": sha(out / "lock.json")}
    if not valid:
        save(out / "report.json", report)
        return
    cover = base.metric.cover
    model = base.metric.ViTForImageClassification.from_pretrained(str(cover.ASSET), local_files_only=True).eval()
    proc = base.metric.ViTImageProcessor.from_pretrained(str(cover.ASSET), local_files_only=True)
    with np.load(CONTROL / "features.npz", allow_pickle=False) as packet:
        tables = {key: packet[key] for key in packet.files if key not in ("labels", "reference")}
        ref, labels = packet["reference"], packet["labels"]
    tile, margin = 48, 158
    sheet = Image.new("RGB", (margin + 12 * tile, 32 + 8 * tile), "white")
    draw = ImageDraw.Draw(sheet)
    draw.text((8, 8), "CPU 2^36 | 12 paired RGB8 samples", fill="black")
    geometry = {}
    for j, seed in enumerate(SEEDS):
        for i, arm in enumerate((*prior.ARMS, "unwrapped", "modulo_readout")):
            folder = CONTROL / "samples" if arm in prior.ARMS else samples
            stem = folder / f"{seed}-{arm if i < 2 else 'unwrapped'}.npz"
            field = "modulo" if arm == "modulo_readout" else "rgb"
            with np.load(stem, allow_pickle=False) as packet:
                images = np.stack([packet[f"{field}_{k:02d}"] for k in range(12)])
            key = f"{seed}_{arm}"
            geometry[key] = prior.geometry(images)
            if i >= 2:
                tables[key] = cover.features(images, model, proc)
            offset = 32 + (4 * j + i) * tile
            draw.text((8, offset + 9), f"{seed} {arm}", fill="black")
            for k, image in enumerate(images):
                thumb = Image.fromarray(image).resize((tile, tile), Image.Resampling.NEAREST)
                sheet.paste(thumb, (margin + k * tile, offset))
    score = scores(tables, ref, labels)
    old = read(CONTROL / "report.json")["score"]
    for seed, row in score["runs"].items():
        np.testing.assert_allclose(row["med_minus_raw"]["estimate"],
                                   old["runs"][str(seed)]["continuous_gap"]["estimate"], rtol=0, atol=1e-12)
    sheet.save(out / "paired-rgb8.png")
    np.savez_compressed(out / "features.npz", reference=ref, labels=labels, **tables)
    save(out / "report.json", {**report, "score": score, "geometry": geometry,
                              "features_sha256": sha(out / "features.npz")})
    print(score["both_improved"], {k: round(v["estimate"], 6) for k, v in score["means"].items()}, flush=True)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--phase", choices=("preflight", "train", "evaluate"), required=True)
    cli.add_argument("--seed", type=int, choices=SEEDS)
    config = cli.parse_args()
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    torch.set_num_threads(1)
    if config.phase == "preflight":
        preflight(config.out)
    elif config.phase == "train":
        if config.seed is None:
            cli.error("train requires --seed")
        train(config.out, config.seed)
    else:
        evaluate(config.out)
