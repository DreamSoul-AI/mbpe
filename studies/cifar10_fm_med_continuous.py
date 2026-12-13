"""Compare raw and signed MED inputs in the existing CPU continuous pixel flow."""

from argparse import ArgumentParser
from itertools import islice
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import psutil
import torch
from PIL import Image, ImageDraw

import cifar10_continuous_fm as continuous
import cifar10_fm_med_bytes as base


ROOT = Path("tmp/2026-12-08-cifar-med-cont-flow")
DISCRETE = base.ROOT / "run-r01"
TARGET, COST, STOP = 2**36, 68_124_672, 1009
ARMS, SEEDS = base.ARMS, base.SEEDS
read, save = base.med.baseline.read, base.med.save_json
CPU = torch.device("cpu")


def normalized(rows, arm):
    indices = rows if arm == "raw" else np.bitwise_xor(rows, np.uint8(128))
    return torch.from_numpy(indices).float() / 127.5 - 1


def quantized(values, arm):
    indices = continuous.to_byte(values).numpy()
    return indices if arm == "raw" else np.bitwise_xor(indices, np.uint8(128))


def pixels(row, arm):
    return base.med.restore(base.med.offset_inverse(row, 32, 32), arm)


def preflight(out):
    old = base.locked(DISCRETE)
    report = read(DISCRETE / "report.json")
    assert not report["formal_data_read"] and report["all_paired_rgb8"]
    assert base.sha(DISCRETE / "features.npz") == report["features_sha256"]
    packet_path = DISCRETE / "inputs.npz"
    with np.load(packet_path, allow_pickle=False) as packet:
        fit = np.stack([pixels(row, "raw") for row in packet["raw_fit"]])
        reference = packet["reference"]
        assert list(map(base.med.hash_array, fit)) == old["fit"]
        assert list(map(base.med.hash_array, reference)) == old["reference"]
        for arm in ARMS:
            rows = base.domains(np.concatenate((fit, reference)), arm)
            np.testing.assert_array_equal(rows[:80], packet[f"{arm}_fit"])
            np.testing.assert_array_equal(quantized(normalized(rows, arm), arm), rows)
            np.testing.assert_array_equal([pixels(row, arm) for row in rows], np.concatenate((fit, reference)))
            alphabet = np.arange(256, dtype=np.uint8)
            np.testing.assert_array_equal(quantized(normalized(alphabet, arm), arm), alphabet)
    np.testing.assert_array_equal(quantized(torch.tensor([-10., -1., 1., 10.]), "med"), [128, 128, 127, 127])
    for invalid in (torch.nan, torch.inf, -torch.inf):
        try:
            quantized(torch.tensor([invalid]), "med")
        except ValueError:
            pass
        else:
            raise AssertionError("The endpoint accepted a nonfinite value")
    first = torch.arange(8, dtype=torch.float64).reshape(2, 4) / 8
    second = -first
    torch.testing.assert_close(continuous.bridge(first, second, first.new_zeros(2))[0], first)
    torch.testing.assert_close(continuous.bridge(first, second, first.new_ones(2))[0], second)
    torch.testing.assert_close(continuous.euler(lambda x, t: second - first, first, 16), second, rtol=0, atol=0)
    model = continuous.Velocity()
    cost = continuous.flow.cost(model, 2 * 3072)
    cost["input"] -= cost["input"] // 3
    assert sum(cost.values()) == COST
    bill = continuous.CompleteBudget(TARGET)
    while bill.fits_closer(COST):
        bill.commit(COST)
    bill.check()
    assert bill.steps == STOP and bill.total == STOP * COST
    assets = base.metric.cover.ASSET
    gallery_path = base.metric.cover.GALLERY / "manifest.json"
    gallery = read(gallery_path)
    assert not gallery["formal_reference_or_output_read"] and gallery["ref_keys"] == old["reference"]
    assert all(base.sha(assets / p) == h for p, h in gallery["feature_assets"].items())
    sources = [Path(__file__), ROOT / "protocol.md", packet_path, gallery_path]
    sources.extend(Path(m.__file__) for m in (continuous, base, base.flow, base.med, base.metric))
    sources.extend(assets / p for p in gallery["feature_assets"])
    sources.extend(DISCRETE / f for f in ("protocol.json", "report.json", "features.npz", "training.json"))
    for seed in SEEDS:
        for arm in ARMS:
            stem = DISCRETE / "samples" / f"{seed}-{arm}"
            receipt = read(stem.with_suffix(".json"))
            assert receipt["attempted"] == receipt["successes"] == 12 and receipt["steps"] == 16
            assert all(all(r[k] == v for k, v in identity.items()) for r, identity in
                       zip(receipt["rows"], old["identity"], strict=True))
            assert base.sha(stem.with_suffix(".npz")) == receipt["samples_sha256"]
            sources.extend((stem.with_suffix(".json"), stem.with_suffix(".npz"),
                            DISCRETE / "train" / f"{seed}-{arm}.json"))
    out.mkdir(parents=True, exist_ok=False)
    save(out / "lock.json", {"sources": {str(p): base.sha(p) for p in sources}, "inputs": str(packet_path),
         "identity": old["identity"], "fit": old["fit"], "reference": old["reference"], "labels": old["labels"],
         "host_available_bytes": psutil.virtual_memory().available, "target": TARGET, "steps": STOP,
         "step_flop": cost, "total": bill.total, "formal_data_read": False})
    print("100 exact RGB8 round trips;", STOP, bill.total, "FLOP", flush=True)


def locked(out):
    lock = read(out / "lock.json")
    assert not lock["formal_data_read"] and lock["steps"] == STOP
    assert all(base.sha(Path(f)) == h for f, h in lock["sources"].items())
    return lock


def train(out, seed, arm):
    lock = locked(out)
    assert psutil.virtual_memory().available >= 4 * 2**30
    folder = out / "train"
    folder.mkdir(exist_ok=True)
    path = folder / f"{seed}-{arm}.pt"
    assert not path.exists()
    with np.load(lock["inputs"], allow_pickle=False) as packet:
        clean = normalized(packet[f"{arm}_fit"], arm)
    capture = {}
    # Rebind the original entry's fixed choices only for this isolated study process.
    with patch.object(continuous, "SEED", seed), patch.object(continuous.flow, "groups",
            lambda count: map(np.array, base.batches(seed, count))):
        _, trace, cost = continuous.train(clean, CPU, TARGET, capture=capture)
    assert cost["steps"] == STOP and cost["flop"] == lock["total"]
    for index, (row, batch) in enumerate(zip(trace, islice(base.batches(seed, 80), STOP), strict=True), 1):
        assert row["rows"] == batch and row["cumulative"] == COST * index
        assert row["shapes"][-1][1] == [2, 1, 3072]
        assert {key: sum(t.values()) for key, t in row["terms"].items()} == lock["step_flop"]
    old = read(DISCRETE / "train" / f"{seed}-{arm}.json")["trace"]
    assert len(old) == base.EXPECTED_STEPS
    assert all(a["rows"] == b["fit_indices"] for a, b in zip(trace[:len(old)], old, strict=True))
    rng = torch.Generator(device=CPU).manual_seed(seed + 1)
    for _ in trace:
        torch.rand(2, generator=rng)
        torch.randn((2, 3072), generator=rng)
    assert torch.equal(rng.get_state(), capture["rng"])
    torch.save(capture, path)
    save(path.with_suffix(".json"), {"seed": seed, "arm": arm, "trace": trace, **cost,
         "matched_discrete_prefix_batches": len(old), "checkpoint_sha256": base.sha(path),
         "lock_sha256": base.sha(out / "lock.json"), "rng_seed": seed + 1})
    print(seed, arm, cost["steps"], cost["flop"], round(cost["train_s"], 3), flush=True)


@torch.inference_mode()
def generate(model, identities, folder, seed, arm):
    rows, arrays = [], {}
    for i, identity in enumerate(identities):
        rng = torch.Generator(device=CPU).manual_seed(identity["flow_seed"])
        source = torch.randn((1, 3072), generator=rng)
        started = perf_counter()
        endpoint = continuous.euler(model, source, 16)
        step = {**identity, "index": i, "failed": None, "integration_s": perf_counter() - started}
        arrays[f"source_{i:02d}"] = source[0].numpy()
        arrays[f"endpoint_{i:02d}"] = endpoint[0].numpy()
        try:
            ids = quantized(endpoint[0], arm)
            image = pixels(ids, arm)
            np.testing.assert_array_equal(base.domains(image[None], arm)[0], ids)
            arrays[f"ids_{i:02d}"] = ids
            arrays[f"rgb_{i:02d}"] = image
            step.update(rgb_sha256=base.med.hash_array(image),
                mean_abs=float(endpoint.abs().mean()), max_abs=float(endpoint.abs().max()),
                clipped=int(((endpoint < -1) | (endpoint > 1)).sum()))
        except (AssertionError, ValueError) as exc:
            step["failed"] = str(exc) or type(exc).__name__
        rows.append(step)
    path = folder / f"{seed}-{arm}.npz"
    np.savez_compressed(path, **arrays)
    save(path.with_suffix(".json"), {"rows": rows, "steps": 16, "sha256": base.sha(path),
         "attempted": len(rows), "successes": sum(r["failed"] is None for r in rows)})
    return rows


def geometry(images):
    x = images.astype(np.float64)
    return {"adjacent_rows": np.abs(np.diff(x, axis=1)).mean((1, 2, 3)).tolist(),
            "adjacent_cols": np.abs(np.diff(x, axis=2)).mean((1, 2, 3)).tolist(),
            "row_means": np.abs(np.diff(x.mean(axis=2), axis=1)).mean((1, 2)).tolist(),
            "col_means": np.abs(np.diff(x.mean(axis=1), axis=1)).mean((1, 2)).tolist()}


def compare(tables, ref, labels):
    rng = np.random.default_rng(base.CALIBRATION)
    gw = base.metric.frequencies(rng, np.zeros(12, dtype=np.uint8), 999)
    rw = base.metric.frequencies(rng, labels, 999)
    combined, runs = {}, {}
    for seed in SEEDS:
        values = {}
        for name, table in tables.items():
            for arm in ARMS:
                probe = base.metric.Decomposition(table[f"{seed}_{arm}"], ref, ref)
                deleted = base.metric.deletion(probe, len(labels), labels, unbiased=True)
                values[f"{name}_{arm}"] = np.concatenate((probe.evaluate(unbiased=True)[0, :1],
                    probe.evaluate(gw, rw, unbiased=True)[:, 0], *(a[:, 0] for a in deleted.values())))
            values[f"{name}_gap"] = values[f"{name}_med"] - values[f"{name}_raw"]
        values["interaction"] = values["continuous_gap"] - values["discrete_gap"]
        for key, value in values.items():
            combined.setdefault(key, []).append(value)
        runs[seed] = values

    def summaries(row):
        edges = np.cumsum([len(x) for x in deleted.values()])[:-1]
        return {key: {**base.summarize(v[0], v[1:1000]), "deletion": dict(zip(deleted,
            (a.tolist() for a in np.split(v[1000:], edges)), strict=True))} for key, v in row.items()}

    per_seed = {seed: summaries(row) for seed, row in runs.items()}
    mean = summaries({key: np.mean(rows, axis=0) for key, rows in combined.items()})
    gaps = [v["continuous_gap"]["conditional_95_basic"] for v in per_seed.values()]
    direction = "improves" if max(hi for _, hi in gaps) < 0 else (
        "worsens" if min(lo for lo, _ in gaps) > 0 else "unresolved")
    interactions = [v["interaction"]["estimate"] for v in per_seed.values()]
    low, high = mean["interaction"]["conditional_95_basic"]
    interaction_direction = "continuous_less_favorable" if low > 0 and min(interactions) > 0 else (
        "continuous_more_favorable" if high < 0 and max(interactions) < 0 else "unresolved")
    return {"runs": per_seed, "means": mean, "continuous_direction": direction,
            "interaction_direction": interaction_direction}


def evaluate(out):
    lock = locked(out)
    samples = out / "samples"
    samples.mkdir(exist_ok=False)
    records, traces = {}, {}
    for seed in SEEDS:
        for arm in ARMS:
            key = f"{seed}-{arm}"
            path = out / "train" / f"{key}.pt"
            info = read(path.with_suffix(".json"))
            assert info["lock_sha256"] == base.sha(out / "lock.json")
            assert info["checkpoint_sha256"] == base.sha(path)
            state = torch.load(path, map_location=CPU, weights_only=True)
            assert state["steps"] == STOP and state["total"] == lock["total"]
            model = continuous.Velocity()
            model.load_state_dict(state["model"], strict=True)
            records[key] = generate(model.eval(), lock["identity"], samples, seed, arm)
            traces[arm] = info["trace"], state["rng"]
        assert torch.equal(traces["raw"][1], traces["med"][1])
        assert all(all(a[k] == b[k] for k in ("rows", "shapes", "terms", "cumulative"))
                   for a, b in zip(traces["raw"][0], traces["med"][0], strict=True))
    result = {"samples": records, "lock_sha256": base.sha(out / "lock.json"), "formal_data_read": False,
              "all_valid": all(len(v) == 12 and all(x["failed"] is None for x in v) for v in records.values())}
    if not result["all_valid"]:
        save(out / "report.json", result)
        return
    metric = base.metric
    net = metric.ViTForImageClassification.from_pretrained(str(metric.cover.ASSET), local_files_only=True).eval()
    processor = metric.ViTImageProcessor.from_pretrained(str(metric.cover.ASSET), local_files_only=True)
    with np.load(lock["inputs"], allow_pickle=False) as packet:
        reference = packet["reference"]
    ref = metric.cover.features(reference, net, processor)
    with np.load(DISCRETE / "features.npz", allow_pickle=False) as packet:
        np.testing.assert_array_equal(ref, packet["reference"])
        disc = {k: packet[k] for k in packet.files if k not in ("labels", "reference")}
    vectors, stripes = {}, {"reference": geometry(reference)}
    pane, margin = 48, 175
    sheet = Image.new("RGB", (margin + 12 * pane, 32 + 8 * pane), "white")
    draw = ImageDraw.Draw(sheet)
    draw.text((8, 8), "CIFAR-10 | Paired RGB8 | CPU 2^36", fill="black")
    panel = 0
    for seed in SEEDS:
        for name, folder in (("discrete", DISCRETE / "samples"), ("continuous", samples)):
            for arm in ARMS:
                key = f"{seed}-{arm}"
                with np.load(folder / f"{key}.npz", allow_pickle=False) as packet:
                    images = np.stack([packet[f"rgb_{i:02d}"] for i in range(12)])
                    for i, rgb in enumerate(images):
                        np.testing.assert_array_equal(base.domains(rgb[None], arm)[0], packet[f"ids_{i:02d}"])
                        sheet.paste(Image.fromarray(rgb).resize((pane, pane), Image.Resampling.NEAREST),
                                    (margin + pane * i, 32 + pane * panel))
                    if name == "continuous" and arm == "raw":
                        raw_source = np.stack([packet[f"source_{i:02d}"] for i in range(12)])
                    if name == "continuous" and arm == "med":
                        np.testing.assert_array_equal(raw_source, [packet[f"source_{i:02d}"] for i in range(12)])
                draw.text((8, 41 + pane * panel), f"{seed} {name} {arm}", fill="black")
                panel += 1
                stripes[f"{name}_{seed}_{arm}"] = geometry(images)
                if name == "continuous":
                    vectors[f"{seed}_{arm}"] = metric.cover.features(images, net, processor)
    sheet.save(out / "paired-rgb8.png")
    score = compare({"discrete": disc, "continuous": vectors}, ref, np.asarray(lock["labels"]))
    old = read(DISCRETE / "report.json")["score"]
    for seed, row in score["runs"].items():
        np.testing.assert_allclose(row["discrete_gap"]["estimate"], old["runs"][str(seed)]["med_minus_raw"]["estimate"],
                                   rtol=0, atol=1e-12)
    np.savez_compressed(out / "features.npz", reference=ref, labels=np.asarray(lock["labels"]), **vectors)
    save(out / "report.json", {**result, "geometry": stripes, "score": score,
         "features_sha256": base.sha(out / "features.npz")})
    print(score["continuous_direction"], {k: round(v["estimate"], 6) for k, v in score["means"].items()}, flush=True)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--out", required=True, type=Path)
    cli.add_argument("--phase", required=True, choices=("preflight", "train", "evaluate"))
    cli.add_argument("--seed", type=int, choices=SEEDS)
    cli.add_argument("--arm", choices=ARMS)
    config = cli.parse_args()
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    torch.set_num_threads(1)
    if config.phase == "preflight":
        preflight(config.out)
    elif config.phase == "train":
        if config.seed is None or config.arm is None:
            cli.error("train requires --seed and --arm")
        train(config.out, config.seed, config.arm)
    else:
        evaluate(config.out)
