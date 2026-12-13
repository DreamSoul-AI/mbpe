"""Test final length-sampler sensitivity on the frozen two-budget BPE-80 comparison."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from shutil import copyfile
from time import perf_counter

import numpy as np
import psutil
import torch

import cifar10_bpe80_rank5_tail as tail
import cifar10_fm_endpoint_conditional as conditional
import cifar10_fm_mmd_terms as stats
from cifar10_discrete_fm_smoke import ASSET, ViTForImageClassification, ViTImageProcessor, features
from cifar10_fm_blind_decision import frequencies, kernel
from cifar10_fm_cost_ledger import FROZEN, read, sha
from cifar10_fm_endpoint24 import StatesCapture, vocab_and_lengths
from cifar10_fm_length_template import PLAN, save
from cifar10_fm_sample_shards import generate, pilot


SECTION = "### 完整 BPE-80 两档开发画质的末步协议"
OLD = Path("tmp/2026-12-04-cifar-dev-budget/run")
NEAR = stats.NEAR.parent
SEEDS = stats.SEEDS
KEYS = ("identity", "flow_seed", "constraint_seed", "bpe_length", "training_seed")
ALL_LABELS = ("raw38", "native38", "exact38", "raw40", "native40", "exact40")


def array_sha(array):
    return sha256(array.tobytes()).hexdigest()


def gen_rows(path, cell):
    receipt = read(path / f"gen-{cell}.json")
    assert receipt["manifest_sha256"] == sha(path / "manifest.json")
    return receipt["rows"]


def inputs():
    budget, previous, original, reference, identities, draws = stats.load_budget()
    old_report = read(OLD / "report.json")
    assert not old_report["reference_or_formal_outputs_loaded"]
    assert old_report["manifest_sha256"] == sha(OLD / "manifest.json") == budget["parents"][str(OLD / "manifest.json")]
    assert sha(OLD / "report.json") == budget["parents"][str(OLD / "report.json")]
    near, prior = (read(NEAR / name) for name in ("manifest.json", "report.json"))
    low = read(stats.LOW_BUDGET / "manifest.json")
    low_report = read(stats.LOW_BUDGET / "report.json")
    assert prior["manifest_sha256"] == sha(NEAR / "manifest.json")
    assert prior["distance_sha256"] == sha(stats.NEAR) == low["files"][str(stats.NEAR)]
    assert low_report["manifest_sha256"] == sha(stats.LOW_BUDGET / "manifest.json")
    assert not any((near["formal_reference_loaded"], near["formal_outputs_loaded"], low["formal_reference_or_output_read"],
                    low_report["formal_reference_or_output_read"]))
    assert low["reference"] == budget["reference"] and budget["reference"]["hashes"] == near["diagnostic"]
    assert near["feature_assets"] == budget["feature_assets"]
    for name, digest in budget["feature_assets"].items():
        assert sha(ASSET / name) == digest
    words, _, vocab, lengths = vocab_and_lengths()
    assert vocab == budget["vocab_sha256"] == near["vocab_sha256"] and lengths == budget["length_sha256"]
    with np.load(stats.NEAR, allow_pickle=False) as archive:
        np.testing.assert_array_equal(reference, archive["dev_feat"])
        np.testing.assert_array_equal(archive["paired_indices"], [x["indices"] for x in low["pairs"]])
        archive_features = archive["gen_feat"]
    low_panels = {}
    cases = {}
    slots = {(x["seed"], x["arm"]): x for x in near["checkpoints"]}
    for seed in SEEDS:
        low_pairs = [row for row in low["pairs"] if row["seed"] == seed]
        raw, bpe = [[prior["images"][row["indices"][j]] for row in low_pairs] for j in (0, 1)]
        low_panels[seed] = archive_features[np.array([row["indices"] for row in low_pairs])].transpose(1, 0, 2)
        for j, row in enumerate(low_pairs):
            assert [raw[j]["identity"], bpe[j]["identity"]] == [row["identity"]]*2
            assert [raw[j]["checkpoint_sha256"], bpe[j]["checkpoint_sha256"]] == row["checkpoints"]
            assert [raw[j]["rgb_sha256"], bpe[j]["rgb_sha256"]] == row["rgb_sha256"]
        if seed == SEEDS[0]:
            np.testing.assert_array_equal(low_panels[seed], original[:2, :12])
            raw += gen_rows(stats.BUDGET, "raw38")
            bpe += gen_rows(stats.BUDGET, "bpe80-38")
            assert slots[seed, "bpe80"]["sha256"] == budget["slots"]["bpe80-38"]["sha256"]
            raw40 = gen_rows(OLD, "raw40") + gen_rows(stats.BUDGET, "raw40")
            bpe40 = gen_rows(OLD, "bpe80-40") + gen_rows(stats.BUDGET, "bpe80-40")
            cases["291203_40"] = (raw40, bpe40, budget["slots"]["bpe80-40"], original[3])
        cases[f"{seed}_38"] = (raw, bpe, slots[seed, "bpe80"], original[1] if seed == SEEDS[0] else low_panels[seed][1])
    for cell, (raw, bpe, slot, known) in cases.items():
        seed, power = map(int, cell.split("_"))
        assert len(raw) == len(bpe) == len(known) == (24 if seed == SEEDS[0] else 12)
        assert len({row["identity"] for row in bpe}) == len(bpe)
        for a, b in zip(raw, bpe, strict=True):
            assert all(a[k] == b[k] for k in KEYS)
            assert a["failure"] is b["failure"] is None and b["checkpoint_sha256"] == slot["sha256"]
            assert a["steps"] == b["steps"] == 16 and a["tensor_batch"] == b["tensor_batch"] == 1
        if seed == SEEDS[0]:
            assert [r["identity"] for r in bpe] == identities
            raw_slot = budget["slots"][f"raw{power}"]
            assert {r["checkpoint_sha256"] for r in raw} == {raw_slot["sha256"]}
        else:
            assert {r["checkpoint_sha256"] for r in raw} == {slots[seed, "raw"]["sha256"]}
    return budget, cases, original, reference, low_panels, draws, words, previous, low_report


def load_model(slot, seed, power, vocab):
    path = Path(slot["path"])
    assert sha(path) == slot["sha256"] and sha(path.parent / "protocol.json") == slot["protocol_sha256"]
    packet = torch.load(path, map_location="cpu", weights_only=True)
    bind = packet["binding"]
    assert packet["power"] == power and bind["training_seed"] == seed and bind["arm"] == "bpe80"
    assert bind["vocabulary_sha256"] == vocab and bind["frozen_protocol_sha256"] == sha(FROZEN)
    assert bind["fit_sha256"] == read(FROZEN)["roles"]["fit"]
    model = pilot.Endpoint(bind["classes"]).eval()
    model.load_state_dict(packet["state"]["model"], strict=True)
    return model


def source(row):
    path = Path(row["path"])
    assert sha(path) == row["sha256"]
    return np.load(path, allow_pickle=False)


def read_raw(row, words):
    with source(row) as a:
        ids, rgb = a["ids"], a["rgb"]
        assert len(ids) == pilot.SIZE and array_sha(rgb) == row["rgb_sha256"]
        np.testing.assert_array_equal(a["free"], ids)
        np.testing.assert_array_equal(conditional.decode(words[:256], ids), rgb)
        return tail.tail(words[:256], ids)


def replay(model, words, widths, reach, row):
    with source(row) as a:
        native, raw = a["ids"], a["rgb"]
        assert array_sha(raw[0, 0] if native.ndim == 3 else raw) == row["rgb_sha256"]
        if native.ndim == 3:
            meta = json.loads(a["meta"].item())
            logits, preterminal = a["logits"], a["before_end"]
            for field, value in (("logits", logits), ("before_end", preterminal), ("ids", native), ("rgb", raw)):
                assert array_sha(value) == meta["array_sha256"][field]
            bound = meta["identity"]
            assert bound["id"] == row["identity"] and meta["checkpoint_sha256"] == row["checkpoint_sha256"]
            assert bound["flow_seed"] == row["flow_seed"] and bound["bpe_length"] == row["bpe_length"]
            assert bound["endpoint_seeds"][0] == row["constraint_seed"]
            assert meta["free_bytes"] == row["free_bytes"]
            new = pilot.feasible_sample(logits, widths, reach, row["constraint_seed"])
            np.testing.assert_array_equal(new, native[0, 0])
            return logits, preterminal, new, raw[0, 0], native[1, 0], True
        captured = StatesCapture(model)
        status, ids, free, rgb = generate(captured, words, reach, [row])[0]
        assert status["failure"] is None and captured.calls == 16 and status["free_bytes"] == row["free_bytes"]
        for name, current in (("free", free), ("ids", ids), ("rgb", rgb)):
            np.testing.assert_array_equal(a[name], current)
        return captured.last, captured.before_end, ids, rgb, None, False


def sample(model, words, widths, reach, row, path):
    start = perf_counter()
    logits, state, native, native_rgb, old_exact, reused = replay(model, words, widths, reach, row)
    np.testing.assert_array_equal(conditional.decode(words, native), native_rgb)
    assert logits.dtype == np.float32 and np.isfinite(logits).all() and len(state) == row["bpe_length"]
    extras = pilot.SIZE - len(native) * int(widths.min())
    dp_start = perf_counter()
    logp, grouped, lengths, _ = conditional.prepare(logits, widths, len(native))
    dp = conditional.suffix(grouped, lengths - lengths[0], extras)
    exact = conditional.exact_sample(logp, widths - lengths[0], dp, extras, row["constraint_seed"])
    exact_rgb = conditional.decode(words, exact)
    dp_s = perf_counter() - dp_start
    if reused:
        np.testing.assert_array_equal(exact, old_exact)
    np.savez(path, logits=logits, preterminal=state, native_ids=native, exact_ids=exact,
             native_rgb=native_rgb, exact_rgb=exact_rgb)
    return {**{k: row[k] for k in KEYS}, "archive": row["path"], "archive_sha256": row["sha256"],
            "output_sha256": sha(path), "free_bytes": row["free_bytes"], "used_archived_logits": reused,
            "preterminal_bytes": int(widths[state].sum()), "log_exact_length_mass": float(dp[0, extras]),
            "native_tail": tail.tail(words, native), "exact_tail": tail.tail(words, exact),
            "native_long": int((native == tail.LONG_ID).sum()), "exact_long": int((exact == tail.LONG_ID).sum()),
            "native_long_tail": tail.repetitions(native, tail.LONG_ID), "exact_long_tail": tail.repetitions(exact, tail.LONG_ID),
            "changed_rgb_pixels": int(np.any(exact_rgb != native_rgb, axis=2).sum()),
            "failure": None, "exact_s": dp_s, "elapsed_s": perf_counter() - start, "dp_bytes": dp.nbytes}, (native_rgb, exact_rgb)


def compare(values):
    raw38, n38, e38, raw40, n40, e40 = np.moveaxis(values, -1, 0)
    low, high = n38 - raw38, n40 - raw40
    low_exact, high_exact = e38 - raw38, e40 - raw40
    return {"native_gap38": low, "native_gap40": high, "native_gap_change": high - low,
            "exact_gap38": low_exact, "exact_gap40": high_exact, "exact_gap_change": high_exact - low_exact,
            "protocol38": e38 - n38, "protocol40": e40 - n40,
            "protocol_gap_change": (high_exact - low_exact) - (high - low)}


def absolute(board, reference, wg, wr):
    grams = stats.term_matrices(board, reference)
    reference_kernel = kernel(reference, reference)[None]
    return (stats.point(grams)[:, 2] + stats.within_mean(reference_kernel, np.ones((1, len(reference))))[0, 0],
            stats.components(grams, wg, wr)[:, :, 2] + stats.within_mean(reference_kernel, wr))


def estimates(points, boot):
    return {name: {"point": float(value), "basic95": stats.basic(boot[name], value)}
            for name, value in points.items()}


def score(out, original, altered, low_panels, reference, classes, draws, old_report, low_report):
    board = np.stack((original[0], original[1], altered["291203_38"], original[2], original[3], altered["291203_40"]))
    outcomes, saved = {}, {}
    for part, subset in (("pooled", slice(None)), ("old", slice(0, 12)), ("new", slice(12, None))):
        view = board[:, subset]
        wg, wr = stats.weight_pair(classes, len(view[0]))
        observed, replicas = absolute(view, reference, wg, wr)
        points, boot = compare(observed), compare(replicas)
        for name in ("gap38", "gap40", "gap_change"):
            np.testing.assert_allclose(boot[f"native_{name}"], draws[f"{part}_{name}"], atol=1e-12, rtol=0)
        if part == "pooled":
            np.testing.assert_allclose(observed[[0, 1, 3, 4]],
                [old_report["pooled_point"]["mmd2"][k] for k in stats.CELLS], atol=1e-12, rtol=0)
        outcomes[part] = {"mmd2": dict(zip(ALL_LABELS, observed.tolist(), strict=True)),
                          "contrasts": estimates(points, boot)}
        saved.update({f"{part}_{k}": v for k, v in boot.items()})
    delete_one = []
    for position in range(len(board[0])):
        a = np.delete(board, position, axis=1)
        obs, _ = absolute(a, reference, np.ones((1, len(a[0]))), np.ones((1, len(reference))))
        delete_one.append({k: float(v) for k, v in compare(obs).items()})
    rng = np.random.Generator(np.random.PCG64(stats.BOOT_SEED))
    wr = frequencies(rng, classes, stats.DRAWS)
    low, all_points, all_draws = {}, [], []
    low_labels = ("native_gap38", "exact_gap38", "protocol38")
    for seed, expected in zip(SEEDS, low_report["primary"]["seed_differences"], strict=True):
        alt = altered[f"{seed}_38"][:12]
        view = np.concatenate((low_panels[seed], alt[None, :]), axis=0)
        wg = frequencies(rng, np.zeros(len(alt), dtype=np.uint8), stats.DRAWS)
        obs, boot = absolute(view, reference, wg, wr)
        p, d = obs[[1, 2, 2]] - obs[[0, 0, 1]], boot[:, [1, 2, 2]] - boot[:, [0, 0, 1]]
        np.testing.assert_allclose(p[0], expected, atol=1e-12, rtol=0)
        all_points.append(p)
        all_draws.append(d)
        low[str(seed)] = estimates(dict(zip(low_labels, p)), dict(zip(low_labels, d.T)))
        saved[f"seed_{seed}"] = d
    mean, boot = np.mean(all_points, axis=0), np.mean(all_draws, axis=0)
    combined = estimates(dict(zip(low_labels, mean)), dict(zip(low_labels, boot.T)))
    np.testing.assert_allclose(combined["native_gap38"]["basic95"], low_report["primary"]["conditional_interval"],
                               atol=1e-12, rtol=0)
    np.savez_compressed(out / "features.npz", reference=reference, combined=board,
                        **{f"exact_{k}": v for k, v in altered.items()},
                        **{f"prior_{k}": v for k, v in low_panels.items()})
    np.savez_compressed(out / "draws.npz", **saved)
    return {"panels": outcomes, "low_by_seed": low, "low_fixed_mean": combined, "delete_one": delete_one}


def run(out, resume):
    start = perf_counter()
    budget, cases, original, reference, low_panels, draws, words, previous, low_report = inputs()
    frozen = out / "frozen-plan.md"
    frozen.write_text(SECTION + PLAN.read_text(encoding="utf-8").split(SECTION, 1)[1].split("\n### ", 1)[0],
                      encoding="utf-8")
    binding = {"source": sha(Path(__file__)), "plan": sha(frozen),
         "budget": sha(stats.BUDGET / "manifest.json"), "reference": budget["reference"],
         "vocabulary_sha256": budget["vocab_sha256"], "cases": {
             name: {"slot": slot, "raw": raw, "bpe80": bpe} for name, (raw, bpe, slot, _) in cases.items()},
         "formal_data_read": False}
    if resume is not None:
        prior = read(resume / "protocol.json")
        assert all(prior[k] == v for k, v in binding.items() if k != "source")
        binding["resume_protocol_sha256"] = sha(resume / "protocol.json")
    save(out / "protocol.json", binding)
    (out / "paths").mkdir()
    widths = np.asarray(list(map(len, words)))
    reach = pilot.reachability(widths, max(r["bpe_length"] for _, rows, *_ in cases.values() for r in rows))
    reader = ViTForImageClassification.from_pretrained(str(ASSET), local_files_only=True).eval()
    processor = ViTImageProcessor.from_pretrained(str(ASSET), local_files_only=True)
    records, altered = {}, {}
    for cell in ("291203_38", "291203_40", "291204_38", "291205_38"):
        raw, bpe, slot, known = cases[cell]
        seed, power = map(int, cell.split("_"))
        model = load_model(slot, seed, power, budget["vocab_sha256"])
        items, original_images, other_images = [], [], []
        old_cells = read(resume / f"cell-{cell}.json") if resume is not None else [None] * len(bpe)
        for i, (a, b) in enumerate(zip(raw, bpe, strict=True)):
            try:
                raw_tail = read_raw(a, words)
                previous_row = old_cells[i]
                name = f"{cell}-{i:02}.npz"
                path = out / "paths" / name
                if previous_row is not None and previous_row["failure"] is None:
                    assert all(previous_row[k] == b[k] for k in KEYS) and previous_row["archive_sha256"] == b["sha256"]
                    prior_path = resume / "paths" / name
                    assert sha(prior_path) == previous_row["output_sha256"]
                    copyfile(prior_path, path)
                    with np.load(path, allow_pickle=False) as bundle:
                        current_rgb, other_rgb = bundle["native_rgb"], bundle["exact_rgb"]
                    result = {**previous_row, "recovered": True}
                else:
                    result, (current_rgb, other_rgb) = sample(model, words, widths, reach, b, path)
                result["raw_tail"] = raw_tail
                original_images.append(current_rgb)
                other_images.append(other_rgb)
            except (AssertionError, ValueError, RuntimeError, OSError, KeyError) as error:
                result = {"identity": b["identity"], "failure": type(error).__name__, "reason": str(error)}
            items.append(result)
        save(out / f"cell-{cell}.json", items)
        records[cell] = {"requested": len(items), "valid": len(other_images), "failures": [r for r in items if r["failure"]]}
        if len(other_images) == len(items):
            np.testing.assert_allclose(features(np.stack(original_images), reader, processor), known, atol=1e-6, rtol=0)
            altered[cell] = features(np.stack(other_images), reader, processor)
            for mode in ("native", "exact", "raw"):
                data = [r[f"{mode}_tail"] for r in items]
                records[cell][mode] = {"abnormal": sum(t >= tail.ABNORMAL for t in data), "maximum_tail": max(data)}
        print(cell, records[cell], flush=True)
    comparing = len(altered) == len(cases)
    scored = score(out, original, altered, low_panels, reference, np.asarray(budget["reference"]["classes"]),
                   draws, previous, low_report) if comparing else None
    save(out / "report.json", {"cells": records, "scores": scored, "complete": comparing,
         "formal_data_read": False, "seconds": perf_counter() - start})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    args.out.mkdir(parents=True, exist_ok=False)
    run(args.out, args.resume)
