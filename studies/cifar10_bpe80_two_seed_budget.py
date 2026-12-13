"""Score the two locked CIFAR-10 budget trajectories on the seen development panel."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import psutil
import torch

import cifar10_bpe80_dense_terminal as dense
import cifar10_fm_endpoint_conditional as conditional
import cifar10_fm_mmd_terms as stats
from cifar10_bpe80_rank5_tail import ABNORMAL, tail
from cifar10_discrete_fm_smoke import ASSET, ViTForImageClassification, ViTImageProcessor, features
from cifar10_fm_blind_decision import frequencies
from cifar10_fm_cost_ledger import read, sha
from cifar10_fm_endpoint24 import vocab_and_lengths
from cifar10_fm_length_template import PLAN, save


ROOT = Path("tmp")
DENSE = ROOT / "2026-12-07-cifar-bpe80-dense-terminal/run-r02"
SECOND = ROOT / "2026-12-07-cifar-bpe80-seed40"
HIGH = SECOND / "endpoints-r02"
SECTION = "### 两个训练种子的预算响应与末步敏感性"
SEEDS = (291203, 291204)
N = 12
MODES = ("raw", "native", "exact")
LABELS = dense.ALL_LABELS


def contrast(values):
    output = dense.compare(values)
    for offset, label in enumerate(MODES):
        output[f"{label}_budget_response"] = values[..., offset + 3] - values[..., offset]
    return output


def verify_sources():
    protocol, archive = [read(DENSE / f"{k}.json") for k in ("protocol", "report")]
    earlier_audit = read(DENSE.parent / "audit/independent-dense-terminal.json")
    assert earlier_audit["report_sha256"] == sha(DENSE / "report.json")
    assert earlier_audit["protocol_sha256"] == sha(DENSE / "protocol.json")
    assert archive["complete"] and not protocol["formal_data_read"] and not archive["formal_data_read"]
    high = read(HIGH / "report.json")
    preflight = read(SECOND / "preflight.json")
    trained = read(SECOND / "verified/report.json")
    budget, _, _, ref, _, _ = stats.load_budget()
    assert protocol["budget"] == sha(stats.BUDGET / "manifest.json")
    assert not any(x["formal_data_read"] for x in (high, preflight, trained))
    assert not high["score_computed"] and high["preflight_sha256"] == sha(SECOND / "preflight.json")
    assert high["release_sha256"] == sha(SECOND / "release-r02.json") and preflight["seed"] == SEEDS[1]
    assert not budget["formal_reference_or_output_read"] and protocol["reference"] == budget["reference"]
    for asset, digest in budget["feature_assets"].items():
        assert sha(ASSET / asset) == digest
    words, _, vocab, _ = vocab_and_lengths()
    assert vocab == protocol["vocabulary_sha256"] == preflight["arms"]["bpe80"]["binding"]["vocabulary_sha256"]
    for arm, high_rows in high["arms"].items():
        assert len(high_rows) == N
        digest = trained["arms"][arm]["checkpoint_sha256"]
        assert sha(SECOND / "verified" / f"{arm}-40.pt") == digest
        for row, frozen in zip(high_rows, preflight["sampling"], strict=True):
            assert row["checkpoint_sha256"] == digest and row["training_seed"] == SEEDS[1] and row["power"] == 40
            assert all(row[k] == v for k, v in frozen.items())
    with np.load(DENSE / "features.npz", allow_pickle=False) as f:
        assert np.array_equal(f["reference"], ref)
        cached = {"291203_38": f["combined"][:3, :N], "291203_40": f["combined"][3:, :N],
                  "291204_38": np.concatenate((f["prior_291204"], f["exact_291204_38"][None]))}
    return protocol, archive, high, preflight, trained, budget, words, ref, cached


def expected_cases(protocol, high):
    cases = {}
    for seed in SEEDS:
        for power in (38, 40):
            cell = f"{seed}_{power}"
            if cell == "291204_40":
                bpe = high["arms"]["bpe80"]
                raw = high["arms"]["raw"]
                outputs = [Path(row["path"]) for row in bpe]
            else:
                source = protocol["cases"][cell]
                bpe, raw = source["bpe80"][:N], source["raw"][:N]
                observed = read(DENSE / f"cell-{cell}.json")[:N]
                for pair, row in zip(bpe, observed, strict=True):
                    assert all(row[k] == pair[k] for k in dense.KEYS) and row["archive_sha256"] == pair["sha256"]
                bpe = [{**b, "failure": obs["failure"], "output_sha256": obs["output_sha256"], "native_tail": obs["native_tail"],
                        "exact_tail": obs["exact_tail"]} for b, obs in zip(bpe, observed, strict=True)]
                outputs = [DENSE / "paths" / f"{cell}-{i:02}.npz" for i in range(N)]
            hash_key = "sha256" if cell == "291204_40" else "output_sha256"
            assert len(raw) == len(bpe) == len(outputs) == N
            assert len({row["identity"] for row in raw}) == N
            for a, b in zip(raw, bpe, strict=True):
                assert all(a[k] == b[k] for k in dense.KEYS)
                assert "-dev-" in a["identity"] or "-dev-v1-" in a["identity"]
            cases[cell] = {"raw": raw, "bpe": bpe, "outputs": list(map(str, outputs)), "hash_key": hash_key}
        lo, hi = (cases[f"{seed}_{p}"]["bpe"] for p in (38, 40))
        assert [[r[k] for k in dense.KEYS] for r in lo] == [[r[k] for k in dense.KEYS] for r in hi]
    return cases


def check_rgb(words, ids, rgb):
    assert rgb.shape == (32, 32, 3) and rgb.dtype == np.uint8
    np.testing.assert_array_equal(conditional.decode(words, ids), rgb)
    return tail(words, ids)


def extract_case(words, case, reader, processor):
    images = {name: [] for name in MODES}
    tails = {name: [] for name in MODES}
    failures = []
    for raw, bpe, path in zip(case["raw"], case["bpe"], case["outputs"], strict=True):
        try:
            assert raw["failure"] is None and bpe["failure"] is None
            with dense.source(raw) as a:
                rgb = a["rgb"]
                if "rgb_sha256" in raw:
                    assert dense.array_sha(rgb) == raw["rgb_sha256"]
                raw_tail = check_rgb(words[:256], a["ids"], rgb)
                raw_rgb = rgb
            assert sha(Path(path)) == bpe[case["hash_key"]]
            with np.load(path, allow_pickle=False) as f:
                by_mode = {}
                for mode in ("native", "exact"):
                    ids, rgb = f[f"{mode}_ids"], f[f"{mode}_rgb"]
                    assert len(ids) == bpe["bpe_length"]
                    flat = check_rgb(words, ids, rgb)
                    if f"{mode}_tail" in bpe:
                        assert flat == bpe[f"{mode}_tail"]
                    by_mode[mode] = (rgb, flat)
            for mode, (rgb, flat) in {"raw": (raw_rgb, raw_tail), **by_mode}.items():
                images[mode].append(rgb)
                tails[mode].append(flat)
        except (AssertionError, OSError, RuntimeError, ValueError, KeyError) as error:
            failures.append({"identity": raw["identity"], "type": type(error).__name__, "message": str(error)})
    counts = {mode: {"requested": N, "valid": len(tails[mode]),
                     "abnormal_tail": sum(t >= ABNORMAL for t in tails[mode]),
                     "max_tail": max(tails[mode], default=None), "tails": tails[mode]} for mode in MODES}
    f = None if failures else np.stack([features(np.stack(images[name]), reader, processor) for name in MODES])
    return {**counts, "failures": failures}, f


def decomposition(board, ref, wg, wr):
    matrices = stats.term_matrices(board, ref)
    point = stats.point(matrices)
    boot = stats.components(matrices, wg, wr)
    result = {}
    for key in ("native_gap_change", "exact_gap_change", "protocol_gap_change"):
        parts = [contrast(point[:, i])[key] for i in range(3)]
        draws = np.stack([contrast(boot[:, :, i])[key] for i in range(3)], axis=1)
        result[key] = stats.summary(np.asarray(parts), draws)
    return result


def score(boards, ref, classes):
    rng = np.random.Generator(np.random.PCG64(stats.BOOT_SEED))
    wr = frequencies(rng, classes, stats.DRAWS)
    outcomes, estimates, replicates, arrays = {}, {}, {}, {"reference_weights": wr}
    for seed in SEEDS:
        board = boards[seed]
        wg = frequencies(rng, np.zeros(N, dtype=np.uint8), stats.DRAWS)
        absolute, boot = dense.absolute(board, ref, wg, wr)
        points, draws = contrast(absolute), contrast(boot)
        estimates[seed], replicates[seed] = points, draws
        delete = []
        for removed in range(N):
            view = np.delete(board, removed, axis=1)
            scores, _ = dense.absolute(view, ref, np.ones((1, N - 1)), np.ones((1, len(ref))))
            delete.append([contrast(scores)[k] for k in ("native_gap_change", "exact_gap_change", "protocol_gap_change")])
        order = ("native_gap_change", "exact_gap_change", "protocol_gap_change")
        outcomes[str(seed)] = {"mmd2": dict(zip(LABELS, absolute.tolist(), strict=True)),
            "contrasts": dense.estimates(points, draws), "decomposition": decomposition(board, ref, wg, wr),
            "leave_one_identity": dict(zip(order, np.asarray(delete).T.tolist(), strict=True))}
        arrays.update({f"seed{seed}_{k}": d for k, d in draws.items()})
        arrays[f"seed{seed}_weights"] = wg
    p0, p1 = [estimates[s] for s in SEEDS]
    d0, d1 = [replicates[s] for s in SEEDS]
    pooled = dense.estimates({k: (p1[k]+p0[k])/2 for k in p0}, {k: (d1[k]+d0[k])/2 for k in d0})
    difference = dense.estimates({k: p1[k]-p0[k] for k in p0}, {k: d1[k]-d0[k] for k in d0})
    for key in ("native_gap_change", "exact_gap_change", "protocol_gap_change"):
        zeros, sampled = dense.absolute(boards[SEEDS[0]][[0, 1, 2, 0, 1, 2]], ref, arrays["seed291203_weights"], wr)
        assert contrast(zeros)[key] == 0
        np.testing.assert_array_equal(contrast(sampled)[key], 0)
    return {"seeds": outcomes, "fixed_equal_mean": pooled, "seed204_minus_203": difference, "duplicate_budget_zero": True}, arrays


def run(out):
    start = perf_counter()
    protocol, old, high, preflight, trained, budget, words, reference, cached = verify_sources()
    cases = expected_cases(protocol, high)
    source_files = (DENSE / "protocol.json", DENSE / "report.json", DENSE / "features.npz", HIGH / "report.json",
                    SECOND / "verified/report.json", SECOND / "preflight.json", stats.BUDGET / "manifest.json")
    frozen = out / "frozen-plan.md"
    frozen.write_text(SECTION + PLAN.read_text(encoding="utf-8").split(SECTION, 1)[1].split("\n### ", 1)[0], encoding="utf-8")
    save(out / "protocol.json", {"source": sha(Path(__file__)), "frozen_plan": sha(frozen),
        "files": {str(p): sha(p) for p in source_files}, "cases": cases, "labels": LABELS, "reference": budget["reference"],
        "admissible_flop": {a: {str(k): r[k]["generator_flop"] for k in ("low","high")} for a,r in preflight["arms"].items()},
        "fixed_seeds": SEEDS, "draws": stats.DRAWS, "boot_seed": stats.BOOT_SEED, "formal_data_read": False})
    reader = ViTForImageClassification.from_pretrained(str(ASSET), local_files_only=True).eval()
    image_processor = ViTImageProcessor.from_pretrained(str(ASSET), local_files_only=True)
    readback, generated = {}, {}
    for cell, case in cases.items():
        counts, board = extract_case(words, case, reader, image_processor)
        readback[cell] = counts
        if board is not None:
            generated[cell] = board
            if cell in cached:
                np.testing.assert_allclose(board, cached[cell], atol=1e-12, rtol=0)
        print(cell, {k:v["valid"] for k,v in counts.items() if k != "failures"},counts["failures"],flush=True)
    result = None
    if len(generated) == len(cases):
        boards = {seed: np.concatenate([generated[f"{seed}_{power}"] for power in (38, 40)]) for seed in SEEDS}
        result, draws = score(boards, reference, np.asarray(budget["reference"]["classes"]))
        for key, item in old["scores"]["panels"]["old"]["contrasts"].items():
            np.testing.assert_allclose(result["seeds"]["291203"]["contrasts"][key]["basic95"], item["basic95"], atol=1e-12, rtol=0)
        for key, item in old["scores"]["low_by_seed"]["291204"].items():
            np.testing.assert_allclose(result["seeds"]["291204"]["contrasts"][key]["basic95"], item["basic95"], atol=1e-12, rtol=0)
        np.savez_compressed(out / "features.npz", reference=reference, **{f"seed{s}":v for s,v in boards.items()})
        np.savez_compressed(out / "draws.npz", **draws)
    save(out / "report.json", {"complete": result is not None, "formal_data_read": False, "readback": readback,
                              "scores": result, "seconds": perf_counter() - start})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    args.out.mkdir(exist_ok=False)
    run(args.out)
