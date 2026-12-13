"""Run the nested 40/80-image raw versus shared BPE experiment."""

import argparse
from hashlib import sha256
from itertools import combinations, islice
from pathlib import Path
from time import perf_counter

import numpy as np
import psutil
import torch

import cifar10_bpe_fit_exposure as codec
import cifar10_bpe80_dense_terminal as dense
import cifar10_discrete_fm_budget as flow
import cifar10_fm_endpoint_conditional as conditional
import cifar10_fm_mmd_terms as stats
from cifar10_bpe80_gallery_role import FIT_CATALOG, NEAR
from cifar10_bpe80_rank5_tail import ABNORMAL, tail
from cifar10_discrete_fm_smoke import ASSET, ViTForImageClassification, ViTImageProcessor, features
from cifar10_fm_compute import CompleteBudget
from cifar10_fm_cost_ledger import FROZEN, cost, read, sha
from cifar10_fm_length_template import PLAN, save
from cifar10_fm_sample_shards import generate
from cifar10_fm_seed_pair import save_state


SECTION = "### 嵌套 40/80 图的表示与训练规模对照"
SOURCE = Path("tmp/2026-12-07-cifar-bpe80-two-seed-budget/run")
SEED, NOISE_BASE, BRIDGE, BUDGET, N = 291203, 791203000, 48, 2**36, 12
CELLS = ("raw40", "bpe40", "raw80", "bpe80")
STAGES = ("same_updates", "same_flop")


def array_sha(value):
    return sha256(value.tobytes()).hexdigest()


def nested_schedule(fit_indices):
    rng = np.random.default_rng(SEED)
    lookup = np.full(80, -1, dtype=np.int64)
    lookup[fit_indices] = np.arange(len(fit_indices))
    while True:
        order = lookup[rng.permutation(80)]
        yield from order[order >= 0].reshape(-1, flow.BATCH)


def planned_stop(rows, fit_indices, arm):
    ledger = CompleteBudget(BUDGET)
    schedule = nested_schedule(fit_indices)
    for batch in schedule:
        width = max(len(rows[i]) for i in batch)
        _, terms = cost(arm, width)
        billed = sum(sum(parts.values()) for parts in terms.values())
        if not ledger.fits_closer(billed):
            break
        ledger.commit(billed)
    ledger.check()
    assert ledger.steps > BRIDGE
    return ledger.steps, ledger.total


def generation_keys(lengths):
    original = read(SOURCE / "protocol.json")
    assert not original["formal_data_read"]
    keys = []
    for row in original["cases"]["291203_38"]["raw"][:N]:
        assert row["failure"] is None and "-dev-v1-" in row["identity"]
        public = f"mbpe-shared40-length-v1|{row['identity']}".encode()
        rng = np.random.default_rng(int.from_bytes(sha256(public).digest()[:16], "little"))
        keys.append({**{k: row[k] for k in ("identity", "flow_seed", "constraint_seed")},
                     "bpe_length": int(rng.choice(lengths))})
    assert len({item["identity"] for item in keys}) == N
    return keys


def plan_cells(raw, bpe, fit40):
    for count, take in ((40, fit40), (80, np.arange(80))):
        for arm, source in (("raw", raw), ("bpe", bpe)):
            rows = [source[i] for i in take]
            steps, billed = planned_stop(rows, take, arm)
            schedule = list(islice(nested_schedule(take), steps))
            bridge, total = (codec.count_positions(rows, schedule[:n], arm) for n in (BRIDGE, steps))
            assert total["training_conv_flop"] == billed
            yield f"{arm}{count}", {"arm": arm, "fit_count": count, "fit_indices": take.tolist(),
                                   "class_width": 256 if arm == "raw" else 1280,
                                   "same_updates": bridge, "same_flop": total,
                                   "schedule": [batch.tolist() for batch in schedule]}


def prepare(out):
    start = perf_counter()
    out.mkdir(parents=True, exist_ok=False)
    frozen = read(FROZEN)
    raw, _, roles = flow.roles.image_roles(load_diagnostic=False)
    codec.guard(raw, roles["fit"], frozen)
    near = read(NEAR / "manifest.json")
    assert near["fit"] == roles["fit"] and near["diagnostic"] == roles["seen_diagnostic"]
    labels = {row["sha256"]: row["label"] for row in read(FIT_CATALOG)}
    np.testing.assert_array_equal([labels[h] for h in roles["fit"]], np.repeat(np.arange(10), 8))
    subset = np.arange(80).reshape(10, 8)[:, :4].ravel()
    assert not set(roles["fit"]) & set(roles["seen_diagnostic"])
    vocab = out / "fit40-bpe.json"
    fit_runtime = codec.fit_table(raw[subset], vocab)
    loaded = codec.table(vocab)
    words, merges = loaded[1], loaded[3]
    assert len(words) == 1280 and len(merges) == 1024
    bpe = codec.encode(loaded, raw)
    lengths = np.asarray(list(map(len, bpe)), dtype=np.int64)
    np.savez(out / "streams.npz", raw=raw, bpe_ids=np.concatenate(bpe).astype("<u2"), bpe_lengths=lengths)
    plan = out / "frozen-plan.md"
    plan.write_text(SECTION + PLAN.read_text(encoding="utf-8").split(SECTION, 1)[1].split("\n### ", 1)[0], encoding="utf-8")
    cells = dict(plan_cells(raw, bpe, subset))
    cost_values = [x["same_flop"]["training_conv_flop"] for x in cells.values()]
    assert max(abs(a-b) for a,b in combinations(cost_values, 2)) <= .05*BUDGET
    manifest = {"source": sha(Path(__file__)), "training_entry": sha(Path(flow.__file__)), "frozen_plan": sha(plan),
        "fit40_indices": subset.tolist(), "fit80_hashes": roles["fit"], "fit40_hashes": [roles["fit"][i] for i in subset],
        "development_hashes": roles["seen_diagnostic"], "fit_only_runtime": fit_runtime,
        "vocabulary_sha256": sha(vocab), "streams_sha256": sha(out / "streams.npz"), "words_hex": [w.hex() for w in words],
        "roundtrips": 80, "seed": SEED, "noise_seed_base": NOISE_BASE, "bridge": BRIDGE, "target_flop": BUDGET,
        "cells": cells, "generation_keys": generation_keys(lengths[subset]), "formal_data_read": False,
        "prepare_s": perf_counter() - start}
    save(out / "protocol.json", manifest)
    print({cell: (p["same_flop"]["steps"], p["same_flop"]["training_conv_flop"]) for cell,p in cells.items()}, flush=True)


def trace_check(model_state, plan, global_ids):
    trace, paid, active = model_state["trace"], 0, 0
    assert len(trace) == plan["steps"] and model_state["total"] == plan["training_conv_flop"]
    documented = []
    for step, row in enumerate(trace):
        width = max(row["active_lengths"])
        paid += flow.BATCH*width
        active += sum(row["active_lengths"])
        assert row["noise_seed"] == NOISE_BASE+step
        documented.append([global_ids[j] for j in row["fit_indices"]])
    assert (paid, active) == (plan["paid"], plan["active"])
    return documented


def train_cells(out, protocol, raw, bpe):
    histories, results = {}, {}
    for label in CELLS:
        p = protocol["cells"][label]
        selected = [raw[i] if p["arm"] == "raw" else bpe[i] for i in p["fit_indices"]]
        expected = np.asarray(p["schedule"])
        histories[label], results[label] = {}, {}
        previous = None
        for stage in STAGES:
            current = {}
            _, initial, trace, work, seconds, _, _ = flow.train(
                selected, 1280, p["class_width"], torch.device("cpu"), BUDGET,
                seed=SEED, resume=previous, capture=current,
                step_limit=BRIDGE if stage == "same_updates" else None,
                schedule=expected, step_noise=lambda step: NOISE_BASE+step)
            np.testing.assert_array_equal([r["fit_indices"] for r in trace], expected[:len(trace)])
            global_batches = trace_check(current, p[stage], p["fit_indices"])
            if previous is not None:
                assert trace[:BRIDGE] == previous["trace"]
            previous = current
            packet = {"state": current, "seed": SEED, "cell": label, "stage": stage, "fit_hashes": [protocol["fit80_hashes"][i] for i in p["fit_indices"]],
                      "source_protocol_sha256": sha(out / "protocol.json"), "formal_data_read": False}
            path = out / f"{label}-{stage}.pt"
            save_state(path, packet)
            histories[label][stage] = current
            results[label][stage] = {"updates": len(trace), "work": work, "seconds": seconds, "checkpoint_sha256": sha(path),
                                     "checkpoint": str(path), "global_batches": global_batches,
                                     "paid": p[stage]["paid"], "active": p[stage]["active"], "initial_sha256": initial,
                                     "final_token_ce": trace[-1]["loss"]}
            print(label, stage, len(trace), work, flush=True)
    assert len({x["same_updates"]["initial_sha256"] for x in results.values()}) == 1
    early = [[v["noise_times"] for v in histories[k]["same_updates"]["trace"]] for k in CELLS]
    assert all(row == early[0] for row in early[1:])
    for count in (40, 80):
        r, b = (results[f"{arm}{count}"]["same_updates"] for arm in ("raw", "bpe"))
        assert r["global_batches"] == b["global_batches"]
    save(out / "training.json", {"cells": results, "matched_noise_time_in_bridge": True, "formal_data_read": False})
    return histories


def final_exact(words, widths):
    def endpoint(scores, free, key, _timing):
        logp, grouped, lengths, _ = conditional.prepare(scores, widths, len(free))
        remaining = flow.SIZE - len(free)*int(lengths.min())
        dp = conditional.suffix(grouped, lengths-lengths[0], remaining)
        ids = conditional.exact_sample(logp, widths-lengths[0], dp, remaining, key["constraint_seed"])
        return {"failure": None, "free_bytes": int(widths[free].sum()),
                "log_length_mass": float(dp[0,remaining])}, ids, free, conditional.decode(words, ids)
    return endpoint


def sample(out, protocol, histories, words):
    (out / "samples").mkdir()
    reader = ViTForImageClassification.from_pretrained(str(ASSET), local_files_only=True).eval()
    processor = ViTImageProcessor.from_pretrained(str(ASSET), local_files_only=True)
    generated, records = {}, {}
    for stage in STAGES:
        generated[stage], records[stage] = {}, {}
        for label in CELLS:
            classes = protocol["cells"][label]["class_width"]
            model = flow.pilot.Endpoint(1280).eval()
            if classes == 256:
                model.head = torch.nn.Conv1d(flow.pilot.WIDTH, 256, 1)
            model.load_state_dict(histories[label][stage]["model"], strict=True)
            arm_words = words[:classes]
            widths = np.asarray(list(map(len, arm_words)))
            images, rows = [], []
            for i, key in enumerate(protocol["generation_keys"]):
                case = {**key, "bpe_length": flow.SIZE if classes == 256 else key["bpe_length"]}
                try:
                    status, ids, free, rgb = generate(model, arm_words, None, [case], timings={}, endpoint=final_exact(arm_words, widths))[0]
                    assert status["failure"] is None and widths[ids].sum() == flow.SIZE
                    path = out / "samples" / f"{stage}-{label}-{i:02}.npz"
                    np.savez_compressed(path, ids=ids, free=free, rgb=rgb)
                    images.append(rgb)
                    rows.append({**case, **status, "sha256": sha(path), "path": str(path), "tail": tail(arm_words, ids)})
                except (AssertionError, ValueError, RuntimeError, OSError) as error:
                    rows.append({**case, "failure": type(error).__name__, "message": str(error)})
            save(out / f"samples-{stage}-{label}.json", rows)
            records[stage][label] = {"valid": len(images), "requested": N, "failed": [r for r in rows if r["failure"]],
                                     "abnormal_tail": sum(r.get("tail", 0) >= ABNORMAL for r in rows)}
            if len(images) == N:
                generated[stage][label] = features(np.stack(images), reader, processor)
            print(stage, label, records[stage][label], flush=True)
    return generated, records


def effects(values):
    raw40, bpe40, raw80, bpe80 = np.moveaxis(values,-1,0)
    return {"gap40":bpe40-raw40, "gap80":bpe80-raw80, "fit_size_interaction":(bpe80-raw80)-(bpe40-raw40),
            "raw_80_minus_40":raw80-raw40,"bpe_80_minus_40":bpe80-bpe40}


def score(out, generated, reference, classes):
    wg, wr = stats.weight_pair(classes, N)
    result, reps = {}, {}
    for stage in STAGES:
        board = np.stack([generated[stage][c] for c in CELLS])
        point, boot = dense.absolute(board, reference, wg, wr)
        p, d = effects(point), effects(boot)
        leave = []
        for i in range(N):
            a = np.delete(board, i, axis=1)
            q, _ = dense.absolute(a, reference, np.ones((1,N-1)), np.ones((1,len(reference))))
            leave.append(float(effects(q)["fit_size_interaction"]))
        result[stage] = {"absolute": dict(zip(CELLS, point.tolist(), strict=True)),
                         "effects": dense.estimates(p,d), "leave_one_interaction": leave}
        reps[stage] = d["fit_size_interaction"]
    np.savez_compressed(out / "features.npz", reference=reference,
                        **{stage:np.stack([generated[stage][c] for c in CELLS]) for stage in STAGES})
    np.savez_compressed(out / "draws.npz", **reps)
    stage_values = [result[s]["effects"]["fit_size_interaction"]["point"] for s in STAGES]
    interactions_robust = all(row["effects"]["fit_size_interaction"]["basic95"][0]*row["effects"]["fit_size_interaction"]["basic95"][1] > 0
                              and all(x*stage_values[0]>0 for x in row["leave_one_interaction"]) for row in result.values())
    diff = stage_values[1]-stage_values[0]
    return {"comparisons": result,
            "budget_minus_update_interaction": {"point": diff, "basic95": stats.basic(reps[STAGES[1]]-reps[STAGES[0]],diff)},
            "consistent_robust_direction": bool(stage_values[0]*stage_values[1]>0 and interactions_robust)}


def run(out):
    started = perf_counter()
    protocol = read(out / "protocol.json")
    assert not protocol["formal_data_read"]
    assert sha(out / "fit40-bpe.json") == protocol["vocabulary_sha256"]
    assert sha(out / "streams.npz") == protocol["streams_sha256"] and sha(Path(flow.__file__)) == protocol["training_entry"]
    assert sha(Path(__file__)) == protocol["source"]
    words = [bytes.fromhex(x) for x in protocol["words_hex"]]
    with np.load(out / "streams.npz", allow_pickle=False) as a:
        raw = a["raw"]
        bpe = np.split(a["bpe_ids"], np.cumsum(a["bpe_lengths"])[:-1])
    assert all(b"".join(words[i] for i in row)==rgb.tobytes() for row,rgb in zip(bpe,raw,strict=True))
    near, budget = read(NEAR / "manifest.json"), read(SOURCE / "protocol.json")
    assert near["diagnostic"] == budget["reference"]["hashes"] == protocol["development_hashes"]
    assert all(sha(ASSET / name) == digest for name,digest in near["feature_assets"].items())
    with np.load(SOURCE / "features.npz",allow_pickle=False) as a:
        reference = a["reference"]
    with np.load(NEAR / "distance.npz",allow_pickle=False) as a:
        np.testing.assert_array_equal(reference,a["dev_feat"])
    histories = train_cells(out, protocol, raw, bpe)
    generated, samples = sample(out, protocol, histories, words)
    scored = None
    if all(len(d)==len(CELLS) for d in generated.values()):
        scored = score(out, generated, reference, np.array(budget["reference"]["classes"]))
    save(out / "report.json", {"formal_data_read": False, "samples": samples,
                              "scores": scored, "seconds": perf_counter()-started})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--phase", choices=("prepare","run"), required=True)
    args = parser.parse_args()
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    (prepare if args.phase=="prepare" else run)(args.out)
