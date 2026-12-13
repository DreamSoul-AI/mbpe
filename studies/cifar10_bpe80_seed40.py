"""Bind and continue the original CUDA seed-291204 raw and dense BPE-80 pair."""

import argparse
from hashlib import sha256
from itertools import islice
import json
import os
from pathlib import Path
import struct
from time import perf_counter

VISIBLE_DEVICE = os.environ.get("CUDA_VISIBLE_DEVICES")

import numpy as np
import psutil
import torch

import cifar10_bpe_fit80_flow as fit80
import cifar10_discrete_fm_budget as flow
from cifar10_fm_cost_ledger import FROZEN, batches, cost, read, sha, stop
from cifar10_fm_length_template import PLAN, save
from cifar10_fm_seed_pair import save_state


SEED, POWER = 291204, 40
ROOT = Path("tmp")
SECTION = "### 第二训练种子的跨预算续训"
NEAR = ROOT / "2026-12-04-cifar-fit-neighbor/run"
LOW_MMD = ROOT / "2026-12-04-cifar-dev-mmd/run"
GPU_UUID = "GPU-40be417d-2769-60b4-8709-697c7b825272"
ARMS = ("raw", "bpe80")


def candidates(seed):
    return {
        "raw": ROOT / f"2026-12-02-cifar-fm-seed{seed - 291202}/gpu/raw-38.pt",
        "bpe80": ROOT / f"2026-12-02-cifar-bpe80-blind-seeds/{seed}/verified/bpe80-38.pt",
    }


def verify_binding(packet, expected, power):
    if packet["power"] != power or packet["binding"] != expected:
        raise ValueError("Checkpoint does not match the frozen representation, device and training identity")


def validate_slots(state, updates):
    rng = struct.unpack("<QQ", bytes(state["rng"].tolist()))
    assert rng == (state["seed"] + 1, 12 * updates)
    optim = state["optimizer"]
    groups = optim["param_groups"]
    assert len(groups) == 1 and groups[0]["lr"] == .001
    assert len(optim["state"]) == len(state["model"]) == 7
    for name, key in zip(state["model"], groups[0]["params"], strict=True):
        value = state["model"][name]
        item = optim["state"][key]
        assert int(item["step"]) == updates
        for field in ("exp_avg", "exp_avg_sq"):
            assert item[field].shape == value.shape and torch.isfinite(item[field]).all()
        assert torch.isfinite(value).all()
    return {"seed": rng[0], "offset": rng[1], "optimizer_steps": updates}


def planned_trace(arm, lengths, count):
    data = []
    total = 0
    for ids in islice(batches(flow.SEED, len(lengths)), count):
        counts = [lengths[i] for i in ids]
        shapes, terms = cost(arm, max(counts))
        work = sum(sum(part.values()) for part in terms.values())
        total += work
        data.append({"fit_indices": ids, "active_lengths": counts, "width": max(counts), "work": work,
                     "shapes": [[list(a), list(b)] for a, b in shapes], "cumulative": total})
    return data


def trace_matches(actual, expected):
    assert len(actual) <= len(expected)
    for row, plan in zip(actual, expected[:len(actual)], strict=True):
        assert row["fit_indices"] == plan["fit_indices"] and row["active_lengths"] == plan["active_lengths"]
        assert [[list(a), list(b)] for a, b in row["conv_shapes"]] == plan["shapes"]
        assert row["logit_values"] == int(np.prod(plan["shapes"][-1][1]))
        assert sum(row["conv_train_flop"].values()) == plan["work"]
        assert row["cumulative_conv_flop"] == plan["cumulative"] and np.isfinite(row["loss"])


def preflight():
    frozen = read(FROZEN)
    _, _, words, bpe, bpe_binding, _ = fit80.prepare(38, SEED)
    raw, _, roles = flow.roles.image_roles(load_diagnostic=False)
    assert roles["fit"] == frozen["roles"]["fit"] == bpe_binding["fit_sha256"] and len(set(roles["fit"])) == 80
    raw_rows = [np.asarray(row, dtype=np.uint8).ravel() for row in raw]
    for image, ids in zip(raw_rows, bpe, strict=True):
        assert len(image) == flow.SIZE and b"".join(words[int(i)] for i in ids) == image.tobytes()
    assert sha256(np.concatenate(bpe).astype("<u2").tobytes()).hexdigest() == bpe_binding["fit_id_payload_sha256"]
    hints = read(NEAR / "manifest.json")
    local = read(LOW_MMD / "manifest.json")
    assert not any((hints["formal_reference_loaded"], hints["formal_outputs_loaded"], local["formal_reference_or_output_read"]))
    assert hints["fit"] == frozen["roles"]["fit"]
    sampling, by_id = [], {r["identity"]: r for r in hints["rows"]}
    for pair in local["pairs"]:
        if pair["seed"] == SEED:
            row = by_id[pair["identity"]]
            assert row["training_seed"] == SEED and row["flow_seed"] == pair["flow_seed"]
            sampling.append({k: row[k] for k in ("identity", "flow_seed", "constraint_seed", "bpe_length")})
    assert len(sampling) == len({r["identity"] for r in sampling}) == 12
    rows = {"raw": raw_rows, "bpe80": bpe}
    profiles = {"raw": "raw", "bpe80": "bpe"}
    slots = {(r["seed"], r["arm"]): r for r in hints["checkpoints"]}
    states, receipts = {}, {}
    for arm, path in candidates(SEED).items():
        origin = slots[SEED, arm]
        assert Path(origin["path"]) == path and origin["sha256"] == sha(path)
        assert origin["protocol_sha256"] == sha(path.parent / "protocol.json")
        assert all(p["checkpoints"][ARMS.index(arm)] == origin["sha256"] for p in local["pairs"] if p["seed"] == SEED)
        release_path = path.parent.parent / "release.json"
        release = read(release_path)
        assert release["exited"] and release["phase"]["exit"] == 0 and GPU_UUID in str(release["gpu"])
        # A recycled historical PID is harmless unless its original process is still present.
        if psutil.pid_exists(release["pid"]):
            raise ValueError("Historical owned PID is present; inspect its creation time before reusing this batch")
        expected = ({**bpe_binding, "device": "cuda:0"} if arm == "bpe80" else {
            "arm": "raw", "classes": 256, "fit_sha256": roles["fit"], "vocabulary_sha256": frozen["vocabulary_sha256"],
            "frozen_protocol_sha256": sha(FROZEN), "device": "cuda:0", "training_seed": SEED,
            "schedule_seed": flow.SEED, "batch": flow.BATCH, "precision": "FP32, TF32 off"})
        packet = torch.load(path, map_location="cpu", weights_only=True)
        verify_binding(packet, expected, 38)
        state = packet["state"]
        assert state["device"] == "cuda:0" and state["seed"] == SEED
        lengths = list(map(len, rows[arm]))
        lower = stop(profiles[arm], 2**38, flow.SEED, lengths)
        upper = stop(profiles[arm], 2**POWER, flow.SEED, lengths)
        trace = planned_trace(profiles[arm], lengths, upper["steps"] + 1)
        assert len(state["trace"]) == lower["steps"] == origin["steps"]
        assert state["total"] == origin["flop"] == lower["generator_flop"] == trace[lower["steps"] - 1]["cumulative"]
        assert trace[upper["steps"] - 1]["cumulative"] == upper["generator_flop"]
        assert all(abs(trace[i]["cumulative"] - 2**POWER) >= abs(upper["generator_flop"] - 2**POWER)
                   for i in (upper["steps"] - 2, upper["steps"]))
        trace_matches(state["trace"], trace)
        rng = validate_slots(state, lower["steps"])
        torch.manual_seed(SEED)
        model = flow.pilot.Endpoint(1280)
        if arm == "raw":
            original_head = model.head
            model.head = torch.nn.Conv1d(flow.pilot.WIDTH, 256, 1)
            with torch.no_grad():
                model.head.weight.copy_(original_head.weight[:256])
                model.head.bias.copy_(original_head.bias[:256])
        assert flow.overlay(model) == state["initial"]
        model.load_state_dict(state["model"], strict=True)
        optim = torch.optim.AdamW(model.parameters(), lr=.001)
        optim.load_state_dict(state["optimizer"])
        assert len(optim.state) == 7
        for field, bad in (("training_seed", SEED + 1), ("device", "cpu"), ("vocabulary_sha256", "wrong")):
            try:
                verify_binding(packet, {**expected, field: bad}, 38)
            except ValueError:
                continue
            raise AssertionError(f"Accepted wrong {field}")
        states[arm] = (rows[arm], state, trace)
        receipts[arm] = {"ancestor": str(path), "ancestor_sha256": origin["sha256"], "binding": expected,
                         "release": str(release_path), "release_sha256": sha(release_path),
                         "initial_shared_sha256": state["initial"], "low": lower, "high": upper, "rng": rng,
                         "additional_updates": upper["steps"] - lower["steps"],
                         "additional_flop": upper["generator_flop"] - lower["generator_flop"],
                         "next_batch": trace[lower["steps"]], "schedule_sha256": sha256(json.dumps(trace).encode()).hexdigest()}
    assert states["raw"][1]["initial"] == states["bpe80"][1]["initial"]
    gap = abs(receipts["raw"]["high"]["generator_flop"] - receipts["bpe80"]["high"]["generator_flop"])
    assert gap <= .05 * 2**POWER
    return {"seed": SEED, "power": POWER, "gpu_uuid": GPU_UUID, "formal_data_read": False,
            "verified_fit_roundtrips": 80, "paired_high_flop_gap": gap, "sampling": sampling,
            "shared_schedule_seed": flow.SEED, "arms": receipts}, states


def cuda(out, gate, metadata, states):
    permit = read(gate)
    assert permit["admitted"] and permit["gpu_uuid"] == GPU_UUID
    assert permit["preflight_sha256"] == sha(out / "preflight.json")
    if VISIBLE_DEVICE != "0":
        raise ValueError("Launcher did not assign the admitted device")
    # A legacy input-reader import hides all accelerators. Restore the launcher's
    # admitted mask before the first CUDA query in the training process.
    os.environ["CUDA_VISIBLE_DEVICES"] = VISIBLE_DEVICE
    assert torch.cuda.is_available() and torch.cuda.device_count() == 1
    out = out / "verified"
    out.mkdir(exist_ok=False)
    device = torch.device("cuda:0")
    results = {}
    for arm in ARMS:
        rows, ancestor, schedule = states[arm]
        allocation = metadata["arms"][arm]
        update = {}
        _, initial, trace, work, seconds, events, peak = flow.train(
            rows, 1280, allocation["binding"]["classes"], device, 2**POWER, seed=SEED, resume=ancestor, capture=update)
        assert len(trace) == allocation["high"]["steps"] and work == allocation["high"]["generator_flop"]
        assert trace[:len(ancestor["trace"])] == ancestor["trace"] and initial == ancestor["initial"]
        trace_matches(trace, schedule)
        cursor = validate_slots(update, len(trace))
        path = out / f"{arm}-{POWER}.pt"
        save_state(path, {"binding": allocation["binding"], "power": POWER, "state": update})
        results[arm] = {"checkpoint_sha256": sha(path), "steps": len(trace), "work": work, "exact_old_trace": True,
                        "rng": cursor, "seconds": seconds, "forward_cuda_ms": events, "peak_allocated": peak}
        save(out / f"{arm}-receipt.json", results[arm])
        print(arm, results[arm], flush=True)
    save(out / "report.json", {"arms": results, "gate_sha256": sha(gate), "pid": psutil.Process().pid,
                              "paired_high_flop_gap": metadata["paired_high_flop_gap"], "formal_data_read": False})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--admission", type=Path)
    args = parser.parse_args()
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    start = perf_counter()
    metadata, states = preflight()
    if args.admission is None:
        args.out.mkdir(exist_ok=True)
        frozen = PLAN.read_text(encoding="utf-8").split(SECTION, 1)[1].split("\n### ", 1)[0]
        plan_file = args.out / "frozen-plan.md"
        plan_file.write_text(SECTION + frozen, encoding="utf-8")
        save(args.out / "preflight.json", {**metadata, "source_sha256": sha(Path(__file__)),
             "plan_sha256": sha(plan_file), "cpu_preflight_seconds": perf_counter() - start})
    else:
        saved = read(args.out / "preflight.json")
        assert saved["source_sha256"] == sha(Path(__file__)) and all(saved[k] == v for k, v in metadata.items())
        cuda(args.out, args.admission, metadata, states)
