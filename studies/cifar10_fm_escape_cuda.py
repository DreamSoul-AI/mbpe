"""Compare raw and frozen escape BPE at the first CUDA engineering budget."""

import argparse
from hashlib import sha256
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import psutil
import torch
from torch.nn import functional as F

import cifar10_discrete_fm_budget as flow
from cifar10_fm_escape256 import CLASSES, read_panel
from cifar10_fm_escape_sample import (
    SOURCE, codebook_words, decode, free_status, generate, load, pilot, project, read,
    reachable, sha, store_atomic,
)


ROOT = Path("tmp/2026-12-02-cifar-fm-escape-cuda")
CPU_SOURCE = Path("tmp/2026-12-02-cifar-fm-escape-sample")
CAP = 500


def assets():
    preflight = read(ROOT/"audit"/"preflight.json")
    prior = read(SOURCE/"run"/"report.json")
    cpu = read(CPU_SOURCE/"run"/"protocol.json")
    independent = read(CPU_SOURCE/"audit"/"endpoint-readback.json")
    assert sha(CPU_SOURCE/"run"/"protocol.json") == independent["protocol_sha256"]
    assert sha(CPU_SOURCE/"run"/"report.json") == independent["report_sha256"]
    protocol = read(SOURCE/"run"/"protocol.json")
    assert prior["protocol_sha256"] == sha(SOURCE/"run"/"protocol.json")
    assert not cpu["reference_loaded"] and protocol["classes"] == CLASSES and len(protocol["fit"]) == 80
    assert not cpu["target_pixels_or_token_order_read"] and prior["candidate"]
    assert preflight["expected_training_flop"] == flow.BUDGET == 2**36
    assert preflight["samples"] == cpu["identities"]
    path = SOURCE/"run"/"main"
    assert sha(path/"streams.npz") == preflight["source_stream_sha256"] == prior["panels"]["main"]["streams_sha256"]
    book_sha = sha(path/"codebook.json")
    assert book_sha == cpu["codebook_sha256"] == independent["public_codebook_sha256"]
    words, rare = codebook_words(**read(path/"codebook.json"))
    arms = {"escape": read_panel(path, protocol["fit"])["escape_bpe"]}
    archive = SOURCE.parent/"2026-12-02-cifar-fm-delta-cross"/"run"
    assert protocol["parent_sha256"] == sha(archive/"protocol.json")
    raw_sha = sha(archive/"main"/"streams.npz")
    assert raw_sha == read(archive/"report.json")["main"]["streams_sha256"]
    with np.load(archive/"main"/"streams.npz", allow_pickle=False) as payload:
        raw_ids, raw_lengths = payload["ids_raw"], payload["lengths_raw"]
        assert raw_lengths.tolist() == [pilot.SIZE]*80
        arms["raw"] = np.split(raw_ids, raw_lengths.cumsum()[:-1])
    assert list(map(len, arms["escape"])) == prior["panels"]["main"]["arms"]["escape_bpe"]["lengths"]
    return preflight, protocol["fit"], arms, cpu["identities"], words, rare, book_sha, raw_sha


def require_plan(trace, expected, totals):
    if len(trace) != expected["updates"] or totals != expected["work"]:
        raise ValueError("Executed schedule did not reach the frozen budget stop")
    fields = ("fit_indices", "active_lengths", "conv_train_flop", "cumulative_conv_flop")
    for row, planned in zip(trace, expected["trace"], strict=True):
        if any(row[key] != planned[key] for key in fields):
            raise ValueError("Executed batch identity, width or FLOP differs from frozen plan")


def warm_shape(rows, device):
    a,b = next(flow.groups(len(rows)))
    width = max(len(rows[a]), len(rows[b]))
    # Same geometry and backward operators, without exposing an extra training image.
    model = pilot.Endpoint(CLASSES).to(device)
    tokens = torch.zeros((2,width), dtype=torch.long, device=device)
    time = torch.zeros(2, device=device)
    F.cross_entropy(model(tokens, time, tokens==0), tokens).backward()
    torch.cuda.synchronize(device)


def sample(out, models, identities, words, rare, hashes, book_sha, device):
    widths = np.asarray(list(map(len, words)), dtype=np.int16)
    started = perf_counter()
    reach = reachable(widths, max(item["bpe_length"] for item in identities), pilot.SIZE)
    setup = perf_counter()-started
    raw_words = [bytes([i]) for i in range(CLASSES)]

    def endpoint(logits, free, item, timings):
        start = perf_counter()
        try:
            ids, mask = project(logits, widths, reach, item["constraint_seed"])
        except ValueError as error:
            timings["constraint_s"] += perf_counter()-start
            return {"failure": f"byte_constraint: {error}"}, free, free, np.empty(0, dtype=np.uint8)
        timings["constraint_s"] += perf_counter()-start
        start = perf_counter()
        failure = None
        try:
            rgb = decode(ids, words, rare)
        except ValueError as error:
            rgb = np.empty(0, dtype=np.uint8)
            failure = f"pixel_decode: {error}"
        timings["decode_s"] += perf_counter()-start
        return {"failure": failure, **mask}, ids, free, rgb

    for model in models.values():
        model.to(device)
    for arm in ("raw", "escape", "free"):
        (out/arm).mkdir()

    def invoke(arm, item):
        timing = {}
        torch.cuda.synchronize(device)
        base = torch.cuda.memory_allocated(device)
        torch.cuda.reset_peak_memory_stats(device)
        start = perf_counter()
        row = generate(models[arm], raw_words if arm=="raw" else words, None, [item],
                       timings=timing, endpoint=None if arm=="raw" else endpoint, device=device)[0]
        torch.cuda.synchronize(device)
        timing["total_s"] = perf_counter()-start
        timing["peak_increment_bytes"] = torch.cuda.max_memory_allocated(device)-base
        return row, timing

    for arm in ("raw", "escape"):
        invoke(arm, identities[0])
    samples = []
    for item in identities:
        received = {"raw": [], "escape": []}
        for count in range(3):
            order = ("raw", "escape") if (item["identity"]+count)%2==0 else ("escape", "raw")
            for arm in order:
                received[arm].append(invoke(arm, item))
        data = {"identity": item["identity"]}
        for arm, rounds in received.items():
            row = rounds[0][0]
            for other,_ in rounds[1:]:
                assert row[0] == other[0] and all(np.array_equal(a,b) for a,b in zip(row[1:], other[1:]))
            width = pilot.SIZE if arm=="raw" else item["bpe_length"]
            assert row[1].shape == row[2].shape == (width,)
            if arm == "escape" and row[0]["failure"] is None:
                assert row[0]["mask_shape"] == [width, CLASSES]
            expected = {**item, "arm": arm, "width": width, "model_sha256": hashes[arm],
                        "codebook_sha256": book_sha}
            filename = f"{item['identity']:04}.npz"
            path = out/arm/filename
            store_atomic(path, expected, row)
            load(path, expected)
            data[arm] = {**row[0], "file_sha256": sha(path), "rounds": [time for _,time in rounds]}
            if arm == "escape":
                failure, length = free_status(row[2], widths)
                rgb = decode(row[2], words, rare) if failure is None else np.empty(0, dtype=np.uint8)
                free = ({"failure": failure, "free_bytes": length}, row[2], row[2], rgb)
                binding = {**expected, "arm": "free"}
                path = out/"free"/filename
                store_atomic(path, binding, free)
                load(path, binding)
                data["free"] = {**free[0], "file_sha256": sha(path)}
        samples.append(data)
    keys = ("flow_s", "flow_cuda_stream_ms", "transfer_s", "constraint_s", "decode_s", "total_s")
    summary = {arm: {key: median(median(t[key] for t in row[arm]["rounds"]) for row in samples)
                     for key in keys} for arm in ("raw", "escape")}
    ratio = summary["escape"]["total_s"]/summary["raw"]["total_s"]
    gate = ratio <= .90 and all(row[arm]["failure"] is None for arm in ("raw", "escape") for row in samples)
    return {"samples": samples, "timing_medians": summary, "hot_total_ratio": ratio,
            "cold_ratio_with_setup_div4": (summary["escape"]["total_s"]+setup/4)/summary["raw"]["total_s"],
            "reach_shape": list(reach.shape), "reach_bytes": reach.nbytes, "reach_setup_s": setup,
            "pass": gate}


def run(out, *, preflight_only):
    plan, fit, arms, identities, words, rare, book_sha, raw_sha = assets()
    write = flow.roles.source.write_result
    write(out/"protocol.json", {"fit": fit, "identities": identities, "model_classes": CLASSES, "train_seed": flow.SEED,
          "noise_seed": flow.SEED+1, "training_batch": 2, "sample_batch": 1, "steps": pilot.STEPS,
          "target": flow.BUDGET, "update_cap": CAP, "codebook_sha256": book_sha, "raw_stream_sha256": raw_sha,
          "escape_stream_sha256": plan["source_stream_sha256"], "device": "cpu" if preflight_only else "cuda:0",
          "reference_loaded": False, "warmup_rounds": 1, "measurement_rounds": 3, "tf32": False})
    if preflight_only:
        print("Frozen input, CPU endpoint, codebook and independent budget bound", flush=True)
        return
    device = torch.device("cuda:0")
    for arm in ("raw", "escape"):
        warm_shape(arms[arm], device)
    models, hashes, train = {}, {}, {}
    for arm in ("raw", "escape"):
        model, initial, trace, total, elapsed, stages, peak = flow.train(
            arms[arm], CLASSES, CLASSES, device, flow.BUDGET, step_limit=CAP)
        require_plan(trace, plan["arms"][arm], total)
        model = model.cpu()
        models[arm] = model
        weights = out/f"{arm}.pt"
        torch.save(model.state_dict(), weights)
        hashes[arm] = sha(weights)
        write(out/f"{arm}-trace.json", trace)
        train[arm] = {"initial": initial, "updates": len(trace), "work": total,
                      "active": sum(sum(row["active_lengths"]) for row in trace),
                      "paid": sum(2*max(row["active_lengths"]) for row in trace),
                      "wall_s": elapsed, "peak_allocated_bytes": peak, "forward_layer_ms": stages,
                      "model_sha256": hashes[arm]}
    raw, compressed = train["raw"], train["escape"]
    assert raw["initial"] == compressed["initial"]
    budget_error = max(abs(raw["work"]-flow.BUDGET), abs(compressed["work"]-flow.BUDGET),
                       abs(raw["work"]-compressed["work"]))/flow.BUDGET
    assert budget_error <= .05
    training_gate = (compressed["updates"] >= 1.15*raw["updates"]
                     and compressed["wall_s"] <= 1.10*raw["wall_s"]
                     and compressed["peak_allocated_bytes"] <= raw["peak_allocated_bytes"])
    write(out/"training.json", {"arms": train, "budget_error": budget_error, "pass": training_gate})
    generation = sample(out, models, identities, words, rare, hashes, book_sha, device)
    write(out/"report.json", {"train": train, "budget_error": budget_error, "training_pass": training_gate,
                              "generation": generation, "protocol_sha256": sha(out/"protocol.json")})
    print({"train": training_gate, "generation": generation["pass"], "training": train,
           "generation_medians": generation["timing_medians"]}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--cpu", type=int, required=True)
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    psutil.Process().cpu_affinity([args.cpu])
    flow.roles.source.history.configure_cpu()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    run(args.run, preflight_only=args.preflight_only)
