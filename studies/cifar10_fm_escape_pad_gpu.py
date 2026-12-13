"""Time one fixed escape BPE training-width alignment without updating state."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import psutil
import torch
from torch.nn import functional as F

import cifar10_discrete_fm_budget as flow
from cifar10_fm_escape_cuda import ROOT, assets
from cifar10_fm_escape_pad import CLASSES, forward_backward, pilot, read, sha, target_batch


CPU = Path("tmp/2026-12-02-cifar-fm-escape-pad")
ARMS = ("natural", "aligned")
HOT = 6
WARMUP = 2


def panel(steps, count):
    by_width = defaultdict(list)
    for index, row in enumerate(steps[:count]):
        by_width[row["aligned_width"]].append(index)
    selected = []
    for width, indexes in sorted(by_width.items()):
        indexes.sort(key=lambda index: (steps[index]["natural_width"], index))
        n = len(indexes)
        k = min(3,n)
        for i in range(k):
            index = indexes[(2*i+1)*n//(2*k)]
            selected.append({"step": index, **steps[index], "n": n, "k": k, "weight": n/k})
    assert abs(sum(row["weight"] for row in selected)-count) < 1e-8
    return selected


def prepare(rows, item, device):
    target = target_batch(rows, item["pair"])
    assert target.shape[1] == item["natural_width"]
    rng = torch.Generator().manual_seed(flow.SEED+1+item["step"])
    time = torch.rand(2, generator=rng)
    state = pilot.transition(target,time,CLASSES,rng)
    extra = item["aligned_width"]-item["natural_width"]
    target = target.to(device)
    state = state.to(device)
    time = time.to(device)
    return {"natural": (state,target,time),
            "aligned": (F.pad(state,(0,extra),value=987654), F.pad(target,(0,extra),value=-100), time)}


def check(model, values, item):
    natural, rounded = (forward_backward(model,*values[arm]) for arm in ARMS)
    differences = {}
    for name in ("loss","logits","logit_grad","embedding_grad","params"):
        a,b = (natural[name],rounded[name])
        torch.testing.assert_close(a,b,atol=2e-6,rtol=2e-5)
        pairs = zip(a,b,strict=True) if name=="params" else [(a,b)]
        differences[name] = max(float((x-y).abs().max()) for x,y in pairs)
    assert natural["flop"] == item["natural_flop"] and rounded["flop"] == item["aligned_flop"]
    assert rounded["padding_rows"]-natural["padding_rows"] == 2*(item["aligned_width"]-item["natural_width"])
    return {"deltas": differences, "parameter_tensors": len(natural["params"]), "zero_pad_grads": True,
            "flop": [natural["flop"],rounded["flop"]], "pad_rows": [natural["padding_rows"],rounded["padding_rows"]]}


def run_step(model, values):
    state,target,time = values
    logits = model(state,time,target!=-100)
    F.cross_entropy(logits,target).backward()


def kernel_receipt(path):
    with path.open(encoding="utf-8") as handle:
        events = json.load(handle)["traceEvents"]
    operations = {event.get("args",{}).get("External id"): event["name"]
                  for event in events if event.get("cat")=="cpu_op"}
    kernels = [event for event in events if event.get("cat")=="kernel"]
    names = {"aten::cudnn_convolution", "aten::_convolution", "aten::convolution",
             "aten::convolution_backward", "aten::cudnn_convolution_backward"}
    conv = [event for event in kernels if operations.get(event.get("args",{}).get("External id")) in names]
    return {"kernels": len(kernels), "conv_linked_kernels": len(conv),
            "conv_linked_us": sum(event["dur"] for event in conv),
            "all_kernel_us": sum(event["dur"] for event in kernels), "trace": path.name}


def model_digest(model):
    return sha256(b"".join(p.detach().cpu().numpy().tobytes() for p in model.parameters())).hexdigest()


def run(out, *, preflight_only):
    prior, state = ROOT/"verified", None
    parent = read(prior/"report.json")
    cpu_report = CPU/"run"/"report.json"
    cpu = read(cpu_report)
    audit = read(CPU/"audit"/"report-check.json")
    assert sha(cpu_report) in json.dumps(audit) and cpu["budget_gate"]
    assert sha(prior/"report.json")==cpu["parent_report_sha256"]
    assert sha(prior/"escape.pt")==cpu["weights_sha256"]==parent["train"]["escape"]["model_sha256"]
    _, fit, rows, _, _, _, _, _ = assets()
    count = cpu["cutoff"]["updates"]
    raw_steps = parent["train"]["raw"]["updates"]
    raw_wall = parent["train"]["raw"]["wall_s"]
    assert (count,raw_steps)==(255,212)
    threshold = 1.10*raw_wall*1000/count
    selected = panel(cpu["physical_batches"],count)
    device = torch.device("cpu" if preflight_only else "cuda:0")
    write = flow.roles.source.write_result
    protocol = {"panels": selected, "fit": fit, "cpu_report_sha256": sha(cpu_report),
                "weights_sha256": cpu["weights_sha256"], "budget": flow.BUDGET, "aligned_steps": count,
                "raw_steps": raw_steps, "raw_wall_s": raw_wall, "threshold_ms": threshold,
                "hot_rounds": HOT, "warmup_rounds": WARMUP, "device": str(device), "optimizer_updates": 0}
    write(out/"protocol.json", protocol)
    if preflight_only:
        print({"panels": [row["step"] for row in selected], "threshold_ms": threshold}, flush=True)
        return

    model = pilot.Endpoint(CLASSES).eval()
    state = torch.load(prior/"escape.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    initial = model_digest(model)
    model.to(device)
    fixed = {row["step"]: prepare(rows["escape"],row,device) for row in selected}

    def timed(values):
        model.zero_grad(set_to_none=True)
        torch.cuda.synchronize(device)
        begin = perf_counter()
        run_step(model,values)
        torch.cuda.synchronize(device)
        return (perf_counter()-begin)*1000

    first_seen, results = set(), []
    for row in selected:
        index = row["step"]
        arms = ARMS if index%2==0 else ARMS[::-1]
        cold = {}
        for arm in arms:
            width = row[f"{arm}_width"]
            if width not in first_seen:
                cold[arm] = timed(fixed[index][arm])
                first_seen.add(width)
        results.append({**row, "cold_shape_ms": cold})
    for row in results:
        index = row["step"]
        values = fixed[index]
        row["checks"] = check(model,values,row)
        row["rounds"] = {arm: [] for arm in ARMS}
        row["warmup"] = {arm: [] for arm in ARMS}
        for round_number in range(HOT+WARMUP):
            order = ARMS if (index+round_number)%2==0 else ARMS[::-1]
            for arm in order:
                key = "warmup" if round_number<WARMUP else "rounds"
                row[key][arm].append(timed(values[arm]))
        row["medians_ms"] = {name:median(row["rounds"][name]) for name in ARMS}

    weighted = {arm:sum(row["medians_ms"][arm]*row["weight"] for row in results)/count for arm in ARMS}
    receipt = {"panels": results, "weighted_ms": weighted, "threshold_ms": threshold,
               "wall_lower_bound_s": weighted["aligned"]*count/1000,
               "width_effect": weighted["aligned"] <= .95*weighted["natural"],
               "pure_forward_backward_has_room": weighted["aligned"] <= threshold,
               "optimizer_updates": 0, "profile": {}, "protocol_sha256": sha(out/"protocol.json")}
    write(out/"timing.json", receipt)
    popular = max(selected,key=lambda row:row["n"])["aligned_width"]
    middle = [row["step"] for row in selected if row["aligned_width"]==popular]
    focus = middle[len(middle)//2]
    receipt["profile_step"] = focus
    for arm in ARMS:
        try:
            model.zero_grad(set_to_none=True)
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                   torch.profiler.ProfilerActivity.CUDA]) as prof:
                run_step(model,fixed[focus][arm])
                torch.cuda.synchronize(device)
            path = out/f"profile-{arm}.json"
            prof.export_chrome_trace(str(path))
            receipt["profile"][arm] = kernel_receipt(path)
        except (RuntimeError,ValueError) as error:
            receipt["profile"][arm] = {"error": str(error)}
    assert model_digest(model)==initial
    receipt["weight_values_unchanged"] = True
    write(out/"report.json", receipt)
    print(weighted,"threshold_ms",threshold,"has_room",receipt["pure_forward_backward_has_room"],
          "width_effect",receipt["width_effect"],flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,required=True)
    parser.add_argument("--cpu",type=int,required=True)
    parser.add_argument("--preflight-only",action="store_true")
    args = parser.parse_args()
    psutil.Process().cpu_affinity([args.cpu])
    flow.roles.source.history.configure_cpu()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    run(args.run,preflight_only=args.preflight_only)
