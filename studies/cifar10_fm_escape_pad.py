"""Test one fixed CUDA-training width alignment without restarting training."""

import argparse
from pathlib import Path
from statistics import median

import numpy as np
import psutil
import torch
from torch.nn import functional as F
from torch.utils.flop_counter import FlopCounterMode

from cifar10_bpe80_factor512 import target_batch
from cifar10_fm_compute import CompleteBudget
from cifar10_fm_escape_cuda import ROOT, assets, require_plan
from cifar10_fm_escape_sample import CLASSES, pilot, read, sha
import cifar10_discrete_fm_budget as flow


ALIGN = 256


def aligned(width):
    return (width + ALIGN - 1)//ALIGN*ALIGN


def account(trace, model):
    batches = []
    ledger = CompleteBudget(flow.BUDGET)
    next_work = None
    for item in trace:
        width = max(item["active_lengths"])
        natural = flow.cost(model, 2*width)
        assert item["conv_train_flop"] == natural
        paid = 2*aligned(width)
        proposed = flow.cost(model, paid)
        work = sum(proposed.values())
        if next_work is None:
            if ledger.fits_closer(work):
                ledger.commit(work)
            else:
                next_work = work
        batches.append({"pair": item["fit_indices"], "active": sum(item["active_lengths"]),
                        "natural_width": width, "aligned_width": paid//2,
                        "natural_flop": sum(natural.values()), "aligned_flop": work,
                        "aligned_layers": proposed})
    ledger.check()
    assert next_work is not None
    return batches, {"updates": ledger.steps, "flop": ledger.total, "next_work": next_work}


def forward_backward(model, state, target, time):
    active = target != -100
    outputs = {}

    def capture(name):
        def save(value):
            outputs[name] = value
            value.retain_grad()
        return save

    save_embedding, save_hidden = capture("embedding"), capture("hidden")
    hooks = [model.embedding.register_forward_hook(lambda _, ins, out: save_embedding(out)),
             model.head.register_forward_pre_hook(lambda _, ins: save_hidden(ins[0]))]
    model.zero_grad(set_to_none=True)
    try:
        with FlopCounterMode(display=False) as counter:
            logits = model(state, time, active)
            logits.retain_grad()
            loss = F.cross_entropy(logits, target)
            loss.backward()
    finally:
        for hook in hooks:
            hook.remove()
    assert logits.shape == (2, CLASSES, target.shape[1])
    assert torch.count_nonzero(outputs["embedding"].grad[~active]) == 0
    assert torch.count_nonzero(outputs["hidden"].transpose(1,2)[~active]) == 0
    assert torch.count_nonzero(outputs["hidden"].grad.transpose(1,2)[~active]) == 0
    assert torch.count_nonzero(logits.grad.transpose(1,2)[~active]) == 0
    assert torch.count_nonzero(model.embedding.weight.grad[CLASSES]) == 0
    with torch.no_grad():
        perturbed = model(state.masked_fill(~active, 456789), time, active)
        torch.testing.assert_close(perturbed, logits, atol=0, rtol=0)
    return {"loss": loss.detach(), "logits": logits.detach().transpose(1,2)[active],
            "logit_grad": logits.grad.detach().transpose(1,2)[active],
            "embedding_grad": outputs["embedding"].grad.detach()[active],
            "params": [p.grad.detach().clone() for p in model.parameters()],
            "flop": counter.get_total_flops(), "padding_rows": int((~active).sum())}


def probe(model, rows, item, index):
    target = target_batch(rows, item["pair"])
    rng = torch.Generator().manual_seed(flow.SEED+1+index)
    time = torch.rand(2,generator=rng)
    state = pilot.transition(target, time, CLASSES, rng)
    extra = item["aligned_width"] - target.shape[1]
    target_pad = F.pad(target, (0,extra), value=-100)
    state_pad = F.pad(state, (0,extra), value=987654)
    assert torch.equal(target_pad[:, :target.shape[1]], target)
    assert torch.equal(state_pad[:, :state.shape[1]], state)
    assert bool((target_pad[:, target.shape[1]:] == -100).all())
    natural = forward_backward(model, state, target, time)
    rounded = forward_backward(model, state_pad, target_pad, time)
    assert natural["flop"] == item["natural_flop"] and rounded["flop"] == item["aligned_flop"]
    assert rounded["padding_rows"] == natural["padding_rows"]+2*extra
    differences = {}
    for name in ("loss", "logits", "logit_grad", "embedding_grad", "params"):
        a,b = (natural[name], rounded[name])
        torch.testing.assert_close(a,b,atol=1e-6,rtol=1e-5)
        pairs = zip(a,b,strict=True) if name=="params" else [(a,b)]
        differences[name] = max(float((x-y).abs().max()) for x,y in pairs)
    return {"batch": index, "pair": item["pair"], "widths": [target.shape[1],target_pad.shape[1]],
            "padding_rows": [natural["padding_rows"],rounded["padding_rows"]],
            "measured_conv_flop": [natural["flop"],rounded["flop"]], "max_abs_delta": differences,
            "verified_param_tensors": len(natural["params"]), "pad_grad_zero_and_tail_invariant": True}


def inference_bound(generation):
    per_identity = {}
    for row in generation["samples"]:
        arm = {}
        for name in ("raw","escape"):
            arm[name] = [r["total_s"]-r["constraint_s"] for r in row[name]["rounds"]]
            assert all(value > 0 for value in arm[name])
        per_identity[row["identity"]] = arm
    raw, escape = (median(median(r[name]) for r in per_identity.values()) for name in ("raw","escape"))
    return {"per_identity_zero_projection_s": per_identity, "raw_s": raw, "escape_floor_s": escape,
            "floor_ratio": escape/raw, "required_s": .9*raw, "projection_only_has_room": escape<=.9*raw}


def run(out):
    plan, _, arms, _, _, _, _, _ = assets()
    previous = ROOT/"verified"
    original = read(previous/"report.json")
    weights = previous/"escape.pt"
    assert sha(weights) == original["train"]["escape"]["model_sha256"]
    trace = read(previous/"escape-trace.json")
    require_plan(trace, plan["arms"]["escape"], original["train"]["escape"]["work"])
    saved = torch.load(weights, map_location="cpu", weights_only=True)
    model = pilot.Endpoint(CLASSES).eval()
    # This historical engineering checkpoint has the model state only.
    model.load_state_dict(saved, strict=True)
    optimizer_on_disk = "optimizer" in saved
    steps, cutoff = account(trace, model)
    assert len(steps) == 271
    full_raw = len(steps)*sum(flow.cost(model,2*pilot.SIZE).values())
    natural = sum(row["natural_flop"] for row in steps)
    rounded = sum(row["aligned_flop"] for row in steps)
    widths = [row["natural_width"] for row in steps]
    new_widths = [row["aligned_width"] for row in steps]
    raw_updates = original["train"]["raw"]["updates"]
    savings = 1-rounded/full_raw
    budget_gate = savings >= .15 and cutoff["updates"] >= 1.15*raw_updates and max(new_widths)<=pilot.SIZE
    first_exact = next((i for i,w in enumerate(widths) if w%ALIGN==0), None)
    probes = sorted({0, widths.index(min(widths)), widths.index(max(widths))} |
                    ({first_exact} if first_exact is not None else set()))
    rows = [probe(model,arms["escape"],steps[index],index) for index in probes]
    peak_sizes = {}
    for name,width in (("raw",pilot.SIZE),("natural",max(widths)),("aligned",max(new_widths))):
        # Geometry only: logits, one dense logit gradient and one hidden tensor.
        peak_sizes[name] = {"logits_fp32": 2*width*CLASSES*4,
                            "logits_grad_fp32": 2*width*CLASSES*4,
                            "hidden_fp32": 2*width*pilot.WIDTH*4}
    report = {"alignment": ALIGN, "physical_batches": steps, "natural_widths": sorted(set(widths)),
              "aligned_widths": sorted(set(new_widths)), "cutoff": cutoff, "raw_updates": raw_updates,
              "same_step_raw_flop": full_raw, "same_step_natural_flop": natural, "same_step_aligned_flop": rounded,
              "aligned_saving_vs_raw": savings, "budget_gate": budget_gate,
              "natural_paid": 2*sum(widths), "aligned_paid": 2*sum(new_widths),
              "peak_explicit_tensor_bytes": peak_sizes, "probes": rows,
              "optimizer_state_in_weights": optimizer_on_disk, "weights_keys": list(saved),
              "weighted_wall_s_per_step_to_match_raw": original["train"]["raw"]["wall_s"]/cutoff["updates"],
              "inference": inference_bound(original["generation"]),
              "device": "cpu", "gpu_run": False, "optimizer_updates": 0, "reference_loaded": False,
              "parent_report_sha256": sha(previous/"report.json"), "weights_sha256": sha(weights)}
    flow.roles.source.write_result(out/"report.json", report)
    print({"budget_gate": budget_gate, "updates": cutoff["updates"], "saving": savings,
           "same_run_adamw": optimizer_on_disk, "projection_only_has_room":
           report["inference"]["projection_only_has_room"]}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--cpu", type=int, required=True)
    args = parser.parse_args()
    psutil.Process().cpu_affinity([args.cpu])
    flow.roles.source.history.configure_cpu()
    run(args.run)
