"""Distill the frozen full BPE-80 readout into its affordable rank-5 factorization."""

import argparse
from copy import deepcopy
from hashlib import sha256
import math
from pathlib import Path
from time import perf_counter

import numpy as np
import psutil
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.flop_counter import FlopCounterMode

import cifar10_bpe80_lowrank_head as prior
from cifar10_fm_cost_ledger import read, sha
from cifar10_fm_length_template import PLAN, save
from cifar10_fm_sample_shards import generate


OLD = Path("tmp/2026-12-07-cifar-bpe-lowrank/run")
SECTION = "### 冻结真实隐藏上的秩 5 直接优化"
SEED, EPOCHS, BATCH = 29120806,12,2048
LR, FLOOR = .003,.0003
LABELS = ("teacher","initial_rank5","optimized_rank5","matched_dense","final_dense")
CLASSES,WIDTH,RANK = 1280,24,5
TEACHER_FLOP = 2*WIDTH*CLASSES
RANK_FLOP = 4*WIDTH*RANK+6*RANK*CLASSES
DENSE_FLOP = 4*WIDTH*CLASSES


def make_heads(parts, weight, bias):
    left,right,rank_bias = parts
    with torch.no_grad():
        teacher = nn.Linear(WIDTH,CLASSES)
        teacher.weight.copy_(torch.from_numpy(weight))
        teacher.bias.copy_(torch.from_numpy(bias))
        teacher.requires_grad_(False)
        low = nn.Sequential(nn.Linear(WIDTH,RANK,bias=False),nn.Linear(RANK,CLASSES))
        low[0].weight.copy_(torch.from_numpy(right))
        low[1].weight.copy_(torch.from_numpy(left))
        low[1].bias.copy_(torch.from_numpy(rank_bias))
        dense = nn.Linear(WIDTH,CLASSES)
        dense.weight.copy_(low[1].weight@low[0].weight)
        dense.bias.copy_(low[1].bias)
    return teacher,low,dense


def weights(head):
    if isinstance(head,nn.Sequential):
        return {"right":head[0].weight.detach().numpy().copy(),"left":head[1].weight.detach().numpy().copy(),
                "bias":head[1].bias.detach().numpy().copy()}
    return {"weight":head.weight.detach().numpy().copy(),"bias":head.bias.detach().numpy().copy()}


def roundtrip(rows,words,ids):
    y,x,c = np.indices((32,32,3))
    address = 12*(16*(y//2)+x//2)+6*(y%2)+3*(x%2)+c
    assert len(set(words)) == CLASSES and words[:256] == [bytes([i]) for i in range(256)]
    for row,identity in zip(rows,ids,strict=True):
        stream = np.frombuffer(b"".join(words[i] for i in row),dtype=np.uint8)
        assert len(stream)==3072 and sha256(stream[address].tobytes()).hexdigest()==identity


@torch.inference_mode()
def fitting_panel(model,rows):
    states,hidden = [],[]
    for phase in range(len(prior.PHASES)):
        block,noise = [],[]
        for _,x,t,_,mask in prior.noisy_pairs(rows,0,phase):
            block.append(model.hidden(x,t,mask).transpose(1,2)[mask].numpy())
            noise.append(x[mask].numpy().astype("<u2"))
        hidden.append(np.concatenate(block))
        states.append(np.concatenate(noise))
    return np.stack(hidden),np.stack(states)


def step(head,opt,h,y,tlog,lr):
    opt.param_groups[0]["lr"] = lr
    opt.zero_grad(set_to_none=True)
    logq = F.log_softmax(head(h),dim=-1)
    per = (tlog.exp()*(tlog-logq)).sum(dim=-1)
    ce = -logq.detach().gather(1,y[:,None])[:,0]
    loss = per.mean()
    if not torch.isfinite(loss):
        raise FloatingPointError("Nonfinite teacher KL")
    loss.backward()
    opt.step()
    return per.detach().numpy(),ce.numpy()


def optimize(hidden,targets,teacher,low,dense,out):
    started = perf_counter()
    h = torch.from_numpy(hidden.reshape(-1,WIDTH))
    size = hidden.shape[1]
    target = torch.from_numpy(np.tile(targets,len(prior.PHASES)).astype(np.int64))
    opts = [torch.optim.Adam(branch.parameters(),lr=LR) for branch in (low,dense)]
    updates = EPOCHS*math.ceil(len(h)/BATCH)
    matched_cap = EPOCHS*len(h)*(TEACHER_FLOP+RANK_FLOP)
    same_budget = deepcopy(dense)
    same_step = 0
    step_id = 0
    used = 0
    rng = np.random.default_rng(SEED)
    curve = []
    schedules, charges = [],[]
    for epoch in range(EPOCHS):
        order = rng.permutation(len(h)).astype(np.int32)
        schedules.append(order)
        running = np.zeros((2,3,2),dtype=np.float64)
        seen = np.zeros(3,dtype=np.int64)
        for start in range(0,len(h),BATCH):
            ix = order[start:start+BATCH].astype(np.int64)
            lr = FLOOR+(LR-FLOOR)*.5*(1+math.cos(math.pi*step_id/(updates-1)))
            h_batch = h[ix]
            y = target[ix]
            phase = ix//size
            seen += np.bincount(phase,minlength=3)
            with torch.no_grad():
                tlog = F.log_softmax(teacher(h_batch),dim=-1)
            if step_id == 0:
                np.savez(out/"first-batch.npz",hidden=h_batch.numpy(),targets=y.numpy(),indices=ix,
                         **{f"before_{j}_{k}":v for j,branch in enumerate((low,dense)) for k,v in weights(branch).items()})
            for j,(branch,opt) in enumerate(zip((low,dense),opts,strict=True)):
                if step_id == 0:
                    with FlopCounterMode(display=False) as probe:
                        per,ce = step(branch,opt,h_batch,y,tlog,lr)
                    observed = sum(n for op,n in probe.get_flop_counts()["Global"].items() if "mm" in str(op))
                    assert observed == len(ix)*(RANK_FLOP if j==0 else DENSE_FLOP)
                    charges.append(observed)
                else:
                    per,ce = step(branch,opt,h_batch,y,tlog,lr)
                running[j,:,0] += np.bincount(phase,weights=ce,minlength=3)
                running[j,:,1] += np.bincount(phase,weights=per,minlength=3)
            used += len(ix)
            step_id += 1
            if used*(TEACHER_FLOP+DENSE_FLOP)<=matched_cap:
                same_budget.load_state_dict(dense.state_dict())
                same_step = step_id
                same_seen = used
            if step_id == 1:
                np.savez(out/"first-step.npz",**{f"after_{j}_{k}":v for j,branch in enumerate((low,dense)) for k,v in weights(branch).items()})
        assert np.all(seen==size)
        row = {"epoch":epoch+1,"steps":step_id,"lr":lr,"online_ce_and_kl":(running/seen[None,:,None]).tolist(),
               "elapsed_s":perf_counter()-started}
        curve.append(row)
        print("Completed epoch",epoch+1,"steps",step_id,"online KL rank/dense",(running[:,:,1]/seen).tolist(),flush=True)
        save(out/f"epoch-{epoch+1:02d}.json",row)
    assert step_id == updates and used == EPOCHS*len(h) and 0 < same_step < step_id
    save(out/"curve.json",curve)
    np.savez_compressed(out/"train-order.npz",indices=np.stack(schedules))
    cost = {"steps":updates,"epochs":EPOCHS,"valid_tokens_each":used,"teacher_per_token":TEACHER_FLOP,
            "low_head_per_token":RANK_FLOP,"dense_head_per_token":DENSE_FLOP,"first_batch_actual_head_flop":charges,
            "rank_work":matched_cap,"dense_work":used*(TEACHER_FLOP+DENSE_FLOP),
            "dense_matched":{"steps":same_step,"tokens":same_seen,"work":same_seen*(TEACHER_FLOP+DENSE_FLOP)},
            "logit_elements_each":used*CLASSES,"bottleneck_elements_rank":used*RANK,
            "training_seconds":perf_counter()-started}
    return same_budget,cost,curve


@torch.inference_mode()
def assess(hidden,rows,heads,widths,reach,out,role):
    counts = np.asarray(list(map(len,rows)))
    starts = np.r_[0,np.cumsum(counts)]
    sums = np.zeros((3,len(rows),len(heads),3))
    for i,row in enumerate(rows):
        allowed = prior.legal_support(row,widths,reach)
        y = torch.from_numpy(row.astype(np.int64))
        for phase in range(3):
            h = torch.from_numpy(hidden[phase,starts[i]:starts[i+1]])
            logits = heads[0](h)
            base = F.log_softmax(logits,dim=1)
            for j,head in enumerate(heads):
                sums[phase,i,j] = prior.losses(logits if j==0 else head(h),y,base,allowed)
    np.savez_compressed(out/f"{role}-per-image.npz",sums=sums,active=counts)
    picks = np.random.default_rng(prior.BOOT_SEED).integers(len(rows),size=(prior.NBOOT,len(rows)))
    den = counts[picks].sum(axis=1)
    report = {}
    for j,label in enumerate(LABELS):
        delta = sums[:,:,j,:]-sums[:,:,0,:]
        upper = np.quantile(delta[:,picks,:].sum(2)/den[None,:,None],.95,axis=1)
        report[label] = {"absolute":(sums[:,:,j].sum(1)/counts.sum()).tolist(),"delta":(delta.sum(1)/counts.sum()).tolist(),
                         "upper95":upper.tolist(),"passed":bool((upper<=prior.MARGIN).all())}
    return report


@torch.inference_mode()
def followup(model,low,words,widths,reach,out):
    updated = deepcopy(model)
    p = weights(low)
    updated.head = prior.projection((p["left"],p["right"],p["bias"]))
    manifest = read(prior.SAMPLE_MANIFEST)
    keys = [{k:r[k] for k in ("identity","flow_seed","constraint_seed","bpe_length")} for r in manifest["pairs"][:2]]
    results = {}
    for label,branch in (("teacher",model),("optimized_rank5",updated)):
        results[label] = []
        for i,key in enumerate(keys):
            status,ids,free,rgb = generate(branch,words,reach,[key])[0]
            if status["failure"] is None:
                scan = prior.pilot.pixel_rows(words,ids)
                np.testing.assert_array_equal(prior.pilot.pixels(scan),rgb)
                assert int(widths[ids].sum()) == 3072
            path = out/f"sample-{label}-{i}.npz"
            np.savez_compressed(path,ids=ids,free=free,rgb=rgb)
            results[label].append({**key,**status,"path":str(path),"sha256":sha(path)})
    return results


def run(out):
    started = perf_counter()
    frozen = out/"frozen-plan.md"
    frozen.write_text(SECTION+PLAN.read_text(encoding="utf-8").split(SECTION,1)[1].split("\n### ",1)[0],encoding="utf-8")
    old = read(OLD/"protocol.json")
    audit = read(OLD.parent/"audit/main-readback.json")
    earlier = read(prior.PREVIOUS/"protocol.json")
    assert not old["formal_data_read"] and old["factor_freeze_sha256"] == audit["run_hashes"]["factors.npz"] == sha(OLD/"factors.npz")
    assert old["previous_protocol_sha256"] == sha(prior.PREVIOUS/"protocol.json")
    words = [bytes.fromhex(w) for w in read(prior.CODEC/"report.json")["fit80_words"]]
    widths = np.asarray(list(map(len,words)))
    model,checkpoint,meta = prior.load_model(earlier,words)
    assert checkpoint == old["checkpoint_sha256"] and meta["vocabulary_sha256"] == old["vocabulary_sha256"]
    assert tuple(old["phases"]) == prior.PHASES and old["rank"]==RANK and old["margin"]==prior.MARGIN
    with np.load(OLD/"factors.npz",allow_pickle=False) as archive:
        weight,bias = archive["weight"],archive["bias"]
        parts = tuple(archive[f"covariance5_{k}"] for k in ("left","right","bias"))
    np.testing.assert_array_equal(model.head.weight.detach().numpy()[:,:,0],weight)
    np.testing.assert_array_equal(model.head.bias.detach().numpy(),bias)
    fit = prior.inputs("fit",earlier)
    roundtrip(fit,words,old["fit_identities"])
    fit_targets = np.concatenate(fit).astype("<u2")
    assert sha256(fit_targets.tobytes()).hexdigest() == meta["fit_id_payload_sha256"]
    fit_h,noise = fitting_panel(model,fit)
    save(out/"noise-identity.json",{"fit_noise_sha256":sha256(noise.tobytes()).hexdigest(),
        "fit_hidden_sha256":sha256(fit_h.tobytes()).hexdigest(),"target_sha256":sha256(fit_targets.tobytes()).hexdigest()})
    teacher,low,dense = make_heads(parts,weight,bias)
    initial = deepcopy(low)
    matched,cost,curve = optimize(fit_h,fit_targets,teacher,low,dense,out)
    heads = (teacher,initial,low,matched,dense)
    path = out/"heads.npz"
    np.savez_compressed(path,**{f"{label}_{k}":v for label,head in zip(LABELS,heads,strict=True) for k,v in weights(head).items()})
    freeze_sha = sha(path)
    reach = prior.pilot.reachability(widths,3072)
    fit_report = assess(fit_h,fit,heads,widths,reach,out,"fit")
    dev = prior.inputs("dev",earlier)
    roundtrip(dev,words,old["dev_identities"])
    assert sha(OLD/"dev-inputs.npz") == audit["run_hashes"]["dev-inputs.npz"]
    with np.load(OLD/"dev-inputs.npz",allow_pickle=False) as archive:
        dev_h = archive["hidden"]
        np.testing.assert_array_equal(archive["targets"],np.concatenate(dev))
        np.testing.assert_array_equal(archive["lengths"],list(map(len,dev)))
    dev_report = assess(dev_h,dev,heads,widths,reach,out,"dev")
    passed = fit_report["optimized_rank5"]["passed"] and dev_report["optimized_rank5"]["passed"]
    samples = followup(model,low,words,widths,reach,out) if passed else None
    assert sha(path) == freeze_sha
    save(out/"protocol.json",{"source":sha(Path(__file__)),"frozen_plan":sha(frozen),"heads_freeze_sha256":freeze_sha,
         "checkpoint_sha256":checkpoint,"prior_factors_sha256":old["factor_freeze_sha256"],
         "dev_inputs_sha256":audit["run_hashes"]["dev-inputs.npz"],"fit_identities":old["fit_identities"],
         "dev_identities":old["dev_identities"],"phases":prior.PHASES,"formal_data_read":False})
    save(out/"report.json",{"fit":fit_report,"dev":dev_report,"pass":passed,"samples":samples,"fit_cost":cost,
         "same_batch_generator_training_conv":prior.budget(),
         "deploy_head_forward_flop_per_paid_position":{"rank5":2*RANK*(WIDTH+CLASSES),"dense":TEACHER_FLOP},
         "curve_epochs":len(curve),"roundtrip":{"fit":80,"dev":20},
         "elapsed_s":perf_counter()-started,"formal_data_read":False})
    print("Optimized rank-5 gate",passed,flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.manual_seed(SEED)
    args.out.mkdir(parents=True,exist_ok=False)
    run(args.out)
