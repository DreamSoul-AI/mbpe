"""Train matched dense and rank-5 BPE-80 flow generators on the CPU pilot budget."""

import argparse
from contextlib import nullcontext
from copy import deepcopy
from hashlib import sha256
from itertools import islice
from pathlib import Path
from time import perf_counter

import numpy as np
import psutil
import torch
from torch.nn import functional as F
from torch.utils.flop_counter import FlopCounterMode

import cifar10_bpe80_lowrank_head as prior
import cifar10_discrete_fm_budget as flow
from cifar10_bpe80_lowrank_opt import roundtrip
from cifar10_fm_compute import CompleteBudget
from cifar10_fm_cost_ledger import read, sha
from cifar10_fm_length_template import PLAN, save
from cifar10_fm_sample_shards import generate


TARGET = 2**36
SECTION = "### 秩 5 与主干联合训练的首档配对"
MODELS = ("init-dense","init-rank5","dense","rank5-bridge","rank5")
TIERS = ("one","two","three_or_more")
UNIT = {"dense":200304,"rank5":55104,"raw":52848}


def projection_stop(rows,kind):
    ledger = CompleteBudget(TARGET)
    for a,b in flow.groups(len(rows)):
        paid = 6144 if kind == "raw" else 2*max(len(rows[a]),len(rows[b]))
        if not ledger.fits_closer(paid*UNIT[kind]):
            break
        ledger.commit(paid*UNIT[kind])
    ledger.check()
    return {"updates":ledger.steps,"flop":ledger.total}


def initialize(seed=flow.SEED):
    torch.manual_seed(seed)
    dense = flow.pilot.Endpoint(1280)
    rank = deepcopy(dense)
    w = dense.head.weight.detach().numpy()[:,:,0].astype(np.float64)
    bias = dense.head.bias.detach().numpy().astype(np.float64)
    u,s,v = np.linalg.svd(w,full_matrices=False)
    root = np.sqrt(s[:5])
    with torch.no_grad():
        rank.head = prior.projection((u[:,:5]*root,root[:,None]*v[:5],bias))
    assert all(torch.equal(t,rank.state_dict()[k]) for k,t in dense.state_dict().items() if not k.startswith("head."))
    return dense,rank


def digest(t):
    return sha256(t.detach().contiguous().numpy().tobytes()).hexdigest()


def train(model,rows,steps,kind,bridge):
    opt = torch.optim.AdamW(model.parameters(),lr=.001)
    rng = torch.Generator().manual_seed(flow.SEED+1)
    ledger, trace = 0,[]
    probe = None
    retained = None
    trunk = {k:digest(v) for k,v in model.state_dict().items() if not k.startswith("head.")}
    names = {"input":model.input,"body":model.body}
    if kind == "dense":
        names["head"] = model.head
    else:
        names.update(head_in=model.head[0],head_out=model.head[1])
    seen = {}
    hooks = [layer.register_forward_hook(lambda _,ins,out,k=name:seen.update({k:(list(ins[0].shape),list(out.shape))}))
             for name,layer in names.items()]
    started = perf_counter()
    for i,pair in enumerate(islice(flow.groups(len(rows)),steps),start=1):
        count = [len(rows[j]) for j in pair]
        width = max(count)
        target = torch.full((2,width),-100,dtype=torch.long)
        for j,r in enumerate(pair):
            target[j,:count[j]] = torch.from_numpy(rows[r].astype(np.int64))
        time = torch.rand(2,generator=rng)
        noise = flow.pilot.transition(target,time,1280,rng)
        seen.clear()
        opt.zero_grad(set_to_none=True)
        context = FlopCounterMode(display=False) if i==1 else nullcontext()
        with context as meter:
            logits = model(noise,time,target!=-100)
            loss = F.cross_entropy(logits,target)
            assert logits.shape==(2,1280,width) and torch.isfinite(loss)
            loss.backward()
        layer_cost = {}
        for name,layer in names.items():
            source,destination = seen[name]
            assert source == [2,layer.in_channels,width] and destination == [2,layer.out_channels,width]
            layer_cost[name] = 6*2*width*layer.weight.numel()
        work = sum(layer_cost.values())
        assert work == 2*width*UNIT[kind]
        if i == 1:
            actual = sum(v for k,v in meter.get_flop_counts()["Global"].items() if "convolution" in str(k))
            assert actual == work
            assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
            probe = {"actual_conv":actual,"formula_conv":work,"shapes":dict(seen),"all_grads_finite":True}
        opt.step()
        ledger += work
        trace.append({"step":i,"pair":pair.tolist(),"width":width,"active":count,"paid":2*width,
                      "logits":2*width*1280,"conv":work,"conv_layers":layer_cost,"cumulative":ledger,
                      "noise":digest(noise),"time":time.tolist(),"loss":float(loss.detach())})
        if i==bridge:
            retained={k:v.detach().clone() for k,v in model.state_dict().items()}
    for hook in hooks:
        hook.remove()
    assert all(digest(model.state_dict()[k])!=v for k,v in trunk.items())
    info = {"trace":trace,"first_step_probe":probe,"seconds":perf_counter()-started,"work":ledger,
            "valid_tokens":sum(sum(r["active"]) for r in trace),"paid_positions":sum(r["paid"] for r in trace),
            "logit_elements":sum(r["logits"] for r in trace),"trunk_parameter_tensors_updated":len(trunk)}
    return info,retained


def prepare():
    previous = read(prior.PREVIOUS/"protocol.json")
    verified = read(prior.PREVIOUS.parent/"audit/main-readback.json")
    ledger = prior.PREVIOUS/"position-ledger.npz"
    assert not previous["formal_data_read"] and sha(ledger)==verified["sha256"]["run/position-ledger.npz"]
    codec = read(prior.CODEC/"report.json")
    assert codec["fit80_sha256"]==sha(prior.CODEC/"fit80-bpe.json")
    words = [bytes.fromhex(w) for w in codec["fit80_words"]]
    fit = prior.inputs("fit",previous)
    roundtrip(fit,words,previous["fit_identities"])
    assert sha256(np.concatenate(fit).astype("<u2").tobytes()).hexdigest()==codec["fit80_id_payload_sha256"]
    with np.load(ledger,allow_pickle=False) as f:
        pairs = f["fit_pairs"]
    np.testing.assert_array_equal(pairs,np.stack(list(islice(flow.groups(80),len(pairs)))))
    return previous,codec,words,fit


@torch.inference_mode()
def evaluate(models,dev,words,out):
    widths = np.asarray(list(map(len,words)))
    reach = flow.pilot.reachability(widths,max(map(len,dev)))
    n = len(dev)
    values = np.empty((3,n,len(models),2))
    by_tier = np.empty((3,n,len(models),3))
    tiers = np.stack([np.bincount(np.minimum(widths[row],3)-1,minlength=3) for row in dev])
    for phase in range(3):
        for batch,x,time,target,mask in prior.noisy_pairs(dev,1,phase):
            active = [int(s) for s in mask.sum(1)]
            allowed = [prior.legal_support(dev[2*batch+i],widths,reach) for i in range(2)]
            for j,model in enumerate(models):
                scores = model(x,time,mask)
                for i,length in enumerate(active):
                    identity = 2*batch+i
                    y = target[i,:length]
                    z = scores[i,:,:length].T
                    selected = z.gather(1,y[:,None])[:,0]
                    ce = z.logsumexp(1)-selected
                    constraint_ce = z.masked_fill(~allowed[i],-torch.inf).logsumexp(1)-selected
                    values[phase,identity,j] = [float(ce.double().sum()),float(constraint_ce.double().sum())]
                    by_tier[phase,identity,j] = np.bincount(np.minimum(widths[y.numpy()],3)-1,weights=ce.numpy(),minlength=3)
    counts = tiers.sum(1)
    np.savez_compressed(out/"per-image.npz",sums=values,active=counts,tier_ce=by_tier,tier_counts=tiers)
    picks = np.random.default_rng(prior.BOOT_SEED).integers(n,size=(prior.NBOOT,n))
    den = counts[picks].sum(1)
    diffs = {}
    for label,a,b in (("equal_flop",4,2),("equal_updates",3,2),("more_updates_rank5",4,3),("initial",1,0)):
        delta = values[:,:,a]-values[:,:,b]
        u95 = np.quantile(delta[:,picks].sum(2)/den[None,:,None],.95,axis=1)
        diffs[label] = {"delta":(delta.sum(1)/counts.sum()).tolist(),"upper95":u95.tolist(),
            "tier_ce_delta":((by_tier[:,:,a]-by_tier[:,:,b]).sum(1)/tiers.sum(0)).tolist()}
    gate = np.asarray(diffs["equal_flop"]["upper95"])
    return {"absolute":dict(zip(MODELS,(values.sum(1)/counts.sum()).transpose(1,0,2).tolist(),strict=True)),
            "comparisons":diffs,"passed":bool((gate[:,0]<=prior.MARGIN).all() and gate[-1,1]<=prior.MARGIN),
            "verified_legal_targets":3*int(counts.sum()),"targets_per_image":counts.tolist()}


def compression(rows,words,ids,pairs):
    widths = np.asarray(list(map(len,words)))
    altered = [np.asarray([a for j in row for a in (words[j] if widths[j]>=3 else (j,))],dtype="<u2") for row in rows]
    roundtrip(altered,words,ids)
    lengths = np.asarray(list(map(len,rows)))
    changed = np.asarray(list(map(len,altered)))
    tiers = np.zeros((3,2),dtype=np.int64)
    for i in pairs.ravel():
        spans = widths[rows[i]]
        bins = np.minimum(spans,3)-1
        tiers[:,0] += np.bincount(bins,minlength=3)
        tiers[:,1] += np.bincount(bins,weights=spans,minlength=3).astype(np.int64)
    return {"tiers":dict(zip(TIERS,tiers.tolist(),strict=True)),"source_bytes":len(pairs)*6144,
            "original_active":int(lengths[pairs].sum()),"expanded_active":int(changed[pairs].sum()),
            "original_paid":int(2*lengths[pairs].max(1).sum()),"expanded_paid":int(2*changed[pairs].max(1).sum()),
            "images_roundtrip":len(altered)},altered


@torch.inference_mode()
def samples(dense,rank,words,out):
    manifest = read(prior.SAMPLE_MANIFEST)
    assert not manifest["reference_or_formal_outputs_loaded"]
    identities = [{k:r[k] for k in ("identity","flow_seed","constraint_seed","bpe_length")} for r in manifest["pairs"][:2]]
    widths = np.asarray(list(map(len,words)))
    reach = flow.pilot.reachability(widths,max(k["bpe_length"] for k in identities))
    results = {}
    for name,model in (("dense",dense),("rank5",rank)):
        results[name] = []
        for i,key in enumerate(identities):
            status,ids,free,rgb = generate(model,words,reach,[key])[0]
            if status["failure"] is None:
                assert int(widths[ids].sum())==3072
                np.testing.assert_array_equal(flow.pilot.pixels(flow.pilot.pixel_rows(words,ids)),rgb)
            path = out/f"sample-{name}-{i}.npz"
            np.savez_compressed(path,ids=ids,free=free,rgb=rgb)
            results[name].append({**key,**status,"sha256":sha(path)})
    return results


def run(out,smoke):
    started = perf_counter()
    plan = out/"frozen-plan.md"
    plan.write_text(SECTION+PLAN.read_text(encoding="utf-8").split(SECTION,1)[1].split("\n### ",1)[0],encoding="utf-8")
    previous,codec,words,fit = prepare()
    budgets = {k:projection_stop(fit,k) for k in UNIT}
    assert [budgets[k]["updates"] for k in UNIT]==[61,221,212]
    initial_dense,initial_rank = initialize()
    dense,rank = deepcopy(initial_dense),deepcopy(initial_rank)
    n = 2 if smoke else budgets["dense"]["updates"]
    m = 2 if smoke else budgets["rank5"]["updates"]
    d,_ = train(dense,fit,n,"dense",bridge=-1)
    r,bridge = train(rank,fit,m,"rank5",bridge=n)
    assert all(all(a[k]==b[k] for k in ("pair","active","width","noise","time")) for a,b in zip(d["trace"],r["trace"][:n],strict=True))
    save(out/"training.json",{"dense":d,"rank5":r,"budget":budgets,"smoke":smoke,"device":"cpu","paired_steps":n,
         "formal_data_read":False})
    if smoke:
        save(out/"report.json",{"smoke":True,"both_trunks_updated":True,"paired_steps":n,"elapsed_s":perf_counter()-started})
        return
    assert d["work"]==budgets["dense"]["flop"] and r["work"]==budgets["rank5"]["flop"]
    middle=deepcopy(initial_rank)
    middle.load_state_dict(bridge,strict=True)
    models = [initial_dense,initial_rank,dense,middle,rank]
    states = out/"states.pt"
    torch.save({k:v.state_dict() for k,v in zip(MODELS,models,strict=True)},states)
    frozen = sha(states)
    dev = prior.inputs("dev",previous)
    roundtrip(dev,words,previous["dev_identities"])
    metrics=evaluate([v.eval() for v in models],dev,words,out)
    packed = {}
    report_comp = {}
    for label,rows,ids,pairs in (("fit",fit,previous["fit_identities"],np.stack(list(islice(flow.groups(80),61)))),
                               ("dev",dev,previous["dev_identities"],np.arange(20).reshape(-1,2))):
        report_comp[label],changed = compression(rows,words,ids,pairs)
        packed.update({f"{label}_ids":np.concatenate(changed),f"{label}_lengths":np.asarray(list(map(len,changed)))})
    np.savez_compressed(out/"expanded-long-tokens.npz",**packed)
    generated = samples(dense,rank,words,out) if metrics["passed"] else None
    assert sha(states)==frozen
    save(out/"protocol.json",{"source":sha(Path(__file__)),"frozen_plan":sha(plan),"model_sha256":frozen,
        "previous_protocol_sha256":sha(prior.PREVIOUS/"protocol.json"),"vocabulary_sha256":codec["fit80_sha256"],
        "fit_identities":previous["fit_identities"],"dev_identities":previous["dev_identities"],"formal_data_read":False})
    save(out/"report.json",{"smoke":False,"device":"cpu","metrics":metrics,"compression":report_comp,"generated":generated,
        "deploy_per_paid_position":{"dense_head_forward":61440,"rank5_head_forward":13040,"logits":1280},
        "elapsed_s":perf_counter()-started,"formal_data_read":False})
    print("Joint rank-5 gate",metrics["passed"],flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--smoke",action="store_true")
    args = parser.parse_args()
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    args.out.mkdir(parents=True,exist_ok=False)
    run(args.out,args.smoke)
