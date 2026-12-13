"""Isolate the retention geometry in the existing raw-byte flow objective."""

import argparse
from hashlib import sha256
from itertools import islice
from pathlib import Path
from time import perf_counter

import numpy as np
import psutil
import torch
from torch.nn import functional as F

import cifar10_bpe_discrete_fm as pilot
import cifar10_generation_controls as roles
from cifar10_bpe_fit_exposure import encode, table
from cifar10_fm_corruption_geometry import FIT80
from cifar10_fm_cost_ledger import FROZEN, batches, cost, read, sha


TIMES = (.25,.5,.75)
SEED = pilot.SEED
REPEATS = 16
SIZE = pilot.SIZE
ARMS = ("iid","block")
BOOT = 291203405


def inputs():
    fit, dev, identity = roles.image_roles(load_diagnostic=True)
    frozen = read(FROZEN)
    assert all(identity[k]==frozen["roles"][k] for k in ("fit","seen_diagnostic"))
    donor_indices = np.arange(80).reshape(10,8)[:,:2].ravel()
    training_indices = np.arange(80).reshape(10,8)[:,2:].ravel()
    path = FIT80/"fit80-bpe.json"
    prior = read(FIT80/"report.json")
    assert sha(path)==prior["fit80_sha256"] and prior["fit_identity"]==identity["fit"]
    tok = table(path)
    assert len(tok[1])==1280 and [word.hex() for word in tok[1]]==prior["fit80_words"]
    donor_rgb = fit[donor_indices]
    words = tok[1]
    templates = [np.asarray([len(words[i]) for i in row],dtype=np.int64) for row in encode(tok,donor_rgb)]
    assert all(w.sum()==SIZE and (w>0).all() for w in templates)
    fit_hashes = np.asarray(identity["fit"])
    partitions = {"donor":fit_hashes[donor_indices].tolist(),"train":fit_hashes[training_indices].tolist(),
                  "dev":identity["seen_diagnostic"]}
    assert len(set(sum(partitions.values(),[])))==100
    return fit[training_indices],dev,templates,partitions,path


def corrupt(clean, templates, t, seed):
    """Use a target-blind draw and share uniform replacement bytes between arms."""
    rng = np.random.Generator(np.random.PCG64(seed))
    donor = rng.integers(len(templates),size=2)
    noise = rng.integers(0,256,size=(2,SIZE),dtype=np.uint8)
    keep = np.zeros((2,2,SIZE),dtype=bool)
    for slot,index in enumerate(donor):
        spans = templates[index]
        keep[1,slot] = np.repeat(rng.random(len(spans))<t,spans)
        n = int(keep[1,slot].sum())
        keep[0,slot,rng.permutation(SIZE)[:n]] = True
    np.testing.assert_array_equal(keep[0].sum(1),keep[1].sum(1))
    corrupted = np.where(keep,clean[None],noise[None])
    collision = ((~keep)&(noise[None]==clean[None])).sum(axis=-1)
    assert np.array_equal((corrupted==clean[None]).sum(-1),keep.sum(-1)+collision)
    return corrupted,keep,donor,collision


def arrange(data, templates, schedule, times, seeds):
    keep = np.empty((2,len(seeds),2,SIZE),dtype=bool)
    states = np.empty_like(keep,dtype=np.uint8)
    donors = np.empty((len(seeds),2),dtype=np.uint8)
    collisions = np.empty(keep.shape[:-1],dtype=np.int16)
    for i,(pair,t,seed) in enumerate(zip(schedule,times,seeds,strict=True)):
        states[:,i],keep[:,i],donors[i],collisions[:,i] = corrupt(data[pair],templates,t,seed)
    return states,keep,donors,collisions


def step(model, states, target, t):
    # Even corrupted bytes occupy real, active raw-byte slots.
    return model(states,t,torch.ones_like(states,dtype=torch.bool))


def train(model, states, targets, times, updates, device):
    optimizer = torch.optim.AdamW(model.parameters(),lr=.001)
    trace = []
    start = perf_counter()
    for index in range(updates):
        optimizer.zero_grad(set_to_none=True)
        logits = step(model,states[index],targets[index],times[index])
        assert logits.shape==(2,256,SIZE)
        loss = F.cross_entropy(logits,targets[index])
        loss.backward()
        if index==0:
            assert all(torch.isfinite(p.grad).all() for p in model.parameters())
        optimizer.step()
        trace.append(float(loss.detach()))
    if device.type=="cuda":
        torch.cuda.synchronize(device)
    assert np.isfinite(trace).all()
    return trace,perf_counter()-start


@torch.inference_mode()
def evaluate(model, states, targets, times, keep):
    output = np.empty((2,len(TIMES),REPEATS,20,4),dtype=np.float64)
    for arm in range(2):
        result = []
        for index in range(len(targets)):
            logits = step(model,states[arm,index],targets[index],times[index])
            loss = F.cross_entropy(logits,targets[index],reduction="none")
            correct = logits.argmax(dim=1)==targets[index]
            replaced = ~keep[arm,index]
            result.append(torch.stack((loss.sum(dim=1), (loss*replaced).sum(dim=1),
                          correct.sum(dim=1), (correct*replaced).sum(dim=1)),dim=-1).double())
        output[arm] = torch.stack(result).cpu().numpy().reshape(len(TIMES),REPEATS,20,4)
    return output


def summarize(scores, eval_keep):
    replaced = (~eval_keep).sum(-1).reshape(2,len(TIMES),REPEATS,20)
    totals = scores.sum(axis=3)
    denominators = np.stack([np.full_like(replaced.sum(axis=2),REPEATS*SIZE),replaced.sum(axis=2)]*2,axis=-1)
    by_image = totals/denominators[None]
    metrics = ("all_nll","replaced_nll","all_acc","replaced_acc")
    board = (totals.sum(axis=3)/denominators.sum(axis=2)[None]).tolist()
    # Same image panel for both models and both eval conditions.
    primary = by_image[1:,:,1,:,1]
    train_iid,train_block = primary
    rng = np.random.Generator(np.random.PCG64(BOOT))
    boot = (rng.integers(0,2,size=(4000,10,2))+2*np.arange(10)[None,:,None]).reshape(4000,20)
    contrasts = {"eval_block_minus_iid_given_iid_train":train_iid[1]-train_iid[0],
                 "eval_block_minus_iid_given_block_train":train_block[1]-train_block[0],
                 "train_block_minus_iid_given_iid_eval":train_block[0]-train_iid[0],
                 "train_block_minus_iid_given_block_eval":train_block[1]-train_iid[1],
                 "interaction":(train_block[1]-train_iid[1])-(train_block[0]-train_iid[0])}
    effects = {}
    for name,value in contrasts.items():
        ci = np.quantile(value[boot].mean(1),[.025,.975]).tolist()
        effects[name] = {"mean":float(value.mean()),"ci95":ci,"material_direction":ci[0]>.01 or ci[1]<-.01}
    return {"by_image":by_image.tolist(),"micro_metrics":board,"metric_order":metrics,"primary":effects,
            "keep_matched_by_draw":True}


def run(out, device, updates):
    fit,dev,templates,identities,vocab = inputs()
    train_pairs = list(islice(batches(SEED,len(fit)),updates))
    eval_pairs = np.arange(len(dev)).reshape(-1,2).tolist() * (len(TIMES)*REPEATS)
    train_t = [TIMES[i%len(TIMES)] for i in range(updates)]
    eval_t = np.repeat(TIMES,REPEATS*len(dev)//2).tolist()
    train_seed = list(range(SEED+10_000,SEED+10_000+len(train_pairs)))
    eval_seed = list(range(SEED+20_000,SEED+20_000+len(eval_t)))
    x,train_keep,train_donor,train_collision = arrange(fit,templates,train_pairs,train_t,train_seed)
    y,eval_keep,eval_donor,eval_collision = arrange(dev,templates,eval_pairs,eval_t,eval_seed)
    # Changing target content or order cannot change donor choices or retention.
    changed = fit[train_pairs[0]][::-1]^255
    _,check_keep,check_donor,_ = corrupt(changed,templates,train_t[0],train_seed[0])
    np.testing.assert_array_equal(check_keep,train_keep[:,0])
    np.testing.assert_array_equal(check_donor,train_donor[0])
    assert train_collision.sum()>0 and eval_collision.sum()>0
    write = roles.source.write_result
    _,work = cost("raw",SIZE)
    per_step = sum(sum(layer.values()) for layer in work.values())
    write(out/"protocol.json",{"identities":identities,"template_widths":[s.tolist() for s in templates],
         "training_pairs":train_pairs,"eval_pairs":eval_pairs,"training_time":train_t,"eval_time":eval_t,
         "training_seed":train_seed,"eval_seed":eval_seed,"init_and_schedule_seed":SEED,"arms":ARMS,
         "frozen_protocol_sha256":sha(FROZEN),"vocab_sha256":sha(vocab),"implementation_sha256":sha(Path(__file__)),
         "endpoint_sha256":sha(Path(pilot.__file__)),"boot_seed":BOOT,"eval_repeats":REPEATS,"device":str(device),
         "torch_version":torch.__version__,"updates_per_arm":updates,"batch":2,"head_width":256,
         "flop_each":per_step*updates,"reference_loaded":False})
    np.savez_compressed(out/"corruption.npz",train_keep=np.packbits(train_keep,axis=-1),
         eval_keep=np.packbits(eval_keep.reshape(2,len(TIMES),REPEATS,20,SIZE),axis=-1),
         train_donor=train_donor,eval_donor=eval_donor,train_collision=train_collision,eval_collision=eval_collision)
    sx = torch.as_tensor(x,dtype=torch.long,device=device)
    sy = torch.as_tensor(y,dtype=torch.long,device=device)
    fx = torch.as_tensor(fit[train_pairs],dtype=torch.long,device=device)
    fy = torch.as_tensor(dev[eval_pairs],dtype=torch.long,device=device)
    tx = torch.as_tensor(train_t,device=device)[:,None].expand(-1,2)
    ty = torch.as_tensor(eval_t,device=device)[:,None].expand(-1,2)
    keep = torch.as_tensor(eval_keep,device=device)
    train_trace, model_bindings, clocks = {}, {}, {}
    results = []
    initial_hash = None
    for arm,name in enumerate(ARMS):
        torch.manual_seed(SEED)
        model = pilot.Endpoint(256).to(device)
        digest = sha256(b"".join(p.detach().cpu().numpy().tobytes() for p in model.parameters())).hexdigest()
        if initial_hash is None:
            initial_hash = digest
            results.append(evaluate(model,sy,fy,ty,keep))
        assert initial_hash==digest
        train_trace[name],clocks[name] = train(model,sx[arm],fx,tx,updates,device)
        results.append(evaluate(model,sy,fy,ty,keep))
        model_bindings[name] = sha256(b"".join(p.detach().cpu().numpy().tobytes() for p in model.parameters())).hexdigest()
        assert digest!=model_bindings[name]
    scores = np.stack(results)
    np.savez(out/"scores.npz",sums=scores)
    report = summarize(scores,eval_keep)
    write(out/"report.json",{**report,"trace":train_trace,"initial_sha256":initial_hash,
         "final_sha256":model_bindings,"training_wall_s":clocks,"protocol_sha256":sha(out/"protocol.json"),
         "corruption_sha256":sha(out/"corruption.npz"),"scores_sha256":sha(out/"scores.npz"),
         "device":str(device),"flop_each":per_step*updates,"updates_per_arm":updates,
         "scores_axes":["initial_then_iid_then_block","iid_then_block","time","repeat","image","metric"]})
    print({"device":str(device),"updates":updates,"primary":report["primary"]},flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,required=True)
    parser.add_argument("--cpu",type=int,required=True)
    parser.add_argument("--device",choices=("cpu","cuda:0"),required=True)
    parser.add_argument("--updates",type=int,required=True)
    args = parser.parse_args()
    assert args.updates in ((4,60) if args.device=="cpu" else (212,))
    psutil.Process().cpu_affinity([args.cpu])
    roles.source.history.configure_cpu()
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    run(args.run,torch.device(args.device),args.updates)
