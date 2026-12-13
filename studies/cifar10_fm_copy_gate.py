"""Compare a sigmoid copy event and conditional byte head with ordinary softmax."""

import argparse
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np
import psutil
import torch
from torch import nn
from torch.nn import functional as F

from cifar10_fm_block_restore import SIZE, TIMES, arrange, cost, inputs, pilot, roles, step
from cifar10_fm_cost_ledger import read, sha
from cifar10_fm_sample_shards import generate


BLOCK = Path("tmp/2026-12-04-cifar-block-restore/verified")
PRIOR = Path("tmp/2026-12-04-cifar-copy-prior/run")
ARMS = ("ordinary","gate")
SEEDS = (291203,291204)
METRICS = ("full_nll","equality_nll","nonmatch_conditional_nll","equality_brier")
BOOT = 291203407


def gate_log_probs(logits, seen):
    index = seen[:,None]
    gate = logits.gather(1,index)
    others = logits.scatter(1,index,-torch.inf)
    return (F.log_softmax(others,dim=1)+F.logsigmoid(-gate)).scatter(1,index,F.logsigmoid(gate))


class SamplingReadout(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, state, time, active):
        return gate_log_probs(self.model(state,time,active),state)


def check_cpu():
    raw = torch.randn(2,256,7,generator=torch.Generator().manual_seed(8),dtype=torch.float64)
    raw[0,0,:] = 1000
    raw[1,0,:] = -1000
    raw.requires_grad_()
    seen = torch.zeros((2,7),dtype=torch.long)
    target = torch.ones_like(seen)
    target[:,::2] = 0
    logp = gate_log_probs(raw,seen)
    torch.testing.assert_close(logp.exp().sum(dim=1),torch.ones_like(seen,dtype=raw.dtype),
                               rtol=0,atol=1e-12)
    assert torch.isfinite(logp).all()
    gate = raw[:,0]
    match = target==seen
    xent = F.cross_entropy(raw[:,1:],(target-1).clamp_min(0),reduction="none")
    decomposed = (F.binary_cross_entropy_with_logits(gate,match.to(raw.dtype),reduction="none")+
                  torch.where(match,0,xent)).mean()
    actual = F.nll_loss(logp,target)
    torch.testing.assert_close(actual,decomposed,rtol=0,atol=1e-10)
    actual_grad, = torch.autograd.grad(actual,raw,retain_graph=True)
    expected_grad, = torch.autograd.grad(decomposed,raw)
    torch.testing.assert_close(actual_grad,expected_grad,rtol=0,atol=1e-12)
    assert torch.isfinite(actual_grad).all()
    torch.manual_seed(SEEDS[0])
    sampled = generate(SamplingReadout(pilot.Endpoint(256).eval()),[bytes([i]) for i in range(256)],None,
                       [{"identity":0,"flow_seed":SEEDS[0],"constraint_seed":0,"bpe_length":SIZE}])[0]
    assert sampled[0]["failure"] is None and sampled[3].shape==(32,32,3)
    return {"loss_error":float((actual-decomposed).abs().detach()),
            "gradient_error":float((expected_grad-actual_grad).abs().max()),"sample_steps":pilot.STEPS}


@torch.inference_mode()
def evaluate(model, mode, states, targets, times):
    result, bins = [], None
    groups = len(TIMES)
    batch_per_time = len(targets)//groups
    for i,(state,target,time) in enumerate(zip(states,targets,times,strict=True)):
        z = step(model,state,target,time)
        if mode=="gate":
            full = gate_log_probs(z,state)
        else:
            full = F.log_softmax(z,dim=1)
        index = state[:,None]
        observed_logp = full.gather(1,index).squeeze(1)
        other = torch.logsumexp(full.scatter(1,index,-torch.inf),dim=1)
        alt_norm = torch.logsumexp(z.scatter(1,index,-torch.inf),dim=1)
        target_alt = z.gather(1,target[:,None]).squeeze(1)
        equal = state==target
        true_nll = -full.gather(1,target[:,None]).squeeze(1)
        binary = -torch.where(equal,observed_logp,other)
        cond = torch.where(equal,0,alt_norm-target_alt)
        torch.testing.assert_close(true_nll,binary+cond,rtol=2e-5,atol=2e-6)
        p = observed_logp.exp()
        brier = (p-equal.to(p.dtype)).square()
        result.append(torch.stack([a.double().sum(1) for a in (true_nll,binary,cond,brier)],dim=-1))
        pos = (p*10).to(torch.long).clamp_max(9).flatten()
        if bins is None:
            bins = torch.zeros((groups,3,10),dtype=torch.float64,device=z.device)
        time_index = i//batch_per_time
        for key,value in enumerate((torch.ones_like(p),p,equal)):
            bins[time_index,key].scatter_add_(0,pos,value.flatten().double())
    return torch.stack(result).cpu().numpy().reshape(groups,16,20,4), bins.cpu().numpy()


def train(model, mode, states, targets, times, device):
    optimizer = torch.optim.AdamW(model.parameters(),lr=.001)
    losses = []
    start = perf_counter()
    for i,(x,y,t) in enumerate(zip(states,targets,times,strict=True)):
        optimizer.zero_grad(set_to_none=True)
        z = step(model,x,y,t)
        assert z.shape==(2,256,SIZE)
        loss = F.nll_loss(gate_log_probs(z,x),y) if mode=="gate" else F.cross_entropy(z,y)
        loss.backward()
        if i==0:
            assert all(torch.isfinite(p.grad).all() for p in model.parameters())
        optimizer.step()
        losses.append(float(loss.detach()))
    if device.type=="cuda":
        torch.cuda.synchronize(device)
    assert np.isfinite(losses).all()
    return losses,perf_counter()-start


def summarize(scores, nonmatch, calibration, prior):
    totals = scores.sum(axis=3)
    unequal = nonmatch.sum(axis=1)
    all_bytes = np.full_like(unequal,16*SIZE)
    weights = np.stack((all_bytes,all_bytes,unequal,all_bytes),axis=-1)
    by_image = totals/weights[None,None]
    micro = totals.sum(axis=3)/weights.sum(axis=1)[None,None]
    size, p, y = (calibration[...,i,:] for i in range(3))
    ece = np.abs(p-y).sum(axis=-1)/size.sum(axis=-1)
    boot = (np.random.Generator(np.random.PCG64(BOOT)).integers(0,2,size=(4000,10,2))+
            2*np.arange(10)[None,:,None]).reshape(4000,20)

    def pair(delta):
        lo,hi = np.quantile(delta[boot].mean(1),[.025,.975])
        return {"mean":float(delta.mean()),"ci95":[float(lo),float(hi)]}

    change = by_image[1,1,1]-by_image[1,0,1]
    conditional = pair(change[:,2])
    overall = pair(change[:,0])
    against_prior = pair(by_image[1,1,1,:,2]-np.asarray(prior["by_image"])[2,:,2])
    gates = {"conditional":conditional["ci95"][1]<-.01,"overall":overall["ci95"][1]<=.01,
             "neighbor_prior":against_prior["ci95"][1]<-.01}
    return {"by_image":by_image.tolist(),"micro":micro.tolist(),"calibration_ece":ece.tolist(),
            "equality_probability_mean":(p.sum(axis=-1)/size.sum(axis=-1)).tolist(),
            "t05":{"gate_minus_ordinary_conditional":conditional,"gate_minus_ordinary_overall":overall,
                   "gate_minus_neighbor_prior_conditional":against_prior,"gates":gates,
                   "second_seed_admitted":all(gates.values())}}


def run(out, device, updates, seed):
    check = check_cpu()
    source = read(BLOCK/"protocol.json")
    previous = read(BLOCK/"report.json")
    prior = read(PRIOR/"report.json")
    prior_protocol = read(PRIOR/"protocol.json")
    assert sha(BLOCK/"protocol.json")==previous["protocol_sha256"]==prior_protocol["protocol_parent_sha256"]
    assert sha(PRIOR/"readout.npz")==prior["readout_sha256"]
    fit,dev,templates,identities,vocab = inputs()
    assert identities==source["identities"] and [s.tolist() for s in templates]==source["template_widths"]
    assert not source["reference_loaded"] and not prior_protocol["reference_loaded"]
    train_pairs, train_t, train_seeds = [source[key][:updates] for key in ("training_pairs","training_time","training_seed")]
    eval_pairs, eval_t, eval_seeds = [source[key] for key in ("eval_pairs","eval_time","eval_seed")]
    x,train_keep,_,train_collision = arrange(fit,templates,train_pairs,train_t,train_seeds)
    y,eval_keep,_,eval_collision = arrange(dev,templates,eval_pairs,eval_t,eval_seeds)
    assert sha(BLOCK/"corruption.npz")==previous["corruption_sha256"]
    with np.load(BLOCK/"corruption.npz",allow_pickle=False) as archived:
        np.testing.assert_array_equal(np.packbits(train_keep[0],axis=-1),archived["train_keep"][0,:updates])
        np.testing.assert_array_equal(np.packbits(eval_keep[0],axis=-1).reshape(3,16,20,-1),archived["eval_keep"][0])
        np.testing.assert_array_equal(train_collision[0],archived["train_collision"][0,:updates])
        np.testing.assert_array_equal(eval_collision[0],archived["eval_collision"][0])
    clean_eval = dev[eval_pairs]
    nonmatch = (y[0]!=clean_eval).sum(-1).reshape(3,16,20)
    with np.load(PRIOR/"readout.npz",allow_pickle=False) as archived:
        np.testing.assert_array_equal(nonmatch[1],archived["nequal"])
        np.testing.assert_array_equal(y[0,160,0],archived["spot_observed"])
        np.testing.assert_array_equal(clean_eval[160,0],archived["spot_truth"])
    write = roles.source.write_result
    _,parts = cost("raw",SIZE)
    per_step = sum(sum(layer.values()) for layer in parts.values())
    write(out/"protocol.json",{"device":str(device),"updates":updates,"seed":seed,"identities":identities,
         "assignment_source":sha(BLOCK/"protocol.json"),"reference_loaded":False,
         "noise_and_roles_archived_equal":True,"prior_readout_sha256":prior["readout_sha256"],
         "implementation_sha256":sha(Path(__file__)),"paired_arm_order":ARMS,
         "conv_flop_per_arm":updates*per_step,"class_count":256,"temperature":TIMES,
         "cpu_shape_loss_gradient_and_sampling":check,"torch_version":torch.__version__})
    def tensors(a,b,t):
        return (torch.as_tensor(a,dtype=torch.long,device=device),
                torch.as_tensor(b,dtype=torch.long,device=device),
                torch.as_tensor(t,dtype=torch.float32,device=device)[:,None].expand(-1,2))
    training = tensors(x[0],fit[train_pairs],train_t)
    validation = tensors(y[0],clean_eval,eval_t)
    signals,calibration = np.empty((2,2,3,16,20,4)),np.empty((2,2,3,3,10))
    traces,seconds,initials,finals = {},{},{},{}
    for i,mode in enumerate(ARMS):
        torch.manual_seed(seed)
        model = pilot.Endpoint(256).to(device)
        def fingerprint():
            return sha256(b"".join(p.detach().cpu().numpy().tobytes() for p in model.parameters())).hexdigest()
        initials[mode] = fingerprint()
        signals[0,i],calibration[0,i] = evaluate(model,mode,*validation)
        traces[mode],seconds[mode] = train(model,mode,*training,device)
        signals[1,i],calibration[1,i] = evaluate(model,mode,*validation)
        finals[mode] = fingerprint()
    assert initials["ordinary"]==initials["gate"] and all(initials[m]!=finals[m] for m in ARMS)
    np.savez(out/"scores.npz",sums=signals,calibration=calibration,nonmatch=nonmatch,metric_order=METRICS)
    result = summarize(signals,nonmatch,calibration,prior)
    write(out/"report.json",{**result,"protocol_sha256":sha(out/"protocol.json"),
         "scores_sha256":sha(out/"scores.npz"),"traces":traces,"training_wall_s":seconds,
         "initial_sha256":initials,"final_sha256":finals,"conv_flop_per_arm":updates*per_step})
    print(result["t05"],flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--cpu",type=int,required=True)
    parser.add_argument("--device",choices=("cpu","cuda:0"),required=True)
    parser.add_argument("--updates",type=int,required=True)
    parser.add_argument("--seed",type=int,choices=SEEDS,default=SEEDS[0])
    args = parser.parse_args()
    assert args.updates in ((4,60) if args.device=="cpu" else (212,))
    psutil.Process().cpu_affinity([args.cpu])
    roles.source.history.configure_cpu()
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    run(args.out,torch.device(args.device),args.updates,args.seed)
