"""True B2 CPU CE and gradient audit for fixed 256-position sampled denominators."""
from argparse import ArgumentParser
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np
import psutil
import torch
from torch.nn import functional as F

import cifar10_fm_backbone_width as packed
import cifar10_fm_endpoint24 as assets
from cifar10_fm_batch_sampled_head import BLOCK, NEGATIVES, VOCAB
from cifar10_fm_cost_ledger import HIGH, read, sha
from cifar10_fm_length_template import save


ROOT = Path("tmp/2026-12-08-cifar-local-sampled-head")
EARLIER = Path("tmp/2026-12-08-cifar-batch-sampled-head/run-r01")
CHECKS = Path("tmp/2026-12-04-cifar-endpoint24/run/manifest.json")
STEPS = (1,2,121,122,242,243)
PHASES = (2/16,8/16,15/16)
DRAWS = 16
NOISE = 2912087600
DRAW_SEED = 291208917
SEED = 291203


@dataclass
class Block:
    image: int
    start: int
    n: int
    positive: np.ndarray
    complement: np.ndarray
    local_target: torch.Tensor


def make_plan(target):
    blocks = []
    vocab = np.arange(VOCAB)
    for i in range(len(target)):
        n = int((target[i] != -100).sum())
        assert (target[i,:n] >= 0).all() and (target[i,:n] < VOCAB).all() and (target[i,n:] == -100).all()
        for start in range(0,n,BLOCK):
            labels = target[i,start:min(start+BLOCK,n)]
            positive, local = np.unique(labels.numpy(),return_inverse=True)
            complement = np.setdiff1d(vocab,positive,assume_unique=True)
            assert len(positive)+len(complement)==VOCAB and len(complement)>=NEGATIVES
            np.testing.assert_array_equal(positive[local],labels.numpy())
            blocks.append(Block(i,start,len(labels),positive,complement,torch.from_numpy(local)))
    assert sum(b.n for b in blocks)==int((target != -100).sum())
    return blocks


def route(blocks, step, phase, draw):
    rng = np.random.default_rng(np.random.SeedSequence([DRAW_SEED,step,phase,draw]))
    selected = []
    for b in blocks:
        negative = np.sort(rng.choice(b.complement,NEGATIVES,replace=False))
        assert len(np.unique(negative))==NEGATIVES and not np.intersect1d(negative,b.positive).size
        selected.append(torch.from_numpy(np.r_[b.positive,negative]))
    return selected


def block_terms(hidden, head, target, blocks, selected, exact_control=False):
    output = []
    weight = head.weight[:,:,0]
    for i,b in enumerate(blocks):
        x = hidden[b.image,:,b.start:b.start+b.n].T.contiguous()
        padded = F.pad(x,(0,0,0,BLOCK-b.n))
        if exact_control:
            logits = F.linear(padded,weight,head.bias)[:b.n]
            labels = target[b.image,b.start:b.start+b.n]
        else:
            candidates = selected[i]
            assert len(candidates) == len(b.positive)+NEGATIVES
            logits = F.linear(padded,weight.index_select(0,candidates),head.bias.index_select(0,candidates))[:b.n]
            log_importance = float(np.log(len(b.complement)/NEGATIVES))
            positives = len(b.positive)
            logits = torch.cat((logits[:,:positives],logits[:,positives:]+log_importance),dim=1)
            labels = b.local_target
        assert logits.shape[0] == b.n
        output.append(F.cross_entropy(logits,labels,reduction="none"))
    return torch.cat(output)


def tensors(model, hidden, active, rare):
    assert hidden.grad is not None and (hidden.grad.transpose(1,2)[~active] == 0).all()
    assert torch.count_nonzero(model.embedding.weight.grad[model.embedding.padding_idx]) == 0
    headw,headb = model.head.weight.grad.squeeze(2).detach(),model.head.bias.grad.detach()
    trunk = torch.cat([p.grad.detach().reshape(-1) for n,p in model.named_parameters() if not n.startswith("head.")])
    result = {
        "head":torch.cat((headw.reshape(-1),headb)).numpy().copy(),
        "hidden":hidden.grad.transpose(1,2)[active].detach().reshape(-1).numpy().copy(),
        "trunk":trunk.numpy().copy(),
        "rare_head":torch.cat((headw[rare].reshape(-1),headb[rare])).numpy().copy(),
    }
    assert all(np.isfinite(v).all() for v in result.values())
    return result


def backward(model, state, target, time, rare, blocks=None, selected=None, exact_control=False, collect=True):
    wall = perf_counter()
    active = target != -100
    model.zero_grad(set_to_none=True)
    hidden = model.hidden(state,time,active)
    hidden.retain_grad()
    head_start = perf_counter()
    if blocks is None:
        per = F.cross_entropy(model.head(hidden),target,ignore_index=-100,reduction="none")[active]
    else:
        per = block_terms(hidden,model.head,target,blocks,selected,exact_control)
    assert per.numel() == int(active.sum())
    loss = per.mean()
    head_s = perf_counter()-head_start
    backward_start = perf_counter()
    loss.backward()
    elapsed = {"through_grad_s":perf_counter()-wall,"forward_head_loss_s":head_s,
               "backward_s":perf_counter()-backward_start}
    result = {"elapsed":elapsed}
    if collect:
        result.update(per=per.detach().numpy().copy(),grad=tensors(model,hidden,active,rare),
                      h=hidden.detach().numpy().copy(),dh=hidden.grad.detach().numpy().copy())
    return result


def eval_gradient(dense, draws):
    reference = dense.astype(np.float64)
    rows = np.array(draws,dtype=np.float64)
    nr = np.linalg.norm(reference)
    norms = np.linalg.norm(rows,axis=1)
    assert nr > 0 and np.all(norms>0)
    similarity = (rows@reference)/(norms*nr)
    average = rows.mean(0)
    bias = np.linalg.norm(average-reference)/nr
    spread = np.sqrt(np.mean(np.square(np.linalg.norm(rows-average,axis=1))))/nr
    return {"cosine":similarity.tolist(),"min_cosine":float(similarity.min()),
            "mean_gradient_cosine":float((average@reference)/(np.linalg.norm(average)*nr)),
            "mean_relative_error":float(bias),"relative_rms_draw_spread":float(spread),
            "relative_rms_mean_mc_scale":float(spread/np.sqrt(len(rows)))}, average.astype(np.float32)


def phase_summary(cases):
    out=[]
    for phase,time in enumerate(PHASES):
        selected = [r for r in cases if r["phase"]==phase]
        row={"time":time,"cases":len(selected),"draws_per_case":DRAWS}
        for key in ("overall","rare"):
            v = np.array([r["loss"][key]["delta"] for r in selected])
            weight = np.array([r["loss"][key]["targets"] for r in selected])
            row[key+"_weighted_ce_delta"] = float(np.average(v.mean(1),weights=weight))
            row[key+"_targets"] = int(weight.sum())
        row["grad"]={}
        for name in ("head","hidden","trunk","rare_head"):
            x = [r["gradients"][name] for r in selected]
            row["grad"][name] = {
                "median_draw_cosine":float(np.median([v for e in x for v in e["cosine"]])),
                "min_draw_cosine":min(e["min_cosine"] for e in x),
                "mean_gradient_error_avg":float(np.mean([e["mean_relative_error"] for e in x])),
                "single_draw_spread_avg":float(np.mean([e["relative_rms_draw_spread"] for e in x])),
                "mean_mc_scale_avg":float(np.mean([e["relative_rms_mean_mc_scale"] for e in x])),
            }
        out.append(row)
    return out


def packed_size(blocks):
    return sum(b.positive.nbytes+b.complement.nbytes+b.local_target.numel()*b.local_target.element_size()
               for b in blocks)


def manifest(out):
    data,words,streams,schedule = packed.packed_streams()
    assert not set(data["fit_identities"]) & set(data["dev_identities"])
    earlier = read(EARLIER/"report.json")
    assert all(sha(Path(k))==v for k,v in earlier["binding"].items())
    earlier_ledger = read(EARLIER/"ledger.json")["fit"]
    for n in STEPS:
        assert schedule[n-1].tolist() == earlier_ledger[n-1]["pair"]
    source = read(CHECKS)
    fixed = source["checkpoints"][str(SEED)]
    bpe = assets.load_fixed(fixed,source,SEED)
    raw_path = HIGH/"raw.pt"
    bpe_protocol = read(Path(fixed["path"]).parent/"protocol.json")
    assert sha(raw_path)==bpe_protocol["comparators"]["raw"]["weight_sha256"]
    raw = packed.flow.pilot.Endpoint(VOCAB).eval()
    raw.head = torch.nn.Conv1d(24,256,1)
    raw.load_state_dict(torch.load(raw_path,map_location="cpu",weights_only=True))
    widths = np.array(list(map(len,words)))
    frequencies = np.bincount(np.concatenate(streams["fit","bpe"]).astype(np.int64),minlength=VOCAB)
    is_multi = (widths > 1) & (frequencies > 0)
    q25 = float(np.quantile(frequencies[is_multi],.25))
    rare = np.flatnonzero(is_multi & (frequencies<=q25))
    source_files = (Path(__file__),ROOT/"protocol.md",packed.LEDGER,EARLIER/"report.json",EARLIER/"ledger.json",
                    CHECKS,Path(fixed["path"]),raw_path,packed.prior.CODEC/"fit80-bpe.json")
    save(out/"manifest.json",{"bindings":{str(p):sha(p) for p in source_files},"formal_reference_read":False,
         "fit":data["fit_identities"],"dev_roundtrip":data["dev_identities"],"steps":list(STEPS),"phases":list(PHASES),
         "rare":rare.tolist(),"rare_fit_q25":q25,"rare_fit_counts":frequencies[rare].tolist(),
         "seed":SEED,"draws":DRAWS,"draw_seed":DRAW_SEED,"noise_seed":NOISE,"block":BLOCK,"negative":NEGATIVES,
         "checkpoint":fixed,"raw_checkpoint":str(raw_path)})
    return bpe,raw,streams,schedule,earlier["panels"],earlier_ledger,rare


def run(out):
    out.mkdir(parents=True,exist_ok=False)
    (out/"objects").mkdir()
    model,raw,streams,schedule,account,ledger,rare = manifest(out)
    cases = []
    passed_control = False
    for step in STEPS:
        pair = schedule[step-1]
        for phase,t in enumerate(PHASES):
            clock = perf_counter()
            times = torch.full((2,),t)
            noise = NOISE+phase*10000+step
            observed,target,_ = packed.train_input(streams["fit","bpe"],pair,VOCAB,times,noise)
            bpe_prepare_s = perf_counter()-clock
            clock = perf_counter()
            raw_observed,raw_target,_ = packed.train_input(streams["fit","raw"],pair,256,times,noise)
            raw_prepare_s = perf_counter()-clock
            active = target != -100
            lookup = torch.zeros(VOCAB,dtype=torch.bool)
            lookup[rare] = True
            rare_target = lookup[target[active]].numpy()
            assert rare_target.any()
            started = perf_counter()
            blocks = make_plan(target)
            plan_s = perf_counter()-started
            old = ledger[step-1]["group_shapes"]["block_aligned"]
            assert old == [[BLOCK,b.n,len(b.positive)] for b in blocks]
            started = perf_counter()
            selected0 = route(blocks,step,phase,0)
            route0 = perf_counter()-started
            if (step+phase)%2:
                dense = backward(model,observed,target,times,rare)
                first = backward(model,observed,target,times,rare,blocks,selected0)
                raw_result = backward(raw,raw_observed,raw_target,times,rare,collect=False)
            else:
                raw_result = backward(raw,raw_observed,raw_target,times,rare,collect=False)
                first = backward(model,observed,target,times,rare,blocks,selected0)
                dense = backward(model,observed,target,times,rare)
            if not passed_control:
                control = backward(model,observed,target,times,rare,blocks,exact_control=True)
                np.testing.assert_allclose(control["per"],dense["per"],atol=3e-6,rtol=4e-6)
                for name in dense["grad"]:
                    np.testing.assert_allclose(control["grad"][name],dense["grad"][name],atol=3e-6,rtol=2e-4)
                passed_control = True
            results = [first]
            choices = [selected0]
            route_times = [route0]
            for draw in range(1,DRAWS):
                started = perf_counter()
                chosen = route(blocks,step,phase,draw)
                route_times.append(perf_counter()-started)
                sampled = backward(model,observed,target,times,rare,blocks,chosen)
                choices.append(chosen)
                results.append(sampled)
            diffs = np.stack([v["per"]-dense["per"] for v in results])
            metrics, mean = {}, {}
            for name,ref in dense["grad"].items():
                metrics[name],mean[name] = eval_gradient(ref,[x["grad"][name] for x in results])
            t_costs = {"bpe_input_s":bpe_prepare_s,"raw_input_s":raw_prepare_s,"cold_block_plan_s":plan_s,
                       "raw":raw_result["elapsed"],"dense":dense["elapsed"],"sample":[v["elapsed"] for v in results],
                       "sampling_route_s":route_times}
            row = {"step":step,"phase":phase,"pair":pair.tolist(),"time":t,"noise_seed":noise,"targets":int(active.sum()),
                   "cold_plan_bytes":packed_size(blocks),"cost":ledger[step-1]["accounts"]["block_aligned"]["32"],
                   "trunk_shape":list(dense["h"].shape),"raw_cost":ledger[step-1]["raw_flop"],"timing":t_costs,
                   "loss":{"overall":{"targets":int(active.sum()),"delta":diffs.mean(1).tolist(),
                                      "dense":float(dense["per"].mean())},
                           "rare":{"targets":int(rare_target.sum()),"delta":diffs[:,rare_target].mean(1).tolist(),
                                   "dense":float(dense["per"][rare_target].mean())}},
                   "gradients":metrics}
            path = out/"objects"/f"case-{step:04d}-p{phase}.npz"
            with path.open("xb") as dst:
                mapping = np.array([[b.image,b.start,b.n,len(b.positive)] for b in blocks])
                chosen = np.stack([torch.cat(parts).numpy() for parts in choices])
                np.savez_compressed(dst, observed=observed.numpy(),target=target.numpy(),time=times.numpy(),
                    block_map=mapping, sample_candidates=chosen,
                    candidate_ptr=np.r_[0,np.cumsum(mapping[:,3]+NEGATIVES)],
                    hidden=dense["h"],dense_hidden_grad=dense["dh"],first_hidden_grad=first["dh"],
                    dense_per_word=dense["per"],first_per_word=first["per"],rare=rare,rare_target=rare_target,
                    **{"dense_"+k:v for k,v in dense["grad"].items()},
                    **{"first_"+k:v for k,v in first["grad"].items()},
                    **{"mean_"+k:v for k,v in mean.items()})
            row["object_sha256"] = sha(path)
            row["object"] = str(path)
            cases.append(row)
            save(out/f"case-{step:04d}-p{phase}.json",row)
            print(step,phase,"CE bias",float(diffs.mean()),"head cosine",metrics["head"]["min_cosine"],flush=True)
    phases = phase_summary(cases)
    conv_gate = all(account[k]["variants"]["block_aligned"]["32"]["relative_to_raw"] <= .95 for k in ("fit38","fit40"))
    gradient_gate = all(abs(r["overall_weighted_ce_delta"])<=.05 and abs(r["rare_weighted_ce_delta"])<=.10
                     and all(g["median_draw_cosine"]>=.99 and g["min_draw_cosine"]>=.95
                             for g in r["grad"].values()) for r in phases)
    wall = []
    for row in cases:
        t = row["timing"]
        wall.append([t["raw_input_s"]+t["raw"]["through_grad_s"],
                     t["bpe_input_s"]+t["dense"]["through_grad_s"],
                     t["bpe_input_s"]+t["cold_block_plan_s"]+t["sampling_route_s"][0]+t["sample"][0]["through_grad_s"],
                     t["bpe_input_s"]+t["sampling_route_s"][0]+t["sample"][0]["through_grad_s"]])
    save(out/"report.json",{"by_phase":phases,"cases":cases,"native_exact_control":passed_control,
             "roundtrip_fit":80,"roundtrip_dev":20,"convolution_gate":conv_gate,"gradient_gate":gradient_gate,
             "proceed_to_short_training":bool(conv_gate and gradient_gate),
             "cpu_panel_median_seconds":dict(zip(("raw","bpe_dense","sample_cold","sample_cached_static"),np.median(wall,0).tolist(),strict=True)),
             "formal_reference_read":False,"optimizer_updates":0})
    print("Report",phases,"convolution",conv_gate,"gradient",gradient_gate,flush=True)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    a = p.parse_args()
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    torch.set_num_threads(1)
    run(a.out)
