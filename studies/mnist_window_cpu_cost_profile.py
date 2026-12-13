"""Profile unchanged CPU operations and test one fixed readout-cache control."""

import argparse
from contextlib import nullcontext
import json
from pathlib import Path
from statistics import median
import time

import numpy as np
import torch
from torch.nn import functional as F

import mnist_window_cpu_cost as bench


profile_names = ("window_gather", "left_difference", "frequency_bpe", "encode_pack",
                 "batch_tensor", "selective_taps", "word_span_coordinates", "embedding_and_bias",
                 "prediction", "nll", "grad_reset", "backward", "optimizer")
history, codecs, base, window, BATCH = bench.history, bench.codecs, bench.base, bench.window, bench.BATCH
TILE = bench.study.TILE


def stamp():
    return time.perf_counter_ns()


def time_into(times, key, begin):
    end = stamp()
    times[key] += end-begin
    return end


def phased_input(images, arm, begin, end, geometry, times):
    source = arm["packet"]
    tick = stamp()
    batch = bench.fields(source,begin,end)
    seen = base.visible(images,batch["rows"],batch["cuts"])
    tick = time_into(times,"window_gather",tick)
    if arm["name"]=="raw":
        batch["ids"] = seen.astype(np.uint16)
        batch["lengths"] = np.full(len(seen),codecs.WINDOW,dtype=np.int64)
    else:
        old = codecs.transform(seen[:,:codecs.OLD],batch["cuts"],*geometry)
        tick = time_into(times,"left_difference",tick)
        dictionary = arm["dictionary"]
        tokens = codecs.vq.bpe_encode(dictionary.tokenizer,dictionary.remap,old)
        tick = time_into(times,"frequency_bpe",tick)
        sewn = [np.concatenate((left,right)).astype(np.uint16) for left,right in
                zip(tokens,seen[:,codecs.OLD:],strict=True)]
        batch["ids"],batch["lengths"] = codecs.pack(sewn)
    time_into(times,"encode_pack",tick)
    return batch


def phased_forward(model, ids, cuts, times):
    core = model.core
    tick = stamp()
    taps = model.tap_values(ids,cuts)
    tick = time_into(times,"selective_taps",tick)
    valid = ids!=codecs.PAD
    span = model.width[ids]
    position = (span.cumsum(1)-span.sign()).clamp(0,codecs.WINDOW-1)+(cuts-codecs.WINDOW)[:,None]
    coordinate = core.channel[cuts]*16+core.row[cuts]//8*4+core.column[cuts]//8
    lag = (core.row[cuts,None]-core.row[position]).clamp(0,32)
    channel = (core.channel[cuts,None]-core.channel[position])%3
    tick = time_into(times,"word_span_coordinates",tick)
    embeddings = core.byte(model.representative[ids]).masked_fill(~valid[:,:,None],0.)
    tapped = core.byte(taps).flatten(1)
    location = core.coordinate(coordinate)
    bias = core.row_bias(lag).squeeze(2)+core.channel_bias(channel).squeeze(2)
    tick = time_into(times,"embedding_and_bias",tick)
    query = F.gelu(core.query(torch.cat((tapped,location),dim=1)))
    key = core.attention(query)[:,:,None].contiguous()
    weight = torch.bmm(embeddings,key).squeeze(2)*.25
    weight = (weight+bias).masked_fill(~valid,torch.finfo(weight.dtype).min).softmax(1).masked_fill(~valid,0.)
    memory = torch.bmm(weight[:,None,:],embeddings).squeeze(1)
    hidden = F.gelu(core.combine(torch.cat((query,memory),dim=1)))
    values = taps[:,history.BYTE_EXPERTS]
    laplace = -(core.levels[None,None,:]-values[:,:,None]).abs()/core.scales[None,:,None]
    distributions = torch.cat((core.category(hidden).log_softmax(-1)[:,None,:],laplace.log_softmax(-1)),dim=1)
    unavailable = F.pad(values==history.MASK,(1,0),value=False)
    mixing = core.mixture(hidden).masked_fill(unavailable,-torch.inf).log_softmax(1)
    prediction = (distributions+mixing[:,:,None]).logsumexp(1)
    time_into(times,"prediction",tick)
    return prediction


def profiled(images, arm, geometry, update):
    times = dict.fromkeys(profile_names,0)
    model,p = arm["model"],arm["packet"]
    model.load_state_dict(arm["state"])
    model.train(update)
    opt = torch.optim.AdamW(model.parameters(),lr=.001) if update else None
    targets, paid, loss_sum = len(p["rows"]),0,0.
    started = stamp()
    with (nullcontext() if update else torch.no_grad()):
        for begin in range(0,targets,bench.CHUNK):
            n = min(bench.CHUNK,targets-begin)
            live = phased_input(images,arm,begin,begin+n,geometry,times)
            for i in range(0,n,BATCH):
                tick = stamp()
                ids,_,cuts,labels = window.tensor_batch(live,i)
                tick = time_into(times,"batch_tensor",tick)
                if update:
                    opt.zero_grad(set_to_none=True)
                    time_into(times,"grad_reset",tick)
                probs = phased_forward(model,ids,cuts,times)
                tick = stamp()
                loss = F.nll_loss(probs,labels)
                loss_sum += float(loss.detach())
                tick = time_into(times,"nll",tick)
                if update:
                    loss.backward()
                    tick = time_into(times,"backward",tick)
                    opt.step()
                    time_into(times,"optimizer",tick)
                paid += ids.numel()
    wall = stamp()-started
    if wall < sum(times.values()):
        raise ValueError("Profile phase accounting overlaps")
    return {"targets":targets,"actual_padded_positions":paid,"wall_ns":wall,
            "phases_ns":times,"unattributed_ns":wall-sum(times.values()),"mean_nll":loss_sum*BATCH/targets}


def profile_proof(arm):
    model,p = arm["model"],arm["packet"]
    model.load_state_dict(arm["state"])
    model.eval()
    n = len(p["rows"])
    with torch.no_grad():
        for step in np.linspace(0,(n-BATCH)//BATCH,40,dtype=int):
            ids,_,cuts,_ = window.tensor_batch(p,int(step)*BATCH)
            expected = model(ids,cuts)
            alternate = phased_forward(model,ids,cuts,dict.fromkeys(profile_names,0))
            torch.testing.assert_close(expected,alternate,atol=1e-6,rtol=0)
    return 40


def read_lines(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def profiles(run):
    images = bench.load_images()
    geometry = base.tiled(TILE)[-1]
    results = {}
    for name in bench.ARMS:
        arm = bench.subset(bench.load_arm(name),4)
        subset_proof = profile_proof(arm)
        results[name] = {"logit_proof_batches":subset_proof}
        for kind in ("forward","update"):
            ordinary = bench.run_trial(arm,f"live_{kind}",images,geometry)
            bench.warm(arm,kind=="update")
            result = profiled(images,arm,geometry,kind=="update")
            np.testing.assert_allclose(ordinary["mean_nll"],result["mean_nll"],atol=1e-6,rtol=0)
            if ordinary["actual_padded_positions"] != result["actual_padded_positions"]:
                raise ValueError("Instrumented inputs differ from the paired live comparison")
            results[name][kind] = {"instrumented": result,"ordinary_on_same_subset": ordinary}
            history.event("mnist_cpu.profile",arm=name,mode=kind,seconds=result["wall_ns"]/1e9)
    main = read_lines(run/"main-trials.jsonl")
    if len(main) != 72:
        raise ValueError("Gate requires all six balanced rounds")
    forward = {arm:median([row["wall_ns"] for row in main if row["arm"]==arm and row["mode"]=="prepared_forward"])
               for arm in bench.ARMS}
    tap = {arm:book["forward"]["instrumented"]["phases_ns"]["selective_taps"]/book["forward"]["instrumented"]["targets"]/1000
           for arm,book in results.items()}
    compare = {arm:{"prepared_forward_ratio":forward[arm]/forward["raw"],
                    "tap_increment_us_per_target":tap[arm]-tap["raw"]}
               for arm in bench.ARMS[1:]}
    permitted = any(v["prepared_forward_ratio"]>=1.02 and v["tap_increment_us_per_target"]>=.5
                    for v in compare.values())
    history.save_json(run/"profile.json",{"profiles":results,"per_mandatory_arm_route_us":tap,"gate":compare,
                                           "run_cache":permitted})


class CachedReadout(base.GrayReadout):
    def __init__(self, arm, dictionary):
        super().__init__("raw" if arm=="raw" else "diff",TILE,dictionary,bench.SEED)
        self.batch_taps = None

    def tap_values(self, ids, cuts, window=codecs.WINDOW):
        if self.batch_taps is None:
            return super().tap_values(ids,cuts,window)
        if window!=codecs.WINDOW or self.hide_cross_above:
            raise ValueError("The cache is licensed for the full natural forward route only")
        return self.batch_taps


@torch.no_grad()
def build_cache(arm):
    model,p = arm["model"],arm["packet"]
    data = np.empty((len(p["rows"]),model.core.taps.shape[1]),dtype=np.uint16)
    started = stamp()
    for begin in range(0,len(p["rows"]),BATCH):
        ids,_,cuts,_ = window.tensor_batch(p,begin)
        data[begin:begin+BATCH] = model.tap_values(ids,cuts).numpy()
    return data,stamp()-started


def compare_cache(normal, cached, cache):
    a,b = normal["model"],cached["model"]
    p = normal["packet"]
    a.load_state_dict(normal["state"])
    b.load_state_dict(normal["state"])
    a.eval()
    b.eval()
    exact, max_error = 0,0.
    with torch.no_grad():
        for begin in range(0,len(p["rows"]),BATCH):
            ids,_,cuts,_ = window.tensor_batch(p,begin)
            b.batch_taps = torch.from_numpy(cache[begin:begin+BATCH]).long()
            lhs,rhs = a(ids,cuts),b(ids,cuts)
            torch.testing.assert_close(lhs,rhs,atol=1e-5,rtol=0)
            max_error = max(max_error,float((lhs-rhs).abs().max()))
            exact += lhs.numel()
    a.train()
    b.train()
    opt_a = torch.optim.AdamW(a.parameters(),lr=.001)
    opt_b = torch.optim.AdamW(b.parameters(),lr=.001)
    for s in np.linspace(0,(len(p["rows"])-BATCH)//BATCH,24,dtype=int):
        begin = int(s)*BATCH
        ids,_,cuts,labels = window.tensor_batch(p,begin)
        b.batch_taps = torch.from_numpy(cache[begin:begin+BATCH]).long()
        ya = bench.step_for(a,ids,cuts,labels,opt_a)
        yb = bench.step_for(b,ids,cuts,labels,opt_b)
        if abs(ya-yb)>1e-5:
            raise ValueError("Readout caching changed the matched update loss")
        for par,other in zip(a.parameters(),b.parameters(),strict=True):
            torch.testing.assert_close(par,other,atol=1e-5,rtol=0)
            torch.testing.assert_close(par.grad,other.grad,atol=1e-5,rtol=0)
    return {"compared_logits":exact,"max_logit_abs_difference":max_error,"matched_gradient_updates":24}


def run_cache(run):
    gate = history.read_json(run/"profile.json")
    if not gate["run_cache"]:
        history.save_json(run/"cache-contract.json",{"ran":False,"reason":"Route increment gate not met"})
        return
    normal = {}
    for arm in bench.ARMS:
        entry = bench.load_arm(arm)
        count = len(entry["packet"]["rows"]) // 2
        normal[arm] = {
            **entry,
            "packet": {key: value[:count] for key, value in entry["packet"].items()},
            "anchor": entry["anchor"][:count],
        }
    cached, cache, details = {},{},{}
    for arm, first in normal.items():
        second = {**first,"model":CachedReadout(arm,first["dictionary"])}
        cached[arm] = second
        cache[arm], elapsed = build_cache(first)
        details[arm] = {"construct_ns":elapsed,"bytes":cache[arm].nbytes,"dtype":str(cache[arm].dtype),
                        **compare_cache(first,second,cache[arm])}
        history.event("mnist_cpu.cache_proof",arm=arm,**details[arm])
    history.save_json(run/"cache-contract.json",{"ran":True,"details":details})
    for round_idx in range(3):
        arms = bench.ARMS[round_idx:]+bench.ARMS[:round_idx]
        for arm in arms:
            for mode in ("prepared_forward","prepared_update"):
                passes = (False,True) if (round_idx+bench.ARMS.index(arm))%2==0 else (True,False)
                mean = {}
                for use in passes:
                    row = bench.run_trial(cached[arm] if use else normal[arm],mode,None,None,
                                          cache=cache[arm] if use else None)
                    mean[use] = row["mean_nll"]
                    bench.record(run/"cache-trials.jsonl",{"round":round_idx+1,"cached_taps":use,**row})
                np.testing.assert_allclose(mean[False],mean[True],atol=1e-6,rtol=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("profile","cache"))
    parser.add_argument("--run",type=Path,default=bench.RUN)
    args = parser.parse_args()
    history.configure_cpu()
    {"profile":profiles,"cache":run_cache}[args.stage](args.run)


if __name__=="__main__":
    main()
