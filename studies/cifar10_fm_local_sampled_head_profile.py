"""Read one fixed real batch's CPU operators and static-plan reuse ceiling."""
from argparse import ArgumentParser
from pathlib import Path

import psutil
import torch
from torch.profiler import ProfilerActivity, profile

import cifar10_fm_local_sampled_head as study
from cifar10_fm_cost_ledger import read, sha
from cifar10_fm_length_template import save


def ordered_cache(ledger):
    cache = {}
    for row in ledger:
        key = tuple(row["pair"])
        groups = len(row["group_shapes"]["block_aligned"])
        size = (groups*study.VOCAB+row["active"])*8
        if key in cache:
            assert cache[key]==size
        cache[key]=size
    return {"updates":len(ledger),"ordered_pairs":len(cache),"hits_if_all_fit":len(ledger)-len(cache),
            "plan_payload_bytes_if_all_fit":sum(cache.values()),"largest_plan_bytes":max(cache.values())}


def run(out):
    proto = study.ROOT/"profile-protocol.md"
    original = read(out/"manifest.json")
    assert not original["formal_reference_read"]
    assert all(sha(Path(k))==v for k,v in original["bindings"].items())
    control = out/"profile-preflight-v02"
    control.mkdir()
    model,raw,streams,schedule,_,ledger,rare = study.manifest(control)
    assert read(control/"manifest.json")==original
    step,phase=study.STEPS[0],0
    pair=schedule[step-1]
    t = torch.full((2,),study.PHASES[phase])
    noise = study.NOISE+10000*phase+step
    state,target,_ = study.packed.train_input(streams["fit","bpe"],pair,study.VOCAB,t,noise)
    raw_state,raw_target,_ = study.packed.train_input(streams["fit","raw"],pair,256,t,noise)
    blocks = study.make_plan(target)
    selected = study.route(blocks,step,phase,0)
    traces = {}
    arms = {
        "sample":(model,state,target,blocks,selected),
        "raw":(raw,raw_state,raw_target,None,None),
        "dense":(model,state,target,None,None),
    }
    for name,(net,x,y,b,s) in arms.items():
        with profile(activities=[ProfilerActivity.CPU],record_shapes=True) as prof:
            timing=study.backward(net,x,y,t,rare,b,s,collect=False)["elapsed"]
        events = {k.key:{"calls":k.count,"cpu_self_us":k.self_cpu_time_total,"cpu_total_us":k.cpu_time_total}
                  for k in prof.key_averages()}
        traces[name] = {"events":events,"profiler_perturbed_timing":timing}
    sample = traces["sample"]["events"]
    dense = traces["dense"]["events"]
    for key in ("aten::index_select","aten::index_add_"):
        assert sample[key]["calls"]-dense.get(key,{}).get("calls",0)>=2*len(blocks)
    projected = sum(study.BLOCK*len(c) for c in selected)
    valid = sum(b.n*len(c) for b,c in zip(blocks,selected,strict=True))
    chosen = sum(len(x) for x in selected)
    assert projected == ledger[step-1]["accounts"]["block_aligned"]["32"]["padded_kernel_normalization_elements"]
    signatures = {
        "blocks":len(blocks),"projected_logits":projected,"active_logits":valid,
        "head_parameter_rows_indexed":chosen,"head_weight_bias_values_indexed":chosen*25,
        "active_hidden_read_elements":int((target!=-100).sum())*24,
        "optimizer_dense_weight_bias_elements":study.VOCAB*25,
    }
    summary = {"detailed":traces,"fixed_batch":signatures,"step":step,"phase":phase,
               "cache":{"fit38":ordered_cache(ledger[:243]),"fit40":ordered_cache(ledger)},
               "protocol":sha(proto),"formal_reference_read":False}
    save(out/"profile.json",summary)
    print("Shape",signatures,"cache",summary["cache"],flush=True)
    for k,trace in traces.items():
        print(k,{op:trace["events"].get(op,{}).get("calls",0) for op in (
            "aten::index_select","aten::index_add_","aten::addmm","aten::_log_softmax",
            "aten::_log_softmax_backward_data")},flush=True)


if __name__ == "__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    torch.set_num_threads(1)
    run(args.out)
