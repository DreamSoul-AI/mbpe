"""Exact dense CE by enabled B2 position chunks, with one backbone backward."""
from argparse import ArgumentParser
import gc
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import psutil
import torch
from torch.nn import functional as F

import cifar10_fm_bf16_dense as base
from cifar10_fm_cost_ledger import read, sha
from cifar10_fm_length_template import save


ROOT = Path("tmp/2026-12-08-cifar-exact-position-chunks")
CHUNK = 512
ORDER = (("raw","dense"),("bpe","chunk"),("bpe","dense"),("raw","chunk"))


def validate(state,target,time,classes):
    active=target!=-100
    if (state.dtype!=torch.long or target.dtype!=torch.long or target.ndim!=2
        or target.shape!=state.shape or target.size(0)!=2 or time.shape!=(2,)
        or not torch.isfinite(time).all() or ((time<0)|(time>1)).any()
        or not active.any(dim=1).all() or ((state[active]<0)|(state[active]>=classes)).any()
        or ((target[active]<0)|(target[active]>=classes)).any()):
        raise ValueError("Invalid B2 class, time, shape or active denominator")


def selected_rows(hidden,target):
    indices=torch.nonzero(target.flatten()!=-100,as_tuple=True)[0]
    if not len(indices):
        raise ValueError("Full-batch denominator is empty")
    flat=hidden.detach().transpose(1,2).contiguous().view(-1,hidden.size(1))
    return flat,target.flatten(),indices


def chunk_backward(model,state,target,time,expected_active=None,capture=False):
    hidden=model.hidden(state,time,target!=-100)
    flat,labels,indices=selected_rows(hidden,target)
    n=len(indices)
    if expected_active is not None and n!=expected_active:
        raise ValueError("Active positions disagree with the frozen B2 plan")
    grad=torch.zeros_like(flat)
    total=flat.new_zeros(())
    sizes=[]
    classes=model.head.out_channels
    for ids in indices.split(CHUNK):
        h=flat.index_select(0,ids).requires_grad_()
        z=F.linear(h,model.head.weight[:,:,0],model.head.bias)
        assert z.shape==(len(ids),classes) and z.dtype==torch.float32
        ce=F.cross_entropy(z,labels.index_select(0,ids),reduction="sum")
        (ce/n).backward()
        grad.index_copy_(0,ids,h.grad)
        total.add_(ce.detach())
        sizes.append(len(ids))
        del z,ce,h
    d_hidden=grad.view(hidden.size(0),hidden.size(2),hidden.size(1)).transpose(1,2)
    hidden.backward(d_hidden)
    return total/n,sizes,d_hidden if capture else None


def dense_backward(model,state,target,time,capture=False):
    h=model.hidden(state,time,target!=-100)
    if capture:
        h.retain_grad()
    logits=model.head(h)
    assert logits.shape==(target.size(0),model.head.out_channels,target.size(1))
    loss=base.loss_from(logits,target)
    loss.backward()
    return loss.detach(),[target.numel()],h.grad if capture else None


@torch.inference_mode()
def probability_error(model,state,target,time):
    h=model.hidden(state,time,target!=-100)
    flat,labels,indices=selected_rows(h,target)
    dense=model.head(h).transpose(1,2).reshape(-1,model.head.out_channels)
    worst=0.
    for ids in indices.split(CHUNK):
        p=dense.index_select(0,ids).log_softmax(-1)
        q=F.linear(flat.index_select(0,ids),model.head.weight[:,:,0],model.head.bias).log_softmax(-1)
        worst=max(worst,float((p-q).abs().max()))
        assert torch.isfinite(q).all()
        assert ((labels.index_select(0,ids)>=0)&(labels.index_select(0,ids)<q.size(1))).all()
    return worst


def adam_compare(a,b):
    d=[]
    for x,y in zip(a.state.values(),b.state.values(),strict=True):
        assert x.keys()==y.keys()
        d.extend(float((x[k]-y[k]).abs().max()) for k in x if isinstance(x[k],torch.Tensor))
    return max(d)


def probe(out,streams,schedule,device):
    results={}
    for arm,classes in base.REPRESENTATIONS.items():
        clock=torch.rand(2,generator=torch.Generator().manual_seed(base.SEED+1))
        state,target,time,_=base.noise_states(streams["fit",arm],schedule[0],clock,classes,base.NOISE+1,device)
        poisoned=target.clone()
        poisoned[0,17]=-100
        second_active=int((target[1]!=-100).sum())
        poisoned[1,second_active-11:second_active]=-100
        test_state=state.masked_fill(poisoned==-100,987654321)
        bad=poisoned.clone()
        bad[1,-1]=classes
        bad_state=test_state.clone()
        bad_state[0,510]=-1
        for x,y,t in ((test_state,bad,time),(bad_state,poisoned,time),(test_state,torch.full_like(target,-100),time),
                      (test_state[:,1:],poisoned,time),(test_state,poisoned,torch.full_like(time,float("nan")))):
            try:
                validate(x,y,t,classes)
            except ValueError:
                continue
            raise AssertionError("Malformed B2 accepted")
        cases={}
        for name,x,y in (("first",state,target),("sparse",test_state,poisoned)):
            validate(x,y,time,classes)
            dense=base.model_for(arm,device)
            chunk=base.model_for(arm,device)
            probability=probability_error(dense,x,y,time)
            old=torch.optim.AdamW(dense.parameters(),lr=.001)
            new=torch.optim.AdamW(chunk.parameters(),lr=.001)
            a,_,dh=dense_backward(dense,x,y,time,True)
            b,shapes,qh=chunk_backward(chunk,x,y,time,int((y!=-100).sum()),True)
            assert dh is not None and qh is not None
            assert torch.count_nonzero(qh.transpose(1,2)[y==-100])==0
            ga=torch.cat([p.grad.detach().flatten() for p in dense.parameters()]).double()
            gb=torch.cat([p.grad.detach().flatten() for p in chunk.parameters()]).double()
            cosine=float(F.cosine_similarity(ga,gb,dim=0))
            rel=float((ga-gb).norm()/ga.norm())
            old_loss,new_loss=base.check_loss(a),base.check_loss(b)
            old.step()
            new.step()
            base.master(dense,old,1)
            base.master(chunk,new,1)
            drift=max(float((u.detach()-v.detach()).abs().max()) for u,v in zip(dense.parameters(),chunk.parameters(),strict=True))
            adam=adam_compare(old,new)
            assert sum(shapes)==int((y!=-100).sum()) and max(shapes)<=CHUNK
            cases[name]={"probability_max_log_error":probability,"ce_delta":new_loss-old_loss,
                         "gradient_cosine":cosine,"gradient_relative_error":rel,
                         "hidden_gradient_max_abs":float((dh-qh).abs().max()),
                         "optimizer_state_max_abs":adam,"one_adamw_parameter_max_abs":drift,
                         "paid":y.numel(),"active":sum(shapes),"tail":shapes[-1],"chunks":len(shapes),
                         "gate":bool(probability<=8e-6 and abs(new_loss-old_loss)<=2e-6 and cosine>=.999999
                                     and rel<=3e-5 and drift<=3e-5)}
        results[arm]=cases
    passed=all(x["gate"] for a in results.values() for x in a.values())
    save(out/"numerics.json",{"pass":passed,"device":str(device),"arms":results,
                             "malformed_cases_rejected":5,"formal_reference_read":False})
    print("Probe",results,passed,flush=True)
    return passed


def freeze(out):
    panel,words,streams,schedule=base.packed.packed_streams()
    stops={arm:base.stop(arm,streams["fit",arm],schedule) for arm in base.REPRESENTATIONS}
    shared={base.packed.flow.overlay(base.model_for(arm,torch.device("cpu"))) for arm in base.REPRESENTATIONS}
    assert len(shared)==1 and not set(panel["fit_identities"])&set(panel["dev_identities"])
    contract={"fit":panel["fit_identities"],"dev":panel["dev_identities"],"overlay":shared.pop(),
              "target":base.TARGET,"stops":stops,"chunk":CHUNK,"common":min(v["steps"] for v in stops.values()),
              "formal_reference_read":False,
              "provenance":{str(p):sha(p) for p in (Path(__file__),Path(base.__file__),ROOT/"protocol.md",
                          base.packed.LEDGER,base.packed.prior.CODEC/"fit80-bpe.json")}}
    save(out/"manifest.json",contract)
    return contract,streams,schedule,np.array(list(map(len,words)),dtype=np.int64)


def resident(model,optimizer):
    return {"model_bytes":sum(p.numel()*p.element_size() for p in model.parameters()),
            "parameter_gradient_bytes":sum(p.grad.numel()*p.grad.element_size() for p in model.parameters()),
            "optimizer_cuda_bytes":sum(t.numel()*t.element_size() for s in optimizer.state.values() for t in s.values()
                                       if isinstance(t,torch.Tensor) and t.device.type=="cuda"),
            "optimizer_tensor_bytes":sum(t.numel()*t.element_size() for s in optimizer.state.values() for t in s.values()
                                       if isinstance(t,torch.Tensor))}


def tensor_vector(net):
    return torch.cat([p.detach().cpu().flatten() for p in net.parameters()]).numpy()


def train(out,tag,arm,option,contract,streams,schedule,widths,device):
    if device.type=="cuda":
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    start=perf_counter()
    net=base.model_for(arm,device)
    optimizer=torch.optim.AdamW(net.parameters(),lr=.001)
    base.synchronize(device)
    setup=perf_counter()-start
    baseline=base.gpu_memory(device)
    if device.type=="cuda":
        torch.cuda.reset_peak_memory_stats(device)
    trace=[]
    stage={}
    cap=contract["stops"][arm]["steps"]
    common=contract["common"]
    rng=torch.Generator().manual_seed(base.SEED+1)
    continuous=0.
    actual_work=0
    dense_work=0
    measured_update=chunk_backward if option=="chunk" else dense_backward
    fit=streams["fit",arm]
    classes=base.REPRESENTATIONS[arm]
    for i,pair in enumerate(schedule[:cap],1):
        started=perf_counter()
        t=torch.rand(2,generator=rng)
        x,y,time,lengths=base.noise_states(fit,pair,t,classes,base.NOISE+i,device)
        optimizer.zero_grad(set_to_none=True)
        if option=="chunk":
            loss,sizes,_=measured_update(net,x,y,time,sum(lengths))
        else:
            loss,sizes,_=measured_update(net,x,y,time)
        ce=base.check_loss(loss)
        optimizer.step()
        base.synchronize(device)
        elapsed=perf_counter()-started
        continuous+=elapsed
        old=base.packed.flow.cost(net,y.numel())
        work=old["input"]+old["body"]+6*net.head.weight.numel()*sum(sizes)
        actual_work+=work
        dense_work+=sum(old.values())
        if i in (1,common,cap):
            stage[str(i)]={"actual_flop":actual_work,"dense_flop":dense_work,"wall_s":continuous,
                           "memory":base.gpu_memory(device),"state_sha256":base.snapshot_tensor(x),
                           "target_sha256":base.snapshot_tensor(y),"resident":resident(net,optimizer)}
        trace.append({"step":i,"images":pair.tolist(),"lengths":lengths,"paid":y.numel(),"active":sum(lengths),
                      "head_sections":sizes,"num_classes":classes,"clock":t.tolist(),"noise_seed":base.NOISE+i,
                      "max_projected_logits":max(sizes)*classes,"work":work,"dense_contract":sum(old.values()),
                      "ce":ce,"step_s":elapsed})
    expected=contract["stops"][arm]["flop"]
    assert dense_work==expected and len(trace)==cap
    base.master(net,optimizer,cap)
    peak=base.gpu_memory(device)
    dev=base.assess(net,streams["dev",arm],widths,device)
    filename=out/f"{tag}.pt"
    torch.save({"weights":{k:v.detach().cpu() for k,v in net.state_dict().items()},
                "optimizer":optimizer.state_dict(),"work":actual_work,"steps":cap},filename)
    save(out/f"{tag}-trace.json",trace)
    row={"arm":arm,"option":option,"steps":cap,"actual_flop":actual_work,"dense_contract_flop":dense_work,
         "setup_s":setup,"median_update_s":float(np.median([r["step_s"] for r in trace])),
         "first_update_s":trace[0]["step_s"],"stage":stage,"baseline":baseline,"peak":peak,
         "full_s":continuous,"max_projected_logits":max(r["max_projected_logits"] for r in trace),
         "dev":dev,"checkpoint_sha256":sha(filename),"trace_sha256":sha(out/f"{tag}-trace.json")}
    print(tag,cap,actual_work,continuous,peak,flush=True)
    return row,tensor_vector(net)


def compare(d,c,dw,cw,dt,ct,device):
    assert d["steps"]==c["steps"] and d["dense_contract_flop"]==c["dense_contract_flop"]
    for key in d["stage"]:
        assert all(d["stage"][key][k]==c["stage"][key][k] for k in ("state_sha256","target_sha256"))
    for a,b in zip(dt,ct,strict=True):
        assert all(a[k]==b[k] for k in ("step","images","lengths","paid","active","clock","noise_seed","dense_contract"))
    errors=[abs(a["ce"]-b["ce"]) for a,b in zip(dt,ct,strict=True)]
    total_d=[abs(a["total"]-b["total"]) for a,b in zip(d["dev"],c["dev"],strict=True)]
    multi_d=[abs(a["multi"]-b["multi"]) for a,b in zip(d["dev"],c["dev"],strict=True) if a["multi"] is not None]
    rel=float(np.linalg.norm(dw.astype(np.float64)-cw)/np.linalg.norm(dw))
    peak_ratio=(c["peak"]["peak_allocated_bytes"]/d["peak"]["peak_allocated_bytes"] if device.type=="cuda" else None)
    return {"max_step_ce_delta":max(errors),"max_dev_total_delta":max(total_d),
            "max_dev_multi_delta":max(multi_d,default=None),"final_weight_relative_error":rel,
            "actual_flop_ratio":c["actual_flop"]/d["actual_flop"],"peak_ratio":peak_ratio,
            "time_ratio":c["full_s"]/d["full_s"],
            "gate":bool(max(errors)<=.005 and max(total_d)<=.005 and max(multi_d,default=0)<=.005 and rel<=.001),
            "actual_flop_within_5pct":bool(abs(c["actual_flop"]-base.TARGET)<=.05*base.TARGET)}


def run(out,mode,admission):
    if mode=="cuda":
        auth=read(admission)
        cpu=Path(auth["cpu_numeric_path"])
        assert auth["admitted"] and sha(cpu)==auth["cpu_numeric_sha256"] and read(cpu)["pass"]
        assert base.LAUNCH_VISIBLE_DEVICE=="0"
        os.environ["CUDA_VISIBLE_DEVICES"]=base.LAUNCH_VISIBLE_DEVICE
        assert torch.cuda.is_available() and "GPU-"+str(torch.cuda.get_device_properties(0).uuid)==auth["snapshots"][-1]["uuid"]
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
    device=torch.device("cuda:0" if mode=="cuda" else "cpu")
    out.mkdir(parents=True,exist_ok=False)
    contract,streams,schedule,widths=freeze(out)
    if not probe(out,streams,schedule,device) or mode=="preflight":
        return
    experiments=[]
    for idx,order in enumerate((ORDER,tuple(reversed(ORDER))) if mode=="cuda" else (ORDER,),1):
        cases={}
        vectors={}
        for arm,option in order:
            tag=f"r{idx}-{arm}-{option}"
            case,vector=train(out,tag,arm,option,contract,streams,schedule,widths,device)
            save(out/f"{tag}.json",case)
            cases[arm,option]=case
            vectors[arm,option]=vector
        comparisons={}
        for arm in base.REPRESENTATIONS:
            comparisons[arm]=compare(cases[arm,"dense"],cases[arm,"chunk"],vectors[arm,"dense"],vectors[arm,"chunk"],
                read(out/f"r{idx}-{arm}-dense-trace.json"),read(out/f"r{idx}-{arm}-chunk-trace.json"),device)
        experiments.append({"cells":{f"{a}-{b}":v for (a,b),v in cases.items()},"comparisons":comparisons})
    numeric=all(v["gate"] and v["actual_flop_within_5pct"] for e in experiments for v in e["comparisons"].values())
    peak=mode=="cuda" and all(e["comparisons"]["bpe"]["peak_ratio"]<=.8 and e["comparisons"]["raw"]["peak_ratio"]<=1
                             for e in experiments)
    save(out/"result.json",{"device":str(device),"roundtrip_fit":80,"roundtrip_dev":20,"experiments":experiments,
                           "numeric_and_budget_gate":numeric,"peak_gate":peak,"nominate":bool(numeric and peak),
                           "generated":False,"formal_reference_read":False})
    print("Gate",numeric,peak,[x["comparisons"] for x in experiments],flush=True)


if __name__ == "__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--mode",choices=("preflight","cpu","cuda"),required=True)
    p.add_argument("--admission",type=Path)
    a=p.parse_args()
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    torch.set_num_threads(1)
    run(a.out,a.mode,a.admission)
