"""Symmetric FP32/BF16 training on the normal dense CIFAR-10 B2 flow."""
from argparse import ArgumentParser
import gc
from hashlib import sha256
import os
from pathlib import Path
from time import perf_counter

# Historical CPU studies imported below clear CUDA_VISIBLE_DEVICES at import.
LAUNCH_VISIBLE_DEVICE = os.environ.get("CUDA_VISIBLE_DEVICES")

import numpy as np
import psutil
import torch
from torch.nn import functional as F

import cifar10_fm_backbone_width as packed
from cifar10_fm_compute import CompleteBudget, convolution_terms
from cifar10_fm_cost_ledger import read, sha
from cifar10_fm_length_template import save


ROOT = Path("tmp/2026-12-08-cifar-bf16-dense")
TARGET = 2**36
SEED = 291203
NOISE = 2912081100
REPRESENTATIONS = {"raw":256,"bpe":1280}
LAYERS = ("input","body","head")
ORDER = (("raw","fp32"),("bpe","bf16"),("bpe","fp32"),("raw","bf16"))
TIMES = (2/16,8/16,15/16)


def model_for(arm, device):
    torch.manual_seed(SEED)
    net = packed.flow.pilot.Endpoint(1280)
    if arm == "raw":
        original = net.head
        net.head = torch.nn.Conv1d(24,256,1)
        with torch.no_grad():
            net.head.weight.copy_(original.weight[:256])
            net.head.bias.copy_(original.bias[:256])
    return net.to(device)


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def noise_states(rows, pair, t, classes, seed, device):
    lengths = [len(rows[i]) for i in pair]
    target = torch.full((2,max(lengths)),-100,dtype=torch.long)
    for j,i in enumerate(pair):
        target[j,:lengths[j]] = torch.from_numpy(rows[i].astype(np.int64))
    target = target.to(device)
    time = t.to(device)
    rng = torch.Generator(device=device).manual_seed(seed)
    state = packed.flow.pilot.transition(target,time,classes,rng)
    return state,target,time,lengths


def validate_inputs(state,target,t,classes):
    active=target!=-100
    if (target.dtype!=torch.long or state.dtype!=torch.long or target.shape!=state.shape
        or t.ndim!=1 or len(t)!=len(target) or not torch.isfinite(t).all()
        or ((t<0)|(t>1)).any() or ((target[active]<0)|(target[active]>=classes)).any()
        or ((state[active]<0)|(state[active]>=classes)).any() or (active.sum(1)==0).any()
        or ((~active[:,:-1]) & active[:,1:]).any()):
        raise ValueError("Invalid active state, target, time or padding")


def loss_from(logits,target,reduction="mean"):
    return F.cross_entropy(logits.float(),target,ignore_index=-100,reduction=reduction)


def check_loss(value):
    result = float(value.detach())
    if not np.isfinite(result):
        raise FloatingPointError("Non-finite FP32 CE")
    return result


def forward(model,state,target,time,precision):
    with torch.autocast(device_type=state.device.type,dtype=torch.bfloat16,enabled=precision=="bf16"):
        logits = model(state,time,target!=-100)
    expected = torch.bfloat16 if precision=="bf16" else torch.float32
    assert logits.dtype==expected and logits.shape==(target.size(0),model.head.out_channels,target.size(1))
    loss = loss_from(logits,target)
    assert loss.dtype==torch.float32
    return logits,loss


def costs(model,n):
    terms=packed.flow.cost(model,n)
    return sum(terms.values())


def stop(arm,rows,schedule):
    m=model_for(arm,torch.device("cpu"))
    budget=CompleteBudget(TARGET)
    for a,b in schedule:
        paid=2*max(len(rows[a]),len(rows[b]))
        work=costs(m,paid)
        if not budget.fits_closer(work):
            budget.check()
            return {"steps":budget.steps,"flop":budget.total,"excluded_next":work}
        budget.commit(work)
    raise ValueError("Frozen schedule does not reach the common budget")


def load_data(out):
    panel,words,streams,schedule = packed.packed_streams()
    assert len(words)==1280 and not set(panel["fit_identities"])&set(panel["dev_identities"])
    device=torch.device("cpu")
    shared={packed.flow.overlay(model_for(arm,device)) for arm in REPRESENTATIONS}
    assert len(shared)==1
    stop_by_arm={arm:stop(arm,streams["fit",arm],schedule) for arm in REPRESENTATIONS}
    assert max(v["flop"] for v in stop_by_arm.values())-min(v["flop"] for v in stop_by_arm.values())<=.05*TARGET
    refs=(Path(__file__),ROOT/"protocol.md",packed.LEDGER,packed.prior.PREVIOUS/"protocol.json",
          packed.prior.CODEC/"fit80-bpe.json")
    contract={"provenance":{str(p):sha(p) for p in refs},"fit":panel["fit_identities"],"dev":panel["dev_identities"],
              "overlay":shared.pop(),"clock_seed":SEED+1,"noise_seed":NOISE,"stop":stop_by_arm,
              "common":min(r["steps"] for r in stop_by_arm.values()),"target":TARGET,"formal_reference_read":False}
    save(out/"manifest.json",contract)
    return contract,streams,schedule,np.array(list(map(len,words)),dtype=np.int64)


def snapshot_tensor(x):
    return sha256(x.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def master(model, optimizer, stage):
    assert all(p.dtype==torch.float32 for p in model.parameters())
    assert all(p.grad is not None and p.grad.dtype==torch.float32 and torch.isfinite(p.grad).all()
               for p in model.parameters())
    assert torch.count_nonzero(model.embedding.weight.grad[model.embedding.padding_idx])==0
    for state in optimizer.state.values():
        assert all(x.dtype==torch.float32 and torch.isfinite(x).all() for x in state.values()
                   if isinstance(x,torch.Tensor))
    if stage>0:
        assert len(optimizer.state)==len(list(model.parameters()))
        assert all(float(s["step"])==stage for s in optimizer.state.values())


def probe(out,streams,schedule, device):
    facts={}
    for arm,classes in REPRESENTATIONS.items():
        first_t = torch.rand(2,generator=torch.Generator().manual_seed(SEED+1))
        state,target,t,_=noise_states(streams["fit",arm],schedule[0],first_t,classes,NOISE+1,device)
        validate_inputs(state,target,t,classes)
        datum={}
        corrupted=target.clone()
        corrupted[0,0]=classes
        bad_state=state.clone()
        bad_state[0,0]=classes
        corrupt_mask=target.clone()
        corrupt_mask[0,1]=-100
        for x,y,clock in ((state,corrupted,t),(bad_state,target,t),(state,target,torch.tensor([float("nan"),0.])),
                          (state,corrupt_mask,t),(state,torch.full_like(target,-100),t)):
            try:
                validate_inputs(x,y,clock,classes)
            except ValueError:
                continue
            raise AssertionError("Malformed real input was not rejected")
        try:
            check_loss(torch.tensor(float("nan")))
        except FloatingPointError:
            pass
        else:
            raise AssertionError("NaN loss was not rejected")
        gradients={}
        for precision in ("fp32","bf16"):
            net=model_for(arm,device)
            optim=torch.optim.AdamW(net.parameters(),lr=.001)
            got={}
            outgoing={}
            hooks=[]
            for k in LAYERS:
                layer=getattr(net,k)
                hooks.append(layer.register_forward_hook(lambda m,i,o,k=k:got.update(
                    {k:{"shape":[list(i[0].shape),list(o.shape)],"output_dtype":str(o.dtype)}})))
                hooks.append(layer.register_full_backward_hook(lambda m,i,o,k=k:outgoing.update({k:str(o[0].dtype)})))
            logits,loss=forward(net,state,target,t,precision)
            with torch.no_grad():
                poison=state.masked_fill(target==-100,123456789)
                poisoned,_=forward(net,poison,target,t,precision)
                torch.testing.assert_close(poisoned,logits,atol=0,rtol=0)
            loss.backward()
            master(net,optim,0)
            gradients[precision]=torch.cat([p.grad.detach().reshape(-1) for p in net.parameters()]).cpu().double().numpy()
            optim.step()
            master(net,optim,1)
            for h in hooks:
                h.remove()
            dtype=str(logits.dtype)
            assert all(got[k]["output_dtype"]==outgoing[k]==dtype for k in LAYERS)
            kernel=[tuple(getattr(net,k).weight.shape) for k in LAYERS]
            terms=convolution_terms([got[k]["shape"] for k in LAYERS],kernel)
            assert sum(sum(x.values()) for x in terms.values())==costs(net,target.numel())
            datum[precision]={"loss":check_loss(loss),"forward":got,"grad_output_dtype":outgoing,
                              "loss_dtype":str(loss.dtype),"master_and_adam":str(net.head.weight.dtype),
                              "input_sha256":snapshot_tensor(state),"target_sha256":snapshot_tensor(target),
                              "paid":target.numel(),"active":int((target!=-100).sum()),"terms":terms}
        a,b=gradients["fp32"],gradients["bf16"]
        cosine=float((a@b)/(np.linalg.norm(a)*np.linalg.norm(b)))
        error=float(np.linalg.norm(a-b)/np.linalg.norm(a))
        ce=datum["bf16"]["loss"]-datum["fp32"]["loss"]
        facts[arm]={"profiles":datum,"cosine":cosine,"relative_gradient_error":error,"ce_delta":ce,
                    "gate":bool(cosine>=.995 and error<=.08 and abs(ce)<=.02),"rejected_5_inputs_and_nan":True}
    passed=all(x["gate"] for x in facts.values())
    save(out/"numerics.json",{"by_arm":facts,"pass":passed,"device":str(device)})
    print("Numerics", {k:(v["cosine"],v["relative_gradient_error"],v["ce_delta"]) for k,v in facts.items()},passed,flush=True)
    return passed


def gpu_memory(device):
    if device.type != "cuda":
        return {}
    return {"allocated_bytes":torch.cuda.memory_allocated(device),"reserved_bytes":torch.cuda.memory_reserved(device),
            "peak_allocated_bytes":torch.cuda.max_memory_allocated(device),
            "peak_reserved_bytes":torch.cuda.max_memory_reserved(device)}


@torch.inference_mode()
def assess(model,rows,vocab_widths,device):
    model.eval()
    classes=model.head.out_channels
    widths=torch.as_tensor(vocab_widths[:classes],device=device)
    records=[]
    for phase,t in enumerate(TIMES):
        losses=[]
        multiple=[]
        for start in range(0,len(rows),2):
            state,target,time,_=noise_states(rows,[start,start+1],torch.full((2,),t),classes,
                NOISE+100000+phase*1000+start,device)
            logits,loss=forward(model,state,target,time,"fp32")
            check_loss(loss)
            cross=loss_from(logits,target,"none")
            active=target!=-100
            multi=(widths[target.masked_fill(~active,0)]>1)&active
            for j in range(2):
                losses.append((float(cross[j,active[j]].sum()),int(active[j].sum())))
                multiple.append((float(cross[j,multi[j]].sum()),int(multi[j].sum())))
        n=sum(count for _,count in losses)
        mn=sum(count for _,count in multiple)
        records.append({"time":t,"total":sum(v for v,_ in losses)/n,"multi":sum(v for v,_ in multiple)/mn if mn else None,
                        "positions":n,"multi_positions":mn,"per_image":losses,"multi_per_image":multiple})
    return records


def train(out,tag,arm,precision,contract,streams,schedule,widths,device):
    if device.type=="cuda":
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    start=perf_counter()
    model=model_for(arm,device)
    optim=torch.optim.AdamW(model.parameters(),lr=.001)
    synchronize(device)
    setup=perf_counter()-start
    base=gpu_memory(device)
    if device.type=="cuda":
        torch.cuda.reset_peak_memory_stats(device)
    rows=streams["fit",arm]
    stop_at=contract["stop"][arm]
    ledger=CompleteBudget(TARGET)
    time_stream=torch.Generator().manual_seed(SEED+1)
    log=[]
    checkpoint_steps={1,contract["common"],stop_at["steps"]}
    common_s=None
    device_receipt={}
    full_s=0.
    for i,pair in enumerate(schedule[:stop_at["steps"]],1):
        started=perf_counter()
        t=torch.rand(2,generator=time_stream)
        state,target,time,lengths=noise_states(rows,pair,t,REPRESENTATIONS[arm],NOISE+i,device)
        after_inputs=perf_counter()
        optim.zero_grad(set_to_none=True)
        _,loss=forward(model,state,target,time,precision)
        loss_num=check_loss(loss)
        loss.backward()
        optim.step()
        synchronize(device)
        elapsed=perf_counter()-started
        full_s+=elapsed
        work=costs(model,target.numel())
        ledger.commit(work)
        log.append({"step":i,"indices":pair.tolist(),"times":t.tolist(),"noise":NOISE+i,"lengths":lengths,
                    "paid":target.numel(),"active":sum(lengths),"work":work,"cumulative":ledger.total,"ce":loss_num,
                    "step_s":elapsed,"input_preparation_and_transfer_host_s":after_inputs-started})
        if i==contract["common"]:
            common_s=full_s
        if i in checkpoint_steps:
            device_receipt[str(i)]={"memory":gpu_memory(device),"state_sha256":snapshot_tensor(state),
                                     "target_sha256":snapshot_tensor(target)}
    ledger.check()
    assert ledger.total==stop_at["flop"] and ledger.steps==stop_at["steps"]
    master(model,optim,ledger.steps)
    assert common_s is not None
    memory=gpu_memory(device)
    full_check=assess(model,streams["dev",arm],widths,device)
    wp=out/f"{tag}.pt"
    torch.save({"weights":{k:v.detach().cpu() for k,v in model.state_dict().items()},
                "optimizer":optim.state_dict(),"tag":tag,"steps":ledger.steps,"work":ledger.total,
                "manifest":sha(out/"manifest.json")},wp)
    save(out/f"{tag}-trace.json",log)
    return {"arm":arm,"precision":precision,"steps":ledger.steps,"work":ledger.total,
            "first_update_s":log[0]["step_s"],"median_update_s":float(np.median([r["step_s"] for r in log])),
            "setup_s":setup,"common_s":common_s,"full_s":full_s,"memory":memory,"baseline_memory":base,
            "checkpoint_io_excluded":True,"boundaries":device_receipt,"dev_fp32":full_check,
            "trace_sha256":sha(out/f"{tag}-trace.json"),"checkpoint_sha256":sha(wp),
            "timing_includes_transfer":True}


def aggregate(out, repetitions):
    reports=[]
    for idx,rows in enumerate(repetitions):
        entry={}
        for arm in REPRESENTATIONS:
            p=rows[f"{arm}-fp32"]
            b=rows[f"{arm}-bf16"]
            assert (p["steps"],p["work"],p["boundaries"].keys())==(b["steps"],b["work"],b["boundaries"].keys())
            assert all(p["boundaries"][i]["state_sha256"]==b["boundaries"][i]["state_sha256"]
                       and p["boundaries"][i]["target_sha256"]==b["boundaries"][i]["target_sha256"]
                       for i in p["boundaries"])
            a=read(out/f"r{idx+1}-{arm}-fp32-trace.json")
            z=read(out/f"r{idx+1}-{arm}-bf16-trace.json")
            keys=("step","indices","times","noise","lengths","paid","active","work","cumulative")
            assert all(all(x[k]==y[k] for k in keys) for x,y in zip(a,z,strict=True))
            dev=[{"time":x["time"],"total_delta":y["total"]-x["total"],
                  "multi_delta":None if x["multi"] is None else y["multi"]-x["multi"]}
                 for x,y in zip(p["dev_fp32"],b["dev_fp32"],strict=True)]
            assert all(x["positions"]==y["positions"] and x["multi_positions"]==y["multi_positions"]
                       for x,y in zip(p["dev_fp32"],b["dev_fp32"],strict=True))
            entry[arm]={"time_ratio":b["full_s"]/p["full_s"],"common_time_ratio":b["common_s"]/p["common_s"],
                        "peak_allocated_ratio":None if not p["memory"] else
                            b["memory"]["peak_allocated_bytes"]/p["memory"]["peak_allocated_bytes"],
                        "dev_delta":dev,"ce_gate":all(r["total_delta"]<=.02 for r in dev)
                        and (dev[-1]["multi_delta"] is None or dev[-1]["multi_delta"]<=.05)}
        entry["bpe_raw_wall_ratio_by_precision"]={p:rows[f"bpe-{p}"]["full_s"]/rows[f"raw-{p}"]["full_s"]
                                                 for p in ("fp32","bf16")}
        reports.append(entry)
    quality=all(v[arm]["ce_gate"] for v in reports for arm in REPRESENTATIONS)
    timing=all(r["bpe"]["time_ratio"]<=.90 for r in reports)
    peak=all(r["bpe"]["peak_allocated_ratio"] is not None and r["bpe"]["peak_allocated_ratio"]<=.90 for r in reports)
    return reports,quality,timing,peak


def run(out,mode,admission):
    if mode=="cuda":
        auth=read(admission)
        cpu_path=Path(auth["cpu_numeric_path"])
        assert auth["admitted"] and sha(cpu_path)==auth["cpu_numeric_sha256"] and read(cpu_path)["pass"]
        assert LAUNCH_VISIBLE_DEVICE=="0"
        os.environ["CUDA_VISIBLE_DEVICES"]=LAUNCH_VISIBLE_DEVICE
        assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
        properties=torch.cuda.get_device_properties(0)
        assert "GPU-"+str(properties.uuid)==auth["snapshots"][-1]["uuid"]
        print("Verified CUDA",properties.name,str(properties.uuid),flush=True)
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
    device=torch.device("cuda:0" if mode=="cuda" else "cpu")
    out.mkdir(parents=True,exist_ok=False)
    contract,streams,schedule,widths=load_data(out)
    print("Frozen complete stops",contract["stop"],flush=True)
    okay=probe(out,streams,schedule,device)
    if not okay or mode=="preflight":
        return
    repetitions=[]
    for idx,order in enumerate((ORDER,tuple(reversed(ORDER))) if mode=="cuda" else (ORDER,),1):
        results={}
        for arm,prec in order:
            key=f"{arm}-{prec}"
            tag=f"r{idx}-{key}"
            row=train(out,tag,arm,prec,contract,streams,schedule,widths,device)
            save(out/f"{tag}.json",row)
            results[key]=row
            print(tag,row["steps"],row["work"],row["full_s"],row["memory"],flush=True)
        repetitions.append(results)
    gates,quality,timing,peak=aggregate(out,repetitions)
    save(out/"result.json",{"device":str(device),"gates":gates,"numeric_gate":quality,
                           "gpu_wall_gate":bool(mode=="cuda" and timing),"gpu_peak_gate":bool(mode=="cuda" and peak),
                           "nominate_separate_protocol":bool(mode=="cuda" and quality and (timing or peak)),
                           "arms":repetitions,"formal_reference_read":False,"generated":False})
    print("Gates",gates,quality,timing,peak,flush=True)


if __name__ == "__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--mode",choices=("preflight","cpu","cuda"),required=True)
    p.add_argument("--admission",type=Path)
    a=p.parse_args()
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    torch.set_num_threads(1)
    run(a.out,a.mode,a.admission)
