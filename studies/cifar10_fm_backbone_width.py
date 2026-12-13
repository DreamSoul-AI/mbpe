"""Train and compare the original and narrower dense CIFAR-10 flow backbones."""
import argparse
from contextlib import nullcontext
from hashlib import sha256
from itertools import islice
from math import sqrt
from pathlib import Path
from time import perf_counter

import numpy as np
import psutil
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.flop_counter import FlopCounterMode

import cifar10_bpe80_lowrank_head as prior
import cifar10_discrete_fm_budget as flow
from cifar10_bpe80_lowrank_opt import roundtrip
from cifar10_fm_compute import CompleteBudget, convolution_terms
from cifar10_fm_cost_ledger import read, sha
from cifar10_fm_length_template import save


ROOT=Path("tmp/2026-12-08-cifar-backbone-width")
LEDGER=prior.PREVIOUS/"position-ledger.npz"
TARGET=2**36
SEED=flow.SEED
NOISE=291208370
DRAW_SEED=291208152
WIDTHS=(24,16)
CLASSES={"raw":256,"bpe":1280}
NAMES=("raw24","raw16","bpe24","bpe16")
PHASES=prior.PHASES


def digest(tensor):
    return sha256(tensor.detach().contiguous().numpy().tobytes()).hexdigest()


def packed_streams():
    manifest=read(prior.PREVIOUS/"protocol.json")
    audit=read(prior.PREVIOUS.parent/"audit/main-readback.json")
    assert not manifest["formal_data_read"] and sha(LEDGER)==audit["sha256"]["run/position-ledger.npz"]
    codec=read(prior.CODEC/"report.json")
    assert codec["fit80_sha256"]==sha(prior.CODEC/"fit80-bpe.json")
    words=[bytes.fromhex(x) for x in codec["fit80_words"]]
    assert len(words)==1280 and len(set(words))==1280 and words[:256]==[bytes([i]) for i in range(256)]
    streams={}
    with np.load(LEDGER,allow_pickle=False) as z:
        schedule=z["fit_pairs"]
        for role in ("fit","dev"):
            for arm,classes in CLASSES.items():
                ids,lengths=(z[f"{role}_{arm}_{x}"] for x in ("ids","lengths"))
                assert int(lengths.sum())==len(ids) and int(ids.max())<classes
                if arm=="raw":
                    assert (lengths==3072).all()
                streams[role,arm]=np.split(ids,np.cumsum(lengths)[:-1])
    np.testing.assert_array_equal(schedule,np.stack(list(islice(flow.groups(80),len(schedule)))))
    assert sha256(np.concatenate(streams["fit","bpe"]).astype("<u2").tobytes()).hexdigest()==codec["fit80_id_payload_sha256"]
    for (role,arm),rows in streams.items():
        ids=manifest[f"{role}_identities"]
        assert len(rows)==len(ids)==(80 if role=="fit" else 20)
        if arm=="bpe":
            roundtrip(rows,words,ids)
        else:
            for row,expected in zip(rows,ids,strict=True):
                rgb=flow.pilot.pixels(row.astype(np.uint8))
                assert sha256(rgb.tobytes()).hexdigest()==expected
    return manifest,words,streams,schedule


def init_model(classes,width):
    torch.manual_seed(SEED)
    full=flow.pilot.Endpoint(1280)
    if classes==1280 and width==24:
        return full
    model=flow.pilot.Endpoint(classes)
    if width==16:
        model.input=nn.Conv1d(flow.pilot.EMBED+1,width,3,padding=1)
        model.body=nn.Conv1d(width,width,3,padding=1)
        model.head=nn.Conv1d(width,classes,1)
    scale=sqrt(24/width)
    with torch.no_grad():
        model.embedding.weight[:classes].copy_(full.embedding.weight[:classes])
        model.embedding.weight[classes].copy_(full.embedding.weight[1280])
        model.input.weight.copy_(full.input.weight[:width])
        model.input.bias.copy_(full.input.bias[:width])
        model.body.weight.copy_(full.body.weight[:width,:width]*scale)
        model.body.bias.copy_(full.body.bias[:width]*scale)
        model.head.weight.copy_(full.head.weight[:classes,:width]*scale)
        model.head.bias.copy_(full.head.bias[:classes]*scale)
    return model


def init_facts():
    result={}
    for width in WIDTHS:
        models={arm:init_model(classes,width) for arm,classes in CLASSES.items()}
        for key,x in models["raw"].state_dict().items():
            y=models["bpe"].state_dict()[key]
            if key=="embedding.weight":
                y=torch.cat((y[:256],y[1280:1281]))
            elif key.startswith("head."):
                y=y[:256]
            assert torch.equal(x,y),key
        for arm,model in models.items():
            result[f"{arm}{width}"]={"params":sum(x.numel() for x in model.parameters()),
                "shared_overlay":flow.overlay(model),"weights":{k:digest(v) for k,v in model.state_dict().items()}}
    for arm in CLASSES:
        full=init_model(CLASSES[arm],24)
        small=init_model(CLASSES[arm],16)
        scale=sqrt(24/16)
        torch.testing.assert_close(small.body.weight,full.body.weight[:16,:16]*scale,atol=0.,rtol=0.)
        torch.testing.assert_close(small.head.weight,full.head.weight[:,:16]*scale,atol=0.,rtol=0.)
    return result


def stopping(rows,schedule,classes,width):
    ledger=CompleteBudget(TARGET)
    for i,j in schedule:
        padded=2*max(len(rows[i]),len(rows[j]))
        cost=6*width*(39+3*width+classes)*padded
        if not ledger.fits_closer(cost):
            break
        ledger.commit(cost)
    ledger.check()
    return {"steps":ledger.steps,"flop":ledger.total}


def preflight(out):
    manifest,words,streams,schedule=packed_streams()
    plan={f"{arm}{width}":stopping(streams["fit",arm],schedule,classes,width)
          for arm,classes in CLASSES.items() for width in WIDTHS}
    for arm in CLASSES:
        assert plan[f"{arm}16"]["steps"]>=1.4*plan[f"{arm}24"]["steps"]
    costs=[q["flop"] for q in plan.values()]
    assert max(costs)-min(costs)<=.05*TARGET
    rng=np.random.default_rng(291208151)
    lengths=rng.choice(list(map(len,streams["fit","bpe"])),size=8)
    identities=[{"identity":f"mbpe-width36-dev-v1-{i:02d}","flow_seed":291208700+2*i,
                 "constraint_seed":291208701+2*i,"bpe_length":int(n)} for i,n in enumerate(lengths)]
    source=(ROOT/"protocol.md",Path(__file__),LEDGER,prior.PREVIOUS/"protocol.json",prior.CODEC/"report.json")
    save(out/"preflight.json",{"fit":manifest["fit_identities"],"dev":manifest["dev_identities"],
         "schedule_sha256":sha256(schedule.astype("<i8").tobytes()).hexdigest(),"target":TARGET,"plans":plan,
         "init":init_facts(),"identities":identities,"policy":"ordinary training CE; score generation only after forecast gate",
         "binding":{str(p):sha(p) for p in source},"formal_reference_read":False})
    print("Locked four shape-based stops:",plan,flush=True)


def train_input(rows,pair,num_classes,t,noise_step):
    lengths=[len(rows[i]) for i in pair]
    target=torch.full((2,max(lengths)),-100,dtype=torch.long)
    for j,index in enumerate(pair):
        target[j,:lengths[j]]=torch.from_numpy(rows[index].astype(np.int64))
    rng=torch.Generator().manual_seed(noise_step)
    return flow.pilot.transition(target,t,num_classes,rng),target,lengths


def train_one(model,rows,schedule,budget,wide_step,init,out,arm):
    optimizer=torch.optim.AdamW(model.parameters(),lr=.001)
    rng=torch.Generator().manual_seed(SEED+1)
    shapes={}
    hooks=[]
    for key in ("input","body","head"):
        layer=getattr(model,key)
        hooks.append(layer.register_forward_hook(
            lambda module,ins,y,name=key: shapes.update({name:[list(ins[0].shape),list(y.shape)]})))
    kernels=[tuple(getattr(model,key).weight.shape) for key in ("input","body","head")]
    trace=[]
    ledger=CompleteBudget(TARGET)
    classes=model.head.out_channels
    width=model.input.out_channels
    if flow.overlay(model)!=init["shared_overlay"]:
        raise ValueError("Initial common weights differ")
    first=perf_counter()
    minimum=61
    bridge_path=out/f"{arm}-bridge.pt"
    early_path=out/f"{arm}-common61.pt"
    main_path=out/f"{arm}.pt"
    for i,pair in enumerate(schedule[:budget["steps"]],start=1):
        t=torch.rand(2,generator=rng)
        seed=NOISE+i
        state,target,lengths=train_input(rows,pair,classes,t,seed)
        optimizer.zero_grad(set_to_none=True)
        shapes.clear()
        mask=target!=-100
        with (FlopCounterMode(display=False) if i==1 else nullcontext()) as profiler:
            logits=model(state,t,mask)
            loss=F.cross_entropy(logits,target)
            assert torch.isfinite(loss) and logits.shape==(2,classes,max(lengths))
            loss.backward()
        terms=convolution_terms(list(shapes.values()),kernels)
        total=sum(sum(z.values()) for z in terms.values())
        assert total==6*width*(39+3*width+classes)*target.numel()
        if i==1:
            actual=sum(x for k,x in profiler.get_flop_counts()["Global"].items() if "convolution" in str(k))
            assert actual==total and all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
            assert torch.count_nonzero(model.embedding.weight.grad[model.embedding.padding_idx])==0
        ledger.commit(total)
        optimizer.step()
        trace.append({"step":i,"fit_indices":pair.tolist(),"target_sha256":digest(target),"noise_sha256":digest(state),
                      "time":t.tolist(),"noise_seed":seed,"lengths":lengths,"paid":target.numel(),"active":sum(lengths),
                      "shape":dict(shapes),"logits":logits.numel(),"terms":terms,"work":total,"cumulative":ledger.total,
                      "ce":float(loss.detach())})
        checkpoint={"model":model.state_dict(),"width":width,"classes":classes,"steps":i,"work":ledger.total,"arm":arm}
        if i==minimum and i!=budget["steps"] and i!=wide_step:
            torch.save(checkpoint,early_path)
        if i==wide_step and i!=budget["steps"]:
            torch.save(checkpoint,bridge_path)
        if i==budget["steps"]:
            torch.save({**checkpoint,"optimizer":optimizer.state_dict(),"time_rng":rng.get_state(),
                        "initial":init["shared_overlay"]},main_path)
    for hook in hooks:
        hook.remove()
    ledger.check()
    assert len(trace)==budget["steps"] and ledger.total==budget["flop"]
    assert any(digest(model.state_dict()[k])!=v for k,v in init["weights"].items() if k.startswith("body."))
    elapsed=perf_counter()-first
    save(out/f"{arm}-trace.json",trace)
    sums={key:sum(x[key] for x in trace) for key in ("paid","active","logits")}
    save(out/f"{arm}-train.json",{"arm":arm,"train_s":elapsed,"steps":ledger.steps,"flop":ledger.total,**sums,
         "pad":sums["paid"]-sums["active"],"first_actual_flop":actual,
         "first_shape":trace[0]["shape"],"last_ce":trace[-1]["ce"],
         "per_layer":{n:sum(sum(row["terms"][n].values()) for row in trace) for n in trace[0]["terms"]},
         "trace_sha256":sha(out/f"{arm}-trace.json"),"weights_sha256":sha(main_path),
         "bridge_sha256":sha(bridge_path) if bridge_path.is_file() else None})
    print(arm,ledger.steps,ledger.total,elapsed,flush=True)


def check_study(out):
    plan=read(out/"preflight.json")
    assert not plan["formal_reference_read"]
    assert all(sha(Path(p))==h for p,h in plan["binding"].items())
    return plan


def train(out):
    plan=check_study(out)
    _,words,streams,schedule=packed_streams()
    assert len(words)==1280 and len(schedule)==972
    assert plan["schedule_sha256"]==sha256(schedule.astype("<i8").tobytes()).hexdigest()
    for label in NAMES:
        arm,width=("raw" if label.startswith("raw") else "bpe"),int(label[-2:])
        train_one(init_model(CLASSES[arm],width),streams["fit",arm],schedule,plan["plans"][label],
                  plan["plans"][f"{arm}24"]["steps"],plan["init"][label],out,label)
    a,b,c,d=[read(out/f"{name}-trace.json") for name in NAMES]
    for wide,small in ((a,b),(c,d)):
        for old,new in zip(wide,small[:len(wide)],strict=True):
            assert all(old[k]==new[k] for k in ("fit_indices","noise_sha256","time","target_sha256"))
    for left,right in zip(b,d):
        assert all(left[k]==right[k] for k in ("fit_indices","time","noise_seed"))


def load_result(out,label,bridge=False):
    checkpoint=torch.load(out/f"{label}{'-bridge' if bridge else ''}.pt",map_location="cpu",weights_only=True)
    width,classes=checkpoint["width"],checkpoint["classes"]
    assert label==checkpoint["arm"] and str(width) in label
    model=init_model(classes,width)
    model.load_state_dict(checkpoint["model"],strict=True)
    return model.eval(),checkpoint["steps"]


@torch.inference_mode()
def predict(out):
    plan=check_study(out)
    _,words,streams,schedule=packed_streams()
    widths=np.array(list(map(len,words)))
    values={}
    rng=np.random.default_rng(DRAW_SEED)
    picks=rng.integers(20,size=(1999,20))
    for arm,classes in CLASSES.items():
        rows=streams["dev",arm]
        wide,wide_steps=load_result(out,f"{arm}24")
        final,final_steps=load_result(out,f"{arm}16")
        bridge,bridge_steps=load_result(out,f"{arm}16",bridge=True)
        assert bridge_steps==wide_steps and final_steps==plan["plans"][f"{arm}16"]["steps"]
        models=(wide,bridge,final)
        counts=np.zeros((3,20,3),dtype=np.int64)
        sums=np.zeros((3,20,3,3))
        for phase,t_value in enumerate(PHASES):
            for i in range(10):
                pair=(2*i,2*i+1)
                time=torch.full((2,),t_value)
                noise,target,lengths=train_input(rows,pair,classes,time,NOISE+100000+1000*phase+i)
                mask=target!=-100
                for image,pos in enumerate(pair):
                    length=lengths[image]
                    is_changed=noise[image,:length]!=target[image,:length]
                    long=torch.from_numpy(widths[rows[pos]]>=2) if arm=="bpe" else torch.zeros(length,dtype=torch.bool)
                    counts[phase,pos]=length,int(is_changed.sum()),int(long.sum())
                for m,model in enumerate(models):
                    scores=model(noise,time,mask)
                    ce=F.cross_entropy(scores,target,reduction="none")
                    assert torch.isfinite(ce).all()
                    for image,pos in enumerate(pair):
                        length=lengths[image]
                        changed=noise[image,:length]!=target[image,:length]
                        long=torch.from_numpy(widths[rows[pos]]>=2) if arm=="bpe" else torch.zeros(length,dtype=torch.bool)
                        losses=ce[image,:length].double()
                        sums[phase,pos,m]=float(losses.sum()),float(losses[changed].sum()),float(losses[long].sum())
        metrics=("all","observed_id_differs","multibyte") if arm=="bpe" else ("all","observed_id_differs")
        details={}
        for contrast,a,b in (("equal_budget",2,0),("equal_updates",1,0),("extra_updates_at16",2,1)):
            row={}
            for k,name in enumerate(metrics):
                delta=sums[:,:,a,k]-sums[:,:,b,k]
                den=counts[:,:,k]
                sims=delta[:,picks].sum(axis=2)/den[:,picks].sum(axis=2)
                row[name]={"delta":(delta.sum(axis=1)/den.sum(axis=1)).tolist(),
                           "upper95":np.quantile(sims,.95,axis=1).tolist(),
                           "lower95":np.quantile(sims,.05,axis=1).tolist(),
                           "wide":(sums[:,:,0,k].sum(axis=1)/den.sum(axis=1)).tolist(),
                           "narrow_bridge":(sums[:,:,1,k].sum(axis=1)/den.sum(axis=1)).tolist(),
                           "narrow_final":(sums[:,:,2,k].sum(axis=1)/den.sum(axis=1)).tolist()}
            details[contrast]=row
        with (out/f"{arm}-predictions.npz").open("xb") as f:
            np.savez_compressed(f,sums=sums,counts=counts,phases=PHASES,
                                steps=np.array([wide_steps,bridge_steps,final_steps]))
        values[arm]=details
    bpe=values["bpe"]["equal_budget"]
    bounds=bpe["all"]["upper95"]
    limits={"update_advantage_min":.4,"early_total_ce_upper95_max":.05,
            "late_total_ce_upper95_max":-.05,"late_multibyte_ce_upper95_max":.1}
    steps=plan["plans"]
    gate=(steps["bpe16"]["steps"]>=1.4*steps["bpe24"]["steps"] and
          all(x<=.05 for x in bounds[:2]) and bounds[-1]<=-.05 and bpe["multibyte"]["upper95"][-1]<=.1)
    save(out/"prediction.json",{"phase":PHASES,"steps":steps,"values":values,"generation_gate":gate,
         "limits":limits,"primary_scope":"within same representation; CE is a gate for RGB8 evaluation",
         "formal_reference_read":False})
    print("Generation gate:",gate,"BPE all-token U95",bounds,
          "late multibyte U95",bpe["multibyte"]["upper95"][-1],flush=True)


@torch.inference_mode()
def sample(out):
    from cifar10_fm_sample_shards import generate
    from cifar10_fm_reference_growth import bpe_paths
    plan=check_study(out)
    assert read(out/"prediction.json")["generation_gate"]
    _,words,_,_=packed_streams()
    widths=np.array(list(map(len,words)))
    reach=flow.pilot.reachability(widths,max(r["bpe_length"] for r in plan["identities"]))
    captured={}
    for label in NAMES:
        model,_=load_result(out,label)
        stats=[]
        folder=out/f"{label}-objects"
        folder.mkdir()
        for item in plan["identities"]:
            row={**item,"failure":None}
            try:
                if label.startswith("bpe"):
                    bundle,facts=bpe_paths(model,words,widths,reach,item)
                    bundle["rgb"]=bundle.pop("exact_rgb")
                    bundle["ids"]=bundle.pop("exact_ids")
                    row.update(facts)
                else:
                    status,ids,free,rgb=generate(model,words[:256],None,[item])[0]
                    assert status["failure"] is None and np.array_equal(ids,free)
                    bundle={"rgb":rgb,"ids":ids,"free_ids":free}
                    row["free_length"]=status["free_bytes"]
                rgb=bundle["rgb"]
                assert rgb.dtype==np.uint8 and rgb.shape==(32,32,3)
                decoded=flow.pilot.pixel_rows(words,bundle["ids"])
                np.testing.assert_array_equal(flow.pilot.pixels(decoded),rgb)
                p=folder/f"{item['identity']}.npz"
                with p.open("xb") as fp:
                    np.savez_compressed(fp,**bundle)
                row.update(path=str(p),sha256=sha(p),rgb_sha256=sha256(rgb.tobytes()).hexdigest())
            except (AssertionError,ValueError,RuntimeError) as exc:
                row["failure"]=f"{type(exc).__name__}: {exc}"
            stats.append(row)
        captured[label]={"rows":stats,"attempts":len(stats),"successes":sum(r["failure"] is None for r in stats)}
    save(out/"samples.json",captured)
    print("Valid RGB8:",{k:v["successes"] for k,v in captured.items()},flush=True)


@torch.inference_mode()
def score(out):
    from transformers import ViTForImageClassification,ViTImageProcessor
    from cifar10_discrete_fm_smoke import ASSET,features,mmd
    from cifar10_fm_blind_decision import frequencies,kernel,sampled_effect
    from cifar10_fm_reference_coverage import OUT as COVER
    plan=check_study(out)
    samples=read(out/"samples.json")
    if not all(row["attempts"]==row["successes"]==len(plan["identities"]) for row in samples.values()):
        save(out/"quality.json",{"valid":False,"samples":samples,"formal_reference_read":False})
        return
    with np.load(COVER/"run-r01/pixels.npz",allow_pickle=False) as z:
        reference,labels=z["reference"],z["labels"]
    assert [sha256(r.tobytes()).hexdigest() for r in reference]==plan["dev"]
    assert np.bincount(labels,minlength=10).tolist()==[2]*10
    with np.load(COVER/"run-r01/features.npz",allow_pickle=False) as z:
        ref=z["reference"]
    proc=ViTImageProcessor.from_pretrained(str(ASSET),local_files_only=True)
    net=ViTForImageClassification.from_pretrained(str(ASSET),local_files_only=True).eval()
    np.testing.assert_array_equal(features(reference,net,proc),ref)
    feat={}
    for label in NAMES:
        images=[]
        for sample_row,item in zip(samples[label]["rows"],plan["identities"],strict=True):
            assert all(sample_row[key]==value for key,value in item.items())
            p=Path(sample_row["path"])
            assert sha(p)==sample_row["sha256"]
            with np.load(p,allow_pickle=False) as z:
                img=z["rgb"]
            assert sha256(img.tobytes()).hexdigest()==sample_row["rgb_sha256"]
            images.append(img)
        feat[label]=features(np.stack(images),net,proc)
    rng=np.random.default_rng(DRAW_SEED)
    rweights=frequencies(rng,labels,1999)
    gweights=frequencies(rng,np.zeros(8,dtype=np.uint8),1999)
    points={label:float(mmd(x,ref)) for label,x in feat.items()}
    draws={label:sampled_effect(kernel(x,x),kernel(x,ref),gweights,rweights) for label,x in feat.items()}
    contrasts={}
    for k,terms in (("width_raw",{'raw16':1,'raw24':-1}),("width_bpe",{'bpe16':1,'bpe24':-1}),
                    ("width_x_representation",{'bpe16':1,'bpe24':-1,'raw16':-1,'raw24':1}),
                    ("narrow_bpe_minus_raw",{'bpe16':1,'raw16':-1}),("wide_bpe_minus_raw",{'bpe24':1,'raw24':-1})):
        value=sum(points[label]*weight for label,weight in terms.items())
        boot=sum(draws[label]*weight for label,weight in terms.items())
        contrasts[k]={"delta":value,"basic95":(2*value-np.quantile(boot,[.975,.025])).tolist()}
    with (out/"features.npz").open("xb") as f:
        np.savez_compressed(f,reference=ref,classes=labels,**feat)
    save(out/"quality.json",{"valid":True,"points":points,"contrasts":contrasts,"images_per_arm":8,"reference":20,
         "formal_reference_read":False,"training_seeds":1})
    print("Fixed-size actual RGB8 development comparison complete.",flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("preflight","train","predict","sample","score"))
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    torch.set_num_threads(1)
    {"preflight":preflight,"train":train,"predict":predict,"sample":sample,"score":score}[args.phase](args.out)


if __name__=="__main__":
    main()
