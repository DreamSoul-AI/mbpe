"""Test fit-only visible-width offsets at the actual last BPE-80 refresh."""
import argparse
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np
import psutil
import torch
from torch import nn

import cifar10_fm_backbone_width as width
import cifar10_fm_endpoint_conditional as exact
import cifar10_fm_visible_width_calibration as pooled
from cifar10_fm_cost_ledger import read,sha
from cifar10_fm_length_template import save

ROOT=Path("tmp/2026-12-08-cifar-terminal-width-calibration")
OLD=pooled.ROOT/"run-r01"
MODES=("zero","pooled_terminal","terminal_only")
GROUPS=("all","true_single","true_multi")
SEEDS=pooled.SEEDS
BOOT_SEED=pooled.BOOT_SEED
TERMINAL=15/16
TARGET=3072


def file_binding(paths):
    return {str(p):sha(p) for p in paths}


def fit(out):
    previous=pooled.contracted(OLD)
    words,word_widths=pooled.vocabulary()
    source=pooled.SOURCE/"fit-calibration.npz"
    assert previous["files"][str(source)]==sha(source)
    with np.load(source,allow_pickle=False) as z:
        p=z["p_single"][:,-1].astype(np.float64)
        x,y,group=z["x"][-1],z["y"],z["noisy_multi"][-1]
    assert p.shape==(6,216095) and len(y)==216095
    np.testing.assert_array_equal(group,word_widths[x]>1)
    with np.load(width.LEDGER,allow_pickle=False) as z:
        np.testing.assert_array_equal(y,z["fit_bpe_ids"])
    truth=y<256
    results={}
    for row,seed in enumerate(SEEDS):
        old=previous["parameters_by_seed"][str(seed)]
        model=Path(old["checkpoint"])
        assert sha(model)==old["checkpoint_sha256"]
        new=[pooled.fit_offset(p[3*row+2,group==case],truth[group==case]) for case in (False,True)]
        results[str(seed)]={"checkpoint":str(model),"checkpoint_sha256":sha(model),"terminal":new,
                           "pooled":[x["offset"] for x in old["grouped"]]}
    bound=(Path(__file__),ROOT/"protocol.md",OLD/"fit.json",pooled.WIDTH_STUDY/"preflight.json",source,width.LEDGER)
    save(out/"fit.json",{"seeds":SEEDS,"time":TERMINAL,"fit_images":80,
         "vocabulary":len(words),"fit_observed_single":int((~group).sum()),"fit_observed_multi":int(group.sum()),
         "parameters":results,"binding":file_binding(bound),"development_data_used_for_fit":False,
         "formal_reference_read":False})
    print("Frozen terminal-only offsets:",{s:[a["offset"] for a in r["terminal"]] for s,r in results.items()},flush=True)


def manifest(out):
    p=read(out/"fit.json")
    assert not p["development_data_used_for_fit"] and not p["formal_reference_read"]
    assert p["time"]==TERMINAL and tuple(p["seeds"])==SEEDS
    assert all(sha(Path(k))==h for k,h in p["binding"].items())
    assert all(sha(Path(v["checkpoint"]))==v["checkpoint_sha256"] for v in p["parameters"].values())
    return p


def biases(row):
    return np.array(((0.,0.),row["pooled"],[x["offset"] for x in row["terminal"]]))


def width_mass(logits,widths):
    sizes=np.unique(widths)
    groups=torch.stack([logits[:,widths==n].logsumexp(dim=1) for n in sizes],dim=1)
    return sizes,groups.numpy()


def pressure(sizes,raw_group,seen,offset,uniform):
    logits=raw_group.copy()
    logits[:,0]+=offset[seen.astype(np.int64)]
    logits-=np.logaddexp.reduce(logits,axis=1,keepdims=True)
    n=len(logits)
    extra=TARGET-n*int(sizes[0])
    dp=exact.suffix(logits,sizes-sizes[0],extra)
    prob=np.exp(logits)
    expected=float((prob@sizes).sum())
    cdf=prob.cumsum(axis=1)
    cdf[:,-1]=1.
    drawn=int(sizes[(cdf<uniform[:,None]).sum(axis=1)].sum())
    return {"mass":float(dp[0,extra]),"expected_free_bytes":expected,"diagnostic_free_bytes":drawn,
            "slots":n,"failure":None}


@torch.inference_mode()
def dev_terminal(spec,widths,rows,source):
    totals={}
    p1=source["metrics"]
    observed=source["x"]
    pressure_rows=[]
    actual_terminal_ce=np.empty((len(SEEDS),len(MODES),len(source["y"])),dtype=np.float64)
    for row,seed in enumerate(SEEDS):
        info=spec["parameters"][str(seed)]
        model=pooled.model_at(info["checkpoint"],16,93)
        trials=biases(info)
        start=0
        worst_ce_delta=0.
        archived_probability_approximation_error=0.
        for batch in range(10):
            pair=(2*batch,2*batch+1)
            time=torch.full((2,),TERMINAL)
            x,y,lengths=width.train_input(rows,pair,1280,time,width.NOISE+102000+batch)
            active=y!=-100
            scores=model(x,time,active).transpose(1,2)
            for j,n in enumerate(lengths):
                image=2*batch+j
                xs=x[j,:n].numpy()
                ys=y[j,:n].numpy()
                np.testing.assert_array_equal(xs,observed[-1,start:start+n])
                np.testing.assert_array_equal(ys,source["y"][start:start+n])
                seen=widths[xs]>1
                uniform=np.random.default_rng(291208884+image).random(n)
                tensor=scores[j,:n].double()
                sizes,raw_group=width_mass(tensor,widths)
                probe=tensor.logsumexp(dim=1)
                np.testing.assert_allclose((torch.as_tensor(raw_group[:,0])-probe).exp().numpy(),
                                           p1[3*row+2,-1,start:start+n,0],atol=2e-6,rtol=0)
                if image==0:
                    _,ref_lens,supported,_=exact.prepare(tensor.numpy(),widths,n)
                    np.testing.assert_array_equal(sizes,supported)
                    np.testing.assert_allclose(raw_group-probe.numpy()[:,None],ref_lens,atol=2e-12,rtol=0)
                true_single=ys<256
                record={}
                for index,(mode,offset) in enumerate(zip(MODES,trials,strict=True)):
                    try:
                        record[mode]=pressure(sizes,raw_group,seen,offset,uniform)
                    except ValueError as e:
                        record[mode]={"failure":str(e),"slots":n}
                    add=offset[seen.astype(np.int64)]
                    shifted_groups=raw_group.copy()
                    shifted_groups[:,0]+=add
                    selected=tensor[torch.arange(n),y[j,:n]].numpy()+add*true_single
                    score=np.logaddexp.reduce(shifted_groups,axis=1)-selected
                    actual_terminal_ce[row,index,start:start+n]=score
                    if image in (0,19):
                        adjusted=tensor.clone()
                        adjusted[:,:256]+=torch.as_tensor(add)[:,None]
                        actual=adjusted.logsumexp(dim=1)-adjusted[torch.arange(n),y[j,:n]]
                        p=p1[3*row+2,-1,start:start+n].astype(np.float64)
                        projected=p[:,4]+pooled.update_ce(p[:,0],seen,true_single,offset)
                        archived_probability_approximation_error=max(archived_probability_approximation_error,
                                                                      float(np.max(np.abs(actual.numpy()-projected))))
                        delta=float(np.max(np.abs(actual.numpy()-score)))
                        assert delta<2e-12
                        worst_ce_delta=max(worst_ce_delta,delta)
                pressure_rows.append({"seed":seed,"image":image,"observed_sha256":width.digest(x[j,:n]),
                                      "active":int(active[j].sum()),"modes":record})
                start+=n
        assert start==len(source["y"])
        totals[str(seed)]={"direct_logits_nll_max_error":worst_ce_delta,
                           "archived_float32_probability_nll_approx_error":archived_probability_approximation_error}
    return totals,pressure_rows,actual_terminal_ce


def ce_table(source,terminal_ce):
    data=source["metrics"]
    y,widths,images=(source[k] for k in ("y","size","image"))
    true_single=y<256
    picks=np.random.default_rng(BOOT_SEED).integers(20,size=(1999,20))
    values=np.zeros((2,len(pooled.PHASES),3,20,len(GROUPS)))
    support=np.zeros((20,len(GROUPS),2),dtype=np.int64)
    cells=(np.ones(len(y),dtype=bool),true_single,~true_single)
    for g,mask in enumerate(cells):
        support[:,g,0]=np.bincount(images[mask],minlength=20)
        support[:,g,1]=np.bincount(images[mask],weights=widths[mask],minlength=20)
    for m in range(len(SEEDS)):
        for k,t in enumerate(pooled.PHASES):
            original=data[3*m+2,k].astype(np.float64)
            for j in range(len(MODES)):
                score=terminal_ce[m,j] if t==TERMINAL else original[:,4]
                for g,mask in enumerate(cells):
                    values[m,k,j,:,g]=np.bincount(images[mask],weights=score[mask],minlength=20)
    stats={}
    for g,group in enumerate(GROUPS):
        stats[group]={}
        for k,unit in enumerate(("per_word","per_original_byte")):
            n=support[:,g,k]
            totals=values[...,g]
            delta=totals-totals[:,:,0:1,:]
            paired=delta[...,picks].sum(axis=-1)/n[picks].sum(axis=-1)
            stats[group][unit]={"support":int(n.sum()),"ce":(totals.sum(axis=-1)/n.sum()).tolist(),
                 "delta_zero":(delta.sum(axis=-1)/n.sum()).tolist(),"upper95":np.quantile(paired,.95,axis=-1).tolist(),
                 "lower95":np.quantile(paired,.05,axis=-1).tolist()}
    full=np.asarray(stats["all"]["per_word"]["upper95"])[:,:,2]
    single=np.asarray(stats["true_single"]["per_word"]["upper95"])[:,:,2]
    multi=np.asarray(stats["true_multi"]["per_word"]["upper95"])[:,-1,2]
    gate=bool((full<=.05).all() and (single<=.05).all() and (multi<=-.1).all())
    return stats,values,support,{"passes":gate,"late_multi_upper95":multi.tolist(),
                                 "all_upper95":full.tolist(),"true_single_upper95":single.tolist()}


def dev_summary(rows):
    result={}
    good=True
    for seed in SEEDS:
        result[str(seed)]={}
        matched=[x for x in rows if x["seed"]==seed]
        assert len(matched)==20
        for mode in MODES:
            fields=[x["modes"][mode] for x in matched]
            good_fields=[v for v in fields if v["failure"] is None]
            good=good and len(good_fields)==20
            result[str(seed)][mode]={"attempted":20,"finite":len(good_fields),
                  "negative_log_mass":float(np.mean([-x["mass"] for x in good_fields])) if good_fields else None,
                  "free_mae":float(np.mean([abs(x["diagnostic_free_bytes"]-TARGET) for x in good_fields])) if good_fields else None}
    return result, good and all(r["terminal_only"]["negative_log_mass"]<=r["zero"]["negative_log_mass"]
                                for r in result.values())


def dev(out):
    started=perf_counter()
    spec=manifest(out)
    words,widths=pooled.vocabulary()
    _,words_again,streams,_=width.packed_streams()
    assert words==words_again
    asset=pooled.SOURCE/"dev-panel.npz"
    report=read(pooled.SOURCE/"report.json")
    assert not report["formal_reference_read"] and report["payloads"]["dev-panel.npz"]==sha(asset)
    with np.load(asset,allow_pickle=False) as z:
        source={k:z[k] for k in ("x","y","size","metrics","image","noisy_multi")}
    assert source["metrics"].shape==(6,3,56068,5)
    np.testing.assert_array_equal(source["y"],np.concatenate(streams["dev","bpe"]))
    np.testing.assert_array_equal(source["noisy_multi"],widths[source["x"]]>1)
    probe,rows,terminal_ce=dev_terminal(spec,widths,streams["dev","bpe"],source)
    ce,values,support,gate=ce_table(source,terminal_ce)
    by_seed,pressure_gate=dev_summary(rows)
    with (out/"dev-per-image.npz").open("xb") as f:
        np.savez_compressed(f,values=values,support=support)
    save(out/"dev-terminal-rows.json",rows)
    save(out/"dev.json",{"fit_sha256":sha(out/"fit.json"),"dev_source_sha256":sha(asset),
         "modes":MODES,"seeds":SEEDS,"phases":pooled.PHASES,"ce":ce,"ce_gate":gate,
         "dev_terminal":by_seed,"dev_terminal_parity":probe,"dev_terminal_gate":pressure_gate,
         "proceed_to_generation":bool(gate["passes"] and pressure_gate),
         "formal_reference_read":False,"seconds":perf_counter()-started})
    print("CE gate, dev exact length gate:",gate["passes"],pressure_gate,flush=True)


class LastRefresh(nn.Module):
    def __init__(self,model,widths,offset):
        super().__init__()
        self.model=model
        self.register_buffer("wide",torch.as_tensor(widths>1))
        self.register_buffer("offset",torch.as_tensor(offset,dtype=torch.float32))
        self.inputs=[]
        self.calls=[]

    def forward(self,state,time,active):
        actual=float(time[0])
        assert torch.all(time==actual)
        self.calls.append(actual)
        self.inputs.append(width.digest(state))
        z=self.model(state,time,active)
        if actual==TERMINAL:
            observed=self.wide[state.masked_fill(~active,0)]
            add=self.offset[observed.long()].masked_fill(~active,0.)
            z[:,:256]+=add[:,None,:]
        return z


@torch.inference_mode()
def sample(out):
    from cifar10_fm_reference_growth import bpe_paths

    spec=manifest(out)
    gate=read(out/"dev.json")
    assert gate["fit_sha256"]==sha(out/"fit.json") and gate["proceed_to_generation"]
    plan=width.check_study(pooled.WIDTH_STUDY)
    words,widths=pooled.vocabulary()
    identities=plan["identities"]
    assert len(identities)==8 and len({i["identity"] for i in identities})==8
    reach=width.flow.pilot.reachability(widths,max(x["bpe_length"] for x in identities))
    receipts={}
    for seed in SEEDS:
        info=spec["parameters"][str(seed)]
        base=pooled.model_at(info["checkpoint"],16,93)
        mode_dir={}
        receipts[str(seed)]={}
        for mode in MODES:
            mode_dir[mode]=out/f"samples-{seed}-{mode}"
            mode_dir[mode].mkdir()
            receipts[str(seed)][mode]=[]
        for item in identities:
            original=None
            for mode,offset in zip(MODES,biases(info),strict=True):
                row={**item,"failure":None}
                model=LastRefresh(base,widths,offset)
                try:
                    packet,facts=bpe_paths(model,words,widths,reach,item)
                    assert model.calls==[i/16 for i in range(16)] and len(model.inputs)==16
                    if mode=="zero":
                        original=model.inputs.copy()
                    else:
                        assert original is not None and model.inputs==original
                    ids=packet["exact_ids"]
                    data=width.flow.pilot.pixel_rows(words,ids)
                    rgb=packet["exact_rgb"]
                    np.testing.assert_array_equal(width.flow.pilot.pixels(data),rgb)
                    assert len(data)==TARGET and rgb.shape==(32,32,3) and rgb.dtype==np.uint8
                    p=mode_dir[mode]/f"{item['identity']}.npz"
                    with p.open("xb") as f:
                        np.savez_compressed(f,**packet)
                    row.update(facts,path=str(p),sha256=sha(p),prefix_states=model.inputs,
                               terminal_rgb_sha256=sha256(rgb.tobytes()).hexdigest())
                except (AssertionError,ValueError,RuntimeError) as exc:
                    row["failure"]=f"{type(exc).__name__}: {exc}"
                receipts[str(seed)][mode].append(row)
            print(seed,item["identity"],"retained",flush=True)
    save(out/"samples.json",receipts)


@torch.inference_mode()
def score(out):
    from transformers import ViTForImageClassification,ViTImageProcessor
    from cifar10_discrete_fm_smoke import ASSET,features,mmd
    from cifar10_fm_blind_decision import frequencies,kernel,sampled_effect
    from cifar10_fm_reference_coverage import OUT as COVER

    plan=width.check_study(pooled.WIDTH_STUDY)
    spec=manifest(out)
    assert read(out/"dev.json")["proceed_to_generation"]
    receipt=read(out/"samples.json")
    failures={seed:{mode:[r for r in rows if r["failure"] is not None] for mode,rows in group.items()}
              for seed,group in receipt.items()}
    counts={seed:{mode:[len(rows),sum(r["failure"] is None for r in rows)] for mode,rows in group.items()}
            for seed,group in receipt.items()}
    if not all(v==[8,8] for by_mode in counts.values() for v in by_mode.values()):
        save(out/"quality.json",{"passes":False,"counts":counts,"failures":failures,"formal_reference_read":False})
        return
    with np.load(COVER/"run-r01/pixels.npz",allow_pickle=False) as z:
        refs,labels=z["reference"],z["labels"]
    assert [sha256(r.tobytes()).hexdigest() for r in refs]==plan["dev"]
    with np.load(COVER/"run-r01/features.npz",allow_pickle=False) as z:
        reference=z["reference"]
    proc=ViTImageProcessor.from_pretrained(str(ASSET),local_files_only=True)
    net=ViTForImageClassification.from_pretrained(str(ASSET),local_files_only=True).eval()
    np.testing.assert_array_equal(reference,features(refs,net,proc))
    rng=np.random.default_rng(BOOT_SEED)
    rw=frequencies(rng,labels,1999)
    gw=frequencies(rng,np.zeros(8,dtype=np.uint8),1999)
    summary={}
    for seed in map(str,spec["seeds"]):
        outputs,boot={},{}
        for mode in MODES:
            rows=receipt[seed][mode]
            images=[]
            for row,item,zero in zip(rows,plan["identities"],receipt[seed]["zero"],strict=True):
                assert row["prefix_states"]==zero["prefix_states"] and all(row[k]==v for k,v in item.items())
                p=Path(row["path"])
                assert sha(p)==row["sha256"]
                with np.load(p,allow_pickle=False) as z:
                    rgb=z["exact_rgb"]
                assert sha256(rgb.tobytes()).hexdigest()==row["terminal_rgb_sha256"]
                images.append(rgb)
            x=features(np.stack(images),net,proc)
            outputs[mode]={"mmd2":float(mmd(x,reference)),
                 "negative_log_mass":float(np.mean([-row["log_exact_length_mass"] for row in rows])),
                 "free_mae":float(np.mean([abs(row["free_length"]-TARGET) for row in rows])),
                 "free_exact":sum(row["free_length"]==TARGET for row in rows)}
            boot[mode]=sampled_effect(kernel(x,x),kernel(x,reference),gw,rw)
        for mode in MODES[1:]:
            v=outputs[mode]["mmd2"]-outputs["zero"]["mmd2"]
            bounds=2*v-np.quantile(boot[mode]-boot["zero"],[.975,.025])
            outputs[mode]["mmd2_vs_zero"]={"delta":v,"basic95":bounds.tolist()}
        summary[seed]=outputs
    gates={seed:{k:by["terminal_only"][k]<=by["zero"][k] for k in ("negative_log_mass","free_mae","mmd2")}
           for seed,by in summary.items()}
    passed=all(all(v.values()) for v in gates.values())
    save(out/"quality.json",{"passes":passed,"counts":counts,"metrics":summary,"individual_gate":gates,
         "failures":failures,"formal_reference_read":False})
    print("Measured complete RGB8 gate:",gates,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("fit","dev","sample","score"))
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    torch.set_num_threads(1)
    {"fit":fit,"dev":dev,"sample":sample,"score":score}[args.phase](args.out)
