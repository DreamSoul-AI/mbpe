"""Test whether extra narrow BPE-80 updates shift probability to single-byte words."""
import argparse
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import psutil
import torch

import cifar10_fm_backbone_width as prior
from cifar10_fm_cost_ledger import read,sha
from cifar10_fm_length_template import save


ROOT=Path("tmp/2026-12-08-cifar-length-marginal")
OLD=prior.ROOT/"run-r01"
SEEDS=(291203,291204)
MODELS=("wide61","narrow61","narrow93")
METRICS=("p_single","group_nll","within_group_length_nll","given_length_content_nll","total_nll")
CONTRASTS={"extra_updates":(2,1),"equal_updates":(1,0),"equal_budget":(2,0)}
DRAWS=1999
BOOT_SEED=291208702
PHASES=prior.PHASES


def second_init(width):
    with patch.object(prior,"SEED",SEEDS[1]):
        return prior.init_model(1280,width)


def original_plan():
    plan=prior.check_study(OLD)
    assert plan["plans"]["bpe24"]["steps"]==61 and plan["plans"]["bpe16"]["steps"]==93
    paths={"wide61":OLD/"bpe24.pt","narrow61":OLD/"bpe16-bridge.pt","narrow93":OLD/"bpe16.pt"}
    verify={"wide61":read(OLD/"bpe24-train.json")["weights_sha256"],
            "narrow61":read(OLD/"bpe16-train.json")["bridge_sha256"],
            "narrow93":read(OLD/"bpe16-train.json")["weights_sha256"]}
    assert all(sha(path)==verify[name] for name,path in paths.items())
    return plan,paths


def train(out):
    plan,paths=original_plan()
    previous,words,streams,schedule=prior.packed_streams()
    assert prior.SEED==SEEDS[0] and plan["fit"]==previous["fit_identities"] and plan["dev"]==previous["dev_identities"]
    assert plan["schedule_sha256"]==sha256(schedule.astype("<i8").tobytes()).hexdigest()
    folder=out/"seed-291204"
    folder.mkdir()
    inits={}
    for width in (24,16):
        model=second_init(width)
        arm=f"bpe{width}"
        init={"shared_overlay":prior.flow.overlay(model),"weights":{k:prior.digest(v) for k,v in model.state_dict().items()}}
        assert init["shared_overlay"]!=plan["init"][arm]["shared_overlay"]
        inits[arm]=init
        prior.train_one(model,streams["fit","bpe"],schedule,plan["plans"][arm],61,init,folder,arm)
        original=read(OLD/f"{arm}-trace.json")
        new=read(folder/f"{arm}-trace.json")
        for a,b in zip(original,new,strict=True):
            assert all(a[k]==b[k] for k in ("step","fit_indices","target_sha256","noise_sha256","time","noise_seed",
                                           "shape","lengths","paid","active","work","cumulative"))
        assert any(a["ce"]!=b["ce"] for a,b in zip(original,new,strict=True))
    second={"wide61":folder/"bpe24.pt","narrow61":folder/"bpe16-bridge.pt","narrow93":folder/"bpe16.pt"}
    binding=[Path(__file__),Path(prior.__file__),ROOT/"protocol.md",OLD/"preflight.json",prior.LEDGER,
             *(p for p in paths.values()),*(p for p in second.values()),
             *(par/f"{arm}-trace.json" for par in (OLD,folder) for arm in ("bpe24","bpe16"))]
    save(out/"contract.json",{"seeds":SEEDS,"training_time_seed_both":prior.SEED+1,"step_noise_base_both":prior.NOISE,
         "plans":{k:v for k,v in plan["plans"].items() if k.startswith("bpe")},"real_image_roundtrips":100,
         "models":{str(SEEDS[0]):{k:str(v) for k,v in paths.items()},str(SEEDS[1]):{k:str(v) for k,v in second.items()}},
         "init_second":inits,"freeze":{str(p):sha(p) for p in binding},"formal_reference_read":False})
    print("Both initialization trajectories share target, exact noise, time, and billed work.",flush=True)


def per_token(logits,targets,word_widths,unique):
    total=logits.logsumexp(dim=1)
    one=logits[:,:256].logsumexp(dim=1)
    many=logits[:,256:].logsumexp(dim=1)
    sizes=word_widths[targets]
    group=torch.where(sizes==1,one,many)
    exact=torch.empty_like(group)
    for size in torch.unique(sizes):
        rows=sizes==size
        allowed=unique[int(size)]
        exact[rows]=logits[rows][:,allowed].logsumexp(dim=1)
    selected=logits[torch.arange(len(targets)),targets]
    values=torch.stack(((one-total).exp(),total-group,group-exact,exact-selected,total-selected),dim=1)
    assert torch.isfinite(values).all() and float(values[:,1:].min())>-3e-6
    return values


@torch.inference_mode()
def read_panel(models,rows,word_widths,role):
    n=sum(map(len,rows))
    metrics=np.empty((len(models),len(PHASES),n,len(METRICS)),dtype=np.float32)
    noise=np.empty((len(PHASES),n),dtype=np.uint16)
    atom=np.concatenate(rows)
    sizes=np.asarray(list(map(len,rows)))
    image=np.repeat(np.arange(len(rows)),sizes)
    position=np.concatenate([np.arange(size)*4//size for size in sizes])
    lengths=word_widths[atom.astype(np.int64)].numpy()
    unique={int(w):word_widths==w for w in torch.unique(word_widths)}
    status={}
    for phase,t in enumerate(PHASES):
        offset=0
        row_status=[]
        for i in range(len(rows)//2):
            time=torch.full((2,),t)
            pair=(2*i,2*i+1)
            # Development uses precisely the previous width experiment's noise.
            noise_seed=prior.NOISE+100000*(role=="dev")+1000*phase+i
            observed,target,counts=prior.train_input(rows,pair,1280,time,noise_seed)
            active=target!=-100
            count=sum(counts)
            noise[phase,offset:offset+count]=observed[active].numpy()
            np.testing.assert_array_equal(target[active].numpy(),atom[offset:offset+count])
            for m,model in enumerate(models):
                with torch.inference_mode():
                    logits=model(observed,time,active).transpose(1,2)[active]
                    score=per_token(logits,target[active],word_widths,unique)
                metrics[m,phase,offset:offset+count]=score.numpy()
            row_status.append({"fit_or_dev_indices":list(pair),"noise_seed":noise_seed,
                               "target":prior.digest(target),"noise":prior.digest(observed),"positions":count})
            offset+=count
        assert offset==n
        status[str(phase)]=row_status
    np.testing.assert_allclose(metrics[...,1:4].sum(axis=-1),metrics[...,4],atol=3e-6,rtol=0)
    return {"metrics":metrics,"x":noise,"y":atom,"size":lengths,"image":image,"q":position,
            "noisy_multi":word_widths[noise.astype(np.int64)].numpy()>1,"status":status}


def fit_reference(fit,word_widths):
    w=word_widths.numpy()
    ids=fit["y"]
    vocabulary_prior=np.bincount(ids,minlength=len(w))+1
    length_mass=np.bincount(w,weights=vocabulary_prior,minlength=w.max()+1)
    normalized=length_mass/length_mass.sum()
    supported=np.flatnonzero(length_mass)
    bins=np.zeros((len(PHASES),4,2,w.max()+1),dtype=np.int64)
    for n in range(len(PHASES)):
        np.add.at(bins[n],(fit["q"],fit["noisy_multi"][n].astype(np.uint8),fit["size"]),1)
    assert int(bins.sum())==len(ids)*len(PHASES)
    observed=bins.sum(axis=-1).copy()
    bins[...,supported]+=1
    fractions=bins/bins.sum(axis=-1,keepdims=True)
    return {"fit_words":len(ids),"global_probability_by_length":normalized.tolist(),"single_probability":normalized[1],
            "observed_stratum_counts":observed.tolist(),"conditional_by_phase_quartile_noisy_group_length":fractions.tolist()}


def metrics_against_reference(panel,ref):
    truth=(panel["size"]==1)
    global_p=np.asarray(ref["global_probability_by_length"])
    cond=np.asarray(ref["conditional_by_phase_quartile_noisy_group_length"])
    result=[]
    for phase in range(len(PHASES)):
        probs=cond[phase,panel["q"],panel["noisy_multi"][phase].astype(np.int64)]
        exact=probs[np.arange(len(truth)),panel["size"]]
        global_exact=global_p[panel["size"]]
        result.append({"conditional_exact_length_nll":float(-np.log(exact).mean()),
                       "global_exact_length_nll":float(-np.log(global_exact).mean()),
                       "conditional_exact_length_nll_on_multi":float(-np.log(exact[~truth]).mean()),
                       "global_exact_length_nll_on_multi":float(-np.log(global_exact[~truth]).mean()),
                       "truth_single":float(truth.mean())})
    return result


def cell_metrics(values,panel,phase,cell):
    if not cell.any():
        return None
    truth=(panel["size"][cell]==1)
    p=values[:,:,phase,cell,0].astype(np.float64)
    dev=(p-truth).mean(axis=-1)
    return {"targets":int(cell.sum()),"images":len(np.unique(panel["image"][cell])),
            "true_single":float(truth.mean()),"p_single":p.mean(axis=-1).tolist(),
            "gradient_unary_offset":dev.tolist(),
            "delta_multi_target_p_single":(p[:,:,~truth][:,2].mean(axis=-1)-p[:,:,~truth][:,1].mean(axis=-1)).tolist()
                                           if not truth.all() else None}


def calibration(panel):
    values=panel["metrics"].reshape(2,3,*panel["metrics"].shape[1:])
    all_tokens=np.ones(len(panel["y"]),dtype=bool)
    result=[]
    for phase in range(len(PHASES)):
        noisy=panel["noisy_multi"][phase]
        truth_single=panel["size"]==1
        layer={"all":cell_metrics(values,panel,phase,all_tokens),
               "multi_true":cell_metrics(values,panel,phase,~truth_single),
               "single_true":cell_metrics(values,panel,phase,truth_single),
               "public_cells":[]}
        for q in range(4):
            for observed in (False,True):
                cell=(panel["q"]==q)&(noisy==observed)
                layer["public_cells"].append({"quartile":q,"observed_is_multi":observed,
                                             "values":cell_metrics(values,panel,phase,cell)})
        result.append(layer)
    return result


def group_contrasts(panel):
    metrics=panel["metrics"].reshape(2,3,*panel["metrics"].shape[1:]).astype(np.float64)
    image,sizes=panel["image"],panel["size"]
    selectors={"all":np.ones(len(sizes),dtype=bool),"single":sizes==1,"multi":sizes>1}
    rng=np.random.default_rng(BOOT_SEED)
    trials=rng.integers(int(image.max())+1,size=(DRAWS,int(image.max())+1))
    result={}
    for name,(a,b) in CONTRASTS.items():
        diff=metrics[:,a]-metrics[:,b]
        result[name]={}
        for g,sel in selectors.items():
            result[name][g]={}
            for weighting,vector in (("word",np.ones(len(sizes))),("expanded_bytes",sizes)):
                ws=vector[sel]
                by_image=np.bincount(image[sel],weights=ws,minlength=int(image.max())+1)
                denom=by_image[trials].sum(axis=1)
                assert denom.min()>0
                parts=np.stack([np.stack([np.stack([np.bincount(image[sel],weights=ws*delta[sel,metric],
                                                    minlength=len(by_image)) for metric in range(len(METRICS))])
                                           for delta in s]) for s in diff])
                draws=parts[...,trials].sum(axis=-1)/denom
                point=parts.sum(axis=-1)/by_image.sum()
                result[name][g][weighting]={"estimate":point.tolist(),
                     "bounds95_individual_seeds":np.quantile(draws,[.05,.95],axis=-1).tolist(),
                     "exact_length_bounds95":np.quantile(draws[:,:,1]+draws[:,:,2],[.05,.95],axis=-1).tolist(),
                     "denominator":int(by_image.sum())}
    return result


def readout(out):
    before=perf_counter()
    contract=read(out/"contract.json")
    assert all(sha(Path(p))==h for p,h in contract["freeze"].items())
    original=read(OLD/"prediction.json")
    _,words,streams,_=prior.packed_streams()
    word_widths=torch.tensor([len(w) for w in words])
    models=[]
    for seed in SEEDS:
        for i,name in enumerate(MODELS):
            path=Path(contract["models"][str(seed)][name])
            state=torch.load(path,map_location="cpu",weights_only=True)
            w=24 if i==0 else 16
            assert state["width"]==w and state["classes"]==1280 and state["steps"]==(93 if i==2 else 61)
            model=prior.init_model(1280,w)
            model.load_state_dict(state["model"],strict=True)
            models.append(model.eval())
    dev=read_panel(models,streams["dev","bpe"],word_widths,"dev")
    print("Replayed all 20 development images at three common noise levels.",flush=True)
    fit=read_panel(models,streams["fit","bpe"],word_widths,"fit")
    print("Replayed all 80 fitting images at the fixed calibration diagnostic noise.",flush=True)
    frequency=fit_reference(fit,word_widths)
    results=group_contrasts(dev)
    stages=np.asarray(results["extra_updates"]["multi"]["word"]["estimate"])
    prior_total=original["values"]["bpe"]["extra_updates_at16"]["multibyte"]["delta"]
    np.testing.assert_allclose(stages[0,:,4],prior_total,atol=3e-6,rtol=0)
    binary_share=stages[:,-1,1]/(stages[:,-1,1]+stages[:,-1,2])
    exact_lb=np.asarray(results["extra_updates"]["multi"]["word"]["exact_length_bounds95"])[0,:,-1]
    p_single=np.asarray(results["extra_updates"]["multi"]["word"]["bounds95_individual_seeds"])[0,:,-1,0]
    passed=bool((p_single>0).all() and (exact_lb>.10).all() and (binary_share>=.70).all())
    cal={label:calibration(panel) for label,panel in (("fit",fit),("dev",dev))}
    fixture_grad={label:np.asarray(c[-1]["all"]["gradient_unary_offset"])[:,2].tolist() for label,c in cal.items()}
    recommend=passed and all(x>.01 for x in fixture_grad["fit"]) and all(x>0 for x in fixture_grad["dev"])
    public={}
    offline={}
    for label,panel in (("fit",fit),("dev",dev)):
        data=panel["metrics"].reshape(2,3,*panel["metrics"].shape[1:])
        phase=len(PHASES)-1
        multi=(panel["size"]>1)
        noisy=panel["noisy_multi"][phase]
        obs=panel["x"][phase]
        public[label]=[
            {"quartile":q,"observed_multi":ovis,
             "true_multi":{"targets":int(cell.sum()),"delta":(data[:,2,phase,cell]-data[:,1,phase,cell]).mean(axis=1).tolist()
                          if cell.any() else None}}
            for q in range(4) for ovis in (False,True) for cell in [(panel["q"]==q)&(noisy==ovis)&multi]
        ]
        offline[label]=[
            {"observed_id_equals_target":match,"targets":int(cell.sum()),
             "delta":(data[:,2,phase,cell]-data[:,1,phase,cell]).mean(axis=1).tolist()}
            for match in (False,True) for cell in [((obs==panel["y"])==match)&multi] if cell.any()
        ]
    with (out/"dev-panel.npz").open("xb") as fp:
        np.savez_compressed(fp,**{k:v for k,v in dev.items() if k!="status"})
    with (out/"fit-calibration.npz").open("xb") as fp:
        np.savez_compressed(fp,p_single=fit["metrics"][...,0],**{k:v for k,v in fit.items() if k not in {"status","metrics"}})
    save(out/"actual-noise.json",{"fit":fit["status"],"dev":dev["status"]})
    save(out/"report.json",{"seeds":SEEDS,"models":MODELS,"phases":PHASES,"metrics":METRICS,
         "contrasts":{"dev":results},"calibration":cal,"fitting_frequency_reference":frequency,
         "frequency_scores":metrics_against_reference(dev,frequency),"public_cells_late":public,"offline_copy_late":offline,
         "late_gate":{"length_lower95":exact_lb.tolist(),"binary_share":binary_share.tolist(),
                      "p_single_delta_lower95":p_single.tolist(),"replicated_shift":passed,
                      "offset_zero_gradient":fixture_grad,"qualifies_simple_fit_side_calibration":recommend},
         "payloads":{f:sha(out/f) for f in ("contract.json","dev-panel.npz","fit-calibration.npz","actual-noise.json")},
         "formal_reference_read":False,"score_after_offset":False,"seconds":perf_counter()-before})
    print("Marginal diagnostic replicated:",passed,"qualifies fixed unary calibration:",recommend,
          "late fit/dev unary gradients:",fixture_grad,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("train","readout"))
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    torch.set_num_threads(1)
    {"train":train,"readout":readout}[args.phase](args.out)
