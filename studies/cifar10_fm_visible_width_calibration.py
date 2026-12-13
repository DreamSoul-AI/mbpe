"""Fit and test a two-offset calibration of frozen BPE-80 output probabilities."""
import argparse
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np
import psutil
import torch
from torch import nn
from torch.nn import functional as F

import cifar10_fm_backbone_width as prior
from cifar10_bpe80_lowrank_opt import roundtrip
from cifar10_fm_cost_ledger import read,sha
from cifar10_fm_length_template import save

ROOT=Path("tmp/2026-12-08-cifar-visible-width-calibration")
SOURCE=Path("tmp/2026-12-08-cifar-length-marginal/run-r01")
WIDTH_STUDY=prior.ROOT/"run-r01"
SEEDS=(291203,291204)
PHASES=prior.PHASES
MODES=("zero","uniform","grouped","wide61","narrow61")
GROUPS=("all","true_single","true_multi","seen_single","seen_multi")
BOOT_SEED=291208734


def vocabulary():
    words=[bytes.fromhex(w) for w in read(prior.prior.CODEC/"report.json")["fit80_words"]]
    assert len(words)==len(set(words))==1280 and words[:256]==[bytes([i]) for i in range(256)]
    return words,np.array(list(map(len,words)))


def logodds(p):
    assert np.isfinite(p).all() and np.min(p)>0 and np.max(p)<1
    return np.log(p)-np.log1p(-p)


def fit_offset(p,y):
    delta=logodds(p)
    fraction=y.mean()
    assert 0<fraction<1

    def derivative(b):
        logits=delta+b
        posterior=np.exp(-np.logaddexp(0.,-logits))
        return float(posterior.mean()-fraction)

    lo,hi=-30.,30.
    assert derivative(lo)<0<derivative(hi)
    for _ in range(80):
        mid=(lo+hi)/2
        if derivative(mid)<0:
            lo=mid
        else:
            hi=mid
    offset=(lo+hi)/2
    assert abs(derivative(offset))<1e-13
    return {"offset":offset,"n":int(len(y)),"target_single_count":int(y.sum()),
            "p_single_before":float(p.mean()),"final_score_gradient":derivative(offset)}


def fit(out):
    words,widths=vocabulary()
    contract=read(SOURCE/"contract.json")
    assert tuple(contract["seeds"])==SEEDS and not contract["formal_reference_read"]
    states=[Path(contract["models"][str(seed)]["narrow93"]) for seed in SEEDS]
    assert all(sha(p)==contract["freeze"][str(p)] for p in states)
    path=SOURCE/"fit-calibration.npz"
    with np.load(path,allow_pickle=False) as z:
        p,x,y,sizes,image,seen=(z[k] for k in ("p_single","x","y","size","image","noisy_multi"))
    assert p.shape==(6,len(PHASES),216095)
    assert x.shape==(len(PHASES),216095) and y.shape==(216095,)
    assert (x<1280).all() and (y<1280).all()
    np.testing.assert_array_equal(seen,widths[x]>1)
    np.testing.assert_array_equal(sizes,widths[y])
    with np.load(prior.LEDGER,allow_pickle=False) as z:
        np.testing.assert_array_equal(y,z["fit_bpe_ids"])
        lengths=z["fit_bpe_lengths"]
    np.testing.assert_array_equal(image,np.repeat(np.arange(80),lengths))
    role=read(prior.prior.PREVIOUS/"protocol.json")
    roundtrip(np.split(y,np.cumsum(lengths)[:-1]),words,role["fit_identities"])
    assert len(role["fit_identities"])==80
    assert len(set(role["fit_identities"]) & set(role["dev_identities"]))==0
    results={}
    for m,seed in enumerate(SEEDS):
        score=p[3*m+2].astype(np.float64)
        truth=np.broadcast_to(sizes==1,score.shape)
        uniform=fit_offset(score.ravel(),truth.ravel())
        grouped=[fit_offset(score[seen==flag],truth[seen==flag]) for flag in (False,True)]
        assert sum(cell["n"] for cell in grouped)==uniform["n"]
        fit_by_phase=[]
        for i,t in enumerate(PHASES):
            groups=[]
            for flag in (False,True):
                active=seen[i]==flag
                real=truth[i,active]
                before=score[i,active]
                after=np.exp(-np.logaddexp(0.,-logodds(before)-grouped[int(flag)]["offset"]))
                groups.append({"observed_multi":flag,"n":int(active.sum()),"target_single":float(real.mean()),
                               "raw_p_single":float(before.mean()),"calibrated_p_single":float(after.mean()),
                               "raw_gradient":float((before-real).mean())})
            fit_by_phase.append({"phase":t,"groups":groups})
        results[str(seed)]={"uniform":uniform,"grouped":grouped,
                            "fit_diagnostics_by_phase":fit_by_phase,
                            "checkpoint":str(states[m]),"checkpoint_sha256":sha(states[m])}
    assets=(Path(__file__),ROOT/"protocol.md",SOURCE/"contract.json",path,prior.LEDGER,
            prior.prior.CODEC/"report.json",WIDTH_STUDY/"preflight.json")
    save(out/"fit.json",{"seeds":SEEDS,"phase_values":PHASES,"fit_images":80,"fit_rgb8_recovers":80,
                        "group_rule":"width of currently observed token; 1 vs at least 2 bytes",
                        "parameters_by_seed":results,"files":{str(p):sha(p) for p in assets},
                        "development_read_during_fit":False,"formal_reference_read":False})
    print("Frozen fit-only offsets:",{s:[a["offset"] for a in r["grouped"]] for s,r in results.items()},flush=True)


def contracted(out):
    spec=read(out/"fit.json")
    assert not spec["development_read_during_fit"] and not spec["formal_reference_read"]
    assert all(sha(Path(p))==h for p,h in spec["files"].items())
    assert all(sha(Path(row["checkpoint"]))==row["checkpoint_sha256"] for row in spec["parameters_by_seed"].values())
    return spec


def offsets(row):
    u=row["uniform"]["offset"]
    return np.asarray(((0.,0.),(u,u),tuple(x["offset"] for x in row["grouped"])),dtype=np.float64)


def update_ce(p,seen,truth,delta):
    adj=delta[seen.astype(np.uint8)]
    normalizer=np.logaddexp(np.log1p(-p),np.log(p)+adj)
    return normalizer-adj*truth


def model_at(path,width,steps):
    state=torch.load(path,weights_only=True,map_location="cpu")
    assert state["width"]==width and state["steps"]==steps and state["classes"]==1280
    model=prior.init_model(1280,width)
    model.load_state_dict(state["model"],strict=True)
    return model.eval()


@torch.inference_mode()
def parity(spec,words,widths,truth,noise,panel):
    previous,codec,streams,_=prior.packed_streams()
    assert words==codec and len(previous["dev_identities"])==20
    rows=streams["dev","bpe"]
    contract=read(SOURCE/"contract.json")
    metrics=[]
    for m,seed in enumerate(SEEDS):
        row=spec["parameters_by_seed"][str(seed)]
        model=model_at(row["checkpoint"],16,93)
        for i,t in enumerate(PHASES):
            actual_x,actual_y,counts=prior.train_input(rows,(0,1),1280,torch.full((2,),t),
                                                      prior.NOISE+100000+1000*i)
            mask=actual_y!=-100
            n=sum(counts)
            np.testing.assert_array_equal(actual_x[mask].numpy(),noise[i,:n])
            np.testing.assert_array_equal(actual_y[mask].numpy(),truth[:n])
            z=model(actual_x,torch.full((2,),t),mask).transpose(1,2)[mask]
            total=z.logsumexp(dim=1)
            p=(z[:,:256].logsumexp(dim=1)-total).exp().numpy()
            old=panel[3*m+2,i,:n]
            np.testing.assert_array_equal(p,old[:,0])
            target=actual_y[mask]
            seen=widths[actual_x[mask].numpy()]>1
            expected_cut=seen.astype(np.uint8)
            for kind,ds in zip(MODES[:3],offsets(row),strict=True):
                direct=z.clone()
                direct[:,:256]+=torch.as_tensor(ds[expected_cut],dtype=z.dtype)[:,None]
                expected=old[:,4]+update_ce(p.astype(np.float64),seen,truth[:n]<256,ds)
                actual=F.cross_entropy(direct,target,reduction="none").numpy()
                diff=float(np.max(np.abs(expected-actual)))
                np.testing.assert_allclose(expected,actual,atol=7e-6,rtol=0)
                metrics.append({"seed":seed,"phase":t,"mode":kind,"positions":n,"max_nll_delta":diff})
        assert row["checkpoint_sha256"]==contract["freeze"][row["checkpoint"]]
    return metrics


def evaluate(out):
    started=perf_counter()
    spec=contracted(out)
    words,widths=vocabulary()
    verify=read(SOURCE/"report.json")
    assert not verify["formal_reference_read"] and tuple(verify["seeds"])==SEEDS
    path=SOURCE/"dev-panel.npz"
    assert verify["payloads"]["dev-panel.npz"]==sha(path)
    assert verify["payloads"]["fit-calibration.npz"]==spec["files"][str(SOURCE/"fit-calibration.npz")]
    with np.load(path,allow_pickle=False) as z:
        raw,x,y,size,image,seen=(z[k] for k in ("metrics","x","y","size","image","noisy_multi"))
    assert raw.shape==(6,3,56068,5)
    with np.load(prior.LEDGER,allow_pickle=False) as z:
        np.testing.assert_array_equal(y,z["dev_bpe_ids"])
        np.testing.assert_array_equal(image,np.repeat(np.arange(20),z["dev_bpe_lengths"]))
    assert len(np.unique(image))==20 and (x<1280).all() and (y<1280).all()
    np.testing.assert_array_equal(seen,widths[x]>1)
    np.testing.assert_array_equal(size,widths[y])
    support=np.zeros((len(PHASES),20,len(GROUPS),2),dtype=np.int64)
    score=np.zeros((len(SEEDS),len(PHASES),len(MODES),20,len(GROUPS)))
    target=y<256
    for phase in range(len(PHASES)):
        filters=(np.ones(len(y),dtype=bool),target,~target,~seen[phase],seen[phase])
        for j,cell in enumerate(filters):
            support[phase,:,j,0]=np.bincount(image[cell],minlength=20)
            support[phase,:,j,1]=np.bincount(image[cell],weights=size[cell],minlength=20)
        for m,seed in enumerate(SEEDS):
            arr=raw[3*m:3*m+3,phase].astype(np.float64)
            original=arr[2,:,4]
            values=[original+update_ce(arr[2,:,0],seen[phase],target,d)
                    for d in offsets(spec["parameters_by_seed"][str(seed)])]
            values.extend((arr[0,:,4],arr[1,:,4]))
            for i,values_i in enumerate(values):
                for j,cell in enumerate(filters):
                    score[m,phase,i,:,j]=np.bincount(image[cell],weights=values_i[cell],minlength=20)
    probes=parity(spec,words,widths,y,x,raw)
    picks=np.random.default_rng(BOOT_SEED).integers(20,size=(1999,20))
    details={}
    for i,g in enumerate(GROUPS):
        details[g]={}
        for j,unit in enumerate(("per_word","per_original_byte")):
            n=support[:,:,i,j]
            den=n[:,picks].sum(axis=2)
            cells=score[...,i]
            delta=cells-cells[:,:,0:1,:]
            draws=delta[...,picks].sum(axis=-1)/den[None,:,None,:]
            details[g][unit]={"ce":(cells.sum(axis=-1)/n.sum(axis=1)[None,:,None]).tolist(),
                 "delta_zero":(delta.sum(axis=-1)/n.sum(axis=1)[None,:,None]).tolist(),
                 "upper95":np.quantile(draws,.95,axis=-1).tolist(),
                 "lower95":np.quantile(draws,.05,axis=-1).tolist(),"support":n.sum(axis=1).tolist()}
    all_upper=np.asarray(details["all"]["per_word"]["upper95"])[:,:,2]
    single_upper=np.asarray(details["true_single"]["per_word"]["upper95"])[:,:,2]
    multi_upper=np.asarray(details["true_multi"]["per_word"]["upper95"])[:,-1,2]
    passes=bool((all_upper<=.05).all() and (single_upper<=.05).all() and (multi_upper<=-.1).all())
    prediction={"passes":passes,"grouped_all_upper95":all_upper.tolist(),"grouped_single_upper95":single_upper.tolist(),
                "grouped_late_multi_upper95":multi_upper.tolist(),
                "limits":{"all_and_single_each_phase":.05,"late_multi":-.10}}
    with (out/"dev-per-image.npz").open("xb") as f:
        np.savez_compressed(f,totals=score,support=support,seeds=SEEDS,phases=PHASES,modes=MODES,groups=GROUPS)
    save(out/"evaluation.json",{"seed_order":SEEDS,"mode_order":MODES,"phases":PHASES,"development":details,
         "prediction_gate":prediction,"direct_logits_probes":probes,"fit_sha256":sha(out/"fit.json"),
         "dev_array_sha256":sha(path),"scoring_seconds":perf_counter()-started,"formal_reference_read":False})
    print("Prediction gate and measured bounds:",prediction,flush=True)


class VisibleOffset(nn.Module):
    def __init__(self,model,widths,bias):
        super().__init__()
        self.model=model
        self.register_buffer("wide",torch.as_tensor(widths>1))
        self.register_buffer("offset",torch.as_tensor(bias,dtype=torch.float32))

    def forward(self,state,time,active):
        logits=self.model(state,time,active)
        observed=self.wide[state.masked_fill(~active,0)]
        change=self.offset[observed.long()].masked_fill(~active,0)
        logits[:,:256]+=change[:,None,:]
        return logits


@torch.inference_mode()
def sample(out):
    from cifar10_fm_reference_growth import bpe_paths
    spec=contracted(out)
    evaluated=read(out/"evaluation.json")
    assert evaluated["fit_sha256"]==sha(out/"fit.json") and evaluated["prediction_gate"]["passes"]
    plan=prior.check_study(WIDTH_STUDY)
    identities=plan["identities"]
    assert len(identities)==8
    words,widths=vocabulary()
    reach=prior.flow.pilot.reachability(widths,max(x["bpe_length"] for x in identities))
    receipts={}
    for seed in SEEDS:
        row=spec["parameters_by_seed"][str(seed)]
        model=model_at(row["checkpoint"],16,93)
        receipts[str(seed)]={}
        for mode,bias in zip(MODES[:3],offsets(row),strict=True):
            endpoint=VisibleOffset(model,widths,bias)
            folder=out/f"{seed}-{mode}-objects"
            folder.mkdir()
            statuses=[]
            for item in identities:
                details={**item,"failure":None}
                try:
                    packet,facts=bpe_paths(endpoint,words,widths,reach,item)
                    rgb=packet["exact_rgb"]
                    ids=packet["exact_ids"]
                    data=prior.flow.pilot.pixel_rows(words,ids)
                    np.testing.assert_array_equal(prior.flow.pilot.pixels(data),rgb)
                    assert rgb.dtype==np.uint8 and rgb.shape==(32,32,3)
                    path=folder/f"{item['identity']}.npz"
                    with path.open("xb") as f:
                        np.savez_compressed(f,**packet)
                    details.update(facts,path=str(path),sha256=sha(path),rgb_sha256=sha256(rgb.tobytes()).hexdigest())
                except (AssertionError,ValueError,RuntimeError) as exc:
                    details["failure"]=f"{type(exc).__name__}: {exc}"
                statuses.append(details)
            receipts[str(seed)][mode]={"rows":statuses,"attempted":len(statuses),
                                       "success":sum(row["failure"] is None for row in statuses)}
    save(out/"samples.json",receipts)
    print("All engineering endpoint attempts retained.",flush=True)


@torch.inference_mode()
def score(out):
    from transformers import ViTForImageClassification,ViTImageProcessor
    from cifar10_discrete_fm_smoke import ASSET,features,mmd
    from cifar10_fm_blind_decision import frequencies,kernel,sampled_effect
    from cifar10_fm_reference_coverage import OUT as COVER
    plan=prior.check_study(WIDTH_STUDY)
    receipts=read(out/"samples.json")
    counts={seed:{arm:s["success"] for arm,s in modes.items()} for seed,modes in receipts.items()}
    failures={seed:{arm:[r for r in s["rows"] if r["failure"]] for arm,s in modes.items()} for seed,modes in receipts.items()}
    if not all(x==8 for seed in counts.values() for x in seed.values()):
        save(out/"quality.json",{"passes":False,"endpoint_counts":counts,"failures":failures,"formal_reference_read":False})
        return
    with np.load(COVER/"run-r01/pixels.npz",allow_pickle=False) as z:
        reference,labels=z["reference"],z["labels"]
    assert [sha256(r.tobytes()).hexdigest() for r in reference]==plan["dev"]
    with np.load(COVER/"run-r01/features.npz",allow_pickle=False) as z:
        ref=z["reference"]
    prep=ViTImageProcessor.from_pretrained(str(ASSET),local_files_only=True)
    net=ViTForImageClassification.from_pretrained(str(ASSET),local_files_only=True).eval()
    np.testing.assert_array_equal(ref,features(reference,net,prep))
    rng=np.random.default_rng(BOOT_SEED)
    rw=frequencies(rng,labels,1999)
    gw=frequencies(rng,np.zeros(8,dtype=np.uint8),1999)
    total={}
    for seed,modes in receipts.items():
        points={}
        draws={}
        for mode,s in modes.items():
            images=[]
            for row,want in zip(s["rows"],plan["identities"],strict=True):
                assert all(row[k]==v for k,v in want.items())
                path=Path(row["path"])
                assert sha(path)==row["sha256"]
                with np.load(path,allow_pickle=False) as z:
                    rgb=z["exact_rgb"]
                assert sha256(rgb.tobytes()).hexdigest()==row["rgb_sha256"]
                images.append(rgb)
            x=features(np.stack(images),net,prep)
            points[mode]={"mmd2":float(mmd(x,ref)),
                         "free_length_mae":float(np.mean([abs(r["free_length"]-3072) for r in s["rows"]])),
                         "mean_negative_log_length_mass":float(np.mean([-r["log_exact_length_mass"] for r in s["rows"]]))}
            draws[mode]=sampled_effect(kernel(x,x),kernel(x,ref),gw,rw)
        for mode in ("grouped","uniform"):
            change=points[mode]["mmd2"]-points["zero"]["mmd2"]
            points[mode]["mmd2_vs_zero"]={"delta":change,
                "basic95":(2*change-np.quantile(draws[mode]-draws["zero"],[.975,.025])).tolist()}
        total[seed]=points
    passes=all(all(row["grouped"][k]<=row["zero"][k]
               for k in ("mmd2","free_length_mae","mean_negative_log_length_mass")) for row in total.values())
    save(out/"quality.json",{"passes":passes,"endpoint_counts":counts,"failures":failures,
         "per_seed":total,"reference_role":"20 existing development images","formal_reference_read":False})
    print("Independent engineering endpoints scored against shared development reference.",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("fit","evaluate","sample","score"))
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    torch.set_num_threads(1)
    {"fit":fit,"evaluate":evaluate,"sample":sample,"score":score}[args.phase](args.out)
