"""Paired MED context contrasts. The independent unit here is a reciprocal donor dyad."""
import sys
import psutil
def marginal():
    """Decompose score changes without fitting a new classifier or calibrating the test set."""
    _,y=inputs()
    fit=np.load(OUT/"med.npy")[:80].reshape(-1,3)
    pooled=np.bincount(fit.ravel(),minlength=256)+1.
    pooled/=pooled.sum()
    channels=np.stack([np.bincount(col,minlength=256)+1. for col in fit.T])
    channels/=channels.sum(1,keepdims=True)
    lane=np.arange(B)%3
    fixed={"fit_shared":-np.log(pooled[y]),"fit_channel":-np.log(channels[lane,y])}
    masks=strata(y)
    per,means,split,probs=[],[],[],dict(fit_shared=pooled,fit_channel=channels)
    for s in SEEDS:
        old={}
        for c in CELLS:
            guard()
            p,_=files(s,c)
            with np.load(p) as a:
                actual=a["nll"][:,:,0].copy()
                z=a["logits"][:,:,0].copy()
            teacher=torch.from_numpy(z).double().softmax(-1).numpy()
            avg=teacher[:,1:].reshape(-1,3,256).mean(0)
            assert np.allclose(avg.sum(1),1,atol=1e-12,rtol=0)
            probs[f"{s}_{c}"]=avg
            reduced=-np.log(avg[lane,y])
            assert np.allclose(actual,-np.log(np.take_along_axis(teacher,y[...,None],axis=-1)[...,0]),rtol=0,atol=1e-12)
            old[c]=(actual,reduced)
            first,base=old[BASE[c]]
            components=dict(**fixed,intact=actual,pooled_model=reduced,
                varying_advantage=reduced-actual,over_fit=actual-fixed["fit_channel"],
                total_gain=first-actual,marginal_gain=base-reduced,
                remainder_gain=(first-base)-(actual-reduced))
            assert np.max(abs(components["total_gain"]-components["marginal_gain"]-components["remainder_gain"]))<1e-12
            for stratum,mask in masks.items():
                if stratum=="empty":
                    continue
                for name,values in components.items():
                    result=per_image(values,mask)
                    rec=dict(seed=s,cell=c,stratum=stratum,metric=name)
                    # Descriptive per-image spread, not a bootstrap of the pooled model.
                    means.append(dict(**rec,n=int(mask.sum()),mean=result.mean(),
                                      positive=int((result>0).sum()),byte_average=values[mask].mean()))
                    per.extend(dict(**rec,image=i+80,value=value) for i,value in enumerate(result))
            for ch,name in enumerate(NAMES):
                p0=channels[ch]
                q=avg[ch]
                split.append(dict(seed=s,cell=c,lane=name,p_zero=q[0],fit_zero=p0[0],
                                  tv=.5*abs(p0-q).sum(),kl=np.dot(p0,np.log(p0/q))))
            del teacher,z
    write_rows(OUT/"marginal.csv",means)
    write_rows(OUT/"marginal_by_image.csv",per)
    write_rows(OUT/"lane.csv",split)
    with (OUT/"marginals.npz").open("xb") as f:
        np.savez(f,**probs)
    print("marginal",len(means),len(split))


if __name__=="__main__":
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
import numpy as np
import torch
from cifar10_med_visible_prefix import (
    OUT, SEEDS, CELLS, VAR, OTHER, B, inputs, env, write_rows, read, sha, save, guard, net)

PAIRS=np.column_stack([np.arange(0,20,2),OTHER[::2]])
RESAMPLE=np.random.default_rng(131204).integers(0,10,(9999,10))
WEIGHTS=np.array([np.bincount(row,minlength=10) for row in RESAMPLE])/10
assert np.array_equal(np.sort(PAIRS.ravel()),np.arange(20))
BASE={c:("trip0" if c.startswith("trip") else "med0") for c in CELLS}
GROUPS=("donor","shift","near","far","near_minus_far")
NAMES=("G","RminusG","BminusG")


def estimate(values):
    assert values.shape==(20,) and np.isfinite(values).all()
    together=values[PAIRS].mean(1)
    samples=WEIGHTS@together
    lo,hi=np.quantile(samples,[.025,.975])
    leave=(together.sum()-together)/9
    return dict(mean=float(values.mean()),lo=float(lo),hi=float(hi),
                positive=int(np.sum(values>0)),dyads_positive=int(np.sum(together>0)),
                min_drop=float(leave.min()),max_drop=float(leave.max()))


def files(s,c):
    p=OUT/f"{s}-{c}.npz"
    bill=read(p.with_suffix(".json"))
    assert sha(p)==bill["data"] and sha(p.with_suffix(".csv"))==bill["records"]
    assert bill["frames"]==sha(OUT/"states.npz")
    assert bill["seed"]==s and bill["cell"]==c
    assert bill["model"]==read(OUT/"eligibility.json")["models"][str(s)][c]["weights"]
    return p,bill


def strata(y):
    k=np.arange(16)[None,:,None]
    slot=np.arange(B)[None,None,:]
    masks=dict(empty=k==0,all=k>0,early=(k>=1)&(k<=7),late=k>=8,matched=k>=3,
               row1=(k>=3)&(slot%12<6),row2=(k>=3)&(slot%12>=6),
               zero=(k>0)&(y==0),nonzero=(k>0)&(y!=0))
    masks.update({name:(k>0)&(slot%3==j) for j,name in enumerate(NAMES)})
    return {name:np.broadcast_to(m,y.shape) for name,m in masks.items()}


def per_image(values,mask):
    assert mask.shape==values.shape and (mask.sum(axis=(1,2))>0).all()
    return np.where(mask,values,0.).sum(axis=(1,2))/mask.sum(axis=(1,2))


def contrasts(values):
    out={VAR[j]:values[:,:,j]-values[:,:,0] for j in range(1,5)}
    out["near_minus_far"]=values[:,:,3]-values[:,:,4]
    return out


def evidence(s,c):
    path,bill=files(s,c)
    with np.load(path) as f:
        a={name:f[name] for name in ("nll","kl","tv")}
    assert all(v.shape==(20,16,5,192) and np.isfinite(v).all() for v in a.values())
    assert np.array_equal(a["nll"][:,0],np.repeat(a["nll"][:,0,:1],5,axis=1))
    return a,bill


def characterize(s,c,masks,a,bill):
    overview=[]
    for label,mask in masks.items():
        for j,name in enumerate(VAR):
            ce=per_image(a["nll"][:,:,j],mask)
            kl=per_image(a["kl"][:,:,j],mask)
            tv=per_image(a["tv"][:,:,j],mask)
            overview.append(dict(seed=s,cell=c,stratum=label,variant=name,n=int(mask.sum()),
                ce_image=ce.mean(),ce_byte=a["nll"][:,:,j][mask].mean(),
                kl=kl.mean(),tv=tv.mean(),per_image_min=mask.sum(axis=(1,2)).min()))
    cost=dict(seed=s,cell=c,rows=bill["calls"]*2,conditions=1600,
              reuse=1600-bill["calls"]*2,work=bill["work"],seconds=bill["seconds"],
              nll_count=a["nll"].size,peak=max(t["peak"] for t in bill["proof"]),
              head=sum([bill["proof"][0]["head"]])*bill["calls"],
              free_min=min(t["free"] for t in bill["proof"]))
    return overview,cost


def stats():
    _,y=inputs()
    masks=strata(y)
    summary,images,gates,costs,overview,bands=[],[],[],[],[],[]
    for s in SEEDS:
        raw={}
        for c in CELLS:
            guard()
            a,bill=evidence(s,c)
            tab,cost=characterize(s,c,masks,a,bill)
            overview.extend(tab)
            costs.append(cost)
            raw[c]=contrasts(a["nll"])
            comparisons={}
            for v in GROUPS:
                comparisons[v]={"level":raw[c][v]}
                if BASE[c]!=c:
                    comparisons[v]["learned"]=raw[c][v]-raw[BASE[c]][v]
                for kind,delta in comparisons[v].items():
                    for label,mask in masks.items():
                        header=dict(seed=s,cell=c,effect=v,estimate=kind,stratum=label)
                        by_image=per_image(delta,mask)
                        summary.append(dict(**header,n=int(mask.sum()),**estimate(by_image)))
                        for i,z in enumerate(by_image):
                            images.append(dict(**header,image=i+80,other=OTHER[i]+80,
                                               n=int(mask[i].sum()),value=z))
            for i in range(20):
                for k in range(16):
                    for j,v in enumerate(VAR):
                        sl=(i,k,j)
                        bands.append(dict(seed=s,cell=c,image=i+80,other=OTHER[i]+80,k=k,
                            visible=k*192,variant=v,labels=192,nll=a["nll"][sl].mean(),
                            delta=(a["nll"][sl]-a["nll"][i,k,0]).mean(),
                            kl=a["kl"][sl].mean(),tv=a["tv"][sl].mean()))
            if c not in ("med12","trip75"):
                continue
            for v in ("donor","shift","near_minus_far"):
                label="all" if v!="near_minus_far" else "matched"
                for kind,z in comparisons[v].items():
                    metrics=estimate(per_image(z,masks[label]))
                    bound="lo" if label=="all" else "mean"
                    gates.append(dict(seed=s,cell=c,effect=v,estimate=kind,criterion=bound,
                                      passed=metrics[bound]>0,**metrics))
    for name,table in [("stats",summary),("images",images),("means",overview),("bands",bands),
                       ("gates",gates),("work",costs)]:
        write_rows(OUT/f"{name}.csv",table)
    assert len(gates)==24
    save(OUT/"decision.json",dict(pairs=(PAIRS+80).tolist(),resampling=net.digest(RESAMPLE),
        pass_count=sum(d["passed"] for d in gates),propose_propagation=all(d["passed"] for d in gates),
        matrix=sum(t["work"] for t in costs),calls=sum(t["rows"]//2 for t in costs)))
    print(read(OUT/"decision.json"))


if __name__=="__main__":
    env()
    if sys.argv[1]=="stats":
        stats()
    elif sys.argv[1]=="explain":
        marginal()
    else:
        raise ValueError(sys.argv[1])
