"""Read-only cross-donor grid for the frozen single attention layer."""
import math
import sys
import time
import psutil
def mixture(nll):
    """Each row is a receiver. Only the diagonal has its own true visible prefix."""
    n=nll.shape[0]
    assert nll.shape==(n,15,n,192) and np.isfinite(nll).all()
    ids=np.arange(n)
    same=nll[ids,:,ids,:]
    others=(nll.sum(axis=2)-same)/(n-1)
    average=np.exp(-nll).mean(axis=2)
    foreign=-np.log((n*average-np.exp(-same))/(n-1))
    assert np.min(others-foreign)>=-1e-12
    assert np.allclose(others-same,(foreign-same)+(others-foreign),rtol=0,atol=1e-13)
    return dict(donor=others-same,mixed=foreign-same,jensen=others-foreign,
                pooled=-np.log(average)-same)


def pool():
    receipt=read(OUT/"population.json")
    summaries,details,leave=[],[],[]
    for s in SEEDS:
        old={}
        for c in CELLS:
            guard()
            p=OUT/f"pool-{s}-{c}.npy"
            assert sha(p)==receipt["files"][p.name]
            mat=np.load(p)
            orig=mixture(mat)
            baseline=BASE[c]
            values={}
            for skip in range(-1,20):
                if skip<0:
                    reduced=orig
                else:
                    reduced=mixture(np.delete(np.delete(mat,skip,axis=0),skip,axis=2))
                for name,data in reduced.items():
                    header=dict(seed=s,cell=c,metric=name)
                    val=data.mean()
                    values[skip,name]=val
                    ref=old[baseline][skip,name] if c!=baseline else val
                    if skip>=0:
                        leave.append(dict(**header,excluding=80+skip,mean=val,gain=val-ref))
                    else:
                        detail=data.mean((1,2))
                        details.extend(dict(**header,image=i+80,value=v) for i,v in enumerate(detail))
                        summaries.append(dict(**header,mean=val,gain=val-ref,
                                      count=int((detail>0).sum()),targets=data.size,
                                      early=data[:,:7].mean(),late=data[:,7:].mean()))
            old[c]=values
    for name,table in (("all_donors",summaries),("all_donors_by_image",details),
                       ("all_donors_leave_one",leave)):
        write_rows(OUT/(name+".csv"),table)
    print("pool",len(summaries),len(details),len(leave))


if __name__=="__main__":
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
import numpy as np
import torch
from torch.nn import functional as F
from cifar10_med_visible_prefix import (
    ROOT, OUT, SEEDS, CELLS, OTHER, inputs, env, sha, read, save, write_rows,
    frozen, flow, tm, raw, triplet, guard)
from cifar10_med_visible_prefix_stats import files, BASE

CHECK=(0,1,3,8,15)
LIMIT=1e-5


@torch.no_grad()
def table(model,tri,x,y,k,reference,truth):
    # Native positional embedding and pre-attention projection on the *clean-prefix*
    # row with the receiver's public noise tail. All rows at this clock are active.
    guard()
    st=[raw(seq,k) for seq in x]
    batch=tm.trip_batch if tri else lambda v:flow.tensors(v,256)
    if tri:
        st=list(map(triplet,st))
    parts=[batch(st[j:j+2]) for j in range(0,20,2)]
    ids,active,pos,mark,t=(torch.cat(v,dim=0) for v in zip(*parts,strict=True))
    assert active.all() and (t==k/16).all() and (pos==pos[0]).all()
    assert (mark==mark[0]).all() and torch.equal(ids.reshape(20,-1),torch.from_numpy(x).long())
    b,n=active.shape
    w=n//16
    a=k*w
    d=24
    assert (mark[:,:a]==0).all() and (mark[:,a:a+w]==1).all()
    angle=pos.unsqueeze(-1)*torch.exp(-math.log(10000)*torch.arange(0,d,2)/d)
    h=model.embedding(ids)+torch.cat((angle.sin(),angle.cos()),dim=-1)
    h=h+torch.cos(t[:,None,None]*torch.arange(d))
    h=h+F.one_hot(mark,d).float()
    q,key,value=model.qkv(model.norm1(h)).chunk(3,dim=-1)
    result=np.empty((20,20,192),dtype=np.float64)
    logit_error=nll_error=0.
    sl=slice(a,a+w)
    for i in range(b):
        # For receiver i, queries, suffix keys, suffix values and residual stream are fixed.
        # At k=0 the grid degenerates to the diagonal; no donor exists.
        size=b if k else 1
        def keys(tensor):
            if not k:
                return tensor[i:i+1]
            return torch.cat((tensor[:,:a],tensor[i:i+1,a:].expand(b,-1,-1)),dim=1)
        past=keys(key)
        values=keys(value)
        query=q[i:i+1,sl].expand(size,-1,-1)
        prob=torch.bmm(query*(d**-.5),past.transpose(1,2)).softmax(-1)
        v=h[i:i+1,sl]+model.project(torch.bmm(prob,values))
        del prob,past,values
        v=v+model.contract(F.gelu(model.expand(model.norm2(v))))
        scores=model.head(model.norm3(v)).reshape(size,192,256)
        # Drop the logits before examining any other receiver's labels.
        idx=torch.tensor(y[i],dtype=torch.long).expand(size,-1).unsqueeze(-1)
        loss=-scores.double().log_softmax(-1).gather(-1,idx).squeeze(-1)
        result[i]=loss.numpy()
        for j,donor in enumerate((i,OTHER[i])):
            z=donor if k else 0
            e=float(abs(scores[z].numpy()-reference[i,j]).max())
            logit_error=max(logit_error,e)
            nll_error=max(nll_error,float(abs(result[i,donor]-truth[i,j]).max()))
        del scores,loss
    assert np.isfinite(result).all() and max(logit_error,nll_error)<=LIMIT
    actual=b*(b if k else 1)
    # QKV for 20 source states once. Remaining matrix work on query strips only.
    return result,dict(k=k,receivers=b,contexts=actual,columns=n,query=w,logit_error=logit_error,
                       nll_error=nll_error,work=2*b*n*3*d*d+2*actual*w*(2*n*d+d*d+8*d*d+d*model.head.out_features))


def forward(validation):
    x,y=inputs()
    checked=[]
    for seed in SEEDS:
        for cell in CELLS:
            start=time.perf_counter()
            m=frozen(seed,cell)
            p,_=files(seed,cell)
            tri=cell.startswith("trip")
            with np.load(p) as z:
                ref=z["logits"][:,:,:2].copy()
                loss=z["nll"][:,:,:2].copy()
            path=OUT/f"pool-{seed}-{cell}.npy"
            dest=path.with_suffix(".validation.npz")
            done={}
            if not validation:
                proof=read(OUT/"validation.json")
                assert proof["files"][dest.name]==sha(dest)
                with np.load(dest) as f:
                    done={int(name):f[name] for name in f.files}
                assert tuple(done)==CHECK
            for k in (CHECK if validation else sorted(set(range(16))-set(CHECK))):
                values,bill=table(m,tri,x[:,k,0],y[:,k],k,ref[:,k],loss[:,k])
                checked.append(dict(seed=seed,cell=cell,**bill))
                done[k]=values
            if validation:
                with dest.open("xb") as f:
                    np.savez(f,**{str(k):val for k,val in done.items()})
            else:
                with path.open("xb") as f:
                    np.save(f,np.stack([done[k] for k in range(1,16)],axis=1))
            print(seed,cell,len(done),max(r["logit_error"] for r in checked),time.perf_counter()-start,flush=True)
            del ref,loss,done,m
    name="validation" if validation else "population"
    write_rows(OUT/f"{name}.csv",checked)
    targets=[OUT/(f"pool-{s}-{c}"+(".validation.npz" if validation else ".npy"))
             for s in SEEDS for c in CELLS]
    save(OUT/f"{name}.json",dict(files={f.name:sha(f) for f in targets},
         contexts=sum(q["contexts"] for q in checked),work=sum(q["work"] for q in checked),
         max_logit_error=max(q["logit_error"] for q in checked),
         max_nll_error=max(q["nll_error"] for q in checked)))


if __name__=="__main__":
    env()
    assert sha(ROOT/"supplement.md")=="f3b6fd5ba74d7ed1da56c272504e10de1125ea537ee6f541bd4e0dea83520d57"
    if sys.argv[1] in ("validate","population"):
        forward(sys.argv[1]=="validate")
    elif sys.argv[1]=="pool":
        pool()
    else:
        raise ValueError(sys.argv[1])
