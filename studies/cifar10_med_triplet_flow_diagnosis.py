"""No optimizer or free sampling: frozen paired teacher states, realized occupancy and parameter changes."""
from time import perf_counter
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F

from cifar10_med_triplet_flow import (base,flow,natural,net,tm,triplet,T,N,P,CELLS,
                                     locked,samples,read,rows,sha,save,write_rows,guard)
from cifar10_med_triplet_flow_sample import restored


def state_reader(out,cfg,cell):
    if cell.startswith("med"):
        a,proof=natural.checkpoint(N,cfg,"med",int(cell[3:]))
        model=a.model
    else:
        a,model,proof=restored(out,cfg,int(cell[4:]))
    assert not model.training and not any(p.requires_grad for p in model.parameters())
    assert all(p.dtype==torch.float32 and p.device.type=="cpu" for p in model.parameters())
    return a,model,proof


def prepare_dev(out,cfg,lock):
    """Exact old states. Labels become visible to the diagnostic only after input construction."""
    reader=base.assets(P,"med",cfg)
    order=flow.batches(291203,20)
    index={(int(d["step"]),int(d["j"]),d["arm"]):d for d in rows(T/"plans.csv") if d["role"]=="dev"}
    sources=read(N/"lock.json")["roles"]
    view={}
    info=[]
    for step in range(40,50):
        pair=[v+80 for v in next(order)]
        rng=np.random.default_rng([291203,131226,step])
        bands=rng.integers(16,size=2)
        seeds=rng.integers(2**31,size=2)
        files={a:T/"states"/f"{step}.{a}.npz" for a in ("med","trip")}
        for path in files.values():
            assert lock["files"][path.as_posix()]==sha(path)
        inputs={a:samples(p) for a,p in files.items()}
        for j,i in enumerate(pair):
            k,seed=int(bands[j]),int(seeds[j])
            assert 80<=i<100
            wire=T/"wire"/f"{i}.trip"
            true=np.frombuffer(wire.read_bytes(),np.uint8,offset=14)
            start=k*192
            prefix=true[:start]
            z,past,raw,lookup=base.design_input(reader,prefix,k,seed)
            # Adversarial suffix of a different length-free value at every unrevealed site.
            alt=true.copy()
            alt[start:]^=255
            z2,p2,other,other_lookup=base.design_input(reader,alt,k,seed)
            assert p2==past and lookup==other_lookup and z.written==z2.written==start
            assert all(np.array_equal(raw[q],other[q]) for q in raw)
            labels=base.training_labels(z,len(past),true,k,lookup)
            bad=base.training_labels(z2,len(p2),alt,k,other_lookup)
            assert (labels[:,1]!=bad[:,1]).all()
            assert np.array_equal(labels[:,0],np.arange(start,start+192))
            assert np.array_equal(labels[:,1],true[start:start+192]) and (labels[:,2]==1).all()
            for a,ref in [("med",raw),("trip",triplet(raw))]:
                q=index[step,j,a]
                assert (i,k,seed)==tuple(int(q[s]) for s in ("i","k","seed"))
                d=inputs[a][j]
                assert all(np.array_equal(d[key],ref[key]) for key in ref)
                assert np.array_equal(d["targets"],labels)
            item=inputs["trip"][j]
            assert np.array_equal(item["x"].ravel(),raw["x"])
            assert np.array_equal(np.repeat(item["mark"],3),raw["mark"])
            assert np.array_equal(item["pos"].repeat(3)+np.tile(np.arange(3),1024),raw["pos"])
            info.append(dict(step=step,j=j,i=i,k=k,seed=seed,source=sources[i],frame=sha(wire),
                             visible=start,noise=3072-start,targets=192,changed_suffix=3072-start,
                             changed_labels=192,inputs_changed=0,x_hash=net.digest(raw["x"]),
                             y_hash=net.digest(labels),med=sha(files["med"]),trip=sha(files["trip"])))
        view[step]=inputs
    assert sorted(d["i"] for d in info)==list(range(80,100))
    role_file=out/"dev_roles.csv"
    if role_file.exists():
        assert rows(role_file)==[{k:str(v) for k,v in q.items()} for q in info]
    else:
        write_rows(role_file,info)
    return view,info


def channels(nll,y):
    stats={}
    for key,mask in [("all",np.ones(y.shape,bool)),("zero",y==0),("nonzero",y!=0),
                     *[(c,np.broadcast_to(np.arange(3)==n,y.shape))
                       for n,c in enumerate(("G","R_minus_G","B_minus_G"))]]:
        count=int(mask.sum())
        stats["n_"+key]=count
        stats["ce_"+key]=float(nll[mask].mean()) if count else None
    return stats


def teacher(out,cfg,lock):
    batches,info=prepare_dev(out,cfg,lock)
    labels=np.stack([d["targets"][:,1].reshape(64,3)
                     for inputs in batches.values() for d in inputs["med"]])
    assert labels.shape==(20,64,3)
    prior=np.frombuffer((P/"med.prior").read_bytes(),dtype="<u4").astype(float)
    prior/=prior.sum()
    logp=np.log(prior)
    entropy={"prior":-logp[labels]}
    records,per_image,ce_ledger=[],[],{}
    values={"labels":labels,"prior":prior}
    for cell in CELLS:
        a,m,ck=state_reader(out,cfg,cell)
        arm="trip" if cell.startswith("trip") else "med"
        batches_scores=[]
        for step,states in batches.items():
            data=states[arm]
            batch=tm.trip_batch(data) if arm=="trip" else flow.tensors(data,256)
            n=batch[1].shape[1]
            v=m.head.out_features
            flow.safety(n,2,v)
            assert n*v==3072*256
            ledger=net.Ledger()
            ledger.track("weights",list(m.parameters()))
            ledger.track("input",batch)
            capture=[]
            hook=m.head.register_forward_pre_hook(lambda layer,args:capture.append(args[0]))
            start=perf_counter()
            try:
                with ledger:
                    logits=flow.forward(m,*batch)
            finally:
                hook.remove()
            seconds=perf_counter()-start
            receipt=flow.executed(ledger,2,n,v,False)
            assert receipt["work"]==2*base.work(n,v)["total"]
            idx=torch.as_tensor(np.stack([d["targets"][:,0] for d in data]),dtype=torch.long)
            chosen=logits.view(2,3072,256)[torch.arange(2)[:,None],idx].reshape(2,64,3,256)
            assert len(capture)==1
            h=capture.pop().double()
            # FP64 independent projections. For trip the same 24-vector serves all three lanes.
            direct=[]
            for c in range(3):
                offset=c*256 if arm=="trip" else 0
                pos=idx[:,c::3]//(v//256)
                before=h[torch.arange(2)[:,None],pos]
                direct.append(before@m.head.weight[offset:offset+256].double().T+
                              m.head.bias[offset:offset+256].double())
            err=(torch.stack(direct,dim=2)-chosen.double()).abs().max().item()
            assert err<1e-5 and torch.isfinite(logits).all()
            records.append(dict(cell=cell,step=step,proof=ck,logits=net.digest(logits.numpy()),
                                max_projection_error=err,seconds=seconds,**receipt))
            batches_scores.append(chosen.numpy())
            del logits,h,batch,ledger,chosen
        scores=np.concatenate(batches_scores)
        target=torch.from_numpy(labels.astype(np.int64))
        lp=F.log_softmax(torch.from_numpy(scores).double(),dim=-1)
        assert (lp.exp().sum(-1)-1).abs().max().item()<1e-12
        loss=-lp.gather(-1,target[...,None]).numpy()[...,0]
        entropy[cell]=loss
        values[cell]=scores
        q=lp.numpy()
        ce_ledger[cell]=dict(top1=float((scores.argmax(3)==labels).mean()),pzero=float(np.exp(q[...,0]).mean()),
                             kl_to_prior=float((np.exp(q)*(q-logp)).sum(-1).mean()),
                             **channels(loss,labels))
        print(cell,ce_ledger[cell],flush=True)
    ce_ledger["prior"]=dict(pzero=float(prior[0]),**channels(entropy["prior"],labels))
    estimates=read(out/"score.json")["effects"]
    for cell,terms in entropy.items():
        for i,d in enumerate(info):
            per_image.append(dict(cell=cell,i=d["i"],k=d["k"],step=d["step"],**channels(terms[i],labels[i])))
        values["nll_"+cell]=terms
    for key,spec in estimates.items():
        x=sum(c*entropy[cell] for cell,c in spec["contrast"].items())
        ce_ledger[key]=dict(by_image=x.mean((1,2)).tolist(),**channels(x,labels))
    for cell in ("med12","trip12","trip75"):
        x=entropy[cell]-entropy["prior"]
        ce_ledger[cell+"_minus_prior"]=dict(by_image=x.mean((1,2)).tolist(),**channels(x,labels))
    np.testing.assert_allclose(ce_ledger["I"]["ce_all"],
        ce_ledger["I12"]["ce_all"]+ce_ledger["extra"]["ce_all"],atol=1e-12)
    net.archive(out/"dev_logits.npz",values)
    write_rows(out/"dev_ce.csv",per_image)
    save(out/"dev_calls.json",records)
    save(out/"dev_ce.json",dict(groups=ce_ledger,labels=3840,per_channel=1280,
         diagnostic_work=sum(z["work"] for z in records),max_projection_error=max(
         z["max_projection_error"] for z in records),nfe_pairs=len(records),training=False,
         actual_pzero=float((labels==0).mean()),scores=sha(out/"dev_logits.npz")))


@torch.no_grad()
def run(out):
    cfg,lock=locked(out)
    teacher(out,cfg,lock)
