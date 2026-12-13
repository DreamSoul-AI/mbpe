"""Run the paired initialization replication without mutating either earlier code path."""
from pathlib import Path
from types import SimpleNamespace
from time import perf_counter as now
import gc
import sys
import os

import numpy as np
import torch
from PIL import Image
from cifar10_med_triplet_replica import (
    INIT, DATA, P, PREV, SPEC, base, flow, net, natural, td, guard, locked, models,
    read, save, sha, write_rows, update, samples, verify_stream)


def reader(model,cfg):
    prior=P/"med.prior"
    assert sha(prior)==cfg["prior"]["med"]
    counts=np.fromfile(prior,"<u4")
    assert counts.shape==(256,) and counts.min()>0
    return SimpleNamespace(mode="literal",table=base.rect.basis(),limit=1,v=256,kinds=[0]*256,
                           support={1:np.arange(256)},cdf={1:counts.cumsum(dtype=np.int64)},model=model)


def load(out,cfg,arm,n):
    m=models(INIT)[arm]
    assert base.freeze_weights(m)==cfg["init"][arm]
    f=out/f"{arm}-{n}.pt"
    ck=torch.load(f,weights_only=True,map_location="cpu")
    assert ck["seed"]==INIT and ck["updates"]==n
    if n:
        tr=read(out/"training.json")
        spec=next(q for q in tr["arms"][arm]["checkpoints"] if q["steps"]==n)
        assert sha(f)==spec["proof"] and spec["digest"]==ck["digest"]
        assert ck["initial"]==cfg["init"][arm] and ck["lock"]==tr["lock"]==sha(out/"lock.json")
        assert ck["work"]==tr["arms"][arm]["trace"][n-1]["accumulated"]
        assert torch.equal(ck["rng"],torch.get_rng_state())
        assert {int(s["step"]) for s in ck["optimizer"]["state"].values()}=={n}
    else:
        assert ck["digest"]==natural.model_hash(m)
    m.load_state_dict(ck["model"],strict=True)
    assert natural.model_hash(m)==ck["digest"]
    return m.eval().requires_grad_(False),sha(f)


def file_guard():
    # run_pair writes and checks its own files after the 16th call.
    scope={"directory":None,"written":set(),"read":[]}
    def audit(event,args):
        if scope["directory"] is None or event!="open" or not isinstance(args[0],(str,bytes)):
            return
        f=Path(os.fsdecode(args[0])).resolve()
        if f.parent!=scope["directory"] or f.suffix not in (".rgb",".png",".wire",".npz"):
            raise RuntimeError("External file inside rollout: "+str(f))
        if "r" in (args[1] or ""):
            assert f in scope["written"]
            scope["read"].append(str(f.name))
        else:
            scope["written"].add(f)
    sys.addaudithook(audit)
    return scope


@torch.no_grad()
def generate(out,zero):
    cfg,_=locked(out)
    cells=["med0","trip0"] if zero else ["med12","trip12","trip75"]
    for cell in cells:
        (out/cell).mkdir()
    Image.preinit()
    scope=file_guard()
    completed=[]
    frames_log=[]
    prior=np.fromfile(P/"med.prior","<u4").cumsum(dtype=np.int64)
    for b in range(6):
        keys=cfg["roster"][2*b:2*b+2]
        for cell in (cells if b%2==0 else cells[::-1]):
            root=out/cell
            arm="trip" if cell.startswith("trip") else "med"
            n=int(cell[len(arm):])
            guard()
            gc.collect()
            try:
                start=now()
                m,proof=load(out,cfg,arm,n)
                before=natural.model_hash(m)
                a=reader(m,cfg)
                folder=root.resolve()
                tick=now()
                scope["directory"]=folder
                try:
                    if arm=="med":
                        rec=base.run_pair(out,root,cfg,a,arm,b,True)
                    else:
                        rec,frames,raw=td.pair(keys,a,m,b)
                        save_start=now()
                        for j,(wire,rgb) in enumerate(frames):
                            base.output_files(root,out,2*b+j,arm,wire,rgb,raw[j])
                        rec.update(save_verify_s=now()-save_start)
                        del frames,raw
                finally:
                    scope["directory"]=None
                rec.update(audit_inclusive_s=now()-tick,setup_s=tick-start,tracked=True,updates=n,
                           model=before,checkpoint=proof,cell=cell)
                assert natural.model_hash(m)==before and rec["keys"]==keys
                assert rec["nfe"]==len(rec["calls"])==16 and len(rec["steps"])==32
                for z,key in zip(rec["results"],keys,strict=True):
                    data=verify_stream(root,arm,z,key,prior,3 if arm=="trip" else 1)
                    frames_log.append(dict(cell=cell,**data))
                file=root/f"{b}.{arm}.json"
                save(file,rec)
                completed.append(dict(cell=cell,b=b,file=file.as_posix(),sha=sha(file),keys=keys))
                print(cell,b,[z["rgb"][:12] for z in rec["results"]],flush=True)
                del m,a,rec
            except Exception as e:
                save(out/f"failure-{cell}.json",dict(expected=len(cells)*12,done=completed,b=b,cell=cell,error=repr(e)))
                raise
    assert len(frames_log)==len(cells)*12
    suffix="initial" if zero else "trained"
    save(out/f"{suffix}.json",dict(completed=completed,denominator=len(frames_log),failed=0,
               reads_of_own_files=scope["read"],images=frames_log,lock=sha(out/"lock.json")))


def med_step(m,opt,data,cfg):
    a=reader(m,cfg)
    coords=np.concatenate([np.column_stack((np.full(192,j),d["targets"])) for j,d in enumerate(data)])
    snap=dict(coords=coords)
    def collect(layer,args,y):
        snap["scores"]=y.detach().numpy()[coords[:,0],coords[:,1]].copy()
    hook=m.head.register_forward_hook(collect)
    try:
        rec=flow.teach(m,data,(a.table,a.kinds,natural.allowed(a)),opt)
    finally:
        hook.remove()
    rec.update(arm="med",pad=0,projected=2*3072*256,ce_entries=384*256)
    for name,p in m.named_parameters():
        o=opt.state[p]
        for key,t in [(name,p),("grad."+name,p.grad),("m."+name,o["exp_avg"]),("v."+name,o["exp_avg_sq"])]:
            assert t.dtype==torch.float32 and t.isfinite().all()
            snap[key]=t.detach().numpy()
    return rec,snap


def train(out):
    cfg,lock=locked(out)
    initial=read(out/"initial.json")
    assert initial["denominator"]==24 and initial["failed"]==0 and initial["lock"]==sha(out/"lock.json")
    directory=out/"train"
    directory.mkdir()
    history={}
    brief=[]
    for arm,(stop,L,V) in SPEC.items():
        m,_=load(out,cfg,arm,0)
        m.requires_grad_(True).train()
        assert m.training and all(p.requires_grad for p in m.parameters())
        opt=torch.optim.AdamW(m.parameters(),lr=.001)
        budget=flow.CompleteBudget(2**36)
        prev=lock["initial"][arm]
        trace=[]
        checkpoints=[]
        state=torch.get_rng_state()
        price=6*base.work(L,V)["total"]
        start=now()
        for i,q in enumerate(lock["plan"][:stop]):
            guard()
            path=Path(q["paths"][arm])
            assert sha(path)==lock["files"][path.as_posix()]
            data=samples(path)
            assert i==budget.steps and budget.fits_closer(price) and natural.model_hash(m)==prev
            if arm=="med":
                rec,snap=med_step(m,opt,data,cfg)
            else:
                # Old first=True compares against the 291203 gradient archive.
                rec,snap=update(m,opt,data,False)
                if i<12:
                    with np.load(directory/f"{i:02d}.med.npz") as control:
                        np.testing.assert_array_equal(snap["coords"],control["coords"])
            assert torch.equal(torch.get_rng_state(),state)
            assert {int(s["step"]) for s in opt.state.values()}=={i+1}
            assert rec["work"]==price and rec["active_shape"]==[2,L,V]
            assert rec["targets"]==384 and rec["active"]==rec["paid"]==2*L
            assert rec["queries"]*V==384*256 and rec["pad"]==0
            assert len(rec["matrices"])==21 and sum(x["flop"] for x in rec["matrices"])==price
            assert rec["head"]==6*base.work(L,V)["head"]
            budget.commit(price)
            capture=directory/f"{i:02d}.{arm}.npz"
            net.archive(capture,snap)
            digest=natural.model_hash(m)
            assert digest!=prev
            rec.update(pair=q["pair"],k=q["bands"],seeds=q["seeds"],update=i+1,adam_step=i+1,
                       state=path.as_posix(),proof=sha(path),capture=capture.name,capture_hash=sha(capture),
                       before=prev,after=digest,accumulated=budget.total)
            prev=digest
            trace.append(rec)
            brief.append({k:rec[k] for k in ("arm","update","pair","k","seeds","loss","targets","queries",
                    "paid","pad","head","work","accumulated","peak","seconds","before","after","capture_hash")})
            if i+1 in (12,75):
                checkpoints.append(natural.dump_checkpoint(out,arm,m,opt,budget,cfg))
            print(arm,i+1,rec["loss"],budget.total,digest[:12],flush=True)
        budget.check()
        assert not budget.fits_closer(price)
        history[arm]=dict(trace=trace,steps=stop,checkpoints=checkpoints,work=budget.total,
                          min_free=min(q["free"] for q in trace),peak=max(q["peak"] for q in trace),
                          seconds=now()-start,max_rss=max(q["rss"] for q in trace))
        save(out/f"{arm}-trace.json",history[arm])
        del opt,m
    assert abs(history["med"]["work"]-history["trip"]["work"])<=.05*2**36
    write_rows(out/"train.csv",brief)
    save(out/"training.json",dict(arms=history,lock=sha(out/"lock.json"),seed=INIT,data_seed=DATA,
                                    optimizer=dict(lr=.001,other="AdamW defaults"),formal=False))


def dispatch(out,phase):
    if phase in ("zero","sample"):
        generate(out,phase=="zero")
    elif phase=="train":
        train(out)
    else:
        import cifar10_med_triplet_consistency as check
        check.dispatch(out,phase)
