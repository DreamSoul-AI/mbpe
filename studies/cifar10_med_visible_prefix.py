"""Controlled visible-prefix substitutions for the two archived MED denoisers."""
from pathlib import Path
import datetime
import os
import sys
import time
import psutil

if __name__ == "__main__":
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)

import numpy as np
import torch
import cifar10_med_triplet_replica as rep
from cifar10_med_triplet_flow import (
    base, flow, net, natural, tm, triplet, T, P, sha, save, read, write_rows, rows, guard)
from cifar10_med_triplet_flow_diagnosis import state_reader
from cifar10_med_triplet_followup import load

ROOT = Path("tmp/2026-12-13-cifar-med-prefix")
OUT = ROOT/"run"
SEEDS = (291203,291204)
FOLDERS = (rep.PREV, Path("tmp/2026-12-13-cifar-med-triplet-replica/run-r01"))
LOCKS = ("30095182dbc92d795c9f9185d92b6a78b6ad468b3f17a9de2bdbbd3345734bf4",
         "e547413c01aaaaa810f8f84154c550953bae1d1ed040e1a407948fb1145da5c9")
CELLS = ("med0","med12","trip0","trip12","trip75")
VAR = ("clean","donor","shift","near","far")
PROTOCOL = "ea0ac59ec95bb1d38fb22670f3be09eb20efeF82dc7d2e4310c543cf9e5b6b54".lower()
ORDER = np.arange(20)
OTHER = (ORDER + np.where(ORDER%2 == 0, 7, -7))%20
pack, codec = base.pack, base.med
B = 192


def check():
    assert __debug__ and os.environ["CUDA_VISIBLE_DEVICES"] in ("","-1")
    assert os.environ["HF_HUB_OFFLINE"]=="1" and sha(ROOT/"protocol.md")==PROTOCOL
    guard()
    flow.safety(3072,2,256)
    assert np.array_equal(OTHER[OTHER],ORDER) and (OTHER!=ORDER).all()
    assert tuple(sha(r/"lock.json") for r in FOLDERS)==LOCKS


def checkpoint(s, cell):
    root=FOLDERS[SEEDS.index(s)]
    cfg=read(root/"lock.json")["cfg"]
    assert cell in CELLS and cfg["seed"]==s and not cfg["formal"]
    if s==291203:
        _,m,proof=state_reader(root,cfg,cell)
    else:
        arm="trip" if cell.startswith("trip") else "med"
        m,proof=load(root,cfg,arm,int(cell[len(arm):]))
    assert not m.training and not any(p.requires_grad for p in m.parameters())
    return m,dict(weights=natural.model_hash(m),proof=proof)


def frozen(s,cell):
    m,d=checkpoint(s,cell)
    assert d==read(OUT/"eligibility.json")["models"][str(s)][cell]
    return m


def prefixes(a,b,k):
    n=k*B
    if not 0<=k<16 or any(z.shape!=(n,) or z.dtype!=np.uint8 for z in (a,b)):
        raise ValueError("visible bytes only")
    if not k:
        return [a.copy() for _ in VAR]
    own=pack.unscan(a,2*k,32)
    moved=np.roll(own,16,axis=1)
    assert np.array_equal(np.sort(own,axis=1),np.sort(moved,axis=1))
    return [a,b,pack.scan(moved),np.r_[a[:-B],b[-B:]],np.r_[b[:B],a[B:]]]


def raw(x,k):
    if x.shape!=(3072,) or not 0<=k<16 or x.dtype!=np.uint8:
        raise ValueError("malformed state")
    return dict(x=x.astype("u2"),pos=np.arange(3072,dtype="u2"),
                mark=(np.sign(np.arange(3072)//B-k)+1).astype("u1"),k=np.array(k,"i4"))


def positive():
    # Toy categorical reader predicts the pixel directly above from the last visible row.
    field=(np.arange(32)[:,None]*3+np.arange(3)[None,:]).astype("u1")
    history=np.broadcast_to(field,(6,32,3)).copy()
    history[:2]^=128
    a=pack.scan(history)
    variants=prefixes(a,a^128,3)
    def loss(prefix,y):
        pred=pack.unscan(prefix,6,32)[-1]
        return float(np.log(np.exp(4)+255)-4*(pred==y).mean())
    correct=np.array([loss(z,field) for z in variants])
    inverse=np.array([loss(z,field^128) for z in variants])
    assert np.allclose(correct-correct[0],[0,4,4,4,0])
    assert np.isclose(inverse[1]-inverse[0],-4)
    assert all(np.array_equal(v,w) for v,w in zip(prefixes(a,a,3),prefixes(a,a,3),strict=True))
    reject=[]
    for name,fn in [
        ("short",lambda:prefixes(a[:-1],a,3)),("answer",lambda:prefixes(np.r_[a,field.ravel()],a,3)),
        ("channel",lambda:prefixes(history,a,3)),("clock",lambda:raw(np.zeros(3072,"u1"),16)),
        ("slot",lambda:triplet({**raw(np.zeros(3072,"u1"),3),"pos":np.arange(3072)[::-1]}))]:
        try:
            fn()
        except ValueError:
            reject.append(name)
        else:
            raise RuntimeError(name)
    flat=np.log(np.full((5,256),1/256))[:,field].mean(axis=(1,2))
    assert np.array_equal(flat-flat[0],np.zeros(5))
    return dict(toy_nll=correct.tolist(),opposite=inverse.tolist(),flat=(-flat).tolist(),rejected=reject)


def qualify():
    tests=positive()
    cfg,old=rep.old.locked(FOLDERS[0])
    _,new=rep.locked(FOLDERS[1])
    roles=new["roles"]
    assert len(set(roles))==100 and roles==read(rep.N/"lock.json")["roles"]
    models={s:{c:checkpoint(s,c)[1] for c in CELLS} for s in SEEDS}
    assert len({m["weights"] for row in models.values() for m in row.values()})==10
    refs=[r for r in rows(T/"frames.csv") if r["arm"]=="trip"]
    assert len(refs)==100
    scans=[]
    for i,r in enumerate(refs):
        p=T/"wire"/f"{i}.trip"
        assert sha(p)==old["files"][p.as_posix()]==new["files"][p.as_posix()]==r["frame"]
        assert int(r["i"])==i and r["role"]==("fit" if i<80 else "dev")
        with p.open("rb") as f:
            rgb,=base.read_archive(f)
        assert base.digest(rgb)==r["rgb"]==roles[i]
        seq=np.frombuffer(p.read_bytes(),"u1",offset=14)
        assert np.array_equal(pack.scan(codec.residual(np.frombuffer(rgb,"u1").reshape(32,32,3),"med")),seq)
        assert codec.restore(pack.unscan(seq,32,32),"med").tobytes()==bytes(rgb)
        scans.append(seq)
    scans=np.stack(scans)
    prior=np.fromfile(P/"med.prior","<u4")
    assert np.array_equal(np.bincount(scans[:80].ravel(),minlength=256)+1,prior)
    result=dict(models=models,tests=tests,roles=roles,locks=LOCKS,protocol=PROTOCOL,
                sources=[r["frame"] for r in refs],prior=sha(P/"med.prior"),
                python=sys.version,torch=torch.__version__,numpy=np.__version__)
    with (OUT/"med.npy").open("xb") as f:
        np.save(f,scans)
    result["med"]=sha(OUT/"med.npy")
    save(OUT/"eligibility.json",result)
    print("eligible",len(roles),tests,flush=True)


def make_inputs():
    eligible=read(OUT/"eligibility.json")
    assert sha(OUT/"med.npy")==eligible["med"]
    scans=np.load(OUT/"med.npy")[80:]
    cfg=read(FOLDERS[0]/"lock.json")["cfg"]
    reader=base.assets(P,"med",cfg)
    x=np.empty((20,16,5,3072),"u1")
    y=np.empty((20,16,B),"u1")
    log=[]
    for i,d in enumerate(OTHER):
        guard()
        rgb=codec.restore(pack.unscan(scans[i],32,32),"med")
        for k in range(16):
            n=k*B
            seed=4000000+16*(i+80)+k
            alt=rgb.copy()
            alt[2*k:]^=255
            sr=pack.scan(codec.residual(alt,"med"))
            assert np.array_equal(sr[:n],scans[i,:n])
            mutated=scans[i].copy()
            mutated[n:]^=255
            canvas,h,source,lookup=base.design_input(reader,scans[i,:n],k,seed)
            _,h2,other,lk=base.design_input(reader,mutated,k,seed)
            assert h==h2 and lookup==lk and all(np.array_equal(other[v],source[v]) for v in source)
            u=np.random.default_rng([seed,k,0,0]).random(3072)
            cdf=reader.cdf[1]
            expected=np.r_[scans[i,:n],(u[n:n+B]*256).astype("u1"),
                           cdf.searchsorted(u[n+B:]*cdf[-1],side="right").astype("u1")]
            assert all(np.array_equal(source[v],a) for v,a in raw(expected,k).items())
            options=prefixes(scans[i,:n],scans[d,:n],k)
            for v,p in enumerate(options):
                x[i,k,v]=expected
                x[i,k,v,:n]=p
                if n:
                    g=pack.unscan(p,2*k,32)
                    back=codec.restore(g,"med")
                    assert np.array_equal(g,codec.residual(back,"med"))
                    if v==0:
                        assert np.array_equal(back,rgb[:2*k])
                state=raw(x[i,k,v],k)
                trio=triplet(state)
                assert np.array_equal(trio["x"].ravel(),state["x"])
                assert np.array_equal(trio["mark"].repeat(3),state["mark"])
                assert np.array_equal(state["x"][n:],source["x"][n:])
                diff=(p!=options[0]).reshape(-1,3)
                log.append(dict(image=i+80,donor=d+80,band=k,noise=seed,condition=VAR[v],
                                known=n,hidden=3072-n,supervised=B,changed=int(diff.sum()),
                                g=int(diff[:,0].sum()),r=int(diff[:,1].sum()),b=int(diff[:,2].sum()),
                                rgb_prefix=net.digest(back) if n else "",state=net.digest(x[i,k,v]),
                                hidden_hash=net.digest(x[i,k,v,n:]),altered_rgb=3072-n,
                                altered_residual=3072-n,visible_leak=0))
            labels=base.training_labels(canvas,len(h),scans[i],k,lookup)
            assert np.array_equal(labels[:,0],np.arange(n,n+B)) and (labels[:,2]==1).all()
            assert np.array_equal(labels[:,1],scans[i,n:n+B])
            y[i,k]=labels[:,1]
        print("prepared",i+80,flush=True)
    assert np.array_equal(y.reshape(20,-1),scans)
    assert (x[:,0]==x[:,0,:1]).all() and (x[:,1,[3,4]]==x[:,1,1:2]).all()
    write_rows(OUT/"states.csv",log)
    with (OUT/"states.npz").open("xb") as f:
        np.savez(f,x=x,labels=y)
    save(OUT/"inputs.json",dict(states=sha(OUT/"states.npz"),visibility=sha(OUT/"states.csv"),
         eligibility=sha(OUT/"eligibility.json"),other=OTHER.tolist(),variants=VAR))
    print("prepared",x.shape,y.shape,flush=True)


def env():
    check()
    print(datetime.datetime.now().astimezone().isoformat(),"threads",torch.get_num_threads(),
          "free",psutil.virtual_memory().available,"cuda_init",torch.cuda.is_initialized(),flush=True)


def inputs():
    lock=read(OUT/"inputs.json")
    for name,key in [("states.npz","states"),("states.csv","visibility"),("eligibility.json","eligibility")]:
        assert sha(OUT/name)==lock[key]
    with np.load(OUT/"states.npz") as z:
        return z["x"],z["labels"]


def project(model,trip,pair,k,measure):
    states=[raw(seq,k) for seq in pair]
    data=tm.trip_batch(list(map(triplet,states))) if trip else flow.tensors(states,256)
    b,n=data[1].shape
    v=768 if trip else 256
    assert b==2 and n*v==3072*256 and data[1].all()
    assert np.array_equal(data[0].numpy().reshape(2,3072),pair)
    assert torch.all(data[3].repeat_interleave(v//256,dim=1)[:,k*B:(k+1)*B]==1)
    flow.safety(n,b,v)
    ledger=net.Ledger() if measure else None
    if ledger:
        ledger.track("weights",list(model.parameters()))
        ledger.track("input",data)
        with ledger:
            logits=flow.forward(model,*data)
    else:
        logits=flow.forward(model,*data)
    assert logits.shape==(b,n,v) and logits.dtype==torch.float32 and torch.isfinite(logits).all()
    picked=logits.view(2,3072,256)[:,k*B:(k+1)*B].contiguous()
    return picked,flow.executed(ledger,b,n,v,False) if ledger else None


@torch.no_grad()
def evaluate(s,cell):
    x,y=inputs()
    m=frozen(s,cell)
    before=natural.model_hash(m)
    target=OUT/f"{s}-{cell}.npz"
    assert not target.exists()
    logits=np.empty((20,16,5,B,256),"f4")
    log=[]
    proof=[]
    started=time.perf_counter()
    for k in range(16):
        for i in range(0,20,2):
            ids=slice(i,i+2)
            for v in range(5):
                q=x[ids,k,v]
                prior=next((j for j in range(v) if np.array_equal(x[ids,k,j],q)),None)
                start=time.perf_counter()
                if prior is not None:
                    logits[ids,k,v]=logits[ids,k,prior]
                else:
                    chosen,bill=project(m,cell.startswith("trip"),q,k,i==0 and v==0)
                    if bill is not None:
                        proof.append(bill)
                        assert bill["work"]==proof[0]["work"]
                    logits[ids,k,v]=chosen.numpy()
                log.append(dict(seed=s,cell=cell,first=i+80,k=k,variant=VAR[v],
                    reused_from=VAR[prior] if prior is not None else "",called=int(prior is None),
                    paid=proof[0]["paid"] if prior is None else 0,
                    work=proof[0]["work"] if prior is None else 0,
                    elapsed=time.perf_counter()-start,x=net.digest(q),out=net.digest(logits[ids,k,v])))
        print(s,cell,k,"elapsed",round(time.perf_counter()-started,3),flush=True)
    assert natural.model_hash(m)==before
    assert len(proof)==16 and len(log)==800 and np.isfinite(logits).all()
    nll=np.empty(logits.shape[:-1],"f8")
    kl=np.empty_like(nll)
    tv=np.empty_like(nll)
    for i in range(20):
        lp=torch.from_numpy(logits[i]).double().log_softmax(-1)
        p=lp.exp()
        index=torch.tensor(y[i],dtype=torch.long)[:,None,:,None].expand(-1,5,-1,-1)
        nll[i]=-lp.gather(-1,index).squeeze(-1).numpy()
        kl[i]=(p[:,:1]*(lp[:,:1]-lp)).sum(-1).numpy()
        tv[i]=0.5*(p[:,:1]-p).abs().sum(-1).numpy()
    assert (tv[:,0]==0).all() and (tv[:,:,0]==0).all() and kl.min()>=-1e-12
    assert (nll[:,1,[3,4]]==nll[:,1,1:2]).all()
    with target.open("xb") as f:
        np.savez(f,logits=logits,nll=nll,kl=kl,tv=tv)
    write_rows(target.with_suffix(".csv"),log)
    save(target.with_suffix(".json"),dict(seed=s,cell=cell,proof=proof,
        model=before,seconds=time.perf_counter()-started,calls=sum(t["called"] for t in log),
        work=sum(t["work"] for t in log),frames=sha(OUT/"states.npz"),data=sha(target),
        records=sha(target.with_suffix(".csv"))))
    print("ready",s,cell,target,flush=True)


if __name__=="__main__":
    env()
    if sys.argv[1]=="prepare":
        OUT.mkdir()
        qualify()
    elif sys.argv[1]=="inputs":
        make_inputs()
    elif sys.argv[1].isdigit():
        seed=int(sys.argv[1])
        for cell in CELLS:
            evaluate(seed,cell)
    else:
        raise ValueError(sys.argv[1])
