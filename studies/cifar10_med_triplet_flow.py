"""Paired natural MED and one-position three-lane MED pilot, no new references."""
from pathlib import Path
import importlib
import json
import platform
import psutil

if __name__ == "__main__":
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)

import numpy as np
import torch
import cifar10_med_domino_draw as base
import cifar10_med_domino_flow as natural
import cifar10_med_triplet_net as tm
from cifar10_med_triplet import triplet
from cifar10_med_domino_draw import flow, net, read, sha, save, rows, write_rows, guard

T = Path("tmp/2026-12-13-cifar-med-triplet/run-r01")
N = Path("tmp/2026-12-13-cifar-med-domino-flow/run-r01")
P = natural.OLD
PROTOCOL = "d5f82bb7667f64b055cf997c445e8f5661fcfb2e5bbe54ffd4f518ab1743d8e1"
PREVIOUS = {
    N: "e27ff199de87c94aa3b3602e031add20ebcfb1fc01b3dc2b683815754442e754",
    T: "412138b3678c43fcd8e60cdab2730b31f4d8a811549209e9f6d1943a974dae3e"
}
CELLS = ("med0", "trip0", "med12", "trip12", "trip75")


def folder(out, cell):
    if cell.startswith("med"):
        return natural.location(N, cell), "med"
    return {"trip0": T/"draw", "trip12": out/"bridge", "trip75": out/"draw"}[cell], "trip"


def statefile(i):
    if not 0 <= i < 75:
        raise IndexError(i)
    return T/"states"/f"{i}.trip.npz" if i < 40 else T/"continuation"/f"{i}.npz"


def samples(path):
    with np.load(path, allow_pickle=False) as a:
        return [{nm: a[str(j)+nm] for nm in ("x","pos","mark","k","targets")} for j in range(2)]


def initial(cfg):
    a = base.assets(P,"med",cfg)
    model = tm.make_triplet(a.model)
    assert base.freeze_weights(model) == read(T/"initial.json")["trip"]
    with np.load(T/"weights.npz") as w:
        for nm,p in model.named_parameters():
            assert np.array_equal(w[nm],p.detach().numpy())
    return a, model


def configuration(out):
    guard()
    assert __debug__ and not torch.cuda.is_initialized() and torch.get_num_threads()==1
    natural.check_saved(out.parent/"protocol.md",PROTOCOL)
    for root,key in PREVIOUS.items():
        natural.check_saved(root.parent/"manifest.json",key)
    cfg = natural.locked(N)
    assert (platform.python_version(),np.__version__,torch.__version__)==tuple(
        cfg[k] for k in ("python","numpy","torch"))
    cfg["init"]["trip"]=read(T/"initial.json")["trip"]
    assert cfg["roster"]==[dict(identity=f"med-byte-flow-{i:02d}",flow_seed=386000000+i,
                                constraint_seed=386000100+i) for i in range(12)]
    return cfg


def locked(out):
    cfg=configuration(out)
    lock=read(out/"lock.json")
    assert lock["cfg"]==cfg and lock["protocol"]==PROTOCOL
    for path,key in lock["files"].items():
        natural.check_saved(Path(path),key)
    return cfg,lock


def prepare(out):
    cfg=configuration(out)
    files={}
    for root in (T,N,P):
        index=read(root.parent/"manifest.json")["artifacts"]
        for name,key in index.items():
            path=Path(name) if root==T else root.parent/name
            if not path.is_relative_to(root):
                continue
            relative=path.relative_to(root).as_posix()
            if root==T:
                use=relative.startswith(("draw/","wire/","states/","continuation/","ops/0.trip.")) or relative in (
                    "initial.json","weights.npz","matching.csv","requests.json","first_grad.npz","frames.csv","plans.csv")
            elif root==N:
                use=relative in ("training.json","train.csv","med-12.pt","lock.json","features.npz","score.json") or (
                    relative.startswith(("train/","draw/")) and ".med." in name)
            else:
                use=relative in ("public.json","med.prior","med-initial.npz") or (
                    relative.startswith(("plan/","draw/")) and ".med." in name)
            if use:
                natural.check_saved(path,key)
                files[path.as_posix()]=key
    for f in (T/"weights.npz",T/"initial.json",T/"first_grad.npz",T/"matching.csv",N/"med-12.pt",
              N/"training.json",P/"med.prior"):
        assert f.as_posix() in files, f
    a,m=initial(cfg)
    literal,ckhash=natural.checkpoint(N,cfg,"med",12)
    trace=read(N/"training.json")["arms"]["med"]["trace"]
    assert len(trace)==12 and sum(d["work"] for d in trace)==71005372416
    frames=[q for q in rows(T/"frames.csv") if q["arm"]=="trip"]
    assert len(frames)==100 and len({q["rgb"] for q in frames})==100
    ids=[]
    for i,q in enumerate(frames):
        f=T/"wire"/f"{i}.trip"
        assert int(q["i"])==i and q["role"]==("fit" if i<80 else "dev")
        assert q["frame"]==files[f.as_posix()] and f.read_bytes()==(base.OLD/"wire"/f"{i}.med").read_bytes()
        ids.append(np.frombuffer(f.read_bytes(),dtype="u1",offset=14))
    assert np.array_equal(np.bincount(np.concatenate(ids[:80]),minlength=256)+1,
                          np.frombuffer((P/"med.prior").read_bytes(),dtype="<u4"))
    order=flow.batches(291203,80)
    plan=[]
    for i,q in enumerate(x for x in rows(T/"matching.csv") if x["arm"]=="trip"):
        guard()
        rng=np.random.default_rng([291203,131226,i])
        pair=next(order)
        ks=rng.integers(16,size=2).tolist()
        seeds=rng.integers(2**31,size=2).tolist()
        assert [pair,ks,seeds]==[json.loads(q[k]) for k in ("pair","bands","seeds")]
        assert int(q["step"])==i and int(q["matrix"])==915406848 and int(q["pad"])==0
        f=statefile(i)
        for j,d in enumerate(samples(f)):
            k=ks[j]
            raw=ids[pair[j]]
            n=k*192
            z,prefix,cond,lookup=base.design_input(a,raw[:n],k,seeds[j])
            assert z.written==n and len(prefix)==n
            assert all(np.array_equal(d[key],x) for key,x in triplet(cond).items())
            assert np.array_equal(d["targets"],np.column_stack((np.arange(n,n+192),raw[n:n+192],np.ones(192))))
            if i<12:
                rec=trace[i]
                assert rec["pair"]==pair and rec["k"]==ks and rec["targets"]==384
                path=P/"plan"/rec["state"]
                assert sha(path)==rec["proof"] and rec["before"]==(trace[i-1]["after"] if i else natural.model_hash(a.model))
                old=samples(path)[j]
                assert all(np.array_equal(cond[key],old[key]) for key in cond)
                assert np.array_equal(old["targets"],d["targets"])
                natural.check_saved(N/"train"/rec["capture"],rec["capture_hash"])
        plan.append(dict(step=i,pair=pair,bands=ks,seeds=seeds,path=f.as_posix(),hash=files[f.as_posix()]))
    assert len(plan)==75
    endpoints={}
    for cell in ("med0","med12","trip0"):
        root,arm=folder(out,cell)
        batches=list(natural.records(N,cfg,cell)) if arm=="med" else [read(root/f"{b}.trip.json") for b in range(6)]
        obs=[]
        for b,batch in enumerate(batches):
            assert batch["keys"]==cfg["roster"][b*2:b*2+2] and batch["tracked"]
            assert batch["nfe"]==len(batch["calls"])==16
            for j,d in enumerate(batch["results"]):
                idx=b*2+j
                assert d["identity"]==cfg["roster"][idx]["identity"]
                assert net.digest(natural.fresh_pixels(root,arm,idx))==d["rgb"]
                obs.append(d["rgb"])
        assert len(obs)==12
        endpoints[cell]=obs
    for mod in (base,flow,net,tm,natural):
        path=Path(mod.__file__).resolve().relative_to(Path.cwd())
        files[path.as_posix()]=sha(path)
    save(out/"lock.json",dict(files=files,protocol=PROTOCOL,cfg=cfg,plan=plan,med12=ckhash,
        initial=natural.model_hash(m),reused=endpoints,formal=False))
    print("Verified",len(files),"hashes, 75 real batches, 12 paired, 36 reused images",sha(out/"lock.json"))


if __name__=="__main__":
    out,phase=base.setup()
    if phase=="prepare":
        prepare(out)
    elif phase in ("train","sample","assess","diagnosis"):
        importlib.import_module("cifar10_med_triplet_flow_"+phase).run(out)
    else:
        raise ValueError(phase)
