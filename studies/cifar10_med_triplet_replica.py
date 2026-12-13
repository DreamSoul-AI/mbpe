"""CPU replication: vary only model initialization. Reuse archived byte clocks verbatim."""
from pathlib import Path
import gc
import os
import sys
import encodings.cp437
from time import perf_counter as clock
import psutil

if __name__ == "__main__":
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)

import numpy as np
import torch
from PIL import Image
import cifar10_tile_init as seed_rule
import cifar10_med_triplet_flow as old
import cifar10_med_triplet_draw as td
from cifar10_med_triplet_flow import (
    T, N, P, CELLS, base, natural, tm, net, flow, guard, sha, save, read, write_rows, samples, triplet)
from cifar10_med_triplet_flow_train import update
from cifar10_med_triplet_flow_assess import verify_stream

PREV = Path("tmp/2026-12-13-cifar-med-triplet-flow/run-r01")
RAW = Path("tmp/2026-12-13-cifar-tile-init/run-r01/init-raw.pt")
INIT, DATA = 291204, 291203
PROTOCOL = "1f22f6c5b16fc8de5f03524eae440f72a66aebe72406e537995e87e90568941d"
SPEC = {"med": (12, 3072, 256), "trip": (75, 1024, 768)}


def models(seed):
    med = seed_rule.initialized("raw", seed)
    tri = net.Denoiser(768)
    torch.manual_seed(seed)
    for layer in tri.children():
        layer.reset_parameters()
    tri.embedding = tm.SeparateLanes(med.embedding.weight)
    with torch.no_grad():
        tri.head.weight[:256].copy_(med.head.weight)
        tri.head.bias[:256].copy_(med.head.bias)
    for name, w in med.named_parameters():
        if not name.startswith(("embedding.", "head.")):
            assert torch.equal(w, tri.state_dict()[name])
    assert torch.equal(torch.cat([lane.weight for lane in tri.embedding.lanes],1), med.embedding.weight)
    return {"med": med, "trip": tri}


def check_environment(out):
    natural.check_saved(out.parent/"protocol.md", PROTOCOL)
    guard()
    assert __debug__ and torch.get_num_threads()==1 and not torch.cuda.is_initialized()
    print("CUDA visibility",repr(os.environ["CUDA_VISIBLE_DEVICES"]),"offline",os.environ["HF_HUB_OFFLINE"])
    assert os.environ["CUDA_VISIBLE_DEVICES"] in ("-1","") and os.environ["HF_HUB_OFFLINE"]=="1"
    for _, length, width in SPEC.values():
        flow.safety(length,2,width)


def prepare(out):
    check_environment(out)
    natural.check_saved(PREV.parent/"manifest.json","09660702e68e08c67ac4732fed6ca95a8f92bbf2b20d0671c631400b20b61159")
    natural.check_saved(PREV/"lock.json","30095182dbc92d795c9f9185d92b6a78b6ad468b3f17a9de2bdbbd3345734bf4")
    natural.check_saved(RAW,"69cec2708e393019b4aa5db423ab4099fc6693012981612cf224c153aa3487bb")
    cfg, prev = old.locked(PREV)
    assert cfg["seed"]==DATA and cfg["nfe"]==16 and cfg["band"]==192
    assert (seed_rule.INIT,seed_rule.DATA)==(INIT,DATA)
    a, original = old.initial(cfg)
    control = models(DATA)
    second = models(INIT)
    raw = torch.load(RAW, weights_only=True, map_location="cpu")
    assert raw["seed"]==INIT and raw["updates"]==0
    for name,p in second["med"].state_dict().items():
        assert torch.equal(raw["model"][name],p)
    files = {}
    for f in [RAW, PREV/"lock.json", PREV/"features.npz", PREV/"score.json", N/"lock.json",
              P/"med.prior", T/"frames.csv", T/"plans.csv", Path(seed_rule.__file__),
              Path(old.__file__), Path(td.__file__), Path(__file__),
              Path("studies/cifar10_med_triplet_flow_train.py"),Path("studies/cifar10_med_triplet_flow_assess.py")]:
        files[f.as_posix()] = sha(f)
    hashes = {}
    for arm,m in second.items():
        first = a.model if arm=="med" else original
        assert base.freeze_weights(control[arm])==base.freeze_weights(first)==cfg["init"][arm]
        for key in ("qkv","project","expand","contract","head"):
            assert not torch.equal(getattr(m,key).weight,getattr(first,key).weight)
        hashes[arm] = base.freeze_weights(m)
        f = out/f"{arm}-0.pt"
        with f.open("xb") as fp:
            torch.save(dict(seed=INIT,model=m.state_dict(),updates=0,digest=natural.model_hash(m)),fp)
        files[f.as_posix()] = sha(f)
    roles = read(N/"lock.json")["roles"]
    frames = [r for r in old.rows(T/"frames.csv") if r["arm"]=="trip"]
    assert len(roles)==len(set(roles))==len(frames)==100
    ids = []
    for i,r in enumerate(frames):
        f = T/"wire"/f"{i}.trip"
        assert sha(f)==r["frame"]==prev["files"][f.as_posix()]
        assert r["role"]==("fit" if i<80 else "dev") and r["rgb"]==roles[i]
        with f.open("rb") as handle:
            decoded = list(base.read_archive(handle))
        assert len(decoded)==1 and base.digest(decoded[0])==r["rgb"]
        ids.append(np.frombuffer(f.read_bytes(),"u1",offset=14))
        files[f.as_posix()] = sha(f)
    assert np.array_equal(np.bincount(np.concatenate(ids[:80]),minlength=256)+1,
                          np.fromfile(P/"med.prior","<u4"))
    batches = flow.batches(DATA,80)
    cases = []
    plan = []
    for i,q in enumerate(prev["plan"]):
        guard()
        rng = np.random.default_rng([DATA,131226,i])
        assert q["step"]==i and q["pair"]==next(batches) and max(q["pair"])<80
        assert q["bands"]==rng.integers(16,size=2).tolist() and q["seeds"]==rng.integers(2**31,size=2).tolist()
        paths = {"trip":q["path"]}
        if i<12:
            paths["med"]=(T/"states"/f"{i}.med.npz").as_posix()
        data={}
        for arm,path in paths.items():
            files[path]=sha(Path(path))
            assert files[path]==prev["files"][path]
            data[arm]=samples(Path(path))
        for j,(idx,k,s) in enumerate(zip(q["pair"],q["bands"],q["seeds"],strict=True)):
            src=ids[idx]
            offset=k*192
            z,p,inp,lookup=base.design_input(a,src[:offset],k,s)
            changed=src.copy()
            changed[offset:]^=255
            _,p2,inp2,lk2=base.design_input(a,changed,k,s)
            assert p==p2 and lookup==lk2 and all(np.array_equal(inp[key],inp2[key]) for key in inp)
            targets=base.training_labels(z,len(p),src,k,lookup)
            assert np.array_equal(targets[:,0],np.arange(offset,offset+192))
            for arm,batch in data.items():
                want=inp if arm=="med" else triplet(inp)
                assert all(np.array_equal(v,batch[j][key]) for key,v in want.items())
                assert np.array_equal(targets,batch[j]["targets"])
            cases.append(dict(step=i+1,j=j,i=idx,rgb=roles[idx],band=k,noise=s,start=offset,
                              targets=net.digest(targets),state=net.digest(inp["x"]),changed=3072-offset,
                              altered_input=0,shared=i<12))
        plan.append(dict(**q,paths=paths))
    assert len(plan)==75
    write_rows(out/"visibility.csv",cases)
    cfg.update(seed=INIT,init=hashes,shared=flow.shared(second["med"]),data_seed=DATA)
    lock=dict(cfg=cfg,files=files,plan=plan,roles=roles,protocol=PROTOCOL,formal=False,
              initial={arm:natural.model_hash(m) for arm,m in second.items()})
    save(out/"lock.json",lock)
    print("Eligible", INIT,lock["initial"],len(roles),len(cases),sha(out/"lock.json"))


def locked(out):
    check_environment(out)
    lock=read(out/"lock.json")
    assert lock["protocol"]==PROTOCOL
    for path,digest in lock["files"].items():
        natural.check_saved(Path(path),digest)
    return lock["cfg"],lock


if __name__=="__main__":
    folder, phase = base.setup()
    if phase=="prepare":
        prepare(folder)
    else:
        import cifar10_med_triplet_followup as job
        job.dispatch(folder,phase)
