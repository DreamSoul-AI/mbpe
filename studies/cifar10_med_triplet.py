"""Frozen 1x1 MED control. No optimizer, no datasets beyond the bound development streams."""
from io import BytesIO
from pathlib import Path
import importlib
import psutil

if __name__ == '__main__':
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)

import numpy as np
import cifar10_med_domino_draw as base
from cifar10_med_domino_draw import (read, save, sha, rows, write_rows, net, flow,
                                      med, pack, prior, guard)

SOURCE = Path("tmp/2026-12-13-cifar-med-domino-draw/run-r01")
PROTOCOL = "70c4844c4409e32a1d308dda7485120ae95cb6e4d6586a57e754744b98ef9153"
ARMS = ("med", "med_hv", "trip")


def triplet(x):
    k = int(x["k"])
    if not 0 <= k < 16 or not np.array_equal(x["pos"], np.arange(3072)):
        raise ValueError("physical slot order")
    if x["x"].shape != (3072,) or x["x"].dtype.kind != "u" or x["x"].max() > 255:
        raise ValueError("incomplete byte canvas")
    expected = np.repeat(np.where(np.arange(16) < k, 0, np.where(np.arange(16)==k, 1, 2)), 192)
    if not np.array_equal(x["mark"], expected):
        raise ValueError("misaligned clock")
    return dict(x=x["x"].reshape(1024, 3), pos=x["pos"][::3].copy(),
                mark=x["mark"][::3].copy(), k=x["k"])


def old_index():
    f = SOURCE.parent/"manifest.json"
    assert sha(f) == "e5eb68dad298c113a287cda21f101e8fd4c442dac06e71a6c58b0b765a2c450e"
    return read(f)["artifacts"]


def old(path, idx):
    assert sha(path) == idx[path.relative_to(SOURCE.parent).as_posix()]
    return path


def ingredients(out, cfg):
    root = base.OLD
    f = root.parent/"manifest.json"
    assert sha(f) == "5fc817b391c1389f94718d7bcc932409ba0f3aa03f21f4f1a45e5148bd4a1e84"
    idx = read(f)["sha256"]
    refs = read(base.HISTORY/"lock.json")["identities"]
    assert len(set(refs)) == len(refs) == 100
    side = (SOURCE/"med.dict").read_bytes()
    books = {"med_hv": prior.dictionary(side, cfg["blocked"])}
    meta, data = [], {}
    for i, digest in enumerate(refs):
        guard()
        for arm in ARMS:
            orig = "med" if arm=="trip" else arm
            file = root/"wire"/f"{i}.{orig}"
            assert sha(file) == idx[file.as_posix()]
            frame = file.read_bytes()
            name,rgb,ids,anchors,coded = prior.decode(frame,books,cfg["blocked"])
            assert name == orig and net.digest(rgb) == digest
            assert np.array_equal(coded,med.residual(rgb,"med"))
            if arm=="trip":
                flat = np.asarray(pack.scan(coded), np.uint8).reshape(-1)
                lanes = flat.reshape(1024,3)
                frame2 = prior.encode("med",lanes.ravel())
                assert frame2 == frame and np.array_equal(lanes.ravel(),ids)
                file = out/"wire"/f"{i}.trip"
                base.write(file,frame2)
                frame = file.read_bytes()
            extra = side if arm=="med_hv" else b""
            assert list(base.read_archive(BytesIO(extra+frame)))==[rgb.tobytes()]
            meta.append(dict(i=i,role="fit" if i<80 else "dev",arm=arm,rgb=digest,
                             file=file.as_posix(),frame=sha(file),bytes=len(frame),side=len(extra),
                             symbols=len(ids),positions=1024 if arm=="trip" else len(ids)))
            data[i,arm]=ids
    write_rows(out/"frames.csv",meta)
    return data


def intervention(reader, ids, k, seed):
    z, past, state, lookup = base.design_input(reader,ids,k,seed)
    n = len(past)
    alt = list(ids[:n])+[(33+17*i)%256 for i in range(3072-z.written)]
    for variant in (ids[:n],alt):
        z2,p2,x2,q2 = base.design_input(reader,variant,k,seed)
        assert past==p2 and lookup==q2
        assert all(np.array_equal(x2[t],state[t]) for t in state)
        if reader.v==256:
            grouped = triplet(x2)
            assert all(np.array_equal(grouped[t],v) for t,v in triplet(state).items())
    other = base.training_labels(z2,n,alt,k,q2)
    y = base.training_labels(z,n,ids,k,lookup)
    assert not np.array_equal(y,other) and np.all(state["mark"][y[:,0]]==1)
    return state,y,n,len(other)


def prepare(out):
    idx = old_index()
    cfg = base.public(SOURCE)
    assert cfg['seed']==291203 and len(cfg["roster"])==12
    inputs=read(old(SOURCE/"binding.json",idx))["inputs"]
    for key,val in inputs.items():
        assert sha(Path(key))==val, key
    h = base.HISTORY
    assert sha(h/"shape.csv") == read(h/"lock.json")["states"]
    pattern = [row for row in rows(h/"shape.csv") if row["arm"]=="raw"]
    assert len(pattern)==50
    save(out/"inputs.json", dict(config=cfg,bindings=inputs,protocol=PROTOCOL,
         manifests=[sha(base.OLD.parent/"manifest.json"),sha(SOURCE.parent/"manifest.json")],
         versions=[cfg["python"],np.__version__,net.torch.__version__]))
    (out/"wire").mkdir()
    data = ingredients(out,cfg)
    print("All 300 source frames closed", flush=True)
    (out/"states").mkdir()
    readers = {arm:base.assets(SOURCE,arm,cfg) for arm in base.ARMS}
    plans = []
    rngs = [flow.batches(291203,80),flow.batches(291203,20)]
    for step,row in enumerate(pattern):
        guard()
        pair = [int(row[u]) for u in ("i","j")]
        dev = int(step>=40)
        assert [x+dev*80 for x in next(rngs[dev])]==pair and int(row["step"])==step
        rng = np.random.default_rng([291203,131226,step])
        ks,seeds = rng.integers(16,size=2).tolist(), rng.integers(2**31,size=2).tolist()
        assert ks==[int(row[t]) for t in ("k0","k1")]
        saved={a:{} for a in ARMS}
        for j,(i,k,seed) in enumerate(zip(pair,ks,seeds,strict=True)):
            for arm in ARMS:
                if arm=="trip":
                    state,y,n,on = literal
                    state=triplet(state)
                    assert y.shape==(192,3) and n==192*k
                    assert np.array_equal(y[:,0],np.arange(n,n+192))
                    assert np.array_equal(y[:,1],data[i,arm][n:n+192])
                else:
                    state,y,n,on=intervention(readers[arm],data[i,arm],k,seed)
                    if arm=="med":
                        literal=(state,y,n,on)
                saved[arm].update({str(j)+t:v for t,v in dict(**state,targets=y).items()})
                plans.append(dict(arm=arm,role=row["role"],step=step,j=j,i=i,k=k,seed=seed,
                                  known_bytes_or_words=n,positions=len(state["x"]),
                                  active_queries=int((state["mark"]==1).sum()),labels=len(y),
                                  alternative_labels=on,same_public_input=True))
        for arm, arrays in saved.items():
            if not dev and arm in base.ARMS:
                with np.load(old(SOURCE/"plan"/f"{step:02d}.{arm}.npz",idx)) as ref:
                    assert set(arrays)==set(ref.files)
                    assert all(np.array_equal(v,ref[t]) for t,v in arrays.items())
            net.archive(out/"states"/f"{step}.{arm}.npz",arrays)
    write_rows(out/"plans.csv",plans)
    save(out/"states.json",{p.name:sha(p) for p in (out/"states").glob("*.npz")})
    print("Paired original schedule, verified fit and counterfactual suffixes",len(plans))


if __name__=="__main__":
    out,stage=base.setup()
    guard()
    assert sha(out.parent/"protocol.md")==PROTOCOL and net.torch.get_num_threads()==1
    if stage=="prepare":
        prepare(out)
    elif stage in {"net","draw","check","budget","report","stress","visibility"}:
        importlib.import_module("cifar10_med_triplet_"+stage).run(out)
    else:
        raise ValueError(stage)
