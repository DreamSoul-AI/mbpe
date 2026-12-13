"""Isolated no-trace request, partial-band visibility and independent RNG checks."""
import gc
import sys
import weakref
from time import perf_counter
import numpy as np
import torch
from cifar10_med_triplet import SOURCE, base, flow, net, guard, read, save, sha, triplet
from cifar10_med_triplet_net import make_triplet, trip_batch
from cifar10_med_triplet_budget import LOCK


def snapshot(proc):
    m=proc.memory_info()
    return dict(rss=m.rss,high_water=m.peak_wset,private=m.private)


def isolated(out):
    cfg=base.public(SOURCE)
    keys=cfg["roster"][:2]
    proc=net.psutil.Process()
    before=snapshot(proc)
    a=base.assets(SOURCE,"med",cfg)
    a.model=make_triplet(a.model).requires_grad_(False).eval()
    assert base.freeze_weights(a.model)==read(out/"initial.json")["trip"]
    del cfg
    gc.collect()
    ready=snapshot(proc)
    blocked=[]
    deny=False
    def audit(event,details):
        if deny and event=="open":
            blocked.append(str(details[0]))
            raise PermissionError("unexpected file open")
    sys.addaudithook(audit)
    watchdog=[]
    start=perf_counter()
    deny=True
    try:
        canvases=[base.draw.Canvas(a) for key in keys]
        prefixes=[[],[]]
        for k in range(16):
            guard()
            built=[base.make_state(c,p,key,k) for c,p,key in zip(canvases,prefixes,keys,strict=True)]
            inputs=[triplet(x) for x,_ in built]
            batch=trip_batch(inputs)
            flow.safety(1024,2,768)
            logit=flow.forward(a.model,*batch)
            scores=logit.view(2,3072,256)
            storage=net.StorageWeakRef(logit.untyped_storage())
            ref=weakref.ref(logit)
            matrix=scores.numpy()
            assert logit.data_ptr()==matrix.ctypes.data
            for j in range(2):
                for pos in range(0,3072,128):
                    assert np.isfinite(matrix[j,pos:pos+128]).all()
            active=snapshot(proc)
            for j in range(2):
                actions=base.choose(canvases[j],prefixes[j],built[j][1],keys[j],k,matrix[j])
                assert len(actions)==192
                del actions
            del logit,scores,matrix,inputs,built,batch
            assert ref() is None and storage.expired()
            watchdog.append(dict(k=k,L=1024,active=active,after=snapshot(proc),storage_expired=True))
        frames=[base.close(c,p,"med") for c,p in zip(canvases,prefixes,strict=True)]
        done=snapshot(proc)
    finally:
        deny=False
    elapsed=perf_counter()-start
    assert not blocked
    for j,(wire,rgb) in enumerate(frames):
        assert wire==(out/"draw"/f"{j}.trip.wire").read_bytes()
        assert rgb.tobytes()==(out/"draw"/f"{j}.trip.rgb").read_bytes()
    save(out/"isolated-trip.json",dict(arm="trip",b=0,keys=keys,baseline=before,ready=ready,end=done,
          watchdog=watchdog,high_increase=done["high_water"]-ready["high_water"],files_read=len(blocked),
          outputs_identical=True,python_open_hook=True,verified_after=True,seconds=elapsed,
          source=sha(SOURCE/"public.json")))
    print("B0 no-file, retired all 16 buffers",done,flush=True)
    return a


def test_clock(out,reader):
    cfg=base.public(SOURCE)
    key=cfg["roster"][0]
    observed=[]
    valid=[]
    with np.load(out/"draw"/"0.trip.npz") as z:
        ids=z["residual"]
        canvas=base.draw.Canvas(reader)
        prefix=[]
        for k in range(16):
            for after in (0,1,2,3,191,192):
                guard()
                while len(prefix)<192*k+after:
                    i=len(prefix)
                    canvas.place(int(ids[i]))
                    prefix.append((i,int(ids[i])))
                try:
                    state,_=base.make_state(canvas,prefix,key,k)
                    packed=triplet(state)
                except (ValueError,RuntimeError) as exc:
                    if after==0:
                        raise
                    observed.append(dict(k=k,offset=after,reason=str(exc)))
                else:
                    if after:
                        raise AssertionError("partially committed current band admitted")
                    assert all(np.array_equal(record,z[f"{k}_{name}"]) for name,record in packed.items())
                    valid.append(k)
    assert len(observed)==80 and valid==list(range(16))
    save(out/"partial_band.json",dict(accepted=valid,rejected=observed))


def delayed_effect(out,reader):
    # New first-lane outcomes in band 0 enter the state only at the next call.
    with np.load(out/"verified"/"changed_u.npz") as changes:
        altered=[]
        for j in range(2):
            with np.load(out/"draw"/f"{j}.trip.npz") as proof:
                altered.append(dict(x=changes[f"{j}_next_x"],pos=proof["1_pos"],
                                    k=proof["1_k"],mark=proof["1_mark"]))
    guard()
    batch=trip_batch(altered)
    flow.safety(1024,2,768)
    log=net.Ledger()
    log.track("weights",list(reader.model.parameters()))
    log.track("input",batch)
    with log:
        counter=flow.forward(reader.model,*batch)
    cost=flow.executed(log,2,1024,768,False)
    delta=[]
    next_logits=counter.view(2,3072,256)[:,192:384].numpy()
    for j in range(2):
        with np.load(out/"draw"/f"{j}.trip.npz") as proof:
            delta.append(next_logits[j].astype(np.float64)-proof["1_scores"])
    diff=np.stack(delta).reshape(2,64,3,256)
    net.archive(out/"delayed_scores.npz",dict(changed_logits=next_logits))
    save(out/"delayed_effect.json",dict(changed_positions_by_channel=(diff!=0).any(-1).sum((0,1)).tolist(),
         mean_abs_logits=np.abs(diff).mean((0,1,3)).tolist(),counterfactual_B2=cost["work"],
         diagnostic_only=True,samples_drawn=0))


@torch.no_grad()
def run(out):
    assert sha(out.parent/"supplement.md")==LOCK
    reader=isolated(out)
    test_clock(out,reader)
    delayed_effect(out,reader)
    print("16 boundaries, 80 rejected aliases, 1 diagnostic call at step 2")
