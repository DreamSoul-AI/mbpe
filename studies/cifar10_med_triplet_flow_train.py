"""Single authorized 75-update path. Observation data are detached after the operator ledger."""
from pathlib import Path
from time import perf_counter
import numpy as np
import torch
from torch.nn import functional as F
from cifar10_med_triplet_flow import (T, flow, tm, net, natural, guard, locked, initial, samples,
                                     read, sha, save, write_rows)


def update(m, opt, states, first):
    batch=tm.trip_batch(states)
    flow.safety(1024,2,768)
    opt.zero_grad(set_to_none=True)
    y=np.concatenate([np.column_stack((np.full(len(s["targets"]),j),s["targets"]))
                      for j,s in enumerate(states)])
    which,slot,target,mask=torch.as_tensor(y,dtype=torch.long).T
    valid=torch.zeros((8,256),dtype=torch.bool)
    valid[1]=True
    assert y.shape==(384,4) and (mask==1).all() and valid[mask,target].all()
    assert (batch[3][which,slot//3]==1).all() and int((batch[3]==1).sum())==128
    assert len(set(map(tuple,y[:,:2])))==384
    log=net.Ledger()
    log.track("weights",list(m.parameters()))
    log.track("AdamW",[v for entry in opt.state.values() for v in entry.values()])
    log.track("batch",(*batch,which,slot,target,mask,valid))
    start=perf_counter()
    with log:
        logits=flow.forward(m,*batch)
        scores=logits.view(2,3072,256)
        selected=scores[which,slot].masked_fill(~valid[mask],-torch.inf)
        loss=F.cross_entropy(selected,target,reduction="sum")/len(target)
        log.phase="backward"
        loss.backward()
    assert logits.shape==(2,1024,768) and torch.isfinite(logits).all() and torch.isfinite(loss)
    assert all(p.grad is not None and p.grad.isfinite().all() for p in m.parameters())
    assert all(not emb.weight.grad[256].count_nonzero() for emb in m.embedding.lanes)
    elapsed=perf_counter()-start
    item=flow.executed(log,2,1024,768,True)
    selected_np=selected.detach().numpy()
    if first:
        assert net.digest(logits.detach().numpy())==read(T/"ops/0.trip.json")["logits"]
        with np.load(T/"first_grad.npz") as z:
            for k,value in [("selected",selected_np),("labels",y),("loss",loss.detach().numpy())]:
                np.testing.assert_array_equal(value,z[k])
            for name,p in m.named_parameters():
                np.testing.assert_array_equal(p.grad.numpy(),z[name])
    tick=perf_counter()
    opt.step()
    optimizer_s=perf_counter()-tick
    item.update(arm="trip",logits=net.digest(logits.detach().numpy()),loss=loss.item(),targets=384,
                queries=128,unused_positions=1920,pad=0,active=2048,projected=2048*768,
                ce_entries=384*256,seconds=elapsed+optimizer_s,optimizer_s=optimizer_s)
    snapshot=dict(coords=y,scores=selected_np)
    for name,p in m.named_parameters():
        state=opt.state[p]
        for key,t in [(name,p),("grad."+name,p.grad),("m."+name,state["exp_avg"]),("v."+name,state["exp_avg_sq"])]:
            assert t.dtype==torch.float32 and t.isfinite().all()
            snapshot[key]=t.detach().numpy()
    return item,snapshot


def run(out):
    cfg,lock=locked(out)
    dest=out/"train"
    dest.mkdir()
    _,m=initial(cfg)
    m.requires_grad_(True).train()
    opt=torch.optim.AdamW(m.parameters(),lr=.001)
    budget=flow.CompleteBudget(2**36)
    trace,checkpoints=[],[]
    prev=lock["initial"]
    start=perf_counter()
    rng=torch.get_rng_state()
    for step,plan in enumerate(lock["plan"]):
        guard()
        assert step==budget.steps==plan["step"] and budget.fits_closer(915406848)
        state=Path(plan["path"])
        assert sha(state)==plan["hash"] and natural.model_hash(m)==prev
        item,record=update(m,opt,samples(state),step==0)
        assert item["work"]==915406848 and len(item["matrices"])==21
        assert torch.equal(torch.get_rng_state(),rng)
        assert {int(v["step"]) for v in opt.state.values()}=={step+1}
        budget.commit(item["work"])
        capture=dest/f"{step:02d}.trip.npz"
        net.archive(capture,record)
        after=natural.model_hash(m)
        assert after!=prev
        item.update(pair=plan["pair"],k=plan["bands"],seeds=plan["seeds"],update=step+1,adam_step=step+1,
                    state=plan["path"],proof=plan["hash"],capture=capture.name,capture_hash=sha(capture),
                    before=prev,after=after,accumulated=budget.total)
        trace.append(item)
        prev=after
        if budget.steps in (12,75):
            checkpoints.append(natural.dump_checkpoint(out,"trip",m,opt,budget,cfg))
        print("updated",budget.steps,plan["pair"],item["loss"],budget.total,after[:12],flush=True)
    budget.check()
    assert not budget.fits_closer(915406848)
    assert [x["work"] for x in checkpoints]==[10984882176,68655513600]
    assert abs(budget.total-71005372416)<.05*(2**36)
    rec=dict(trace=trace,checkpoints=checkpoints,steps=75,work=budget.total,
             seconds=perf_counter()-start,min_free=min(r["free"] for r in trace),
             peak=max(r["peak"] for r in trace),max_rss=max(r["rss"] for r in trace))
    write_rows(out/"train.csv",[{k:v for k,v in d.items() if k not in ("peaks","matrices")} for d in trace])
    save(out/"training.json",dict(arms={"trip":rec},lock=sha(out/"lock.json"),seed=291203,formal=False,
                                  optimizer=opt.defaults,trace=sha(out/"train.csv")))
