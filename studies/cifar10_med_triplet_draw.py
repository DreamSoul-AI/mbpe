"""Separate, answer-free, zero-update 16-call rollout. Read sources only after the run elsewhere."""
from time import perf_counter as clock
import sys
from pathlib import Path

import numpy as np
import torch
from cifar10_med_triplet import (base,flow,net,guard,read,sha,save,write_rows,
                                 SOURCE,triplet,old,old_index)
from cifar10_med_triplet_net import make_triplet,trip_batch


@torch.no_grad()
def pair(keys,reader,model,b):
    for key in keys:
        base.valid_key(key)
    assert len(keys)==2
    proof=[{},{}]
    steps,calls=[],[]
    canvases=[base.draw.Canvas(reader) for _ in keys]
    prefixes=[[],[]]
    for k in range(16):
        guard()
        start=clock()
        built=[base.make_state(c,p,key,k) for c,p,key in zip(canvases,prefixes,keys,strict=True)]
        states=[triplet(state) for state,_ in built]
        batch=trip_batch(states)
        tick=clock()
        flow.safety(1024,2,768)
        log=net.Ledger()
        log.track("weights",list(model.parameters()))
        log.track("input",batch)
        begin=clock()
        with log:
            logits=flow.forward(model,*batch)
            scores=logits.view(2,3072,256)
        end=clock()
        assert logits.shape==(2,1024,768) and scores.data_ptr()==logits.data_ptr()
        full=scores.numpy()
        for j in range(2):
            for r in range(0,3072,128):
                if not np.isfinite(full[j,r:r+128]).all():
                    raise ValueError("invalid full projection")
        check=clock()
        decisions=[base.choose(canvases[j],prefixes[j],built[j][1],keys[j],k,full[j])
                   for j in range(2)]
        finish=clock()
        rec=flow.executed(log,2,1024,768,False)
        rec.update(k=k,L=1024,first=1024,second=1024,pad=0,events=log.history,
                   logits=net.digest(full),state_s=tick-start,net_s=end-begin,scan_s=check-end,
                   place_s=finish-check,route_s=tick-start+finish-begin)
        calls.append(rec)
        for j,key in enumerate(keys):
            z=canvases[j]
            actions=np.asarray(decisions[j],np.float64)
            q=np.arange(k*192,(k+1)*192)
            assert actions.shape==(192,9) and np.array_equal(actions[:,0],q)
            assert np.array_equal(actions[:,1],q) and (actions[:,2]==1).all()
            assert len(built[j][1])==192 and z.cursor==z.written==192*(k+1)
            assert len(prefixes[j])==z.written and (z.written==3072)==(k==15)
            for name,val in states[j].items():
                proof[j][f"{k}_{name}"]=val
            proof[j][f"{k}_chosen"]=actions
            proof[j][f"{k}_scores"]=full[j,q].copy()
            proof[j][f"{k}_occupied"]=(np.arange(3072)<z.cursor).astype("u1")
            n0,n1,n2=map(int,np.bincount(states[j]["mark"],minlength=3))
            assert (n0,n1,n2)==(k*64,64,(15-k)*64)
            steps.append(dict(arm="trip",b=b,i=b*2+j,k=k,key=key["identity"],active=1024,
                    paid=1024,pad=0,columns=768,projected=1024*768,known=n0,query=n1,
                    unused=0,future=n2,taken=192,literals=192,h=0,v=0,legal=192*256,removed=0,
                    noise_u=3072,noise_used=3072-3*n0,draw_u=192,draw_unused=0,
                    committed=len(prefixes[j]),written=z.written,cursor=z.cursor,advanced=0,
                    done=int(z.cursor==3072)))
        del logits,scores,full,batch,log,built,states,decisions
    tick=clock()
    frames=[base.close(c,p,"med") for c,p in zip(canvases,prefixes,strict=True)]
    decode_s=clock()-tick
    results=[]
    for j,(wire,rgb) in enumerate(frames):
        proof[j]["residual"]=np.frombuffer(bytes(canvases[j].scan),dtype=np.uint8)
        results.append(dict(i=b*2+j,arm="trip",identity=keys[j]["identity"],
                            first_stop=len(prefixes[j]),written=canvases[j].written,
                            frame_bytes=len(wire),rgb=net.digest(rgb),wire=base.digest(wire)))
    return (dict(arm="trip",b=b,keys=keys,results=results,steps=steps,calls=calls,nfe=len(calls),
                 route_s=sum(r["route_s"] for r in calls)+decode_s,decode_s=decode_s),frames,proof)


def run(out):
    idx=old_index()
    old(SOURCE/"public.json",idx)
    cfg=base.public(SOURCE)
    reader=base.assets(SOURCE,"med",cfg)
    model=make_triplet(reader.model).requires_grad_(False).eval()
    assert base.freeze_weights(model)==read(out/"initial.json")["trip"]
    roster=cfg["roster"]
    assert len(roster)==12 and len(set(key["identity"] for key in roster))==12
    folder=out/"draw"
    folder.mkdir()
    # Deny any project input file opening during the actual requests.
    monitored=[False]
    attempted=[]
    def watch(event,args):
        if monitored[0] and event=="open" and isinstance(args[0],(str,bytes)):
            path=Path(str(args[0]))
            if (not path.is_absolute()) or path.is_relative_to(Path.cwd()):
                attempted.append(str(path))
                raise RuntimeError("Unexpected project input in rollout")
    sys.addaudithook(watch)
    steps,images=[],[]
    for b in range(6):
        start=clock()
        monitored[0]=True
        try:
            batch,frames,proof=pair(roster[2*b:2*b+2],reader,model,b)
        finally:
            monitored[0]=False
        tick=clock()
        for j,(wire,rgb) in enumerate(frames):
            base.output_files(folder,out,2*b+j,"trip",wire,rgb,proof[j])
        batch.update(save_verify_s=clock()-tick,audit_inclusive_s=tick-start,tracked=True)
        steps.extend(batch["steps"])
        images.extend(batch["results"])
        save(folder/f"{b}.trip.json",batch)
        print("pair",b,"closed",len(images),"of",len(roster),flush=True)
        del batch,frames,proof
    assert not attempted
    write_rows(out/"trip_steps.csv",steps)
    write_rows(out/"trip_images.csv",images)
    save(out/"requests.json",dict(formal=False,weights=sha(out/"weights.npz"),public=sha(SOURCE/"public.json"),
          noise_prior=sha(SOURCE/"med.prior"),n=12,project_opens_inside_requests=attempted,
          files={f.name:sha(f) for f in folder.iterdir()}))
