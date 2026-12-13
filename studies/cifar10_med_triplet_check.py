"""Mechanism checks. These extra validation passes do not enter the deployment ledger."""
from copy import deepcopy
from io import BytesIO

import numpy as np
import torch
from torch.nn import functional as F
from PIL import Image

from cifar10_med_triplet import (base, net, flow, SOURCE, guard, read, save, sha, old_index, old,
                                 write_rows, triplet, ARMS)
from cifar10_med_triplet_net import load_examples, make_triplet, trip_batch


def split_loss(out,reader):
    # A physical alternative implementation: three sliced linear operators.
    # It never uses a 768-way softmax. Normalize the 384 selected rows together.
    saved=np.load(out/"first_grad.npz",allow_pickle=False)
    examples=load_examples(out,0,"trip",read(out/"states.json"))
    model=make_triplet(reader.model).train()
    assert base.freeze_weights(model)==read(out/"initial.json")["trip"]
    batch=trip_batch(examples)
    model.head,head=torch.nn.Identity(),model.head
    h=flow.forward(model,*batch)
    idx=batch[3]==1
    assert idx.sum()==128
    target=np.stack([x["targets"][:,1].reshape(64,3) for x in examples])
    labels=torch.tensor(target.reshape(-1,3),dtype=torch.long)
    assert np.array_equal(labels.flatten().numpy(),saved["labels"][:,2])
    shifts=[]
    terms=[]
    per_lane=[]
    hidden=[]
    for channel in range(3):
        sl=slice(channel*256,(channel+1)*256)
        z=F.linear(h,head.weight[sl],head.bias[sl])[idx]
        hidden.append(z)
        shifts.append((z.detach().numpy()-saved["selected"].reshape(128,3,256)[:,channel]))
        term=F.cross_entropy(z,labels[:,channel],reduction="sum")
        terms.append(term)
        per_lane.append(term.item()/128)
    value=sum(terms)/384
    value.backward()
    model.head=head
    grads={}
    for name,p in model.named_parameters():
        grads[name]=float(np.abs(p.grad.numpy()-saved[name]).max())
    # A deliberate wrong normalization assigns only about 1/3 of a distribution to a lane.
    x=torch.stack(hidden,dim=1).detach().double()
    q=x.softmax(-1)
    wrong=x.flatten(1).softmax(1).view_as(q).sum(2)
    assert (q.sum(-1)-1).abs().max().item()<1e-12 and wrong.max().item()<.99
    record=dict(samples=128,per_lane=per_lane,denominator=384,
                loss=float(value.detach()),fused_loss=float(saved["loss"]),
                max_abs_logits=float(np.abs(np.stack(shifts)).max()),max_abs_grads=grads,
                lane_sums=[float(q.sum(-1).min()),float(q.sum(-1).max())],
                wrong_768_lane_mass=[float(wrong.min()),float(wrong.max())])
    save(out/"verified"/"factorization.json",record)
    saved.close()
    assert record["max_abs_logits"]<1e-5 and abs(record["loss"]-record["fused_loss"])<1e-5
    assert max(grads.values())<1e-5


def perturb(out,reader,cfg):
    # Replace the first uniform in each triple with the midpoint in a different CDF slab.
    # Other uniforms and the actual state producing this first band are frozen.
    changes=[]
    stash={}
    for i in range(2):
        key=cfg["roster"][i]
        with np.load(out/"draw"/f"{i}.trip.npz") as ref:
            scores=ref["0_scores"].astype(np.float64)
            acts=ref["0_chosen"]
            u=np.random.default_rng([key["constraint_seed"],0,0,1]).random(192)
            assert np.array_equal(u,acts[:,4])
            v=u.copy()
            after=[]
            intervals=[]
            for j,row in enumerate(scores):
                if j%3==0:
                    desired=(int(acts[j,3])+127)%256
                    cdf=np.exp(row-row.max()).cumsum()
                    v[j]=((cdf[desired-1] if desired else 0)+cdf[desired])/(2*cdf[-1])
                tok,lo,hi,*_=base.draw.draw(row,reader.support[1],v[j])
                after.append(tok)
                intervals.append([v[j],lo,hi])
            before=acts[:,3].astype("u1")
            after=np.asarray(after,dtype="u1")
            assert np.array_equal(before!=after,np.arange(192)%3==0)
            z=base.draw.Canvas(reader)
            prefix=[]
            for j,y in enumerate(after):
                z.place(int(y))
                prefix.append((j,int(y)))
            new=triplet(base.make_state(z,prefix,key,1)[0])
            assert np.array_equal(new["x"].ravel()[:192],after)
            assert np.array_equal(new["x"].ravel()[192:],ref["1_x"].ravel()[192:])
            assert np.array_equal(new["mark"],ref["1_mark"]) and np.array_equal(new["pos"],ref["1_pos"])
            affected=(new["x"]!=ref["1_x"]).sum(0)
            assert affected.tolist()==[64,0,0]
            changes.append(dict(i=i,changed_quantiles=int((u!=v).sum()),changed_next_input=affected.tolist(),
                                unchanged_draws=int((after==before).sum()),same_future=2880))
            for name,data in dict(before=before,after=after,interventions=np.array(intervals),
                                    original=u,next_x=new["x"]).items():
                stash[f"{i}_{name}"]=data
    net.archive(out/"verified"/"changed_u.npz",stash)
    save(out/"verified"/"changed_u.json",changes)


def reject_and_clock(out,reader,cfg):
    cases={}
    def reject(name,fn):
        try:
            fn()
        except ValueError as error:
            cases[name]=str(error)
        else:
            raise AssertionError("accepted invalid case "+name)
    z=base.draw.Canvas(reader)
    key=cfg["roster"][0]
    raw,_=base.make_state(z,[],key,0)
    reject("hidden_instruction",lambda:base.make_state(z,[],dict(key,target=123),0))
    reject("early_stop",z.stop)
    reject("eos",lambda:z.place(256))
    reject("negative",lambda:z.place(-1))
    reject("clock_ahead",lambda:base.make_state(z,[],key,1))
    reject("clock_overrun",lambda:base.make_state(z,[],key,16))
    reject("short_lane",lambda:triplet(dict(raw,x=raw["x"][:-1])))
    bad=deepcopy(raw)
    bad["x"][0]=256
    reject("pad",lambda:triplet(bad))
    bad=deepcopy(raw)
    bad["mark"][1]=2
    reject("split_lane",lambda:triplet(bad))
    bad=deepcopy(raw)
    bad["pos"][3:6]=bad["pos"][0:3]
    reject("duplicate_position",lambda:triplet(bad))
    reject("wrong_order",lambda:triplet(dict(raw,pos=raw["pos"].reshape(-1,3)[:,::-1].flatten())))
    q=triplet(raw)
    bad=deepcopy(q)
    bad["mark"][-1]=1
    reject("unopened_row",lambda:trip_batch([bad,q]))
    reject("truncated",lambda:base.prior.decode((out/"wire"/"0.trip").read_bytes()[:-1],{},[]))
    wrong=bytearray((out/"wire"/"0.trip").read_bytes())
    wrong[9]=11
    reject("false_code_width",lambda:base.prior.decode(bytes(wrong),{},[]))
    reject("zero_support",lambda:base.draw.draw(np.zeros(256),np.array([],int),0.5))
    reject("nan",lambda:base.draw.draw(np.full(256,np.nan),np.arange(256),0.5))
    for j in range(3072):
        z.place(j%256)
    assert z.stop().shape==(32,32,3)
    reject("overfill",lambda:z.place(0))
    save(out/"verified"/"refusals.json",cases)


def geometry(out,reader):
    # Exhaust every physical byte including block turns, and every clock boundary.
    slots=np.arange(3072)
    p,c=divmod(slots,3)
    block,inside=divmod(p,4)
    yy=(block//16)*2+inside//2
    xx=(block%16)*2+inside%2
    assert len(set(zip(yy,xx,c)))==3072
    assert np.array_equal(yy//2,slots//192)
    raw=np.arange(3072,dtype="u2")
    # Carry high and low bytes of the physical address through the actual 8-bit rearrangement.
    planes=[base.pack.unscan((raw>>q).astype("u1"),32,32) for q in (0,8)]
    ids=planes[0].astype("u2")+256*planes[1].astype("u2")
    assert np.array_equal(ids[yy,xx,c],slots)
    net.archive(out/"verified"/"coordinates.npz",dict(y=yy,x=xx,c=c,slot=slots,band=slots//192,inverse=ids))
    # A single symbol changes exactly one 8-D embedding slice before attention.
    m=make_triplet(reader.model).eval()
    with torch.no_grad():
        n=torch.arange(256)[:,None].repeat(1,3)
        source=m.embedding(n.unsqueeze(0))[0]
        assert torch.equal(source,reader.model.embedding(n[:,0]))
        changes=[]
        for lane in range(3):
            alt=n.clone()
            alt[:,lane]=(alt[:,lane]+1)%256
            delta=(m.embedding(alt.unsqueeze(0))[0]-source).view(256,3,8).abs().sum(2)
            flags=torch.count_nonzero(delta,dim=0).tolist()
            assert flags==[256*int(lane==s) for s in range(3)]
            changes.append(flags)
        x=torch.tensor([[2,1,0],[17,18,19],[255,0,1]])
        y=m.embedding(x.unsqueeze(0)).view(-1,3,8)
        flipped=m.embedding(x[:,[1,0,2]].unsqueeze(0)).view(-1,3,8)
        assert torch.equal(y[:,2],flipped[:,2]) and (y[:,:2]!=flipped[:,:2]).any()
    save(out/"verified"/"spatial.json",dict(positions=len(set(p)),byte_addresses=len(slots),bands=16,
        lane_change_counts=changes,permuted_first_two=True,other_lane_fixed=True))


def verify_requests(out,cfg):
    ids=old_index()
    new=read(out/"requests.json")
    assert not new["project_opens_inside_requests"]
    ledger=[]
    records=[]
    frames=[]
    for arm in ARMS:
        path=(out if arm=="trip" else SOURCE)/"draw"
        def verified(file):
            f=path/file
            if arm=="trip":
                assert sha(f)==new["files"][f.name]
                return f
            return old(f,ids)
        for b in range(6):
            guard()
            rec=read(verified(f"{b}.{arm}.json"))
            assert rec["keys"]==cfg["roster"][2*b:2*b+2] and len(rec["calls"])==rec["nfe"]==16
            for k,call in enumerate(rec["calls"]):
                n=call["L"]
                v=call["active_shape"][2]
                assert call["active_shape"]==[2,n,{"trip":768,"med":256,"med_hv":1280}[arm]]
                assert call["paid"]==2*n and call["peak"]==max(e["live"] for e in call["events"])
                steps=rec["steps"][2*k:2*k+2]
                assert n==max(row["active"] for row in steps)
                assert call["pad"]==sum(row["pad"] for row in steps)
                cost=base.work(n,v)
                assert call["work"]==2*cost["total"] and len(call["matrices"])==7
                assert all(row["flop"]==2*cost[row["section"]] for row in call["matrices"])
                ledger.append(dict(arm=arm,b=b,k=k,L=n,**{key:call[key] for key in
                    ("paid","pad","work","head","peak","rss","free","state_s","net_s","place_s","scan_s")},
                    decode_s_if_last=rec["decode_s"] if k==15 else 0))
                lanes=3 if arm=="trip" else 1
                for s in steps:
                    assert s["k"]==k and s["active"]+s["pad"]==n
                    assert s["taken"]+s["draw_unused"]==192 and s["draw_u"]==192
                    assert s["legal"]+s["removed"]==s["taken"]*(v//lanes)
                    assert s["taken"]+s["unused"]==s["query"]*lanes
                    assert s["done"]==int(k==15)
                    records.append(dict(**s,classification_lanes=lanes,**cost))
            for result in rec["results"]:
                i=result["i"]
                assert cfg["roster"][i]["identity"]==result["identity"]
                stem=f"{i}.{arm}."
                blob=verified(stem+"wire").read_bytes()
                img=verified(stem+"rgb").read_bytes()
                side=(SOURCE/"med.dict").read_bytes() if arm=="med_hv" else b""
                assert list(base.read_archive(BytesIO(side+blob)))==[img]
                assert base.digest(img)==result["rgb"] and base.digest(blob)==result["wire"]
                with Image.open(verified(stem+"png")) as im:
                    assert im.size==(32,32) and im.mode=="RGB" and im.tobytes()==img
                selected=rec["steps"][i%2::2]
                assert sum(s["taken"] for s in selected)==result["first_stop"]
                assert result["written"]==3072 and len(selected)==16
                with np.load(verified(stem+"npz")) as proof:
                    assert proof["15_occupied"].all()
                    if arm!="med_hv":
                        assert np.array_equal(proof["residual"],np.frombuffer(blob[14:],dtype="u1"))
                        for k in range(16):
                            chosen=proof[f"{k}_chosen"]
                            assert np.array_equal(chosen[:,3],proof["residual"][192*k:192*k+192])
                            assert np.array_equal(chosen[:,4],np.random.default_rng(
                                [cfg["roster"][i]["constraint_seed"],k,0,1]).random(192))
                            state=proof[f"{k}_x"].ravel()
                            assert np.array_equal(state[:192*k],proof["residual"][:192*k])
                            if arm=="trip":
                                with np.load(old(SOURCE/"draw"/f"{i}.med.npz",ids)) as literal:
                                    assert np.array_equal(state[192*k:],literal[f"{k}_x"][192*k:])
                frames.append(dict(**result,path=str(path),wire_plus_share=len(blob)+len(side)/12,
                                   positions=sum(s["paid"] for s in selected),padding=sum(s["pad"] for s in selected),
                                   draws=sum(s["taken"] for s in selected),nfe=16,verified=True))
    assert len(records)==576 and len(ledger)==288 and len(frames)==36
    write_rows(out/"requests.csv",ledger)
    write_rows(out/"request_steps.csv",records)
    write_rows(out/"request_images.csv",frames)


def run(out):
    (out/"verified").mkdir()
    cfg=base.public(SOURCE)
    reader=base.assets(SOURCE,"med",cfg)
    split_loss(out,reader)
    print("checked independent loss and gradients",flush=True)
    perturb(out,reader,cfg)
    reject_and_clock(out,reader,cfg)
    geometry(out,reader)
    print("checked intervention, refusals and mapping",flush=True)
    verify_requests(out,cfg)
    print("36 endpoints verified, 576 image-steps; no quality readout")
