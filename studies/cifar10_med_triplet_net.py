"""Measured dispatcher events for the original projected heads and the grouped pixel control."""
from time import perf_counter
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from cifar10_med_triplet import (base, flow, net, ARMS, SOURCE, old, old_index, sha,
                                 save, read, guard, rows, write_rows)


class SeparateLanes(nn.Module):
    def __init__(self, original):
        super().__init__()
        self.lanes=nn.ModuleList([
            nn.Embedding.from_pretrained(part.contiguous().clone(),freeze=False,padding_idx=256)
            for part in original.detach().split(8,dim=1)])
        assert len(self.lanes)==3

    def forward(self,x):
        if x.ndim!=3 or x.shape[-1]!=3:
            raise ValueError("expected complete pixels")
        return torch.cat([lane(x[:,:,i]) for i,lane in enumerate(self.lanes)],dim=-1)


def make_triplet(literal):
    m=net.Denoiser(3*256)
    m.embedding=SeparateLanes(literal.embedding.weight)
    with torch.no_grad():
        m.head.weight[:256].copy_(literal.head.weight)
        m.head.bias[:256].copy_(literal.head.bias)
    old_hashes=base.freeze_weights(literal)
    for name,val in base.freeze_weights(m).items():
        if not name.startswith(("head.","embedding.")):
            assert val==old_hashes[name]
    return m


def load_examples(out,step,arm,index):
    p=out/"states"/f"{step}.{arm}.npz"
    assert sha(p)==index[p.name]
    with np.load(p,allow_pickle=False) as z:
        return [{k:z[str(j)+k] for k in ("x","pos","mark","k","targets")} for j in (0,1)]


def trip_batch(examples):
    def stack(name):
        return torch.tensor(np.stack([d[name] for d in examples]),dtype=torch.long)
    x,pos,mark=stack("x"),stack("pos"),stack("mark")
    if x.shape!=(2,1024,3) or x.min()<0 or x.max()>255:
        raise ValueError("invalid pixel state")
    k=stack("k")
    if (k<0).any() or (k>=16).any():
        raise ValueError("clock")
    if not torch.equal(pos,torch.arange(0,3072,3).expand(2,-1)):
        raise ValueError("offset")
    stripe=pos//192
    if not torch.equal(mark,torch.sign(stripe-k[:,None])+1):
        raise ValueError("band")
    return x,torch.ones_like(pos,dtype=torch.bool),pos,mark,k.float()/16


def compute(out,m,arm,a,step,states):
    m.zero_grad(set_to_none=True)
    is_trip=arm=="trip"
    batch=trip_batch(states) if is_trip else flow.tensors(states,a.v)
    b,n=batch[1].shape
    v=m.head.out_features
    flow.safety(n,b,v)
    y=np.concatenate([np.column_stack((np.full(len(d["targets"]),j),d["targets"]))
                      for j,d in enumerate(states)])
    which,slot,target,mask=torch.as_tensor(y,dtype=torch.long).T
    valid=torch.zeros((8,a.v),dtype=torch.bool)
    for code,ids in a.support.items():
        valid[code,ids]=True
    loc=slot//3 if is_trip else slot
    assert valid[mask,target].all() and batch[1][which,loc].all()
    assert (batch[3][which,loc]==1).all()
    assert len(set(map(tuple,y[:,:2])))==len(y)
    if is_trip:
        assert len(y)==384 and a.v==256 and (mask==1).all()
    log=net.Ledger()
    weights=log.track("weights",list(m.parameters()))
    log.track("batch",(*batch,which,slot,target,mask,valid))
    start=perf_counter()
    with log:
        logits=flow.forward(m,*batch)
        scores=logits.view(b,-1,a.v)
        selected=scores[which,slot].masked_fill(~valid[mask],-torch.inf)
        loss=F.cross_entropy(selected,target,reduction="sum")/len(target)
        log.phase="backward"
        loss.backward()
    seconds=perf_counter()-start
    assert logits.shape==(2,n,v) and torch.isfinite(loss) and torch.isfinite(logits).all()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())
    embeddings=m.embedding.lanes if is_trip else [m.embedding]
    assert not any(emb.weight.grad[emb.padding_idx].count_nonzero() for emb in embeddings)
    rec=flow.executed(log,b,n,v,True)
    if step==0 and is_trip:
        net.archive(out/"first_grad.npz",
                    dict(selected=selected.detach().numpy(),loss=loss.detach().numpy(),labels=y,
                         **{nm:p.grad.numpy() for nm,p in m.named_parameters()}))
    lengths=[len(x["x"]) for x in states]
    rec.update(arm=arm,step=step,role="fit" if step<40 else "dev",L=n,first=lengths[0],
        second=lengths[1],weights=weights,pad=abs(lengths[0]-lengths[1]),outputs=b*n*v,
        queries=int((batch[3]==1).sum()),labels=len(y),readout=a.v,normalized=len(y)*a.v,
        legal=int(valid[mask].sum()),logits=net.digest(logits.detach().numpy()),
        loss=loss.item(),seconds=seconds,events=log.history)
    assert rec["paid"]==sum(lengths)+rec["pad"]
    return rec


def run(out):
    cfg=base.public(SOURCE)
    index=read(out/"states.json")
    assert len(index)==150
    readers={arm:base.assets(SOURCE,arm,cfg) for arm in base.ARMS}
    readers["trip"]=readers["med"]
    trip=make_triplet(readers["med"].model)
    net.archive(out/"weights.npz",{name:p.detach().numpy() for name,p in trip.named_parameters()})
    models={a:(trip if a=="trip" else readers[a].model) for a in ARMS}
    initial={a:base.freeze_weights(m) for a,m in models.items()}
    save(out/"initial.json",initial)
    for m in models.values():
        m.requires_grad_(True).train()
    original={(z["arm"],int(z["step"])):z for z in rows(old(SOURCE/"fit_forward.csv",old_index()))}
    directory=out/"ops"
    directory.mkdir()
    ledger=[]
    for step in range(50):
        for arm in ARMS:
            guard()
            state=load_examples(out,step,arm,index)
            rec=compute(out,models[arm],arm,readers[arm],step,state)
            models[arm].zero_grad(set_to_none=True)
            if (arm,step) in original:
                ref=original[arm,step]
                assert rec["logits"]==ref["logits"] and rec["fwd"]==int(ref["forward"])
                assert rec["labels"]==int(ref["labels"])
            save(directory/f"{step}.{arm}.json",rec)
            sections={s:sum(m["flop"] for m in rec["matrices"] if m["section"]==s)
                      for s in ("qkv","qk","av","project","expand","contract")}
            ledger.append({k:v for k,v in rec.items() if not isinstance(v,(dict,list))}|sections)
        if step%5==0:
            print("paid through",step,[(r["arm"],r["work"],r["peak"]) for r in ledger[-3:]],flush=True)
    assert all(initial[a]==base.freeze_weights(m) for a,m in models.items())
    write_rows(out/"backward.csv",ledger)
    print("Measured paired B2",len(ledger),"reference hashes",len(original),"updates 0")
