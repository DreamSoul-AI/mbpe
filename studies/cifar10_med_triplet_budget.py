"""Integer budget and supervision exposure audit. Frozen probes only."""
import json
from pathlib import Path
import numpy as np

from cifar10_med_triplet import (ARMS, SOURCE, base, flow, guard, net, read, save, rows, sha,
                                 old, old_index, write_rows, intervention, triplet)
from cifar10_med_triplet_net import make_triplet, compute, load_examples

TRAINED=Path("tmp/2026-12-13-cifar-med-domino-flow/run-r01")
FUND=2**36
LOCK="8eb978a657a5b8c7060f02f05bce669e5063a9b988bbb5b484f158b6a1831c57"


def certified_schedule(out):
    path=TRAINED.parent/"manifest.json"
    assert sha(path)=="e27ff199de87c94aa3b3602e031add20ebcfb1fc01b3dc2b683815754442e754"
    evidence=read(path)["artifacts"]
    for item in ("train.csv","training.json"):
        assert sha(TRAINED/item)==evidence["run-r01/"+item]
    recorded=read(TRAINED/"training.json")
    assert recorded["trace"]==sha(TRAINED/"train.csv") and recorded["seed"]==291203
    reference=rows(TRAINED/"train.csv")
    paid=rows(out/"backward.csv")
    charges={a:[r for r in paid if r["arm"]==a and r["role"]=="fit"] for a in ARMS}
    assert all(len(r)==40 for r in charges.values())
    assert len(set(row["work"] for row in charges["trip"]))==1
    result={}
    for a in ARMS:
        spend=flow.CompleteBudget(FUND)
        archived=[r for r in reference if r["arm"]==a]
        while True:
            step=spend.steps
            if step>=40 and a!="trip":
                raise AssertionError("missing fit charge")
            work=int(charges[a][step%40]["work"])
            if not spend.fits_closer(work):
                break
            if a!="trip":
                actual=archived[step]
                probe=charges[a][step]
                assert actual["work"]==probe["work"] and actual["head"]==probe["head"]
                assert actual["targets"]==probe["labels"] and actual["pad"]==probe["pad"]
                assert actual["paid"]==probe["paid"] and actual["queries"]==probe["queries"]
                if step==0:
                    assert actual["logits"]==probe["logits"]
                    assert abs(float(actual["loss"])-float(probe["loss"]))<1e-6
                assert int(actual["accumulated"])==spend.total+work
            spend.commit(work)
        spend.check()
        if a!="trip":
            assert spend.steps==len(archived)
        result[a]=dict(steps=spend.steps,charge=spend.total,relative=spend.total/FUND-1,
                       previous=spend.total-int(charges[a][(spend.steps-1)%40]["work"]),
                       next=spend.total+work,existing_trained_updates=len(archived),
                       common_12=sum(int(d["work"]) for d in charges[a][:12]))
    return result,reference


def supervised_positions(example,arm,a,k):
    q,y,m=example["targets"].T
    if arm!="med_hv":
        assert np.array_equal(q,np.arange(192*k,192*(k+1)))
        return q.tolist()
    physical=[]
    for j,t,code in zip(q,y,m,strict=True):
        anchor=example["pos"][j]
        assert t in a.support[code] and 192*k<=anchor<192*(k+1)
        cells=a.geom[anchor][a.kinds[t]]
        assert len(cells)==len(a.table[t][2]) and cells[0]==anchor
        physical.extend(map(int,cells))
    assert len(set(physical))==len(physical)
    return physical


def estimate(out,match,reference):
    # Steps 40+ use training identities from the SECOND fit permutation only.
    schedule=[]
    seen=[]
    events=[]
    order=flow.batches(291203,80)
    cfg=base.public(SOURCE)
    literal=base.assets(SOURCE,"med",cfg)
    hv=base.assets(SOURCE,"med_hv",cfg)
    model=make_triplet(literal.model).requires_grad_(True).train()
    fingerprint=base.freeze_weights(model)
    assert fingerprint==read(out/"initial.json")["trip"]
    idx=read(out/"states.json")
    frames={int(d["i"]):d["frame"] for d in rows(out/"frames.csv")
            if d["role"]=="fit" and d["arm"]=="trip"}
    assert set(frames)==set(range(80))
    ledger={(q["arm"],int(q["step"])):q for q in rows(out/"backward.csv") if q["role"]=="fit"}
    exps={a:np.zeros((80,3072),np.int16) for a in ARMS}
    counts={a:np.zeros(80,np.int16) for a in ARMS}
    totals={a:0 for a in ARMS}
    labels={a:0 for a in ARMS}
    old_training={(d["arm"],int(d["update"])-1):d for d in reference}
    result={}
    for step in range(max(z["steps"] for z in match.values())):
        guard()
        pair=next(order)
        rng=np.random.default_rng([291203,131226,step])
        ks,seeds=rng.integers(16,size=2).tolist(),rng.integers(2**31,size=2).tolist()
        for a in ARMS:
            if step>=match[a]["steps"]:
                continue
            if step<40:
                state=load_examples(out,step,a,idx)
                d=ledger[a,step]
                if a!="trip":
                    trained=old_training[a,step]
                    assert json.loads(trained["pair"])==pair and json.loads(trained["k"])==ks
                    assert trained["proof"]==sha(SOURCE/"plan"/trained["state"])
            else:
                assert a=="trip" and step<80
                state=[]
                for i,k,seed in zip(pair,ks,seeds,strict=True):
                    wire=out/"wire"/f"{i}.trip"
                    assert i<80 and sha(wire)==frames[i]
                    ids=np.frombuffer(wire.read_bytes(),dtype="u1",offset=14)
                    noisy,y,known,_=intervention(literal,ids,k,seed)
                    assert known==192*k and len(y)==192
                    state.append(dict(**triplet(noisy),targets=y))
                net.archive(out/"continuation"/f"{step}.npz",
                            {str(j)+u:x for j,entry in enumerate(state) for u,x in entry.items()})
                d=compute(out,model,a,literal,step,state)
                d.update(role="fit-second-pass",steps_applied=0)
                save(out/"continuation"/f"{step}.json",d)
                assert d["work"]==int(ledger["trip",0]["work"])
                assert d["peak"]==int(ledger["trip",0]["peak"])
                model.zero_grad(set_to_none=True)
            totals[a]+=int(d["work"])
            labels[a]+=int(d["labels"])
            schedule.append(dict(arm=a,step=step,epoch=step//40,pair=str(pair),bands=str(ks),
                       seeds=str(seeds),paid=int(d["paid"]),pad=int(d["pad"]),labels=int(d["labels"]),
                       peak=int(d["peak"]),matrix=int(d["work"]),cum=totals[a]))
            for j,(i,k) in enumerate(zip(pair,ks,strict=True)):
                assert 0<=i<80 and int(state[j]["k"])==k
                positions=supervised_positions(state[j],a,hv,k)
                src=np.frombuffer((out/"wire"/f"{i}.trip").read_bytes(),dtype="u1",offset=14)
                y=state[j]["targets"][:,1]
                expanded=(np.frombuffer(b"".join(hv.table[int(t)][2] for t in y),dtype="u1")
                          if a=="med_hv" else y)
                assert np.array_equal(src[positions],expanded)
                counts[a][i]+=1
                exps[a][i,positions]+=1
                events.append(dict(arm=a,step=step,image=i,k=k,masked_slot_labels=len(y),
                    bytes=len(positions),pixels=len(set(jj//3 for jj in positions)),
                    outside_stripe=sum(jj//192!=k for jj in positions)))
            if step+1 in (12,match[a]["steps"]):
                hit=exps[a].reshape(80,1024,3)
                by_pixel=(hit>0).sum(2)
                seen.append(dict(arm=a,steps=step+1,total_flops=totals[a],
                            input_images=int(counts[a].sum()),unique_images=int((counts[a]>0).sum()),
                            target_actions=labels[a],target_bytes=int(hit.sum()),
                            unique_byte_targets=int(np.count_nonzero(hit)),max_visits=int(hit.max()),
                            repeated_bytes=int(hit.sum()-np.count_nonzero(hit)),
                            pixels_any=int((by_pixel>0).sum()),pixels_all=int((by_pixel==3).sum()),
                            all_fit_byte_fraction=np.count_nonzero(hit)/hit.size))
                result[f"{a}_{step+1}"]=exps[a].copy()
    assert totals=={a:d["charge"] for a,d in match.items()}
    assert np.array_equal(result["trip_12"],result["med_12"])
    assert base.freeze_weights(model)==fingerprint
    net.archive(out/"exposure.npz",result)
    write_rows(out/"exposure.csv",seen)
    write_rows(out/"exposure_by_image.csv",events)
    write_rows(out/"matching.csv",schedule)
    print("No optimizer. Actual charged schedule",totals,flush=True)


def lower_bound(out):
    cfg=base.public(SOURCE)
    hv=base.assets(SOURCE,"med_hv",cfg)
    legal=[len(t[2]) for i,t in enumerate(hv.table) if hv.kinds[i]>=0]
    assert set(legal)=={1,2} and len(legal)==1265
    # Each state covers the canvas once: previous words, queries and provisional suffix.
    def fee(n,v):
        return 2*base.work(n,v)["total"]
    best=3072//max(legal)
    trip=fee(1024,768)
    raw=fee(3072,256)
    values=[fee(n,1280) for n in range(1,3073)]
    assert all(a<b for a,b in zip(values,values[1:]))
    crossing=sum(x<=trip for x in values)
    assert crossing<best
    idx=old_index()
    env=read(old(SOURCE/"envelope.json",idx))
    constraints=rows(old(SOURCE/"envelope.csv",idx))
    assert len(constraints)==96
    assert all(fee(int(r["max_pairs"]),1280)==int(r["max_pairs_cost"]) for r in constraints)
    assert min(int(r["max_pairs"]) for r in constraints)>=best
    assert sum(int(r["max_pairs_cost"]) for r in constraints)==env["lower"]
    assert env["lower"]>=96*fee(best,1280)
    res=dict(tokens_at_perfect_pairing=best,break_even_last_length=crossing,
             attainable_length_ge=best,break_even_avg_bytes=3072/crossing,
             parity_pair_fwd=values[crossing-1],next_pair_fwd=values[crossing],
             b2_trip_fwd=trip,hv_oracle_min_b2=fee(best,1280),hv_loose_min_96=96*fee(best,1280),
             old_fixed_suffix_min_96=env["lower"],measured_hv=env["actual"],
             measured_med=96*raw,measured_trip=96*trip,
             hypothetical_three_full_rereads=96*3*trip,
             theoretical_repeated_full_savings_vs_actual_hv=1-96*3*trip/env["actual"],
             conditional_path_implemented=False,updates=0)
    save(out/"bounds.json",res)
    print("HV minimum length",best,"equality at most",crossing,"trip matrices",trip)


def run(out):
    assert sha(out.parent/"supplement.md")==LOCK
    assert all(read(out/p)["exit"]==0 for p in ("net-receipt.json","draw-receipt.json"))
    match,reference=certified_schedule(out)
    assert match["med"]["steps"]==12 and match["med_hv"]["steps"]==22
    save(out/"budget.json",match)
    (out/"continuation").mkdir()
    estimate(out,match,reference)
    lower_bound(out)
