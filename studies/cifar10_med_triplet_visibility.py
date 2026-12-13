"""Two distinct interventions: keep earlier words, or keep earlier RGB pixels."""
import numpy as np
from cifar10_med_triplet import (base, SOURCE, sha, read, save, rows, write_rows, net, guard,
                                 ARMS, prior, med, pack, triplet, old_index, old)
from cifar10_med_triplet_net import load_examples
from cifar10_med_triplet_budget import supervised_positions

LOCK="11a54d4409e9c16f302f856f2b216fc5be04a7a7fde1cc711527a223b6bff5b2"


def equal_state(one,two):
    return set(one)==set(two) and all(np.array_equal(one[k],two[k]) for k in one)


def selected(i,k,ids,alt,seq,altseq,example,readers,seed):
    flags={}
    for arm in ("med","med_hv"):
        pair=(ids,alt) if arm=="med" else (seq,altseq)
        z,history,state,q=base.design_input(readers[arm],pair[0],k,seed)
        _,other,altered,_=base.design_input(readers[arm],pair[1],k,seed)
        same=equal_state(state,altered)
        assert same==(history==other)
        targets=base.training_labels(z,len(history),pair[0],k,q)
        assert equal_state(dict(**state,targets=targets),example[arm])
        flags[arm]=same
        if arm=="med":
            flags["trip"]=equal_state(triplet(state),triplet(altered))
            assert equal_state(dict(**triplet(state),targets=targets),example["trip"])
            assert flags["med"] and flags["trip"]
            assert np.array_equal(ids[k*192:k*192+192],targets[:,1])
        else:
            physical=supervised_positions(example[arm],arm,readers[arm],k)
            flags["supervised"]=int(len(physical))
            flags["outside"]=sum(addr//192!=k for addr in physical)
    return flags


def crossings(a,g,boundary):
    # A vertical pair ending in the new two-row stripe can start only in
    # the immediately preceding band. No horizontal pair crosses this stripe.
    token=g[max(0,boundary-192):boundary]
    found=[]
    for idx in np.flatnonzero(token>=256):
        at=int(boundary-192+idx)
        t=token[idx]
        second=a.geom[at][a.kinds[t]][1]
        if second>=boundary:
            assert a.kinds[t]==2 and second<boundary+192
            found.append(int(second))
    assert len(found)==len(set(found))
    return set(found)


def generated(out):
    cfg=base.public(SOURCE)
    idx=old_index()
    stats=[]
    for a in ARMS:
        directory=(out if a=="trip" else SOURCE)/"draw"
        for i,key in enumerate(cfg["roster"]):
            f=directory/f"{i}.{a}.npz"
            if a!="trip":
                old(f,idx)
            else:
                assert sha(f)==read(out/"requests.json")["files"][f.name]
            with np.load(f) as archive:
                prev=np.zeros(3072,bool)
                for k in range(16):
                    lo,hi=192*k,192*(k+1)
                    filled=archive[f"{k}_occupied"].astype(bool)
                    assert prev[:lo].all() and filled[:hi].all() and np.all(filled|~prev)
                    assert not prev[hi:].any()
                    current=archive[f"{k}_chosen"]
                    assert not prev[current[:,0].astype(int)].any()
                    known=int(prev[lo:hi].sum())
                    crossing=int(filled[hi:].sum())
                    if a!="med_hv":
                        assert known==crossing==0 and len(current)==192
                    else:
                        assert (archive[f"{k}_mark"]==1).sum()==192-known
                    stats.append(dict(arm=a,i=i,identity=key["identity"],k=k,incoming=known,
                                      same_clock_hidden=192-known,outgoing=crossing,
                                      new_bytes=int((filled&~prev).sum()),actions=len(current)))
                    prev=filled
                assert prev.all()
    write_rows(out/"rollout_visibility.csv",stats)
    return {a:dict(steps=192,steps_with_prior_bytes=sum(x["incoming"]>0 for x in stats if x["arm"]==a),
                   already_committed=sum(x["incoming"] for x in stats if x["arm"]==a),
                   new_bytes=sum(x["new_bytes"] for x in stats if x["arm"]==a)) for a in ARMS}


def run(out):
    assert sha(out.parent/"visibility.md")==LOCK
    cfg=base.public(SOURCE)
    readers={arm:base.assets(SOURCE,arm,cfg) for arm in base.ARMS}
    hv=readers["med_hv"]
    _,rules=prior.dictionary((SOURCE/"med.dict").read_bytes(),cfg["blocked"])
    files={(int(q["i"]),q["arm"]):q for q in rows(out/"frames.csv")}
    plan={int(d["i"]):d for d in rows(out/"plans.csv") if d["arm"]=="trip"}
    assert set(plan)==set(range(100))
    index=read(out/"states.json")
    rgb=[]
    source=[]
    for i in range(100):
        wire=out/"wire"/f"{i}.trip"
        assert sha(wire)==files[i,"trip"]["frame"]
        scan=np.frombuffer(wire.read_bytes(),dtype=np.uint8,offset=14)
        image=med.restore(pack.unscan(scan,32,32),"med")
        assert net.digest(image)==files[i,"med"]["rgb"]
        rgb.append(image)
        source.append(scan)
    scans=np.stack(source)
    g=prior.rect.apply_rules(scans,rules)
    for i in range(100):
        seq=g[i,g[i]>=0]
        assert base.digest(prior.encode("med_hv",seq))==files[i,"med_hv"]["frame"]
    data=[]
    picked=[]
    ownership=np.zeros((100,16,192),bool)
    changed=np.zeros((100,16,3072),bool)
    first={}
    for k in range(16):
        guard()
        lo,hi=192*k,192*(k+1)
        alternatives=[]
        for i,image in enumerate(rgb):
            alt=image.copy()
            key=np.random.default_rng([291203,131227,i,k])
            alt[2*k:2*k+2]^=key.integers(1,256,size=(2,32,3),dtype=np.uint16).astype("u1")
            assert np.count_nonzero(alt!=image)==192
            coded=med.residual(alt,"med")
            assert np.array_equal(alt,med.restore(coded,"med"))
            alternatives.append(pack.scan(coded))
        other=np.stack(alternatives)
        assert np.array_equal(scans[:,:lo],other[:,:lo])
        assert np.all((scans[:,lo:hi]!=other[:,lo:hi]).any(1))
        grid=prior.rect.apply_rules(other,rules)
        for i in range(100):
            z0,z1=g[i],grid[i]
            incoming=crossings(hv,z0,lo)
            taking=crossings(hv,z0,hi)
            alternate=crossings(hv,z1,lo)
            assert len(incoming)==np.count_nonzero(z0[lo:hi]<0)-np.count_nonzero(z0[lo:hi]>=256)+len(taking)
            origins=[p for p in incoming]
            if origins:
                ownership[i,k,np.array(origins)-lo]=True
            changes=np.flatnonzero(z0[:lo]!=z1[:lo])
            changed[i,k,changes]=True
            incoming_changed=bool(incoming.symmetric_difference(alternate)) or any(
                scans[i,t]!=other[i,t] for t in incoming)
            assert bool(len(changes)) or not incoming_changed
            if k==0:
                assert not len(changes)
            selected_step=k==int(plan[i]["k"])
            info=dict(i=i,role=plan[i]["role"],k=k,selected=int(selected_step),
                      med_changed=0,trip_changed=0,hv_changed=int(bool(len(changes))),
                      changed_entries=len(changes),incoming=len(incoming),other_incoming=len(alternate),
                      changed_coverage=len(incoming.symmetric_difference(alternate)),
                      changed_expanded_prefix=int(incoming_changed),
                      layout_only=int(bool(len(changes)) and not incoming_changed),
                      outgoing=len(taking),within=192-len(incoming),targets=192-len(incoming)+len(taking),
                      changed_med_symbols=int((scans[i,lo:hi]!=other[i,lo:hi]).sum()))
            data.append(info)
            if selected_step:
                step,j,seed=(int(plan[i][name]) for name in ("step","j","seed"))
                example={a:load_examples(out,step,a,index)[j] for a in ARMS}
                flags=selected(i,k,scans[i],other[i],z0[z0>=0],z1[z1>=0],example,readers,seed)
                assert flags["supervised"]==info["targets"] and flags["outside"]==info["outgoing"]
                assert flags["med"]==flags["trip"] and flags["med"] and flags["med_hv"]==(not len(changes))
                picked.append(dict(**info,step=step,j=j,seed=seed))
                if len(changes) and not first:
                    first=dict(i=np.array(i),k=np.array(k),before=scans[i],after=other[i],
                               original=z0,alternative=z1,past_changes=changes)
        print("band",k,"verified",len(data),flush=True)
    assert len(picked)==100 and len(data)==1600
    totals=[]
    for role in ("fit","dev"):
        for section,observations in (("scheduled",picked),("all_bands",data)):
            group=[d for d in observations if d["role"]==role]
            if section=="all_bands":
                assert sum(d["targets"] for d in group)==192*len(group)
            totals.append(dict(role=role,scope=section,count=len(group),byte_budget=len(group)*192,
                non_initial=sum(x["k"]>0 for x in group),
                **{key:int(sum(x[key] for x in group)) for key in
                    ("med_changed","trip_changed","hv_changed","incoming","outgoing","targets",
                     "changed_expanded_prefix","layout_only","changed_entries","changed_coverage")}))
    write_rows(out/"visibility.csv",data)
    write_rows(out/"visibility_selected.csv",picked)
    write_rows(out/"visibility_aggregate.csv",totals)
    net.archive(out/"visibility.npz",dict(occupied=ownership,changed=changed))
    if first:
        net.archive(out/"visibility_first.npz",first)
    deployed=generated(out)
    save(out/"visibility.json",dict(scheduled=100,extra_physical=1500,generated=deployed,
         strict_same_prefix=all(not x["trip_changed"] and not x["med_changed"] for x in data),
         hv_same_prefix=not any(x["hv_changed"] for x in data),
         actual_run=sha(out/"visibility_aggregate.csv"),prior_gate=sha(out/"decision.json")))
    print("Physical masks checked",len(data),"scheduled",len(picked),deployed)
