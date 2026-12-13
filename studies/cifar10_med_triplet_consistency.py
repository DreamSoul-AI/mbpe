"""Same physical clocks, unchanged evaluation and matched-identity sensitivity."""
from pathlib import Path
import numpy as np
import torch

from cifar10_med_triplet_replica import (
    INIT, DATA, N, P, T, SPEC, PREV, CELLS, old, base, flow, natural, net, tm, read, save,
    guard, locked, sha, write_rows, verify_stream)
from cifar10_med_triplet_flow_assess import statistics
from cifar10_med_triplet_flow_verify import paired_components, groups
from cifar10_med_triplet_flow_diagnosis import prepare_dev, channels
from cifar10_med_triplet_followup import load


def arm_step(cell):
    a="med" if cell.startswith("med") else "trip"
    return a,int(cell[len(a):])


def check_work(receipt,L,V,multiple):
    price=base.work(L,V)
    assert receipt["active_shape"]==[2,L,V] and receipt["pad"]==0
    assert receipt["paid"]==2*L and receipt["work"]==multiple*price["total"]
    assert receipt["head"]==multiple*price["head"]
    assert len(receipt["matrices"])==7*multiple//2
    for section,expected in price.items():
        paid=sum(x["flop"] for x in receipt["matrices"] if section in (x["section"],"total"))
        assert paid==multiple*expected
    assert receipt["peak"]==max(z["bytes"] for z in receipt["peaks"].values())
    for data in receipt["peaks"].values():
        assert sum(t["size"] for t in data["tensors"])==data["bytes"]


def bill(out,cfg):
    train=read(out/"training.json")
    assert train["lock"]==sha(out/"lock.json") and train["seed"]==INIT
    prior=np.fromfile(P/"med.prior","<u4").cumsum(dtype=np.int64)
    entries={}
    for phase,count in [("initial",24),("trained",36)]:
        panel=read(out/f"{phase}.json")
        assert panel["denominator"]==count and not panel["failed"]
        for item in panel["completed"]:
            entries[item["cell"],item["b"]]=item["sha"]
    assert len(entries)==30
    images,steps,calls=[],[],[]
    charges={}
    previous=read(PREV/"bill.json")["cells"]
    for cell in CELLS:
        arm,n=arm_step(cell)
        _,L,V=SPEC[arm]
        lanes=V//256
        prices=base.work(L,V)
        trace=train["arms"][arm]["trace"][:n]
        assert len(trace)==n
        for rec in trace:
            check_work(rec,L,V,6)
            assert sha(out/"train"/rec["capture"])==rec["capture_hash"]
            assert rec["targets"]==384 and rec["queries"]*lanes==384
        tr=base.totals(trace,("work","paid","pad","queries","targets","head","seconds"))
        tr.update(updates=n,peak=max([z["peak"] for z in trace]+[0]),max_rss=max([z["rss"] for z in trace]+[0]))
        root=out/cell
        ck=sha(out/f"{arm}-{n}.pt")
        batches=[]
        for b in range(6):
            guard()
            f=root/f"{b}.{arm}.json"
            assert sha(f)==entries[cell,b]
            rec=read(f)
            assert rec["checkpoint"]==ck and rec["cell"]==cell and rec["tracked"]
            assert rec["keys"]==cfg["roster"][b*2:b*2+2] and rec["nfe"]==len(rec["calls"])==16
            for k,z in enumerate(rec["calls"]):
                check_work(z,L,V,2)
                assert z["k"]==k and z["peak"]==max(x["live"] for x in z["events"])
                calls.append(dict(cell=cell,b=b,k=k,**{col:z[col] for col in
                    ("L","paid","pad","work","head","peak","rss","free","logits",*base.TIMES)}))
            for j,r in enumerate(rec["steps"]):
                k=j//2
                assert (r["i"],r["k"])==(b*2+j%2,k)
                assert r["draw_u"]==r["taken"]==192 and r["known"]*lanes==192*k
                assert r["active"]==L and r["query"]*lanes==192 and r["pad"]==0
                assert r["legal"]==192*256 and r["projected"]==3072*256
                assert r["cursor"]==r["written"]==192*(k+1) and r["done"]==int(k==15)
                steps.append(dict(cell=cell,**r,**prices))
            for z,key in zip(rec["results"],rec["keys"],strict=True):
                data=verify_stream(root,arm,z,key,prior,lanes)
                images.append(dict(cell=cell,**data,L=L,calls=16,paid=16*L,projections=16*L*V,draws=3072,
                                   head=16*prices["head"],work=16*prices["total"]))
            batches.append(rec)
        cc=[x for x in calls if x["cell"]==cell]
        imgs=[x for x in images if x["cell"]==cell]
        assert len(cc)==96 and [x["i"] for x in imgs]==list(range(12))
        dr=base.totals(imgs,("work","paid","projections","draws","head","frame_bytes"))
        assert dr["work"]==sum(x["work"] for x in cc)
        dr.update(peak=max(x["peak"] for x in cc),max_rss=max(x["rss"] for x in cc),
                  **base.totals(cc,base.TIMES),
                  **base.totals(batches,("decode_s","route_s","save_verify_s","audit_inclusive_s","setup_s")))
        charges[cell]=dict(train=tr,draw=dr,delivery=tr["work"]+dr["work"])
        for phase in ("train","draw"):
            for key in ("work","paid","head"):
                assert charges[cell][phase][key]==previous[cell][phase][key]
        print(cell,"training + requests",tr["work"],dr["work"],"peaks",tr["peak"],dr["peak"],flush=True)
    assert (len(images),len(calls),len(steps))==(60,480,960)
    for name,arr in [("steps",steps),("images",images),("calls",calls)]:
        write_rows(out/f"{name}.csv",arr)
    x,y=charges["trip75"],charges["med12"]
    target=2**36
    assert max(abs(z["train"]["work"]-target) for z in (x,y))<=.05*target
    assert abs(x["train"]["work"]-y["train"]["work"])<=.05*target
    gates=dict(peak=x["draw"]["peak"]<=y["draw"]["peak"],train_peak=x["train"]["peak"]<=y["train"]["peak"],
               delivery=x["delivery"]<=y["delivery"],request=x["draw"]["work"]<=.95*y["draw"]["work"])
    save(out/"bill.json",dict(cells=charges,gates=gates,denominator=len(images),failed=0,formal=False,
                              files={q:sha(out/(q+".csv")) for q in ("steps","calls","images")}))
    return gates,images


@torch.inference_mode()
def assess(out,cfg,lock):
    gates,images=bill(out,cfg)
    import cifar10_fm_hilbert_rgb as h
    _,ref,labels,roles=h.bit.truth()
    assert lock["roles"]==roles["fit"]+roles["seen_diagnostic"]
    assert ref.shape==(20,32,32,3) and np.array_equal(np.bincount(labels),[2]*10)
    assets=read(h.study.OLD/"inputs-lock.json")["feature_assets"]
    for name,key in assets.items():
        natural.check_saved(h.ASSET/name,key)
    radius=read(h.bit.QC/"qualification.json")["coverage"]["radius"]
    assert radius==read(PREV/"score.json")["radius"]
    guard()
    model,processor=h.meter.model_assets()
    y=h.meter.features(ref,model,processor)
    rng=np.random.default_rng(291203047)
    rw=h.frequencies(rng,labels,1999)
    gw=h.frequencies(rng,np.zeros(12),1999)
    with np.load(PREV/"features.npz") as cache:
        for name,val in dict(ref=y,labels=labels,rw=rw,gw=gw).items():
            np.testing.assert_array_equal(val,cache[name])
    features,scores,coverage,hits={},{},{},[]
    for cell in CELLS:
        guard()
        arm,n=arm_step(cell)
        pics=[natural.fresh_pixels(out/cell,arm,j) for j in range(12)]
        f=h.meter.features(np.stack(pics),model,processor)
        assert f.shape==(12,192) and np.isfinite(f).all()
        features[cell]=f
        scores[cell]=float(h.mmd(f,y))
        cov=h.meter.cover(f,y,radius)
        coverage[cell]=cov
        for i,r in enumerate(x for x in images if x["cell"]==cell):
            assert net.digest(pics[i])==r["rgb"]
            hits.append(dict(cell=cell,i=i,key=r["identity"],hash=r["rgb"],ref=cov["nearest_slots"][i],
                             distance=cov["nearest_distances"][i],accepted=cov["accepted"][i]))
        print(cell,scores[cell],cov["covered"],cov["supported"],flush=True)
    effects,dist=statistics(h,features,y,labels,rw,gw)
    net.archive(out/"features.npz",dict(**features,ref=y,labels=labels,rw=rw,gw=gw,**dist))
    write_rows(out/"hits.csv",hits)
    d,i=effects["Dend"],effects["I"]
    gates.update(absolute=d["estimate"]<=-.1,absolute_upper=d["basic95"][1]<0,
                 coverage=coverage["trip75"]["covered"]>=coverage["med12"]["covered"],
                 increment=i["estimate"]<=-.1,increment_upper=i["basic95"][1]<0)
    save(out/"score.json",dict(scores=scores,coverage=coverage,radius=radius,effects=effects,
         seed=291203047,draws=1999,denominator=12,ref=20,train_seed=INIT,data_seed=DATA,
         gates=gates,nominate=all(gates.values()),formal=False,assets=assets,
         ref_rgb=roles["seen_diagnostic"],features=sha(out/"features.npz"),bill=sha(out/"bill.json")))
    print(gates)


def dispatch(out,phase):
    cfg,lock=locked(out)
    if phase=="assess":
        assess(out,cfg,lock)
    else:
        import cifar10_med_triplet_sensitivity as supp
        supp.run(out,phase,cfg,lock)
