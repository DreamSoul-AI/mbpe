"""Check the saved MED1 streams and common random numbers before feature extraction."""
from pathlib import Path
import numpy as np
import torch
from cifar10_med_triplet_flow import (T,N,P,CELLS,base,natural,net,read,save,sha,guard,
                                     write_rows,folder,locked)


def records(out,cfg,cell):
    if cell.startswith("med"):
        yield from natural.records(N,cfg,cell)
        return
    root,arm=folder(out,cell)
    n=int(cell[4:])
    if n==0:
        initial=read(T/"requests.json")
        assert initial["public"]==sha(P/"public.json")
    else:
        panel=read(out/"panel.json")
        assert panel["training"]==sha(out/"training.json") and panel["public"]==sha(P/"public.json")
        assert not panel["failures"] and not panel["file_reads_inside"] and panel["denominator"]==24
        proofs={x["i"]:x["proof"] for x in panel["completed"] if x["cell"]==cell}
        assert sorted(proofs)==list(range(12))
        checkpoints=read(out/"training.json")["arms"]["trip"]["checkpoints"]
        ck=next(x for x in checkpoints if x["steps"]==n)
    for b in range(6):
        path=root/f"{b}.{arm}.json"
        d=read(path)
        if n:
            assert proofs[2*b]==proofs[2*b+1]==sha(path)
            assert d["cell"]==cell and d["model"]==ck["digest"] and d["checkpoint"]==ck["proof"]
        else:
            assert sha(path)==initial["files"][path.name]
        assert d["keys"]==cfg["roster"][b*2:b*2+2] and d["tracked"]
        assert d["b"]==b and d["nfe"]==len(d["calls"])==16
        yield d


def verify_stream(root,arm,z,key,prior,lanes):
    """Directly compare archived X, time, masks, CDF interval, writes, PNG and raw bytes."""
    idx=z["i"]
    stem=f"{idx}.{arm}"
    rgb=natural.fresh_pixels(root,arm,idx)
    assert z["first_stop"]==z["written"]==3072 and z["frame_bytes"]==3086
    assert z["rgb"]==net.digest(rgb) and z["wire"]==sha(root/(stem+".wire"))
    assert key["identity"]==z["identity"]
    residual=np.asarray(base.pack.scan(base.med.residual(rgb,"med"))).reshape(-1)
    assert np.array_equal(residual,np.frombuffer((root/(stem+".wire")).read_bytes(),np.uint8,offset=14))
    margin=1.
    with np.load(root/(stem+".npz"),allow_pickle=False) as raw:
        assert np.array_equal(raw["residual"],residual)
        for k in range(16):
            prefix=f"{k}_"
            a,b=192*k,192*(k+1)
            order=np.arange(a,b)
            u=np.random.default_rng([key["flow_seed"],k,0,0]).random(3072)
            expected=np.concatenate((residual[:a],(u[a:b]*256).astype(int),
                                     np.searchsorted(prior,u[b:]*prior[-1],side="right")))
            np.testing.assert_array_equal(expected,raw[prefix+"x"].reshape(-1))
            np.testing.assert_array_equal(raw[prefix+"pos"],np.arange(0,3072,lanes))
            np.testing.assert_array_equal(raw[prefix+"mark"],np.sign(np.arange(0,3072,lanes)//192-k)+1)
            np.testing.assert_array_equal(raw[prefix+"occupied"],np.arange(3072)<b)
            act=raw[prefix+"chosen"]
            draw=np.random.default_rng([key["constraint_seed"],k,0,1]).random(192)
            scores=raw[prefix+"scores"].astype(np.float64)
            assert scores.shape==(192,256) and np.isfinite(scores).all()
            cdf=np.exp(scores-scores.max(1,keepdims=True)).cumsum(1)
            assert (np.diff(cdf,axis=1)>0).all()
            pick=(cdf<=draw[:,None]*cdf[:,[-1]]).sum(1)
            assert np.array_equal(pick,residual[a:b])
            cdf/=cdf[:,[-1]]
            bounds=np.pad(cdf,((0,0),(1,0)))
            lo,hi=(bounds[np.arange(192),pick+d] for d in (0,1))
            np.testing.assert_array_equal(act,np.column_stack((order,order,np.ones(192),pick,draw,
                                                                lo,hi,order+1,order+1)))
            margin=min(margin,float(np.minimum(draw-lo,hi-draw).min()))
    assert margin>=0
    return dict(**z,path=root.as_posix(),archive=sha(root/(stem+".npz")),
                png=sha(root/(stem+".png")),margin=margin)


def account(out,cfg):
    charges,images,events,steps={ },[],[],[]
    prior=np.frombuffer((P/"med.prior").read_bytes(),dtype="<u4").cumsum(dtype=np.int64)
    for cell in CELLS:
        root,arm=folder(out,cell)
        n=int(cell[len(arm):])
        tr=read((out if arm=="trip" else N)/"training.json")["arms"][arm]["trace"][:n]
        lanes=3 if arm=="trip" else 1
        L=3072//lanes
        price=base.work(L,lanes*256)
        for d in tr:
            assert d["work"]==6*price["total"] and d["paid"]==2*L and d["pad"]==0
            assert d["targets"]==384 and d["queries"]*lanes==384
            assert d["head"]==6*price["head"] and len(d["matrices"])==21
            assert d["work"]==sum(x["flop"] for x in d["matrices"])
        batches=list(records(out,cfg,cell))
        for b,batch in enumerate(batches):
            guard()
            for k,call in enumerate(batch["calls"]):
                assert call["active_shape"]==[2,L,lanes*256] and call["pad"]==0
                assert call["peak"]==max(x["live"] for x in call["events"])
                assert sum(z["size"] for z in call["peaks"]["forward"]["tensors"])==call["peak"]
                assert len(call["matrices"])==7 and call["work"]==2*price["total"]
                assert sum(x["flop"] for x in call["matrices"])==call["work"]
                assert call["head"]==2*price["head"]
                events.append(dict(cell=cell,b=b,k=k,**{q:call[q] for q in (
                    "L","paid","pad","work","head","peak","rss","free","logits",*base.TIMES)}))
            for j,x in enumerate(batch["steps"]):
                assert x["k"]==j//2 and x["i"]==b*2+j%2
                assert x["draw_u"]==x["taken"]==192 and x["query"]*lanes==192 and not x["pad"]
                assert x["legal"]==192*256 and x["projected"]==3072*256 and x["active"]==L
                assert x["known"]*lanes==192*x["k"] and x["done"]==int(x["k"]==15)
                assert x["written"]==x["cursor"]==192*(1+x["k"])
                steps.append(dict(cell=cell,**x,**price))
            for z,key in zip(batch["results"],batch["keys"],strict=True):
                values=verify_stream(root,arm,z,key,prior,lanes)
                images.append(dict(cell=cell,**values,L=L,calls=16,paid=L*16,projections=3072*256*16,
                                   draws=3072,head=price["head"]*16,work=price["total"]*16))
        bs=[c for c in events if c["cell"]==cell]
        fs=[z for z in images if z["cell"]==cell]
        assert len(bs)==96 and [z["i"] for z in fs]==list(range(12))
        assert sum(c["work"] for c in bs)==sum(z["work"] for z in fs)
        train=base.totals(tr,("work","paid","pad","queries","targets","head","seconds"))
        train.update(peak=max((c["peak"] for c in tr),default=0),updates=n,
                     max_rss=max((c["rss"] for c in tr),default=0))
        draw=base.totals(fs,("work","paid","projections","draws","head","frame_bytes"))
        draw.update(peak=max(c["peak"] for c in bs),max_rss=max(c["rss"] for c in bs),
                    **base.totals(bs,base.TIMES),
                    **base.totals(batches,("decode_s","route_s","save_verify_s","audit_inclusive_s")))
        draw["setup_s"]=sum(x["setup_s"] for x in batches) if "setup_s" in batches[0] else None
        charges[cell]=dict(train=train,draw=draw,delivery=train["work"]+draw["work"])
        print("closed",cell,train["work"],draw["work"],draw["peak"],flush=True)
    for name,table in [("steps",steps),("calls",events),("images",images)]:
        write_rows(out/(name+".csv"),table)
    x,y=charges["trip75"],charges["med12"]
    assert max(abs(z["train"]["work"]-2**36) for z in (x,y))<=.05*2**36
    assert abs(x["train"]["work"]-y["train"]["work"])<=.05*2**36
    gates=dict(peak=x["draw"]["peak"]<=y["draw"]["peak"],train_peak=x["train"]["peak"]<=y["train"]["peak"],
               delivery=x["delivery"]<=y["delivery"],request=x["draw"]["work"]<=.95*y["draw"]["work"])
    save(out/"bill.json",dict(cells=charges,gates=gates,denominator=len(images),failed=0,
          files={q:sha(out/(q+".csv")) for q in ("steps","calls","images")},formal=False))
    return gates,images


def statistics(h,f,y,labels,rw,gw):
    # All five contrasts, including the paired interaction, use the same draws as the prior MED pilot.
    effects={
        "D0":{"trip0":1,"med0":-1}, "Dend":{"trip75":1,"med12":-1},
        "D12":{"trip12":1,"med12":-1}, "med_gain":{"med12":1,"med0":-1},
        "trip_gain":{"trip75":1,"trip0":-1},"bridge_gain":{"trip12":1,"trip0":-1},
        "I":{"trip75":1,"med12":-1,"trip0":-1,"med0":1},
        "I12":{"trip12":1,"med12":-1,"trip0":-1,"med0":1},"extra":{"trip75":1,"trip12":-1}}
    results,dist={},{}
    for name,w in effects.items():
        assert sum(w.values())==0
        def estimate(omit=None,cls=None):
            return sum(a*h.mmd(f[c] if omit is None else np.delete(f[c],omit,0),
                               y if cls is None else y[labels!=cls]) for c,a in w.items())
        value=estimate()
        within=sum(a*h.kernel(f[c],f[c]) for c,a in w.items())
        cross=sum(a*h.kernel(f[c],y) for c,a in w.items())
        reps=h.sampled_effect(within,cross,gw,rw)
        assert abs(value-((within.sum()-within.trace())/132-2*cross.mean()))<1e-10
        limits=2*value-np.quantile(reps,[.975,.025])
        results[name]=dict(contrast=w,estimate=value,basic95=limits.tolist(),
                           leave_image=[estimate(omit=j) for j in range(12)],
                           leave_class=[estimate(cls=j) for j in range(10)])
        dist[name]=reps
        print(name,value,limits,flush=True)
    np.testing.assert_allclose(dist["I"],dist["I12"]+dist["extra"],atol=2e-12,rtol=0)
    return results,dist


@torch.inference_mode()
def run(out):
    cfg,_=locked(out)
    gates,images=account(out,cfg)
    import cifar10_fm_hilbert_rgb as h
    _,ref,labels,roles=h.bit.truth()
    assert read(N/"lock.json")["roles"]==roles["fit"]+roles["seen_diagnostic"]
    assert ref.shape==(20,32,32,3) and np.array_equal(np.bincount(labels),[2]*10)
    assets=read(h.study.OLD/"inputs-lock.json")["feature_assets"]
    for name,key in assets.items():
        natural.check_saved(h.ASSET/name,key)
    radius=read(h.bit.QC/"qualification.json")["coverage"]["radius"]
    assert radius==read(N/"score.json")["radius"]
    guard()
    model,processor=h.meter.model_assets()
    y=h.meter.features(ref,model,processor)
    features,metric,coverage,hits={},{},{},[]
    rng=np.random.default_rng(291203047)
    rw=h.frequencies(rng,labels,1999)
    gw=h.frequencies(rng,np.zeros(12),1999)
    with np.load(N/"features.npz") as cache:
        for k,v in {"ref":y,"labels":labels,"rw":rw,"gw":gw}.items():
            np.testing.assert_array_equal(v,cache[k])
        for cell in CELLS:
            guard()
            root,arm=folder(out,cell)
            data=[natural.fresh_pixels(root,arm,i) for i in range(12)]
            f=h.meter.features(np.stack(data),model,processor)
            assert f.shape==(12,192)
            if arm=="med":
                np.testing.assert_array_equal(f,cache[cell])
            features[cell]=f
            metric[cell]=float(h.mmd(f,y))
            cover=h.meter.cover(f,y,radius)
            coverage[cell]=cover
            obs=[x for x in images if x["cell"]==cell]
            for i,item in enumerate(obs):
                assert net.digest(data[i])==item["rgb"]
                hits.append(dict(cell=cell,i=i,key=item["identity"],hash=item["rgb"],
                    ref=cover["nearest_slots"][i],distance=cover["nearest_distances"][i],
                    accepted=cover["accepted"][i]))
            print(cell,metric[cell],cover["covered"],cover["supported"],flush=True)
    stats,dist=statistics(h,features,y,labels,rw,gw)
    net.archive(out/"features.npz",dict(**features,ref=y,labels=labels,rw=rw,gw=gw,**dist))
    write_rows(out/"hits.csv",hits)
    d,i=stats["Dend"],stats["I"]
    gates.update(absolute=d["estimate"]<=-.1,absolute_upper=d["basic95"][1]<0,
                 coverage=coverage["trip75"]["covered"]>=coverage["med12"]["covered"],
                 increment=i["estimate"]<=-.1,increment_upper=i["basic95"][1]<0)
    save(out/"score.json",dict(scores=metric,coverage=coverage,radius=radius,effects=stats,
         seed=291203047,draws=1999,denominator=12,ref=20,train_seed=291203,
         gates=gates,nominate=all(gates.values()),formal=False,assets=assets,
         ref_rgb=roles["seen_diagnostic"],features=sha(out/"features.npz"),bill=sha(out/"bill.json")))
    print(gates)
