"""Read-only supplementary checks for the single-seed same-pixel MED pilot."""
from pathlib import Path
from io import BytesIO
import psutil

if __name__=="__main__":
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)

import numpy as np
import torch
from cifar10_med_triplet_flow import (CELLS,base,natural,flow,net,guard,folder,locked,read,
                                     sha,save,rows,write_rows,T,N,P,samples)
from cifar10_med_triplet_flow_diagnosis import channels,state_reader
from cifar10_med_triplet_net import trip_batch

FIELDS=("G","R_minus_G","B_minus_G")


def verify_training_visibility(out,lock):
    """Change unavailable RGB pixels, before causal coding. Also change a last visible pixel."""
    report=[]
    plans=list(lock["plan"])
    dev=rows(out/"dev_roles.csv")
    for d in range(10):
        group=dev[2*d:2*d+2]
        plans.append(dict(step=40+d,pair=[int(x["i"]) for x in group],
             bands=[int(x["k"]) for x in group],seeds=[int(x["seed"]) for x in group],
             path=str(T/"states"/f"{40+d}.trip.npz")))
    prior=np.frombuffer((P/"med.prior").read_bytes(),dtype="<u4").cumsum(dtype=np.int64)
    for b,plan in enumerate(plans):
        guard()
        datapair=samples(Path(plan["path"]))
        side=None
        if b<12 or b>=75:
            side=samples(T/"states"/(str(plan["step"])+".med.npz"))
        for j,(idx,k,seed) in enumerate(zip(plan["pair"],plan["bands"],plan["seeds"],strict=True)):
            s=datapair[j]
            first=192*k
            stream=(T/"wire"/f"{idx}.trip").read_bytes()
            rgb=np.frombuffer(next(base.read_archive(BytesIO(stream))),np.uint8).reshape(32,32,3)
            def build(pic):
                raw=base.pack.scan(base.med.residual(pic,"med"))
                u=np.random.default_rng([seed,k,0,0]).random(3072)
                values=np.concatenate((raw[:first],np.floor(256*u[first:first+192]),
                           np.searchsorted(prior,u[first+192:]*prior[-1],side="right")))
                return values.astype("u2"),np.asarray(raw)
            before,original=build(rgb)
            np.testing.assert_array_equal(before,s["x"].ravel())
            assert np.array_equal(original[first:first+192],s["targets"][:,1])
            if side:
                assert np.array_equal(before,side[j]["x"])
                assert np.array_equal(s["targets"],side[j]["targets"])
                assert np.array_equal(s["mark"].repeat(3),side[j]["mark"])
            alt=rgb.copy()
            alt[k*2:]^=np.uint8(255)
            after,res=build(alt)
            assert np.array_equal(before,after)
            changes=int((res[first:first+192]!=original[first:first+192]).sum())
            assert changes>0
            delta=None
            if k:
                # Last legal pixel is x=31 on the previous row. Only one known R-G changes.
                alt2=rgb.copy()
                alt2[k*2-1,31,0]^=1
                alt_input,_=build(alt2)
                delta=np.flatnonzero(alt_input!=before).tolist()
                assert delta==[first-2]
            report.append(dict(role="fit" if b<75 else "dev",step=plan["step"],member=j,
                 index=idx,k=k,visible=first,seed=seed,changed_unseen_rgb=3072-first,
                 changed_labels=changes,changed_unseen_input=0,changed_known_input=int(bool(k)),
                 last_changed_slot=delta[0] if k else None,equal_literal=int(side is not None)))
    assert len(report)==170
    write_rows(out/"source_intervention.csv",report)
    return dict(cases=len(report),seen_test=sum(r["changed_known_input"] for r in report),
                changed_targets=sum(r["changed_labels"] for r in report),
                common_literal=sum(r["equal_literal"] for r in report))


def local_coupling(out,cfg):
    """A one-band intervention. Never continue it to a changed image or include it in scoring."""
    actions=[]
    for cell in CELLS:
        root,arm=folder(out,cell)
        for i,key in enumerate(cfg["roster"]):
            guard()
            with np.load(root/f"{i}.{arm}.npz") as data:
                for k in range(16):
                    act=data[f"{k}_chosen"]
                    logits=data[f"{k}_scores"].astype("f8")
                    x=logits-logits.max(1,keepdims=True)
                    weights=np.exp(x)
                    cum=weights.cumsum(1)
                    z=cum[:,[-1]]
                    p=weights/z
                    assert np.max(np.abs(p.sum(1)-1))<1e-12
                    u=act[:,4].copy()
                    orig=act[:,3].astype(int)
                    assert np.array_equal(orig,(cum<=u[:,None]*z).sum(1))
                    idx=np.arange(0,192,3)
                    change=(orig[idx]+1)%256
                    u[idx]=(cum[idx,change]-.5*weights[idx,change])/z[idx,0]
                    assert np.all((u>0)&(u<1))
                    got=(cum<=u[:,None]*z).sum(1)
                    assert np.array_equal(got[idx],change)
                    assert np.array_equal(got.reshape(-1,3)[:,1:],orig.reshape(-1,3)[:,1:])
                    # Exercise actual sampling primitives with the same three slices and counterfactual u.
                    loc=np.arange(256)
                    check=np.array([base.draw.draw(row,loc,v)[0] for row,v in zip(logits,u,strict=True)])
                    assert np.array_equal(check,got)
                    joint=p.reshape(64,3,256).sum(axis=-1).prod(axis=-1)
                    assert np.allclose(joint,1,rtol=0,atol=1e-12)
                    # A flattened 768-way softmax would not legally normalize any single lane.
                    flat=logits.reshape(64,768)
                    bad=np.exp(flat-flat.max(1,keepdims=True))
                    bad/=bad.sum(axis=1,keepdims=True)
                    wrong=bad.reshape(64,3,256).sum(axis=2)
                    assert float(wrong.max())<1
                    if k<15:
                        prefix=np.concatenate((np.asarray(data[f"{k}_x"]).ravel()[:k*192],got))
                        next_input=data[f"{k+1}_x"].ravel()
                        trial=next_input.copy()
                        trial[:len(prefix)]=prefix
                        assert np.array_equal(np.flatnonzero(trial!=next_input),k*192+idx)
                    else:
                        assert k==15
                    actions.append(dict(cell=cell,i=i,k=k,changed_u=64,changed_G=64,changed_red_blue=0,
                         next_prefix_changes=64 if k<15 else None,independent_draws=len(u),
                         max_norm_error=float(np.max(np.abs(joint-1))),
                         wrong_min=float(wrong.min()),wrong_max=float(wrong.max()),
                         margin=float(np.minimum(act[:,4]-act[:,5],act[:,6]-act[:,4]).min()),
                         sampled_zero=int((orig==0).sum()),expected_zero=float(p[:,0].sum()),
                         entropy_nats=float(-(p*np.log(p)).sum()/192)))
    assert len(actions)==960
    write_rows(out/"channel_intervention.csv",actions)
    return dict(steps=len(actions),changed_G=len(actions)*64,changed_others=0,
          tested_prefixes=sum(x["k"]<15 for x in actions),
          max_norm=max(x["max_norm_error"] for x in actions),
          wrong_min=min(x["wrong_min"] for x in actions),
          wrong_max=max(x["wrong_max"] for x in actions),min_margin=min(x["margin"] for x in actions))


@torch.no_grad()
def dispatch_test(out,cfg):
    # Positive test for the data collection path, using a small non-scoring probe only.
    _,m,_=state_reader(out,cfg,"trip75")
    vals=samples(T/"states/0.trip.npz")
    data=list(trip_batch(vals))
    data=tuple(x[:,:8] for x in data[:-1])+(data[-1],)
    conditions={}
    for label,context in [("inference_mode",torch.inference_mode),("no_grad",torch.no_grad)]:
        log=net.Ledger()
        with context(),log:
            y=flow.forward(m,*data)
        conditions[label]=dict(logits=net.digest(y.numpy()),matrices=len(log.mats),
                     operators=[h["op"] for h in log.history],accepted=len(log.mats)==7)
    assert conditions["no_grad"]["accepted"]
    return conditions


def law(out,cfg,lock):
    x=verify_training_visibility(out,lock)
    y=local_coupling(out,cfg)
    paths=dispatch_test(out,cfg)
    print(x,y,[(k,v["matrices"]) for k,v in paths.items()],flush=True)
    save(out/"law.json",dict(visibility=x,channel=y,dispatch=paths,additional_images=0))

def actual_residual(f,source):
    # Independent scalar encoder and decoder binding. Coordinates are 2x2 row blocks.
    wire=f.read_bytes()
    rgb,=base.read_archive(BytesIO(wire))
    assert base.digest(rgb)==source
    v=np.frombuffer(rgb,np.uint8).reshape(32,32,3).astype(int)
    g=v[:,:,1]
    colour=np.stack((g,v[:,:,0]-g,v[:,:,2]-g),-1)%256
    left=np.zeros_like(colour)
    left[:,1:]=colour[:,:-1]
    up=np.zeros_like(colour)
    up[1:]=colour[:-1]
    diag=np.zeros_like(colour)
    diag[1:,1:]=colour[:-1,:-1]
    guess=np.sort(np.stack([left,up,left+up-diag]),axis=0)[1]
    guess[:,0]=0
    guess[0]=left[0]
    residual=((colour-guess)%256).reshape(16,2,16,2,3).transpose(0,2,1,3,4)
    physical=residual.astype("u1").ravel()
    assert physical.tobytes()==wire[14:]
    return physical


def relabel(out,wires):
    """Recover the three transformed colour lanes from source and archived logits, without a model call."""
    old=read(out/"dev_ce.json")
    assert sha(out/"dev_logits.npz")==old["scores"]
    results={}
    report=[]
    info=rows(out/"dev_roles.csv")
    widths=np.array([int(d["k"]) for d in info])
    with np.load(out/"dev_logits.npz") as raw:
        y=np.stack([wires[int(d["i"])].reshape(16,64,3)[k] for d,k in zip(info,widths,strict=True)])
        assert np.array_equal(y,raw["labels"])
        pred={}
        for cell in ("prior",*CELLS):
            if cell=="prior":
                prior=np.bincount(wires[:80].ravel(),minlength=256)+1
                prior=prior/prior.sum()
                assert np.array_equal(prior,raw["prior"])
                pred[cell]=-np.log(prior[y])
            else:
                x=raw[cell].astype("f8")
                z=np.logaddexp.reduce(x,axis=-1)
                pred[cell]=z-np.take_along_axis(x,y[...,None],axis=-1)[...,0]
            np.testing.assert_allclose(raw["nll_"+cell],pred[cell],atol=3e-13,rtol=0)
        for nm,e in read(out/"score.json")["effects"].items():
            pred[nm]=sum(w*pred[k] for k,w in e["contrast"].items())
        for tag in ("med12","trip12","trip75"):
            pred[tag+"_minus_prior"]=pred[tag]-pred["prior"]
        assert set(pred)==set(old["groups"])
        for nm,loss in pred.items():
            rec=channels(loss,y)
            origin=old["groups"][nm]
            for c,previous in zip(FIELDS,("r","g","b"),strict=True):
                suffix=c if "ce_"+c in origin else previous
                assert abs(rec["ce_"+c]-origin["ce_"+suffix])<1e-12
            assert abs(rec["ce_all"]-origin["ce_all"])<1e-12
            for i,d in enumerate(info):
                report.append(dict(cell=nm,i=d["i"],k=d["k"],**channels(loss[i],y[i])))
            per_image=loss.mean((1,2))
            rec.update(negative=int((per_image<0).sum()),images=len(per_image),
                       min=float(per_image.min()),max=float(per_image.max()))
            results[nm]=rec
    write_rows(out/"dev_lanes.csv",report)
    save(out/"dev_lanes.json",dict(order=list(FIELDS),groups=results,source=sha(out/"dev_ce.json")))
    print("Verified G, R-G and B-G, real losses and labels",len(report))


def groups(model):
    v=model.head.out_features
    data={}
    for name,p in model.named_parameters():
        x=p.detach().numpy().copy()
        group="embedding" if name.startswith("embedding.") else "trunk"
        if name.startswith("head."):
            for i,buf in enumerate(np.split(x,v//256)):
                g=FIELDS[i] if v==768 else "shared"
                data.setdefault("head_"+g,[]).append(buf.ravel())
        else:
            data.setdefault(group,[]).append(x.ravel())
    return {k:np.concatenate(bufs) for k,bufs in data.items()}


def parameters(out,cfg):
    grouped={}
    first={}
    profile=[]
    for cell in CELLS:
        _,m,proof=state_reader(out,cfg,cell)
        parts=groups(m)
        grouped[cell]=parts
        assert sum(d.size for d in parts.values())==sum(x.numel() for x in m.parameters())
        if cell.endswith("0"):
            first[cell]=dict(embedding=m.embedding.weight.detach().numpy().copy()
                  if cell=="med0" else torch.cat([x.weight for x in m.embedding.lanes],1).numpy().copy())
        zero="trip0" if cell.startswith("trip") else "med0"
        for name,v in parts.items():
            ref=grouped[zero][name]
            delta=v.astype("f8")-ref
            profile.append(dict(cell=cell,group=name,count=v.size,bytes=v.nbytes,
                unchanged=int(np.sum(delta==0)),rms_delta=float(np.sqrt((delta**2).mean())),
                l2_delta=float(np.linalg.norm(delta)),initial_l2=float(np.linalg.norm(ref.astype("f8"))),
                relative_l2=float(np.linalg.norm(delta)/np.linalg.norm(ref.astype("f8"))),
                from12_l2=float(np.linalg.norm(v.astype("f8")-grouped["trip12"][name])) if cell=="trip75" else "",
                bound=proof,digest=net.digest(v)))
    assert np.array_equal(grouped["med0"]["trunk"],grouped["trip0"]["trunk"])
    assert np.array_equal(first["med0"]["embedding"],first["trip0"]["embedding"])
    assert np.array_equal(grouped["med0"]["head_shared"],grouped["trip0"]["head_G"])
    assert all(not np.array_equal(grouped["med0"]["head_shared"],grouped["trip0"]["head_"+k])
               for k in FIELDS[1:])
    write_rows(out/"parameter_change.csv",profile)
    return {cell:sum(z.size for z in g.values()) for cell,g in grouped.items()}


def exposure(out,cfg,lock):
    ids=read(N/"lock.json")["roles"]
    wires=np.stack([actual_residual(T/"wire"/f"{i}.trip",key) for i,key in enumerate(ids)])
    assert wires.shape==(100,3072)
    relabel(out,wires)
    parts=parameters(out,cfg)
    detail=[]
    overview={}
    stats=[]
    pairmap={}
    for arm,root in (("med",N),("trip",out)):
        tr=read(root/"training.json")["arms"][arm]
        occupied=np.zeros((80,3072),int)
        for j,rec in enumerate(tr["trace"]):
            guard()
            plan=lock["plan"][j]
            assert plan["pair"]==rec["pair"] and plan["bands"]==rec["k"]
            path=root/"train"/rec["capture"]
            assert sha(path)==rec["capture_hash"]
            with np.load(path,allow_pickle=False) as z:
                coords=z["coords"]
                if j<12:
                    if arm=="med":
                        pairmap[j]=coords
                    assert np.array_equal(coords,pairmap[j])
                logits=z["scores"].astype("f8")
                targets=coords[:,2].astype(int)
                ce=np.logaddexp.reduce(logits,axis=1)-logits[np.arange(384),targets]
                assert abs(float(ce.mean())-rec["loss"])<2e-6
                for lane,name in enumerate(FIELDS):
                    offset=lane*256 if arm=="trip" else 0
                    grads=z["grad.head.weight"][offset:offset+256]
                    bias=z["grad.head.bias"][offset:offset+256]
                    stats.append(dict(arm=arm,update=j+1,lane=name,shared_head=int(arm=="med"),
                         targets=128,ce=ce[lane::3].mean(),zero=int((targets[lane::3]==0).sum()),
                         gradient_rows=int((grads!=0).any(1).sum()),bias_sum=float(bias.sum(dtype="f8")),
                         norm=float(np.linalg.norm(grads.astype("f8")))))
                for member,(image,k) in enumerate(zip(plan["pair"],plan["bands"],strict=True)):
                    active=coords[coords[:,0]==member]
                    assert 0<=image<80 and active.shape==(192,4)
                    loc=np.arange(192*k,192*(k+1))
                    assert np.array_equal(loc,active[:,1]) and np.array_equal(wires[image,loc],active[:,2])
                    new=int((occupied[image,loc]==0).sum())
                    first=int(not occupied[image].any())
                    occupied[image,loc]+=1
                    detail.append(dict(arm=arm,update=j+1,j=member,i=image,image_hash=ids[image],
                        k=k,seed=plan["seeds"][member],visible=int(loc[0]),new_image=first,
                        new_bytes=new,repeated=192-new,labels=net.digest(wires[image,loc])))
            if j+1 in {12,75}:
                cell=arm+str(j+1)
                r=[x for x in detail if x["arm"]==arm]
                unique=int((occupied!=0).sum())
                assert unique==sum(x["new_bytes"] for x in r)
                overview[cell]=dict(images=sum(x["new_image"] for x in r),exposures=len(r),
                    supervised=int(occupied.sum()),unique=unique,repeated=int(occupied.sum())-unique,
                    visible=sum(x["visible"] for x in r),bands=np.bincount([x["k"] for x in r],minlength=16).tolist(),
                    prior_queries=len(r)*192,fit_source_symbols=80*3072,
                    source_fraction=unique/(80*3072))
    assert overview["med12"]==overview["trip12"]
    write_rows(out/"exposure_by_image.csv",detail)
    write_rows(out/"training_lanes.csv",stats)
    save(out/"exposure.json",dict(parameters=parts,by_cell=overview,first12=12,seed=291203))
    print(parts,overview)


def breakdown(out,cfg):
    """Decompose actual dispatch events, including initialized and hinge checkpoints."""
    account=read(out/"bill.json")["cells"]
    costs=[]
    shape=[]
    for cell in CELLS:
        root,arm=folder(out,cell)
        L,V=(1024,768) if arm=="trip" else (3072,256)
        npairs=account[cell]["train"]["updates"]
        ledger=read((N if arm=="med" else out)/"training.json")["arms"][arm]["trace"][:npairs]
        calls=[row for b in range(6) for row in read(root/f"{b}.{arm}.json")["calls"]]
        for stage,records,backprop in (("train",ledger,True),("draw",calls,False)):
            if not records:
                continue
            sums={q:0 for q in base.PARTS if q!="total"}
            actual=account[cell][stage]
            stats={"forward":0,"backward":0}
            observed={}
            for event in records:
                assert event["active_shape"]==[2,L,V]
                for z in event["matrices"]:
                    x,y,res=z["x"],z["y"],z["z"]
                    assert len(x)==len(y)==len(res) and x[:-2]==y[:-2]==res[:-2]
                    assert x[-1]==y[-2] and x[-2]==res[-2] and y[-1]==res[-1]
                    flops=int(np.prod(res))*x[-1]*2
                    assert flops==z["flop"]
                    sums[z["section"]]+=flops
                    stats[z["phase"]]+=flops
                    key=(z["section"],z["phase"],z["op"],str(x),str(y),str(res),flops)
                    observed[key]=observed.get(key,0)+1
            assert sum(stats.values())==sum(sums.values())==actual["work"]
            assert stats["backward"]==stats["forward"]*(2 if backprop else 0)
            assert max(v["peak"] for v in records)==actual["peak"]
            for key,count in observed.items():
                shape.append(dict(cell=cell,stage=stage,section=key[0],phase=key[1],
                         operator=key[2],x=key[3],y=key[4],z=key[5],flop=key[6],
                         count=count,total=count*key[6]))
            # Element counts, not another estimate of wall time or peak.
            costs.append(dict(cell=cell,stage=stage,B2=len(records),L=L,V=V,pad=0,
                head_scores=2*L*V*len(records),active_scores=384*256*len(records),
                decisions=384*len(records),attention_scores=2*L**2*len(records),
                active_hidden=2*L*24*len(records),active_mlp=2*L*96*len(records),
                adam_parameter_visits=sum(p["count"] for p in parameters_table(out,cell))*len(records)
                                       if backprop else 0,
                total=actual["work"],peak=actual["peak"],rss=actual["max_rss"],**stats,**sums))
    write_rows(out/"dispatch_shapes.csv",shape)
    write_rows(out/"matrix_sections.csv",costs)
    audit=out.parent/"audit"
    verify=rows(audit/"summary.csv")
    assert len(verify)==5
    for x in verify:
        z=account[x["arm"]]
        for k,ref in {"train":z["train"]["work"],"train_head":z["train"]["head"],
                      "train_peak":z["train"]["peak"],"labels":z["train"]["targets"],
                      "inference":z["draw"]["work"],"inference_head":z["draw"]["head"],
                      "inference_peak":z["draw"]["peak"],"sum":z["delivery"]}.items():
            assert int(x[k])==ref
    return len(shape)


def parameters_table(out,cell):
    return [dict(count=int(d["count"])) for d in rows(out/"parameter_change.csv") if d["cell"]==cell]


def reconcile(out,cfg,lock):
    """No alternative scoring. The decomposition is an identity on the same U statistic."""
    count=breakdown(out,cfg)
    result=read(out/"score.json")
    assert result["features"]==sha(out/"features.npz") and result["bill"]==sha(out/"bill.json")
    audit=out.parent/"audit"
    maxerr=0.
    distances=[]
    summary={}
    parts={}
    with (np.load(out/"features.npz") as ours,np.load(audit/"vectors.npz") as comp,
          np.load(audit/"bootstrap.npz") as verify):
        for k in (*CELLS,"ref","labels"):
            np.testing.assert_array_equal(ours[k],comp[k])
        for key,idx in [("gw","gen_idx"),("rw","ref_idx")]:
            n=ours[key].shape[-1]
            s=np.stack([np.bincount(i,minlength=n) for i in verify[idx]])
            np.testing.assert_array_equal(s,ours[key])
        ref=ours["ref"]
        yy=(1+ref@ref.T/192)**3
        ref_within=float((yy.sum()-yy.trace())/380)
        for cell in CELLS:
            x=ours[cell]
            xx=(1+x@x.T/192)**3
            xy=(1+x@ref.T/192)**3
            self_u=float((xx.sum()-xx.trace())/132)
            ref_terms=-2*xy.mean(axis=0)
            score=self_u+ref_within+ref_terms.mean()
            assert abs(score-result["scores"][cell])<1e-12
            assert abs(score-verify[cell][0])<1e-12
            d=np.linalg.norm(x[:,None]-ref[None],axis=-1)
            idx=d.argsort(1)[:,:2]
            accepted=d.min(axis=1)<=result["radius"]
            covered=np.unique(idx[accepted,0]).tolist()
            assert covered==result["coverage"][cell]["covered_slots"]
            for i,(top,other) in enumerate(idx):
                distances.append(dict(cell=cell,i=i,key=cfg["roster"][i]["identity"],top=int(top),
                    next=int(other),nearest=d[i,top],second=d[i,other],gap=d[i,other]-d[i,top],
                    radius_margin=result["radius"]-d[i,top],accepted=bool(accepted[i])))
            parts[cell]=dict(self_u=self_u,ref_u=ref_within,cross=float(ref_terms.mean()),
                reference_terms=ref_terms.tolist(),nearest=float(d.min(1).mean()),score=score)
        shared={d["top"] for d in distances}
        for name,q in result["effects"].items():
            w=q["contrast"]
            self_term=sum(c*parts[k]["self_u"] for k,c in w.items())
            per_ref=sum(c*np.array(parts[k]["reference_terms"]) for k,c in w.items())
            mean=float(per_ref.mean())
            assert abs(self_term+mean-q["estimate"])<1e-12
            leave=self_term+(per_ref.sum()-per_ref)/(len(per_ref)-1)
            remove_all=[float(self_term+np.delete(per_ref,list(shared)).mean())] if len(shared)<20 else []
            if name in verify:
                cmp=verify[name]
            else:
                cmp=sum(c*verify[k] for k,c in w.items())
            delta=np.max(np.abs(cmp-np.r_[q["estimate"],ours[name],q["leave_image"],q["leave_class"]]))
            assert delta<1e-11
            maxerr=max(maxerr,float(delta))
            summary[name]=dict(estimate=q["estimate"],self_term=self_term,cross_term=mean,
                leave_reference=leave.tolist(),leave_most_selected=remove_all,leave_identity=q["leave_image"],
                leave_class=q["leave_class"],max_boot_and_drop_error=float(delta))
    write_rows(out/"nearest_two.csv",distances)
    save(out/"agreement.json",dict(vectors_exact=True,bootstrap_ids_exact=True,
         effects=summary,terms=parts,max_stat_error=maxerr,nearest=sorted(shared),shape_rows=count,
         independent={x:sha(audit/x) for x in ("summary.csv","vectors.npz","bootstrap.npz")}))
    print("Audit max discrepancy",maxerr,"matrix rows",count,flush=True)
    for k in ("Dend","I","I12","extra"):
        print(k,summary[k]["self_term"],summary[k]["cross_term"],summary[k]["leave_most_selected"])


def paired_components(out):
    # Use original indices: rows are samples, not new independent training repetitions.
    report={}
    distribution={}
    with np.load(out/"features.npz") as bank:
        y=bank["ref"]
        w=bank["gw"]
        r=bank["rw"]
        assert w.shape==(1999,12) and r.shape==(1999,20)
        assert np.all(w.sum(1)==12) and np.all(r.sum(1)==20)
        for name,spec in read(out/"score.json")["effects"].items():
            def combo(other):
                return sum(a*((1+bank[c]@(bank[c] if other is None else other).T/192)**3)
                           for c,a in spec["contrast"].items())
            xx=combo(None)
            xy=combo(y)
            # Unbiased estimate excludes the same sampled slot twice.
            inside=(np.einsum("ai,ij,aj->a",w,xx,w)-w@np.diag(xx))/132
            across=-2*np.einsum("ai,ij,aj->a",w,xy,r)/240
            u=(xx.sum()-xx.trace())/132
            v=-2*xy.mean()
            assert abs(u+v-spec["estimate"])<1e-11
            np.testing.assert_allclose(inside+across,bank[name],rtol=0,atol=1e-11)
            cv=np.cov(inside,across,ddof=1)
            std=bank[name].std(ddof=1)
            assert abs(cv.sum()-std**2)<1e-11
            def basic(sample,point):
                return (2*point-np.quantile(sample,[.975,.025])).tolist()
            generated=inside-2*(w@xy.mean(1))/12
            reference=u-2*(r@xy.mean(0))/20
            report[name]=dict(self_u=u,cross=v,self_basic95=basic(inside,u),cross_basic95=basic(across,v),
                covariance=cv.tolist(),both_sd=std,identity_sd=generated.std(ddof=1),
                reference_sd=reference.std(ddof=1),both_basic95=basic(inside+across,u+v))
            distribution[name]=np.stack((inside,across,generated,reference),axis=1)
    net.archive(out/"paired_components.npz",distribution)
    save(out/"paired_components.json",dict(effects=report,axes=["within","cross","resample_id","resample_ref"],
         feature_source=sha(out/"features.npz"),confirmatory=False))
    print("I decomposition",report["I"])


def permutation_identity(out):
    """Average over all within-band permutations analytically. Keep same label marginals."""
    data=[]
    raw={}
    summary={}
    roles=rows(out/"dev_roles.csv")
    with np.load(out/"dev_logits.npz") as bank:
        y=bank["labels"].astype(int)
        for tag in (*CELLS,"prior"):
            if tag=="prior":
                scores=np.broadcast_to(np.log(bank["prior"]),(20,64,3,256))
            else:
                scores=bank[tag].astype("f8")
            neg=np.logaddexp.reduce(scores,axis=-1,keepdims=True)-scores
            real=bank["nll_"+tag]
            expected=np.empty_like(real)
            for i in range(20):
                for j,lane in enumerate(FIELDS):
                    labels=y[i,:,j]
                    all_pairs=neg[i,:,j,:][:,labels]
                    assert all_pairs.shape==(64,64)
                    np.testing.assert_allclose(np.diag(all_pairs),real[i,:,j],rtol=0,atol=1e-12)
                    expected[i,:,j]=all_pairs.mean(0)
                    # The same average via the per-image histogram.
                    hist=np.bincount(labels,minlength=256)/64
                    assert abs((neg[i,:,j,:]@hist).mean()-all_pairs.mean())<1e-12
                    term=all_pairs.mean()-np.diag(all_pairs).mean()
                    data.append(dict(cell=tag,index=roles[i]["i"],k=roles[i]["k"],lane=lane,
                                      cross=all_pairs.mean(),real=np.diag(all_pairs).mean(),
                                      alignment=term,matched=64,crossed=4096))
            raw[tag]=np.stack((real,expected,expected-real))
        assert abs(raw["prior"][2]).max()<1e-12
        for name,spec in read(out/"score.json")["effects"].items():
            raw[name]=sum(v*raw[c] for c,v in spec["contrast"].items())
        for name,values in raw.items():
            real,cross,align=values
            x=align.mean((1,2))
            summary[name]=dict(real=float(real.mean()),cross=float(cross.mean()),aligned=float(align.mean()),
                 by_lane=align.mean((0,1)).tolist(),per_image=x.tolist(),positive=int((x>1e-12).sum()))
            assert abs(real.mean()-cross.mean()+align.mean())<1e-12
        np.testing.assert_allclose(raw["I12"]+raw["extra"],raw["I"],rtol=0,atol=1e-12)
    write_rows(out/"matched_labels.csv",data)
    net.archive(out/"matched_labels.npz",raw)
    save(out/"matched_labels.json",dict(order=list(FIELDS),axes=["actual","expectation","alignment"],
         source=sha(out/"dev_logits.npz"),confirmatory=False,groups=summary))
    print("true, permuted, alignment",[(k,d["real"],d["cross"],d["aligned"]) for k,d in summary.items() if k in CELLS])


def interpret(out,cfg,lock):
    natural.check_saved(out.parent/"interpretation.md","a79111c059c5f317043110a369557a25ffb11b961c7016e1a0998ee2676cb608")
    paired_components(out)
    permutation_identity(out)

if __name__=="__main__":
    out,phase=base.setup()
    cfg,lock=locked(out)
    natural.check_saved(out.parent/"supplement.md","8fee1691998c51a734e2957ba8e59a4528a78f5f0dbd62954bf79e435e254fe2")
    functions={"exposure":exposure,"law":law,"reconcile":reconcile,"interpret":interpret}
    functions[phase](out,cfg,lock)
