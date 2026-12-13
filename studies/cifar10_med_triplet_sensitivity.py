"""Frozen follow-up analyses on already saved outputs or labeled diagnostic prefixes."""
from pathlib import Path
import numpy as np
import torch
from cifar10_med_triplet_replica import (
    DATA, INIT, CELLS, PREV, P, SPEC, base, net, natural, old, flow, tm,
    sha, read, save, write_rows, guard)
from cifar10_med_triplet_followup import load
from cifar10_med_triplet_consistency import arm_step
from cifar10_med_triplet_flow_verify import (
    groups, paired_components, verify_training_visibility, permutation_identity)
from cifar10_med_triplet_flow_diagnosis import prepare_dev, channels


def basic(value,draws):
    return (2*value-np.quantile(draws,[.975,.025])).tolist()


def retain(slot,dist,radius):
    sub=dist.copy()
    sub[:,slot]=np.inf
    ix=np.argmin(sub,axis=1)
    keep=ix[sub.min(1)<=radius]
    return dict(accepted=len(keep),unique=len(set(keep)),nearest=ix.tolist())


def evaluate_seed(folder,seed):
    # Homologous features. The same finite gallery is used under both initializations.
    score=read(folder/"score.json")
    assert score["train_seed"]==seed and score["features"]==sha(folder/"features.npz")
    assert score["seed"]==291203047 and score["draws"]==1999
    with np.load(folder/"features.npz") as f:
        a={k:f[k] for k in f.files}
    y=a["ref"]
    dists={c:np.linalg.norm(a[c][:,None]-y[None],axis=2) for c in CELLS}
    nearest=[]
    for c,d in dists.items():
        order=np.argsort(d,axis=1,kind="stable")[:,:2]
        assert np.array_equal(order[:,0],score["coverage"][c]["nearest_slots"])
        for i,(j,k) in enumerate(order):
            nearest.append(dict(init=seed,cell=c,i=i,first=int(j),second=int(k),d1=d[i,j],d2=d[i,k],
                                margin=d[i,k]-d[i,j],accepted_after_drop=int(d[i,k]<=score["radius"])))
    common=int(np.argmax(np.bincount([p["first"] for p in nearest],minlength=20)))
    after={c:retain(common,d,score["radius"]) for c,d in dists.items()}
    parts=read(folder/"paired_components.json")["effects"]
    report={}
    leave=[]
    for name,p in score["effects"].items():
        coef=p["contrast"]
        # The reference-reference term cancels exactly in every signed contrast.
        xx=sum(v*(1+a[c]@a[c].T/192)**3 for c,v in coef.items())
        xy=sum(v*(1+a[c]@y.T/192)**3 for c,v in coef.items())
        within=(xx.sum()-xx.trace())/132
        per_ref=-2*xy.mean(0)
        self_score=within+per_ref.mean()
        np.testing.assert_allclose([within,per_ref.mean(),self_score],
            [parts[name]["self_u"],parts[name]["cross"],p["estimate"]],rtol=0,atol=1e-11)
        drop=within+(per_ref.sum()-per_ref)/19
        for j in range(20):
            leave.append(dict(init=seed,effect=name,j=j,role=score["ref_rgb"][j],class_id=int(a["labels"][j]),
                              nearest=int(j==common),term=per_ref[j],with_all=self_score,without=drop[j],
                              change=drop[j]-self_score))
        # Direct U statistic recomputed after excluding each generated key, without treating rows as i.i.d.
        omit_id=[]
        for i in range(12):
            mat=np.delete(np.delete(xx,i,axis=0),i,axis=1)
            omit_id.append(float((mat.sum()-mat.trace())/110-2*np.delete(xy,i,0).mean()))
        np.testing.assert_allclose(omit_id,p["leave_image"],rtol=0,atol=1e-11)
        cls=[float(within+per_ref[a["labels"]!=j].mean()) for j in range(10)]
        np.testing.assert_allclose(cls,p["leave_class"],rtol=0,atol=1e-11)
        report[name]=dict(value=p["estimate"],basic95=p["basic95"],drop_mode=float(drop[common]),
             refs=[float(drop.min()),float(drop.max())],ref_class=[min(cls),max(cls)],ids=[min(omit_id),max(omit_id)],
             within=parts[name]["self_u"],cross=parts[name]["cross"],within_ci=parts[name]["self_basic95"],
             cross_ci=parts[name]["cross_basic95"],id_sd=parts[name]["identity_sd"],
             ref_sd=parts[name]["reference_sd"],joint_sd=parts[name]["both_sd"])
    return dict(init=seed,top=common,top_count=sum(z["first"]==common for z in nearest),after_drop=after,
           original_scores=score["scores"],effects=report,passed=all(score["gates"].values())),a,leave,nearest


def compare(out,cfg,lock):
    paired_components(out)
    first,a,l1,n1=evaluate_seed(PREV,DATA)
    second,b,l2,n2=evaluate_seed(out,INIT)
    for key in ("ref","labels","gw","rw"):
        np.testing.assert_array_equal(a[key],b[key])
    assert read(PREV/"lock.json")["cfg"]["roster"]==cfg["roster"]
    assert read(PREV/"score.json")["ref_rgb"]==read(out/"score.json")["ref_rgb"]
    assert read(PREV/"score.json")["radius"]==read(out/"score.json")["radius"]
    write_rows(out/"drop_each_reference.csv",l1+l2)
    write_rows(out/"nearest_two.csv",n1+n2)
    deltas={}
    paired=[]
    for k,d in first["effects"].items():
        later=second["effects"][k]
        shift=later["value"]-d["value"]
        deltas[k]=dict(point=shift,interval=basic(shift,b[k]-a[k]),same_sign=bool(d["value"]*later["value"]>0))
        for i,x in [(DATA,d),(INIT,later)]:
            paired.append(dict(init=i,effect=k,**x))
    write_rows(out/"by_seed.csv",paired)
    identities=[]
    scores=[read(root/"score.json") for root in (PREV,out)]
    for i,r in enumerate(cfg["roster"]):
        for effect in first["effects"]:
            x,y=[s["effects"][effect]["leave_image"][i] for s in scores]
            identities.append(dict(omit=r["identity"],effect=effect,original=x,replica=y,shift=y-x))
    write_rows(out/"drop_each_identity.csv",identities)
    save(out/"comparison.json",dict(original=first,replica=second,change_conditional= deltas,
         repeated_images=12,shared_references=20,initializations=2,formal=False,
         both_pass=first["passed"] and second["passed"]))
    for s in [first,second]:
        print(s["init"],s["top_count"],s["top"],s["effects"]["I"])
    print("Conditional paired changes",deltas)


def weights(out,cfg,lock):
    traces=read(out/"training.json")["arms"]
    profile=[]
    baseline={}
    counts={}
    for c in CELLS:
        arm,n=arm_step(c)
        model,proof=load(out,cfg,arm,n)
        parts=groups(model)
        counts[c]=sum(v.size for v in parts.values())
        assert counts[c]==sum(x.numel() for x in model.parameters())
        if n==0:
            baseline[arm]=parts
        for k,value in parts.items():
            ref=baseline[arm][k].astype(float)
            delta=value.astype(float)-ref
            profile.append(dict(cell=c,group=k,count=value.size,bytes=value.nbytes,unchanged=int((delta==0).sum()),
                    rms_delta=np.sqrt((delta**2).mean()),l2_delta=np.linalg.norm(delta),
                    relative_l2=np.linalg.norm(delta)/np.linalg.norm(ref),digest=net.digest(value),checkpoint=proof))
    np.testing.assert_array_equal(baseline["med"]["trunk"],baseline["trip"]["trunk"])
    np.testing.assert_array_equal(baseline["med"]["head_shared"],baseline["trip"]["head_G"])
    write_rows(out/"parameter_change.csv",profile)
    info=[]
    cells={}
    for arm,hist in traces.items():
        freq=np.zeros((80,3072),dtype=int)
        total_visible=0
        for i,z in enumerate(hist["trace"]):
            scope=lock["plan"][i]
            assert z["pair"]==scope["pair"] and z["k"]==scope["bands"] and z["seeds"]==scope["seeds"]
            assert z["update"]==i+1 and sha(out/"train"/z["capture"])==z["capture_hash"]
            with np.load(out/"train"/z["capture"]) as data:
                coords=data["coords"]
                labels=data["scores"]
                assert coords.shape==(384,4) and labels.shape==(384,256)
                pred=torch.from_numpy(labels)
                loss=torch.nn.functional.cross_entropy(pred,torch.tensor(coords[:,2],dtype=torch.long)).item()
                assert abs(loss-z["loss"])<1e-6
                for j,idx in enumerate(z["pair"]):
                    k=z["k"][j]
                    start=k*192
                    target=coords[coords[:,0]==j]
                    src=np.fromfile(old.T/"wire"/f"{idx}.trip",np.uint8,offset=14)
                    assert np.array_equal(target[:,1],np.arange(start,start+192))
                    assert np.array_equal(target[:,2],src[start:start+192])
                    touched=freq[idx,start:start+192]
                    new=int((touched==0).sum())
                    total_visible+=start
                    info.append(dict(arm=arm,update=i+1,j=j,i=idx,image_hash=lock["roles"][idx],
                                k=k,seed=z["seeds"][j],visible=start,new_image=int(not freq[idx].any()),
                                new_bytes=new,repeated=192-new,labels=net.digest(target[:,2])))
                    touched+=1
            if i+1 in (12,75):
                unique=int((freq!=0).sum())
                cells[arm+str(i+1)]=dict(images=int(freq.any(1).sum()),exposures=(i+1)*2,
                       supervised=int(freq.sum()),unique=unique,repeated=int(freq.sum())-unique,visible=total_visible)
    assert cells["med12"]==cells["trip12"]
    prev=read(PREV/"exposure.json")
    for c in cells:
        for k,v in cells[c].items():
            assert prev["by_cell"][c][k]==v
    save(out/"exposure.json",dict(parameters=counts,by_cell=cells))
    write_rows(out/"exposure_by_image.csv",info)
    print("Exposure",counts,cells)


@torch.no_grad()
def dev(out,cfg,lock):
    old_cfg,old_lock=old.locked(PREV)
    sets,meta=prepare_dev(out,old_cfg,old_lock)
    visible=verify_training_visibility(out,lock)
    assert sha(out/"dev_roles.csv")==sha(PREV/"dev_roles.csv")
    labels=np.stack([d["targets"][:,1].reshape(64,3) for batch in sets.values() for d in batch["med"]])
    prior=np.fromfile(P/"med.prior","<u4").astype(float)
    prior/=prior.sum()
    losses={"prior":-np.log(prior[labels])}
    stored=dict(labels=labels,prior=prior)
    calls=[]
    for c in CELLS:
        arm,n=arm_step(c)
        m,proof=load(out,cfg,arm,n)
        scores=[]
        _,L,V=SPEC[arm]
        for step,frames in sets.items():
            data=frames[arm]
            batch=tm.trip_batch(data) if arm=="trip" else flow.tensors(data,256)
            flow.safety(L,2,V)
            log=net.Ledger()
            log.track("weights",list(m.parameters()))
            log.track("input",batch)
            hidden=[]
            hook=m.head.register_forward_pre_hook(lambda mod,args:hidden.append(args[0]))
            try:
                with log:
                    logits=flow.forward(m,*batch)
            finally:
                hook.remove()
            rec=flow.executed(log,2,L,V,False)
            idx=torch.tensor(np.stack([d["targets"][:,0] for d in data]),dtype=torch.long)
            b=torch.arange(2)[:,None]
            picked=logits.view(2,3072,256)[b,idx].reshape(2,64,3,256)
            # Recompute each component from the actual hidden tensor, with no target in the projection.
            h=hidden.pop()
            parts=[]
            for lane in range(3):
                lo=lane*256 if arm=="trip" else 0
                row=idx[:,lane::3]//(V//256)
                parts.append(h[b,row].double() @ m.head.weight[lo:lo+256].double().T + m.head.bias[lo:lo+256].double())
            err=float((torch.stack(parts,dim=2)-picked.double()).abs().max())
            assert err<1e-5 and rec["work"]==2*base.work(L,V)["total"]
            calls.append(dict(cell=c,step=step,checkpoint=proof,max_projection_error=err,**rec))
            scores.append(picked.numpy().copy())
            del log,logits,h,picked
        stored[c]=np.concatenate(scores)
        lp=torch.from_numpy(stored[c]).double().log_softmax(-1)
        assert float((lp.exp().sum(-1)-1).abs().max())<1e-12
        losses[c]=-lp.gather(-1,torch.tensor(labels[...,None],dtype=torch.long)).squeeze(-1).numpy()
    table=[]
    aggregate={}
    for key,v in losses.items():
        stored["nll_"+key]=v
        aggregate[key]=channels(v,labels)
        for i,q in enumerate(meta):
            table.append(dict(cell=key,i=q["i"],k=q["k"],**channels(v[i],labels[i])))
    net.archive(out/"dev_logits.npz",stored)
    write_rows(out/"dev_lanes.csv",table)
    save(out/"dev_calls.json",calls)
    save(out/"dev_lanes.json",dict(groups=aggregate,labels=int(labels.size),calls=len(calls),
          extra_work=sum(r["work"] for r in calls),max_projection_error=max(r["max_projection_error"] for r in calls),
          visible=visible,formal=False))
    print(visible,{k:v["ce_all"] for k,v in aggregate.items()})
    permutation_identity(out)


def run(out,phase,cfg,lock):
    func={"compare":compare,"weights":weights,"dev":dev}[phase]
    func(out,cfg,lock)
