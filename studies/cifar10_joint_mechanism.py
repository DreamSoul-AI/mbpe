"""Pixel fault contrasts, pre-inverse statistics, and a frozen endpoint prediction check."""
from pathlib import Path
import numpy as np
import torch

from cifar10_joint_propagation import (AMP, ARMS, METRICS, OLD, POS, ROLES, arrays, base,
    codec, guard, read, save, setup, sha, source)


def faults(out):
    meta = read(out/'sources.json')
    assert meta['protocol']==sha(out.parent/'protocol.md') and sha(out/'faults.npz')==meta['faults']
    rng = np.random.default_rng(291212313)
    indices = {n:rng.integers(0,n,(1999,n)) for n in (20,12,80)}
    summary,means,diffs = {},{},{}
    with np.load(out/'faults.npz') as z:
        for role in ROLES:
            for arm in ARMS:
                name = role+'_'+arm
                a = z[name]
                tags = z[name+'_strata']
                recoded = z[name+'_recoded']
                means[name] = a.mean(1)
                layers = {}
                for i,layer in enumerate(('column','row','weak','strong')):
                    sub = a[tags==i]
                    layers[layer] = dict(n=len(sub),mean=sub.mean(0).tolist() if len(sub) else None)
                summary[name] = dict(mean=a.mean((0,1)).tolist(),by_pos=a.mean(0).tolist(),
                        layers=layers,pixel_reencoded_count=recoded.mean((0,1)).tolist())
            diff = means[role+'_joint']-means[role+'_med']
            boot = diff[indices[len(diff)]].mean(1)
            diffs[role] = dict(delta=diff.mean(0).tolist(),pos=(diff>0).sum(0).tolist(),
                               ci=np.quantile(boot,[.025,.975],axis=0).tolist())
    passed = {}
    for q in (2,3):
        cur = means['dev_joint'].mean(0)
        passed[METRICS[q]] = bool(cur[0,0,q]>=1.25*means['dev_med'].mean(0)[0,0,q]
            and diffs['dev']['ci'][0][0][0][q]>0 and cur[0,1,q]<=cur[0,0,q]*.5
            and diffs['dev']['delta'][1][0][q]>0
            and all(diffs[role]['delta'][i][0][q]>0 for role in ROLES[2:] for i in range(2)))
    return dict(stats=summary,diffs=diffs,passes=passed,metrics=METRICS,
                reset=any(passed.values()),positions=POS.tolist(),amplitudes=AMP.tolist())


def hist(grid):
    q = np.digitize(grid.astype(np.int8),[-32,-8,-2,0,2,8,32])
    def pmf(vals,n):
        return np.stack([np.bincount(v.ravel(),minlength=n)/v.size
                         for v in np.moveaxis(vals,-1,0)])
    inside = q[:,1:,1:]
    h = dict(column=pmf(q[:,:,0],8),interior=pmf(inside,8))
    for axis,name in [(1,'vertical'),(2,'horizontal')]:
        left = np.take(inside,range(30),axis)
        right = np.take(inside,range(1,31),axis)
        pair = pmf(left*8+right,64).reshape(3,8,8)
        h[name] = pair
        h[name+'_dep'] = pair-pair.sum(1,keepdims=True)*pair.sum(2,keepdims=True)
    return h


def residual_stats(out,items):
    rng = np.random.default_rng(291212314)
    reference,results,raw = {},{},{}
    for key,(_,grid) in items.items():
        role,arm = key.split('_')
        shuffled = grid.copy()
        for j,img in enumerate(grid):
            for c in range(3):
                v = img[1:,1:,c].ravel()
                p = rng.permutation(len(v))
                shuffled[j,1:,1:,c] = v[p].reshape(31,31)
                np.testing.assert_array_equal(np.sort(v),np.sort(shuffled[j,1:,1:,c],axis=None))
        for label,g in [('native',grid),('shuffle',shuffled)]:
            h = hist(g)
            if label=='native' and role=='fit':
                reference[arm] = h
            record = {}
            for term,f in h.items():
                raw[f'{key}_{label}_{term}'] = f
                d = abs(f-reference[arm][term]).reshape(3,-1).sum(1)*.5
                record[term] = dict(value=float(d.mean()),channels=d.tolist())
                if term.endswith('_dep'):
                    record[term]['strength'] = float(abs(f).sum()/6)
            results[key+'_'+label] = record
        assert results[key+'_native']['interior']==results[key+'_shuffle']['interior']
    arrays(out,'histograms',**raw)
    return results


@torch.inference_mode()
def probe(out,items):
    # Prior rows are fixed by coordinates, never by a target neighbor.
    ph = np.full((32,32),2)
    ph[0] = 1
    ph[:,0] = 0
    row = codec.med.scan(3*ph[...,None]+np.arange(3)).astype(int)
    panels,raw = {},{}
    for arm in ARMS:
        x = np.stack([codec.med.scan(g) for g in items['fit_'+arm][1]])
        counts = np.ones((9,256))
        np.add.at(counts,(np.broadcast_to(row,x.shape),x),1)
        logprior = torch.tensor(np.log(counts/counts.sum(1,keepdims=True)))[row]
        dev = torch.tensor(np.stack([codec.med.scan(g) for g in items['dev_'+arm][1]]),dtype=torch.long)
        for seed in base.SEEDS:
            guard()
            name = str(seed)+'_'+arm
            model,checkpoint = base.load(OLD,seed,arm)
            assert checkpoint==read(OLD/'panels.json')['cells'][name]['checkpoint']
            slabs = []
            for j,b in enumerate(dev.split(2)):
                rng = torch.Generator().manual_seed(291212315+j)
                t = torch.full((2,),15/16)
                state = base.byte.pilot.transition(b,t,256,rng)
                shadow = torch.Generator().manual_seed(291212315+j)
                noise = torch.randint(256,b.shape,generator=shadow)
                keep = torch.rand(b.shape,generator=shadow)<t[:,None]
                assert torch.equal(state,torch.where(keep,b,noise)) and torch.equal(rng.get_state(),shadow.get_state())
                logits = model(state,t,torch.ones_like(b,dtype=torch.bool)).transpose(1,2).double()
                probs = logits.log_softmax(-1)
                def take(a,ids):
                    return a.expand_as(probs).gather(-1,ids[...,None]).squeeze(-1)
                nll = -take(probs,b)
                pnll = -take(logprior,b)
                cond = nll+torch.log1p(-take(probs,state).exp())
                pcond = pnll+torch.log1p(-take(logprior,state).exp())
                part = torch.stack([state,b,noise,keep,nll,pnll,cond,pcond],-1)
                assert part.isfinite().all()
                slabs.append(part.numpy())
            a = np.concatenate(slabs)
            if raw:
                np.testing.assert_array_equal(next(iter(raw.values()))[...,2:4],a[...,2:4])
            raw[name] = a
            miss = a[...,0]!=a[...,1]
            changed = a[...,3]==0
            assert not np.any(miss&~changed)
            by = {}
            for loc,m in [('all',row>=0),('column',row<3),('row',(row>=3)&(row<6)),('interior',row>=6)]:
                by[loc] = {}
                for key,mask,k in [('all',np.ones_like(miss),4),('replaced',changed,4),('different',miss,6)]:
                    sub = a[mask&m]
                    by[loc][key] = dict(n=len(sub),model=float(sub[:,k].mean()),prior=float(sub[:,k+1].mean()))
            panels[name] = dict(checkpoint=checkpoint,by=by,accidental=int((changed&~miss).sum()))
    arrays(out,'denoise',**raw,row=row)
    return panels


def main(out):
    inputs,w = source()
    report = faults(out)
    print(report['passes'],flush=True)
    assert report['reset'], 'Run all three noise stages if no reset'
    results = residual_stats(out,inputs)
    metrics = probe(out,inputs)
    save(out/'mechanism.json',dict(propagation=report,residual=results,prediction=metrics,
        preregistered=sha(out.parent/'probe-lock.md'),source=sha(Path(__file__)),formal=False))
    for name,s in metrics.items():
        print(name,s['by']['all'],flush=True)


if __name__=='__main__':
    folder,phase = setup()
    if phase=='probe':
        main(folder)
    elif phase=='reset':
        from cifar10_joint_reset import reset
        reset(folder)
    else:
        raise ValueError(phase)
