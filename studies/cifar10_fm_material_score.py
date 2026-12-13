"""Matched U differences and donor-cluster controls on seen natural RGB8 only."""
import numpy as np

import cifar10_fm_blind_decision as frozen
from cifar10_fm_coverage_layout import cover
from cifar10_fm_material_anchors import (
    REFS, PANELS, FROZEN, donors, locked, read, save, setup, sha,
)


N, P, B, SEED = 20, 3, frozen.DRAWS, frozen.BOOT_SEED


def basic(x, draws):
    return (2*x-np.quantile(draws,[.975,.025],method='linear')).tolist()


def weights(labels,clusters):
    rng = np.random.default_rng(SEED)
    r = frozen.frequencies(rng,labels,B)
    n = 4 if clusters else N
    q = np.stack([frozen.frequencies(rng,np.zeros(n),B) for _ in range(P)])
    q = q.repeat(N//n,axis=2)
    assert np.all(q.sum(2)==N) and np.all(r.sum(1)==N)
    return q,r


def diff(x,c,ref,q,r):
    delta = np.array([frozen.mmd(xi,ref)-frozen.mmd(ci,ref)
                      for xi,ci in zip(x,c,strict=True)])
    w = np.stack([frozen.kernel(xi,xi)-frozen.kernel(ci,ci) for xi,ci in zip(x,c,strict=True)])
    cross = np.stack([frozen.kernel(xi,ref)-frozen.kernel(ci,ref) for xi,ci in zip(x,c,strict=True)])
    draws = np.stack([frozen.sampled_effect(w[i],cross[i],q[i],r) for i in range(P)])
    assert np.isfinite(draws).all()
    return delta,draws


def original_check(x,c,ref,labels):
    slots = {(s,k):mat[i] for i,s in enumerate(frozen.SEEDS) for k,mat in zip(frozen.ARMS,(c,x),strict=True)}
    return frozen.statistics(slots,ref,labels)


def summary(delta,draws):
    point = float(delta.mean())
    avg = draws.mean(0)
    return dict(mean=point,basic95=basic(point,avg),by_panel=delta.tolist(),
                by_panel_basic95=[basic(x,d) for x,d in zip(delta,draws,strict=True)],
                sd=float(avg.std(ddof=1)),draw_bias=float(avg.mean()-point),
                omit_panel=[float(np.delete(delta,i).mean()) for i in range(P)])


def coverage(x,ref,radius,q,r):
    point = [cover(xi,ref,radius) for xi in x]
    # Only original reference identities present in a resample count towards coverage.
    values = []
    for j in range(P):
        distances = np.linalg.norm(x[j,:,None,:]-ref[None,:,:],axis=-1)
        available = np.where(r[:,None,:]>0,distances[None,:,:],np.inf)
        nearest = available.argmin(2)
        accept = (available.min(2)<=radius) & (q[j]>0)
        occupied = np.zeros((B,N),bool)
        i,k = np.nonzero(accept)
        occupied[i,nearest[i,k]]=True
        values.append(occupied.sum(1))
    return point,np.stack(values)


def one_reference(arrays, key, labels, radius, archive):
    ref = arrays[key]
    c = arrays['C']
    q,r = weights(labels,False)
    qc,rc = weights(labels,True)
    np.testing.assert_array_equal(r,rc)
    ones_q = np.ones_like(q)
    ones_r = np.ones_like(r)
    second_r = frozen.frequencies(np.random.default_rng(SEED+1),labels,B)
    results,paired,coverage_points = {},{},{}
    for a in (*PANELS,'K_group'):
        x = arrays[a[0]]
        w = qc if a=='K_group' else q
        d,v = diff(x,c,ref,w,r)
        if a!='K_group':
            check = original_check(x,c,ref,labels)
            np.testing.assert_allclose(d,check['seed_differences'],rtol=0,atol=1e-12)
            np.testing.assert_allclose(basic(d.mean(),v.mean(0)),check['conditional_interval'],rtol=0,atol=1e-12)
        if a=='C':
            assert not d.any() and not v.any()
        neg,reverse = diff(c,x,ref,w,r)
        np.testing.assert_allclose(neg,-d,atol=1e-13)
        np.testing.assert_allclose(reverse,-v,atol=1e-13)
        _,query = diff(x,c,ref,w,ones_r)
        _,reference = diff(x,c,ref,ones_q,r)
        _,compare = diff(x,c,ref,w,second_r if key=='R1' else r)
        name = key+'_'+a
        archive[name] = v
        archive[name+'_fresh_reference'] = compare
        archive[name+'_queries'] = query
        archive[name+'_references'] = reference
        keep = [diff(x,c,ref[labels!=i],ones_q[:,:1],np.ones((1,18)))[0].mean() for i in range(10)]
        records,covers = coverage(x,ref,radius,w,r)
        counts = np.array([it['covered'] for it in records])
        coverage_points[a]=counts
        archive[name+'_cover'] = covers
        paired[a]=(d,v)
        results[a]=summary(d,v) | dict(
            absolute=[frozen.mmd(y,ref) for y in x],
            query_only=summary(d,query),ref_only=summary(d,reference),
            omit_class=list(map(float,keep)),coverage=records,covered=counts.tolist(),
            cover_draw_quantiles=np.quantile(covers.mean(0),[.025,.5,.975]).tolist())
    for sign,name in ((1,'D_plus_L'),(-1,'D_minus_L')):
        results[name] = summary(*[a+sign*b for a,b in zip(paired['D'],paired['L'],strict=True)])
    for name in ('L','D','K','K_group'):
        q0 = qc if name=='K_group' else q
        baseline = archive[key+'_C_cover'] if name!='K_group' else coverage(c,ref,radius,q0,r)[1]
        change = archive[key+'_'+name+'_cover'] - baseline
        results[name]['cover_minus_C']=(coverage_points[name]-coverage_points['C']).tolist()
        results[name]['cover_change_draw_quantiles']=np.quantile(change.mean(0),[.025,.5,.975]).tolist()
    return results


def donor_checks(arrays,key,labels,radius):
    r = arrays[key]
    c = arrays['C']
    qv,rv = weights(labels,True)
    rows = []
    for j in range(5):
        ix = donors(j)
        assert np.unique(ix).size==4 and int((ix[:,None]==ix[None,:]).sum())-N==80
        x = c[:,ix]
        delta,draws = diff(x,c,r,qv,rv)
        kept = []
        for i in range(4):
            use = np.arange(N)//5!=i
            kept.append([frozen.mmd(xi[use],r)-frozen.mmd(ci[use],r) for xi,ci in zip(x,c,strict=True)])
        rows.append(summary(delta,draws) | dict(donors=ix.tolist(),omit_donor=kept,
            covered=[cover(xi,r,radius)['covered'] for xi in x]))
    return rows


def gates(res,proposal):
    out = {}
    for key in REFS:
        a = res[key]
        l,d = (np.array(a[k]['by_panel']) for k in ('L','D'))
        counts = {k:np.array(a[k]['covered']) for k in PANELS}
        strength = dict(all_panels=bool(np.all(d>np.abs(l))),
                        damage_positive=a['D']['basic95'][0]>0,
                        damage_above_light=a['D_minus_L']['basic95'][0]>0,
                        damage_above_reverse_light=a['D_plus_L']['basic95'][0]>0,
                        light_small=proposal>0 and max(map(abs,a['L']['basic95']))<proposal)
        if key=='R1':
            lo,hi = a['D']['basic95']
            strength['compatible']=lo<=proposal<=hi
        out[key] = dict(anchor=strength,
            collapse=dict(all_delta_positive=min(a['K']['by_panel'])>0,
                          group_interval_positive=a['K_group']['basic95'][0]>0,
                          fewer=bool(np.all(counts['K']<np.minimum(counts['C'],counts['L'])))),
            coverage_orders=bool(np.all((counts['C']>=counts['L']) & (counts['L']>counts['D']) &
                                        (counts['D']>counts['K']))))
    return out


def main(out):
    note = locked(out)
    meta = read(out/'features.json')
    assert meta['lock']==sha(out/'lock.json') and meta['features']==sha(out/'features.npz')
    assert B==999 and SEED==291203038 and read(FROZEN)['material_margin'] is None
    labels = np.asarray(note['reference_labels'])
    radius = note['radius']
    archive = {}
    with np.load(out/'features.npz') as z:
        arrays = {k:z[k] for k in (*PANELS,*REFS)}
    for k,v in arrays.items():
        assert v.shape==((N,192) if k in REFS else (P,N,192)) and np.isfinite(v).all()
    results = {k:one_reference(arrays,k,labels,radius,archive) for k in REFS}
    controls = {k:donor_checks(arrays,k,labels,radius) for k in REFS}
    for k in REFS:
        np.testing.assert_allclose(results[k]['K_group']['basic95'],controls[k][0]['basic95'])
    changes = {}
    for a in ('L','D','K','K_group'):
        delta = np.subtract(results['R1'][a]['by_panel'],results['R0'][a]['by_panel'])
        draws = archive['R1_'+a+'_fresh_reference']-archive['R0_'+a+'_fresh_reference']
        changes[a] = summary(delta,draws)
    proposal = results['R0']['D']['mean']
    tests = gates(results,proposal)
    accepted = all(all(x['anchor'].values()) for x in tests.values())
    with (out/'draws.npz').open('xb') as fp:
        np.savez_compressed(fp,**archive)
    save(out/'report.json',dict(results=results,donor_controls=controls,change_reference=changes,
        checks=tests,estimate=proposal if proposal>0 else None,eligible_for_review=accepted,
        formal_margin=None,formal_data_read=False,draws=sha(out/'draws.npz'),features=meta['features'],
        lock=meta['lock'],repeated_ordered_pairs=80,off_diagonal_pairs=380))
    for key in REFS:
        for a in results[key]:
            entry = results[key][a]
            print(key,a,entry['mean'],entry['basic95'],entry.get('covered'))
    print('proposed',proposal, 'eligible',accepted, tests)


if __name__=='__main__':
    args = setup()
    if args.phase!='score':
        raise ValueError(args.phase)
    main(args.out)
