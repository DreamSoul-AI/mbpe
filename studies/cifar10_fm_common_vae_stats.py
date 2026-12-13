"""Paired independent-sample MMD for endpoints and paired-source drift for references."""
from pathlib import Path

import numpy as np

from cifar10_fm_blind_decision import frequencies, kernel
from cifar10_fm_five_budget_quality import mmd
from cifar10_fm_cost_ledger import read, sha
from cifar10_fm_length_template import save


DRAWS = 1999
SEED = 291203047


def weights(labels):
    rng = np.random.default_rng(SEED)
    rw = frequencies(rng,labels,DRAWS)
    gw = frequencies(rng,np.zeros(12),DRAWS)
    assert np.all(rw.reshape(DRAWS,10,2).sum(axis=2)==2) and np.all(gw.sum(1)==12)
    return (np.vstack((np.ones(12),gw,1-np.eye(12),np.ones((10,12)))),
            np.vstack((np.ones(20),rw,np.ones((12,20)),np.arange(10)[:,None]!=labels)))


def off(gram,w):
    n = w.sum(1)
    if gram.shape!=(w.shape[1],)*2 or np.any(n<2):
        raise ValueError('Invalid U denominator or support')
    return ((w@gram*w).sum(1)-w@gram.diagonal())/(n*(n-1))


def two(x,y,g,r):
    across = (g@kernel(x,y)*r).sum(1)/(g.sum(1)*r.sum(1))
    est = off(kernel(x,x),g)+off(kernel(y,y),r)-2*across
    np.testing.assert_allclose(est[0],mmd(x,y),atol=1e-11,rtol=0)
    return est


def summary(v):
    point = float(v[0])
    bg = v[1:1+DRAWS]
    return dict(estimate=point,basic95=(2*point-np.quantile(bg,[.975,.025])).tolist(),
                delete_id=v[-22:-10].tolist(),delete_class=v[-10:].tolist())


def cross(fs,prefix,g,r):
    values = {}
    for i,j in [(0,0),(1,0),(0,1),(1,1),(2,2)]:
        key = f'{prefix}_{i}'
        if key in fs:
            values[f'{i}{j}'] = two(fs[key],fs[f'reference_{j}'],g,r)
    for key in ['10','01','11']:
        values[key+'-00'] = values[key]-values['00']
    values['interaction'] = values['11-00']-values['01-00']-values['10-00']
    if '22' in values:
        values['22-11'] = values['22']-values['11']
    return values


def diagnostics(fs,r):
    rows = {}
    for a,b in [(0,1),(1,2),(0,2)]:
        x,y = fs[f'reference_{a}'],fs[f'reference_{b}']
        delta = kernel(x,x)+kernel(y,y)-kernel(x,y)-kernel(y,x)
        assert delta.mean()>=0
        u = off(delta,r)
        rows[f'{a}{b}'] = dict(mmd_v=float(np.sqrt(delta.mean())),mmd2_v=float(delta.mean()),
                                paired_u=summary(u),mean_l2=float(np.linalg.norm(x-y,axis=1).mean()))
    return rows


def check(fs,g,r):
    # Repeated slots are distinct at resampling; a paired copy of the same source has zero drift.
    x,y = fs['38_vae_0'],fs['reference_0']
    v = two(x,y,g,r)
    for i in (2,23,-21,-1):
        a,b = np.repeat(x,g[i].astype(int),axis=0),np.repeat(y,r[i].astype(int),axis=0)
        assert abs(mmd(a,b)-v[i])<1e-10
    a = kernel(y,y)
    np.testing.assert_array_equal(off(a+a-a-a,r),np.zeros(len(r)))
    assert abs(mmd(y,y))>1e-5
    # A fixed common reference cancels exactly in same-view contrasts.
    z = fs['38_bpe_0']
    diff = off(kernel(x,x)-kernel(z,z),g)-2*(g@(kernel(x,y)-kernel(z,y))*r).sum(1)/(g.sum(1)*r.sum(1))
    np.testing.assert_allclose(v-two(z,y,g,r),diff,atol=2e-11,rtol=0)
    return dict(repeated_slots=True,same_photos_paired_u=0.0,same_photos_unpaired_u=mmd(y,y))


def score(out):
    lock = read(out/'binding.json')
    projection = read(out/'projection.json')
    drift = read(out/'drift.json')
    assert sha(out/'features.npz')==drift['features_sha256']
    with np.load(out/'features.npz') as f:
        fs = {k:f[k] for k in f.files}
    g,r = weights(np.asarray(lock['labels']))
    controls = check(fs,g,r)
    with (out/'resample.npz').open('xb') as stream:
        np.savez_compressed(stream,g=g,r=r)
    all_scores = {k:cross(fs,k,g,r) for k in lock['expected'] if k!='reference'}
    quality = {k:{cell:summary(v) for cell,v in d.items()} for k,d in all_scores.items()}
    gaps = {}
    for p in ('38','40','delivery'):
        for a in ('vae','vq'):
            x = all_scores['38_'+a if p=='delivery' else p+'_'+a]
            for b in (('bpe',) if p=='delivery' else ('bpe','raw','pixel','exact')):
                y = all_scores[p+'_'+b]
                gaps[f'{p}_{a}_{b}'] = {cell:summary(v-y[cell]) for cell,v in x.items() if cell in y}
    gate = {}
    for a in ('vae','vq'):
        results = [gaps[f'{p}_{a}_bpe'] for p in ('38','40')]
        gate[a] = dict(stable=all(z['11']['basic95'][1]<0 for z in results),
                       reversal=all(z['11']['basic95'][0]>0 for z in results),
                       sensitive=all(z['00']['estimate']<0 and z['11-00']['basic95'][0]>0 and
                                     z['11-00']['estimate']>=-z['00']['estimate']/2 for z in results))
    amounts = {}
    for key,rows in projection['rows'].items():
        assert all(row['psnr'] is not None for row in rows)
        amounts[key] = {m:float(np.mean([row[m] for row in rows]))
                        for m in ('mae','rmse','changed_values','changed_pixels','psnr')}
        amounts[key]['feature_l2'] = float(np.mean(drift['feature_l2'][key]))
        amounts[key]['different'] = sum(row['source']!=row['result'] for row in rows)
        amounts[key]['n'] = len(rows)
    save(out/'score.json',dict(scores=quality,effects=gaps,gates=gate,reference=diagnostics(fs,r),
        checks=controls,means=amounts,bootstrap_seed=SEED,draws=DRAWS,
        weights_sha256=sha(out/'resample.npz'),feature_sha256=sha(out/'features.npz'),
        scoring_sha256=sha(Path(__file__))))
    print('Gates',gate)
    for key,d in gaps.items():
        if key.endswith('_bpe'):
            print(key,*(f"{k}={d[k]['estimate']:.6f}" for k in ('00','10','01','11','11-00')))
