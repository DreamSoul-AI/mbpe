"""Shared paired statistics for the VQ switch. Supplemental work requires a directional result."""
from itertools import product
from pathlib import Path

import numpy as np
import torch

from cifar10_fm_common_vae_stats import DRAWS, SEED, summary, two, weights
from cifar10_fm_common_vq import (POWERS, PREV, RADIUS, archive, codec_model, guard, measure,
                                   prepare, prior, read, safe_rgb, save, sha, vq, write_png)
from cifar10_fm_coverage_layout import cover, distances


VIEWS = ('O','U','Q')


def radius_check(x,y):
    hit = cover(x,y,RADIUS)
    counts = np.bincount(np.asarray(hit['nearest_slots'])[hit['accepted']],minlength=20)
    hit['counts'] = counts.tolist()
    hit['max_count'] = int(counts.max())
    hit['ties'] = int((np.diff(np.sort(distances(x,y))[:,:2],axis=1)==0).sum())
    assert counts.sum()==hit['supported'] and np.count_nonzero(counts)==hit['covered']
    return hit


def direction(items):
    values = np.asarray([v for x in items for key in ('basic95','delete_id','delete_class')
                         for v in x[key]]+[x['estimate'] for x in items])
    if not np.all(np.isfinite(values)):
        raise ValueError('Nonfinite contrast')
    return int(values.min()>0)-int(values.max()<0)


def paired_test(fs,g,r):
    # Null U=Q and a deliberate role swap. Avoid recalibrating on generated images.
    a,b,y = fs['38_bpe_U'],fs['38_vq_U'],fs['reference_U']
    first = two(a,y,g,r)-two(b,y,g,r)
    np.testing.assert_array_equal(first-first,np.zeros(len(g)))
    assert direction([summary(first-first),summary(first-first)])==0
    for sign in (-1,1):
        assert direction([summary(np.full(len(g),sign))]*2)==sign
    assert radius_check(np.repeat(y[:1],12,axis=0),y)['covered']==1
    assert radius_check(y[:12],y)['covered']==12
    assert radius_check(y[:12]+1e3,y)['supported']==0


def score(out):
    guard()
    spec = read(out/'binding.json')
    assert all(sha(Path(k))==v for k,v in spec['source_sha'].items())
    meta = read(out/'paired.json')
    assert sha(out/'pixels.npz')==meta['rgb_sha'] and sha(out/'latent.npz')==meta['latent_sha']
    with np.load(out/'features.npz') as f:
        fs = {k:f[k] for k in f.files}
    g,r = weights(np.asarray(spec['labels']))
    with np.load(PREV/'resample.npz') as old:
        np.testing.assert_array_equal(g,old['g'])
        np.testing.assert_array_equal(r,old['r'])
    archive(out/'resample.npz',dict(g=g,r=r))
    paired_test(fs,g,r)
    images = {}
    with np.load(out/'pixels.npz') as pictures:
        for view in VIEWS:
            key = 'reference_'+view
            images[view] = dict(distinct_rgb=len(np.unique(pictures[key],axis=0)),
                                distinct_features=len(np.unique(fs[key],axis=0)))
            assert min(images[view].values())==20
    values,cov,stats = {},{},{}
    old = read(PREV/'score.json')
    lo,hi = meta['reference_range']
    for name,rows in meta['rows'].items():
        assert len(rows)==spec['attempted'][name]
        stats[name] = dict(n=len(rows),slots=64*len(rows),
            overlap=max(row['dmax'] for row in rows)>=lo and min(row['dmin'] for row in rows)<=hi,
            **{key:sum(d[key] for d in rows) for key in ('above_reference','below_reference','off_book','fp64_disagree')},
            **{key:float(np.mean([d[key] for d in rows])) for key in ('dmean','d95','used')},
            **{key:float(np.mean([d[key]['mae'] for d in rows])) for key in ('OQ','OU','UQ')})
        if name=='reference':
            continue
        values[name] = {}
        for view in VIEWS:
            key = name+'_'+view
            x,y = fs[key],fs['reference_'+view]
            cov[key] = radius_check(x,y)
            values[name][view] = two(x,y,g,r)
        assert abs(values[name]['O'][0]-old['scores'][name]['00']['estimate'])<1e-7
    scores = {k:{v:summary(t) for v,t in row.items()} for k,row in values.items()}
    effects = {}
    for p,b in product(POWERS,('bpe','raw','pixel','vae','exact')):
        k = f'{p}_{b}'
        gap = {v:values[f'{p}_vq'][v]-values[k][v] for v in VIEWS}
        gap['Q-U'] = gap['Q']-gap['U']
        effects[k] = {name:summary(w) for name,w in gap.items()}
    main = [effects[f'{p}_bpe'] for p in POWERS]
    required = [f'{p}_{b}' for p,b in product(POWERS,('bpe','vq'))]
    gate = dict(direction=direction([v['Q-U'] for v in main]),
                leading={v:all(m[v]['basic95'][1]<0 for m in main) for v in VIEWS},
                distance_support=all(stats[k]['overlap'] for k in required),
                gallery_support=all(cov[f'{k}_{v}']['supported']>0 for k,v in product(required,VIEWS)))
    gate['supplement'] = bool(gate['direction'] and gate['distance_support'] and gate['gallery_support'])
    save(out/'score.json',dict(scores=scores,coverage=cov,effects=effects,means=stats,gate=gate,
        references=images,seed=SEED,draws=DRAWS,resample_sha=sha(out/'resample.npz'),
        source_sha=sha(Path(__file__)),stat_helper=sha(Path(__file__).with_name('cifar10_fm_common_vae_stats.py')),
        features_sha=sha(out/'features.npz')))
    for p,line in zip(POWERS,main,strict=True):
        print(p,[(k,row['estimate'],row['basic95']) for k,row in line.items()])
    print(gate)


@torch.inference_mode()
def explain(out):
    guard()
    primary = read(out/'score.json')
    if not primary['gate']['supplement']:
        raise RuntimeError('No two-budget directional contrast or support')
    assert primary['source_sha']==sha(Path(__file__)) and primary['features_sha']==sha(out/'features.npz')
    with np.load(out/'resample.npz') as w, np.load(out/'features.npz') as xy:
        g,r = w['g'],w['r']
        terms = {}
        for p in POWERS:
            cells = {}
            for i,j in product('UQ',repeat=2):
                y = xy['reference_'+j]
                cells[i+j] = two(xy[f'{p}_vq_{i}'],y,g,r)-two(xy[f'{p}_bpe_{i}'],y,g,r)
            cells.update(generator=cells['QU']-cells['UU'],reference=cells['UQ']-cells['UU'],
                         interaction=cells['QQ']-cells['QU']-cells['UQ']+cells['UU'])
            total = cells['generator']+cells['reference']+cells['interaction']
            np.testing.assert_allclose(total,cells['QQ']-cells['UU'],atol=1e-11,rtol=0)
            assert abs(total[0]-primary['effects'][f'{p}_bpe']['Q-U']['estimate'])<1e-10
            terms[str(p)] = {key:summary(a) for key,a in cells.items()}
    model = codec_model('vq')
    evidence,images,ids = {},{},{}
    with np.load(out/'pixels.npz') as rgb,np.load(out/'latent.npz') as z:
        for name in ('reference','38_vq','40_vq'):
            x,y = rgb[name+'_O'],rgb[name+'_Q']
            id1 = z[name+'_ids']
            if name!='reference':
                src = prior.FIVE_ROUTES[int(name[:2])]/'vq'
                assert sha(src/'endpoint.npz')==read(src/'samples.json')['rgb_archive_sha256']
                with np.load(src/'endpoint.npz') as raw:
                    id0 = ids[name+'_original'] = raw['codes'].reshape(-1,8,8)
                actual = np.concatenate([safe_rgb(model.decode(torch.from_numpy(t).long())) for t in id0[:,None]])
                np.testing.assert_array_equal(actual,x,strict=True)
            id2,_ = vq.encode_and_check(model,prepare(y),torch.device('cpu'))
            y2 = images[name+'_QQ'] = safe_rgb(model.decode(id2))
            ids[name+'_second'] = id2.numpy()
            evidence[name] = [dict(first=measure(a,b),second=measure(b,c),
                same_codes_1_2=int(np.count_nonzero(id1[j]==id2[j].numpy())),
                same_codes_0_1=int(np.count_nonzero(id0[j]==id1[j])) if name!='reference' else None)
                for j,(a,b,c) in enumerate(zip(x,y,y2,strict=True))]
    write_png(out,images)
    archive(out/'reencode.npz',ids|images)
    save(out/'explain.json',dict(terms=terms,rows=evidence,sha=sha(out/'reencode.npz')))
    print('Re-encoded 44 matched RGB8 and verified both original VQ code grids')
