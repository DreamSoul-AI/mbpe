"""Recheck CPU anchors and score frozen panels. Secondary N controls share the flow RNG."""
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import torch

from cifar10_fm_unigram import (ARMS, OLD, SEEDS, bit, expand, locked, prior, read,
                                save, setup, sha, source)
from cifar10_fm_hilbert_rgb import ASSET, bands, digest, frequencies, kernel, meter, mmd, sampled_effect

ORDER = ['raw','med','bpe','uni','bpe-cross','uni-cross']
PAIRS = {'main':('uni','bpe'), 'at_b':('uni-cross','bpe'), 'at_u':('uni','bpe-cross'),
         'u_raw':('uni','raw'), 'b_raw':('bpe','raw'), 'u_med':('uni','med'), 'b_med':('bpe','med')}


def anchor(lock,fit,seed,arm):
    doc = prior.base.locked(prior.LOW)
    assert doc['fit']==lock['fit'] and doc['reference']==lock['dev'] and doc['steps']==16
    item = read(OLD/'inputs-lock.json')['known'][f'36-{seed}-{arm}']
    path,archive = Path(item['path']),Path(item['sample'])
    state = torch.load(path,map_location='cpu',weights_only=True)
    assert item['checkpoint_sha256']==sha(path) and sha(archive)==item['sample_sha256']
    assert state['seed']==seed and state['device']=='cpu' and state['initial']==item['initial']
    assert len(state['trace'])==212 and {int(t['step']) for t in state['optimizer']['state'].values()}=={212}
    with np.load(prior.LOW/'inputs.npz') as src:
        ids = src[arm+'_fit']
        np.testing.assert_array_equal(prior.base.domains(fit,arm),ids)
    work,rng = prior.trace_check(state['trace'],seed,ids,256)
    assert work==item['work']==state['total']==68835999744 and torch.equal(rng,state['rng'])
    manifest = read(archive.with_suffix('.json'))
    assert manifest['seed']==seed and manifest['arm']==arm and manifest['steps']==16
    assert manifest['attempted']==manifest['successes']==12 and manifest['samples_sha256']==sha(archive)
    pixels = []
    with np.load(archive) as z:
        for i,(q,key) in enumerate(zip(manifest['rows'],lock['roster']['bpe'],strict=True)):
            assert q['failure'] is None and all(q[k]==key[k] for k in ('identity','flow_seed'))
            rgb,tokens = z[f'rgb_{i:02}'],z[f'ids_{i:02}']
            assert len(tokens)==3072 and digest(rgb)==q['rgb_sha256']
            np.testing.assert_array_equal(tokens,z[f'free_{i:02}'])
            np.testing.assert_array_equal(prior.med.scan(prior.med.residual(rgb,arm)),tokens)
            pixels.append(rgb)
    return np.stack(pixels),item | dict(forward=12*16*2*3072*(936+1728+24*256),successes=12)


def current(out,lock,seed,name):
    arm = name.split('-')[0]
    mode = '-cross' if name.endswith('-cross') else ''
    panel = read(out/f'{seed}{mode}-panel.json')
    assert panel['lock']==sha(out/'lock.json') and panel['successes']==24
    assert panel['reader']==sha(Path('studies/cifar10_fm_unigram_rgb.py'))
    cell = panel['cells'][name]
    note = read(out/f'{seed}-{arm}.json')
    assert note['common']==read(OLD/'inputs-lock.json')['known'][f'36-{seed}-raw']['initial']
    assert cell['checkpoint']==note['sha256']==sha(out/f'{seed}-{arm}.pt')
    path = out/f'{seed}-{name}-samples.npz'
    assert sha(path)==cell['sha256'] and cell['successes']==cell['attempts']==12
    words,_ = source(arm)
    rows = cell['rows']
    with np.load(path) as z:
        rgbs = z['rgb']
        for i,(q,key) in enumerate(zip(rows,lock['roster'][cell['count_prior']],strict=True)):
            assert all(q[k]==v for k,v in key.items()) and q['failure'] is None
            assert q['rgb_sha256']==digest(rgbs[i])
            ids = z[f'ids_{i:02}']
            assert digest(ids)==q['ids_sha256'] and len(ids)==q['bpe_length']
            np.testing.assert_array_equal(expand(words,ids),rgbs[i])
            image = out/'images'/f'{seed}-{name}-{i:02}.png'
            assert q['png_sha256']==sha(image)
            with Image.open(image) as img:
                np.testing.assert_array_equal(rgbs[i],np.array(img))
    stats = {k:float(np.mean([q[k] for q in rows])) for k in
             ('bpe_length','nll_length','free_bytes','expected_bytes','exact_multibyte',
              'exact_multibyte_bytes','free_multibyte')}
    stats['timing'] = {k:sum(q['timing'][k] for q in rows) for k in rows[0]['timing']}
    stats.update(work=note['work'],forward=sum(q['forward'] for q in rows),
                 max_dp=max(q['dp_bytes'] for q in rows),successes=len(rows),
                 free_valid=sum(q['free_bytes']==3072 for q in rows),
                 median_nll=float(np.median([q['nll_length'] for q in rows])))
    return rgbs,stats


def panel_score(x,y,labels,gw,rw):
    scores = {a:mmd(x[a],y) for a in ORDER}
    effects = {a:sampled_effect(kernel(x[a],x[a]),kernel(x[a],y),gw,rw) for a in ORDER}
    deletions = {a:np.array([mmd(np.delete(x[a],i,0),y) for i in range(12)]+
                            [mmd(x[a],y[labels!=j]) for j in range(10)]) for a in ORDER}
    return tuple(np.stack(list(t.values())) for t in (scores,effects,deletions))


def summarize(values):
    pts,draws,loo = [dict(zip(ORDER,x,strict=True)) for x in values]
    changes = {}
    for key,(a,b) in PAIRS.items():
        effect = float(pts[a]-pts[b])
        drop = loo[a]-loo[b]
        changes[key] = dict(delta=effect,basic95=(2*effect-np.quantile(draws[a]-draws[b],[.975,.025])).tolist(),
                            without_id=drop[:12].tolist(),without_class=drop[12:].tolist())
    return dict(scores=pts,diffs=changes)


@torch.inference_mode()
def score(out):
    lock = locked(out)
    fit,ref,labels,role = bit.truth()
    assert lock['dev']==role['seen_diagnostic'] and lock['labels']==labels.tolist()
    assert all(sha(ASSET/k)==h for k,h in read(OLD/'inputs-lock.json')['feature_assets'].items())
    bands.controls()
    radius = read(bit.QC/'qualification.json')['coverage']['radius']
    board = Image.new('RGB',(1144,1100),'white')
    paint = ImageDraw.Draw(board)
    panels,stats,coverage = {'ref':bands.split(ref)},{},{}
    for s,seed in enumerate(SEEDS):
        for j,arm in enumerate(ORDER):
            key = f'{seed}_{arm}'
            images,stats[key] = (anchor(lock,fit,seed,arm) if arm in ('raw','med')
                                 else current(out,lock,seed,arm))
            assert images.shape==(12,32,32,3)
            panels[key] = bands.split(images)
            y = 32+88*(s*6+j)
            paint.text((5,y+30),key,fill='black')
            for i,rgb in enumerate(images):
                x = 155+82*i
                paint.text((x+26,6),str(i),fill='black')
                board.paste(Image.fromarray(rgb).resize((80,80),Image.Resampling.NEAREST),(x,y))
    model,processor = meter.model_assets()
    rng = np.random.default_rng(291203047)
    rw = frequencies(rng,labels,1999)
    gw = frequencies(rng,np.zeros(12),1999)
    arrays,results = dict(labels=labels,gw=gw,rw=rw),{}
    for view in ('rgb','low','detail'):
        feat = {k:meter.features(p[view],model,processor) for k,p in panels.items()}
        arrays.update({k+'_'+view:v for k,v in feat.items()})
        if view=='rgb':
            with np.load(bit.QC/'controls.npz') as qc:
                np.testing.assert_array_equal(feat['ref'],qc['true_ref_cls'])
            with np.load(OLD/'features.npz') as old:
                for seed in SEEDS:
                    for a in ('raw','med'):
                        np.testing.assert_allclose(feat[f'{seed}_{a}'],old[f'36_{seed}_{a}'],atol=2e-5,rtol=0)
            coverage = {k:meter.cover(v,feat['ref'],radius) for k,v in feat.items() if k!='ref'}
        rows = [panel_score({a:feat[f'{seed}_{a}'] for a in ORDER},feat['ref'],labels,gw,rw)
                for seed in SEEDS]
        results[view] = {str(s):summarize(x) for s,x in zip(SEEDS,rows,strict=True)}
        results[view]['mean'] = summarize([np.mean(pair,axis=0) for pair in zip(*rows,strict=True)])
        print(view,results[view]['mean']['scores'],flush=True)
    main = results['rgb']
    gates = dict(both=all(main[str(s)]['diffs']['main']['delta']<=-.1 for s in SEEDS),
        upper=main['mean']['diffs']['main']['basic95'][1]<0,
        coverage=all(coverage[f'{s}_uni']['covered']>=coverage[f'{s}_bpe']['covered'] for s in SEEDS),
        cost=all(stats[f'{s}_uni']['forward']<=stats[f'{s}_bpe']['forward']*1.05 for s in SEEDS),
        legal=all(v['successes']==12 for v in stats.values()))
    with (out/'features.npz').open('xb') as file:
        np.savez_compressed(file,**arrays)
    board.save(out/'paired.png')
    save(out/'report.json',dict(results=results,stats=stats,coverage=coverage,radius=radius,
        gates=gates,advance=all(gates.values()),lock=sha(out/'lock.json'),features=sha(out/'features.npz'),
        panels={p.name:sha(p) for p in out.glob('*-panel.json')},formal_read=False))
    print(gates,flush=True)


if __name__=='__main__':
    folder,phase = setup()
    assert phase=='score'
    score(folder)
