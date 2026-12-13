"""Locked 12-pair fixed-point FM comparison on the approved seen panel."""
import numpy as np
from PIL import Image, ImageDraw
import torch

from cifar10_fm_bit44 import OLD, QC
from cifar10_fm_hilbert_rgb import ASSET, frequencies, kernel, meter, mmd, sampled_effect
from cifar10_fm_joint_pixel import (ARMS, FORWARD, SEEDS, binding, digest, inputs,
                                    read, save, setup, sha)


def panel(out, seed, arm, cell, roster):
    path = out/f'{seed}-{arm}.npz'
    assert sha(path)==cell['sha256'] and cell['steps']==16
    assert cell['attempts']==cell['successes']==12
    with np.load(path) as pack:
        rgb = pack['rgb']
        assert rgb.shape==(12,32,32,3) and rgb.dtype==np.uint8
        assert pack['states'].shape==(12,16,3072) and pack['tokens'].shape==(12,3072)
    rows = cell['rows']
    for i,(q,key) in enumerate(zip(rows,roster,strict=True)):
        assert all(q[k]==v for k,v in key.items()) and q['failure'] is None
        assert q['work']==FORWARD and q['free_bytes']==3072
        path = out/'images'/f'{seed}-{arm}-{i:02}.png'
        assert sha(path)==q['png_sha256'] and digest(rgb[i].tobytes())==q['sha256']
        with Image.open(path) as image:
            np.testing.assert_array_equal(rgb[i],np.array(image))
    timing = {k:sum(q['timing'][k] for q in rows) for k in rows[0]['timing']}
    timing.update({k:sum(q[k] for q in rows) for k in ('inverse_s','total_s')})
    return rgb,dict(attempts=len(rows),successes=cell['successes'],seconds=timing,
                    forward=sum(q['work'] for q in rows))


def compare(points,draws,deletions):
    pt = dict(zip(ARMS,points,strict=True))
    pairs = {}
    for j,base in enumerate(ARMS[:2]):
        d = float(pt['joint']-pt[base])
        interval = 2*d-np.quantile(draws[2]-draws[j],[.975,.025])
        loo = deletions[2]-deletions[j]
        pairs[base] = dict(delta=d,basic95=interval.tolist(),drop_identity=loo[:12].tolist(),
                           drop_class=loo[12:].tolist())
    return dict(scores=pt,joint_minus=pairs)


@torch.inference_mode()
def score(out):
    meta,_ = binding(out)
    doc = read(out/'panels.json')
    assert doc['lock']==sha(out/'fm-lock.json')
    labels = np.asarray(meta['labels'])
    assert labels.shape==(20,) and np.all(np.bincount(labels)==2)
    assert all(sha(ASSET/k)==h for k,h in read(OLD/'inputs-lock.json')['feature_assets'].items())
    radius = read(QC/'qualification.json')['coverage']['radius']
    assert radius==21.968146447665628
    model,processor = meter.model_assets()
    ref = meter.features(inputs(True),model,processor)
    with np.load(QC/'controls.npz') as qc:
        np.testing.assert_array_equal(ref,qc['true_ref_cls'])
    rng = np.random.default_rng(291203047)
    rw = frequencies(rng,labels,1999)
    gw = frequencies(rng,np.zeros(12),1999)
    board = Image.new('RGB',(1064,532),'white')
    paint = ImageDraw.Draw(board)
    arrays = dict(ref=ref,labels=labels,gw=gw,rw=rw)
    stats,coverage,values = {},{},[]
    for s,seed in enumerate(SEEDS):
        scores,draws,deletions = [],[],[]
        for j,arm in enumerate(ARMS):
            key = f'{seed}_{arm}'
            images,stats[key] = panel(out,seed,arm,doc['cells'][key],meta['identity'])
            y = 28+84*(3*s+j)
            paint.text((4,y+32),key,fill='black')
            for i,image in enumerate(images):
                x = 100+80*i
                paint.text((x+32,6),str(i),fill='black')
                board.paste(Image.fromarray(image).resize((78,78),Image.Resampling.NEAREST),(x,y))
            f = meter.features(images,model,processor)
            arrays[key] = f
            if arm!='joint':
                with np.load(OLD/'features.npz') as old:
                    np.testing.assert_allclose(f,old['36_'+key],atol=2e-5,rtol=0)
            coverage[key] = meter.cover(f,ref,radius)
            scores.append(mmd(f,ref))
            draws.append(sampled_effect(kernel(f,f),kernel(f,ref),gw,rw))
            deletions.append([mmd(np.delete(f,i,0),ref) for i in range(12)]+
                             [mmd(f,ref[labels!=i]) for i in range(10)])
        values.append(tuple(map(np.asarray,(scores,draws,deletions))))
    results = {str(s):compare(*v) for s,v in zip(SEEDS,values,strict=True)}
    results['mean'] = compare(*(np.mean(pair,axis=0) for pair in zip(*values,strict=True)))
    gates = dict(both=all(results[str(s)]['joint_minus']['med']['delta']<=-.10 for s in SEEDS),
                 upper=results['mean']['joint_minus']['med']['basic95'][1]<0,
                 coverage=all(coverage[f'{s}_joint']['covered']>=coverage[f'{s}_med']['covered']
                              for s in SEEDS),legal=all(x['successes']==12 for x in stats.values()))
    with (out/'features.npz').open('xb') as file:
        np.savez_compressed(file,**arrays)
    board.save(out/'paired.png')
    save(out/'fm-report.json',dict(results=results,stats=stats,coverage=coverage,radius=radius,
        gates=gates,nominate_fm=all(gates.values()),lock=sha(out/'fm-lock.json'),
        features=sha(out/'features.npz'),panels=sha(out/'panels.json'),formal_read=False))
    print(results['mean']['scores'],gates)


if __name__=='__main__':
    folder,phase = setup()
    assert phase=='score'
    score(folder)
