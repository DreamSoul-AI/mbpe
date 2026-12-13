"""Fixed reference, 12 identities per stream. All seeds and streams share resampling weights."""
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
import torch

from cifar10_fm_bit44 import OLD as BENCH, QC
from cifar10_fm_hilbert_rgb import ASSET, frequencies, kernel, meter, mmd, sampled_effect
from cifar10_joint_mechanism import hist
from cifar10_joint_propagation import guard
from cifar10_joint_trajectory import projection
from cifar10_med_last_pair import (ARMS, N, OLD, R, base, codec, inputs, locked, read, save, setup, sha)

DIFFS = {'near_ind':(1,0),'near_far':(1,2),'far_ind':(2,0)}


def contrasts(points,replicates,projections):
    result = {}
    for key,(i,j) in DIFFS.items():
        delta = float(points[i]-points[j])
        result[key] = dict(quality=delta,basic95=(2*delta-np.quantile(replicates[i]-replicates[j],
                           [.975,.025])).tolist(),xy=(projections[i]-projections[j]).tolist(),
                           dependence=float((projections[i]-projections[j]).mean()))
    return dict(scores=points.tolist(),xy=projections.tolist(),diffs=result)


def check_panels(out,lock,doc,seed):
    rows = [row for row in doc['rows'] if row['seed']==seed]
    ids,rgb = [],[]
    switches = []
    for i,(item,row) in enumerate(zip(lock['roster'],rows,strict=True)):
        assert all(row[k]==v for k,v in item.items()) and row['failure'] is None
        assert row['successes']==R*3 and row['refresh'][-1]==N and row['original']['work']==base.FORWARD
        path = out/f'{seed}-{i:02}.npz'
        assert sha(path)==row['sha256']
        with np.load(path) as z:
            images = z['rgb']
            tokens = z['tokens']
            switches.append(z['source'][:,1]!=np.arange(N))
        for r,j in np.ndindex(R,3):
            rec = row['images'][r*3+j]
            image = images[r,j]
            path = out/'images'/f'{seed}-{i:02}-{r}-{ARMS[j]}.png'
            assert rec['arm']==ARMS[j] and rec['stream']==r
            assert base.digest(image.tobytes())==rec['rgb'] and sha(path)==rec['png']
            with Image.open(path) as png:
                np.testing.assert_array_equal(np.asarray(png),image)
            np.testing.assert_array_equal(codec.med.scan(codec.med.residual(image,'med')),tokens[r,j])
        ids.append(tokens)
        rgb.append(images)
    x = np.stack(ids,axis=2)
    mask = np.stack(switches,axis=1)
    assert not ((x[:,1:]!=x[:,:1])&~mask[:,None]).any()
    grids = x.reshape(R,3,12,16,16,2,2,3).transpose(0,1,2,3,5,4,6,7).reshape(R,3,12,32,32,3)
    return np.stack(rgb,axis=2),grids,dict(switches=int(mask.sum()),positions=mask.size,
            changed_vs_independent=[int((x[:,j]!=x[:,0]).sum()) for j in [1,2]])


def display(board,s,seed,r,images):
    ink = ImageDraw.Draw(board)
    for j,arm in enumerate(ARMS):
        y = 28+(s*3+j)*84
        ink.text((5,y+26),str(seed),fill='black')
        ink.text((5,y+40),arm,fill='black')
        for i,rgb in enumerate(images[j]):
            x = 98+80*i
            ink.text((x+26,5),str(i),fill='black')
            board.paste(Image.fromarray(rgb).resize((78,78),Image.Resampling.NEAREST),(x,y))


@torch.inference_mode()
def score(out):
    lock = locked(out)
    doc = read(out/'endpoints.json')
    assert doc['lock']==sha(out/'lock.json') and doc['planned']==doc['successes']==288
    assert doc['source']==sha(Path('studies/cifar10_med_last_generate.py'))
    old = read(OLD/'fm-report.json')
    assert sha(OLD/'features.npz')==old['features']
    assert all(sha(ASSET/k)==h for k,h in read(BENCH/'inputs-lock.json')['feature_assets'].items())
    labels = np.asarray(read(base.SOURCE/'protocol.json')['labels'])
    assert np.all(np.bincount(labels)==2)
    reader,transform = meter.model_assets()
    ref = meter.features(inputs(True),reader,transform)
    with np.load(OLD/'features.npz') as z:
        np.testing.assert_array_equal(z['ref'],ref)
        np.testing.assert_array_equal(z['labels'],labels)
    with np.load(QC/'controls.npz') as z:
        np.testing.assert_array_equal(z['true_ref_cls'],ref)
    with np.load(OLD/'fit-tokens.npz') as z:
        axis = hist(np.stack([codec.med.offset_inverse(v,32,32) for v in z['med']]))
    rng = np.random.default_rng(291203047)
    rw = frequencies(rng,labels,1999)
    gw = frequencies(rng,np.zeros(12),1999)
    boards = [Image.new('RGB',(1064,532),'white') for _ in range(R)]
    arrays = dict(ref=ref,labels=labels,rw=rw,gw=gw)
    results,panels,counts,values = {},{}, {},[]
    for s,seed in enumerate(base.SEEDS):
        guard()
        name = str(seed)
        rgb,grid,counts[name] = check_panels(out,lock,doc,seed)
        feat = np.empty((R,3,12,ref.shape[1]))
        scores = np.empty((R,3))
        draws = np.empty((R,3,len(gw)))
        projections = np.empty((R,3,2))
        for r in range(R):
            display(boards[r],s,seed,r,rgb[r])
            for j in range(3):
                f = meter.features(rgb[r,j],reader,transform)
                feat[r,j] = f
                projections[r,j] = projection(hist(grid[r,j]),axis)[2:]
                scores[r,j] = mmd(f,ref)
                draws[r,j] = sampled_effect(kernel(f,f),kernel(f,ref),gw,rw)
        arrays[name] = feat
        panels[name] = dict(scores=scores.tolist(),xy=projections.tolist())
        v = tuple(x.mean(0) for x in (scores,draws,projections))
        values.append(v)
        results[name] = contrasts(*v)
        print(seed,results[name],flush=True)
    results['mean'] = contrasts(*(np.mean(x,axis=0) for x in zip(*values,strict=True)))
    gates = {}
    for key in ('near_ind','near_far'):
        comparisons = [results[str(seed)]['diffs'][key] for seed in base.SEEDS]
        gates[key] = dict(geometry=all(x['dependence']>=.02 and min(x['xy'])>=0 for x in comparisons),
                          quality=all(x['quality']<=-.1 for x in comparisons),
                          upper=results['mean']['diffs'][key]['basic95'][1]<0)
    for r,board in enumerate(boards):
        board.save(out/f'paired-{r}.png')
    with (out/'features.npz').open('xb') as f:
        np.savez_compressed(f,**arrays)
    save(out/'results.json',dict(order=ARMS,xy=['horizontal','vertical'],raw=panels,
         totals=results,gates=gates,advance=all(all(g.values()) for g in gates.values()),
         accounting=counts,feature_sha256=sha(out/'features.npz'),endpoints=sha(out/'endpoints.json'),
         source=sha(Path(__file__)),formal=False))
    print(results['mean'],gates)


if __name__=='__main__':
    folder,phase = setup()
    assert phase=='score'
    score(folder)
