"""Read the previous denoiser inputs, no trajectories or model weights changed."""
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

from cifar10_joint_mechanism import hist
from cifar10_joint_propagation import (AMP, ARMS, OLD, POS, ROLES, X, Y, arrays, base, guard,
                                       read, save, setup, sha, source)

BINS = [-32,-8,-2,0,2,8,32]
U = np.bincount(np.digitize(np.arange(256).astype(np.int8),BINS))/256
AXES = ('column','interior','horizontal_dep','vertical_dep')


def identity_test():
    truth = np.array([[1,3,4],[2,1,5],[4,2,3]],float)/25
    noise = np.array([.2,.3,.5])
    assert np.isclose(truth.sum(),1)
    def centered(p):
        return p-np.outer(p.sum(1),p.sum(0))
    for t in np.arange(17)/16:
        expected = np.zeros_like(truth)
        for x,y,u,v,a,b in np.ndindex(3,3,3,3,2,2):
            p = (truth[x,y]*noise[u]*noise[v]*(t if a else 1-t)*(t if b else 1-t))
            expected[x if a else u,y if b else v] += p
        np.testing.assert_allclose(centered(expected),t**2*centered(truth),atol=1e-15)
        np.testing.assert_allclose(expected.sum(1),t*truth.sum(1)+(1-t)*noise,atol=1e-15)


def direction(h,k):
    return h[k] if k.endswith('_dep') else h[k]-U


def projection(h,axis):
    return np.array([np.vdot(direction(h,k),direction(axis,k))/
                     np.vdot(direction(axis,k),direction(axis,k)) for k in AXES])


def combine(histograms,remove=None):
    h = {}
    for key in ('column','interior','horizontal','vertical'):
        a = np.stack([x[key] for x in histograms])
        h[key] = a.mean(0) if remove is None else (a.sum(0)-a[remove])/(len(a)-1)
        if key in ('horizontal','vertical'):
            p = h[key]
            h[key+'_dep'] = p-p.sum(1,keepdims=True)*p.sum(2,keepdims=True)
    return h


def curves(out,samples):
    meta = read(OLD/'fm-lock.json')
    doc = read(out/'mechanism.json')
    traces = {}
    with np.load(out/'histograms.npz') as stored:
        for arm in ARMS:
            axis = hist(samples['fit_'+arm][1])
            ref = hist(samples['dev_'+arm][1])
            traces['dev_'+arm] = projection(ref,axis)
            for seed in base.SEEDS:
                key = f'{seed}_{arm}'
                with np.load(OLD/f'{seed}-{arm}.npz') as z:
                    a = np.concatenate([z['states'],z['tokens'][:,None]],1)
                assert a.shape==(12,17,3072) and a.dtype==np.uint8
                for row,item in zip(a,meta['roster'],strict=True):
                    gen = torch.Generator().manual_seed(item['flow_seed'])
                    np.testing.assert_array_equal(row[0],torch.randint(256,(3072,),generator=gen).numpy())
                grid = a.reshape(12,17,16,16,2,2,3).transpose(0,1,2,4,3,5,6).reshape(12,17,32,32,3)
                np.testing.assert_array_equal(grid[:,16],samples[key][1])
                path = []
                for step in range(17):
                    per_image = [hist(g[None]) for g in grid[:,step]]
                    h = combine(per_image)
                    path.append([projection(combine(per_image,i),axis) for i in [None,*range(12)]])
                for name in AXES:
                    np.testing.assert_allclose(h[name],stored[f'{key}_native_{name}'],atol=1e-14)
                traces[key] = np.array(path)
                shuffled = {name:stored[f'{key}_shuffle_{name}'] for name in AXES}
                traces[key+'_shuffle'] = projection(shuffled,axis)
                assert len(doc['residual'][key+'_native'])==6
    t = np.arange(17)/16
    traces['analytic'] = np.stack([t,t,t*t,t*t],1)
    arrays(out,'trajectory',**traces)
    result = {'axes':list(AXES),'fit_noising':traces['analytic'].tolist()}
    for name,v in traces.items():
        if v.ndim==3:
            result[name] = dict(curve=v[:,0].tolist(),minimum=v[:,1:].min(1).tolist(),
                                maximum=v[:,1:].max(1).tolist())
        elif v.ndim==1:
            result[name] = v.tolist()
    return result


def heatmap(values,out):
    board = Image.new('RGB',(1060,640),'white')
    pen = ImageDraw.Draw(board)
    font = ImageFont.load_default(size=17)
    pen.text((18,6),'20 real development images   /   G residual +1   /   mean over 10 source sites',fill='black',font=font)
    for j,kind in enumerate(('Any RGB change','After feedback anchors','Mean |RGB error|','After feedback anchors')):
        pen.text((90+j*240,37),kind,fill='black',font=font)
    for i,arm in enumerate(ARMS):
        y = 72+242*i
        pen.text((12,y+98),arm.upper(),fill='black',font=font)
        for j,k in enumerate(('hit','l1')):
            for state in range(2):
                x = 92+(2*j+state)*240
                a = values['dev_'+arm+'_'+k][0,state]
                val = a if j==0 else np.log1p(a)/np.log(256)
                assert val.max()<=1
                rgb = np.rint(np.array([243,247,251])+val[...,None]*np.array([-231,-188,-137])).astype('uint8')
                board.paste(Image.fromarray(rgb).resize((224,224),Image.Resampling.NEAREST),(x,y))
    for j in range(2):
        x = 92+480*j
        for k in range(450):
            pen.line((x+k,565,x+k,577),fill=tuple(np.rint([243,247,251]+k/449*np.array([-231,-188,-137])).astype(int)))
        pen.text((x,583),'0',fill='black',font=font)
        pen.text((x+180,583),'0.5' if not j else '15',fill='black',font=font)
        pen.text((x+410,583),'1' if not j else '255',fill='black',font=font)
        pen.text((x,610),'Fraction, linear' if not j else 'Mean absolute channel error, log(1+x)',fill='black',font=font)
    board.save(out/'influence.png')


def severity(out,samples):
    saved = read(out/'sources.json')
    far = X+Y-POS.sum(1)[:,None,None]>=8
    records,maps = {},{}
    with np.load(out/'faults.npz') as primary:
        for key,(original,_) in samples.items():
            guard()
            path = out/(key+'-rgb.npz')
            assert sha(path)==saved['proof'][key]['faults']
            with np.load(path) as z:
                delta = abs(z['rgb'].astype(np.int16)-original[:,None,None,None])
            peak = delta.max(-1)
            mass = delta.sum(-1)
            maps[key+'_hit'] = (peak>0).mean((0,1))
            maps[key+'_l1'] = mass.mean((0,1))/3
            data = []
            for lo,hi in ((1,2),(3,15),(16,127),(128,255)):
                pick = (peak>=lo)&(peak<=hi)&far[None,:,None,None]
                data.append(np.stack([pick.sum((-2,-1)),(mass*pick).sum((-2,-1))/3072],-1))
            by = np.stack(data,-2)
            np.testing.assert_allclose(by.sum(-2),primary[key][...,2:4],atol=1e-10)
            maps[key+'_severity'] = by
            records[key] = dict(by_peak=by.mean((0,1)).tolist(),
                median_over_images=np.median(by.sum(-2).mean(1),axis=0).tolist())
    arrays(out,'amplitude',**maps)
    heatmap(maps,out)
    return records


if __name__=='__main__':
    folder,phase = setup()
    assert phase=='trajectory'
    identity_test()
    samples,_ = source()
    result = curves(folder,samples)
    effects = severity(folder,samples)
    save(folder/'supplement.json',dict(trajectory=result,far=effects,limits=[2,15,127,255],
        lock=sha(folder.parent/'trajectory-lock.md'),script=sha(Path(__file__)),formal=False))
    for s in base.SEEDS:
        for arm in ARMS:
            print(s,arm,result[f'{s}_{arm}']['curve'][-1])
