"""Held-out denoising decomposition and an independent, centered width polynomial check."""
from itertools import product

import numpy as np
import torch

from cifar10_fm_unigram import (ARMS, ROOT, SEEDS, V, flow, locked, read, save,
                                setup, sha, source)
from cifar10_fm_unigram_rgb import digest, load_model


def normalize(a):
    m = a.max(1)
    z = m+np.log(np.exp(a-m[:,None]).sum(1))
    return a-z[:,None],z


def coefficients(logq,extra,k):
    """Return log P(sum=k), conditional marginals. Uniform exponential tilt cancels."""
    n = len(logq)
    if not 0<k<n*extra.max():
        raise ValueError('This cross-check needs an interior target')
    left,right = -64.,64.
    for _ in range(55):
        theta = (left+right)/2
        adjusted,z = normalize(logq+theta*extra)
        q = np.exp(adjusted)
        if q.sum(0)@extra < k:
            left = theta
        else:
            right = theta
    assert abs(q.sum(0)@extra-k)<1e-7
    f = np.zeros((n+1,k+1))
    f[0,0] = 1
    for i in range(n):
        for d,w in zip(extra,q[i],strict=True):
            if d<=k:
                f[i+1,d:] += w*f[i,:k+1-d]
    value = f[-1,k]
    assert value>0 and np.isfinite(value)
    # r[s] is the mass of a continuation from a prefix whose excess is s.
    r = np.zeros(k+1)
    r[k] = 1
    posterior = np.zeros_like(q)
    for i in reversed(range(n)):
        previous = np.zeros_like(r)
        for j,d in enumerate(extra):
            if d<=k:
                w = q[i,j]*r[d:]
                posterior[i,j] = f[i,:k+1-d]@w/value
                previous[:k+1-d] += w
        r = previous
    assert abs(r[0]/value-1)<1e-7
    assert np.max(abs(posterior.sum(1)-1))<1e-7 and abs(posterior.sum(0)@extra-k)<1e-6
    return float(np.log(value)+z.sum()-theta*k),posterior


def self_test():
    extra = np.array([0,1,4])
    q = np.array([[.7,.2,.1],[.6,.15,.25],[.19,.01,.8]])
    for target in (1,4,5,8):
        total = 0.
        freq = np.zeros_like(q)
        for c in product(range(3),repeat=3):
            if extra[list(c)].sum()==target:
                p = q[range(3),c].prod()
                total += p
                freq[range(3),c] += p
        z,post = coefficients(np.log(q),extra,target)
        assert abs(np.log(total)-z)<1e-12
        np.testing.assert_allclose(freq/total,post,atol=1e-12,rtol=0)
    # Ordinary probability underflows for this case. The finite log mass must survive.
    z,posterior = coefficients(np.tile([0.,-25.],(100,1)),np.arange(2),50)
    from math import comb,log
    assert abs(z-(log(comb(100,50))-1250))<1e-10
    np.testing.assert_allclose(posterior,.5,atol=1e-11,rtol=0)


def grouped(logits,widths):
    logp,_ = normalize(logits.astype(np.float64))
    lens,classes = np.unique(widths,return_inverse=True)
    logq = np.column_stack([normalize(logp[:,widths==d])[1] for d in lens])
    assert np.max(abs(np.exp(logq).sum(1)-1))<1e-10
    return logp,logq,lens,classes


def denoise(model,rows,widths,t):
    result = []
    for i,ids in enumerate(rows):
        clean = torch.tensor(ids,dtype=torch.long)[None]
        clock = torch.tensor([t])
        rng = torch.Generator().manual_seed(291203768+i)
        x = flow.pilot.transition(clean,clock,V,rng)
        y = model(x,clock,torch.ones_like(x,dtype=torch.bool))[0].T.numpy()
        logp,logq,lens,classes = grouped(y,widths)
        target = -logp[np.arange(len(ids)),ids]
        length = -logq[np.arange(len(ids)),classes[ids]]
        content = target-length
        assert content.min()>-1e-10 and widths[ids].sum()==3072
        np.testing.assert_allclose(target,torch.nn.functional.cross_entropy(
            torch.tensor(y,dtype=torch.float64),clean[0],reduction='none').numpy(),atol=1e-11,rtol=0)
        data = dict(i=i,input_sha256=digest(x.numpy()),path_nats_byte=float(target.sum()/3072))
        for k,mask in [('single',widths[ids]==1),('multi',widths[ids]>1),('all',np.ones(len(ids),bool))]:
            data[k] = dict(n=int(mask.sum()),bytes=int(widths[ids][mask].sum()),
                           width=float(length[mask].sum()),content=float(content[mask].sum()),
                           total=float(target[mask].sum()))
        result.append(data)
    totals = {}
    for k in ('all','single','multi'):
        mass = {a:sum(row[k][a] for row in result) for a in result[0][k]}
        totals[k] = dict(n=mass['n'],bytes=mass['bytes'],**{a:mass[a]/mass['n'] for a in ('width','content','total')})
    totals['path_nats_byte'] = float(np.mean([row['path_nats_byte'] for row in result]))
    return dict(images=result,totals=totals)


def replay(out,seed,arm,mode,model,widths):
    name = arm+mode
    cell = read(out/f'{seed}{mode}-panel.json')['cells'][name]
    archive = out/f'{seed}-{name}-samples.npz'
    assert cell['sha256']==sha(archive)
    results = []
    with np.load(archive) as packet:
        for i,row in enumerate(cell['rows']):
            states = packet[f'states_{i:02}']
            assert digest(states)==row['state_sha256']
            x = torch.tensor(states[-1],dtype=torch.long)[None]
            y = model(x,torch.tensor([15/16]),torch.ones_like(x,dtype=torch.bool))[0].T.numpy()
            assert digest(y)==row['score_sha256']
            _,logq,lens,_ = grouped(y,widths)
            extra = 3072-len(logq)
            logz,post = coefficients(logq,lens-1,extra)
            error = abs(logz+row['nll_length'])
            assert error<1e-6
            qcount = np.exp(logq).sum(0)
            pcount = post.sum(0)
            count = np.array([(widths[packet[f'ids_{i:02}']]==d).sum() for d in lens])
            assert count@lens==3072 and abs(qcount@lens-row['expected_bytes'])<1e-6
            results.append(dict(identity=row['identity'],N=len(logq),logz=logz,error=error,lens=lens.tolist(),
                free_mean=qcount.tolist(),conditional_mean=pcount.tolist(),realized=count.tolist(),
                multi_before=float(qcount[1:].sum()),multi_after=float(pcount[1:].sum()),
                long_extra=float((pcount*(lens-1))[lens>=4].sum()),extra=extra))
    return dict(rows=results,max_error=max(r['error'] for r in results),
                long_share=sum(r['long_extra'] for r in results)/sum(r['extra'] for r in results),
                **{k:float(np.mean([r[k] for r in results])) for k in ('multi_before','multi_after','logz')})


@torch.inference_mode()
def run(out):
    locked(out)
    self_test()
    dev,final = {},{}
    for seed in SEEDS:
        for arm in ARMS:
            words,rows = source(arm)
            widths = np.array(list(map(len,words)))
            model,_ = load_model(out,seed,arm)
            key = f'{seed}_{arm}'
            dev[key] = {str(k):denoise(model,rows[80:],widths,k/16) for k in (1,8,15)}
            for mode in ('','-cross'):
                result = replay(out,seed,arm,mode,model,widths)
                final[key+mode] = result
                print(key+mode,result['max_error'],result['long_share'],flush=True)
    save(out/'mechanism.json',dict(dev=dev,final=final,plan=sha(ROOT/'mechanism.md'),
         report=sha(out/'report.json'),enumerated=True))


if __name__=='__main__':
    folder,phase = setup()
    assert phase=='mechanism'
    run(folder)
