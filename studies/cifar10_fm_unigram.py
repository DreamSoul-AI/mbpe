"""Frozen 768-way tokenizer contrast, native CPU discrete flow training."""
from pathlib import Path
from hashlib import sha256
from unittest.mock import patch

import numpy as np
import torch

from cifar10_fm_hilbert import (OLD, SEEDS, TARGET, batches, bills, bit, flow,
                                inverse, prior, read, save, scan, setup, sha)

ROOT = Path('tmp/2026-12-12-cifar-unigram-flow')
PARSE = Path('tmp/2026-12-12-cifar-paid-parse/run-r01')
ARMS = {'bpe': 'rank512', 'uni': 'unigram768'}
V = 768


def source(arm):
    folder = PARSE/'small'/ARMS[arm]
    words = [bytes.fromhex(v) for v in read(folder/'words.json')['words_hex']]
    assert len(words)==len(set(words))==V
    assert words[:256]==[bytes([i]) for i in range(256)] and min(map(len,words[256:]))>=2
    rows = []
    with np.load(folder/'streams.npz') as z:
        for role,count in [('fit',80),('dev',20)]:
            ids = z[role+'_ids'].astype(np.int64)
            lengths = z[role+'_lengths']
            assert len(lengths)==count and len(ids)==sum(map(int,lengths))
            assert ids.min()>=0 and ids.max()<V
            rows.extend(np.split(ids,np.cumsum(lengths)[:-1]))
    return words,rows


def expand(words,ids):
    if ids.ndim!=1 or not len(ids) or ids.dtype.kind not in 'iu' or ids.min()<0 or ids.max()>=V:
        raise ValueError('Invalid token stream')
    row = np.frombuffer(b''.join(words[i] for i in ids),np.uint8)
    if row.size!=3072:
        raise ValueError('Invalid byte length')
    return inverse(row,'row')[0].copy()


def initial(seed):
    torch.manual_seed(seed)
    base = prior.NATIVE_ENDPOINT(256)
    torch.manual_seed(seed)
    model = prior.NATIVE_ENDPOINT(V)
    with torch.no_grad():
        model.embedding.weight[:256].copy_(base.embedding.weight[:256])
        model.embedding.weight[V].copy_(base.embedding.weight[256])
        model.input.load_state_dict(base.input.state_dict())
        model.body.load_state_dict(base.body.state_dict())
        model.head.weight[:256].copy_(base.head.weight)
        model.head.bias[:256].copy_(base.head.bias)
    assert flow.overlay(base)==flow.overlay(model)
    return model


def prepare(out):
    fit,dev,labels,roles = bit.truth()
    old = read(OLD/'inputs-lock.json')
    assert not old['formal_read'] and roles['fit']==old['fit'] and roles['seen_diagnostic']==old['ref']
    report,small = read(PARSE/'small.json'),read(PARSE/'small/lock.json')
    assert not report['formal_or_sealed_read'] and not small['formal_or_sealed_read']
    assert all(sha(Path(p))==v for p,v in small['assets'].items())
    assets = [ROOT/'protocol.md',OLD/'inputs-lock.json',PARSE/'small.json',PARSE/'small/lock.json',
              Path(__file__),Path(flow.__file__),Path(flow.pilot.__file__),Path(prior.__file__),
              Path('studies/cifar10_fm_hilbert.py'),Path('studies/cifar10_fm_sample_shards.py'),
              Path('studies/cifar10_fm_endpoint_conditional.py')]
    ix = np.random.default_rng(291210380).choice(80,size=12)
    roster,budget,detail = {},{},{}
    for arm,name in ARMS.items():
        words,rows = source(arm)
        folder = PARSE/'small'/name
        stamp = report['states'][name]
        for file,key in [('streams.npz',stamp['stream_sha256']),('predictor.side',stamp['side']['side_sha256'])]:
            assert sha(folder/file)==key
            assets.append(folder/file)
        assets.append(folder/'words.json')
        if arm=='uni':
            assert [w.hex() for w in words]==small['words_hex']
        else:
            assert list(map(len,rows[:80]))==small['rank_fit_lengths']
        for i,entry in enumerate(stamp['images']):
            assert sha(Path(entry['path']))==entry['frame_sha256']
            assert entry['rgb8_sha256']==old['ref'][i]
        widths = np.asarray(list(map(len,words)))
        freq = np.bincount(np.concatenate(rows[:80]),minlength=V)
        detail[arm] = []
        for i,(rgb,ids) in enumerate(zip(np.concatenate([fit,dev]),rows,strict=True)):
            np.testing.assert_array_equal(expand(words,ids),rgb)
            detail[arm].append(dict(tokens=len(ids),multi=int((widths[ids]>1).sum()),
                multi_bytes=int(widths[ids][widths[ids]>1].sum()),unseen=int((freq[ids]==0).sum()),
                rgb=bit.rgb_hash(rgb),id_sha256=sha256(ids.tobytes()).hexdigest()))
        roster[arm] = [k | dict(fit_index=int(i),bpe_length=len(rows[i]))
                       for k,i in zip(old['identities'],ix,strict=True)]
        budget[arm] = {str(seed):bills(rows,seed,V) for seed in SEEDS}
        print(arm,np.bincount(widths),[(k,b['steps'],b['work']) for k,b in budget[arm].items()])
    assert len(set(k['identity'] for k in roster['bpe']))==12
    for seed in SEEDS:
        b,u = [budget[a][str(seed)]['work'] for a in ARMS]
        assert abs(u/b-1)<=.01 and max(abs(u/TARGET-1),abs(b/TARGET-1))<=.05
        assert flow.overlay(initial(seed))==old['known'][f'36-{seed}-raw']['initial']
    save(out/'lock.json',dict(fit=old['fit'],dev=old['ref'],labels=labels.tolist(),budget=budget,
        detail=detail,roster=roster,sources={str(k):sha(k) for k in assets},formal_read=False,
        torch=torch.__version__,numpy=np.__version__,cpu_threads=torch.get_num_threads()))


def locked(out):
    lock = read(out/'lock.json')
    assert not lock['formal_read'] and all(sha(Path(k))==v for k,v in lock['sources'].items())
    return lock


def train(out,seed):
    lock = locked(out)
    assert seed in SEEDS
    if seed==SEEDS[1]:
        assert read(out/f'{SEEDS[0]}-panel.json')['successes']==24
    for arm in ARMS:
        _,rows = source(arm)
        model = initial(seed)
        full = sha256(b''.join(x.detach().numpy().tobytes() for x in model.parameters())).hexdigest()
        plan = lock['budget'][arm][str(seed)]
        state = {}
        with patch.object(flow.pilot,'Endpoint',return_value=model) as factory:
            _,_,trace,work,seconds,_,_ = flow.train(rows[:80],V,V,torch.device('cpu'),TARGET,seed=seed,
                capture=state,schedule=map(np.array,batches(seed,80)),
                step_noise=lambda i:prior.old_high.noise_seed(seed,i))
            factory.assert_called_once_with(V)
        assert work==plan['work']==state['total'] and len(trace)==plan['steps']
        assert all(np.isfinite(r['loss']) for r in trace)
        assert {int(s['step']) for s in state['optimizer']['state'].values()}=={len(trace)}
        cost,rng = prior.trace_check(trace,seed,rows,V)
        assert cost==work and torch.equal(rng,state['rng'])
        paid = sum(2*max(r['active_lengths']) for r in trace)
        valid = sum(sum(r['active_lengths']) for r in trace)
        head = sum(r['conv_train_flop']['head'] for r in trace)
        assert work==paid*6*(936+1728+24*V) and head==paid*6*24*V
        path = out/f'{seed}-{arm}.pt'
        with path.open('xb') as fp:
            torch.save(state,fp)
        save(path.with_suffix('.json'),dict(full_initial=full,common=state['initial'],seed=seed,steps=len(trace),
            work=work,head=head,paid=paid,valid=valid,seconds=seconds,lock=sha(out/'lock.json'),
            sha256=sha(path),parameters=sum(p.numel() for p in model.parameters()),trace=trace))
        print(seed,arm,len(trace),paid,valid,head,work,seconds,flush=True)
    b,u = [read(out/f'{seed}-{arm}.json') for arm in ARMS]
    assert b['full_initial']==u['full_initial']
    assert all(all(x[k]==y[k] for k in ('fit_indices','noise_times','noise_seed'))
               for x,y in zip(b['trace'],u['trace']))


if __name__=='__main__':
    folder,phase = setup()
    if phase=='prepare':
        prepare(folder)
    elif phase in ('train291203','train291204'):
        train(folder,int(phase[5:]))
    else:
        raise ValueError(phase)
