"""Native 16-step CPU requests with a fitted count prior and exact byte conditioning."""
import json
from time import perf_counter
from pathlib import Path

import numpy as np
import torch
from PIL import Image

import cifar10_fm_endpoint_conditional as exact
from cifar10_fm_compute import convolution_terms
from cifar10_fm_hilbert_rgb import digest
from cifar10_fm_sample_shards import generate
from cifar10_fm_unigram import (ARMS, SEEDS, V, bit, expand, locked, prior, read, save,
                                scan, setup, sha, source)


def load_model(out,seed,arm):
    path = out/f'{seed}-{arm}.pt'
    note = read(path.with_suffix('.json'))
    assert note['lock']==sha(out/'lock.json') and note['sha256']==sha(path)
    state = torch.load(path,map_location='cpu',weights_only=True)
    # Torch stores conv_shapes as pairs of lists, JSON maps tuples to arrays.
    assert state['total']==note['work'] and json.loads(json.dumps(state['trace']))==note['trace']
    model = prior.NATIVE_ENDPOINT(V)
    model.load_state_dict(state['model'])
    return model.eval(),note['sha256']


def request(model,words,key):
    widths = np.asarray(list(map(len,words)))
    n = key['bpe_length']
    times,states = {},[]
    def capture(_,args):
        x,t,active = args
        assert active.all() and x.shape==(1,n) and t.item()==len(states)/16
        states.append(x[0].numpy().astype(np.uint16))

    def endpoint(scores,free,item,timing):
        assert scores.shape==(n,V) and scores.dtype==np.float32
        start = perf_counter()
        logp,groups,lens,_ = exact.prepare(scores,widths,n)
        extra = 3072-n
        assert lens[0]==1
        ready = perf_counter()
        dp = exact.suffix(groups,lens-1,extra)
        built = perf_counter()
        ids = exact.exact_sample(logp,widths-1,dp,extra,item['constraint_seed'])
        sampled = perf_counter()
        rgb = expand(words,ids)
        end = perf_counter()
        timing.update(aggregate_s=ready-start,dp_s=built-ready,draw_s=sampled-built,
                      constraint_s=sampled-start,decode_s=end-sampled)
        logz = float(dp[0,extra])
        assert np.isfinite(logz) and logz<=1e-8
        return dict(failure=None,free_bytes=int(widths[free].sum()),score_sha256=digest(scores),
                    nll_length=-logz,expected_bytes=float(np.exp(groups).sum(0)@lens),
                    dp_bytes=dp.nbytes,exact_multibyte=int((widths[ids]>1).sum()),
                    exact_multibyte_bytes=int(widths[ids][widths[ids]>1].sum()),
                    free_multibyte=int((widths[free]>1).sum())),ids,free,rgb

    record,hooks,weights = bit.forward_meter(model)
    hooks.append(model.register_forward_pre_hook(capture))
    try:
        status,ids,free,rgb = generate(model,words,None,[key],timings=times,endpoint=endpoint)[0]
    finally:
        for hook in hooks:
            hook.remove()
    if status['failure'] is not None:
        raise ValueError(status['failure'])
    assert len(record)==48 and len(states)==16 and len(ids)==len(free)==n
    layers = [convolution_terms(record[i:i+3],weights) for i in range(0,48,3)]
    work = sum(v['forward'] for step in layers for v in step.values())
    assert work==16*2*n*(936+1728+24*V)
    np.testing.assert_array_equal(scan(rgb,'row')[0],np.frombuffer(b''.join(words[i] for i in ids),np.uint8))
    times['to_rgb_s'] = times['flow_s']+times['constraint_s']+times['decode_s']
    return key | status | dict(timing=times,forward=work,head=16*2*n*24*V,
           state_sha256=digest(np.stack(states)),rgb_sha256=digest(rgb),ids_sha256=digest(ids),
           free_sha256=digest(free)),ids,free,rgb,np.stack(states)


@torch.inference_mode()
def sample(out,seed,cross):
    lock = locked(out)
    assert seed in SEEDS
    if cross:
        assert all(read(out/f'{s}-panel.json')['successes']==24 for s in SEEDS)
    images = out/'images'
    images.mkdir(exist_ok=True)
    result = {}
    suffix = '-cross' if cross else ''
    for arm in ARMS:
        name = arm+suffix
        prefix = f'{seed}-{name}'
        other = 'bpe' if arm=='uni' else 'uni'
        count = other if cross else arm
        words,_ = source(arm)
        model,proof = load_model(out,seed,arm)
        members,all_rgb,bundle = [],[],{}
        for i,key in enumerate(lock['roster'][count]):
            try:
                if cross:
                    assert key['bpe_length']!=lock['roster'][arm][i]['bpe_length']
                status,ids,free,rgb,states = request(model,words,key)
                image = images/f'{prefix}-{i:02d}.png'
                Image.fromarray(rgb).save(image)
                with Image.open(image) as check:
                    np.testing.assert_array_equal(np.array(check),rgb)
                if cross:
                    with np.load(out/f'{seed}-{other}-samples.npz') as same_n:
                        np.testing.assert_array_equal(states[0],same_n[f'states_{i:02d}'][0])
                members.append(status | dict(png_sha256=sha(image)))
                bundle[f'ids_{i:02d}'],bundle[f'free_{i:02d}'] = ids,free
                bundle[f'states_{i:02d}'] = states
                all_rgb.append(rgb)
            except (ValueError,AssertionError,RuntimeError,IndexError,FloatingPointError,OSError) as exc:
                members.append(key | dict(failure=repr(exc)))
                print('failure',prefix,i,repr(exc),flush=True)
        path = out/f'{prefix}-samples.npz'
        with path.open('xb') as fp:
            np.savez_compressed(fp,**bundle,rgb=np.array(all_rgb))
        result[name] = dict(attempts=12,successes=len(all_rgb),sha256=sha(path),rows=members,
                            checkpoint=proof,count_prior=count)
        print(seed,name,len(all_rgb),sum(v.get('forward',0) for v in members),flush=True)
    successes = sum(x['successes'] for x in result.values())
    save(out/f'{seed}{suffix}-panel.json',dict(successes=successes,cells=result,
        lock=sha(out/'lock.json'),reader=sha(Path(__file__))))
    if successes!=24:
        raise ValueError('Incomplete panel, no replacements')


if __name__=='__main__':
    folder,phase = setup()
    if phase.startswith('sample'):
        sample(folder,int(phase[6:12]),phase.endswith('cross'))
    else:
        raise ValueError(phase)
