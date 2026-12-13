"""Gate-controlled CPU FM for a 42-byte causal fixed-point transform."""
from pathlib import Path
from time import perf_counter
import json

import numpy as np
from PIL import Image
import torch

import cifar10_fm_med_bpe_budget as prior
from cifar10_fm_bit44 import forward_meter
from cifar10_fm_compute import convolution_terms
from cifar10_fm_sample_shards import generate
from cifar10_med_joint import SOURCE, byte, codec, digest, inputs, locked, read, save, setup, sha

ARMS = ('raw','med','joint')
SEEDS = (291203,291204)
WORK = 68835999744
FORWARD = 16*2*3072*(936+1728+6144)


def inverse(grid,w):
    """Recover each diagonal from completed diagonals, one channel at a time."""
    if grid.shape!=(32,32,3) or grid.dtype!=np.uint8 or w.shape!=(21,):
        raise ValueError('Bad residual or coefficient shape')
    plane = np.zeros(grid.shape,dtype=np.int32)
    edge = grid.copy()
    edge[0] = np.cumsum(grid[0],axis=0,dtype=np.uint8)
    plane[:,0] = edge[:,0]
    plane[0] = edge[0]
    for c in (1,2):
        plane[:,:,c] = ((plane[:,:,c]+plane[:,:,0])&255)-plane[:,:,0]
    coeff = np.split(w.astype(np.int32),[6,13])
    for diagonal in range(2,63):
        y = np.arange(max(1,diagonal-31),min(32,diagonal))
        x = diagonal-y
        l,u,d = plane[y,x-1],plane[y-1,x],plane[y-1,x-1]
        base = np.concatenate((u-l,d-l),axis=1)
        for c,wc in enumerate(coeff):
            dot = base@wc[:6]
            if c:
                dot += (plane[y,x,:c]-l[:,:c])@wc[6:]
            value = (l[:,c]+(dot+512)//1024+grid[y,x,c])&255
            if c:
                g = plane[y,x,0]
                value = ((value+g)&255)-g
            plane[y,x,c] = value
    return codec.rgb8(plane.astype(np.uint8))


def binding(out):
    lock = locked(out)
    report = read(out/'report.json')
    assert report['run_fm'] and all(report['gates'].values()) and not report['formal_read']
    assert report['fit_lock']==sha(out/'fit-lock.json')
    meta = byte.locked(SOURCE)
    assert meta['budget']==2**36 and meta['steps']==16 and meta['seed']==list(SEEDS)
    assert lock['fit']==meta['fit'] and len(meta['identity'])==12
    assert len({v['identity'] for v in meta['identity']})==len({v['flow_seed'] for v in meta['identity']})==12
    for arm in ARMS:
        assert report['costs'][arm]['work']==WORK
    _,_,w = codec.unpack((out/'side/joint.side').read_bytes())
    assert w.tolist()==lock['weights']
    return meta,w


def train(out):
    meta,w = binding(out)
    for role in ('fit','dev'):
        with np.load(out/f'{role}-tokens.npz') as data:
            for i,rgb in enumerate(inputs(role=='dev')):
                for arm in ARMS:
                    ids = data[arm][i]
                    np.testing.assert_array_equal(ids,codec.encode(rgb,arm,w))
                np.testing.assert_array_equal(inverse(codec.med.offset_inverse(data['joint'][i],32,32),w),rgb)
    with np.load(out/'fit-tokens.npz') as data:
        rows = data['joint']
        with np.load(SOURCE/'inputs.npz') as source:
            for arm in ('raw','med'):
                np.testing.assert_array_equal(data[arm],source[arm+'_fit'])
    paths = [Path(__file__),SOURCE/'protocol.json',out/'fit-tokens.npz',out/'report.json',
             Path(prior.flow.__file__),Path(prior.flow.pilot.__file__),Path(byte.shards.__file__),
             Path(prior.__file__),Path(prior.old_high.__file__)]
    config = dict(roster=meta['identity'],sources={str(f):sha(f) for f in paths},formal_read=False)
    save(out/'fm-lock.json',config)
    for seed in SEEDS:
        capture = {}
        _,init,trace,total,seconds,_,_ = prior.flow.train(rows,256,256,torch.device('cpu'),2**36,
            seed=seed,capture=capture,schedule=map(np.array,byte.batches(seed,80)),
            step_noise=lambda i:prior.old_high.noise_seed(seed,i))
        work,rng = prior.trace_check(trace,seed,rows,256)
        assert torch.equal(rng,capture['rng']) and work==total==WORK and len(trace)==212
        assert all(np.isfinite(row['loss']) for row in trace)
        assert {int(s['step']) for s in capture['optimizer']['state'].values()}=={212}
        for anchor in ('raw','med'):
            old = read(SOURCE/'train'/f'{seed}-{anchor}.json')
            assert old['initial']==init and old['total_flop']==total
            for a,b in zip(trace,old['trace'],strict=True):
                assert all(json.loads(json.dumps(a[k]))==b[k] for k in prior.old_high.WORK_KEYS)
        path = out/f'{seed}-joint.pt'
        with path.open('xb') as f:
            torch.save(capture,f)
        save(path.with_suffix('.json'),dict(checkpoint_sha256=sha(path),initial=init,trace=trace,
            total_flop=total,steps=len(trace),seed=seed,seconds=seconds,lock=sha(out/'fm-lock.json')))
        print(seed,init,work,seconds,flush=True)


def load(out,seed,arm):
    path = (out if arm=='joint' else SOURCE/'train')/f'{seed}-{arm}.pt'
    note = read(path.with_suffix('.json'))
    assert note['checkpoint_sha256']==sha(path)
    state = torch.load(path,map_location='cpu',weights_only=True)
    assert state['device']=='cpu' and state['seed']==seed and note['initial']==state['initial']
    assert state['total']==WORK and len(state['trace'])==212
    assert json.loads(json.dumps(state['trace']))==note['trace']
    with np.load(out/'fit-tokens.npz') as rows:
        cost,rng = prior.trace_check(state['trace'],seed,rows[arm],256)
    assert cost==WORK and torch.equal(state['rng'],rng)
    model = prior.NATIVE_ENDPOINT(256)
    model.load_state_dict(state['model'])
    return model.eval(),sha(path)


def request(model,key,arm,w):
    records,hooks,weights = forward_meter(model)
    state = []
    def keep(_,args):
        x,t,mask = args
        assert x.shape==(1,3072) and t.item()==len(state)/16 and mask.all()
        state.append(x[0].numpy().astype(np.uint8))
    hooks.append(model.register_forward_pre_hook(keep))
    times = {}
    try:
        tick = perf_counter()
        status,ids,free,domain = generate(model,byte.BYTE_WORDS,None,[key],timings=times)[0]
        if status['failure'] is not None:
            raise ValueError(status['failure'])
        before = perf_counter()
        rgb = inverse(domain,w) if arm=='joint' else codec.med.restore(domain,arm)
        end = perf_counter()
    finally:
        for h in hooks:
            h.remove()
    assert len(state)==16 and len(records)==48 and len(ids)==status['free_bytes']==3072
    assert ids.min()>=0 and ids.max()<=255
    np.testing.assert_array_equal(ids,free)
    np.testing.assert_array_equal(ids,codec.encode(rgb,arm,w))
    work = sum(v['forward'] for i in range(0,48,3)
               for v in convolution_terms(records[i:i+3],weights).values())
    assert work==FORWARD
    return dict(**key,**status,work=work,timing=times,inverse_s=end-before,total_s=end-tick,
        sha256=digest(rgb.tobytes())),ids.astype(np.uint8),rgb,np.stack(state)


@torch.inference_mode()
def sample(out):
    meta,w = binding(out)
    config = read(out/'fm-lock.json')
    assert all(sha(Path(k))==v for k,v in config['sources'].items())
    images = out/'images'
    images.mkdir()
    summary = {}
    for seed in SEEDS:
        models = {a:load(out,seed,a) for a in ARMS}
        samples = {a:[] for a in ARMS}
        records = {a:[] for a in ARMS}
        for i,key in enumerate(meta['identity']):
            first = None
            order = ARMS[i%3:]+ARMS[:i%3]
            for arm in order:
                try:
                    row,ids,rgb,states = request(models[arm][0],key,arm,w)
                    if first is None:
                        first = states[0]
                    np.testing.assert_array_equal(states[0],first)
                    if arm!='joint':
                        path = SOURCE/'samples'/f'{seed}-{arm}.npz'
                        old = read(path.with_suffix('.json'))
                        assert old['samples_sha256']==sha(path) and old['attempted']==old['successes']==12
                        assert old['rows'][i]['rgb_sha256']==row['sha256'] and old['steps']==16
                        assert all(old['rows'][i][k]==v for k,v in key.items())
                        with np.load(path) as z:
                            np.testing.assert_array_equal(z[f'ids_{i:02}'],ids)
                            np.testing.assert_array_equal(z[f'rgb_{i:02}'],rgb)
                    else:
                        model_data = codec.unpack((out/'side/joint.side').read_bytes())
                        np.testing.assert_array_equal(codec.restore(ids,model_data),rgb)
                    path = images/f'{seed}-{arm}-{i:02}.png'
                    Image.fromarray(rgb).save(path)
                    with Image.open(path) as checked:
                        np.testing.assert_array_equal(np.array(checked),rgb)
                    samples[arm].append((ids,rgb,states))
                    records[arm].append(row | dict(png_sha256=sha(path)))
                except (ValueError,AssertionError,RuntimeError,OSError,IndexError) as error:
                    records[arm].append(key | dict(failure=repr(error)))
                    print('failure',seed,i,arm,repr(error),flush=True)
        for arm in ARMS:
            path = out/f'{seed}-{arm}.npz'
            with path.open('xb') as f:
                np.savez_compressed(f,**{name:np.array([q[i] for q in samples[arm]])
                                        for i,name in enumerate(('tokens','rgb','states'))})
            summary[f'{seed}_{arm}'] = dict(attempts=12,successes=len(samples[arm]),rows=records[arm],
                sha256=sha(path),checkpoint=models[arm][1],steps=16)
            print(seed,arm,len(samples[arm]),flush=True)
    save(out/'panels.json',dict(cells=summary,lock=sha(out/'fm-lock.json')))
    assert all(cell['successes']==12 for cell in summary.values())


if __name__=='__main__':
    folder,phase = setup()
    {'train':train,'sample':sample}[phase](folder)
