"""Same-budget factorial: natural MED bytes in the frozen 2×2 patch backbone."""

from argparse import ArgumentParser
from itertools import islice
from pathlib import Path
from time import perf_counter, process_time
from unittest.mock import patch

import numpy as np
import psutil
import torch
from torch.nn import functional as F
from torch.utils.flop_counter import FlopCounterMode

import cifar10_fm_patchify as prior
from cifar10_fm_sample_shards import generate


ROOT = Path('tmp/2026-12-11-cifar-med-patch-factor')
SOURCE = prior.ROOT/'run-r02'
old,base,pilot = prior.old,prior.base,prior.pilot
med = old.lifting.restore_med
SEEDS = prior.SEEDS
ARMS = ('raw','med','patch','med-patch','patch243','med-patch243','med-patch847')
NEW = {'med-patch243':243,'med-patch847':847,'med-patch':1040}
CLASSES,SIZE = prior.CLASSES,prior.SIZE
read,save,sha = prior.read,prior.save,prior.sha


def source_rows(ids):
    return old.lifting.decode_layout(ids.astype(np.uint8),'raw')


def encode(rgb):
    residual = base.med.residual(rgb,'med')
    return prior.pack(residual[None]).flatten().numpy()


def decode(ids):
    return med(prior.unpack(ids),'med')


def verify_anchors(past,seed):
    result = {}
    check_train = SOURCE/'train'/f'{seed}-patch.json'
    train = read(check_train)
    assert train['seed']==seed and train['device']=='cpu' and len(train['trace'])==past['steps']
    assert sha(SOURCE/'lock.json')==train['lock_sha256']
    for arm in ('raw','med','patch','patch243'):
        if arm in ('raw','med'):
            entry = past['anchors'][str(seed)][arm]
            ckpt = Path(entry['path'])
            expected = entry['checkpoint_sha256']
        else:
            which = 'patch' if arm=='patch' else 'bridge'
            ckpt = SOURCE/'train'/f'{seed}-{which}.pt'
            expected = train['checkpoint_sha256'][which]
        path = SOURCE/'samples'/f'{seed}-{"bridge" if arm=="patch243" else arm}.npz'
        info = read(path.with_suffix('.json'))
        assert expected==sha(ckpt)==info['checkpoint_sha256'] and sha(path)==info['sha256']
        assert info['steps']==16 and info['attempted']==info['successes']==12 and info['seed']==seed
        assert all(row['failure'] is None and row['identity']==key['identity'] and row['flow_seed']==key['flow_seed']
                   for row,key in zip(info['rows'],past['roster'],strict=True))
        state = torch.load(ckpt,map_location='cpu',weights_only=True)
        if arm in ('raw','med'):
            t = state['trace']
            work,rng = old.prior.trace_check(t,seed,old.fit_rows(arm),256)
            assert state['device']=='cpu' and state['seed']==seed and state['initial']==train['shared_initial_sha256']
            assert torch.equal(rng,state['rng']) and state['total']==work
            for before,after in zip(t,train['trace'][:len(t)],strict=True):
                assert all(before[k]==after[k] for k in ('fit_indices','noise_seed','noise_times'))
            n = len(t)
        else:
            n = past['steps'] if arm=='patch' else past['bridge_steps']
            work = n*past['per_step']
            assert state['steps']==n and state['work']==work
            assert prior.digest(state['rng'].numpy().tobytes())==train['trace'][n-1]['rng_sha256']
        assert {int(s['step']) for s in state['optimizer']['state'].values()}=={n}
        result[arm] = {'checkpoint':str(ckpt),'checkpoint_sha256':expected,'samples':str(path),
                       'samples_sha256':info['sha256'],'work':work,'steps':n}
    return result


def setup(out):
    old.memory()
    past = read(SOURCE/'lock.json')
    result = read(SOURCE/'report.json')
    assert not past['formal_or_sealed_read'] and not result['formal_or_sealed_read']
    assert result['lock_sha256']==sha(SOURCE/'lock.json') and past['packed_sha256']==sha(SOURCE/'fit-bytes.npz')
    assert all(sha(Path(k))==v for k,v in past['sources'].items())
    assert len(set(past['fit']+past['reference']))==100 and past['steps']==1040 and past['per_step']==264314880
    source = old.lifting.SOURCE/'inputs.npz'
    with np.load(source,allow_pickle=False) as src:
        fit = np.stack([source_rows(row) for row in src['raw_fit']])
        med_reference = src['med_fit']
        dev = src['reference']
    assert list(map(old.lifting.hash_array,fit))==past['fit'] and list(map(old.lifting.hash_array,dev))==past['reference']
    encoded = {}
    tick,cpu = perf_counter(),process_time()
    for name,images in (('fit',fit),('development',dev)):
        encoded[name] = np.stack([encode(img) for img in images])
    encoder = [perf_counter()-tick,process_time()-cpu]
    np.testing.assert_array_equal(encoded['fit'],med_reference)
    for img,tokens in zip(np.concatenate((fit,dev)),np.concatenate(tuple(encoded.values())),strict=True):
        np.testing.assert_array_equal(decode(tokens),img)
        np.testing.assert_array_equal(encode(decode(tokens)),tokens)
    rng = np.random.default_rng(291212251)
    for ids in rng.integers(256,size=(12,SIZE),dtype=np.uint8):
        np.testing.assert_array_equal(encode(decode(ids)),ids)
    anchors = {seed:verify_anchors(past,seed) for seed in SEEDS}
    tally = [past['work'],*[g[a]['work'] for g in anchors.values() for a in ('raw','med','patch')]]
    assert max(tally)-min(tally)<.05*2**38 and max(abs(x-2**38) for x in tally)<.05*2**38
    out.mkdir(exist_ok=False)
    (out/'train').mkdir()
    (out/'samples').mkdir()
    p = out/'med-bytes.npz'
    np.savez_compressed(p,**encoded)
    paths = [Path(__file__),Path(prior.__file__),Path(base.med.__file__),Path('src/mbpe/structure/bpe/patch.py'),
             ROOT/'protocol.md',SOURCE/'lock.json',SOURCE/'report.json',source]
    save(out/'lock.json',{'sources':{str(p):sha(p) for p in paths},'fit':past['fit'],'reference':past['reference'],
        'labels':past['labels'],'roster':past['roster'],'assets':past['assets'],'anchors':anchors,'work':past['work'],
        'steps':past['steps'],'per_step':past['per_step'],'per_layer':past['per_layer'],'geometry':past['geometry'],
        'packed_sha256':sha(p),'codec_encode_wall_cpu_s':encoder,'codec_readback_images':100,
        'arbitrary_legal_streams':12,'model_input':'MED residual bytes, XY, and public time',
        'new_stop_points':NEW,'formal_or_sealed_read':False})


def train(out,lock,seed):
    available = old.memory()
    p = out/'med-bytes.npz'
    assert sha(p)==lock['packed_sha256']
    with np.load(p,allow_pickle=False) as z:
        targets = torch.from_numpy(z['fit']).long()
    model,shared,init = prior.initial(seed)
    old_train = read(SOURCE/'train'/f'{seed}-patch.json')
    assert init==old_train['full_initial_sha256'] and shared==old_train['shared_initial_sha256']
    expected = prior.shape_contract(model,2,256)
    shapes = []
    handles = [m.register_forward_hook(lambda mod,args,result: shapes.append((list(args[0].shape),list(result.shape))))
               for m in (model.input,model.body,model.head)]
    opt = torch.optim.AdamW(model.parameters(),lr=.001)
    rng = torch.Generator()
    trace,checks = [],{}
    cursor = {v:k for k,v in NEW.items()}
    start,cpu = perf_counter(),process_time()
    for i,batch in enumerate(islice(base.batches(seed,80),lock['steps'])):
        clock = prior.training_noise_seed(seed,i)
        rng.manual_seed(clock)
        t = torch.rand(2,generator=rng)
        labels = targets[batch]
        noised = pilot.transition(labels,t,CLASSES,rng)
        shapes.clear()
        opt.zero_grad(set_to_none=True)
        if i==0:
            with FlopCounterMode(display=False) as counter:
                logits = model(noised,t)
                loss = F.cross_entropy(logits,labels)
                loss.backward()
            assert counter.get_total_flops()==lock['per_step']
        else:
            logits = model(noised,t)
            loss = F.cross_entropy(logits,labels)
            loss.backward()
        assert logits.shape==(2,CLASSES,SIZE) and shapes==expected and torch.isfinite(loss)
        step = i+1
        work = step*lock['per_step']
        row = {'fit_indices':batch,'loss':loss.item(),'noise_seed':clock,'noise_times':t.tolist(),
               'conv_shapes':[list(pair) for pair in shapes],'cumulative_conv_flop':work}
        before = old_train['trace'][i]
        assert all(row[k]==before[k] for k in ('fit_indices','noise_seed','noise_times','conv_shapes','cumulative_conv_flop'))
        if step in cursor or i==0:
            row.update(noise_sha256=prior.digest(noised.numpy().tobytes()),
                       rng_sha256=prior.digest(rng.get_state().numpy().tobytes()))
            if 'rng_sha256' in before:
                assert row['rng_sha256']==before['rng_sha256']
        opt.step()
        trace.append(row)
        if step in cursor:
            label = cursor[step]
            checks[label] = prior.save_state(out/'train'/f'{seed}-{label}.pt',model,opt,rng,step,work)
    wall,cpu = perf_counter()-start,process_time()-cpu
    for h in handles:
        h.remove()
    assert work==lock['work'] and len(trace)==lock['steps'] and set(checks)==set(NEW)
    save(out/'train'/f'{seed}-receipt.json',{'seed':seed,'trace':trace,'checkpoint_sha256':checks,
        'full_initial_sha256':init,'shared_initial_sha256':shared,'wall_s':wall,'cpu_s':cpu,
        'available_before':available,'available_after':old.memory(),'device':'cpu','lock_sha256':sha(out/'lock.json')})
    print('trained',seed,len(trace),work,wall,flush=True)


def med_patch_endpoint(detail):
    def finish(ids,key,timing):
        if len(ids)!=SIZE or np.any((ids<0)|(ids>=256)):
            raise ValueError('MED patch symbol outside fixed RGB8 canvas')
        tick = perf_counter()
        grid = prior.unpack(ids)
        unpatch = perf_counter()-tick
        tick = perf_counter()
        rgb = med(grid,'med')
        inverse = perf_counter()-tick
        timing['decode_s'] += unpatch+inverse
        tick = perf_counter()
        np.testing.assert_array_equal(encode(rgb),ids)
        detail.update(unpatch_s=unpatch,med_inverse_s=inverse,independent_codec_crosscheck_s=perf_counter()-tick)
        return {'failure':None,'free_bytes':len(ids)},ids,ids,rgb
    return finish


@torch.inference_mode()
def sample(out,lock,seed):
    room = old.memory()
    prior_meta = lock['anchors'][str(seed)]
    fresh = read(out/'train'/f'{seed}-receipt.json')
    assert fresh['lock_sha256']==sha(out/'lock.json')
    models,cache,loads,checks = {},{},{},{}
    for a in ARMS:
        tick = perf_counter()
        model = pilot.Endpoint(CLASSES) if a in ('raw','med') else prior.PatchEndpoint()
        if a in prior_meta:
            path = Path(prior_meta[a]['checkpoint'])
            expected = prior_meta[a]['checkpoint_sha256']
            cache[a] = np.load(prior_meta[a]['samples'],allow_pickle=False)
        else:
            path = out/'train'/f'{seed}-{a}.pt'
            expected = fresh['checkpoint_sha256'][a]
        assert sha(path)==expected
        model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True)['model'],strict=True)
        models[a] = model.eval()
        loads[a] = perf_counter()-tick
        checks[a] = expected
    manifests,frames = {a:[] for a in ARMS},{a:{} for a in ARMS}
    for i,identity in enumerate(lock['roster']):
        for j in range(len(ARMS)):
            a = ARMS[(i+j)%len(ARMS)]
            network,meta,stages = models[a],{},{}
            if a in NEW or a=='med':
                options = {'raw_endpoint':med_patch_endpoint(meta)}
            elif a in ('patch','patch243'):
                options = {'raw_endpoint':prior.patch_endpoint(meta)}
            else:
                options = old.endpoint('raw',old.BYTE_WORDS,None,None,meta)
            layer_work,actual_rows = [],[]
            native = torch.multinomial

            def bill(m,args,output):
                b,_,positions = args[0].shape
                layer_work.append(2*b*positions*m.weight.numel())

            def count(p,*args,**kw):
                assert p.shape[-1]==CLASSES
                actual_rows.append(p.shape[0])
                return native(p,*args,**kw)

            handles = [p.register_forward_hook(bill) for p in (network.input,network.body,network.head)]
            tick,cpu = perf_counter(),process_time()
            try:
                with patch.object(torch,'multinomial',side_effect=count):
                    status,ids,free,rgb = generate(network,old.BYTE_WORDS,None,[identity],timings=stages,**options)[0]
                if status['failure'] is None:
                    assert len(ids)==len(free)==SIZE and len(layer_work)==48 and actual_rows[-1]==SIZE
                    assert rgb.shape==(32,32,3) and rgb.dtype==np.uint8
                    meta['rgb_sha256'] = old.lifting.hash_array(rgb)
                    frames[a].update({f'ids_{i:02d}':ids,f'free_{i:02d}':free,f'rgb_{i:02d}':rgb})
            except (AssertionError,ValueError,RuntimeError) as exc:
                status = {'failure':f'{type(exc).__name__}: {exc}','free_bytes':None}
            elapsed,cpu = perf_counter()-tick,process_time()-cpu
            for h in handles:
                h.remove()
            if a in cache and not status['failure']:
                for n,v in (('ids',ids),('free',free),('rgb',rgb)):
                    np.testing.assert_array_equal(v,cache[a][f'{n}_{i:02d}'])
                meta['anchor_bitwise'] = True
            term = dict(zip(('input','body','head'),[sum(layer_work[k::3]) for k in range(3)],strict=True))
            manifests[a].append(identity | status | meta | {'stages':stages,'wall_s':elapsed,'cpu_s':cpu,
               'categorical_rows':actual_rows,'forward_calls':len(layer_work)//3,'conv_flop':term})
    for part in cache.values():
        part.close()
    for a in ARMS:
        path = out/'samples'/f'{seed}-{a}.npz'
        np.savez_compressed(path,**frames[a])
        count = sum(x['failure'] is None for x in manifests[a])
        save(path.with_suffix('.json'),{'sha256':sha(path),'seed':seed,'arm':a,'attempted':12,'valid':count,
             'checkpoint_sha256':checks[a],'model_load_s':loads[a],'available_before':room,'rows':manifests[a]})
        print('generated',seed,a,count,'/12',flush=True)


if __name__=='__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('lock','train','sample'))
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--seed',type=int,choices=SEEDS)
    args = parser.parse_args()
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if args.phase=='lock':
        setup(args.out)
    else:
        lock = read(args.out/'lock.json')
        assert not lock['formal_or_sealed_read'] and all(sha(Path(k))==v for k,v in lock['sources'].items())
        {'train':train,'sample':sample}[args.phase](args.out,lock,args.seed)
