"""Native CIFAR-10 discrete-flow comparison for fixed 2×2 RGB8 blocks."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from itertools import islice
from pathlib import Path
from time import perf_counter, process_time
from unittest.mock import patch

import numpy as np
import psutil
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.flop_counter import FlopCounterMode

import cifar10_fm_lifting as old
from cifar10_fm_sample_shards import generate
from mbpe.structure.bpe.patch import Patchify, Reconstruct


ROOT = Path('tmp/2026-12-11-cifar-fm-patchify')
PAST = old.ARCHIVE
SEEDS = (291203,291204)
ARMS = ('raw','bpe','med','patch','bridge')
BLOCKS,LANES,CLASSES = 256,12,256
SIZE = BLOCKS*LANES
flow,base,pilot = old.flow,old.base,old.flow.pilot
BUDGET = 2**38
read,save,sha = old.read,old.save,old.sha
PACK = Patchify((16,16,1))
UNPACK = Reconstruct((32,32,3))


def digest(x):
    return sha256(x).hexdigest()


def pack(images):
    if images.dtype!=np.uint8 or images.ndim!=4 or images.shape[1:]!=(32,32,3):
        raise ValueError('Expected NHWC RGB8')
    native = torch.from_numpy(np.ascontiguousarray(images)).unsqueeze(1)
    return PACK(native).flatten(2).transpose(1,2).contiguous()


def unpack(ids):
    if ids.shape!=(SIZE,) or np.min(ids)<0 or np.max(ids)>=CLASSES:
        raise ValueError('Expected 3072 valid RGB8 block bytes')
    native = torch.tensor(ids,dtype=torch.uint8).reshape(1,BLOCKS,LANES).transpose(1,2).contiguous()
    return UNPACK(native.reshape(1,LANES,16,16,1))[0,0].numpy()


class PatchEndpoint(nn.Module):
    """A shared 24-wide backbone and 12 separate 256-class linear projections."""
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(CLASSES+1,pilot.EMBED,padding_idx=CLASSES)
        self.input = nn.Conv1d(LANES*pilot.EMBED+3,pilot.WIDTH,3,padding=1)
        self.body = nn.Conv1d(pilot.WIDTH,pilot.WIDTH,3,padding=1)
        self.head = nn.Conv1d(pilot.WIDTH,LANES*CLASSES,1)
        centers = (torch.arange(16,dtype=torch.float32)+.5)/8-1
        y,x = torch.meshgrid(centers,centers,indexing='ij')
        self.register_buffer('coords',torch.stack((x,y)).reshape(1,2,BLOCKS))

    def forward(self,state,time,active=None):
        expected = (state.shape[0],SIZE)
        if state.shape!=expected:
            raise ValueError('Invalid patch byte canvas')
        e = self.embedding(state.reshape(-1,BLOCKS,LANES))
        entries = e.reshape(-1,BLOCKS,LANES*pilot.EMBED).transpose(1,2)
        clock = time[:,None,None].expand(-1,1,BLOCKS)
        h = F.silu(self.input(torch.cat((entries,clock,self.coords.expand(len(state),-1,-1)),dim=1)))
        h = h + F.silu(self.body(h))
        packed = self.head(h).reshape(len(state),LANES,CLASSES,BLOCKS)
        return packed.permute(0,2,3,1).reshape(len(state),CLASSES,SIZE)


def initial(seed):
    torch.manual_seed(seed)
    native = pilot.Endpoint(CLASSES)
    torch.manual_seed(seed)
    model = PatchEndpoint()
    model.embedding.load_state_dict(native.embedding.state_dict())
    model.body.load_state_dict(native.body.state_dict())
    with torch.no_grad():
        model.head.weight[:CLASSES].copy_(native.head.weight)
        model.head.bias[:CLASSES].copy_(native.head.bias)
    shared = flow.overlay(native)
    whole = digest(b''.join(x.detach().numpy().tobytes() for x in model.state_dict().values()))
    return model,shared,whole


def shape_contract(model,batch,blocks):
    return [([batch,m.in_channels,blocks],[batch,m.out_channels,blocks]) for m in
            (model.input,model.body,model.head)]


def training_noise_seed(seed,step):
    if step<847:
        return old.prior.old_high.noise_seed(seed,step)
    return 358650000+2048*SEEDS.index(seed)+step


def preflight(out):
    out.mkdir(exist_ok=False)
    (out/'train').mkdir()
    (out/'samples').mkdir()
    assert old.memory()>4*2**30
    authority = base.locked(old.prior.LOW)
    prior = read(PAST/'inputs-lock.json')
    assert not prior['formal_read'] and prior['fit']==authority['fit'] and prior['ref']==authority['reference']
    assert len(set(prior['fit']+prior['ref']))==100
    fit_rows = old.fit_rows('raw')
    fit = np.stack([old.lifting.decode_layout(row.astype(np.uint8),'raw') for row in fit_rows])
    ref = old.reference()
    assert list(map(old.lifting.hash_array,fit))==prior['fit']
    assert list(map(old.lifting.hash_array,ref))==prior['ref']
    tick,cpu = perf_counter(),process_time()
    patch_rows = pack(np.concatenate((fit,ref)))
    pack_s = perf_counter()-tick,process_time()-cpu
    tensorpath = out/'fit-bytes.npz'
    np.savez_compressed(tensorpath,fit=patch_rows[:80].numpy(),development=patch_rows[80:].numpy())
    for img,row in zip(np.concatenate((fit,ref)),patch_rows,strict=True):
        flat = row.numpy().reshape(-1)
        np.testing.assert_array_equal(flat,old.lifting.scan(img))
        np.testing.assert_array_equal(unpack(flat),img)
    rng = np.random.default_rng(291211957)
    for x in rng.integers(256,size=(8,SIZE),dtype=np.uint8):
        np.testing.assert_array_equal(pack(unpack(x)[None]).flatten().numpy(),x)
    known = old.prior.old_cells(authority,fit_rows)
    anchors = {}
    for seed in SEEDS:
        anchors[seed] = {a:known[f'38-{seed}-{a}'] for a in ('raw','med')}
        tag = f'38-{seed}-bpe'
        ckpt = PAST/'train'/f'{tag}.pt'
        samp = PAST/'samples'/f'{tag}.npz'
        t,s = read(ckpt.with_suffix('.json')),read(samp.with_suffix('.json'))
        assert sha(ckpt)==t['checkpoint_sha256']==s['checkpoint_sha256'] and sha(samp)==s['sha256']
        assert t['fit_lock_sha256']==sha(PAST/'inputs-lock.json') and s['steps']==16 and s['attempted']==12
        for row,key in zip(s['rows'],prior['identities'],strict=True):
            assert row['failure'] is None and all(row[k]==v for k,v in key.items())
        state = torch.load(ckpt,map_location='cpu',weights_only=True)
        assert state['device']=='cpu' and state['seed']==seed and state['initial']==anchors[seed]['raw']['initial']
        work,rng = old.prior.trace_check(state['trace'],seed,old.fit_rows('raw-bpe'),1280)
        assert work==state['total']==t['work'] and torch.equal(rng,state['rng'])
        assert old.prior.old_high.same_trace(state['trace'],t['trace'])
        assert {int(v['step']) for v in state['optimizer']['state'].values()}=={len(state['trace'])}
        anchors[seed]['bpe'] = {'path':str(ckpt),'checkpoint_sha256':sha(ckpt),'sample':str(samp),
            'sample_sha256':sha(samp),'work':work,'steps':len(state['trace'])}
    model,_,_ = initial(SEEDS[0])
    per_layer = flow.convolution_terms(shape_contract(model,2,BLOCKS),
                                      [tuple(l.weight.shape) for l in (model.input,model.body,model.head)])
    per_step = sum(sum(v.values()) for v in per_layer.values())
    ledger = flow.CompleteBudget(BUDGET)
    while ledger.fits_closer(per_step):
        ledger.commit(per_step)
    ledger.check()
    assert ledger.steps==1040 and ledger.total==274887475200
    work = [ledger.total,*[v['work'] for group in anchors.values() for v in group.values()]]
    assert max(work)-min(work)<.05*BUDGET
    paths = [Path(__file__),ROOT/'protocol.md',Path(old.__file__),Path(old.prior.__file__),
             old.lifting.SOURCE/'inputs.npz',PAST/'inputs-lock.json',old.lifting.BPE,
             Path('src/mbpe/structure/bpe/patch.py')]
    assert all(sha(base.metric.cover.ASSET/a)==v for a,v in prior['feature_assets'].items())
    save(out/'lock.json',{'sources':{str(p):sha(p) for p in paths},'fit':prior['fit'],'reference':prior['ref'],
        'labels':authority['labels'],'assets':prior['feature_assets'],'roster':prior['identities'],
        'anchors':anchors,'packed_sha256':sha(tensorpath),'geometry':[16,16,12],'pack_wall_cpu_s':pack_s,
        'patch_parameters':sum(x.numel() for x in model.parameters()),
        'work':ledger.total,'steps':ledger.steps,'per_layer':per_layer,'per_step':per_step,
        'bridge_steps':243,'bridge_work':per_step*243,'formal_or_sealed_read':False})


def save_state(path,model,optim,rng,steps,work):
    captured = {'model':model.state_dict(),'optimizer':optim.state_dict(),'rng':rng.get_state(),
                'steps':steps,'work':work}
    torch.save(captured,path)
    observed = torch.load(path,map_location='cpu',weights_only=True)
    assert torch.equal(observed['rng'],captured['rng'])
    assert {int(v['step']) for v in observed['optimizer']['state'].values()}=={steps}
    assert all(torch.equal(v,observed['model'][k]) for k,v in captured['model'].items())
    return sha(path)


def train(out,lock,seed):
    available = old.memory()
    path = out/'fit-bytes.npz'
    assert sha(path)==lock['packed_sha256']
    with np.load(path,allow_pickle=False) as z:
        targets = torch.from_numpy(z['fit'].reshape(80,SIZE)).long()
    model,shared,init = initial(seed)
    anchors = lock['anchors'][str(seed)]
    assert shared==anchors['raw']['initial'] and lock['bridge_steps']==anchors['bpe']['steps']
    optimizer = torch.optim.AdamW(model.parameters(),lr=.001)
    expected = shape_contract(model,2,BLOCKS)
    shapes = []
    handles = [m.register_forward_hook(lambda mod,args,result: shapes.append((list(args[0].shape),list(result.shape))))
               for m in (model.input,model.body,model.head)]
    rng = torch.Generator()
    trace,ran_work = [],0
    checkpoint_sha = {}
    start,ucpu = perf_counter(),process_time()
    for i,batch in enumerate(islice(base.batches(seed,80),lock['steps'])):
        noise_seed = training_noise_seed(seed,i)
        rng.manual_seed(noise_seed)
        t = torch.rand(2,generator=rng)
        correct = targets[batch]
        noised = pilot.transition(correct,t,CLASSES,rng)
        shapes.clear()
        optimizer.zero_grad(set_to_none=True)
        if i==0:
            with FlopCounterMode(display=False) as observed:
                logits = model(noised,t)
                loss = F.cross_entropy(logits,correct)
                loss.backward()
            assert observed.get_total_flops()==lock['per_step']
        else:
            logits = model(noised,t)
            loss = F.cross_entropy(logits,correct)
            loss.backward()
        assert logits.shape==(2,CLASSES,SIZE) and shapes==expected and torch.isfinite(loss)
        optimizer.step()
        ran_work += lock['per_step']
        row = {'fit_indices':batch,'loss':loss.item(),'noise_seed':noise_seed,'noise_times':t.tolist(),
               'conv_shapes':list(shapes),'cumulative_conv_flop':ran_work}
        if i in (0,242,1039):
            row.update(noise_sha256=digest(noised.numpy()),rng_sha256=digest(rng.get_state().numpy()))
        trace.append(row)
        if i+1==lock['bridge_steps']:
            checkpoint_sha['bridge'] = save_state(out/'train'/f'{seed}-bridge.pt',model,optimizer,rng,i+1,ran_work)
    wall,cpu_s = perf_counter()-start,process_time()-ucpu
    for h in handles:
        h.remove()
    assert len(trace)==lock['steps'] and ran_work==lock['work']
    checkpoint_sha['patch'] = save_state(out/'train'/f'{seed}-patch.pt',model,optimizer,rng,len(trace),ran_work)
    save(out/'train'/f'{seed}-patch.json',{'seed':seed,'trace':trace,'checkpoint_sha256':checkpoint_sha,
        'lock_sha256':sha(out/'lock.json'),'wall_s_including_bridge_write':wall,'cpu_s':cpu_s,
        'available_before':available,'available_after':old.memory(),'device':'cpu',
        'full_initial_sha256':init,'shared_initial_sha256':shared,'probe_per_update_flop':lock['per_step']})
    print('trained seed',seed,'steps',len(trace),'FLOP',ran_work,'wall_s',wall,flush=True)


def patch_endpoint(metadata):
    def finish(ids,key,timing):
        tick = perf_counter()
        rgb = unpack(ids)
        timing['decode_s'] += perf_counter()-tick
        tick = perf_counter()
        np.testing.assert_array_equal(pack(rgb[None]).view(-1).numpy(),ids)
        metadata['independent_codec_crosscheck_s'] = perf_counter()-tick
        return {'failure':None,'free_bytes':len(ids)},ids,ids,rgb
    return finish


@torch.inference_mode()
def sample(out,lock,seed):
    available = old.memory()
    prior = lock['anchors'][str(seed)]
    patch_note = read(out/'train'/f'{seed}-patch.json')
    assert patch_note['lock_sha256']==sha(out/'lock.json')
    vocab,cached,network,load_s,ck_hash = {},{},{},{},{}
    for arm in ARMS:
        start = perf_counter()
        if arm=='bpe':
            tok,words,lookup,_ = old.tables('raw-bpe')
            model = pilot.Endpoint(len(words))
        elif arm in ('patch','bridge'):
            tok,words,lookup = None,old.BYTE_WORDS,None
            model = PatchEndpoint()
        else:
            tok,words,lookup = None,old.BYTE_WORDS,None
            model = pilot.Endpoint(CLASSES)
        vocab[arm] = tok,words,lookup
        if arm in prior:
            path = Path(prior[arm]['path'])
            ck_hash[arm] = prior[arm]['checkpoint_sha256']
            cached[arm] = np.load(prior[arm]['sample'],allow_pickle=False)
        else:
            path = out/'train'/f'{seed}-{arm}.pt'
            ck_hash[arm] = patch_note['checkpoint_sha256'][arm]
        assert sha(path)==ck_hash[arm]
        model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True)['model'],strict=True)
        network[arm] = model.eval()
        load_s[arm] = perf_counter()-start
    data,logs = {a:{} for a in ARMS},{a:[] for a in ARMS}
    for i,k in enumerate(lock['roster']):
        for j in range(len(ARMS)):
            arm = ARMS[(i+j)%len(ARMS)]
            model = network[arm]
            tok,words,lookup = vocab[arm]
            key = dict(k)
            rows_scored,conv,stages = [],[],{}
            metadata = {}
            if arm in ('patch','bridge'):
                options = {'raw_endpoint':patch_endpoint(metadata)}
            else:
                options = old.endpoint('raw-bpe' if arm=='bpe' else arm,words,tok,lookup,metadata)

            def count_layer(module,args,value):
                count,_,n = args[0].shape
                conv.append(2*count*n*module.weight.numel())

            primitive = torch.multinomial
            def count_draw(prob,*args,**kw):
                rows_scored.append([prob.shape[0],prob.shape[1]])
                return primitive(prob,*args,**kw)

            hooks = [l.register_forward_hook(count_layer) for l in (model.input,model.body,model.head)]
            start,cpu = perf_counter(),process_time()
            try:
                with patch.object(torch,'multinomial',side_effect=count_draw):
                    status,ids,free,rgb = generate(model,words,None,[key],timings=stages,**options)[0]
                if status['failure'] is None:
                    assert rgb.shape==(32,32,3) and rgb.dtype==np.uint8 and len(conv)==16*3
                    assert len(ids)==(key['bpe_length'] if arm=='bpe' else SIZE)
                    metadata['rgb_sha256'] = old.lifting.hash_array(rgb)
                    data[arm].update({f'ids_{i:02d}':ids,f'free_{i:02d}':free,f'rgb_{i:02d}':rgb})
            except (AssertionError,ValueError,RuntimeError) as error:
                status = {'failure':f'{type(error).__name__}: {error}','free_bytes':None}
            wall,cpu = perf_counter()-start,process_time()-cpu
            for h in hooks:
                h.remove()
            if arm in cached and status['failure'] is None:
                blob = cached[arm]
                for prefix,array in (('bpe' if arm=='bpe' else 'rgb',rgb),('ids',ids),('free',free)):
                    np.testing.assert_array_equal(array,blob[f'{prefix}_{i:02d}'])
                metadata['anchor_exact_replay'] = True
            logs[arm].append(key | status | metadata | {'stages':stages,'wall_s':wall,'cpu_s':cpu,
                'torch_categorical_rows_by_call':rows_scored,'forward_calls':len(conv)//3,
                'conv_flop':dict(zip(('input','body','head'),[sum(conv[d::3]) for d in range(3)],strict=True)),
                'final_length_cdf_rows':len(ids) if arm=='bpe' and status['failure'] is None else 0})
    for c in cached.values():
        c.close()
    for arm in ARMS:
        file = out/'samples'/f'{seed}-{arm}.npz'
        np.savez_compressed(file,**data[arm])
        n = sum(x['failure'] is None for x in logs[arm])
        save(file.with_suffix('.json'),{'arm':arm,'seed':seed,'rows':logs[arm],'successes':n,'attempted':12,
            'steps':16,'checkpoint_sha256':ck_hash[arm],'model_load_and_hash_s':load_s[arm],
            'sha256':sha(file),'available_before':available})
        print('sampled',seed,arm,n,'/12',flush=True)


if __name__=='__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=('preflight','train','sample'))
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--seed',type=int,choices=SEEDS)
    args = p.parse_args()
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if args.phase=='preflight':
        preflight(args.out)
    else:
        lock = read(args.out/'lock.json')
        assert not lock['formal_or_sealed_read'] and all(sha(Path(p))==h for p,h in lock['sources'].items())
        {'train':train,'sample':sample}[args.phase](args.out,lock,args.seed)
