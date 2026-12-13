"""Pair frozen patchify weights on true corruptions and actual split rollouts."""

from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
import psutil
import torch
from torch.nn import functional as F

import cifar10_fm_patchify as previous


ROOT = Path('tmp/2026-12-11-cifar-patchify-trajectory')
SOURCE = previous.ROOT/'run-r02'
old,base,pilot = previous.old,previous.base,previous.pilot
read,save,sha = old.read,old.save,old.sha
SEEDS = previous.SEEDS
ENDPOINTS = {'E':'bridge','L':'patch'}
CELLS = ('EE','EL','LE','LL')
ROLES = ('fit','dev')
PHASES = (0,4,8,12,15)
SPLIT = 8
STEPS = 16
CLASSES,SIZE = 256,3072
NCRAFT = 2
DRAWS = 1999


def digest(data):
    return sha256(data.tobytes()).hexdigest()


def configure(out):
    info = read(SOURCE/'lock.json')
    report = read(SOURCE/'report.json')
    assert not info['formal_or_sealed_read'] and not report['formal_or_sealed_read']
    assert report['decision']=='hold' and report['lock_sha256']==sha(SOURCE/'lock.json')
    assert all(sha(Path(p))==v for p,v in info['sources'].items())
    assert len(set(info['fit']+info['reference']))==100
    assert all(sha(base.metric.cover.ASSET/p)==v for p,v in info['assets'].items())
    anchors = {}
    for seed in SEEDS:
        note = read(SOURCE/'train'/f'{seed}-patch.json')
        assert note['lock_sha256']==sha(SOURCE/'lock.json')
        assert len(note['trace'])==1040 and note['seed']==seed and note['device']=='cpu'
        children = {}
        for name,arm in ENDPOINTS.items():
            ck = SOURCE/'train'/f'{seed}-{arm}.pt'
            cksha = note['checkpoint_sha256'][arm]
            npz = SOURCE/'samples'/f'{seed}-{arm}.npz'
            manifest = read(npz.with_suffix('.json'))
            assert cksha==sha(ck)==manifest['checkpoint_sha256']
            assert sha(npz)==manifest['sha256'] and manifest['successes']==manifest['attempted']==12
            for r,k in zip(manifest['rows'],info['roster'],strict=True):
                assert r['identity']==k['identity'] and r['flow_seed']==k['flow_seed']
            state = torch.load(ck,map_location='cpu',weights_only=True)
            cursor = 243 if name=='E' else 1040
            assert state['steps']==cursor and state['work']==cursor*info['per_step']
            assert {int(i['step']) for i in state['optimizer']['state'].values()}=={cursor}
            assert note['trace'][cursor-1]['rng_sha256']==digest(state['rng'].numpy())
            children[name] = {'checkpoint':str(ck),'checkpoint_sha256':cksha,'sample':str(npz),
                'sample_sha256':sha(npz),'training_steps':cursor}
        anchors[str(seed)] = children
    sources = [SOURCE/'lock.json',SOURCE/'report.json',SOURCE/'fit-bytes.npz',Path(previous.__file__),
               Path(__file__),ROOT/'protocol.md']
    assert sha(SOURCE/'fit-bytes.npz')==info['packed_sha256']
    out.mkdir(exist_ok=False)
    save(out/'lock.json',{'fit':info['fit'],'reference':info['reference'],'labels':info['labels'],'roster':info['roster'],
         'sources':{str(p):sha(p) for p in sources},'assets':info['assets'],'anchors':anchors,'phases':PHASES,
         'fit_draws':NCRAFT,'split':SPLIT,'steps':STEPS,'formal_or_sealed_read':False})


def load_models(lock):
    models = {}
    for seed in SEEDS:
        for name,entry in lock['anchors'][str(seed)].items():
            path = Path(entry['checkpoint'])
            assert sha(path)==entry['checkpoint_sha256']
            model = previous.PatchEndpoint()
            model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True)['model'],strict=True)
            assert not any(x is None for x in model.parameters())
            models[seed,name] = model.eval()
    return models


def supervised_data(targets,role):
    n = len(targets)
    state = np.empty((n,len(PHASES),NCRAFT,SIZE),dtype=np.uint8)
    keep = np.empty(state.shape,dtype=bool)
    replace = np.empty_like(state)
    seeds = np.empty(state.shape[:-1],dtype=np.int64)
    for i,target in enumerate(targets):
        for j,step in enumerate(PHASES):
            for k in range(NCRAFT):
                seed = 291230000+100000*role+100*i+10*step+k
                seeds[i,j,k] = seed
                rng = torch.Generator().manual_seed(seed)
                draws = torch.randint(CLASSES,(1,SIZE),generator=rng)
                accepted = torch.rand((1,SIZE),generator=rng)<step/STEPS
                mixed = torch.where(accepted,torch.from_numpy(target).view(1,-1),draws)
                state[i,j,k],keep[i,j,k],replace[i,j,k] = mixed[0].numpy(),accepted[0].numpy(),draws[0].numpy()
                if k==0 and i in (0,n-1):
                    check = pilot.transition(torch.from_numpy(target).long().view(1,-1),torch.tensor([step/STEPS]),
                        CLASSES,torch.Generator().manual_seed(seed))
                    np.testing.assert_array_equal(check[0].numpy(),state[i,j,k])
    return state,keep,replace,seeds


@torch.inference_mode()
def predict(out,lock):
    ts,cpu = perf_counter(),process_time()
    models = load_models(lock)
    folder = out/'supervised'
    folder.mkdir(exist_ok=False)
    meta = {}
    conv_call = 2*previous.BLOCKS*sum(m.weight.numel() for m in (models[SEEDS[0],'E'].input,
                                         models[SEEDS[0],'E'].body,models[SEEDS[0],'E'].head))
    with np.load(SOURCE/'fit-bytes.npz',allow_pickle=False) as data:
        truth = {'fit':data['fit'].reshape(80,SIZE),'dev':data['development'].reshape(20,SIZE)}
    for ri,role in enumerate(ROLES):
        available = old.memory()
        targets = truth[role]
        n = len(targets)
        role_ids = lock['fit' if role=='fit' else 'reference']
        assert [old.lifting.hash_array(previous.unpack(row)) for row in targets]==role_ids
        state,keep,replace,seeds = supervised_data(targets,ri)
        inputs_file = folder/f'{role}-inputs.npz'
        np.savez_compressed(inputs_file,targets=targets,state=state,replacement=replace,
                            keep_packed=np.packbits(keep,axis=-1),noise_seeds=seeds,
                            phase_steps=np.array(PHASES),identities=np.array(role_ids))
        hits = np.empty((len(SEEDS),2,*state.shape),dtype=np.uint8)
        nll = np.empty(hits.shape,dtype=np.float32)
        small_logits = {}
        wall = {}
        for sidx,seed in enumerate(SEEDS):
            for eidx,name in enumerate(ENDPOINTS):
                model = models[seed,name]
                tick = perf_counter()
                for i in range(n):
                    target = torch.from_numpy(targets[i]).long().view(1,-1)
                    for j,step in enumerate(PHASES):
                        time = torch.tensor([step/STEPS])
                        for k in range(NCRAFT):
                            inp = torch.from_numpy(state[i,j,k]).long().view(1,-1)
                            logits = model(inp,time)
                            assert logits.shape==(1,CLASSES,SIZE)
                            nll[sidx,eidx,i,j,k] = F.cross_entropy(logits,target,reduction='none')[0].numpy()
                            hits[sidx,eidx,i,j,k] = (logits.argmax(1)==target)[0].numpy()
                            if i==0 and step in (8,15) and k==0:
                                small_logits[f'{seed}-{name}-{step}'] = logits[0,:,:12].clone().numpy()
                elapsed = perf_counter()-tick
                wall[f'{seed}-{name}'] = elapsed
        file = folder/f'{role}-predictions.npz'
        np.savez_compressed(file,nll=nll,hits_packed=np.packbits(hits,axis=-1),**small_logits)
        meta[role] = {'images':n,'per_checkpoint_forwards':n*len(PHASES)*NCRAFT,
            'input_sha256':sha(inputs_file),'predictions_sha256':sha(file),'wall_s':wall,
            'probe_per_forwards_conv_flop':conv_call,'available_bytes':available}
        print('supervised',role,n,'per checkpoint forwards',n*len(PHASES)*NCRAFT,flush=True)
    save(folder/'receipt.json',{'roles':meta,'wall_s':perf_counter()-ts,'cpu_s':process_time()-cpu,
        'forward_calls':sum(x['per_checkpoint_forwards'] for x in meta.values())*4,
        'formal_or_sealed_read':False,'model_input_fields':['state','public_time']})


@torch.inference_mode()
def segment(model,state,rng_state,lo,hi):
    """Native fixed-byte update on one actual state and generator snapshot."""
    x = torch.from_numpy(state.copy()).long().view(1,-1)
    rng = torch.Generator().set_state(torch.from_numpy(rng_state.copy()))
    active = torch.ones_like(x,dtype=torch.bool)
    masks,changes,checkpoints = [],[],{}
    begin,bcpu = perf_counter(),process_time()
    forward_s = 0.
    terms = np.zeros(3,dtype=np.int64)
    for k in range(lo,hi):
        t = torch.full((1,),k/STEPS)
        tick = perf_counter()
        logits = model(x,t,active).transpose(1,2)
        forward_s += perf_counter()-tick
        assert logits.shape==(1,SIZE,CLASSES)
        terms += [2*previous.BLOCKS*module.weight.numel() for module in (model.input,model.body,model.head)]
        mask = torch.rand(SIZE,generator=rng)<1/(STEPS-k)
        scores = logits[0][mask]
        if not torch.isfinite(scores).all():
            raise ValueError(f'Nonfinite rollout scores at {k}')
        if len(scores):
            pred = torch.multinomial(scores.softmax(1),1,generator=rng).ravel()
            changes.append(int((x[0,mask]!=pred).sum()))
            x[0,mask] = pred
        else:
            changes.append(0)
        masks.append(np.packbits(mask.numpy()))
        if (k+1)%4==0:
            checkpoints[k+1] = x[0].numpy().astype(np.uint8)
    return checkpoints,np.stack(masks),rng.get_state().numpy().copy(),{
        'calls':hi-lo,'conv_terms':terms.tolist(),'forward_s':forward_s,'wall_s':perf_counter()-begin,
        'cpu_s':process_time()-bcpu,'changes':changes}


def rollout(out,lock):
    models = load_models(lock)
    folder = out/'rollout'
    folder.mkdir()
    for seed in SEEDS:
        available = old.memory()
        native,record = {},{}
        payload = {cell:{} for cell in CELLS}
        timing = {cell:[] for cell in CELLS}
        for label in ENDPOINTS:
            entry = lock['anchors'][str(seed)][label]
            path = Path(entry['sample'])
            assert sha(path)==entry['sample_sha256']
            native[label] = np.load(path,allow_pickle=False)
        for i,item in enumerate(lock['roster']):
            gen = torch.Generator().manual_seed(item['flow_seed'])
            x0 = torch.randint(CLASSES,(SIZE,),generator=gen).numpy().astype(np.uint8)
            init_rng = gen.get_state().numpy().copy()
            prefix = {name:segment(models[seed,name],x0,init_rng,0,SPLIT) for name in ENDPOINTS}
            if not np.array_equal(prefix['E'][1],prefix['L'][1]) or not np.array_equal(prefix['E'][2],prefix['L'][2]):
                raise ValueError('Actual prefix RNG or mask pairing differs')
            for j in range(len(CELLS)):
                cell = CELLS[(i+j)%len(CELLS)]
                front,back = cell
                head,mask1,mid_rng,first = prefix[front]
                row = {'identity':item['identity'],'flow_seed':item['flow_seed'],'failure':None,
                       'mid_rng_sha256':digest(mid_rng),'mid_sha256':digest(head[8])}
                try:
                    end,mask2,last_rng,last = segment(models[seed,back],head[8],mid_rng,SPLIT,STEPS)
                    ids = end[16]
                    tick = perf_counter()
                    rgb = previous.unpack(ids)
                    decode_s = perf_counter()-tick
                    assert rgb.dtype==np.uint8 and rgb.shape==(32,32,3)
                    np.testing.assert_array_equal(previous.pack(rgb[None]).flatten().numpy(),ids)
                    if front==back:
                        np.testing.assert_array_equal(native[front][f'ids_{i:02d}'],ids)
                        np.testing.assert_array_equal(native[front][f'rgb_{i:02d}'],rgb)
                        row['native_rgb8_bitwise'] = True
                    for label,data in ({'initial':x0,'initial_rng':init_rng,'step04':head[4],'step08':head[8],
                            'mid_rng':mid_rng,'step12':end[12],'step16':ids,'last_rng':last_rng,
                            'masks':np.concatenate((mask1,mask2)), 'rgb':rgb}).items():
                        payload[cell][f'{label}_{i:02d}'] = data
                    row.update(rgb_sha256=old.lifting.hash_array(rgb),forward_calls=first['calls']+last['calls'],
                               prefix=first,suffix=last,decode_s=decode_s,paid_slots=SIZE)
                    if i in record:
                        np.testing.assert_array_equal(record[i]['masks'],payload[cell][f'masks_{i:02d}'])
                        np.testing.assert_array_equal(record[i]['rng'],last_rng)
                    else:
                        record[i] = {'masks':payload[cell][f'masks_{i:02d}'],'rng':last_rng}
                except (ValueError,AssertionError,RuntimeError) as exc:
                    row['failure'] = f'{type(exc).__name__}: {exc}'
                timing[cell].append(row)
        for blob in native.values():
            blob.close()
        for cell in CELLS:
            p = folder/f'{seed}-{cell}.npz'
            np.savez_compressed(p,**payload[cell])
            count = sum(r['failure'] is None for r in timing[cell])
            save(p.with_suffix('.json'),{'seed':seed,'cell':cell,'rows':timing[cell],'attempted':12,'valid':count,
                 'logical_forward_calls_per_identity':16,'all_cells_physical_forward_calls_per_identity':48,
                 'sha256':sha(p),'available_bytes':available,'formal_or_sealed_read':False})
            print('rollout',seed,cell,count,'/12',flush=True)


if __name__=='__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=('lock','predict','rollout'))
    p.add_argument('--out',type=Path,required=True)
    a = p.parse_args()
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    old.memory()
    if a.phase=='lock':
        configure(a.out)
    else:
        lock = read(a.out/'lock.json')
        assert not lock['formal_or_sealed_read'] and all(sha(Path(p))==h for p,h in lock['sources'].items())
        {'predict':predict,'rollout':rollout}[a.phase](a.out,lock)
