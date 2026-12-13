"""Same-call suffix grids on the frozen patchify midpoints."""

from argparse import ArgumentParser
from fractions import Fraction
from hashlib import sha256
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
import psutil
import torch

import cifar10_fm_patchify_trajectory as old


ROOT = Path('tmp/2026-12-11-cifar-patchify-time-grid')
SOURCE = old.ROOT/'run-r01'
SEEDS = old.SEEDS
GRIDS = ('uniform','clean','reverse')
WEIGHTS = ('L','E')
ANCHOR = {'L':'LL','E':'LE'}
SIZE,CLASSES = old.SIZE,old.CLASSES
CALLS = 8
read,save,sha = old.read,old.save,old.sha
previous = old.previous


def digest(x):
    return sha256(x.tobytes()).hexdigest()


def grid(name):
    u = [Fraction(j,CALLS) for j in range(CALLS+1)]
    t = [(1+s)/2 for s in u] if name=='uniform' else (
         [1-(1-s)**2/2 for s in u] if name=='clean' else [(1+s*s)/2 for s in u])
    assert t[0]==Fraction(1,2) and t[-1]==1
    hazard = [(b-a)/(1-a) for a,b in zip(t[:-1],t[1:],strict=True)]
    assert all(Fraction(0)<p<=1 for p in hazard) and hazard[-1]==1
    assert all(b>a for a,b in zip(t[:-1],t[1:],strict=True))
    survival = Fraction(1)
    original,truth = (Fraction(1,4),)*4,(0,1,0,0)
    for a,b,h in zip(t[:-1],t[1:],hazard,strict=True):
        survival *= 1-h
        assert survival==2*(1-b)
        before = [(1-a)*x+a*y for x,y in zip(original,truth,strict=True)]
        assert [(1-h)*q+h*y for q,y in zip(before,truth,strict=True)]==[(1-b)*x+b*y for x,y in zip(original,truth,strict=True)]
    return [float(v) for v in t],[float(v) for v in hazard]


def read_anchor(seed,which,lock):
    entry = lock['prior_rollout'][str(seed)][which]
    path = Path(entry['path'])
    assert sha(path)==entry['sha256']
    return np.load(path,allow_pickle=False)


def setup(out):
    old.old.memory()
    prior = read(SOURCE/'lock.json')
    prev_score = read(SOURCE/'report.json')
    assert not prior['formal_or_sealed_read'] and not prev_score['formal_or_sealed_read']
    assert all(sha(Path(p))==h for p,h in prior['sources'].items())
    assert len(set(prior['fit']+prior['reference']))==100
    sources = [SOURCE/'lock.json',SOURCE/'report.json',Path(old.__file__),Path(__file__),ROOT/'protocol.md']
    panels = {}
    for seed in SEEDS:
        panels[str(seed)] = {}
        for cell in ('LL','LE','EE'):
            p = SOURCE/'rollout'/f'{seed}-{cell}.npz'
            note = read(p.with_suffix('.json'))
            assert note['sha256']==sha(p) and note['valid']==note['attempted']==12
            assert not note['formal_or_sealed_read']
            assert all(row['identity']==k['identity'] and row['flow_seed']==k['flow_seed']
                       for row,k in zip(note['rows'],prior['roster'],strict=True))
            panels[str(seed)][cell] = {'path':str(p),'sha256':note['sha256']}
        with np.load(panels[str(seed)]['LL']['path'],allow_pickle=False) as a, np.load(
                 panels[str(seed)]['LE']['path'],allow_pickle=False) as b:
            for i in range(12):
                for label in ('initial','step08','mid_rng'):
                    np.testing.assert_array_equal(a[f'{label}_{i:02d}'],b[f'{label}_{i:02d}'])
    gaps = prev_score['rollout']['contrasts']['LL-EE']['mean']['estimate']
    lock = dict(prior) | {'sources':{str(p):sha(p) for p in sources},'prior_rollout':panels,
        'prior_lock_sha256':sha(SOURCE/'lock.json'),'reference_old_gap':gaps,
        'required_deficit_reduction':max(.1,gaps*.25),
        'grids':{name:dict(zip(('times','hazard'),grid(name),strict=True)) for name in GRIDS},
        'same_source_midpoint':'L, step 8 for both weights','logical_model_calls':16,'new_calls_per_path':8}
    out.mkdir(exist_ok=False)
    (out/'samples').mkdir()
    (out/'coupling').mkdir()
    save(out/'lock.json',lock)


def coupling(state,index,binding):
    gen = torch.Generator().set_state(torch.from_numpy(state.copy()))
    timeline = []
    meta = {}
    start,cpustart = perf_counter(),process_time()
    for k in range(CALLS):
        u = torch.rand(SIZE,generator=gen)
        before = gen.get_state().numpy().copy()
        thresholds = {g:binding[g]['hazard'][k] for g in GRIDS}
        base = torch.nonzero(u<thresholds['uniform']).flatten()
        other = torch.nonzero((u<max(thresholds.values()))&(u>=thresholds['uniform'])).flatten()
        base_q = torch.empty((len(base),CLASSES)).exponential_(1,generator=gen)
        after = gen.get_state().numpy().copy()
        seed = 291260000+100*index+k
        aux = torch.Generator().manual_seed(seed)
        other_q = torch.empty((len(other),CLASSES)).exponential_(1,generator=aux)
        ids,permutation = torch.cat((base,other)).sort()
        q = torch.cat((base_q,other_q))[permutation]
        assert (q>0).all() and q.isfinite().all()
        assert len(base)>0 and len(ids)==len(torch.unique(ids))
        timeline.append((u,base,ids,q,before,after))
        meta.update({f'u_{k:02d}':u.numpy(),f'uniform_pre_draw_{k:02d}':before,
                     f'uniform_post_draw_{k:02d}':after,f'exp_rows_{k:02d}':ids.numpy(),
                     f'exp_sha_{k:02d}':np.array(digest(q.numpy())),f'aux_seed_{k:02d}':np.array(seed),
                     f'base_rows_{k:02d}':base.numpy()})
    return timeline,meta,perf_counter()-start,process_time()-cpustart


@torch.inference_mode()
def suffix(model,begin,nodes,timeline,uniform):
    physical = np.zeros(3,dtype=np.int64)
    notices = []
    x = torch.from_numpy(begin.copy()).long().view(1,-1)
    active = torch.ones_like(x,dtype=torch.bool)
    path = {}
    wall_start,cpu_start=perf_counter(),process_time()
    phase = {'forward_s':0.,'draw_s':0.,'native_crosscheck_s':0.,'decode_s':0.}
    for k,(u,base,ids,q,before,after) in enumerate(timeline):
        p = nodes['hazard'][k]
        time = torch.tensor([nodes['times'][k]],dtype=torch.float32)
        start = perf_counter()
        score = model(x,time,active).transpose(1,2)
        phase['forward_s'] += perf_counter()-start
        assert score.shape==(1,SIZE,CLASSES)
        physical += [2*previous.BLOCKS*m.weight.numel() for m in (model.input,model.body,model.head)]
        start = perf_counter()
        selected = torch.nonzero(u<p).flatten()
        positions = torch.searchsorted(ids,selected)
        np.testing.assert_array_equal(ids[positions].numpy(),selected.numpy())
        off = score[0,selected]
        if not torch.isfinite(off).all():
            raise ValueError('Nonfinite late suffix scores')
        probs = off.softmax(1)
        picked = (probs/q[positions]).argmax(1)
        changed = int((x[0,selected]!=picked).sum())
        x[0,selected] = picked
        phase['draw_s'] += perf_counter()-start
        if uniform:
            start = perf_counter()
            check = torch.Generator().set_state(torch.from_numpy(before.copy()))
            native = torch.multinomial(probs,1,generator=check).flatten()
            assert torch.equal(native,picked) and torch.equal(base,selected)
            np.testing.assert_array_equal(check.get_state().numpy(),after)
            phase['native_crosscheck_s'] += perf_counter()-start
        path[f'mask_{k:02d}'] = np.packbits((u<p).numpy())
        path[f'state_{k:02d}'] = x[0].numpy().astype(np.uint8)
        notices.append({'time_input':float(time.item()),'next_time':nodes['times'][k+1],
                        'hazard':p,'refresh_rows':len(selected),'changed_bytes':changed})
    assert notices[-1]['refresh_rows']==SIZE and notices[-1]['next_time']==1
    ids = x[0].numpy().astype(np.uint8)
    start = perf_counter()
    rgb = previous.unpack(ids)
    phase['decode_s'] += perf_counter()-start
    wall,cpu = perf_counter()-wall_start,process_time()-cpu_start
    assert rgb.shape==(32,32,3) and rgb.dtype==np.uint8
    np.testing.assert_array_equal(previous.pack(rgb[None]).flatten().numpy(),ids)
    assert physical.tolist()==[43352064,7077888,301989888]
    return rgb,ids,path,{'calls':len(notices),'by_step':notices,'conv_flop':physical.tolist(),
                         'phases':phase,'wall_s_includes_validation':wall,'cpu_s_includes_validation':cpu}


def sample(out,lock):
    models = old.load_models(lock)
    for seed in SEEDS:
        room = old.old.memory()
        paths = {(a,g):{} for a in WEIGHTS for g in GRIDS}
        notes = {(a,g):[] for a in WEIGHTS for g in GRIDS}
        common = {}
        common_timing = []
        with read_anchor(seed,'LL',lock) as late, read_anchor(seed,'LE',lock) as early:
            archive = {'L':late,'E':early}
            for i,key in enumerate(lock['roster']):
                start = late[f'step08_{i:02d}']
                rng = late[f'mid_rng_{i:02d}']
                timeline,random,wall,cpu = coupling(rng,i,lock['grids'])
                common_timing.append({'identity':key['identity'],'wall_s':wall,'cpu_s':cpu,
                    'extra_exp_rows':sum(len(rows)-len(base) for _,base,rows,*_ in timeline),
                    'base_exp_rows':sum(len(base) for _,base,*_ in timeline)})
                common.update({f'{k}_{i:02d}':v for k,v in random.items()})
                common.update({f'state_initial_{i:02d}':start,f'mid_rng_{i:02d}':rng})
                for a in WEIGHTS:
                    for j in range(len(GRIDS)):
                        g = GRIDS[(i+j)%len(GRIDS)]
                        row = {'identity':key['identity'],'flow_seed':key['flow_seed'],
                               'failure':None,'mid_state_sha256':digest(start),'mid_rng_sha256':digest(rng)}
                        try:
                            rgb,ids,trace,work = suffix(models[seed,a],start,lock['grids'][g],timeline,g=='uniform')
                            if g=='uniform':
                                w = archive[a]
                                np.testing.assert_array_equal(rgb,w[f'rgb_{i:02d}'])
                                np.testing.assert_array_equal(ids,w[f'step16_{i:02d}'])
                                np.testing.assert_array_equal(timeline[-1][-1],w[f'last_rng_{i:02d}'])
                                np.testing.assert_array_equal(np.stack([trace[f'mask_{k:02d}'] for k in range(CALLS)]),
                                    w[f'masks_{i:02d}'][8:])
                                row['uniform_native_bitwise'] = True
                            row.update(work | {'rgb_sha256':old.old.lifting.hash_array(rgb)})
                            paths[a,g].update({f'{k}_{i:02d}':v for k,v in trace.items()})
                            paths[a,g].update({f'rgb_{i:02d}':rgb,f'ids_{i:02d}':ids})
                        except (AssertionError,ValueError,RuntimeError) as exc:
                            row['failure'] = f'{type(exc).__name__}: {exc}'
                        notes[a,g].append(row)
        p = out/'coupling'/f'{seed}.npz'
        np.savez_compressed(p,**common)
        save(p.with_suffix('.json'),{'sha256':sha(p),'identity_cost':common_timing,'available_bytes':room,
            'formal_or_sealed_read':False})
        for (a,g),data in paths.items():
            p = out/'samples'/f'{seed}-{a}-{g}.npz'
            np.savez_compressed(p,**data)
            valid = sum(r['failure'] is None for r in notes[a,g])
            save(p.with_suffix('.json'),{'sha256':sha(p),'seed':seed,'weight':a,'grid':g,'attempted':12,
                'valid':valid,'rows':notes[a,g],'formal_or_sealed_read':False})
            print(seed,a,g,valid,'/12',flush=True)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=('lock','sample'))
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if args.phase=='lock':
        setup(args.out)
    else:
        lock=read(args.out/'lock.json')
        assert not lock['formal_or_sealed_read'] and all(sha(Path(p))==h for p,h in lock['sources'].items())
        sample(args.out,lock)
