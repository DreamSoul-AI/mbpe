"""Train and test a fixed two-band clock in the native CIFAR discrete flow."""

from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
from time import perf_counter, process_time
from unittest.mock import patch

import numpy as np
import psutil
import torch

import cifar10_fm_lifting as old

ROOT = Path('tmp/2026-12-11-cifar-lifting-clock')
PREVIOUS = old.ROOT/'run-r03'
COARSE = int(old.lifting.ENDS[3])
SIZE = old.flow.pilot.SIZE
STEPS = old.flow.pilot.STEPS
SEED = old.SEED
ARMS = ('shared','coarse-first','med')
POINTS = (0,4,8,12,16)
flow, base, pilot = old.flow, old.base, old.flow.pilot
read, save, sha = old.read, old.save, old.sha


def rates(t):
    return t*(2-t),t*t


def hazards():
    t0 = np.arange(STEPS,dtype=float)/STEPS
    a,b = np.asarray(rates(t0)),np.asarray(rates(t0+1/STEPS))
    return ((b-a)/(1-a)).T


def digest(x):
    return sha256(x.tobytes()).hexdigest()


class TwoBandTransition:
    """Same RNG order and full train target as native transition."""
    def __init__(self):
        self.calls = 0
        self.probes = {}

    def __call__(self, target, time, classes, rng):
        assert target.shape==(2,SIZE) and classes==256
        noise = torch.randint(classes,target.shape,generator=rng,device=target.device)
        uniform = torch.rand(target.shape,generator=rng,device=target.device)
        coarse,fine = rates(time[:,None])
        keep = torch.cat((uniform[:,:COARSE]<coarse,uniform[:,COARSE:]<fine),dim=1)
        mixed = torch.where(keep,target,noise)
        if self.calls in (0,423,846):
            self.probes[str(self.calls)] = {'state_sha256':digest(mixed.numpy()),
                'keep':torch.stack((keep[:,:COARSE].sum(1),keep[:,COARSE:].sum(1)),dim=1).tolist(),
                'time':time.tolist(),'progress':torch.cat((coarse,fine),dim=1).tolist(),
                'rng_sha256':digest(rng.get_state().numpy())}
        self.calls += 1
        return mixed


def anchors(lock):
    for arm, item in lock['anchors'].items():
        path = Path(item['checkpoint'])
        info = read(path.with_suffix('.json'))
        assert sha(path)==item['checkpoint_sha256']==info['checkpoint_sha256']
        assert sha(Path(item['samples']))==item['samples_sha256']
        state = torch.load(path,map_location='cpu',weights_only=True)
        rows = old.fit_rows('med' if arm=='med' else 'band-byte')
        work,rng = old.prior.trace_check(state['trace'],SEED,rows,256)
        assert work==state['total']==lock['target_work'] and torch.equal(state['rng'],rng)
        assert state['seed']==SEED and state['device']=='cpu'
        assert state['initial']==lock['initial']
        if arm=='shared':
            assert info['lock_sha256']==sha(PREVIOUS/'lock.json')
        assert {int(step['step']) for step in state['optimizer']['state'].values()}=={847}
        yield arm, state


def prepare(out):
    old.memory()
    previous = read(PREVIOUS/'lock.json')
    assert not previous['formal_or_sealed_read'] and previous['seed']==SEED
    assert previous['fit']==read(old.SOURCE/'lock.json')['fit']
    assert len(set(previous['fit']+previous['reference']))==100
    assert previous['reference']==list(map(old.lifting.hash_array,old.reference()))
    sampled = {}
    for name, source in (('shared','band-byte'),('med','med')):
        prior_sample = PREVIOUS/'samples'/f'{source}.npz'
        notes = read(prior_sample.with_suffix('.json'))
        prior_model = PREVIOUS/'train/band-byte.pt' if name=='shared' else Path(previous['anchors'][name]['path'])
        assert notes['attempted']==notes['successes']==12 and notes['steps']==STEPS
        assert all(row['identity']==item['identity'] and row['flow_seed']==item['flow_seed']
                   for row,item in zip(notes['rows'],previous['roster'],strict=True))
        assert sha(prior_model)==notes['checkpoint_sha256'] and sha(prior_sample)==notes['sha256']
        sampled[name] = {'checkpoint':str(prior_model),'checkpoint_sha256':notes['checkpoint_sha256'],
                         'samples':str(prior_sample),'samples_sha256':notes['sha256']}
    assert tuple(old.lifting.SIZES)==(8,8,8,8,16,16,16) and (COARSE,SIZE)==(768,3072)
    data = old.fit_rows('band-byte')
    raw = old.fit_rows('raw')
    for coeff, pixels, identity in zip(data,raw,previous['fit'],strict=True):
        rgb = old.lifting.decode_layout(coeff.astype(np.uint8),'band')
        np.testing.assert_array_equal(old.lifting.lifted(rgb),coeff)
        assert old.lifting.hash_array(rgb)==identity
        np.testing.assert_array_equal(old.lifting.decode_layout(pixels.astype(np.uint8),'raw'),rgb)
    table = hazards()
    progress = np.asarray(rates(np.arange(STEPS+1,dtype=float)/STEPS)).T
    assert np.all(np.diff(progress,axis=0)>0) and np.all((table>0)&(table<=1))
    np.testing.assert_allclose(np.asarray([1,1])-np.cumprod(1-table,axis=0),progress[1:],rtol=0,atol=2e-15)
    np.testing.assert_array_equal(table[-1],[1,1])
    assert np.all(progress[1:-1,0]>progress[1:-1,1])
    # A known nonuniform target against uniform noise verifies the conditional transition identity.
    source = np.full(256,1/256)
    point = np.eye(1,256,172)[0]
    for k in range(STEPS):
        for b in range(2):
            x = (1-progress[k,b])*source + progress[k,b]*point
            y = (1-table[k,b])*x + table[k,b]*point
            np.testing.assert_allclose(y,(1-progress[k+1,b])*source+progress[k+1,b]*point,rtol=0,atol=2e-15)
    paths = [ROOT/'protocol.md',Path(__file__),Path(old.__file__),Path(old.lifting.__file__),
             Path(flow.__file__),Path(pilot.__file__),PREVIOUS/'lock.json',old.SOURCE/'band-byte/streams.npz',
             old.lifting.SOURCE/'inputs.npz']
    contract = {'sources':{str(p):sha(p) for p in paths},'assets':previous['assets'],'fit':previous['fit'],
        'reference':previous['reference'],'labels':previous['labels'],'roster':previous['roster'],
        'anchors':sampled,'seed':SEED,'initial':previous['anchors']['raw']['initial'],'power':old.POWER,
        'target_work':previous['plans']['band-byte']['work'],'steps':847,
        'budget':2**old.POWER,'clock_steps':STEPS,'fixed_geom_bytes':[COARSE,SIZE-COARSE],
        'progress':progress.tolist(),'hazards':table.tolist(),'device':'cpu','fit_rgb8_verified':80,
        'formal_or_sealed_read':False}
    assert set(dict(anchors(contract)))=={'shared','med'}
    out.mkdir(exist_ok=False)
    save(out/'lock.json',contract)


def train(out, lock):
    available = old.memory()
    mixer = TwoBandTransition()
    captured = {}
    rows = old.fit_rows('band-byte')
    tick,cpu_tick = perf_counter(),process_time()
    with patch.object(pilot,'transition',mixer):
        _,initial,trace,work,seconds,_,_ = flow.train(rows,256,256,torch.device('cpu'),lock['budget'],
            seed=SEED,capture=captured,schedule=map(np.array,base.batches(SEED,80)),
            step_noise=lambda i:old.prior.old_high.noise_seed(SEED,i))
    wall,cpu_s = perf_counter()-tick,process_time()-cpu_tick
    measured,rng = old.prior.trace_check(trace,SEED,rows,256)
    assert work==measured==lock['target_work'] and initial==lock['initial']
    assert len(trace)==mixer.calls==lock['steps'] and torch.equal(rng,captured['rng'])
    shared = dict(anchors(lock))['shared']
    physical = ('fit_indices','active_lengths','conv_shapes','conv_train_flop','noise_seed','noise_times')
    assert all(all(a[k]==b[k] for k in physical) for a,b in zip(trace,shared['trace'],strict=True))
    assert any(a['loss']!=b['loss'] for a,b in zip(trace,shared['trace'],strict=True))
    path = out/'coarse-first.pt'
    torch.save(captured,path)
    recovered = torch.load(path,map_location='cpu',weights_only=True)
    for key,tensor in recovered['model'].items():
        assert torch.equal(tensor,captured['model'][key])
    assert {int(v['step']) for v in recovered['optimizer']['state'].values()}=={lock['steps']}
    assert torch.equal(recovered['rng'],rng)
    save(out/'training.json',{'seed':SEED,'steps':mixer.calls,'work':work,'trace':trace,'probes':mixer.probes,
        'checkpoint_sha256':sha(path),'lock_sha256':sha(out/'lock.json'),'train_s':seconds,'wall_s':wall,
        'cpu_s':cpu_s,'available_before':available,'available_after':old.memory(),'device':'cpu'})
    print('real updates',mixer.calls,'conv FLOP',work,'wall_s',wall,flush=True)


@torch.inference_mode()
def simulate(model,key,thresholds,layout):
    """Use existing flow semantics with one extra opt-in per-position threshold."""
    start,cpu_start = perf_counter(),process_time()
    rng = torch.Generator().manual_seed(key['flow_seed'])
    state = torch.randint(256,(1,SIZE),generator=rng)
    active = torch.ones((1,SIZE),dtype=torch.bool)
    refresh_counts,states,shapes = [],{},[]
    forward_s,draw_s,decode_s = 0.,0.,0.
    for k,threshold in enumerate(thresholds):
        if k in POINTS:
            states[k] = state[0].numpy().astype(np.uint8)
        t = torch.full((1,),k/STEPS)
        tick = perf_counter()
        logits = model(state,t,active)
        forward_s += perf_counter()-tick
        shapes.append(list(logits.shape))
        tick = perf_counter()
        refresh = torch.rand(SIZE,generator=rng)<threshold
        scores = logits[0].T[refresh]
        if not torch.isfinite(scores).all():
            raise ValueError(f'nonfinite scores at step {k}')
        selected = torch.multinomial(scores.softmax(1),1,generator=rng).ravel() if len(scores) else torch.empty(0,dtype=torch.long)
        state[0,refresh] = selected
        draw_s += perf_counter()-tick
        refresh_counts.append([int(refresh[:COARSE].sum()),int(refresh[COARSE:].sum())])
    ids = state[0].numpy().astype(np.uint8)
    states[STEPS] = ids
    tick = perf_counter()
    rgb = old.lifting.decode_layout(ids,layout)
    decode_s += perf_counter()-tick
    wall_s,cpu_s = perf_counter()-start,process_time()-cpu_start
    assert shapes==[[1,256,SIZE]]*STEPS and refresh_counts[-1]==[COARSE,SIZE-COARSE]
    assert rgb.dtype==np.uint8 and rgb.shape==(32,32,3)
    recovery = old.lifting.lifted(rgb) if layout=='band' else base.domains([rgb],layout)[0]
    np.testing.assert_array_equal(recovery,ids)
    return rgb,states,{'calls':len(shapes),'logit_shapes':shapes,'rgb_sha256':old.lifting.hash_array(rgb),
        'refresh_counts':refresh_counts,'rng_sha256':digest(rng.get_state().numpy()),
        'forward_s':forward_s,'mask_and_draw_s':draw_s,'decode_s':decode_s,'wall_s':wall_s,'cpu_s':cpu_s}


def sample(out,lock):
    old.memory()
    model_paths = {arm:Path(item['checkpoint']) for arm,item in lock['anchors'].items()}
    model_paths['coarse-first'] = out/'coarse-first.pt'
    assert read(out/'training.json')['checkpoint_sha256']==sha(model_paths['coarse-first'])
    models,load_s = {},{}
    for arm in ARMS:
        tick = perf_counter()
        model = pilot.Endpoint(256)
        model.load_state_dict(torch.load(model_paths[arm],map_location='cpu',weights_only=True)['model'])
        models[arm] = model.eval()
        load_s[arm] = perf_counter()-tick
    tick = perf_counter()
    common = [1/(STEPS-k) for k in range(STEPS)]
    kernel_clock = torch.repeat_interleave(torch.tensor(lock['hazards'],dtype=torch.float32),
                                          torch.tensor([COARSE,SIZE-COARSE]),dim=1)
    setup = perf_counter()-tick
    kernels = {'shared':common,'coarse-first':kernel_clock,'med':common}
    layouts = {'shared':'band','coarse-first':'band','med':'med'}
    stored = {arm:np.load(item['samples'],allow_pickle=False) for arm,item in lock['anchors'].items()}
    output,rows = {a:{} for a in ARMS},{a:[] for a in ARMS}
    for index,key in enumerate(lock['roster']):
        for j in range(len(ARMS)):
            arm = ARMS[(index+j)%len(ARMS)]
            capture = {'identity':key['identity'],'flow_seed':key['flow_seed'],'rotation':j,'failure':None}
            try:
                rgb,states,stats = simulate(models[arm],key,kernels[arm],layouts[arm])
                capture.update(stats)
                if arm in stored:
                    np.testing.assert_array_equal(stored[arm][f'rgb_{index:02d}'],rgb)
                    np.testing.assert_array_equal(stored[arm][f'ids_{index:02d}'],states[STEPS])
                    capture['old_endpoint_byte_equal'] = True
                output[arm][f'rgb_{index:02d}'] = rgb
                for k,value in states.items():
                    output[arm][f'step{k:02d}_{index:02d}'] = value
            except (ValueError,AssertionError,RuntimeError) as exc:
                capture['failure'] = f'{type(exc).__name__}: {exc}'
            rows[arm].append(capture)
    for old_file in stored.values():
        old_file.close()
    for arm in ARMS:
        path = out/f'{arm}.npz'
        np.savez_compressed(path,**output[arm])
        done = sum(r['failure'] is None for r in rows[arm])
        inference_conv = sum(int(layer.weight.numel())*2*SIZE*STEPS for layer in
                             (models[arm].input,models[arm].body,models[arm].head))
        save(path.with_suffix('.json'),{'arm':arm,'rows':rows[arm],'attempted':12,'successes':done,
            'model_load_s':load_s[arm],'new_clock_setup_once_s':setup if arm=='coarse-first' else 0.,
            'clock_storage_bytes':kernel_clock.numel()*kernel_clock.element_size() if arm=='coarse-first' else 0,
            'conv_flop_per_valid_output':inference_conv,'checkpoint_sha256':sha(model_paths[arm]),'sha256':sha(path)})
        print(arm,done,'/12',flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('train','sample'))
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if args.phase=='train':
        prepare(args.out)
    lock = read(args.out/'lock.json')
    assert not lock['formal_or_sealed_read'] and all(sha(Path(p))==h for p,h in lock['sources'].items())
    {'train':train,'sample':sample}[args.phase](args.out,lock)


if __name__=='__main__':
    main()
