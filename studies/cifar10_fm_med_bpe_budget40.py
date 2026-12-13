"""Continue the paired CPU BPE-80 runs to 2**40 and test two frozen panels."""

from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import psutil
import torch

import cifar10_fm_med_bpe_budget as pair
import cifar10_fm_med_bytes40 as old40


ROOT = Path('tmp/2026-12-10-cifar-med-bpe-budget40')
PRIOR = Path('tmp/2026-12-10-cifar-med-bpe-budget/run-r01')
SECOND = Path('tmp/2026-12-10-cifar-bpe-width-source/run-r01/lock.json')
ARCHIVE40 = old40.ROOT/'run-r01'
READ, SAVE, SHA = pair.read, pair.save, pair.sha
POWERS, SEEDS = (36,38,40), pair.SEEDS
ARMS = ('raw','med','bpe','reach')
CONTRASTS = ('bpe-raw','bpe-med','reach-raw','reach-med','reach-bpe','med-raw')


def verify_parent(seed, tokens, old):
    path = PRIOR/'train'/f'38-{seed}-bpe.pt'
    notes = READ(path.with_suffix('.json'))
    state = torch.load(path,map_location='cpu',weights_only=True)
    assert notes['checkpoint_sha256'] == SHA(path) and notes['fit_lock_sha256'] == SHA(PRIOR/'inputs-lock.json')
    assert notes['resume_sha256'] == SHA(PRIOR/'train'/f'36-{seed}-bpe.pt')
    low = READ(PRIOR/'train'/f'36-{seed}-bpe.json')
    assert pair.old_high.same_trace(notes['trace'],state['trace']) and pair.old_high.same_trace(state['trace'][:len(low['trace'])],low['trace'])
    work, rng = pair.trace_check(state['trace'],seed,tokens,1280)
    assert work == state['total'] == notes['work'] == old['stops'][str(seed)]['38']['work']
    assert torch.equal(rng,state['rng']) and state['seed']==seed and state['device']=='cpu'
    verify_slots(state,seed,old['known'][f'38-{seed}-raw']['initial'])
    return path,notes,state


def verify_slots(state, seed, fingerprint):
    model = pair.init(seed)
    assert pair.flow.overlay(model)==state['initial']==fingerprint
    model.load_state_dict(state['model'],strict=True)
    optimizer = torch.optim.AdamW(model.parameters(),lr=.001)
    optimizer.load_state_dict(state['optimizer'])
    assert optimizer.param_groups[0]['lr']==.001 and len(optimizer.state)==len(list(model.parameters()))
    for parameter,moments in optimizer.state.items():
        assert parameter.isfinite().all() and int(moments['step'])==len(state['trace'])
        assert all(moments[k].isfinite().all() and moments[k].shape==parameter.shape for k in ('exp_avg','exp_avg_sq'))


def archival_high(old, authority):
    high_lock = old40.locked(ARCHIVE40)
    eval_report = READ(ARCHIVE40/'report.json')
    assert high_lock['identity']==authority['identity'] and high_lock['reference']==authority['reference']
    assert eval_report['lock_sha256']==SHA(ARCHIVE40/'lock.json') and not eval_report['formal_data_read']
    assert eval_report['all_valid'] and eval_report['features_sha256']==SHA(ARCHIVE40/'features.npz')
    known = {}
    for seed in SEEDS:
        for arm in ('raw','med'):
            name = f'{seed}-{arm}'
            predecessor = old['known'][f'38-{name}']
            path = ARCHIVE40/'train'/f'{name}.pt'
            meta = READ(path.with_suffix('.json'))
            assert meta['parent_sha256']==predecessor['checkpoint_sha256']==high_lock['state_shas'][name]
            assert meta['lock_sha256']==SHA(ARCHIVE40/'lock.json') and meta['total']==high_lock['total']
            state = old40.load_state(path,meta['checkpoint_sha256'],seed,old40.STOP)
            parent = READ(Path(predecessor['path']).with_suffix('.json'))['trace']
            assert pair.old_high.same_trace(state['trace'][:len(parent)],parent)
            assert pair.old_high.same_trace(meta['trace'],state['trace']) and state['initial']==predecessor['initial']
            samples = ARCHIVE40/'samples'/f'{name}.npz'
            manifest = READ(samples.with_suffix('.json'))
            assert manifest['samples_sha256']==SHA(samples) and manifest['attempted']==manifest['successes']==12
            assert manifest['steps']==16 and manifest['seed']==seed and manifest['arm']==arm
            with np.load(samples,allow_pickle=False) as f:
                for i,(row,key) in enumerate(zip(manifest['rows'],authority['identity'],strict=True)):
                    assert all(row[k]==v for k,v in key.items()) and row['failure'] is None and row['free_bytes']==3072
                    rgb,ids = f[f'rgb_{i:02d}'],f[f'ids_{i:02d}']
                    assert row['rgb_sha256']==pair.med.hash_array(rgb)
                    np.testing.assert_array_equal(ids,f[f'free_{i:02d}'])
                    np.testing.assert_array_equal(ids,pair.med.scan(pair.med.residual(rgb,arm)))
            known[f'40-{name}'] = {'path':str(path),'checkpoint_sha256':SHA(path),'sample':str(samples),
                'sample_sha256':SHA(samples),'steps':old40.STOP,'work':meta['total'],'initial':state['initial']}
    return known


def prepare(out):
    _,_,streams,_,authority = pair.tables()
    old = READ(PRIOR/'inputs-lock.json')
    prior_result = READ(PRIOR/'report.json')
    assert not old['formal_read'] and not prior_result['formal_or_sealed_read'] and prior_result['inputs_lock_sha256']==SHA(PRIOR/'inputs-lock.json')
    assert prior_result['features_sha256']==SHA(PRIOR/'features.npz')
    assert old['fit']==authority['fit'] and old['ref']==authority['reference']
    second = READ(SECOND)
    assert not second['formal_data_read'] and second['fit']==old['fit'] and second['dev']==old['ref']
    primary, supplement = old['identities'],second['supplement']
    assert len(primary)==len(supplement)==12 and all(len({row[k] for row in primary+supplement})==24
                    for k in ('identity','flow_seed','constraint_seed'))
    assert [{k:r[k] for k in ('identity','flow_seed')} for r in primary]==authority['identity']
    tokens = streams['fit','bpe']
    assert all(row['bpe_length'] in set(map(len,tokens)) for row in primary+supplement)
    high = archival_high(old,authority)
    addition, sources = {}, [Path(__file__),Path(pair.__file__),Path(pair.flow.__file__),ROOT/'protocol.md',SECOND,
        PRIOR/'inputs-lock.json',PRIOR/'report.json',PRIOR/'features.npz',ARCHIVE40/'lock.json',ARCHIVE40/'report.json',ARCHIVE40/'features.npz']
    for seed in SEEDS:
        path,notes,state = verify_parent(seed,tokens,old)
        target = pair.stop(tokens,seed,40)
        assert abs(target['work']-high[f'40-{seed}-raw']['work']) <= .05*2**40
        increment = target['steps']-len(state['trace'])
        forecast = notes['training_seconds']*increment/(len(state['trace'])-61)
        addition[seed] = target | {'parent_sha256':SHA(path),'old_steps':len(state['trace']),
            'increment_steps':increment,'increment_work':target['work']-state['total'],'forecast_cpu_seconds':forecast}
        sources.extend((path,path.with_suffix('.json')))
    all_known = old['known'] | high
    out.mkdir(exist_ok=False)
    SAVE(out/'lock.json',{'sources':{str(f):SHA(f) for f in sources},'fit':old['fit'],'ref':old['ref'],
        'feature_assets':old['feature_assets'],'panels':{'main':primary,'supplement':supplement},
        'known':all_known,'bpe40':addition,'codec':old['codec'],'formal_or_sealed_read':False})
    print('frozen schedules',addition,flush=True)


def locked(out):
    lock = READ(out/'lock.json')
    assert not lock['formal_or_sealed_read'] and all(SHA(Path(f))==h for f,h in lock['sources'].items())
    return lock


def train(out, seed):
    lock = locked(out)
    known = lock['bpe40'][str(seed)]
    available = psutil.virtual_memory().available
    if available<4*2**30 or known['forecast_cpu_seconds']>=120:
        SAVE(out/f'blocked-{seed}.json',{'host_available_bytes':available,'forecast_seconds':known['forecast_cpu_seconds'],
             'reason':'Frozen CPU admission gate did not pass'})
        return False
    _,_,streams,_,_ = pair.tables()
    rows = streams['fit','bpe']
    parent,_,state = verify_parent(seed,rows,READ(PRIOR/'inputs-lock.json'))
    assert SHA(parent)==known['parent_sha256']
    capture = {}
    folder = out/'train'
    folder.mkdir(exist_ok=True)
    path = folder/f'40-{seed}-bpe.pt'
    assert not path.exists() and not path.with_suffix('.json').exists()
    with patch.object(pair.flow.pilot,'Endpoint',return_value=pair.init(seed)) as constructor:
        _,initial,trace,total,seconds,_,_ = pair.flow.train(rows,1280,1280,torch.device('cpu'),2**40,
            seed=seed,resume=state,capture=capture,schedule=map(np.array,pair.base.batches(seed,80)),
            step_noise=lambda i:pair.old_high.noise_seed(seed,i))
        constructor.assert_called_once_with(1280)
    assert pair.flow.pilot.Endpoint is pair.NATIVE_ENDPOINT
    assert pair.old_high.same_trace(trace[:known['old_steps']],state['trace'])
    work,rng = pair.trace_check(trace,seed,rows,1280)
    assert work==total==known['work'] and len(trace)==known['steps'] and torch.equal(rng,capture['rng'])
    assert initial==state['initial'] and torch.equal(capture['rng'],rng)
    verify_slots(capture,seed,initial)
    pending = path.with_suffix('.pending')
    torch.save(capture,pending)
    saved = torch.load(pending,map_location='cpu',weights_only=True)
    verify_slots(saved,seed,initial)
    assert saved['total']==total and pair.old_high.same_trace(saved['trace'],trace) and torch.equal(saved['rng'],rng)
    pending.replace(path)
    SAVE(path.with_suffix('.json'),{'power':40,'seed':seed,'work':total,'steps':len(trace),'trace':trace,
        'increments':{'steps':len(trace)-len(state['trace']),'work':total-state['total']},'seconds':seconds,
        'initial':initial,'checkpoint_sha256':SHA(path),'parent_sha256':SHA(parent),'lock_sha256':SHA(out/'lock.json'),
        'host_available_bytes':available})
    print('trained',seed,len(trace),total,round(seconds,3),flush=True)
    return True


def checkpoint(out, lock, power, seed, arm):
    if arm=='bpe':
        path = (out if power==40 else PRIOR)/'train'/f'{power}-{seed}-{arm}.pt'
        if not path.exists():
            return None
        meta = READ(path.with_suffix('.json'))
        return path,meta['checkpoint_sha256']
    known = lock['known'][f'{power}-{seed}-{arm}']
    return Path(known['path']),known['checkpoint_sha256']


def sample_cell(out, lock, folder, keys, power, seed, arm, words, tokenizer, reach):
    source = checkpoint(out,lock,power,seed,arm)
    if source is None:
        return False
    path,digest = source
    assert SHA(path)==digest
    state = torch.load(path,map_location='cpu',weights_only=True)
    assert state['seed']==seed
    model = pair.NATIVE_ENDPOINT(1280 if arm=='bpe' else 256).eval()
    model.load_state_dict(state['model'],strict=True)
    data, results = {},[]
    for index,key in enumerate(keys):
        start,extras,timing = perf_counter(),{},{}
        words_used = words if arm=='bpe' else pair.base.BYTE_WORDS
        endpoint = pair.bpe_endpoint(words,tokenizer,reach,key,extras) if arm=='bpe' else None
        try:
            status,ids,free,rgb = pair.generate(model,words_used,None,[key],timings=timing,endpoint=endpoint)[0]
            data[f'free_{index:02d}'] = free
            if status['failure'] is None:
                tick = perf_counter()
                if arm != 'bpe':
                    assert len(ids)==len(free)==3072 and np.array_equal(ids,free)
                    rgb = pair.med.restore(rgb,arm)
                    np.testing.assert_array_equal(pair.med.scan(pair.med.residual(rgb,arm)),ids)
                timing['final_representation_s'] = perf_counter()-tick
                assert rgb.shape==(32,32,3) and rgb.dtype==np.uint8
                data.update({f'{arm}_{index:02d}':rgb,f'ids_{index:02d}':ids})
                if arm=='bpe':
                    data.update({f'reach_rgb_{index:02d}':extras['reach_rgb'],f'reach_ids_{index:02d}':extras['reach_ids']})
        except (AssertionError,ValueError) as error:
            status = {'failure':str(error) or 'invalid_pixel_or_token_reconstruction','free_bytes':None}
        row = key | status | {'timing':timing,'elapsed_seconds':perf_counter()-start}
        if row['failure'] is None:
            row.update({k:v for k,v in extras.items() if not isinstance(v,np.ndarray)})
            row['rgb_sha256'] = pair.med.hash_array(rgb)
            if arm=='bpe':
                row['reach_sha256'] = pair.med.hash_array(extras['reach_rgb'])
        results.append(row)
    file = folder/f'{power}-{seed}-{arm}.npz'
    assert not file.exists() and not file.with_suffix('.json').exists()
    np.savez_compressed(file,**data)
    SAVE(file.with_suffix('.json'),{'power':power,'seed':seed,'arm':arm,'attempted':12,'steps':16,
        'sha256':SHA(file),'checkpoint_sha256':digest,'rows':results})
    print('sample',folder.name,power,seed,arm,sum(x['failure'] is None for x in results),'/12',flush=True)
    return all(r['failure'] is None for r in results)


def sample(out, panel, seeds):
    lock = locked(out)
    words,tokenizer,_,_,_ = pair.tables()
    keys = lock['panels'][panel]
    reach = pair.flow.pilot.reachability(np.asarray(list(map(len,words))),max(k['bpe_length'] for k in keys))
    folder = out/panel
    folder.mkdir(exist_ok=True)
    axes = ((40,'bpe'),) if panel=='main' else tuple((p,a) for p in POWERS for a in ('raw','med','bpe'))
    attempted = [sample_cell(out,lock,folder,keys,p,s,a,words,tokenizer,reach) for s in seeds for p,a in axes]
    return all(attempted)


def extract_cells(out, lock, panel, ref, model, proc):
    metric = pair.base.metric
    result, cells = {},{}
    for p in POWERS:
        for s in SEEDS:
            if panel=='main':
                archive = (PRIOR if p<40 else ARCHIVE40)/'features.npz'
                with np.load(archive,allow_pickle=False) as f:
                    np.testing.assert_allclose(ref,f['reference'],rtol=0,atol=2e-5)
                    for arm in ARMS if p<40 else ('raw','med'):
                        key = f'{p}_{s}_{arm}' if p<40 else f'{s}_{arm}'
                        result[p,s,arm] = f[key]
                    if p<40:
                        cells[f'{p}-{s}-bpe'] = READ(PRIOR/'report.json')['samples'][f'{p}-{s}']
                        continue
            for arm in ('bpe',) if panel=='main' else ('raw','med','bpe'):
                file = out/panel/f'{p}-{s}-{arm}.npz'
                if not file.exists():
                    continue
                notes = READ(file.with_suffix('.json'))
                rows = notes['rows']
                assert SHA(file)==notes['sha256'] and notes['attempted']==len(rows)==12 and notes['steps']==16
                assert all(all(r[k]==v for k,v in key.items()) for r,key in zip(rows,lock['panels'][panel],strict=True))
                cells[f'{p}-{s}-{arm}'] = {'valid':sum(r['failure'] is None for r in rows),'attempted':12,
                    'free_exact':sum(r['free_bytes']==3072 for r in rows),'free_bytes':[r['free_bytes'] for r in rows],
                    'negative_log_mass':[r.get('negative_log_mass') for r in rows],
                    'cpu_stage_sum_s':{key:sum(r['timing'].get(key,0) for r in rows) for key in
                                       ('flow_s','constraint_s','decode_s','final_representation_s')},
                    'reach_constraint_sum_s':sum(r.get('reach_seconds',0) for r in rows)}
                if any(r['failure'] is not None for r in rows):
                    continue
                with np.load(file,allow_pickle=False) as f:
                    views = ((arm,arm,'rgb_sha256'),) if arm!='bpe' else ((arm,arm,'rgb_sha256'),('reach','reach_rgb','reach_sha256'))
                    for tag,key,digest in views:
                        pictures = np.stack([f[f'{key}_{i:02d}'] for i in range(12)])
                        assert list(map(pair.med.hash_array,pictures)) == [r[digest] for r in rows]
                        result[p,s,tag] = metric.cover.features(pictures,model,proc)
    return result,cells


def aggregate(values):
    mean = values.mean(0)
    point = float(mean[0]); interval = pair.base.summarize(point,mean[1:])
    return {'seeds':{s:pair.base.summarize(float(x[0]),x[1:]) for s,x in zip(SEEDS,values,strict=True)},
        'mean':interval,'decision':pair.infer_direction(values[:,0],interval)}


def analyze(vectors, ref, labels, panel):
    metric = pair.base.metric
    rng = np.random.default_rng(291203263+(panel=='supplement'))
    g = metric.frequencies(rng,np.zeros(12,dtype=np.uint8),1999)
    r = metric.frequencies(rng,labels,1999)
    values,points = {},{}
    for (p,s,a), features in vectors.items():
        kernel = metric.Decomposition(features,ref,ref)
        values[p,s,a] = np.r_[kernel.evaluate(unbiased=True)[0,0],kernel.evaluate(g,r,unbiased=True)[:,0]]
        points[f'{p}-{s}-{a}'] = float(values[p,s,a][0])
    levels = [p for p in POWERS if all((p,s,a) in values for s in SEEDS for a in ARMS)]
    diffs = {p:{f'{a}-{b}':np.stack([values[p,s,a]-values[p,s,b] for s in SEEDS])
               for a,b in (c.split('-') for c in CONTRASTS)} for p in levels}
    row = {p:{k:aggregate(v) for k,v in diff.items()} for p,diff in diffs.items()}
    did,slopes = {},{}
    for lo,hi in ((36,38),(38,40)):
        if lo not in diffs or hi not in diffs:
            continue
        did[f'{hi}-{lo}'] = {k:aggregate(diffs[hi][k]-diffs[lo][k]) for k in CONTRASTS}
        slopes[f'{hi}-{lo}'] = {a:aggregate(np.stack([values[hi,s,a]-values[lo,s,a] for s in SEEDS])/(hi-lo)) for a in ARMS}
    bend = {}
    if len(did)==2:
        bend = {k:aggregate((diffs[40][k]-2*diffs[38][k]+diffs[36][k])/2) for k in CONTRASTS}
    return {'complete_levels':levels,'points':points,'contrasts':row,'difference_in_differences':did,
             'local_arm_slopes_per_doubling':slopes,'change_of_gap_slopes_per_doubling':bend}


def score(out):
    lock = locked(out)
    _,_,_,reference,authority = pair.tables()
    metric = pair.base.metric
    path = metric.cover.ASSET
    assert all(SHA(path/k)==v for k,v in lock['feature_assets'].items())
    model = metric.ViTForImageClassification.from_pretrained(str(path),local_files_only=True).eval()
    proc = metric.ViTImageProcessor.from_pretrained(str(path),local_files_only=True)
    ref = metric.cover.features(reference,model,proc)
    labels = np.asarray(authority['labels'])
    panels = {}
    for name in lock['panels']:
        vectors,outputs = extract_cells(out,lock,name,ref,model,proc)
        features = out/f'features-{name}.npz'
        np.savez_compressed(features,reference=ref,labels=labels,**{f'{p}_{s}_{a}':v for (p,s,a),v in vectors.items()})
        panels[name] = analyze(vectors,ref,labels,name) | {'outputs':outputs,'features_sha256':SHA(features)}
        print(name,'levels',panels[name]['complete_levels'],flush=True)
    SAVE(out/'report.json',{'lock_sha256':SHA(out/'lock.json'),'formal_or_sealed_read':False,'panels':panels})


if __name__=='__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('prepare','train','main','supplement','score'))
    parser.add_argument('--out',required=True,type=Path)
    parser.add_argument('--seed',type=int,choices=SEEDS)
    args = parser.parse_args()
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    torch.set_num_threads(1)
    if args.phase=='train':
        if args.seed is None:
            parser.error('train requires --seed')
        raise SystemExit(0 if train(args.out,args.seed) else 3)
    if args.phase in ('main','supplement'):
        raise SystemExit(0 if sample(args.out,args.phase,SEEDS if args.seed is None else (args.seed,)) else 4)
    {'prepare':prepare,'score':score}[args.phase](args.out)
