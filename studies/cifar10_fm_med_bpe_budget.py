"""Add the missing BPE-80 cells to the paired CPU RGB8/MED experiment."""

from argparse import ArgumentParser
from hashlib import sha256
from itertools import islice
from pathlib import Path
from time import perf_counter, process_time
from unittest.mock import patch

import numpy as np
import psutil
import torch

import cifar10_fm_backbone_width as packed
import cifar10_fm_endpoint_conditional as exact
import cifar10_fm_med_bytes38 as old_high
from cifar10_fm_sample_shards import generate
from rust_bpe_bytes import decode_rows


ROOT = Path('tmp/2026-12-10-cifar-med-bpe-budget')
LOW, HIGH = old_high.LOW, old_high.ROOT/'run-r01'
base, flow, med = old_high.base, old_high.base.flow, old_high.base.med
read, save, sha = old_high.read, old_high.save, base.sha
SEEDS, POWERS, OLD = base.SEEDS, (36, 38), {36: LOW, 38: HIGH}
WORDS = packed.prior.CODEC/'fit80-bpe.json'
NATIVE_ENDPOINT = flow.pilot.Endpoint
ARMS = ('raw', 'med', 'bpe', 'reach')


def tables():
    source, words, streams, _ = packed.packed_streams()
    authority = base.locked(LOW)
    assert source['fit_identities'] == authority['fit'] and source['dev_identities'] == authority['reference']
    tokenizer = med.baseline.table(WORDS)
    assert words == tokenizer[1] and len(words) == 1280
    with np.load(LOW/'inputs.npz',allow_pickle=False) as record:
        assert np.array_equal(record['raw_fit'],np.stack(streams['fit','raw']))
        ref = record['reference']
    assert list(map(med.hash_array,ref)) == authority['reference']
    return words, tokenizer, streams, ref, authority


def init(seed):
    torch.manual_seed(seed)
    raw = NATIVE_ENDPOINT(256)
    torch.manual_seed(seed)
    bpe = NATIVE_ENDPOINT(1280)
    with torch.no_grad():
        bpe.embedding.weight[:256].copy_(raw.embedding.weight[:256])
        bpe.embedding.weight[1280].copy_(raw.embedding.weight[256])
        bpe.input.load_state_dict(raw.input.state_dict())
        bpe.body.load_state_dict(raw.body.state_dict())
        bpe.head.weight[:256].copy_(raw.head.weight)
        bpe.head.bias[:256].copy_(raw.head.bias)
    assert flow.overlay(bpe) == flow.overlay(raw)
    return bpe


def stop(rows, seed, power):
    model = init(seed)
    ledger = flow.CompleteBudget(2**power)
    for pair in base.batches(seed,80):
        width = max(len(rows[i]) for i in pair)
        next_cost = sum(flow.cost(model,2*width).values())
        if not ledger.fits_closer(next_cost):
            break
        ledger.commit(next_cost)
    ledger.check()
    return {'steps':ledger.steps,'work':ledger.total,'next_work':next_cost}


def trace_check(trajectory, seed, rows, classes):
    work = 0
    widths = (flow.pilot.EMBED + 1, flow.pilot.WIDTH, classes)
    dimensions = ((widths[1],widths[0],3),(widths[1],widths[1],3),(classes,widths[1],1))
    for i,(step,pair) in enumerate(zip(trajectory,islice(base.batches(seed,80),len(trajectory)),strict=True)):
        token_lengths = [len(rows[n]) for n in pair]
        span = max(token_lengths)
        expected = [([2,inp,span],[2,out,span]) for out,inp,_ in dimensions]
        actual = [(s[0],s[1]) for s in step['conv_shapes']]
        assert step['active_lengths'] == token_lengths and actual == expected and step['fit_indices'] == pair
        noise = old_high.noise_seed(seed,i)
        assert step['noise_seed'] == noise
        rng = torch.Generator().manual_seed(noise)
        assert torch.rand(2,generator=rng).tolist() == step['noise_times']
        parts = flow.convolution_terms(actual,dimensions)
        assert step['conv_flop_terms'] == parts and step['conv_train_flop'] == {k:sum(v.values()) for k,v in parts.items()}
        work += sum(step['conv_train_flop'].values())
        assert step['cumulative_conv_flop'] == work
    torch.randint(classes,(2,span),generator=rng)
    torch.rand((2,span),generator=rng)
    return work,rng.get_state()


def old_cells(authority, raw_rows):
    records = {}
    for power, directory in OLD.items():
        if not directory.is_dir():
            continue
        result = read(directory/'report.json')
        fit_path = directory/('protocol.json' if power==36 else 'resume-lock.json')
        receipt = read(fit_path)
        assert not result['formal_data_read'] and not receipt['formal_data_read']
        assert result['features_sha256'] == sha(directory/'features.npz')
        assert receipt['identity'] == authority['identity']
        if power == 38:
            assert result['root_lock_sha256'] == sha(fit_path)
        for seed in SEEDS:
            for arm in ('raw','med'):
                path = directory/'train'/f'{seed}-{arm}.pt'
                notes = read(path.with_suffix('.json'))
                state = torch.load(path,map_location='cpu',weights_only=True)
                shared = flow.overlay(init(seed))
                assert notes['checkpoint_sha256'] == sha(path)
                assert state['initial'] == shared and state['seed'] == seed and state['device'] == 'cpu'
                assert old_high.same_trace(notes['trace'],state['trace'])
                work, rng = trace_check(state['trace'],seed,raw_rows,256)
                assert work == notes['total_flop'] == state['total'] and abs(work-2**power) < .05*2**power
                assert torch.equal(rng,state['rng']) and {int(s['step']) for s in state['optimizer']['state'].values()} == {notes['steps']}
                if power == 38:
                    lower = records[f'36-{seed}-{arm}']
                    assert notes['resume_state_sha256'] == lower['checkpoint_sha256']
                    ancestor = read(LOW/'train'/f'{seed}-{arm}.json')['trace']
                    assert old_high.same_trace(state['trace'][:len(ancestor)],ancestor)
                sample = directory/'samples'/f'{seed}-{arm}.npz'
                rows = read(sample.with_suffix('.json'))
                assert rows['samples_sha256'] == sha(sample) and rows['successes'] == rows['attempted'] == 12
                assert rows['steps'] == 16 and rows['seed'] == seed and rows['arm'] == arm
                assert [{k:v[k] for k in ('identity','flow_seed')} for v in rows['rows']] == authority['identity']
                with np.load(sample,allow_pickle=False) as z:
                    for index,row in enumerate(rows['rows']):
                        ids,rgb = z[f'ids_{index:02d}'],z[f'rgb_{index:02d}']
                        assert np.array_equal(ids,z[f'free_{index:02d}']) and len(ids) == row['free_bytes'] == 3072
                        assert row['failure'] is None and row['rgb_sha256'] == med.hash_array(rgb)
                        np.testing.assert_array_equal(med.scan(med.residual(rgb,arm)),ids)
                records[f'{power}-{seed}-{arm}'] = {'path':str(path),'checkpoint_sha256':sha(path),
                    'sample':str(sample),'sample_sha256':sha(sample),'steps':notes['steps'],'work':work,'initial':shared}
    return records


def codec_probe(tokenizer, streams):
    raw = np.stack(streams['fit','raw']).astype(np.uint8)
    images = [med.offset_inverse(row,32,32) for row in raw]
    expected = {'raw':list(raw),'med':base.domains(images,'med')}
    timer = perf_counter(),process_time()
    bpe = med.normal_ids(list(raw),tokenizer)
    bpe_encode = [perf_counter()-timer[0],process_time()-timer[1]]
    for tokens, saved in zip(bpe,streams['fit','bpe'],strict=True):
        np.testing.assert_array_equal(tokens,saved)
    timer = perf_counter(),process_time()
    unpacked = decode_rows(tokenizer[0],[tokenizer[2][x] for x in bpe],3072,256)
    bpe_decode = [perf_counter()-timer[0],process_time()-timer[1]]
    np.testing.assert_array_equal(unpacked,raw)
    timer = perf_counter(),process_time()
    transformed = base.domains(images,'med')
    med_encode = [perf_counter()-timer[0],process_time()-timer[1]]
    np.testing.assert_array_equal(transformed,expected['med'])
    timer = perf_counter(),process_time()
    for row,rgb in zip(transformed,images,strict=True):
        np.testing.assert_array_equal(med.restore(med.offset_inverse(row,32,32),'med'),rgb)
    med_decode = [perf_counter()-timer[0],process_time()-timer[1]]
    return {'images':80,'raw_bytes':raw.size,'bpe_tokens':sum(map(len,bpe)),
            'seconds_wall_cpu':{'med_encode':med_encode,'med_decode':med_decode,'bpe_encode':bpe_encode,'bpe_decode':bpe_decode},
            'bpe_production_json_bytes':WORDS.stat().st_size,'bpe_dictionary_only_zlib_bytes':len(med.wire.ac.dictionary(tokenizer[3],tokenizer[1])),
            'raw_or_med_learned_side_bytes':0,'bpe_historical_fit_charge_known':False}


def train(out):
    out.mkdir(exist_ok=False)
    words, tokenizer, streams, _, authority = tables()
    raw, bpe = (streams['fit',a] for a in ('raw','bpe'))
    known = old_cells(authority,raw)
    assert all(f'36-{seed}-{arm}' in known for seed in SEEDS for arm in ('raw','med'))
    lengths = np.random.default_rng(291210380).choice(list(map(len,bpe)),size=12)
    identities = [item | {'bpe_length':int(n),'constraint_seed':386000100+i}
                  for i,(item,n) in enumerate(zip(authority['identity'],lengths,strict=True))]
    cells = {str(seed):{str(power):stop(bpe,seed,power) for power in POWERS} for seed in SEEDS}
    for key, cell in known.items():
        power, seed, _ = key.split('-')
        assert abs(cells[seed][power]['work']-cell['work']) <= .05*2**int(power)
    source = (Path(__file__),Path(flow.__file__),ROOT/'protocol.md',WORDS,packed.LEDGER,LOW/'protocol.json',HIGH/'resume-lock.json')
    configured_features = read(base.metric.FROZEN)['feature_assets']
    assert all(sha(base.metric.cover.ASSET/name)==digest for name,digest in configured_features.items())
    lock = {'sources':{str(p):sha(p) for p in source},'fit':authority['fit'],'ref':authority['reference'],
            'identities':identities,'known':known,'stops':cells,'feature_assets':configured_features,
            'codec':codec_probe(tokenizer,streams),'formal_read':False}
    save(out/'inputs-lock.json',lock)
    (out/'train').mkdir()
    fallback = []
    for seed in SEEDS:
        previous = None
        for power in POWERS:
            available = psutil.virtual_memory().available
            plan = cells[str(seed)][str(power)]
            if power==38 and (not all(f'38-{seed}-{arm}' in known for arm in ('raw','med')) or available<2**31
                              or low_secs*(plan['steps']/len(previous['trace'])-1) >= 120):
                fallback.append({'seed':seed,'power':power,'available':available,'reason':'high preregistered admission failed'})
                continue
            model = init(seed)
            captured = {}
            with patch.object(flow.pilot,'Endpoint',return_value=model) as factory:
                _,initial,trace,total,seconds,_,_ = flow.train(bpe,1280,1280,torch.device('cpu'),2**power,seed=seed,
                    resume=previous,capture=captured,schedule=map(np.array,base.batches(seed,80)),
                    step_noise=lambda i:old_high.noise_seed(seed,i))
                factory.assert_called_once_with(1280)
            assert flow.pilot.Endpoint is NATIVE_ENDPOINT
            work,rng = trace_check(trace,seed,bpe,1280)
            assert work == total == plan['work'] and len(trace) == plan['steps'] and torch.equal(rng,captured['rng'])
            assert {int(s['step']) for s in captured['optimizer']['state'].values()} == {len(trace)}
            assert initial == known[f'{power}-{seed}-raw']['initial']
            if previous is not None:
                assert old_high.same_trace(trace[:len(previous['trace'])],previous['trace'])
            file = out/'train'/f'{power}-{seed}-bpe.pt'
            torch.save(captured,file)
            previous_hash = None if previous is None else sha(out/'train'/f'36-{seed}-bpe.pt')
            save(file.with_suffix('.json'),{'seed':seed,'power':power,'initial':initial,'trace':trace,'work':work,
                    'training_seconds':seconds,'checkpoint_sha256':sha(file),'resume_sha256':previous_hash,
                    'host_available_before':available,'fit_lock_sha256':sha(out/'inputs-lock.json')})
            previous = torch.load(file,map_location='cpu',weights_only=True)
            if power == 36:
                low_secs = seconds
            print('train',seed,power,len(trace),work,round(seconds,3),flush=True)
    save(out/'train/fallback.json',fallback)


def bpe_endpoint(words, tokenizer, reach, identity, extras):
    widths = np.asarray(list(map(len,words)))

    def finish(scores, free, _, timings):
        tick = perf_counter()
        n = len(free)
        probabilities,groups,lens,_ = exact.prepare(scores,widths,n)
        extra = 3072 - n*int(lens[0])
        dp = exact.suffix(groups,lens-lens[0],extra)
        ids = exact.exact_sample(probabilities,widths-lens[0],dp,extra,identity['constraint_seed'])
        timings['constraint_s'] += perf_counter()-tick
        reach_tick = perf_counter()
        other = flow.pilot.feasible_sample(scores,widths,reach,identity['constraint_seed'])
        extras['reach_seconds'] = perf_counter()-reach_tick
        tick = perf_counter()
        for label, tokens in (('exact',ids),('reach',other)):
            np.testing.assert_array_equal(flow.pilot.pixel_rows(words,tokens),
                decode_rows(tokenizer[0],[tokenizer[2][tokens]],3072,256)[0])
            extras[label+'_rgb'] = exact.decode(words,tokens)
        timings['decode_s'] += perf_counter()-tick
        extras.update(reach_ids=other,negative_log_mass=float(-dp[0,extra]),score_sha256=sha256(scores.tobytes()).hexdigest())
        return {'failure':None,'free_bytes':int(widths[free].sum())},ids,free,extras['exact_rgb']

    return finish


def sample(out):
    lock = read(out/'inputs-lock.json')
    words, tokenizer, _, _, _ = tables()
    assert not lock['formal_read'] and all(sha(Path(f))==digest for f,digest in lock['sources'].items())
    identities = lock['identities']
    reach = flow.pilot.reachability(np.asarray(list(map(len,words))),max(i['bpe_length'] for i in identities))
    (out/'samples').mkdir()
    for power in POWERS:
        for seed in SEEDS:
            path = out/'train'/f'{power}-{seed}-bpe.pt'
            if not path.is_file():
                continue
            report = read(path.with_suffix('.json'))
            assert report['checkpoint_sha256'] == sha(path) and report['fit_lock_sha256'] == sha(out/'inputs-lock.json')
            state = torch.load(path,map_location='cpu',weights_only=True)
            model = NATIVE_ENDPOINT(1280)
            model.load_state_dict(state['model'],strict=True)
            model.eval()
            data, rows = {}, []
            for i,key in enumerate(identities):
                extras,timing = {},{}
                try:
                    status,tokens,free,rgb = generate(model,words,None,[key],timings=timing,
                                                    endpoint=bpe_endpoint(words,tokenizer,reach,key,extras))[0]
                    data[f'free_{i:02d}'] = free
                    if status['failure'] is None:
                        assert rgb.shape == (32,32,3) and rgb.dtype == np.uint8
                        data.update({f'bpe_{i:02d}':rgb,f'ids_{i:02d}':tokens,
                                     f'reach_rgb_{i:02d}':extras['reach_rgb'],f'reach_ids_{i:02d}':extras['reach_ids']})
                except (ValueError,AssertionError) as exc:
                    status = {'failure':str(exc),'free_bytes':None}
                row = key | status | {'timing':timing}
                if row['failure'] is None:
                    row.update({k:v for k,v in extras.items() if not isinstance(v,np.ndarray)})
                    row.update(exact_sha256=med.hash_array(rgb),reach_sha256=med.hash_array(extras['reach_rgb']))
                rows.append(row)
            file = out/'samples'/f'{power}-{seed}-bpe.npz'
            np.savez_compressed(file,**data)
            save(file.with_suffix('.json'),{'seed':seed,'power':power,'attempted':12,'rows':rows,'steps':16,
                                           'sha256':sha(file),'checkpoint_sha256':sha(path)})
            print('sample',seed,power,sum(i['failure'] is None for i in rows),'/12',flush=True)


def infer_direction(points, aggregate):
    low,high = aggregate['conditional_95_basic']
    if all(p <= -.1 for p in points) and high < 0:
        return 'first arm improves'
    if all(p >= .1 for p in points) and low > 0:
        return 'first arm worse'
    return 'unresolved'


def score(out):
    lock = read(out/'inputs-lock.json')
    _,_,_,reference,authority = tables()
    assert lock['fit']==authority['fit'] and lock['ref']==authority['reference']
    metric = base.metric
    asset = metric.cover.ASSET
    assert all(sha(asset/name)==digest for name,digest in lock['feature_assets'].items())
    model = metric.ViTForImageClassification.from_pretrained(str(asset),local_files_only=True).eval()
    proc = metric.ViTImageProcessor.from_pretrained(str(asset),local_files_only=True)
    ref = metric.cover.features(reference,model,proc)
    ids = np.asarray(authority['labels'])
    rng = np.random.default_rng(base.CALIBRATION)
    gp = metric.frequencies(rng,np.zeros(12,dtype=np.uint8),1999)
    rp = metric.frequencies(rng,ids,1999)
    slots, statements, fitted = {}, {}, {'reference':ref,'labels':ids}
    draws, cells = {}, {}
    for power in POWERS:
        summaries = []
        for seed in SEEDS:
            new = out/'samples'/f'{power}-{seed}-bpe.npz'
            if not new.is_file():
                continue
            manifest = read(new.with_suffix('.json'))
            rows = manifest['rows']
            assert len(rows)==manifest['attempted']==12 and manifest['sha256']==sha(new) and manifest['steps']==16
            assert all(all(row[k]==v for k,v in key.items()) for row,key in zip(rows,lock['identities'],strict=True))
            cells[f'{power}-{seed}'] = {'valid':sum(r['failure'] is None for r in rows), 'attempted':12,
                 'free_exact':sum(r['free_bytes']==3072 for r in rows),'free_bytes':[r['free_bytes'] for r in rows],
                 'negative_log_mass':[r.get('negative_log_mass') for r in rows]}
            if any(r['failure'] is not None for r in rows):
                continue
            data = {}
            with np.load(new,allow_pickle=False) as f:
                for arm,key,h in (('bpe','bpe','exact_sha256'),('reach','reach_rgb','reach_sha256')):
                    data[arm] = np.stack([f[f'{key}_{i:02d}'] for i in range(12)])
                    assert list(map(med.hash_array,data[arm])) == [r[h] for r in rows]
            with np.load(OLD[power]/'features.npz',allow_pickle=False) as f:
                np.testing.assert_allclose(ref,f['reference'],rtol=0,atol=2e-5)
                for arm in ('raw','med'):
                    existing = lock['known'][f'{power}-{seed}-{arm}']
                    assert sha(Path(existing['sample'])) == existing['sample_sha256']
                    fitted[f'{power}_{seed}_{arm}'] = f[f'{seed}_{arm}']
            for arm,rgb in data.items():
                fitted[f'{power}_{seed}_{arm}'] = metric.cover.features(rgb,model,proc)
            points, bootstrap, deleted = {},{},{}
            for arm in ARMS:
                probe = metric.Decomposition(fitted[f'{power}_{seed}_{arm}'],ref,ref)
                points[arm] = probe.evaluate(unbiased=True)[0,0]
                bootstrap[arm] = probe.evaluate(gp,rp,unbiased=True)[:,0]
                deleted[arm] = metric.deletion(probe,len(ref),ids,unbiased=True)['generator'][:,0]
            contrasts = [('bpe','raw'),('bpe','med'),('reach','bpe'),('reach','raw'),('reach','med'),('med','raw')]
            deltas = {}
            for a,b in contrasts:
                point = points[a]-points[b]
                val = bootstrap[a]-bootstrap[b]
                difference = deleted[a]-deleted[b]
                deltas[a+'-'+b] = base.summarize(point,val) | {'leave_one_identity_range':[float(min(difference)),float(max(difference))]}
                draws[power,seed,a+'-'+b] = point,val
            slots[f'{power}-{seed}'] = {'scores':{arm:base.summarize(points[arm],bootstrap[arm]) for arm in ARMS},'contrasts':deltas}
            summaries.append(seed)
        if summaries == list(SEEDS):
            statements[power] = {}
            for a,b in contrasts:
                name = a+'-'+b
                pts, boot = zip(*(draws[power,s,name] for s in SEEDS),strict=True)
                agg = base.summarize(np.mean(pts),np.mean(boot,axis=0))
                statements[power][name] = agg | {'decision':infer_direction(pts,agg)}
    effects = {}
    if all(p in statements for p in POWERS):
        for name in ('bpe-raw','bpe-med','reach-raw','reach-med','med-raw'):
            deltas = []
            for s in SEEDS:
                a,b = (draws[p,s,name] for p in POWERS)
                deltas.append((b[0]-a[0],b[1]-a[1]))
            effects[name] = {'by_seed':{s:base.summarize(*item) for s,item in zip(SEEDS,deltas,strict=True)},
                'mean':base.summarize(np.mean([x[0] for x in deltas]),np.mean([x[1] for x in deltas],axis=0))}
    np.savez_compressed(out/'features.npz',**fitted)
    save(out/'report.json',{'slots':slots,'paired':statements,'budget_interactions':effects,'samples':cells,
                           'features_sha256':sha(out/'features.npz'),'inputs_lock_sha256':sha(out/'inputs-lock.json'),
                           'formal_or_sealed_read':False})
    print('paired',statements,flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('train','sample','score'))
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    torch.set_num_threads(1)
    {'train':train,'sample':sample,'score':score}[args.phase](args.out)
