"""Compare fixed subband lifting with and without BPE through the native CPU FM path."""

from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
from time import perf_counter, process_time
from unittest.mock import patch

import numpy as np
import psutil
import torch

import cifar10_fm_frequency_bands as bands
import cifar10_fm_med_bpe_budget as prior
import cifar10_pixel_lifting as lifting
from cifar10_fm_sample_shards import generate
from rust_bpe_bytes import decode_rows


ROOT = Path('tmp/2026-12-11-cifar-lifting-fm')
SOURCE = lifting.ROOT/'run-r02'
ARCHIVE = prior.ROOT/'run-r01'
SEED = 291203
POWER = 38
ARMS = ('raw', 'med', 'raw-bpe', 'band-byte', 'band-bpe')
NEW = ('band-byte', 'band-bpe')
base, flow, exact = prior.base, prior.flow, prior.exact
read, save, sha = prior.read, prior.save, prior.sha
BYTE_WORDS = tuple(bytes([i]) for i in range(256))


def memory():
    available = psutil.virtual_memory().available
    if available < 4*2**30:
        raise RuntimeError(f'CPU memory gate: {available}')
    return available


def fit_rows(arm):
    with np.load(SOURCE/arm/'streams.npz', allow_pickle=False) as packed:
        return np.split(packed['fit_ids'].astype(np.int64), np.cumsum(packed['fit_lengths'])[:-1])


def tables(arm):
    if arm == 'raw-bpe':
        return lifting.table(lifting.BPE)
    if arm == 'band-bpe':
        return lifting.table(SOURCE/'band-bpe.json')
    return (None, BYTE_WORDS, None, None)


def reference():
    with np.load(lifting.SOURCE/'inputs.npz', allow_pickle=False) as data:
        return data['reference']


def prepare(out):
    out.mkdir(exist_ok=False)
    (out/'train').mkdir()
    (out/'samples').mkdir()
    source_lock = read(SOURCE/'lock.json')
    previous = read(ARCHIVE/'inputs-lock.json')
    authority = base.locked(prior.LOW)
    ref = reference()
    assert not source_lock['formal_or_sealed_read'] and not previous['formal_read']
    assert source_lock['fit'] == previous['fit'] == authority['fit']
    assert source_lock['dev'] == previous['ref'] == authority['reference'] == list(map(lifting.hash_array,ref))
    assert all(sha(Path(path)) == h for path,h in previous['sources'].items())
    assert previous['codec']['images']==80
    old = prior.old_cells(authority, fit_rows('raw'))
    anchors = {arm:old[f'{POWER}-{SEED}-{arm}'] for arm in ('raw','med')}
    bpe_tag = f'{POWER}-{SEED}-bpe'
    archived_bpe = ARCHIVE/'train'/f'{bpe_tag}.pt'
    archived_sample = ARCHIVE/'samples'/f'{bpe_tag}.npz'
    note = read(archived_bpe.with_suffix('.json'))
    samples = read(archived_sample.with_suffix('.json'))
    assert note['checkpoint_sha256']==sha(archived_bpe) and note['fit_lock_sha256']==sha(ARCHIVE/'inputs-lock.json')
    assert samples['sha256']==sha(archived_sample) and samples['checkpoint_sha256']==note['checkpoint_sha256']
    assert samples['steps']==16 and samples['attempted']==12
    assert all(r['failure'] is None for r in samples['rows'])
    for r,k in zip(samples['rows'],previous['identities'],strict=True):
        assert all(r[key]==val for key,val in k.items())
    state = torch.load(archived_bpe,map_location='cpu',weights_only=True)
    raw_bpe = fit_rows('raw-bpe')
    assert state['seed']==SEED and state['device']=='cpu' and state['initial']==anchors['raw']['initial']
    work,rng = prior.trace_check(state['trace'],SEED,raw_bpe,1280)
    assert work==note['work']==state['total'] and torch.equal(rng,state['rng'])
    assert len(state['trace'])==previous['stops'][str(SEED)][str(POWER)]['steps']
    assert {int(s['step']) for s in state['optimizer']['state'].values()} == {len(state['trace'])}
    assert prior.old_high.same_trace(state['trace'],note['trace'])
    anchors['raw-bpe'] = {'path':str(archived_bpe),'checkpoint_sha256':sha(archived_bpe),
                          'sample':str(archived_sample),'sample_sha256':sha(archived_sample),
                          'steps':len(state['trace']),'work':work}
    indices = np.random.default_rng(291210380).choice(80,size=12)
    assert [len(raw_bpe[i]) for i in indices] == [r['bpe_length'] for r in previous['identities']]
    band_bpe = fit_rows('band-bpe')
    roster = [key | {'fit_length_index':int(i),'band_bpe_length':len(band_bpe[i])}
              for i,key in zip(indices,previous['identities'],strict=True)]
    plans, codec = {}, {}
    raw = fit_rows('raw')
    source_identity = source_lock['fit']
    fit_rgb = np.stack([lifting.decode_layout(row.astype(np.uint8),'raw') for row in raw])
    for arm in ARMS:
        memory()
        rows = fit_rows(arm)
        tok,words,lookup,merges = tables(arm)
        layout = 'band' if arm in NEW else ('med' if arm=='med' else 'raw')
        t = perf_counter(), process_time()
        coefficients = np.stack([lifting.lifted(im) for im in fit_rgb]) if arm in NEW else (
            base.domains(fit_rgb,'med') if arm=='med' else np.stack(raw).astype(np.uint8))
        transform = [perf_counter()-t[0],process_time()-t[1]]
        t = perf_counter(), process_time()
        if tok is None:
            fitted = coefficients
        else:
            fitted = lifting.encode((tok,words,lookup,merges),coefficients)
        for fit, archive in zip(fitted,rows,strict=True):
            np.testing.assert_array_equal(fit,archive)
        encode_s = [perf_counter()-t[0],process_time()-t[1]]
        t = perf_counter(), process_time()
        expanded = coefficients if tok is None else decode_rows(tok,[lookup[x] for x in rows],3072,256)
        np.testing.assert_array_equal(expanded,coefficients)
        for vals,h in zip(expanded,source_identity,strict=True):
            assert lifting.hash_array(lifting.decode_layout(vals,layout))==h
        decode_s = [perf_counter()-t[0],process_time()-t[1]]
        if arm in NEW:
            if len(words)==1280:
                plans[arm] = prior.stop(rows,SEED,POWER)
            else:
                goal = flow.CompleteBudget(2**POWER)
                cost = sum(flow.cost(prior.NATIVE_ENDPOINT(256),2*3072).values())
                while goal.fits_closer(cost):
                    goal.commit(cost)
                goal.check()
                plans[arm] = {'steps':goal.steps,'work':goal.total,'next_work':cost}
        codec[arm] = {'transform_wall_cpu_s':transform,'encode_and_fit_stream_check_wall_cpu_s':encode_s,
            'decode_and_fit_rgb8_check_wall_cpu_s':decode_s,'fit_tokens':sum(map(len,rows)),
            'vocab':len(words),'dict_json_bytes':(lifting.BPE if arm=='raw-bpe' else SOURCE/'band-bpe.json').stat().st_size
            if tok is not None else 0,'fitted_dict_cost_from_compression_predecessor':tok is not None,
            'per_image_geometry_bytes':0}
    totals = [c['work'] for c in (*anchors.values(),*plans.values())]
    assert max(totals)-min(totals) < .05*2**POWER and max(abs(c-2**POWER) for c in totals) < .05*2**POWER
    path_list = [ROOT/'protocol.md',Path(__file__),Path(prior.__file__),Path(lifting.__file__),
                 Path(exact.__file__),Path(bands.__file__),SOURCE/'lock.json',SOURCE/'primary.json',
                 SOURCE/'band-bpe.json',lifting.BPE,lifting.SOURCE/'inputs.npz',ARCHIVE/'inputs-lock.json',
                 *(SOURCE/arm/'streams.npz' for arm in ARMS)]
    assets = read(base.metric.FROZEN)['feature_assets']
    assert all(sha(base.metric.cover.ASSET/k)==v for k,v in assets.items())
    save(out/'lock.json',{'seed':SEED,'power':POWER,'cpu_threads':1,'fit':source_identity,
        'reference':source_lock['dev'],'labels':source_lock['labels'],'roster':roster,'anchors':anchors,
        'plans':plans,'codec':codec,'assets':assets,'sources':{str(p):sha(p) for p in path_list},
        'available_bytes':memory(),'formal_or_sealed_read':False})


def train(out, lock):
    for arm in NEW:
        available = memory()
        rows = fit_rows(arm)
        classes = lock['codec'][arm]['vocab']
        plan = lock['plans'][arm]
        captured = {}
        torch.manual_seed(SEED)
        model = prior.NATIVE_ENDPOINT(256) if classes==256 else prior.init(SEED)
        tick = perf_counter(),process_time()
        with patch.object(flow.pilot,'Endpoint',return_value=model) as factory:
            _,initial,trace,total,seconds,_,_ = flow.train(rows,classes,classes,torch.device('cpu'),2**POWER,
                seed=SEED,capture=captured,schedule=map(np.array,base.batches(SEED,80)),
                step_noise=lambda i:prior.old_high.noise_seed(SEED,i))
            factory.assert_called_once_with(classes)
        wall,cpu = perf_counter()-tick[0],process_time()-tick[1]
        assert initial == lock['anchors']['raw']['initial']
        work,rng = prior.trace_check(trace,SEED,rows,classes)
        assert work==total==plan['work'] and len(trace)==plan['steps'] and torch.equal(rng,captured['rng'])
        assert {int(s['step']) for s in captured['optimizer']['state'].values()} == {len(trace)}
        path = out/'train'/f'{arm}.pt'
        torch.save(captured,path)
        state = torch.load(path,map_location='cpu',weights_only=True)
        assert all(torch.equal(v,state['model'][k]) for k,v in model.state_dict().items())
        save(path.with_suffix('.json'),{'steps':len(trace),'work':work,'seed':SEED,'power':POWER,
            'trace':trace,'training_seconds':seconds,'wall_s':wall,'cpu_s':cpu,
            'checkpoint_sha256':sha(path),'lock_sha256':sha(out/'lock.json'),
            'available_before':available,'available_after':memory(),'device':'cpu'})
        print('trained',arm,len(trace),work,round(wall,3),flush=True)


def endpoint(arm, words, tok, lookup, metadata):
    widths = np.asarray(list(map(len,words)))
    layout = 'band' if arm in NEW else ('med' if arm=='med' else 'raw')

    def decode(ids, timings):
        tick = perf_counter()
        values = np.frombuffer(b''.join(words[i] for i in ids),dtype=np.uint8)
        if len(values)!=3072:
            raise ValueError('wrong decoded length')
        rgb = lifting.decode_layout(values,layout)
        timings['decode_s'] += perf_counter()-tick
        tick = perf_counter()
        recovery = lifting.lifted(rgb) if layout=='band' else base.domains([rgb],layout)[0]
        np.testing.assert_array_equal(recovery,values)
        if tok is not None:
            np.testing.assert_array_equal(values,decode_rows(tok,[lookup[ids]],3072,256)[0])
        metadata['independent_codec_crosscheck_s'] = perf_counter()-tick
        return rgb

    def constrained(scores,free,key,timings):
        tick = perf_counter()
        logp,groups,levels,_ = exact.prepare(scores,widths,len(free))
        extra = 3072-len(free)*int(levels[0])
        dp = exact.suffix(groups,levels-levels[0],extra)
        ids = exact.exact_sample(logp,widths-levels[0],dp,extra,key['constraint_seed'])
        timings['constraint_s'] += perf_counter()-tick
        metadata.update(negative_log_mass=float(-dp[0,extra]),dp_bytes=dp.nbytes,
                        endpoint_logits_bytes=scores.nbytes,logits_sha256=sha256(scores.tobytes()).hexdigest())
        return {'failure':None,'free_bytes':int(widths[free].sum())},ids,free,decode(ids,timings)

    def unconditioned(free,key,timings):
        return {'failure':None,'free_bytes':len(free)},free,free,decode(free,timings)

    return {'endpoint':constrained} if tok is not None else {'raw_endpoint':unconditioned}


@torch.inference_mode()
def sample(out, lock):
    for arm in ARMS:
        memory()
        tok,words,lookup,_ = tables(arm)
        anchor = lock['anchors'].get(arm)
        path = Path(anchor['path']) if anchor else out/'train'/f'{arm}.pt'
        expected_hash = (anchor or read(path.with_suffix('.json')))['checkpoint_sha256']
        assert sha(path)==expected_hash
        t = perf_counter()
        model = prior.NATIVE_ENDPOINT(len(words))
        model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True)['model'],strict=True)
        model.eval()
        load_s = perf_counter()-t
        stored = np.load(anchor['sample'],allow_pickle=False) if anchor else None
        if anchor:
            assert sha(Path(anchor['sample']))==anchor['sample_sha256']
        data,manifest = {},[]
        for i,key in enumerate(lock['roster']):
            if arm=='band-bpe':
                key = key | {'bpe_length':key['band_bpe_length']}
            else:
                key = dict(key)
            timing,metadata = {},{}
            start, cpu_start = perf_counter(),process_time()
            try:
                status,ids,free,rgb = generate(model,words,None,[key],timings=timing,**endpoint(arm,words,tok,lookup,metadata))[0]
                if status['failure'] is None:
                    assert rgb.shape==(32,32,3) and rgb.dtype==np.uint8
                    assert len(ids)==(key['bpe_length'] if tok is not None else 3072)
                    data.update({f'ids_{i:02d}':ids,f'free_{i:02d}':free,f'rgb_{i:02d}':rgb})
                    metadata.update(rgb_sha256=lifting.hash_array(rgb),slots=len(ids))
            except (ValueError,AssertionError,RuntimeError) as exc:
                status = {'failure':f'{type(exc).__name__}: {exc}','free_bytes':None}
            elapsed = perf_counter()-start
            cpu_s = process_time()-cpu_start
            if anchor and status['failure'] is None:
                archived_key = 'bpe' if arm=='raw-bpe' else 'rgb'
                np.testing.assert_array_equal(rgb,stored[f'{archived_key}_{i:02d}'])
                np.testing.assert_array_equal(ids,stored[f'ids_{i:02d}'])
                np.testing.assert_array_equal(free,stored[f'free_{i:02d}'])
                metadata['anchor_exact_replay'] = True
            manifest.append(key | status | metadata | {'timing':timing,'total_wall_s':elapsed,'total_cpu_s':cpu_s})
        if stored is not None:
            stored.close()
        file = out/'samples'/f'{arm}.npz'
        np.savez_compressed(file,**data)
        save(file.with_suffix('.json'),{'arm':arm,'seed':SEED,'steps':16,'attempted':12,
            'successes':sum(row['failure'] is None for row in manifest),'model_load_s':load_s,
            'rows':manifest,'sha256':sha(file),'checkpoint_sha256':expected_hash})
        print('sampled',arm,sum(row['failure'] is None for row in manifest),flush=True)


def score(out, lock):
    metric = base.metric
    manifests = {a:read(out/'samples'/f'{a}.json') for a in ARMS}
    valid = {a:m['successes'] for a,m in manifests.items()}
    if any(n!=12 for n in valid.values()):
        save(out/'report.json',{'decision':'invalid_panel','successes':valid,'attempts_per_arm':12,'formal_or_sealed_read':False})
        return
    asset = metric.cover.ASSET
    assert all(sha(asset/k)==v for k,v in lock['assets'].items())
    model = metric.ViTForImageClassification.from_pretrained(str(asset),local_files_only=True).eval()
    proc = metric.ViTImageProcessor.from_pretrained(str(asset),local_files_only=True)
    refs = reference()
    ref_vectors = metric.cover.features(refs,model,proc)
    labels = np.asarray(lock['labels'])
    images, vectors = {},{}
    for arm, manifest in manifests.items():
        path = out/'samples'/f'{arm}.npz'
        assert manifest['sha256']==sha(path)
        with np.load(path,allow_pickle=False) as z:
            images[arm] = np.stack([z[f'rgb_{i:02d}'] for i in range(12)])
        assert list(map(lifting.hash_array,images[arm])) == [r['rgb_sha256'] for r in manifest['rows']]
        vectors[arm] = metric.cover.features(images[arm],model,proc)
    rng = np.random.default_rng(base.CALIBRATION)
    gp = metric.frequencies(rng,np.zeros(12,dtype='uint8'),1999)
    rp = metric.frequencies(rng,labels,1999)
    exact_values, draws, leave, absolute = {},{},{},{}
    for arm in ARMS:
        probe = metric.Decomposition(vectors[arm],ref_vectors,ref_vectors)
        exact_values[arm] = probe.evaluate(unbiased=True)[0,0]
        draws[arm] = probe.evaluate(gp,rp,unbiased=True)[:,0]
        leave[arm] = metric.deletion(probe,len(refs),labels,unbiased=True)['generator'][:,0]
        absolute[arm] = base.summarize(exact_values[arm],draws[arm])
    comparisons = [('band-bpe','band-byte'),('band-bpe','raw-bpe'),('band-byte','raw'),
                   ('band-bpe','med'),('band-byte','med'),('band-bpe','raw')]
    deltas = {}
    for a,b in comparisons:
        difference = leave[a]-leave[b]
        deltas[a+'-'+b] = base.summarize(exact_values[a]-exact_values[b],draws[a]-draws[b]) | {
            'leave_one_identity':[float(min(difference)),float(max(difference))]}
    main = deltas['band-bpe-band-byte']
    med = deltas['band-bpe-med']
    decision = ('second_seed_candidate' if main['estimate']<=-.1 and main['conditional_95_basic'][1]<0
        and main['leave_one_identity'][1]<0 and med['conditional_95_basic'][0]<=0 else 'hold')
    p = bands.describe(np.stack([images[a] for a in ARMS]).astype(float)/255)
    r = bands.describe(refs.astype(float)/255)
    supplemental = {}
    for grain in ('low','high'):
        geom = bands.measures(p[grain],r[grain])
        w = bands.estimate(geom)[0]
        resamples = np.concatenate([bands.estimate(geom,gp[i],np.repeat(np.arange(len(refs)),rp[i].astype(int)))
                                    for i in range(len(gp))])
        supplemental[grain] = {'absolute':dict(zip(ARMS,map(float,w),strict=True)),
            'contrasts':{a+'-'+b:base.summarize(w[ARMS.index(a)]-w[ARMS.index(b)],
                resamples[:,ARMS.index(a)]-resamples[:,ARMS.index(b)]) for a,b in comparisons}}
    np.savez_compressed(out/'features.npz',reference=ref_vectors,labels=labels,draw_gen=gp,draw_ref=rp,**vectors)
    save(out/'report.json',{'decision':decision,'scores':absolute,'contrasts':deltas,'bands':supplemental,
        'successes':valid,'attempts_per_arm':12,'features_sha256':sha(out/'features.npz'),
        'lock_sha256':sha(out/'lock.json'),'formal_or_sealed_read':False})
    print('decision',decision,main,flush=True)


if __name__=='__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('train','sample','score'))
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if args.phase=='train':
        prepare(args.out)
    lock = read(args.out/'lock.json')
    assert not lock['formal_or_sealed_read'] and all(sha(Path(p))==h for p,h in lock['sources'].items())
    {'train':train,'sample':sample,'score':score}[args.phase](args.out,lock)
