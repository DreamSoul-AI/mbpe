"""Compare a fixed step-12 BPE-to-byte bridge with the matched byte-only bridge."""

from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import psutil
import torch

import cifar10_fm_bpe_midpath as mid
from rust_bpe_bytes import decode_rows, pack_text


ROOT = Path('tmp/2026-12-10-cifar-bpe-byte-bridge')
POWER, CUT, SIZE = 38, 12, 3072
STEPS = mid.STEPS
SEEDS, PANELS = mid.SEEDS, mid.PANELS
READ, SAVE, SHA = mid.READ, mid.SAVE, mid.SHA
PAIR, BANDS = mid.PAIR, mid.bands
MED, END, SAMPLER = PAIR.med, PAIR.exact, mid.shards
BYTE_WORDS = PAIR.base.BYTE_WORDS
ARMS = ('bpe', 'raw')
PROPOSAL, NOISE, TAIL = (5_000_000_000, 6_000_000_000, 7_000_000_000)


class NativeCapture:
    """Read the step-12 boundary from the original generator without drawing RNG."""

    def __init__(self, model):
        self.model = model
        self.ticks = []
        self.generator = None
        self.boundary = {}
        self.started = perf_counter()

    def __getattr__(self, name):
        return getattr(torch, name)

    def randint(self, *args, generator, **kwargs):
        assert self.generator is None
        self.generator = generator
        return torch.randint(*args, generator=generator, **kwargs)

    def __call__(self, state, time, active):
        i = len(self.ticks)
        assert len(state)==1 and active.all() and time.item()==i/STEPS
        now = perf_counter()
        self.ticks.append(now)
        if i == CUT:
            self.boundary['ids'] = state[0].numpy().copy()
            self.boundary['rng'] = self.generator.get_state().numpy().copy()
        return self.model(state,time,active)


def locked_models():
    src, codec, assets = mid.dimensions()
    models, bindings, inputs = {}, {}, {}
    for seed in SEEDS:
        raw = src['known'][f'{POWER}-{seed}-raw']
        for arm in ARMS:
            path = Path(raw['path']) if arm=='raw' else mid.prior.PRIOR/'train'/f'{POWER}-{seed}-bpe.pt'
            if arm=='raw':
                assert SHA(path)==raw['checkpoint_sha256']
            else:
                meta = READ(path.with_suffix('.json'))
                assert SHA(path)==meta['checkpoint_sha256']
                assert meta['fit_lock_sha256']==SHA(mid.prior.PRIOR/'inputs-lock.json')
            state = torch.load(path,map_location='cpu',weights_only=True)
            classes = 1280 if arm=='bpe' else 256
            assert state['seed']==seed and state['device']=='cpu' and abs(state['total']-2**POWER)<.05*2**POWER
            assert len(state['trace'])==(243 if arm=='bpe' else 847)
            model = PAIR.NATIVE_ENDPOINT(classes).eval()
            model.load_state_dict(state['model'],strict=True)
            initial = state['initial']
            assert initial==raw['initial']
            models[seed,arm] = model
            bindings[f'{seed}-{arm}'] = {'path':str(path),'sha256':SHA(path),'train_flop':state['total'],'initial':initial}
            for panel,keys in src['panels'].items():
                name, digest, parent = BANDS.archive_paths(src,panel,POWER,seed,arm)
                manifest = READ(name.with_suffix('.json'))
                actual = SHA(name)
                assert actual in manifest.values()
                assert digest is None or actual==digest
                assert parent is None or parent==manifest['checkpoint_sha256']==SHA(path)
                assert manifest['attempted']==len(keys)==12 and manifest['steps']==16
                for row,key in zip(manifest['rows'],keys,strict=True):
                    where = key if arm=='bpe' else ('identity','flow_seed')
                    assert row['failure'] is None and all(row[k]==key[k] for k in where)
                inputs[f'{panel}-{seed}-{arm}'] = {'path':str(name),'sha256':actual,
                                                  'receipt_sha256':SHA(name.with_suffix('.json'))}
    return src, codec, assets, models, bindings, inputs


def raw_roundtrip(raw):
    values = np.asarray(raw)
    if values.shape!=(SIZE,) or ((values<0)|(values>255)).any():
        raise ValueError('incorrect RGB8 length or range')
    rgb = MED.offset_inverse(values.astype(np.uint8),32,32)
    assert rgb.shape==(32,32,3) and rgb.dtype==np.uint8
    np.testing.assert_array_equal(MED.scan(rgb),values)
    return rgb


def bpe_decode(codec, ids):
    tokenizer,words,order,_ = codec
    raw = decode_rows(tokenizer,[order[ids]],SIZE,256)[0]
    rgb = raw_roundtrip(raw)
    return rgb, raw, lambda: np.testing.assert_array_equal(
        SAMPLER.pilot.pixel_rows(words,ids),raw)


def normalized_roi(logits, words, seed, *, exact_length):
    if exact_length:
        widths = np.array(list(map(len,words)))
        lp,g,spans,_ = END.prepare(logits,widths,len(logits))
        extra = SIZE-len(logits)*int(spans[0])
        dp = END.suffix(g,spans-spans[0],extra)
        return END.exact_sample(lp,widths-spans[0],dp,extra,seed),float(-dp[0,extra])
    assert logits.shape==(SIZE,256) and np.isfinite(logits).all()
    z = logits.astype(np.float64)
    cdf = np.exp(z-z.max(1,keepdims=True)).cumsum(1)
    u = np.random.default_rng(seed).random(SIZE)
    boundary = u*cdf[:,-1]
    dst = (cdf<=boundary[:,None]).sum(1)
    assert dst.max()<256
    return dst, 0.


def noise_parts(clean, seed):
    clean = torch.from_numpy(np.asarray(clean,dtype=np.int64))[None,:]
    time = torch.tensor([CUT/STEPS])
    rng = torch.Generator().manual_seed(seed)
    start = perf_counter()
    active = SAMPLER.pilot.transition(clean,time,256,rng)[0].numpy()
    elapsed = perf_counter()-start
    reference = torch.Generator().manual_seed(seed)
    uniform = torch.randint(256,(1,SIZE),generator=reference)[0].numpy()
    keep = (torch.rand((1,SIZE),generator=reference)<CUT/STEPS)[0].numpy()
    np.testing.assert_array_equal(active,np.where(keep,clean[0].numpy(),uniform))
    assert torch.equal(rng.get_state(),reference.get_state())
    return active, uniform, keep, rng.get_state().numpy(), elapsed


def test_bridge():
    y,x = np.mgrid[:32,:32]
    rgb = np.stack(((31+5*x)%256,(93+3*y)%256,(172+2*x+4*y)%256),axis=-1).astype(np.uint8)
    raw = rgb.reshape(16,2,16,2,3).transpose(0,2,1,3,4).reshape(-1)
    np.testing.assert_array_equal(MED.scan(rgb),raw)
    np.testing.assert_array_equal(raw_roundtrip(raw),rgb)
    assert (raw_roundtrip(raw.reshape(-1,3)[:,::-1].reshape(-1))!=rgb).any()
    for values in (raw[:-1],np.r_[raw,0]):
        try:
            raw_roundtrip(values)
        except ValueError:
            pass
        else:
            raise AssertionError('bad byte lengths accepted')
    first = noise_parts(raw,20261210)
    again = noise_parts(raw,20261210)
    wrong = noise_parts(raw,20261211)
    check_equal_noise(first,again)
    try:
        check_equal_noise(first,wrong)
    except AssertionError:
        pass
    else:
        raise AssertionError('non-paired RNG unexpectedly accepted')
    return {'rgb8_scan_positive':True,'wrong_lengths_and_seed_rejected':True,'keep_fraction':float(first[2].mean())}


def check_equal_noise(a,b):
    for x,y in zip(a[1:4],b[1:4],strict=True):
        np.testing.assert_array_equal(x,y)


def forward_work(model, width):
    return sum(PAIR.flow.cost(model,width).values())//3


def run_native(model, codec, key, arm):
    observer = NativeCapture(model)
    use_bpe = arm=='bpe'
    words = codec[1] if use_bpe else BYTE_WORDS
    timer, final = {}, {}

    def endpoint(logits, free, ident, timings):
        began = perf_counter()
        ids, nll = normalized_roi(logits,words,ident['constraint_seed'],exact_length=True)
        timings['constraint_s'] = perf_counter()-began
        began = perf_counter()
        rgb, _, validate = bpe_decode(codec,ids)
        timings['decode_s'] = perf_counter()-began
        final.update(endpoint_score_sha256=sha256(logits.tobytes()).hexdigest(),negative_log_mass=nll)
        validate()
        return {'failure':None,'free_bytes':sum(len(words[i]) for i in free)},ids,free,rgb

    with patch.object(SAMPLER,'torch',observer):
        status, ids, free, image = SAMPLER.generate(observer,words,None,[key],timings=timer,
                                                      endpoint=endpoint if use_bpe else None)[0]
    assert len(observer.ticks)==STEPS and status['failure'] is None
    boundary = observer.boundary
    np.testing.assert_array_equal(raw_roundtrip(MED.scan(image)),image)
    before = observer.ticks[CUT]-observer.started
    timer.update(first_twelve_s=before,last_four_s=timer['flow_s']-before)
    width = len(boundary['ids'])
    assert width==(key['bpe_length'] if use_bpe else SIZE)
    accounting = {'prefix_flop':CUT*forward_work(model,width),'tail_flop':(STEPS-CUT)*forward_work(model,width),
                  'serial_primary_s':sum(timer[n] for n in ('flow_s','constraint_s','decode_s'))}
    return {'mid_ids':boundary['ids'],'mid_rng':boundary['rng'],'ids':ids,'free':free,'rgb':image}, status|final|{
        'timing':timer,'model_work':accounting,'mid_width':width,'mid_expanded_bytes':sum(len(words[k]) for k in boundary['ids'])}


def native_match(payload, receipt, data, row, i, arm):
    image_key = f'bpe_{i:02}' if arm=='bpe' else (f'rgb_{i:02}' if f'rgb_{i:02}' in data else f'raw_{i:02}')
    for name, key in (('ids',f'ids_{i:02}'),('free',f'free_{i:02}'),('rgb',image_key)):
        np.testing.assert_array_equal(payload[name],data[key])
    assert receipt['free_bytes']==row['free_bytes']
    if arm=='bpe':
        assert receipt['endpoint_score_sha256']==row['score_sha256'] and receipt['negative_log_mass']==row['negative_log_mass']
        payload['reach_rgb'] = data[f'reach_rgb_{i:02}']


def pack_cell(path, rows, arrays):
    np.savez_compressed(path,**arrays)
    valid = sum(r['failure'] is None for r in rows)
    SAVE(path.with_suffix('.json'),{'rows':rows,'valid':valid,'attempted':len(rows),'sha256':SHA(path)})
    print(path.stem,valid,'/',len(rows),flush=True)
    return valid==len(rows)


def native_cell(out, panel, seed, arm, keys, model, codec, frozen):
    path = out/f'{panel}-{seed}-{arm}.npz'
    source = Path(frozen['path'])
    assert SHA(source)==frozen['sha256'] and SHA(source.with_suffix('.json'))==frozen['receipt_sha256']
    old = READ(source.with_suffix('.json'))
    rows, payload = [], {}
    with np.load(source,allow_pickle=False) as data:
        for i,key in enumerate(keys):
            try:
                arrays, row = run_native(model,codec,key,arm)
                native_match(arrays,row,data,old['rows'][i],i,arm)
                row['native_exact_replay'] = True
                payload.update({f'{k}_{i:02}':v for k,v in arrays.items()})
            except (ValueError,AssertionError) as err:
                row = {'failure':type(err).__name__+': '+str(err)}
            rows.append(key|row)
    return pack_cell(path,rows,payload)


def read_cell(path):
    meta = READ(path.with_suffix('.json'))
    assert SHA(path)==meta['sha256'] and meta['attempted']==len(meta['rows'])==12
    with np.load(path,allow_pickle=False) as data:
        return dict(data), meta


def canonical_size(raw, codec):
    tok = codec[0]
    encoded = tok.encode(pack_text(np.asarray(raw)[None],256)[0],add_special_tokens=False).ids
    np.testing.assert_array_equal(decode_rows(tok,[encoded],SIZE,256)[0],raw)
    return len(encoded)


def state_facts(raw, codec):
    rgb = raw_roundtrip(raw)
    planes = rgb.reshape(-1,3)
    return {'channel_mean':(planes.mean(0)/255).tolist(),'channel_std':(planes.std(0)/255).tolist(),
            'bpe_canonical_words':canonical_size(raw,codec)},np.stack([np.bincount(p,minlength=256) for p in planes.T])/1024.


def acceptance(raw, noise, base, codec):
    noisy, uniform, keep, _, _ = noise
    clean_facts,_ = state_facts(raw,codec)
    observed,h = state_facts(noisy,codec)
    anchor,k = state_facts(base,codec)
    differences = {name:np.subtract(observed[name],anchor[name]).tolist() for name in ('channel_mean','channel_std')}
    tv = (np.abs(h-k).sum(1)/2).tolist()
    words = observed['bpe_canonical_words']-anchor['bpe_canonical_words']
    gates = {'true_corruption':abs(float(keep.mean())-.75)<=.04,
             'color':all(max(map(abs,d))<=.1 for d in differences.values()) and max(tv)<=.35,
             'canonical_width':abs(words)<=368}
    collisions = int(((np.asarray(raw)==uniform)&~keep).sum())
    return {'gates':gates,'clean_proxy':clean_facts,'noisy_proxy':observed,'native_raw_at_cut':anchor,
            'normalized_differences':differences,'channel_tv':tv,'canonical_word_difference':words,
            'forced_retention':float(keep.mean()),'replacement_attempts':int((~keep).sum()),
            'replacement_collisions':collisions,'effective_retention':float((noisy==raw).mean())}


@torch.inference_mode()
def tail(model, raw, seed):
    rng = torch.Generator().manual_seed(seed)
    x = torch.from_numpy(raw.copy()).reshape(1,SIZE).long()
    live = torch.ones_like(x,dtype=torch.bool)
    masks = []
    start = perf_counter()
    for i in range(CUT,STEPS):
        time = torch.tensor([i/STEPS])
        logits = model(x,time,live).transpose(1,2)
        select = torch.rand(SIZE,generator=rng)<1/(STEPS-i)
        selected = logits[0][select]
        assert torch.isfinite(selected).all()
        if len(selected):
            x[0][select] = torch.multinomial(selected.softmax(1),1,generator=rng).ravel()
        masks.append(select.numpy())
    elapsed = perf_counter()-start
    assert masks[-1].all()
    return x[0].numpy(),np.stack(masks),rng.get_state().numpy(),elapsed


@torch.inference_mode()
def bridge_one(model, late, codec, source, native_raw, key, arm):
    use_bpe = arm=='bpe'
    words = codec[1] if use_bpe else BYTE_WORDS
    x = torch.from_numpy(source.copy())[None,:]
    live = torch.ones_like(x,dtype=torch.bool)
    timer = {}
    start = perf_counter()
    logits = model(x,torch.tensor([CUT/STEPS]),live)[0].T.numpy()
    timer['proxy_forward_s'] = perf_counter()-start
    start = perf_counter()
    ids, nll = normalized_roi(logits,words,key['flow_seed']+PROPOSAL,exact_length=use_bpe)
    timer['proxy_condition_or_draw_s'] = perf_counter()-start
    start = perf_counter()
    if use_bpe:
        proxy, bytes_, validation = bpe_decode(codec,ids)
    else:
        proxy = raw_roundtrip(ids)
        bytes_ = MED.scan(proxy)
        validation = lambda: np.testing.assert_array_equal(bytes_,ids)
    # The actual raw model input is re-scanned from the RGB8 projector output.
    transferred = MED.scan(proxy)
    timer['bridge_decode_rescan_s'] = perf_counter()-start
    validation()
    np.testing.assert_array_equal(transferred,bytes_)
    corrupt = noise_parts(transferred,key['flow_seed']+NOISE)
    timer['renoise_s'] = corrupt[-1]
    diagnostics = acceptance(transferred,corrupt,native_raw,codec)
    facts = {'failure':None,'source_width_slots':len(source),'source_expanded_bytes':sum(len(words[k]) for k in source),
             'proposal_slots':len(ids),'proposal_bytes':len(transferred),'bridge_negative_log_mass':nll,
             'proposal_logits_sha256':sha256(logits.tobytes()).hexdigest(),'bridge_checks':diagnostics}
    payload = {'proxy_ids':ids,'proxy_rgb':proxy,'noisy_raw':corrupt[0],'noise_bytes':corrupt[1],
               'noise_keep':corrupt[2],'noise_rng':corrupt[3]}
    if not all(diagnostics['gates'].values()):
        facts['failure'] = 'bridge-coarse-mismatch'
        return facts|{'timing':timer},payload
    final, tail_masks, rng, timer['tail_s'] = tail(late,corrupt[0],key['flow_seed']+TAIL)
    start = perf_counter()
    rgb = raw_roundtrip(final)
    timer['final_decode_s'] = perf_counter()-start
    work = {'prefix_flop':CUT*forward_work(model,len(source)),'projection_flop':forward_work(model,len(source)),
            'tail_flop':(STEPS-CUT)*forward_work(late,SIZE)}
    return facts|{'timing':timer,'model_work':work,'rgb_sha256':MED.hash_array(rgb)}, payload|{
        'rgb':rgb,'final_ids':final,'tail_masks':tail_masks,'tail_rng':rng}


def bridge_panel(out, panel, seed, keys, models, codec):
    anchors = {a:read_cell(out/f'{panel}-{seed}-{a}.npz') for a in ARMS}
    assert all(b['valid']==12 for _,b in anchors.values())
    rows, bundles = {a:[] for a in ARMS}, {a:{} for a in ARMS}
    for i,key in enumerate(keys):
        shared = f'mid_ids_{i:02}'
        raw = anchors['raw'][0][shared]
        pair = {}
        for arm,(cells,details) in anchors.items():
            old = details['rows'][i]
            assert all(old[k]==v for k,v in key.items())
            try:
                meta, data = bridge_one(models[seed,arm],models[seed,'raw'],codec,cells[shared],raw,key,arm)
                meta['timing']['first_twelve_s'] = old['timing']['first_twelve_s']
                if meta['failure'] is None:
                    meta['timing']['serial_primary_s'] = sum(meta['timing'].values())
            except (ValueError,AssertionError) as error:
                meta, data = {'failure':type(error).__name__+': '+str(error)}, {}
            pair[arm] = meta,data
        left,right = (pair[a][1] for a in ARMS)
        for name in ('noise_bytes','noise_keep','noise_rng','tail_masks','tail_rng'):
            if name in left and name in right and not np.array_equal(left[name],right[name]):
                for item,_ in pair.values():
                    item['failure'] = 'cross-arm-randomness-mismatch-'+name
        for arm,(meta,data) in pair.items():
            if meta['failure'] is None:
                assert all(name in data for name in ('noise_bytes','noise_keep','noise_rng','tail_masks','tail_rng'))
            rows[arm].append(key|meta)
            bundles[arm].update({f'{k}_{i:02}':v for k,v in data.items()})
    return all([pack_cell(out/f'{panel}-{seed}-{a}_bridge.npz',rows[a],bundles[a]) for a in ARMS])


def verify_prior(src, codec):
    original = PAIR.LOW/'inputs.npz'
    with np.load(original,allow_pickle=False) as data:
        fit,reference = data['raw_fit'],data['reference']
    np.testing.assert_array_equal([MED.hash_array(raw_roundtrip(x)) for x in fit],src['fit'])
    np.testing.assert_array_equal([MED.hash_array(x) for x in reference],src['ref'])
    widths = [canonical_size(x,codec) for x in fit]
    slot = [y['bpe_length'] for x in src['panels'].values() for y in x]
    assert set(slot)<=set(widths)
    seen = []
    for i in (23,20,68,43):
        noisy,_,keep,_,_ = noise_parts(fit[i],202612100+i)
        clean,_ = state_facts(fit[i],codec)
        state,_ = state_facts(noisy,codec)
        seen.append({'fit_index':i,'clean_rgb8_sha256':src['fit'][i],'keep_fraction':float(keep.mean()),
                     'clean':clean,'noised':state})
    return {'fit_slots':widths,'fixed_identity_slots':slot,'fit_domain_noise_witness':seen}


def generate(out):
    key,codec,assets,models,binding,archives = locked_models()
    out.mkdir(exist_ok=False)
    facts = test_bridge() | verify_prior(key,codec)
    SAVE(out/'lock.json', {'cut':CUT,'power':POWER,'source_lock_sha256':SHA(mid.SOURCE/'lock.json'),
         'protocol_sha256':SHA(ROOT/'protocol.md'),'code_sha256':SHA(Path(__file__)), 'assets':assets,
         'data_authority_sha256':SHA(PAIR.LOW/'protocol.json'),'vocabulary_sha256':SHA(PAIR.WORDS),
         'native_sampler_sha256':SHA(Path(SAMPLER.__file__)), 'panels':key['panels'],'fit':key['fit'],'ref':key['ref'],
         'checkpoints':binding,'source_archives':archives,'facts':facts,'formal_or_sealed_read':False,'training_updates':0})
    passed = [native_cell(out,p,s,a,key['panels'][p],models[s,a],codec,archives[f'{p}-{s}-{a}'])
              for p in PANELS for s in SEEDS for a in ARMS]
    assert all(passed),'Prior native replay mismatch, stop before bridge'
    passed = [bridge_panel(out,p,s,key['panels'][p],models,codec) for p in PANELS for s in SEEDS]
    SAVE(out/'bridge-gate.json',{'fully_paired_cells':passed,'entire_primary_panel_valid':all(passed),
                                  'lock_sha256':SHA(out/'lock.json')})


CHANNELS = ('rgb','low')
METHODS = ('early_bpe_through_bridge','byte_bridge_change','bpe_bridge_change','native_gap','archived_reach_minus_exact')
COEFFICIENTS = ((('bpe_bridge',1),('raw_bridge',-1)), (('raw_bridge',1),('raw',-1)),
                (('bpe_bridge',1),('bpe',-1)), (('bpe',1),('raw',-1)), (('reach',1),('bpe',-1)))


def aggregate(panel, identities, out, ref, labels, model, proc):
    extract = BANDS.METRIC.cover.features
    g,r = BANDS.weight_arrays(labels,panel)
    fixed = {v:extract(x,model,proc) for v,x in BANDS.split(ref).items() if v in CHANNELS}
    score, saved, costs = {k:{} for k in CHANNELS},{},{}
    for seed in SEEDS:
        for name in ('raw','bpe','raw_bridge','bpe_bridge'):
            path = out/f'{panel}-{seed}-{name}.npz'
            data, details = read_cell(path)
            rows = details['rows']
            assert details['valid']==12
            assert all(all(row[k]==v for k,v in key.items()) for row,key in zip(rows,identities,strict=True))
            timing = rows[0]['timing']
            work = rows[0]['model_work']
            costs[f'{seed}-{name}'] = {'times':{k:float(np.mean([row['timing'][k] for row in rows])) for k in timing},
                'flop':{k:float(np.mean([row['model_work'][k] for row in rows])) for k in work if k!='serial_primary_s'}}
            if not name.endswith('_bridge'):
                costs[f'{seed}-{name}']['times']['serial_primary_s'] = float(np.mean([r['model_work']['serial_primary_s'] for r in rows]))
            views = {name:'rgb'} | ({'reach':'reach_rgb'} if name=='bpe' else {})
            for cell,key in views.items():
                images = np.stack([data[f'{key}_{i:02}'] for i in range(12)])
                scores = BANDS.split(images)
                for view in CHANNELS:
                    feats = extract(scores[view],model,proc)
                    score[view][f'{seed}-{cell}'] = BANDS.score(feats,fixed[view],g,r)
                    saved[f'{view}__{seed}-{cell}'] = feats
    for channel in CHANNELS:
        for seed in SEEDS:
            row = score[channel]
            early = row[f'{seed}-bpe_bridge']-row[f'{seed}-raw_bridge']
            byte = row[f'{seed}-raw_bridge']-row[f'{seed}-raw']
            swap = row[f'{seed}-bpe_bridge']-row[f'{seed}-bpe']
            np.testing.assert_allclose(early+byte-swap,row[f'{seed}-bpe']-row[f'{seed}-raw'],atol=1e-12,rtol=0)
    archive = out/f'{panel}-features.npz'
    np.savez_compressed(archive,g=g,r=r,labels=labels,**{f'{k}__reference':v for k,v in fixed.items()},**saved)
    definitions = {label:[{f'{s}-{a}':w for a,w in terms} for s in SEEDS]
                   for label,terms in zip(METHODS,COEFFICIENTS,strict=True)}
    return {'contrasts':{v:{k:BANDS.contrast(terms,e) for k,e in definitions.items()} for v,terms in score.items()},
            'points':{view:{label:float(a[0]) for label,a in row.items()} for view,row in score.items()},
            'costs':costs,'feature_sha256':SHA(archive),'definitions':definitions}


def score(out):
    lock = READ(out/'lock.json')
    gate = READ(out/'bridge-gate.json')
    assert SHA(out/'lock.json')==gate['lock_sha256'] and not lock['formal_or_sealed_read']
    assert SHA(ROOT/'protocol.md')==lock['protocol_sha256'] and SHA(Path(__file__))==lock['code_sha256']
    details = {f'{p}-{s}-{a}':READ(out/f'{p}-{s}-{a}_bridge.json') for p in PANELS for s in SEEDS for a in ARMS}
    errors = [{k: [z['identity'],z['failure']] for k in (cell,)} for cell,v in details.items() for z in v['rows'] if z['failure']]
    recovered = [z['bridge_checks'] for v in details.values() for z in v['rows'] if 'bridge_checks' in z]
    checks = {'min_keep':min(d['forced_retention'] for d in recovered),'max_keep':max(d['forced_retention'] for d in recovered),
              'max_tv':max(max(d['channel_tv']) for d in recovered),
              'max_width_difference':max(abs(d['canonical_word_difference']) for d in recovered),
              'max_color_abs':max(max(map(abs,v)) for d in recovered for v in d['normalized_differences'].values()),
              'collisions':sum(d['replacement_collisions'] for d in recovered),
              'replacement_attempts':sum(d['replacement_attempts'] for d in recovered)}
    if errors:
        SAVE(out/'report.json',{'bridge_gate':gate,'failures':errors,'checks':checks,'formal_or_sealed_read':False})
        print('Stopped before main scoring due to unmatched rows',len(errors),flush=True)
        return
    assert all(SHA(BANDS.METRIC.cover.ASSET/k)==h for k,h in lock['assets'].items())
    model = BANDS.METRIC.ViTForImageClassification.from_pretrained(str(BANDS.METRIC.cover.ASSET),local_files_only=True).eval()
    proc = BANDS.METRIC.ViTImageProcessor.from_pretrained(str(BANDS.METRIC.cover.ASSET),local_files_only=True)
    authority = READ(PAIR.LOW/'protocol.json')
    assert SHA(PAIR.LOW/'protocol.json')==lock['data_authority_sha256']
    with np.load(PAIR.LOW/'inputs.npz',allow_pickle=False) as data:
        reference = data['reference']
    assert list(map(MED.hash_array,reference))==lock['ref']
    labels = np.array(authority['labels'])
    panels = {p:aggregate(p,lock['panels'][p],out,reference,labels,model,proc) for p in PANELS}
    verdict = {v:{k:BANDS.direction(*(panels[p]['contrasts'][v][k] for p in PANELS)) for k in METHODS} for v in CHANNELS}
    SAVE(out/'report.json',{'panels':panels,'decisions':verdict,'formal_or_sealed_read':False,
                           'lock_sha256':SHA(out/'lock.json'),'bridge_gate':gate,'checks':checks,'failures':errors})
    print('Completed paired RGB8 and low-band scoring',verdict,flush=True)


if __name__=='__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('generate','score'))
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    assert psutil.virtual_memory().available>=4*2**30
    {'generate':generate,'score':score}[args.phase](args.out)
