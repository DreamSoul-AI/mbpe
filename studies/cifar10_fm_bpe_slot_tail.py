"""Separate integer support, model tail mass and fixed-identity pixel diagnostics."""

from argparse import ArgumentParser
from hashlib import sha256
from itertools import product
from pathlib import Path

import numpy as np
import psutil
import torch

import cifar10_fm_bpe_byte_bridge as bridge
import cifar10_fm_backbone_width as width_source
from rust_bpe_bytes import decode_rows


ROOT = Path('tmp/2026-12-10-cifar-bpe-slot-tail')
OLD = bridge.ROOT/'run-r01'
SIZE, CUT = bridge.SIZE, bridge.CUT
PANELS, SEEDS = bridge.PANELS, bridge.SEEDS
READ, SAVE, SHA = bridge.READ, bridge.SAVE, bridge.SHA
DRAWS, SEED_STRIDE = 4, 100_000


def reachable(widths, slots, target):
    """Truncated bitset over offsets from the smallest attainable width."""
    low, high = int(widths[0])*slots, int(widths[-1])*slots
    if not low<=target<=high:
        return False
    extra = target-low
    offsets = [int(w-widths[0]) for w in widths if w-widths[0]<=extra]
    bits, mask = 1, (1<<(extra+1))-1
    for _ in range(slots):
        nxt=0
        for n in offsets:
            nxt |= bits<<n
        bits = nxt&mask
    return bool(bits&(1<<extra))


def log_tails(grouped, widths, target):
    """Forward log DP for L<target, L=target and L>target without subtraction."""
    minimum = int(widths[0])
    extra = target-len(grouped)*minimum
    if extra < 0:
        return np.array([-np.inf,-np.inf,0.])
    offsets = [int(w-minimum) for w in widths]
    dp = np.full(extra+1,-np.inf)
    dp[0], above = 0.,-np.inf
    for row in grouped:
        following = np.full_like(dp,-np.inf)
        spill = []
        for jump, lp in zip(offsets,row,strict=True):
            if lp == -np.inf:
                continue
            if jump:
                spill.append(lp + np.logaddexp.reduce(dp[-jump:]))
            if jump <= extra:
                destination = following[jump:]
                np.logaddexp(destination,dp[:extra+1-jump]+lp,out=destination)
        above = np.logaddexp(above,np.logaddexp.reduce(spill))
        dp = following
    result = np.array([np.logaddexp.reduce(dp[:-1]),dp[-1],above])
    np.testing.assert_allclose(np.logaddexp.reduce(result),0.,atol=1e-9,rtol=0)
    return result


def tests(widths):
    assert 1 in widths and 2 in widths
    impossible_small = (SIZE+int(widths[-1])-1)//int(widths[-1])-1
    assert not reachable(widths,impossible_small,SIZE)
    assert not reachable(widths,SIZE+1,SIZE)
    assert reachable(widths,SIZE,SIZE)
    odd = np.array([1,3])
    assert 3<=8<=9 and not reachable(odd,3,8)
    chosen = np.array([1,3,4])
    probs = np.array([[.2,.5,.3],[.1,.2,.7],[.75,.15,.1]])
    masses=np.zeros(15)
    for path in product(range(3),repeat=3):
        at = int(chosen[list(path)].sum())
        masses[at] += np.prod(probs[np.arange(3),path])
    errors=[]
    for target in range(2,14):
        exact = [masses[:target].sum(),masses[target],masses[target+1:].sum()]
        dp=np.exp(log_tails(np.log(probs),chosen,target))
        np.testing.assert_allclose(dp,exact,atol=1e-14,rtol=0)
        assert reachable(chosen,3,target)==bool(exact[1])
        errors.append(float(np.abs(dp-exact).max()))
    rare=np.tile(np.log([.01,.99]),(SIZE,1))
    value=log_tails(rare,np.array([1,2]),SIZE)
    np.testing.assert_allclose(value[1],SIZE*np.log(.01),atol=1e-9,rtol=0)
    return {'real_width_support':widths.tolist(),'below_minimum_slot_count':impossible_small,
            'over_target_slot_count':SIZE+1,'interior_hole_case':[1,3,8],
            'maximum_enumeration_probability_error':max(errors),'reachable_rare_logmass':float(value[1])}


def archive():
    old = READ(OLD/'lock.json')
    report = READ(OLD/'report.json')
    assert old['cut']==12 and old['power']==38 and not old['formal_or_sealed_read']
    assert old['training_updates']==0 and report['bridge_gate']['lock_sha256']==SHA(OLD/'lock.json')
    assert not report['bridge_gate']['entire_primary_panel_valid'] and len(report['failures'])==6
    assert SHA(Path(bridge.__file__))==old['code_sha256'] and SHA(bridge.PAIR.WORDS)==old['vocabulary_sha256']
    assert SHA(bridge.mid.SOURCE/'lock.json')==old['source_lock_sha256']
    assert len(old['fit'])==80 and len(set(old['fit']))==80
    source = width_source.prior.PREVIOUS
    manifest = READ(source/'protocol.json')
    earlier = READ(source.parent/'audit/main-readback.json')
    assert not manifest['formal_data_read'] and manifest['fit_identities']==old['fit']
    assert SHA(width_source.LEDGER)==earlier['sha256']['run/position-ledger.npz']
    with np.load(width_source.LEDGER,allow_pickle=False) as data:
        fit = data['fit_bpe_lengths']
    np.testing.assert_array_equal(fit,old['facts']['fit_slots'])
    codec = bridge.MED.baseline.table(bridge.PAIR.WORDS)
    words = codec[1]
    assert len(words)==1280
    weights = {}
    for seed in SEEDS:
        frozen = old['checkpoints'][f'{seed}-bpe']
        p = Path(frozen['path'])
        assert SHA(p)==frozen['sha256']
        state = torch.load(p,map_location='cpu',weights_only=True)
        assert state['seed']==seed and state['device']=='cpu' and len(state['trace'])==243
        net = bridge.PAIR.NATIVE_ENDPOINT(1280).eval()
        net.load_state_dict(state['model'],strict=True)
        weights[seed]=net
    return old, fit, codec, weights


@torch.inference_mode()
def retrieve(model, state, asserted_sha):
    """One forward from the saved state, never replay the path that produced it."""
    x = torch.from_numpy(state.copy())[None,:]
    value = model(x,torch.tensor([CUT/bridge.STEPS]),torch.ones_like(x,dtype=torch.bool))[0].T.numpy()
    digest = sha256(value.tobytes()).hexdigest()
    assert digest==asserted_sha, (digest,asserted_sha)
    assert np.isfinite(value).all()
    return value


def expand(ids, words):
    return np.frombuffer(b''.join(words[int(i)] for i in ids),dtype=np.uint8)


def pixel_facts(rgb, codec, raw_anchor):
    stream = bridge.MED.scan(rgb)
    pixels = rgb.reshape(-1,3)
    anchor = raw_anchor.reshape(-1,3)
    hist = np.stack([np.bincount(v,minlength=256) for v in pixels.T])
    other = np.stack([np.bincount(v,minlength=256) for v in anchor.T])
    return {'canonical_words':bridge.canonical_size(stream,codec),'channel_histogram':hist,
            'channel_tv':(np.abs(hist-other).sum(axis=1)/2048).tolist(),
            'channel_abs_mean_diff':(np.abs(pixels.mean(0)-anchor.mean(0))/255).tolist(),
            'channel_abs_std_diff':(np.abs(pixels.std(0)-anchor.std(0))/255).tolist()}


def rgb_bpe(ids, words, codec):
    scan = expand(ids,words)
    if len(scan)!=SIZE:
        raise ValueError('Only a true full 3072 byte stream can be labelled RGB8')
    direct = decode_rows(codec[0],[codec[2][ids]],SIZE,256)[0]
    np.testing.assert_array_equal(scan,direct)
    return bridge.raw_roundtrip(scan),scan


def sample_free(logp, u):
    result=np.empty(len(u),dtype=np.int64)
    for i in range(0,len(u),32):
        part=logp[i:i+32]
        cdf=np.exp(part-part.max(1,keepdims=True)).cumsum(1)
        indices=(cdf<=u[i:i+32,None]*cdf[:,-1:]).sum(1)
        result[i:i+len(indices)]=indices
    assert result.min()>=0 and result.max()<logp.shape[1]
    return result


def trace_draws(lp, grouped, spans, vocab_width, codec, base, old_ids, fixed_rgb, old_noisy, seed, target):
    words = codec[1]
    target_extra = target-len(lp)*int(spans[0])
    dp = bridge.END.suffix(grouped,spans-spans[0],target_extra)
    logmass = float(dp[0,target_extra])
    cases, payload = [], {}
    native_raw, raw_proxy, byte_bridge_noisy, uniform, keep = base
    original = bridge.raw_roundtrip(native_raw)
    anchor_words = bridge.canonical_size(native_raw,codec)
    for j in range(DRAWS):
        one_seed = seed + SEED_STRIDE*j
        ids = bridge.END.exact_sample(lp,vocab_width-spans[0],dp,target_extra,one_seed)
        rgb, raw = rgb_bpe(ids,words,codec)
        noisy = np.where(keep,raw,uniform).astype(np.uint8)
        if j==0:
            np.testing.assert_array_equal(ids,old_ids)
            np.testing.assert_array_equal(rgb,fixed_rgb)
            np.testing.assert_array_equal(noisy,old_noisy)
        # The same preserved byte mask and uniform draws supply P_t for every diagnostic.
        post = bridge.raw_roundtrip(noisy)
        first = pixel_facts(rgb,codec,raw_proxy)
        after = pixel_facts(post,codec,original)
        twin = pixel_facts(post,codec,byte_bridge_noisy)
        width_diff = after['canonical_words']-anchor_words
        restrictions = {'recorded_corruption':abs(float(keep.mean())-.75)<=.04,
                        'histogram_tv':max(after['channel_tv'])<=.35,
                        'mean_std':max(after['channel_abs_mean_diff']+after['channel_abs_std_diff'])<=.10,
                        'canonical_width':abs(width_diff)<=368}
        sample = sample_free(lp,np.random.default_rng(one_seed).random(len(lp)))
        unconditioned = expand(sample,words)
        if len(unconditioned)==target:
            free,raw_free = rgb_bpe(sample,words,codec)
            payload[f'{j}-free-rgb8']=free
            np.testing.assert_array_equal(raw_free,unconditioned)
        for label,array in (('exact-ids',ids),('exact-rgb8',rgb),('noised-rgb8',post),
                            ('free-ids',sample),('free-bytes',unconditioned)):
            payload[f'{j}-{label}']=array
        for label,meta in (('clean',first),('noised',after)):
            payload[f'{j}-{label}-histogram']=meta.pop('channel_histogram')
        twin.pop('channel_histogram')
        uncond_path = float(-lp[np.arange(len(lp)),ids].sum())
        cases.append({'draw':j,'rng_seed':one_seed,'free_length':len(unconditioned),'free_rgb8_legal':len(unconditioned)==target,
                      'conditioned_length':len(raw),'conditioned_path_unconditional_nll':uncond_path,
                      'conditioned_path_conditional_nll':uncond_path+logmass,'reencoded_minus_native_raw':width_diff,
                      'clean_vs_byte_proxy':first,'noised_vs_native_at_cut':after,'noised_vs_byte_bridge':twin,
                      'passes_old_bridge_gate':all(restrictions.values()),'diagnostic_gates':restrictions})
    return logmass,cases,payload


def measure(model, codec, key, original, fit):
    words = codec[1]
    w = np.asarray(list(map(len,words)),dtype=np.int64)
    states,bpe_now,raw_now,raw_bridge,mid,native = original
    slots = key['bpe_length']
    assert len(states['mid_ids'])==len(bpe_now['proxy_ids'])==slots and slots in fit
    assert all(mid[k]==native[k]==v for k,v in key.items())
    assert np.array_equal(bpe_now['noise_bytes'],raw_bridge['noise_bytes'])
    assert np.array_equal(bpe_now['noise_keep'],raw_bridge['noise_keep'])
    logits = retrieve(model,states['mid_ids'],mid['proposal_logits_sha256'])
    lp, grouped, spans, _ = bridge.END.prepare(logits,w,slots)
    assert np.isfinite(lp).all() and len(spans)==len(np.unique(w))
    bitset = reachable(spans,slots,SIZE)
    twos = SIZE-slots
    ones = slots-twos
    assert ones>=0 and twos>=0 and bitset
    witness = np.repeat([np.flatnonzero(w==1)[0],np.flatnonzero(w==2)[0]],[ones,twos])
    assert len(witness)==slots and len(expand(witness,words))==SIZE
    tails = log_tails(grouped,spans,SIZE)
    p = np.exp(grouped)
    average = p@spans
    mean = float(average.sum())
    deviation = float(np.sqrt((p*(spans[None,:]-average[:,None])**2).sum()))
    signed_z = (SIZE-mean)/deviation
    side = 'right' if signed_z>=0 else 'left'
    tail = np.logaddexp(tails[1],tails[2 if side=='right' else 0])
    base = (raw_now['mid_ids'],raw_bridge['proxy_rgb'],bridge.raw_roundtrip(raw_bridge['noisy_raw']),
            bpe_now['noise_bytes'],bpe_now['noise_keep'])
    logz, draws, payload = trace_draws(lp,grouped,spans,w,codec,base,bpe_now['proxy_ids'],bpe_now['proxy_rgb'],
            bpe_now['noisy_raw'],key['flow_seed']+bridge.PROPOSAL,SIZE)
    np.testing.assert_allclose(tails[1],logz,atol=1e-8,rtol=0)
    assert -logz==mid['bridge_negative_log_mass']
    first = draws[0]
    assert first['passes_old_bridge_gate']==(mid['failure'] is None)
    np.testing.assert_allclose(first['noised_vs_native_at_cut']['channel_tv'],mid['bridge_checks']['channel_tv'],atol=0,rtol=0)
    assert first['reencoded_minus_native_raw']==mid['bridge_checks']['canonical_word_difference']
    natural, natural_scan = rgb_bpe(states['ids'],words,codec)
    np.testing.assert_array_equal(natural,states['rgb'])
    natural_physical = pixel_facts(natural,codec,raw_now['rgb'])
    payload['natural-exact-histogram']=natural_physical.pop('channel_histogram')
    natural_free = expand(states['free'],words)
    assert len(natural_free)==native['free_bytes'] and len(natural_scan)==SIZE
    assert len(expand(states['mid_ids'],words))==mid['source_expanded_bytes']
    payload.update(grouped_log_probabilities=grouped, width_values=spans)
    result = key|{'old_bridge_failure':mid['failure'],'fit_length_lower_rank':int((fit<slots).sum()),
        'fit_length_at_or_below_rank':int((fit<=slots).sum()),'lower_bound':int(spans[0])*slots,
        'upper_bound':int(spans[-1])*slots,'integer_reachable':bitset,'constructive_ones':ones,'constructive_twos':twos,
        'model_all_logits_finite':True,'model_full_length_support':True,'prior_state_byte_length':mid['source_expanded_bytes'],
        'source_logits_sha256':mid['proposal_logits_sha256'],'conditioned_log_normalizer':logz,
        'negative_log_mass':-logz,'probability_at_3072':float(np.exp(logz)),
        'strict_below_logp':float(tails[0]),'strict_above_logp':float(tails[2]),'computed_event_logp':float(tails[1]),
        'unconditioned_expected_bytes':mean,'unconditioned_std_bytes':deviation,'distance_signed_std':signed_z,
        'target_tail_side':side,'inclusive_directional_tail_nll':float(-tail),'draws':draws,
        'natural_same_identity':{'free_bytes':len(natural_free),'constrained_bytes':len(natural_scan),
                                  'log_probability':-native['negative_log_mass'],
                                  'negative_log_mass':native['negative_log_mass'],
                                  'endpoint_score_sha256':native['endpoint_score_sha256'],
                                  'relative_to_same_raw_natural':natural_physical},
        'natural_decrease_in_negative_log_mass':-logz-native['negative_log_mass']}
    return result,payload


def cell(out,panel,seed,keys,model,codec,fit):
    names = ('bpe','bpe_bridge','raw','raw_bridge')
    cells = [bridge.read_cell(OLD/f'{panel}-{seed}-{a}.npz') for a in names]
    rows, data = [],{}
    for i,key in enumerate(keys):
        record = []
        for values,manifest in cells:
            record.append({k[:-3]:v for k,v in values.items() if k.endswith(f'_{i:02}')})
            assert all(manifest['rows'][i][k]==v for k,v in key.items())
        record.extend(cells[j][1]['rows'][i] for j in (1,0))
        row, stored = measure(model,codec,key,record,fit)
        rows.append(row|{'panel':panel,'seed':seed,'archived_index':i})
        data.update({f'{i:02}-{k}':v for k,v in stored.items()})
    file = out/f'{panel}-{seed}-length-readback.npz'
    np.savez_compressed(file,**data)
    print('Fully read old identities',panel,seed,len(rows),flush=True)
    return rows,SHA(file)


def summary(sets):
    keys = ('negative_log_mass','unconditioned_expected_bytes','unconditioned_std_bytes','distance_signed_std',
            'inclusive_directional_tail_nll','natural_decrease_in_negative_log_mass')
    result = {}
    for name, rows in sets.items():
        record = {k:dict(zip(('min','median','max'),map(float,np.quantile([x[k] for x in rows],[0,.5,1])),strict=True)) for k in keys}
        record['n'] = len(rows)
        record['tail_side'] = {side:sum(x['target_tail_side']==side for x in rows) for side in ('left','right')}
        record['natural_negative_log_mass'] = dict(zip(('min','median','max'),map(float,np.quantile(
                                    [x['natural_same_identity']['negative_log_mass'] for x in rows],[0,.5,1])),strict=True))
        record['sampled_free_legal'] = sum(d['free_rgb8_legal'] for row in rows for d in row['draws'])
        record['sampled_and_original_gate_passes'] = [sum(row['draws'][j]['passes_old_bridge_gate'] for row in rows) for j in range(DRAWS)]
        result[name] = record
    return result


def run(out):
    old, fit, codec, models = archive()
    words = codec[1]
    control = tests(np.unique(list(map(len,words))))
    out.mkdir(exist_ok=False)
    proof = {'source_lock_sha256':SHA(OLD/'lock.json'),'source_report_sha256':SHA(OLD/'report.json'),
             'fixed_fit_len_archive_sha256':SHA(width_source.LEDGER),'protocol_sha256':SHA(ROOT/'protocol.md'),
             'implementation_sha256':SHA(Path(__file__)),'formal_or_sealed_read':False,
             'old_fit_lengths':fit.tolist(),'forecast_training_updates':0,'route_reruns':0,'archived_state_retrievals_planned':48}
    SAVE(out/'lock.json',proof)
    rows, files = [], {}
    for panel in PANELS:
        for seed in SEEDS:
            batch, digest = cell(out,panel,seed,old['panels'][panel],models[seed],codec,fit)
            files[f'{panel}-{seed}-length-readback.npz']=digest
            rows.extend(batch)
    good = [r for r in rows if r['old_bridge_failure'] is None]
    failed = [r for r in rows if r['old_bridge_failure'] is not None]
    assert len(good)==42 and len(failed)==6 and len(rows)==48
    assert {r['panel'] for r in failed}==set(PANELS)
    suites = {'all':rows,'old_accepted':good,'old_rejected':failed}
    suites.update({f'{panel}-{label}':[r for r in cases if r['panel']==panel]
                   for panel in PANELS for label,cases in (('accepted',good),('rejected',failed))})
    SAVE(out/'report.json',{'rows':rows,'summary':summary(suites),'self_checks':control,'output_digests':files,
                             'formal_or_sealed_read':False,'image_quality_scored':False,'generation_paths_rerun':0,
                             'retrieved_original_logits_count':48,'lock_sha256':SHA(out/'lock.json')})


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    assert psutil.virtual_memory().available>=4*2**30
    run(args.out)
