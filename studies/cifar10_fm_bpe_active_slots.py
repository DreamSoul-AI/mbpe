"""Test one uncertainty-selected subset for exact RGB8 length conditioning."""

from argparse import ArgumentParser
from hashlib import sha256
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np
import psutil
import torch

import cifar10_fm_bpe_length_locality as previous


ROOT = Path('tmp/2026-12-10-cifar-bpe-active-slots')
LOCALITY = previous.ROOT/'run-r01'
READ, SAVE, SHA = previous.READ, previous.SAVE, previous.SHA
MID, END, TAIL = previous.MID, previous.END, previous.tail
TARGET, MASS_GATE, STRIDE = previous.SIZE, 12., previous.STRIDE


def active_rows(grouped,widths):
    p = np.exp(grouped)
    mean = p@widths
    score = (p*(widths[None,:]-mean[:,None])**2).sum(1)
    selected = np.sort(np.argsort(-score,kind='stable')[:(len(grouped)+3)//4])
    return selected,score


def exact_subset(logp,offset,dp,extra,slots,uniforms):
    result = np.empty(len(slots),dtype=np.int64)
    for local,i in enumerate(slots):
        left = extra-offset
        score = logp[i]+np.where(left>=0,dp[local+1,left.clip(min=0)],-np.inf)
        cdf = np.exp(score-score.max()).cumsum()
        chosen = np.searchsorted(cdf,uniforms[i]*cdf[-1],side='right')
        result[local] = chosen
        extra -= int(offset[chosen])
    assert extra==0
    return result


def free_words(logp,slots,uniforms):
    ids = np.empty(len(slots),dtype=np.int64)
    for at in range(0,len(slots),32):
        positions = slots[at:at+32]
        ids[at:at+len(positions)] = TAIL.sample_free(logp[positions],uniforms[positions])
    return ids


def full(logp,grouped,lens,widths,seed,target):
    extra = target-len(grouped)*int(lens[0])
    dp = END.suffix(grouped,lens-lens[0],extra)
    return END.exact_sample(logp,widths-lens[0],dp,extra,seed), float(-dp[0,extra]), list(dp.shape)


def decide(logp,grouped,lens,widths,seed,target):
    begin = perf_counter()
    active,score = active_rows(grouped,lens)
    open_rows = np.ones(len(grouped),bool)
    open_rows[active] = False
    passive = np.flatnonzero(open_rows)
    rng = np.random.default_rng(seed)
    uniforms = rng.random(len(grouped))
    ids = np.empty(len(grouped),dtype=np.int64)
    ids[passive] = free_words(logp,passive,uniforms)
    residual = target-int(widths[ids[passive]].sum())
    extra = residual-len(active)*int(lens[0])
    shape = None
    mass = None
    if residual<len(active)*int(lens[0]):
        reason = 'below_active_minimum'
    elif residual>len(active)*int(lens[-1]):
        reason = 'above_active_maximum'
    else:
        shape = [len(active)+1,extra+1]
        try:
            dp = END.suffix(grouped[active],lens-lens[0],extra)
        except ValueError:
            reason = 'zero_support' if not TAIL.reachable(lens,len(active),residual) else 'zero_mass_on_reachable_grid'
        else:
            mass = float(-dp[0,extra])
            reason = None if mass<=MASS_GATE else 'rare_residual'
            if reason is None:
                ids[active] = exact_subset(logp,widths-lens[0],dp,extra,active,uniforms)
            # Candidate scratch is released before the compulsory full fallback.
            del dp
    attempted = perf_counter()-begin
    fallback_seconds = 0.
    fallback_shape = None
    kept = ids[passive].copy()
    if reason is not None:
        tick = perf_counter()
        ids,_,fallback_shape = full(logp,grouped,lens,widths,seed,target)
        fallback_seconds = perf_counter()-tick
    assert widths[ids].sum()==target
    return ids,active,passive,kept,uniforms,{'fixed_bytes':target-residual,'residual_bytes':residual,
           'negative_log_residual_mass':mass,'fallback_reason':reason,'attempt_table_shape':shape,
           'fallback_table_shape':fallback_shape,'attempt_s':attempted,'fallback_s':fallback_seconds,
           'active_width_variance_share':float(score[active].sum()/score.sum()) if score.sum() else 0.}


def law_fixture(p,widths,target):
    """Integrate exact CDF intervals on a finite alphabet with shared uniforms."""
    n,classes = p.shape
    groups = np.unique(widths)
    grouped = np.log(np.column_stack([p[:,widths==w].sum(1) for w in groups]))
    a,_ = active_rows(grouped,groups)
    b = np.setdiff1d(np.arange(n),a)
    paths = list(product(range(classes),repeat=n))
    legal = [x for x in paths if widths[list(x)].sum()==target]
    prior = {x:float(np.prod(p[np.arange(n),list(x)])) for x in legal}
    z = sum(prior.values())
    q = {x:weight/z for x,weight in prior.items()}
    mass = {}
    for x,weight in prior.items():
        passive = tuple(x[i] for i in b)
        mass[passive] = mass.get(passive,0.)+weight/np.prod(p[b,list(passive)])
    dead = [yb for yb in product(range(classes),repeat=len(b)) if mass.get(yb,0.)<np.exp(-MASS_GATE)]
    p_dead = sum(float(np.prod(p[b,list(yb)])) for yb in dead)
    cdf = np.c_[np.zeros(n),p.cumsum(1)]
    candidate = {}
    free_intervals = [np.array([(cdf[i,y],cdf[i,y+1]) for i,y in zip(b,yb,strict=True)]) for yb in dead]
    for x,weight in prior.items():
        p_fix = tuple(x[i] for i in b)
        accepted = weight/mass[p_fix] if p_fix not in dead else 0.
        edges = []
        for i,t in enumerate(x):
            prefix = {y:v for y,v in prior.items() if y[:i]==x[:i]}
            d = sum(prefix.values())
            edges.append((sum(v for y,v in prefix.items() if y[i]<t)/d,
                          sum(v for y,v in prefix.items() if y[i]<=t)/d))
        bounds = np.asarray(edges)
        fallback = 0.
        for interval in free_intervals:
            lower = np.maximum(bounds[b,0],interval[:,0])
            upper = np.minimum(bounds[b,1],interval[:,1])
            fallback += np.prod(np.maximum(0.,upper-lower))*np.prod(bounds[a,1]-bounds[a,0])
        candidate[x] = accepted+fallback
    np.testing.assert_allclose(sum(candidate.values()),1.,rtol=0,atol=1e-13)
    independent = {x:(prior[x]/mass[tuple(x[i] for i in b)] if tuple(x[i] for i in b) not in dead else 0.)+p_dead*q[x]
                   for x in q}
    needle = lambda x,y: float(.5*sum(abs(x[k]-y[k]) for k in q))
    return {'legal_paths':len(legal),'active':a.tolist(),'fallback_probability':float(p_dead),
            'candidate_exact_joint_tv':needle(candidate,q),'coupled_vs_independent_fallback_tv':needle(candidate,independent),
            'path_probabilities':[{'ids':list(x),'full_exact':q[x],'candidate':candidate[x]} for x in q]}


def fixtures():
    p = np.array([[.23,.07,.70],[.39,.05,.56],[.56,.08,.36]])
    widths = np.array([1,1,2])
    probe = law_fixture(p,widths,4)
    assert probe['candidate_exact_joint_tv']>.01 and probe['coupled_vs_independent_fallback_tv']>.01
    logits = np.log(p)
    lp,g,lens,_ = END.prepare(logits,widths,len(logits))
    flags = []
    for seed in range(18):
        exact,_,_ = full(lp,g,lens,widths,seed,4)
        chosen,a,b,fixed,u,record = decide(lp,g,lens,widths,seed,4)
        flags.append(record['fallback_reason'])
        if flags[-1] is not None:
            np.testing.assert_array_equal(chosen,exact)
        else:
            np.testing.assert_array_equal(chosen[b],fixed)
        np.testing.assert_array_equal(u,np.random.default_rng(seed).random(len(lp)))
    assert None in flags and any(x=='below_active_minimum' for x in flags)
    rare = np.tile(np.log([1.e-7,1.-1.e-7]),(3,1))
    one_two = np.array([1,2])
    lp,g,lens,_ = END.prepare(rare,one_two,3)
    x,*_,record = decide(lp,g,lens,one_two,100,5)
    assert record['fallback_reason']=='rare_residual' and record['negative_log_residual_mass']>12
    np.testing.assert_array_equal(x,full(lp,g,lens,one_two,100,5)[0])
    return {'same_width_and_coupled_fallback_enumeration':probe,'rare_residual':record,'concrete_seed_outcomes':flags}


def decode(ids,codec):
    return TAIL.rgb_bpe(ids,codec[1],codec)[0]


def end_run(logits,widths,seed,codec,mode):
    tick = perf_counter()
    lp,g,lens,_ = END.prepare(logits,widths,len(logits))
    setup = perf_counter()-tick
    if mode=='full':
        ids,mass,shape = full(lp,g,lens,widths,seed,TARGET)
        output = {'nll':mass,'shape':shape,'full_condition_s':perf_counter()-tick-setup}
        work_shape = shape
        peak_estimate = lp.nbytes+g.nbytes+int(np.prod(shape))*8
        result = (ids,output)
    else:
        ids,active,inactive,fixed,u,output = decide(lp,g,lens,widths,seed,TARGET)
        work_shape = max((x for x in (output['attempt_table_shape'],output['fallback_table_shape']) if x),key=np.prod)
        # Account for both lifetime phases. Normalized logits and width probabilities are shared inputs.
        route = sum(a.nbytes for a in (ids,active,inactive,fixed,u)) + len(lp)
        base_size = lp.nbytes+g.nbytes
        attempt_bytes = (0 if output['attempt_table_shape'] is None else int(np.prod(output['attempt_table_shape']))*8)
        fallback_bytes = (0 if output['fallback_table_shape'] is None else int(np.prod(output['fallback_table_shape']))*8)
        passive_scratch = 32*lp.shape[1]*8*4
        peak_estimate = base_size+route+max(attempt_bytes,fallback_bytes,passive_scratch)
        result = (ids,active,inactive,fixed,u,output)
    before = perf_counter()
    rgb = decode(ids,codec)
    end = perf_counter()
    output.update({'wall_s':end-tick,'prepare_s':setup,'decode_s':end-before,
                   'peak_suffix_cells':int(np.prod(work_shape)),
                   'partial_and_fallback_cells':sum(int(np.prod(x)) for x in
                       (output.get('attempt_table_shape'),output.get('fallback_table_shape'),output.get('shape')) if x),
                   'explicit_plus_suffix_bytes':int(peak_estimate)})
    return result+(np.exp(g),) if mode=='subset' else result,rgb


def channels(a,b):
    h = lambda x: np.stack([np.bincount(y,minlength=256) for y in x.reshape(-1,3).T])
    return (abs(h(a)-h(b)).sum(1)/2048).tolist()


def physical(a,b,codec):
    scan = TAIL.bridge.MED.scan(a).reshape(-1,3)
    ends = np.r_[0,np.flatnonzero((scan[1:]!=scan[:-1]).any(1))+1,len(scan)]
    return {'channel_tv':channels(a,b),'endpoint_mae':float(abs(a.astype(float)-b).mean()),
            'candidate_longest_scan_color_run':int(np.diff(ends).max()),
            'canonical_words':TAIL.bridge.canonical_size(scan.ravel(),codec)}


def count_widths(ids,lens,widths):
    mapping = np.searchsorted(lens,widths[ids])
    return np.bincount(mapping,minlength=len(lens))


def case(logits,widths,codec,row,index,old,local,reverse):
    assert sha256(logits.tobytes()).hexdigest()==row['score_sha256']
    results,payload = [],{}
    lens = np.unique(widths)
    for draw in range(2):
        seed = row['constraint_seed']+draw*STRIDE
        order = ('subset','full') if (reverse+draw)%2 else ('full','subset')
        runs = {mode:end_run(logits,widths,seed,codec,mode) for mode in order}
        (exact,reference),base_rgb = runs['full']
        (out,active,inactive,fixed,u,stats,p),rgb = runs['subset']
        assert np.isfinite(p).all()
        if draw==0:
            np.testing.assert_allclose(reference['nll'],row['negative_log_mass'],rtol=0,atol=1e-8)
            np.testing.assert_array_equal(exact,old[f'exact_ids_{index:02}'])
            np.testing.assert_array_equal(base_rgb,old[f'exact_rgb_{index:02}'])
            np.testing.assert_allclose(p,local[f'{index:02}-p_width'],rtol=0,atol=2e-12)
        else:
            np.testing.assert_array_equal(exact,local[f'{index:02}-alt_ids'])
            np.testing.assert_array_equal(base_rgb,local[f'{index:02}-rgb'][2])
        if stats['fallback_reason'] is not None:
            np.testing.assert_array_equal(out,exact)
        else:
            np.testing.assert_array_equal(out[inactive],fixed)
        # Diagnostically complete the passive draw to a full free proposal, outside timing.
        free = np.empty_like(out)
        free[inactive] = fixed
        lp,_,_,_ = END.prepare(logits,widths,len(logits))
        free[active] = free_words(lp,active,u)
        free_length = int(widths[free].sum())
        if free_length==TARGET:
            payload[f'{draw}-free_rgb'] = decode(free,codec)
        for f,data in {'exact_ids':exact,'candidate_ids':out,'free_ids':free,'exact_rgb':base_rgb,'candidate_rgb':rgb}.items():
            payload[f'{draw}-{f}'] = data
        results.append(stats|{'baseline':reference,'seed':seed,'order':list(order),'free_length':free_length,
            'token_difference':float((out!=exact).mean()),'same_width_fraction':float((widths[out]==widths[exact]).mean()),
            'passive_token_difference':float((out[inactive]!=exact[inactive]).mean()),
            'whole_width_counts':count_widths(out,lens,widths).tolist(),'whole_exact_counts':count_widths(exact,lens,widths).tolist(),
            'active_width_counts':count_widths(out[active],lens,widths).tolist(),
            'active_exact_counts':count_widths(exact[active],lens,widths).tolist(),
            'pixel':physical(rgb,base_rgb,codec)})
    payload.update(active=active,widths=lens)
    if index==0:
        payload['logits'] = logits
    return {'draws':results,'exact_change_control':physical(payload['0-exact_rgb'],payload['1-exact_rgb'],codec),
            'exact_original': physical(payload['0-exact_rgb'],payload['0-exact_rgb'],codec)},payload


def run(out):
    current = READ(LOCALITY/'lock.json')
    old_dir = previous.NATIVE
    old_authority = READ(old_dir/'lock.json')
    assert current['native_lock_sha256']==SHA(old_dir/'lock.json') and not current['formal_or_sealed_read']
    assert old_authority['vocabulary_sha256']==SHA(MID.PAIR.WORDS)
    train = READ(MID.SOURCE/'lock.json')
    models,bindings = MID.load_models(train)
    assert current['checkpoints']==old_authority['checkpoints']==bindings
    assert SHA(LOCALITY/'lock.json')==READ(LOCALITY/'report.json')['lock_sha256']
    codec = MID.PAIR.med.baseline.table(MID.PAIR.WORDS)
    widths = np.array(list(map(len,codec[1])))
    cached = READ(previous.CACHED/'endpoint-replay.json')
    sources = READ(LOCALITY/'report.json')['payload_sha256']
    out.mkdir(exist_ok=False)
    SAVE(out/'lock.json',{'protocol_sha256':SHA(ROOT/'protocol.md'),'script_sha256':SHA(Path(__file__)),
        'locality_lock_sha256':SHA(LOCALITY/'lock.json'),'locality_report_sha256':SHA(LOCALITY/'report.json'),
        'native_lock_sha256':SHA(old_dir/'lock.json'),'vocabulary_sha256':SHA(MID.PAIR.WORDS),'fixtures':fixtures(),
        'formal_or_sealed_read':False,'reference_images_read':False,'real_requests':96,'two_fixed_draws':True})
    rows,errors,hashes = [],[],{}
    for j,(panel,keys) in enumerate(old_authority['panels'].items()):
        for s,seed in enumerate(MID.SEEDS):
            for k,mode in enumerate(('L','H')):
                stem = f'{panel}-{seed}-{mode}'
                old_file = old_dir/f'{stem}{mode}.npz'
                local_file = LOCALITY/f'{stem}.npz'
                meta = READ(old_file.with_suffix('.json'))
                assert SHA(old_file)==meta['sha256'] and SHA(local_file)==sources[stem]
                payload,group = {},[]
                with np.load(old_file,allow_pickle=False) as before, np.load(local_file,allow_pickle=False) as local:
                    for i,key in enumerate(keys):
                        binding = key|{'seed':seed,'panel':panel,'stage':mode,'index':i}
                        try:
                            record = meta['rows'][i]
                            assert all(record[z]==v for z,v in key.items())
                            tick = perf_counter()
                            if panel=='main' and i==0:
                                tag = f'{seed}-{mode}'
                                path = previous.CACHED/f'endpoint-{tag}.npz'
                                assert cached[tag]['identity']==key and SHA(path)==cached[tag]['artifact_sha256']
                                with np.load(path,allow_pickle=False) as ck:
                                    logits = ck['logits']
                                origin = 'frozen archive'
                            else:
                                logits = previous.resume_original(models[seed,mode],before,i)
                                origin = 'verified original suffix replay'
                            load_s = perf_counter()-tick
                            report,data = case(logits,widths,codec,record,i,before,local,(i+j+s+k)%2)
                            group.append(binding|report|{'logit_retrieval_s':load_s,'logits_sha256':record['score_sha256'],
                                                         'logits_source':origin,'failure':None})
                            payload.update({f'{i:02}-{field}':array for field,array in data.items()})
                        except (AssertionError,ValueError,KeyError,IndexError) as err:
                            failed = binding|{'failure':type(err).__name__+': '+str(err)}
                            group.append(failed); errors.append(failed)
                            print('Readback failure',failed,flush=True)
                file = out/f'{stem}.npz'
                np.savez_compressed(file,**payload)
                hashes[stem] = SHA(file)
                SAVE(file.with_suffix('.json'),{'payload_sha256':hashes[stem],'rows':group})
                rows.extend(group)
                print(stem,'good',sum(r['failure'] is None for r in group),'/',len(group),flush=True)
    SAVE(out/'report.json',{'rows':rows,'input_lock_sha256':SHA(out/'lock.json'),'payload_sha256':hashes,'failures':errors})
    assert len(rows)==96 and not errors


if __name__=='__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    assert psutil.virtual_memory().available>=4*2**30
    run(args.out)
