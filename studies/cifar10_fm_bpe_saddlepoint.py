"""Check one continuity-corrected saddlepoint loss against whole-image BPE-80 DP."""

from argparse import ArgumentParser
from itertools import combinations
from math import erf, exp, gcd, log, pi, sqrt
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
import psutil
import torch
from torch.nn import functional as F

import cifar10_fm_bpe_length_loss as exact
import cifar10_fm_nonuniform_source as noise


ROOT = Path('tmp/2026-12-10-cifar-bpe-saddlepoint')
OLD = exact.ROOT/'run-r01'
SOURCE = noise.ROOT/'run-r01'
MID, WEIGHT = exact.mid, exact.weight
READ, SAVE, SHA = exact.READ, exact.SAVE, exact.SHA
TARGET = 3072
PHASES = (2/16, 8/16, 15/16)
PAIRS = {'fit': ((23,20),(68,43)), 'dev': ((0,1),(10,11))}


class SupportError(ValueError):
    pass


def support_check(available, widths, target):
    """Prove the event is in the support before attempting a finite tilt."""
    if not available.any(1).all():
        raise SupportError('empty-row')
    if available.all():
        n = len(available)
        low, high = n * int(widths[0]), n * int(widths[-1])
        if not low <= target <= high:
            raise SupportError('outside-support')
        if target in (low, high):
            raise SupportError('boundary-without-finite-root')
        offsets = [int(w-widths[0]) for w in widths]
        if gcd(*offsets) > 1:
            raise SupportError('non-unit-lattice')
        if len(widths)>1 and offsets[1] == 1 and target-low <= n:
            return 'consecutive-minimum-widths'
        choices = [offsets] * n
    else:
        rows = [widths[mask] for mask in available]
        low, high = sum(int(w[0]) for w in rows), sum(int(w[-1]) for w in rows)
        if not low <= target <= high:
            raise SupportError('outside-support')
        if target in (low, high):
            raise SupportError('boundary-without-finite-root')
        choices = [[int(x-w[0]) for x in w] for w in rows]
        if gcd(*(v for row in choices for v in row)) > 1:
            raise SupportError('non-unit-lattice')
    extra = target-low
    reach, limit = 1, (1 << (extra+1))-1
    for row in choices:
        following = 0
        for w in row:
            if w <= extra:
                following |= reach << w
        reach = following & limit
    if not reach & (1 << extra):
        raise SupportError('unreachable-interior')
    return 'exact-bitset'


def saddlepoint(mass, widths, target):
    """Return a local tilted mass and its implicit derivative in width-logit space."""
    widths = np.asarray(widths, dtype=np.int64)
    q = np.asarray(mass, dtype=np.float64)
    if q.ndim!=2 or not len(q) or q.shape[1]!=len(widths) or len(widths)<2 or np.any(np.diff(widths)<=0):
        raise SupportError('wrong-shape-or-widths')
    if not np.isfinite(q).all() or (q<0).any():
        raise SupportError('invalid-probabilities')
    proof = support_check(q>0, widths, target)
    if not np.allclose(q.sum(1), 1, atol=1e-6, rtol=0):
        raise SupportError('invalid-probabilities')
    q = q/q.sum(1, keepdims=True)
    qlog = np.full_like(q, -np.inf)
    np.log(q, where=q>0, out=qlog)
    # Center each row at the same minimum width to keep K small.
    minimum = int(widths[0])
    return tilted(q, qlog, widths-minimum, target-len(q)*minimum, proof)


def tilted(q, qlog, widths, target, proof):
    def moments(theta):
        z = qlog+theta*widths
        shift = z.max(1, keepdims=True)
        p = np.exp(z-shift)
        den = p.sum(1,keepdims=True)
        p /= den
        mean = (p*widths).sum(1)
        delta = widths[None,:]-mean[:,None]
        row_var = (p*delta**2).sum(1)
        return mean.sum(), row_var.sum(), (shift+np.log(den)).sum(), p, delta, row_var

    lo, hi = -16., 16.
    if not moments(lo)[0] < target < moments(hi)[0]:
        raise SupportError('root-not-bracketed')
    theta = 0.
    for iterations in range(1,33):
        mean, variance, k, p, centered, row_var = moments(theta)
        err = mean-target
        if abs(err)<=1e-7:
            break
        if err < 0:
            lo = theta
        else:
            hi = theta
        proposal = theta-err/variance if variance>0 else np.nan
        theta = proposal if lo < proposal < hi else (lo+hi)/2
    else:
        raise SupportError('unstable-root')
    if not np.isfinite(variance) or variance < 16.:
        raise SupportError('near-degenerate-tilted-variance')
    v_third = (p*centered**3).sum()
    u = .5/sqrt(2*variance)
    cell = erf(u)
    objective = theta*target-k-log(cell)
    correction = u*exp(-u*u)/(sqrt(pi)*variance*cell)
    d_variance = p*(centered**2-row_var[:,None]-(v_third/variance)*centered)
    gradients = q-p+correction*d_variance
    if not np.isfinite(objective) or not np.isfinite(gradients).all() or objective < 0:
        raise SupportError('nonfinite-or-invalid-mass')
    assert np.max(np.abs(gradients.sum(1))) < 1e-9
    return {'nll': float(objective), 'theta': float(theta), 'tilted_variance': float(variance),
            'root_residual': float(err), 'iterations': iterations,
            'tail_cost': float(theta*target-k), 'support_proof': proof}, gradients


def truth(group, widths, target):
    logrows = np.full_like(group, -np.inf)
    np.log(group, where=group>0, out=logrows)
    facts, _, posterior, grad = exact.length_terms(logrows, widths, target, differentiate=True)
    return facts, posterior, grad


def validate_math():
    w = np.arange(1,4, dtype=np.int64)
    z = np.tile([-.2,.3,-.8], (150,1))
    def soft(a):
        v = np.exp(a-a.max(1,keepdims=True))
        return v/v.sum(1,keepdims=True)
    normal, d = saddlepoint(soft(z), w, 380)
    index = (33, 1)
    signs = []
    for offset in (-2,-1,1,2):
        partial = z.copy()
        partial[index] += offset * 1e-3
        signs.append(saddlepoint(soft(partial), w, 380)[0]['nll'])
    finite = (signs[0]-8*signs[1]+8*signs[2]-signs[3])/.012
    assert abs(finite-d[index]) < 1e-8
    rejects = {}
    for label, rows, lens, goal in (
        ('empty-row', np.zeros((2,2)), [1,2], 3),
        ('unreachable-interior', np.full((16,3), 1/3), [1,3,4], 17),
        ('non-unit-lattice', np.full((32,2), .5), [1,3], 63),
        ('boundary-without-finite-root', np.full((32,2), .5), [1,2], 32),
        ('near-degenerate-tilted-variance', np.tile([.0001,.9998,.0001], (32,1)), w, 64),
        ('root-not-bracketed', np.tile([1.,1e-200], (32,1)), [1,2], 53),
        ('outside-support', np.full((32,2), .5), [1,2], 65),
        ('invalid-probabilities', np.tile([np.nan,.5], (32,1)), [1,2], 52),
    ):
        try:
            saddlepoint(rows, lens, goal)
        except SupportError as error:
            assert str(error) == label
            rejects[label] = True
        else:
            raise AssertionError(f'Expected rejection: {label}')
    periodic = np.tile([.5,exp(-40),.5], (256,1))
    exact_periodic, _, _ = truth(periodic, w, 513)
    bad_periodic, _ = saddlepoint(periodic, w, 513)
    assert exact_periodic['nll'] - bad_periodic['nll'] > 30.
    same_mean = []
    for row in ([.1,.8,.1],[.45,.1,.45]):
        data = np.tile(row, (150,1))
        same_mean.append([float((data@w).sum()), truth(data,w,300)[0]['nll'], saddlepoint(data,w,300)[0]['nll']])
    assert same_mean[0][2] < same_mean[1][2]
    return {'diff_from_finite_difference': float(abs(finite-d[index])), 'regular_control': normal,
            'rejections': rejects, 'effective_periodicity_counterexample': [exact_periodic['nll'],bad_periodic['nll']],
            'same_mean_different_mass': same_mean}


def group_model(logits, mapping, count):
    probability = logits.softmax(1)
    collapsed = logits.new_zeros((logits.shape[0], count, logits.shape[2]))
    # Each column is a complete softmax row; width groups need no per-width vocabulary gather.
    collapsed.index_add_(1, mapping, probability)
    return probability, collapsed


def metrics(group, widths, nll, oracle_grad):
    try:
        result, value = saddlepoint(group,widths,TARGET)
    except SupportError as error:
        return {'rejection': str(error), 'exact_nll': nll}, None
    error = np.linalg.norm(value-oracle_grad)
    norm = np.linalg.norm(oracle_grad)
    got = np.linalg.norm(value)
    assert min(norm,got)>0
    live = np.abs(oracle_grad)>1e-5
    result.update(exact_nll=nll, absolute_nll_error=abs(result['nll']-nll),
                  group_cosine=float(np.sum(value*oracle_grad)/(norm*got)), group_relative_error=float(error/norm),
                  signed_group_match=float(np.mean(np.sign(value[live])==np.sign(oracle_grad[live]))) if live.any() else 1.,
                  eligible_signs=int(live.sum()), rejection=None)
    return result, value


def archived_endpoints(out):
    sources = READ(OLD/'endpoint-replay.json')
    report = READ(OLD/'report.json')
    assert report['endpoint_replay_sha256']==SHA(OLD/'endpoint-replay.json') and not report['formal_or_sealed_read']
    result = {}
    for tag, meta in sources.items():
        path = OLD/f'endpoint-{tag}.npz'
        assert SHA(path)==meta['artifact_sha256'] and meta['target']==TARGET
        with np.load(path,allow_pickle=False) as a:
            logits, vocab = a['logits'], a['widths']
            rows, cols = a['gradient_rows'],a['gradient_cols']
            assert exact.sha256(logits.tobytes()).hexdigest()==meta['score_sha256']
            lp, grouped, widths, index = exact.END.prepare(logits, vocab, len(logits))
            q = np.exp(grouped)
            stats, gh = metrics(q,widths,meta['nll'],q-a['posterior'])
            if gh is not None:
                sampled = np.exp(lp[np.ix_(rows,cols)]-grouped[np.ix_(rows,index[cols])])*gh[np.ix_(rows,index[cols])]
                base = a['gradient_selected']
                stats['sampled_class_gradient_relative_error'] = float(np.linalg.norm(sampled-base)/np.linalg.norm(base))
            result[tag] = stats | {'identity': meta['identity']['identity'], 'logits_archive_sha256': SHA(path)}
    SAVE(out/'archived-endpoints.json',result)
    return result


def data_and_sources(out):
    lock, codec, _ = MID.dimensions()
    models, weights = MID.load_models(lock)
    identities, words, streams, schedule = WEIGHT.width.packed_streams()
    assert words==codec[1] and lock['fit']==identities['fit_identities'] and lock['ref']==identities['dev_identities']
    assert len(set(lock['fit']+lock['ref']))==100 and schedule[:2].tolist()==list(map(list, PAIRS['fit']))
    source_lock=READ(SOURCE/'lock.json')
    assert source_lock['fit']==lock['fit'] and source_lock['dev']==lock['ref'] and not source_lock['formal_data_read']
    law = SOURCE/'source.npz'
    assert SHA(law)==source_lock['law_sha256']
    with np.load(law,allow_pickle=False) as f:
        arrays = dict(f)
    widths, counts, order, cdf, q = noise.fields(words,streams['fit','bpe'])
    for key, v in {'width': widths,'counts': counts,'order': order,**{f'q_{a}':q[a] for a in noise.ARMS},
                   **{f'cdf_{a}':v for a,v in cdf.items()}}.items():
        np.testing.assert_array_equal(v,arrays[key])
    representatives, mapping = np.unique(widths,return_inverse=True)
    evidence = {str(p): SHA(p) for p in (Path(__file__), ROOT/'protocol.md', SOURCE/'lock.json', law,
                OLD/'report.json', MID.SOURCE/'lock.json', WEIGHT.width.LEDGER, MID.PAIR.WORDS)}
    SAVE(out/'lock.json', {'sources': evidence,'weights':weights,'fit':lock['fit'],'dev':lock['ref'],
                         'pairs':PAIRS,'phases':PHASES,'noise_sources':noise.ARMS,'formal_or_sealed_read':False})
    return models, weights, streams, (order,cdf,widths,arrays['rare']), representatives, torch.from_numpy(mapping)


def noise_inputs(rows, pairs, t, law, seed):
    selected = [rows[i] for i in pairs]
    target = torch.full((2,max(map(len,selected))),-100,dtype=torch.long)
    for i, source in enumerate(selected):
        target[i,:len(source)] = torch.as_tensor(source.astype(np.int64))
    time = torch.full((2,),t)
    noisy, info = {}, {}
    for arm in noise.ARMS:
        src = noise.Source(arm,*law)
        rng = torch.Generator().manual_seed(seed)
        noisy[arm] = src.transition(target,time,1280,rng)
        info[arm] = src.trace[0] | {'torch_rng_sha': WEIGHT.width.digest(rng.get_state())}
    assert all(len({row[k] for row in info.values()})==1 for k in ('raw_sha','keep_sha','torch_rng_sha'))
    assert info['width']['noise_width_sha']==info['empirical']['noise_width_sha']
    return target, time, noisy, info


@torch.inference_mode()
def panel(out, models, streams, law, widths, index):
    rows, arrays = [], {}
    context = {}
    for seed_index, seed in enumerate(MID.SEEDS):
        model = models[seed,'H']
        for role_id, (role, pairs) in enumerate(PAIRS.items()):
            for batch, pair in enumerate(pairs):
                for phase, t in enumerate(PHASES):
                    domain = f'{seed}-{role}-{batch}-{phase}'
                    y,time,noisy,facts = noise_inputs(streams[role,'bpe'],pair,t,law,
                         291211000+4000*seed_index+200*role_id+10*phase+batch)
                    active = y!=-100
                    context[domain] = facts
                    for arm, x in noisy.items():
                        logits = model(x,time,active)
                        _,groups = group_model(logits,index,len(widths))
                        for j, i in enumerate(pair):
                            n = int(active[j].sum())
                            group = groups[j,:,:n].T.contiguous().double().numpy()
                            group /= group.sum(1,keepdims=True)
                            support = groups[j,:,:n]>0
                            assert support.all() and (law[2][y[j,:n].numpy()].sum()==TARGET)
                            ref, _, grad_true = truth(group,widths,TARGET)
                            stats, proposed = metrics(group,widths,ref['nll'],grad_true)
                            tag = f'{seed}-{role}-{i}-{phase}-{arm}'
                            rows.append({'key':tag,'seed':seed,'role':role,'image':i,'phase':phase,'t':t,'arm':arm,
                                         'active_words':n,'paid_words':y.numel(),'observed_state_sha':WEIGHT.width.digest(x[j]),**stats})
                            arrays[tag+'-group']=group.astype(np.float32)
                            arrays[tag+'-exact-grad']=grad_true.astype(np.float32)
                            if proposed is not None:
                                arrays[tag+'-approx-grad']=proposed.astype(np.float32)
            print('Frozen 3-source/3-stage complete',seed,role,flush=True)
    artifact=out/'real-groups.npz'
    np.savez_compressed(artifact,widths=widths,**arrays)
    SAVE(out/'real-cases.json',{'rows':rows,'noise_traces':context,'real_groups_sha256':SHA(artifact)})
    return rows


def direction_gate(rows, ends):
    by_image = {}
    for row in rows:
        by_image.setdefault((row['seed'],row['role'],row['image']),[]).append(row)
    correct, count = 0, 0
    ranks = {}
    for key, family in by_image.items():
        assert len(family)==9
        right, tries = 0,0
        for x,y in combinations(family,2):
            actual = x['exact_nll']-y['exact_nll']
            if abs(actual)<=.02:
                continue
            tries += 1
            if x['rejection'] is None and y['rejection'] is None and actual*(x['nll']-y['nll'])>0:
                right += 1
        ranks['-'.join(map(str,key))] = [right,tries]
        correct += right
        count += tries
    for seed in MID.SEEDS:
        h,l = (ends[f'{seed}-{stage}'] for stage in ('H','L'))
        actual = h['exact_nll'] - l['exact_nll']
        if abs(actual)>.02:
            count += 1
            correct += int(all(v['rejection'] is None for v in (h,l)) and actual*(h['nll']-l['nll'])>0)
    cases = rows+list(ends.values())
    good = [r for r in cases if r['rejection'] is None]
    stats = {'total':len(cases),'accepted':len(good),'directions':[correct,count],
             'maximum_abs_nll':max(r['absolute_nll_error'] for r in good),
             'minimum_cosine':min(r['group_cosine'] for r in good),
             'maximum_group_relative_error':max(r['group_relative_error'] for r in good),
             'maximum_gradient_class_sample_error':max(r.get('sampled_class_gradient_relative_error',0.) for r in good),
             'minimum_sign_match':min(r['signed_group_match'] for r in good),
             'ordering_by_image':ranks}
    stats['passes'] = (len(good)==len(cases) and stats['maximum_abs_nll']<=.05 and stats['minimum_cosine']>=.995
                       and stats['maximum_group_relative_error']<=.05 and correct/count>=.99)
    return stats


def saddle_gradient(z, target, widths, mapping):
    with torch.no_grad():
        probability, grouped = group_model(z,mapping,len(widths))
        active = target!=-100
        safe_ids = target.masked_fill(~active,0)
        safe_shape = safe_ids[:,None,:]
        j = probability.gather(1,safe_shape).squeeze(1)[active]
        if (j<=0).any() or not torch.isfinite(j).all():
            raise SupportError('numerical-token-underflow')
        ce = float(-j.log().mean())
        factors = torch.ones_like(grouped)
        stats, loss = [], 0.
        for i,row in enumerate(active):
            n = int(row.sum())
            mass = grouped[i,:,:n].T.contiguous().double().numpy()
            if not (mass>0).all():
                raise SupportError('numerical-width-underflow')
            mass /= mass.sum(1,keepdims=True)
            info, g = saddlepoint(mass,widths,TARGET)
            stats.append(info)
            loss += info['nll']
            factors[i,:,:n] += torch.from_numpy((g/mass).T)
        dense_factor = factors.index_select(1,mapping)
        probability.mul_(dense_factor)
        probability.scatter_add_(1,safe_shape, -active[:,None,:].to(probability.dtype))
        probability.mul_(active[:,None,:]).div_(int(active.sum()))
        return ce, loss/int(active.sum()), probability, stats, dense_factor.numel()*dense_factor.element_size()


def timing_update(state, x, y, time, widths, index, mode):
    model, optimizer = WEIGHT.instantiate(state)
    layers = (model.input,model.body,model.head)
    shapes=[]
    hooks = [m.register_forward_hook(lambda _,a,b:shapes.append((list(a[0].shape),list(b.shape)))) for m in layers]
    proc=psutil.Process()
    t, cpu = perf_counter(),process_time()
    logits = model(x,time,y!=-100)
    tl = perf_counter()
    if mode == 'word':
        loss = F.cross_entropy(logits,y)
        ce, penalty, details, dense_bytes = float(loss.detach()),0.,[],0
        gap = perf_counter()
        loss.backward()
    else:
        ce, penalty, grad, details, dense_bytes = saddle_gradient(logits,y,widths,index)
        assert not torch.any(grad.transpose(1,2)[y==-100])
        gap = perf_counter()
        logits.backward(grad)
    optimizer.step()
    taken, cpu_used=perf_counter()-t,process_time()-cpu
    peak = getattr(proc.memory_info(),'peak_wset',None)
    for h in hooks:
        h.remove()
    assert all(torch.isfinite(x).all() for x in model.parameters())
    assert {int(v['step']) for v in optimizer.state.values()}=={len(state['trace'])+1}
    work=WEIGHT.convolution_terms(shapes,[tuple(m.weight.shape) for m in layers])
    assert {k:sum(v.values()) for k,v in work.items()}==MID.PAIR.flow.cost(model,y.numel())
    return {'mode':mode,'seconds':taken,'cpu_seconds':cpu_used,'loss_seconds':gap-tl,
            'back_and_step_seconds':taken-(gap-t),'ce':ce,'aux':penalty,'root':details,
            'dense_aux_factor_bytes':dense_bytes,'peak_working_set_high_watermark_bytes':peak,
            'conv_flop':sum(sum(v.values()) for v in work.values()),'conv_shapes':shapes,
            'weighted_words':int((y!=-100).sum()),'pad_words':int((y==-100).sum())}


def take_timings(weights, streams, widths, index):
    result = {}
    for s, seed in enumerate(MID.SEEDS):
        path=Path(weights[f'{seed}-H']['path'])
        assert SHA(path)==weights[f'{seed}-H']['checkpoint_sha256']
        state = torch.load(path,map_location='cpu',weights_only=True)
        timing, warm = [], []
        for i,pair in enumerate(PAIRS['fit']):
            x,y,time=WEIGHT.fit_batch(streams['fit','bpe'],np.array(pair),2,i)
            pair_warm = {m:timing_update(state,x,y,time,widths,index,m) for m in ('word','saddle')}
            warm.append(pair_warm)
            for repeat in range(3):
                order = ('word','saddle') if (s+i+repeat)%2==0 else ('saddle','word')
                t = {m:timing_update(state,x,y,time,widths,index,m) for m in order}
                assert t['word']['conv_flop']==t['saddle']['conv_flop']
                assert abs(t['word']['ce']-t['saddle']['ce']) < 1e-6
                timing.append({'batch':i,'repeat':repeat,'order':order,'runs':t,
                               'ratio':t['saddle']['seconds']/t['word']['seconds']})
        ratio=float(np.median([t['ratio'] for t in timing]))
        result[seed]={'measured':timing,'warmup':warm,'median_paired_ratio':ratio,'passes':ratio<=1.25}
        print('Real CPU update, seed and median saddle/word ratio',seed,round(ratio,3),flush=True)
    return result


def run(out):
    out.mkdir(exist_ok=False)
    clock=perf_counter()
    SAVE(out/'math.json',validate_math())
    models, weights, streams, law, widths, index = data_and_sources(out)
    ends = archived_endpoints(out)
    validation = panel(out,models,streams,law,widths,index)
    gate = direction_gate(validation,ends)
    print('Accuracy gate', {k:v for k,v in gate.items() if k!='ordering_by_image'},flush=True)
    cost = take_timings(weights,streams,widths,index) if all(x['rejection'] is None for x in validation) else {}
    opens = gate['passes'] and bool(cost) and all(x['passes'] for x in cost.values())
    SAVE(out/'report.json',{'numerical_gate':gate,'cost':cost,'short_train_gate':opens,'did_new_generation':False,
                         'formal_or_sealed_read':False,'lock_sha256':SHA(out/'lock.json'),
                         'archived_report_sha256':SHA(out/'archived-endpoints.json'),
                         'real_cases_sha256':SHA(out/'real-cases.json'),'seconds':perf_counter()-clock})


if __name__ == '__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    assert psutil.virtual_memory().available>=4*2**30
    run(args.out)
