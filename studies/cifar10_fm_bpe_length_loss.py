"""Probe one full-image length-loss update at matched BPE-80 checkpoints."""

from argparse import ArgumentParser
from hashlib import sha256
from itertools import product
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
import psutil
import torch
from torch.nn import functional as F

import cifar10_fm_bpe_midpath as mid
import cifar10_fm_byte_weight as weight


ROOT = Path('tmp/2026-12-10-cifar-bpe-length-loss')
TARGET, TIME, MODES = 3072, 15/16, ('word', 'expect', 'exact')
DRAWS, BOOT = 8, 291210909
READ, SAVE, SHA = mid.READ, mid.SAVE, mid.SHA
PAIR = mid.PAIR
END = PAIR.exact


def length_terms(logits, widths, target, *, differentiate=False):
    """Use the sampler's suffix and a rolling log-prefix to get exact width posteriors."""
    n = len(logits)
    logp, grouped, lens, index = END.prepare(logits, widths, n)
    increments = lens - lens[0]
    extra = int(target - n * lens[0])
    dp = END.suffix(grouped, increments, extra)
    logz = dp[0, extra]
    result = {'nll': float(-logz), 'expected_bytes': float(np.exp(grouped).sum(0) @ lens),
              'suffix_shape': list(dp.shape), 'suffix_nbytes': dp.nbytes,
              'width_classes': int(len(lens)), 'normalized_logprob_bytes': logp.nbytes,
              'dense_shifted_cells_per_sweep': n * sum(int(extra+1-w) for w in increments if w <= extra)}
    if not differentiate:
        return result, logp

    prefix = np.full(extra+1, -np.inf)
    prefix[0] = 0.
    posterior = np.zeros_like(grouped)
    for i, row in enumerate(grouped):
        advanced = np.full_like(prefix, -np.inf)
        rest = dp[i+1]
        for g, w in enumerate(increments):
            if w > extra or not np.isfinite(row[g]):
                continue
            vis = extra+1-w
            contribution = prefix[:vis] + row[g]
            posterior[i, g] = np.exp(np.logaddexp.reduce(contribution + rest[vis-1::-1]) - logz)
            lane = advanced[w:]
            np.logaddexp(lane, contribution, out=lane)
        prefix = advanced
    np.testing.assert_allclose(prefix[-1], logz, atol=1e-9, rtol=0)
    np.testing.assert_allclose(posterior.sum(1), 1, atol=1e-9, rtol=0)
    np.testing.assert_allclose(np.sum(posterior @ lens), target, atol=2e-6, rtol=0)
    selected = grouped[:, index]
    conditional = np.zeros_like(logp)
    keep = np.isfinite(selected)
    conditional[keep] = np.exp(logp[keep] - selected[keep])
    gradient = np.exp(logp) - conditional * posterior[:, index]
    np.testing.assert_allclose(gradient.sum(1), 0, atol=1e-9, rtol=0)
    result['posterior_max_row_error'] = float(np.abs(posterior.sum(1)-1).max())
    result['gradient_bytes'] = gradient.nbytes
    result['prefix_two_vectors_bytes'] = 2*prefix.nbytes
    return result, logp, posterior, gradient


def expectation(logits, widths, target):
    lp = torch.from_numpy(np.asarray(logits, dtype=np.float64)).log_softmax(1).numpy()
    p = np.exp(lp)
    per_row = p @ widths
    error = per_row.sum() - target
    return float(error**2/(2*len(p))), (error/len(p)) * p * (widths[None, :] - per_row[:, None])


def self_check():
    widths = np.array([1, 1, 2, 3])
    z = torch.tensor([[-1.6, -.6, -.3, -4.],[-.2, -.5, -.3, -.8],
                      [-1000., -1200., -1300., -2200.]], dtype=torch.float64, requires_grad=True)
    all_grad = []
    for target in (3, 6, 9):
        paths = [path for path in product(range(len(widths)), repeat=len(z)) if sum(widths[k] for k in path) == target]
        lp = z.log_softmax(1)
        value = -torch.stack([lp[torch.arange(len(z)), torch.tensor(path)].sum() for path in paths]).logsumexp(0)
        auto = torch.autograd.grad(value, z)[0].numpy()
        stats, _, _, grad = length_terms(z.detach().numpy(), widths, target, differentiate=True)
        np.testing.assert_allclose(value.item(), stats['nll'], atol=1e-9, rtol=0)
        err = float(np.abs(grad-auto).max())
        assert err < 1e-9
        all_grad.append([target, stats['nll'], err])
    try:
        length_terms(np.zeros((2, 2)), np.array([1, 3]), 3, differentiate=True)
    except ValueError:
        pass
    else:
        raise AssertionError('Accepted an unreachable event')
    # Identical width means and identical first-position logits, different total mass.
    nearly_deterministic = np.log([[.25, .5, .25], [.01, .98, .01]])
    dispersed = np.log([[.25, .5, .25], [.49, .02, .49]])
    short, wide = (length_terms(x, np.array([1,2,3]), 4)[0] for x in (nearly_deterministic, dispersed))
    np.testing.assert_allclose(short['expected_bytes'], wide['expected_bytes'], atol=1e-15)
    assert abs(short['nll'] - wide['nll']) > .5
    x = z.detach().clone().requires_grad_()
    probs = x.softmax(1)
    loss = ((probs*torch.from_numpy(widths)).sum()-6)**2/(2*len(z))
    fit, grad = expectation(x.detach().numpy(), widths, 6)
    np.testing.assert_allclose([loss.item()], [fit], atol=1e-12, rtol=0)
    np.testing.assert_allclose(torch.autograd.grad(loss,x)[0].numpy(), grad, atol=1e-12, rtol=0)
    return {'gradient_cases': all_grad, 'zero_support_rejected': True, 'same_expectation_different_mass': [short, wide]}


def capture_endpoint(lock, model, codec, seed, level):
    key = lock['panels']['main'][0]
    path, _, parent = mid.bands.archive_paths(lock, 'main', mid.POWERS[level], seed, 'bpe')
    manifest = READ(path.with_suffix('.json'))
    assert manifest['checkpoint_sha256'] == parent and manifest['sha256'] == SHA(path)
    flat_widths = np.array(list(map(len, codec[1])))
    reach = mid.shards.pilot.reachability(flat_widths, key['bpe_length'])
    extras = {}
    finish = PAIR.bpe_endpoint(codec[1], codec, reach, key, extras)

    def capture(scores, free, ident, timings):
        extras['logits'] = scores.copy()
        return finish(scores, free, ident, timings)

    status, ids, free, rgb = mid.shards.generate(model, codec[1], None, [key], timings={}, endpoint=capture)[0]
    old = manifest['rows'][0]
    assert all(old[k] == v for k, v in key.items()) and status['failure'] is None
    assert extras['score_sha256'] == old['score_sha256']
    with np.load(path, allow_pickle=False) as archived:
        np.testing.assert_array_equal(ids, archived['ids_00'])
        np.testing.assert_array_equal(free, archived['free_00'])
        np.testing.assert_array_equal(rgb, archived['bpe_00'])
    p, _, post, grad = length_terms(extras['logits'], flat_widths, TARGET, differentiate=True)
    assert p['nll'] == old['negative_log_mass']
    return p | {'identity': key, 'archive_sha256': manifest['sha256'], 'score_sha256': old['score_sha256'],
                'free_bytes': status['free_bytes'], 'archived_exact_ids_verified': True}, extras['logits'], post, grad


def model_update(old, x, y, time, widths, mode):
    model, optimizer = weight.instantiate(old)
    active = y != -100
    valid = int(active.sum())
    shapes = []
    layers = (model.input, model.body, model.head)
    hooks = [layer.register_forward_hook(lambda _, ins, out: shapes.append((list(ins[0].shape), list(out.shape))))
             for layer in layers]
    process = psutil.Process()
    rss = process.memory_info().rss
    tick, cpu = perf_counter(), process_time()
    z = model(x, time, active)
    for hook in hooks:
        hook.remove()
    ce = F.cross_entropy(z, y)
    started = perf_counter()
    derivative = torch.zeros_like(z)
    stats, penalty = [], 0.
    for i in range(len(y)):
        if mode == 'word':
            continue
        n = int(active[i].sum())
        predictions = np.ascontiguousarray(z[i, :, :n].T.detach().numpy())
        if mode == 'exact':
            info, _, _, gradient = length_terms(predictions, widths, TARGET, differentiate=True)
            value = info['nll']
            stats.append(info)
        else:
            value, gradient = expectation(predictions, widths, TARGET)
        penalty += value/valid
        derivative[i, :, :n] = torch.from_numpy((gradient/valid).T)
    aux_time, back = perf_counter()-started, perf_counter()
    params = tuple(model.parameters())
    actual_z, *grad = torch.autograd.grad((ce, z), (z, *params), grad_outputs=(None, derivative))
    assert (actual_z.transpose(1,2)[~active] == 0).all() and torch.isfinite(actual_z).all()
    for parameter, value in zip(params, grad, strict=True):
        assert torch.isfinite(value).all()
        parameter.grad = value
    optimizer.step()
    total_time, cpu_time = perf_counter()-tick, process_time()-cpu
    assert {int(v['step']) for v in optimizer.state.values()} == {len(old['trace'])+1}
    assert all(torch.isfinite(p).all() for p in params)
    actual = weight.convolution_terms(shapes, [tuple(layer.weight.shape) for layer in layers])
    assert {name: sum(v.values()) for name, v in actual.items()} == PAIR.flow.cost(model, x.numel())
    math = {'ce': float(ce.detach()), 'aux_per_word': penalty, 'objective': float(ce.detach())+penalty,
            'logical_conv_flop': sum(PAIR.flow.cost(model, x.numel()).values()), 'conv_shapes': shapes,
            'valid_words': valid, 'padded_words': y.numel()-valid, 'original_bytes': 6144,
            'gradient_sq': float(sum(g.detach().square().sum() for g in grad)),
            'aux_logit_l2': float(derivative.norm()), 'pad_grad_exactly_zero': True,
            'elapsed_s': total_time, 'cpu_s': cpu_time, 'aux_s': aux_time, 'backward_and_update_s': perf_counter()-back,
            'process_rss_before': rss, 'process_rss_after': process.memory_info().rss,
            'process_peak_working_set_since_launch': getattr(process.memory_info(), 'peak_wset', None),
            'exact_dp': stats,
            'start_logits_sha256': weight.width.digest(z.detach())}
    return model.eval(), math


def free_lengths(logp, widths, identity):
    random = np.random.default_rng(BOOT + identity).random((len(logp), DRAWS))
    cdf = np.exp(logp).cumsum(1)
    cdf /= cdf[:, -1:]
    ids = torch.searchsorted(torch.from_numpy(cdf), torch.from_numpy(random), right=True).numpy()
    assert ids.shape == (len(logp), DRAWS) and ids.max() < len(widths)
    return widths[ids].sum(0)


@torch.inference_mode()
def evaluate(model, dev, widths):
    terms, counts, lengths = [], [], []
    vocab_widths = torch.from_numpy(widths)
    for j, x, time, target, mask in weight.panels.noisy_pairs(dev, 1, 2):
        logits = model(x, time, mask)
        for row in range(len(target)):
            y = target[row, mask[row]]
            z = logits[row, :, :len(y)].T.contiguous()
            span = vocab_widths[y]
            assert int(span.sum()) == TARGET and time[row] == TIME
            values = weight.terms(z, y, vocab_widths).numpy()
            split = (np.ones(len(y), bool), span.numpy() == 1, span.numpy() > 1)
            counts.append([[int(m.sum()), int(span.numpy()[m].sum())] for m in split])
            terms.append([values[m].sum(0) for m in split])
            stats, logp = length_terms(z.numpy(), widths, TARGET)
            drawn = free_lengths(logp, widths, 2*j+row)
            lengths.append([stats['nll'], stats['expected_bytes'], int((drawn == TARGET).sum()), DRAWS,
                            drawn.min(), drawn.max()])
    return np.array(terms), np.array(counts), np.array(lengths)


def summary(observations, original_bytes, bootstrap):
    if np.isscalar(original_bytes):
        original_bytes = np.full(len(observations), original_bytes)
    center = observations.sum()/original_bytes.sum()
    resamples = observations[bootstrap].sum(1)/original_bytes[bootstrap].sum(1)
    bounds = np.quantile(resamples,[.025,.975])
    return {'estimate': float(center), 'ci95': bounds.tolist()}


def contrast(first, second, draws):
    previous, counts, logs = first
    newer, counts_after, changed = second
    np.testing.assert_array_equal(counts, counts_after)
    terms = newer-previous
    compare = {name: {k: summary(terms[:, j, i], counts[:, j, 1], draws) for i,k in enumerate(weight.TERMS)}
               for j,name in enumerate(('all','single','multi'))}
    compare['neglog_legal'] = summary(changed[:,0]-logs[:,0], 1, draws)
    compare['expected_absolute_error'] = summary(np.abs(changed[:,1]-TARGET)-np.abs(logs[:,1]-TARGET), 1, draws)
    compare['free_valid'] = summary(changed[:,2]-logs[:,2], logs[:,3], draws)
    return compare


def return_gate(results):
    tests = {}
    for seed, r in results.items():
        exact, expected = (r['contrasts'][key] for key in ('exact-word','exact-expect'))
        # Ratios use matched original forward/backward/AdamW, including auxiliary work.
        ratio = sum(a['exact']['elapsed_s'] for a in r['training'])/sum(a['word']['elapsed_s'] for a in r['training'])
        tests[seed] = {'exact_mass_improves': exact['neglog_legal']['estimate'] <= -1 and exact['neglog_legal']['ci95'][1] < 0,
                       'beats_expected': expected['neglog_legal']['ci95'][1] < 0,
                       'content_and_short_words': max(exact[g][t]['ci95'][1] for g,t in
                          (('all','total'),('single','total'),('multi','content'))) <= .001,
                       'free_legal_nondecrease': exact['free_valid']['estimate'] >= 0,
                       'cpu_cost_gate': ratio <= 1.25, 'elapsed_ratio_exact_to_word': ratio}
    return {'seeds': tests, 'passes': all(all(v for k,v in t.items() if k != 'elapsed_ratio_exact_to_word') for t in tests.values())}


def real_preflight(out, lock, models, codec, widths):
    values = {}
    for seed in mid.SEEDS:
        for level in mid.POWERS:
            tag = f'{seed}-{level}'
            stat, logits, posterior, gradient = capture_endpoint(lock, models[seed, level], codec, seed, level)
            trial = np.unique(np.r_[np.linspace(0, len(logits)-1, 12).astype(int), np.argwhere(np.abs(gradient) > .05)[:12, 0]])
            columns = np.unique(np.r_[np.unique(widths, return_index=True)[1], np.abs(gradient[trial]).argmax(1)])
            artifact = out / f'endpoint-{tag}.npz'
            np.savez_compressed(artifact, logits=logits, widths=widths, posterior=posterior, gradient_rows=trial,
                                gradient_cols=columns, gradient_selected=gradient[np.ix_(trial, columns)])
            values[tag] = stat | {'artifact_sha256': SHA(artifact), 'target': TARGET}
    return values


def run(out):
    started = perf_counter()
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    assert psutil.virtual_memory().available >= 4 * 2**30
    math = self_check()
    old, codec, _ = mid.dimensions()
    models, bindings = mid.load_models(old)
    manifest, words, streams, schedule = weight.width.packed_streams()
    assert words == codec[1] and old['fit'] == manifest['fit_identities'] and old['ref'] == manifest['dev_identities']
    widths = np.array(list(map(len, words)))
    fit, dev = (streams[role, 'bpe'] for role in ('fit', 'dev'))
    assert all(widths[x].sum() == TARGET for x in fit+dev)
    fixed_pairs = [[23,20], [68,43]]
    assert schedule[:2].tolist() == fixed_pairs
    out.mkdir(exist_ok=False)
    positions = {'files': {str(p): SHA(p) for p in (ROOT/'protocol.md', Path(__file__), Path(END.__file__),
                weight.width.LEDGER, mid.SOURCE/'lock.json', PAIR.WORDS)}, 'fit': old['fit'], 'dev': old['ref'],
                'checkpoints': bindings, 'fit_batches': fixed_pairs, 'terms': weight.TERMS,
                'groups': ('all','single','multi'), 'mode_order': MODES, 'time': TIME,
                'endpoint_fields': ('neglog_legal','expected_bytes','free_valid','free_attempts','free_min','free_max'),
                'formal_or_sealed_read': False}
    SAVE(out/'lock.json', positions)
    SAVE(out/'math.json', math)
    endpoint = real_preflight(out, old, models, codec, widths)
    SAVE(out/'endpoint-replay.json', endpoint)
    print('Real archived terminal logits and whole-image derivatives verified:', list(endpoint), flush=True)
    payload, results = {}, {}
    draws = np.random.default_rng(BOOT).integers(20, size=(1999, 20))
    for seed in mid.SEEDS:
        baselines = {k: evaluate(models[seed,k], dev, widths) for k in mid.POWERS}
        state_path = Path(bindings[f'{seed}-H']['path'])
        assert SHA(state_path) == bindings[f'{seed}-H']['checkpoint_sha256']
        state = torch.load(state_path, map_location='cpu', weights_only=True)
        step_rows, per_mode = [], {mode: [] for mode in MODES}
        for batch, pair in enumerate(schedule[:2]):
            x, target, time = weight.fit_batch(fit, pair, 2, batch)
            row = {}
            for mode in MODES:
                model, info = model_update(state, x, target, time, widths, mode)
                row[mode] = info
                evaluation = evaluate(model, dev, widths)
                per_mode[mode].append(evaluation)
                print('One CPU update and complete dev replay:', seed, batch, mode,
                      round(info['elapsed_s'], 4), flush=True)
            assert len({part['start_logits_sha256'] for part in row.values()}) == 1
            assert len({part['logical_conv_flop'] for part in row.values()}) == 1
            step_rows.append(row)
        averaged = {mode: tuple(np.mean(parts, axis=0) for parts in zip(*steps, strict=True))
                    for mode, steps in per_mode.items()}
        comparisons = {f'{a}-{b}': contrast(averaged[b], averaged[a], draws)
                       for a,b in (('exact','word'),('expect','word'),('exact','expect'))}
        comparisons['high-low'] = contrast(baselines['L'], baselines['H'], draws)
        all_free = {}
        for name, parts in ({k:[v] for k,v in baselines.items()} | per_mode).items():
            arrays = np.stack([p[2] for p in parts])
            all_free[name] = {'valid': int(arrays[:,:,2].sum()), 'attempted': int(arrays[:,:,3].sum()),
                              'min_bytes': int(arrays[:,:,4].min()), 'max_bytes': int(arrays[:,:,5].max()),
                              'neglog_mean': float(arrays[:,:,0].mean())}
            for i, label in enumerate(('terms','counts','endpoint')):
                payload[f'{seed}-{name}-{label}'] = np.stack([p[i] for p in parts])
        results[seed] = {'contrasts': comparisons, 'training': step_rows, 'free_draws': all_free,
                         'image_count': len(dev), 'true_token_and_byte_counts': baselines['H'][1].sum(0).tolist()}
    artifact = out/'development.npz'
    np.savez_compressed(artifact, boot_indices=draws, **payload)
    gate = return_gate(results)
    SAVE(out/'report.json', {'formal_or_sealed_read': False, 'lock_sha256': SHA(out/'lock.json'),
        'endpoint_replay_sha256': SHA(out/'endpoint-replay.json'), 'dev_sha256': SHA(artifact),
        'one_step_results': results, 'gate': gate, 'new_generation_run': False, 'elapsed_s': perf_counter()-started})
    print('Gate', gate, flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    run(args.out)
