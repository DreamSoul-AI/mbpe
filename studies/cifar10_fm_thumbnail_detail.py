"""Conditional signed spatial differences after the existing thumbnail generator."""
from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter

import numpy as np
import psutil
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.flop_counter import FlopCounterMode

import cifar10_fm_bit44 as bit
import cifar10_fm_thumbnail as coarse
from cifar10_fm_compute import convolution_terms
from cifar10_fm_cost_ledger import batches, read, sha
from cifar10_fm_length_template import save
from cifar10_thumbnail_residual import (
    BASE, COARSE_WORK, OLD, ROOT, SEED, allowed, charge, pixels, prepare, restore, split,
)


def load_inputs(out):
    lock = read(out/'lock.json')
    assert sha(ROOT/'protocol.md') == lock['protocol'] and sha(out/'inputs.npz') == lock['inputs']
    assert lock['ancestor'] == sha(OLD/'state-212.pt')
    return lock, np.load(out/'inputs.npz', allow_pickle=False)


class DetailEndpoint(bit.BitEndpoint):
    def __init__(self):
        coarse.flow.pilot.Endpoint.__init__(self, BASE)
        self.input = nn.Conv1d(14, 24, 3, padding=1)


def condition(means):
    values = coarse.scan(means).repeat(3, axis=1)
    return torch.from_numpy(values).float() / 127.5 - 1


def train(out):
    lock, inputs = load_inputs(out)
    target = torch.from_numpy(inputs['ids'][:80].reshape(80, -1)).long()
    context = condition(inputs['means'][:80])
    torch.manual_seed(SEED)
    model = DetailEndpoint()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
    shape, hooks, weights = bit.forward_meter(model)
    start = perf_counter()
    records = []
    cost = lock['streams']['atoms']
    active = torch.ones((2, 2304), dtype=torch.bool)
    for index, pair in zip(range(cost['updates']), batches(SEED, 80)):
        seed = coarse.noise_seed(SEED, index)
        rng = torch.Generator().manual_seed(seed)
        clock = torch.rand(2, generator=rng)
        clean = target[pair]
        noisy = coarse.flow.pilot.transition(clean, clock, BASE, rng)
        optimizer.zero_grad(set_to_none=True)
        shape.clear()
        def step():
            logits = model(noisy, clock, active, context[pair])
            loss = F.cross_entropy(logits, clean)
            loss.backward()
            return float(loss.detach())
        if index == 0:
            with FlopCounterMode(display=False) as counter:
                loss = step()
            measured = counter.get_total_flops()
        else:
            loss = step()
        terms = convolution_terms(shape, weights)
        work = sum(sum(term.values()) for term in terms.values())
        assert measured == work == charge(2304, BASE) and np.isfinite(loss)
        optimizer.step()
        records.append(dict(pair=pair, seed=seed, time=clock.tolist(), loss=loss, noise=bit.digest(noisy),
                            target=bit.digest(clean), context=bit.digest(context[pair]),
                            shapes=list(shape), terms=terms, work=work))
    elapsed = perf_counter()-start
    for hook in hooks:
        hook.remove()
    assert sum(r['work'] for r in records) == cost['detail_training']
    assert {int(s['step']) for s in optimizer.state.values()} == {cost['updates']}
    with (out/'detail.pt').open('xb') as f:
        torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(), rng=rng.get_state(),
                        steps=len(records), seed=SEED, lock=sha(out/'lock.json')), f)
    save(out/'train.json', dict(trace=records, seconds=elapsed, measured=measured,
         checkpoint=sha(out/'detail.pt'), params=sum(x.numel() for x in model.parameters()),
         coarse_training=COARSE_WORK, total=cost['combined_training']))
    print(len(records), measured, cost['combined_training'], elapsed)


def run_phase(out, phase):
    if phase == 'train':
        train(out)
    elif phase == 'sample':
        sample(out)
    else:
        score(out)


def draw(logits, uniforms, mask=None):
    adjusted = logits if mask is None else np.where(mask, logits, -np.inf)
    largest = adjusted.max(1, keepdims=True)
    if not np.isfinite(largest).all():
        raise ValueError('No usable candidate')
    weights = np.exp(adjusted - largest)
    cdf = weights.cumsum(1)
    ids = (cdf <= uniforms[:, None] * cdf[:, -1:]).sum(1)
    if np.any(ids >= BASE) or np.any(weights[np.arange(len(ids)), ids] <= 0):
        raise ValueError('Invalid CDF draw')
    return ids


def constrain(logits, means, uniforms):
    mean = coarse.scan(means).ravel()
    selected = np.empty((768, 3), np.int32)
    free = np.empty_like(selected)
    log_cost = []
    for column in range(3):
        mask = allowed(mean, selected[:, :column] - 255)
        scores = logits[:, column].astype(np.float64)
        free[:, column] = draw(scores, uniforms[:, column])
        selected[:, column] = draw(scores, uniforms[:, column], mask)
        weight = np.exp(scores - scores.max(1, keepdims=True))
        log_cost.append(-np.log((weight * mask).sum(1) / weight.sum(1)))
    free_pixels = pixels(means, free[None])
    failures = int(((free_pixels < 0) | (free_pixels > 255)).any(-1).sum())
    return selected, free, dict(free_invalid_components=failures,
        changed_slots=int((free != selected).sum()), local_mask_nats=float(np.sum(log_cost)))


@torch.inference_mode()
def endpoint(model, seed, means=None):
    thumbnail = means is None
    size, classes = (768, 256) if thumbnail else (2304, BASE)
    context = None if thumbnail else condition(means)
    shapes, hooks, weights = bit.forward_meter(model)
    last = []
    def forward(state, time, active):
        if thumbnail:
            return model(state, time, active)
        logits = model(state, time, active, context)
        if time.item() == 15/16:
            last.append(logits[0].T.contiguous().numpy().reshape(768, 3, BASE))
        return logits
    tick = perf_counter()
    try:
        ids, _, widths, failures, _ = coarse.flow.pilot.sample(
            forward, [size], classes, np.ones(classes, int), None, seed - (SEED + 3), 'cpu', canvas=size)
    finally:
        for hook in hooks:
            hook.remove()
    elapsed = perf_counter() - tick
    assert not failures and widths == [size] and len(shapes) == 48
    work = sum(t['forward'] for j in range(0, 48, 3)
               for t in convolution_terms(shapes[j:j+3], weights).values())
    assert work == (coarse.FWD if thumbnail else 16 * charge(2304, BASE) // 6)
    payload = coarse.unscan(ids.astype(np.uint8)) if thumbnail else last[0]
    return payload, dict(flow_seconds=elapsed, flop=work, calls=16, free_sha256=bit.digest(ids))


def sample(out):
    lock, data = load_inputs(out)
    assert sha(out/'detail.pt') == read(out/'train.json')['checkpoint']
    state = torch.load(out/'detail.pt', map_location='cpu', weights_only=True)
    assert state['lock'] == sha(out/'lock.json')
    model = DetailEndpoint().eval()
    model.load_state_dict(state['model'])
    parent = coarse.flow.pilot.Endpoint(256).eval()
    parent.load_state_dict(torch.load(OLD/'state-212.pt', map_location='cpu', weights_only=True)['model'])
    fit = data['ids'][:80]
    prior = np.log(1 + np.bincount(fit.ravel(), minlength=BASE))
    saved = {}
    ledger = []
    for i, item in enumerate(lock['roster']):
        row = dict(identity=item['identity'], failure=None)
        ledger.append(row)
        try:
            small, row['coarse'] = endpoint(parent, item['flow_seed'])
            np.testing.assert_array_equal(small, data['coarse'][i:i+1])
            saved.setdefault('coarse', []).append(small[0])
            saved.setdefault('zero', []).append(coarse.nearest(small)[0])
            seed = 710000000 + i
            u = np.random.default_rng(870000000 + i).random((768, 3))
            saved.setdefault('uniforms', []).append(u)
            for name in ('learned', 'marginal', 'wrong'):
                tick = perf_counter()
                if name == 'marginal':
                    scores = np.broadcast_to(prior, (768, 3, BASE))
                    bill = dict(flop=0, calls=0)
                else:
                    context = small if name == 'learned' else data['coarse'][[(i+1)%12]]
                    scores, bill = endpoint(model, seed, context)
                    bill.update(seed=seed, condition_sha256=bit.digest(context))
                    np.save(out/f'{name}-{i:02}-logits.npy', scores)
                start = perf_counter()
                ids, free, stats = constrain(scores, small, u)
                mask_seconds = perf_counter() - start
                start = perf_counter()
                rgb = restore(small, ids[None])
                decode_seconds = perf_counter() - start
                np.testing.assert_array_equal(split(rgb)[1][0], ids)
                row[name] = dict(**bill, **stats, mask_s=mask_seconds, decode_s=decode_seconds,
                                 with_evidence_s=perf_counter()-tick, rgb_sha256=bit.digest(rgb))
                for suffix, array in [('', rgb[0]), ('_ids', ids), ('_free', free)]:
                    saved.setdefault(name+suffix, []).append(array)
        except (ValueError, RuntimeError, FloatingPointError, AssertionError) as error:
            row['failure'] = repr(error)
    save(out/'sample.json', dict(attempted=len(ledger), valid=sum(r['failure'] is None for r in ledger), rows=ledger))
    if len(ledger) != 12 or any(r['failure'] is not None for r in ledger):
        raise ValueError('A frozen paired identity failed')
    np.savez_compressed(out/'samples.npz', **saved)
    print('12 paired coarse trajectories and all detail arms verified', sha(out/'samples.npz'))


@torch.inference_mode()
def score(out):
    lock, data = load_inputs(out)
    sample_record = read(out/'sample.json')
    assert sample_record['valid'] == sample_record['attempted'] == 12
    _, ref, labels, roles = coarse.truth()
    previous = read(OLD/'report.json')
    with np.load(out/'samples.npz') as generated:
        arrays = {k:generated[k] for k in ('learned','marginal','wrong','zero')}
        np.testing.assert_array_equal(generated['coarse'], data['coarse'])
        for group, rgb in arrays.items():
            np.testing.assert_array_equal(coarse.pool(rgb), generated['coarse'])
            if group != 'zero':
                np.testing.assert_array_equal(restore(data['coarse'], generated[group+'_ids']), rgb)
    anchors, _ = bit.read_anchors(lock['roster'], roles)
    arrays.update(med=anchors['med'], raw=anchors['raw'])
    with np.load(OLD/'outputs.npz') as old:
        assert previous['outputs_sha256'] == sha(OLD/'outputs.npz')
        np.testing.assert_array_equal(old['early'], arrays['zero'])
        arrays['full_thumb'] = old['thumb']
    model, processor = coarse.model_assets()
    reference = coarse.features(ref, model, processor)
    feats = {k:coarse.features(v, model, processor) for k,v in arrays.items()}
    with np.load(OLD/'features.npz') as old:
        assert previous['features_sha256'] == sha(OLD/'features.npz')
        np.testing.assert_array_equal(reference, old['reference'])
        for key, previous_key in [('zero','early'), ('raw','raw'), ('med','med'), ('full_thumb','thumb')]:
            np.testing.assert_array_equal(feats[key], old[previous_key])
    np.savez_compressed(out/'features.npz', **feats, reference=reference, labels=labels)
    scores = {k:float(coarse.mmd(v, reference)) for k,v in feats.items()}
    contrasts = {}
    for key, other in feats.items():
        if key == 'learned':
            continue
        contrast = coarse.summarize_panel({'raw':other, 'learned':feats['learned']}, reference, labels, 1)
        gap = contrast['contrasts']['learned_minus_raw']
        gap['leave_one_identity'] = [float(coarse.mmd(np.delete(feats['learned'], i, 0), reference)
                                             - coarse.mmd(np.delete(other, i, 0), reference)) for i in range(12)]
        contrasts[key] = gap
    coverage = {k:coarse.cover(v, reference, previous['coverage_radius']) for k,v in feats.items()}
    details = {k:coarse.detail(rgb) for k,rgb in dict(arrays, reference=ref).items()}
    rms = {k:float(np.median(v['block_residual_rms_by_image'])) for k,v in details.items()}
    gates = {}
    for key in ('zero','marginal','med'):
        gap = contrasts[key]
        gates[key] = dict(improved=gap['effect'] <= -.25 and gap['basic95'][1] < 0,
                          coverage=coverage['learned']['covered'] >= coverage[key]['covered'],
                          detail=abs(rms['learned']-rms['reference']) < abs(rms[key]-rms['reference']))
    combined = sum(row['coarse']['flop'] + row['learned']['flop'] for row in sample_record['rows'])
    training = read(out/'train.json')['total']
    summary = dict(mmd2=scores, contrasts=contrasts, coverage=coverage, detail=details, rms=rms,
                   training=training, forward_12=combined, training_plus_12=training+combined,
                   gates=gates, samples=sha(out/'samples.npz'), features=sha(out/'features.npz'),
                   keep_learning=all(all(gates[k].values()) for k in ('zero','marginal')),
                   attempted=12, valid=12, formal_or_sealed_read=False)
    summary['advance'] = summary['keep_learning'] and gates['med']['improved']
    save(out/'report.json', summary)
    print(scores, gates, combined)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('phase', choices=('prepare','train','sample','score'))
    args = parser.parse_args()
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    torch.set_num_threads(1)
    if psutil.virtual_memory().available < 4 * 1024**3:
        raise RuntimeError('Host memory below the 4 GiB pilot floor')
    if args.phase == 'prepare':
        prepare(args.out)
    else:
        run_phase(args.out, args.phase)


if __name__ == '__main__':
    main()
