"""Matched CPU byte-pair FM training and actual RGB8 readback after selection."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import numpy as np
import psutil
import torch
from PIL import Image
from tokenizers import Tokenizer

import cifar10_discrete_fm_budget as flow
import cifar10_fm_bit44 as bit
import cifar10_fm_exact_dispatch as dispatch
import cifar10_fm_thumbnail as previous
from cifar10_fm_compute import convolution_terms
from cifar10_fm_denoise_merges import (
    ARMS, AUTHORITY, ROOT, SEED, SIZE, Endpoint, batches, inputs, locked, read, save, sha, terms, tokenize,
)


def gate(out):
    lock = locked(out)
    decision = read(out/'gate.json')
    assert decision['advance'] and decision['fit_lock'] == sha(out/'fit-lock.json')
    assert decision['dev_hash'] == sha(out/'dev.npz')
    return lock


def freeze(out):
    lock = gate(out)
    original = read(AUTHORITY)['identities']
    assert len(original) == 12
    indices = np.random.default_rng(291210380).choice(80, size=12)
    panels = {p:{k:[] for k in ARMS} for p in ('primary','common')}
    for i, selected in enumerate(indices.tolist()):
        lengths = {k:lock['cost'][k]['lengths'][selected] for k in ARMS}
        for arm in ARMS:
            for panel, n in [('primary', lengths[arm]), ('common', sum(lengths.values())//2)]:
                assert SIZE//2 <= n <= SIZE
                key = original[i] | dict(bpe_length=n, fit_index=selected)
                panels[panel][arm].append(key)
    save(out/'roster.json', dict(panels=panels, gate=sha(out/'gate.json'), protocol=sha(ROOT/'generation.md'),
         identity_source=sha(AUTHORITY), seed=SEED, budget=2**36))


def roster(out):
    binding = read(out/'roster.json')
    assert binding['gate'] == sha(out/'gate.json') and binding['identity_source'] == sha(AUTHORITY)
    assert binding['protocol'] == sha(ROOT/'generation.md')
    return binding['panels']


def initialize():
    torch.manual_seed(SEED)
    raw = Endpoint(256)
    torch.manual_seed(SEED)
    model = Endpoint(320)
    with torch.no_grad():
        model.embedding.weight[:256].copy_(raw.embedding.weight[:256])
        model.input.load_state_dict(raw.input.state_dict())
        model.body.load_state_dict(raw.body.state_dict())
        model.head.weight[:256].copy_(raw.head.weight)
        model.head.bias[:256].copy_(raw.head.bias)
    return model


def train(out):
    lock = gate(out)
    roster(out)
    rows, names = inputs(0)
    assert names == read(out/'fit.json')['identities']
    summary = {}
    for arm in ARMS:
        book = Tokenizer.from_file(str(out/f'{arm}.json'))
        tokens, _ = tokenize(rows,lock['rules'][arm],book)
        model = initialize()
        initial = bit.digest(torch.cat([p.detach().flatten() for p in model.parameters()]))
        captured = {}
        with patch.object(flow.pilot, 'Endpoint', return_value=model) as factory:
            _, common, trace, work, elapsed, _, _ = flow.train(
                tokens, 320, 320, torch.device('cpu'), 2**36, seed=SEED, capture=captured,
                schedule=map(np.array,batches(SEED,80)), step_noise=lambda i:358600000+i)
            factory.assert_called_once_with(320)
        assert common == read(AUTHORITY)['known'][f'36-{SEED}-raw']['initial']
        cost = lock['cost'][arm]
        assert work == cost['training'] and len(trace) == cost['updates']
        assert {int(v['step']) for v in captured['optimizer']['state'].values()} == {len(trace)}
        assert all(np.isfinite(r['loss']) and terms(max(r['active_lengths'])) == r['conv_train_flop'] for r in trace)
        paid = sum(2*max(r['active_lengths']) for r in trace)
        assert paid == cost['paid_train']
        path = out/f'{arm}.pt'
        with path.open('xb') as f:
            torch.save(captured,f)
        save(out/f'{arm}-training.json', dict(trace=trace, checkpoint=sha(path), roster=sha(out/'roster.json')))
        summary[arm] = dict(steps=len(trace), training=work, paid=paid,
                           valid=sum(sum(row['active_lengths']) for row in trace),
                           head=sum(r['conv_train_flop']['head'] for r in trace),
                           seconds=elapsed, initial=initial, checkpoint=sha(path), trace=sha(out/f'{arm}-training.json'))
        print(arm,summary[arm],flush=True)
    assert summary['freq']['initial'] == summary['signal']['initial']
    left, right = [read(out/f'{arm}-training.json')['trace'] for arm in ARMS]
    for a,b in zip(left,right,strict=True):
        assert all(a[k] == b[k] for k in ('fit_indices','noise_times','noise_seed'))
    save(out/'training.json', summary)


def bundle(out, arm, rules):
    path = out/f'{arm}.pt'
    assert sha(path) == read(out/'training.json')[arm]['checkpoint']
    model = Endpoint(320).eval()
    model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True)['model'])
    words = [bytes([i]) for i in range(256)] + [k.to_bytes(2,'big') for k in rules]
    return model, words, Tokenizer.from_file(str(out/f'{arm}.json')), np.arange(320)


@torch.inference_mode()
def request(out, model_bundle, key, stem):
    shapes,hooks,weights = bit.forward_meter(model_bundle[0])
    try:
        result, ids, free, rgb, png = dispatch.request('bpe80', model_bundle, key, capture=True)
    finally:
        for hook in hooks:
            hook.remove()
    scores = result.pop('scores')
    result.pop('dp')
    n = key['bpe_length']
    assert len(shapes)==48 and scores.shape == (n,320) and len(ids)==n
    assert np.isfinite(result['log_mass']) and int((ids>=256).sum()) == SIZE-n
    work = sum(t['forward'] for j in range(0,48,3)
               for t in convolution_terms(shapes[j:j+3],weights).values())
    assert work == 16*sum(terms(n).values())//6
    image = out/'samples'/f'{stem}.png'
    archive = out/'samples'/f'{stem}.npz'
    image.write_bytes(png)
    with Image.open(image) as p:
        np.testing.assert_array_equal(np.array(p),rgb)
    with archive.open('xb') as f:
        np.savez_compressed(f, rgb=rgb, ids=ids, free=free, scores=scores)
    return key | result | dict(failure=None, stem=stem, file_sha256=sha(archive), png_sha256=sha(image),
                                forward_flop=work, reused=False)


def sample(out, panel):
    lock = gate(out)
    panels = roster(out)
    (out/'samples').mkdir(exist_ok=True)
    bundles = {arm:bundle(out,arm,lock['rules'][arm]) for arm in ARMS}
    records = {arm:[] for arm in ARMS}
    for i in range(12):
        for arm in ARMS[::1 if i%2==0 else -1]:
            key = panels[panel][arm][i]
            try:
                if panel=='common' and key==panels['primary'][arm][i]:
                    row = read(out/'primary-samples.json')[arm][i] | dict(reused=True)
                else:
                    row = request(out,bundles[arm],key,f'{panel}-{arm}-{i:02d}')
            except (RuntimeError,ValueError,AssertionError,FloatingPointError) as error:
                row = key | dict(failure=repr(error))
            records[arm].append(row)
        print(panel, i, [records[a][-1]['failure'] for a in ARMS],flush=True)
    save(out/f'{panel}-samples.json', records)
    if any(row['failure'] is not None for arm in ARMS for row in records[arm]):
        raise ValueError('Incomplete fixed panel')


@torch.inference_mode()
def score(out, panel):
    panels = roster(out)
    sampled = read(out/f'{panel}-samples.json')
    _, ref, labels, roles = bit.truth()
    assert roles['seen_diagnostic'] == read(out/'dev.json')['identities']
    model, processor = previous.model_assets()
    reference = previous.features(ref,model,processor)
    with np.load(bit.QC/'controls.npz') as previous_ref:
        np.testing.assert_array_equal(reference,previous_ref['true_ref_cls'])
    radius = read(bit.QC/'qualification.json')['coverage']['radius']
    arrays = {}
    for arm in ARMS:
        images = []
        for r, identity in zip(sampled[arm],panels[panel][arm],strict=True):
            assert r['failure'] is None and all(r[k]==v for k,v in identity.items())
            path = out/'samples'/(r['stem']+'.png')
            assert sha(path) == r['png_sha256']
            with Image.open(path) as im:
                images.append(np.asarray(im).copy())
            assert sha256(images[-1].tobytes()).hexdigest()==r['rgb_sha256']
        assert len(images)==12
        arrays[arm] = previous.features(np.stack(images),model,processor)
    np.savez_compressed(out/f'{panel}-features.npz',reference=reference,labels=labels,**arrays)
    result = previous.summarize_panel(dict(raw=arrays['freq'],signal=arrays['signal']),reference,labels,1)
    diff = result['contrasts']['signal_minus_raw']
    coverage = {k:previous.cover(v,reference,radius) for k,v in arrays.items()}
    scores = dict(freq=result['mmd2']['raw'],signal=result['mmd2']['signal'])
    passed = diff['effect'] <= -.25 and diff['basic95'][1] < 0 and coverage['signal']['covered'] >= coverage['freq']['covered']
    save(out/f'{panel}-score.json',dict(mmd2=scores,signal_minus_freq=diff,coverage=coverage,attempted_each=12,
         valid_each=12, features=sha(out/f'{panel}-features.npz'),samples=sha(out/f'{panel}-samples.json'),
         primary=panel=='primary', threshold_met=passed))
    print(scores, diff, {k:v['covered'] for k,v in coverage.items()},passed)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('phase', choices=('freeze','train','primary','common','score-primary','score-common'))
    args = parser.parse_args()
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    torch.set_num_threads(1)
    if psutil.virtual_memory().available < 4*1024**3:
        raise RuntimeError('Insufficient CPU memory')
    if args.phase in ('freeze','train'):
        (freeze if args.phase=='freeze' else train)(args.out)
    elif args.phase.startswith('score-'):
        score(args.out,args.phase.split('-')[1])
    else:
        sample(args.out,args.phase)
