"""Fixed lossy RGB8 thumbnail control using the existing CPU discrete flow."""
import argparse
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np
import psutil
import torch

import cifar10_discrete_fm_budget as flow
from cifar10_fm_bit44 import OLD, QC, read_anchors, truth
from cifar10_fm_compute import convolution_terms
from cifar10_fm_cost_ledger import batches, cost, read, sha
from cifar10_fm_coverage_layout import cover, model_assets
from cifar10_fm_five_budget_quality import features, mmd, summarize_panel
from cifar10_fm_first_budget_support import in_budget, rgb_hash
from cifar10_fm_frequency_bands import decompose
from cifar10_fm_length_template import save
from cifar10_fm_med_bytes38 import noise_seed


ROOT = Path('tmp/2026-12-12-cifar-thumbnail-flow')
SIZE, STEPS, SEED = 768, 16, 291203
EARLY, LATE, TARGET = 212, 847, 2**36
WORK = 81_174_528
FWD = 216_465_408
Y, X = np.ogrid[:16, :16]


def pool(rgb):
    assert rgb.shape[-3:] == (32, 32, 3) and rgb.dtype == np.uint8
    blocks = rgb.reshape(*rgb.shape[:-3], 16, 2, 16, 2, 3)
    return ((blocks.sum(axis=(-4, -2), dtype=np.uint16) + 2) // 4).astype(np.uint8)


def nearest(rgb):
    assert rgb.shape[-3:] == (16, 16, 3) and rgb.dtype == np.uint8
    return np.repeat(np.repeat(rgb, 2, axis=-3), 2, axis=-2)


def bilinear(rgb):
    assert rgb.shape[-3:] == (16, 16, 3) and rgb.dtype == np.uint8
    point = np.arange(32)
    center = point // 2
    other = np.clip(center + 2 * (point % 2) - 1, 0, 15)
    data = rgb.astype(np.uint16)
    rows = 3 * data[..., center, :, :] + data[..., other, :, :]
    return ((3 * rows[..., center, :] + rows[..., other, :] + 8) // 16).astype(np.uint8)


def scan(rgb):
    return rgb.reshape(-1, 8, 2, 8, 2, 3).transpose(0, 1, 3, 2, 4, 5).reshape(-1, SIZE)


def unscan(ids):
    return ids.reshape(-1, 8, 8, 2, 2, 3).transpose(0, 1, 3, 2, 4, 5).reshape(-1, 16, 16, 3)


def detail(rgb):
    rgb = rgb.astype(np.float64)
    blocks = rgb.reshape(-1, 16, 2, 16, 2, 3)
    residual = blocks - blocks.mean(axis=(2, 4), keepdims=True)
    _, high = decompose(rgb)
    return {'block_residual_rms_by_image': np.sqrt((residual**2).mean(axis=(1, 2, 3, 4, 5))).tolist(),
            'fixed_five_tap_high_rms_by_image': np.sqrt((high**2).mean(axis=(1, 2, 3))).tolist()}


def prepare(out):
    fit, ref, labels, roles = truth()
    parent = read(OLD / 'inputs-lock.json')
    assert not parent['formal_read'] and parent['fit'] == roles['fit'] and parent['ref'] == roles['seen_diagnostic']
    roster = parent['identities']
    assert len({row['identity'] for row in roster}) == len(roster) == 12
    bindings = {}
    for name in ('raw', 'med'):
        item = parent['known'][f'36-{SEED}-{name}']
        assert sha(Path(item['path'])) == item['checkpoint_sha256']
        bindings[name] = item
    gate = read(QC / 'qualification.json')
    assert 'coverage' in gate['gated_readouts'] and not gate['formal_or_sealed_read']
    assert sha(QC / 'controls.npz') == gate['controls_sha256']
    radius = gate['coverage']['radius']
    t = perf_counter()
    small_fit, small_ref = pool(fit), pool(ref)
    prep_s = perf_counter() - t
    np.testing.assert_array_equal(unscan(scan(small_fit)), small_fit)
    np.testing.assert_array_equal(unscan(scan(small_ref)), small_ref)
    recoveries = {'nearest': nearest(small_ref), 'bilinear': bilinear(small_ref)}
    np.testing.assert_array_equal(pool(recoveries['nearest']), small_ref)
    assert np.all(np.any(recoveries['nearest'] != ref, axis=(1, 2, 3)))
    constant = np.full((1, 16, 16, 3), 255, np.uint8)
    np.testing.assert_array_equal(nearest(constant), bilinear(constant))
    ramp = np.arange(1024, dtype=np.uint16).astype(np.uint8).reshape(1, 32, 32, 1).repeat(3, axis=3)
    assert pool(ramp)[0, 0, 0].tolist() == [17, 17, 17]
    model, processor = model_assets()
    gallery = features(ref, model, processor)
    with np.load(QC / 'controls.npz', allow_pickle=False) as proof:
        np.testing.assert_array_equal(proof['true_ref_cls'], gallery)
        np.testing.assert_array_equal(proof['ref_labels'], labels)
    checkpoint = out / 'truth.npz'
    with checkpoint.open('xb') as fp:
        np.savez_compressed(fp, fit_small=small_fit, reference=ref, labels=labels, reference_small=small_ref,
                            reference_cls=gallery, **recoveries)
    rows = {}
    for name, rebuilt in recoveries.items():
        distance = ((rebuilt.astype(np.float64) - ref)**2).mean(axis=(1, 2, 3))
        cls = features(rebuilt, model, processor)
        rows[name] = {'mse_by_image': distance.tolist(), 'psnr_by_image': (10 * np.log10(255**2 / distance)).tolist(),
                      'mmd2_to_same_original_panel': mmd(cls, gallery), 'coverage_all20': cover(cls, gallery, radius),
                      'details': detail(rebuilt), 'rgb_sha256': list(map(rgb_hash, rebuilt))}
    save(out / 'truth.json', {'truth_sha256': sha(checkpoint), 'protocol_sha256': sha(ROOT / 'protocol.md'),
         'fit': roles['fit'], 'reference': roles['seen_diagnostic'], 'roster': roster, 'raw_med': bindings,
         'truth_reconstruction': rows, 'original_detail': detail(ref), 'original_self_mmd2_diagnostic': mmd(gallery, gallery),
         'radius': radius, 'prep_both_roles_s': prep_s, 'new_generated_scores_read': False, 'formal_or_sealed_read': False})
    print('Frozen truth/readout run finished on 80/20. All 20 fixed restorations are lossy.')


def lock(out):
    metadata = read(out / 'truth.json')
    assert sha(out / 'truth.npz') == metadata['truth_sha256'] and sha(ROOT / 'protocol.md') == metadata['protocol_sha256']
    assert not metadata['formal_or_sealed_read'] and not metadata['new_generated_scores_read']
    return metadata


def train(out, step):
    meta = lock(out)
    rows = scan(np.load(out / 'truth.npz', allow_pickle=False)['fit_small'])
    resume = None
    if step == LATE:
        earlier = out / f'state-{EARLY}.pt'
        assert sha(earlier) == read(out / f'train-{EARLY}.json')['checkpoint_sha256']
        resume = torch.load(earlier, map_location='cpu', weights_only=True)
    state = {}
    _, initial, trace, work, elapsed, _, _ = flow.train(
        rows, 256, 256, torch.device('cpu'), TARGET, seed=SEED, capture=state,
        resume=resume, step_limit=step, schedule=map(np.array, batches(SEED, 80)),
        step_noise=lambda i: noise_seed(SEED, i))
    reference = meta['raw_med']['raw']
    assert work == WORK * step and initial == reference['initial'] and len(trace) == step
    assert all(row['active_lengths'] == [SIZE, SIZE] and sum(row['conv_train_flop'].values()) == WORK
               for row in trace)
    assert {int(item['step']) for item in state['optimizer']['state'].values()} == {step}
    if resume is not None:
        assert resume['trace'] == trace[:EARLY]
        assert abs(work - TARGET) < min(abs(work + WORK - TARGET), abs(work - WORK - TARGET))
    archived = read(Path(reference['path']).with_suffix('.json'))['trace']
    for a, b in zip(trace[:EARLY], archived, strict=True):
        assert all(a[k] == b[k] for k in ('fit_indices', 'noise_seed', 'noise_times'))
    path = out / f'state-{step}.pt'
    with path.open('xb') as fp:
        torch.save(state, fp)
    save(out / f'train-{step}.json', {'checkpoint_sha256': sha(path), 'steps': step, 'generator_training_flop': work,
         'initial_sha256': initial, 'wall_s': elapsed, 'trace': trace, 'device': state['device'],
         'positions': step * 2 * SIZE, 'resume_steps': EARLY if resume is not None else 0,
         'truth_lock_sha256': sha(out / 'truth.json')})
    print('Trained', step, 'actual updates, cumulative measured convolution FLOP', work, flush=True)


@torch.inference_mode()
def sample(out, step):
    meta = lock(out)
    path = out / f'state-{step}.pt'
    trained = read(out / f'train-{step}.json')
    assert sha(path) == trained['checkpoint_sha256'] and trained['truth_lock_sha256'] == sha(out / 'truth.json')
    model = flow.pilot.Endpoint(256).eval()
    model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True)['model'])
    shapes = []
    def meter(_, inputs, result):
        shapes.append((list(inputs[0].shape), list(result.shape)))
    layers = (model.input, model.body, model.head)
    hooks = [layer.register_forward_hook(meter) for layer in layers]
    weights = [tuple(layer.weight.shape) for layer in layers]
    rows, codes, small, nn, bl = [], [], [], [], []
    try:
        for item in meta['roster']:
            record = {'identity': item['identity'], 'flow_seed': item['flow_seed'], 'failure': None}
            try:
                shapes.clear()
                start = perf_counter()
                seed = item['flow_seed'] - (SEED + 3)
                ids, free, sizes, errors, _ = flow.pilot.sample(
                    model, [SIZE], 256, np.ones(256, dtype=int), None, seed, torch.device('cpu'), canvas=SIZE)
                flow_s = perf_counter() - start
                assert not errors and sizes == [SIZE] and ids.shape == (1, SIZE)
                assert ids.min() >= 0 and ids.max() <= 255 and len(shapes) == STEPS * 3
                np.testing.assert_array_equal(ids, free)
                work = sum(sum(t['forward'] for t in convolution_terms(shapes[i:i+3], weights).values())
                           for i in range(0, len(shapes), 3))
                assert work == FWD
                t = perf_counter()
                thumbnail = unscan(ids.astype(np.uint8))[0]
                unscramble_s = perf_counter() - t
                t = perf_counter()
                enlarged = nearest(thumbnail)
                nearest_s = perf_counter() - t
                t = perf_counter()
                smooth = bilinear(thumbnail)
                bilinear_s = perf_counter() - t
                wall = perf_counter() - start
                np.testing.assert_array_equal(scan(thumbnail)[0], ids[0])
                np.testing.assert_array_equal(pool(enlarged), thumbnail)
                for array, value in zip((codes, small, nn, bl), (ids[0], thumbnail, enlarged, smooth), strict=True):
                    array.append(value)
                record.update({'flow_s': flow_s, 'unscan_s': unscramble_s, 'nearest_s': nearest_s,
                               'bilinear_s': bilinear_s, 'both_restorations_wall_s': wall, 'forward_calls': STEPS,
                               'forward_flop': work, 'model_slots': SIZE, 'thumbnail_sha256': rgb_hash(thumbnail),
                               'nearest_sha256': rgb_hash(enlarged), 'bilinear_sha256': rgb_hash(smooth)})
            except (RuntimeError, ValueError, AssertionError) as error:
                record['failure'] = f'{type(error).__name__}: {error}'
            rows.append(record)
    finally:
        for hook in hooks:
            hook.remove()
    outfile = out / f'samples-{step}.npz'
    with outfile.open('xb') as fp:
        np.savez_compressed(fp, ids=np.array(codes), small=np.array(small), nearest=np.array(nn), bilinear=np.array(bl))
    save(out / f'samples-{step}.json', {'samples_sha256': sha(outfile), 'rows': rows, 'attempted': len(rows),
         'valid': len(codes), 'checkpoint_sha256': sha(path), 'device': 'cpu', 'batch': 1, 'steps': STEPS})
    if len(codes) != 12:
        raise ValueError('Fixed generation roster incomplete; no replacement permitted.')
    print(step, 'real 16×16 trajectories restored all', len(codes), 'ends to RGB8', flush=True)


def source_samples(out, step, roster):
    path = out / f'samples-{step}.npz'
    source = read(out / f'samples-{step}.json')
    assert sha(path) == source['samples_sha256'] and source['attempted'] == source['valid'] == 12
    assert sha(out / f'state-{step}.pt') == source['checkpoint_sha256']
    with np.load(path, allow_pickle=False) as p:
        arrays = {k: p[k] for k in p.files}
    for i, (row, item) in enumerate(zip(source['rows'], roster, strict=True)):
        assert row['identity'] == item['identity'] and row['flow_seed'] == item['flow_seed']
        assert row['failure'] is None and row['forward_flop'] == FWD
        for k in ('small', 'nearest', 'bilinear'):
            assert rgb_hash(arrays[k][i]) == row[f'{k if k != "small" else "thumbnail"}_sha256']
    return arrays, source


def controls(fit, generated, roster):
    iid = []
    for item in roster:
        hashed = sha256(f"mbpe-thumb-iid-v1/{item['identity']}".encode()).digest()
        seed = int.from_bytes(hashed[:8], 'little')
        iid.append(np.random.default_rng(seed).integers(80, size=(16, 16)))
    rng = np.random.default_rng(2121601)
    pd = np.empty((12, 16, 16), dtype=int)
    for y in range(16):
        for x in range(16):
            order = rng.permutation(12)
            pd[order, y, x] = np.roll(order, -1)
    np.testing.assert_array_equal(np.sort(pd, axis=0), np.broadcast_to(np.arange(12)[:, None, None], pd.shape))
    assert not np.any(pd == np.arange(12)[:, None, None])
    iid = np.stack(iid)
    return fit[iid, Y, X], generated[pd, Y, X], iid, pd


def score(out):
    meta = lock(out)
    _, ref, labels, roles = truth()
    roster = meta['roster']
    early, early_receipt = source_samples(out, EARLY, roster)
    late, late_receipt = source_samples(out, LATE, roster)
    anchors, binding = read_anchors(roster, roles)
    assert meta['raw_med'] == {a: binding[a] for a in ('raw', 'med')}
    with np.load(out / 'truth.npz', allow_pickle=False) as p:
        iid, shuffled, iid_donor, shuffled_donor = controls(p['fit_small'], late['small'], roster)
        ref_feat, ref_coarse = p['reference_cls'], p['nearest']
    panels = anchors | {'thumb': late['nearest'], 'thumb_bilinear': late['bilinear'], 'early': early['nearest'],
                        'raw_smooth': nearest(pool(anchors['raw'])), 'iid_fit': nearest(iid),
                        'shuffled': nearest(shuffled)}
    model, processor = model_assets()
    feats = {k: features(x, model, processor) for k, x in panels.items()}
    with np.load(OLD / 'features.npz', allow_pickle=False) as p:
        np.testing.assert_array_equal(ref_feat, p['reference'])
        for name in anchors:
            np.testing.assert_array_equal(feats[name], p[f'36_{SEED}_{name if name != "bpe_reach" else "reach"}'])
    coarse_feat = {name: features(nearest(pool(x)), model, processor) for name, x in panels.items()}
    coarse_ref = features(ref_coarse, model, processor)
    def readout(panel, gallery):
        gaps = {k: summarize_panel({'raw': other, 'thumb': panel['thumb']}, gallery, labels, 1)
                ['contrasts']['thumb_minus_raw'] for k, other in panel.items() if k != 'thumb'}
        return {'mmd2': {k: mmd(x, gallery) for k, x in panel.items()}, 'thumb_minus': gaps}
    original_result = readout(feats, ref_feat)
    destination = out / 'outputs.npz'
    with destination.open('xb') as fp:
        np.savez_compressed(fp, **panels, reference=ref, iid_small=iid, shuffled_small=shuffled,
                            iid_donor=iid_donor, shuffled_donor=shuffled_donor)
    with (out / 'features.npz').open('xb') as fp:
        np.savez_compressed(fp, reference=ref_feat, coarse_reference=coarse_ref, **feats,
                            **{f'coarse_{key}': value for key, value in coarse_feat.items()})
    train_cost = {arm: record['work'] for arm, record in binding.items()}
    train_cost.update(thumb=read(out / f'train-{LATE}.json')['generator_training_flop'],
                      early=read(out / f'train-{EARLY}.json')['generator_training_flop'])
    assert in_budget([v for k, v in train_cost.items() if k != 'early'], TARGET)
    def old_forward(arm, lengths):
        return sum(STEPS * sum(v['forward'] for v in cost(arm, n)[1].values()) // 2 for n in lengths)
    true_forward = {arm: old_forward('raw', [3072]*12) for arm in ('raw', 'med')}
    true_forward['bpe'] = old_forward('bpe', [item['bpe_length'] for item in roster])
    true_forward.update(thumb=sum(r['forward_flop'] for r in late_receipt['rows']),
                        early=sum(r['forward_flop'] for r in early_receipt['rows']))
    gates = {name: F['effect'] <= -.25 and F['basic95'][1] < 0 for name, F in original_result['thumb_minus'].items()}
    # Fixed-panel coverage and common-reference deletion sensitivity.
    coverage = {name: cover(values, ref_feat, meta['radius']) for name, values in feats.items()}
    deletions = [[i] for i in range(len(labels))] + [np.flatnonzero(labels == c).tolist() for c in np.unique(labels)]
    sensitivity = {}
    for name, values in feats.items():
        sensitivity[name] = [cover(values, ref_feat, meta['radius'], np.setdiff1d(np.arange(len(labels)), cut))
                             ['covered'] for cut in deletions]
    save(out / 'report.json', {'original': original_result, 'coarse_aligned': readout(coarse_feat, coarse_ref),
        'coverage': coverage, 'reference_deletion': sensitivity, 'detail': {a: detail(rgb) for a, rgb in panels.items()},
        'training_flop': train_cost, 'inference_12_forward_flop': true_forward,
        'training_plus_12_forward_flop': {k: v + true_forward[k] for k, v in train_cost.items()},
        'gates': {'improves_vs_full_raw': gates['raw'],
                  'beats_both_post_smooth_and_marginal': gates['raw_smooth'] and gates['iid_fit'],
                  'beats_permuted_generated_marginal': gates['shuffled']},
        'samples_each': 12, 'roster': roster, 'coverage_radius': meta['radius'],
        'features_sha256': sha(out / 'features.npz'), 'outputs_sha256': sha(destination),
        'formal_or_sealed_read': False})
    print('Frozen 12-image comparison complete, with two recoveries and empirical RGB marginals.', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('phase', choices=('prepare', 'train212', 'train847', 'sample212', 'sample847', 'score'))
    args = parser.parse_args()
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    torch.set_num_threads(1)
    if psutil.virtual_memory().available < 4 * 1024**3:
        raise RuntimeError('Insufficient host memory for this CPU-only diagnostic')
    if args.phase in ('prepare', 'score'):
        (prepare if args.phase == 'prepare' else score)(args.out)
    else:
        fn, n = (train, args.phase[5:]) if args.phase.startswith('train') else (sample, args.phase[6:])
        fn(args.out, int(n))


if __name__ == '__main__':
    main()
