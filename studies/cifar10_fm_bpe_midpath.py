"""Replay nested BPE-80 checkpoints and switch only the second half of sampling."""

from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
from time import perf_counter, process_time
from unittest.mock import patch

import numpy as np
import psutil
import torch

import cifar10_fm_common_bands as bands
import cifar10_fm_med_bpe_budget40 as prior
import cifar10_fm_sample_shards as shards


ROOT = Path('tmp/2026-12-10-cifar-bpe-midpath')
SOURCE = prior.ROOT / 'run-r01'
PAIR = prior.pair
POWERS = {'L': 38, 'H': 40}
CELLS = ('LL', 'HH', 'LH', 'HL')
SEEDS, PANELS = prior.SEEDS, bands.PANELS
READ, SAVE, SHA = prior.READ, prior.SAVE, prior.SHA
MIDPOINT, STEPS = 8, 16
CHANNELS = ('exact-rgb', 'exact-low', 'exact-detail', 'reach-rgb', 'reach-low', 'reach-detail')
METRIC = bands.METRIC


class FlowObserver:
    """Observe the generator owned by the original B1 sampler without drawing from it."""

    def __init__(self, models):
        self.models = models
        self.generator = None
        self.ticks, self.forward, self.masks = [], [], []
        self.conv = [0, 0]
        self.boundary = {}

    def __getattr__(self, name):
        return getattr(torch, name)

    def randint(self, *args, generator, **kwargs):
        assert self.generator is None
        self.generator = generator
        return torch.randint(*args, generator=generator, **kwargs)

    def rand(self, *args, generator, **kwargs):
        assert generator is self.generator and len(self.masks) + 1 == len(self.ticks)
        draws = torch.rand(*args, generator=generator, **kwargs)
        self.masks.append((draws < 1 / (STEPS - len(self.masks))).numpy())
        return draws

    def __call__(self, state, time, active):
        step = len(self.ticks)
        assert state.shape[0] == 1 and active.all() and time.item() == step / STEPS
        assert len(self.masks) == step
        self.ticks.append(perf_counter())
        if step in (0, MIDPOINT):
            name = 'initial' if step == 0 else 'midpoint'
            self.boundary[f'{name}_ids'] = state[0].numpy().copy()
            self.boundary[f'{name}_rng'] = self.generator.get_state().numpy().copy()
        half = int(step >= MIDPOINT)
        model = self.models[half]
        started = perf_counter()
        logits = model(state, time, active)
        self.forward.append(perf_counter() - started)
        assert logits.shape[-1] == state.shape[1]
        self.conv[half] += sum(PAIR.flow.cost(model, state.numel()).values()) // 3
        return logits


def load_models(lock):
    models, bindings = {}, {}
    for seed in SEEDS:
        states = {}
        for name, power in POWERS.items():
            folder = prior.PRIOR if name == 'L' else SOURCE
            path = folder / 'train' / f'{power}-{seed}-bpe.pt'
            meta = READ(path.with_suffix('.json'))
            digest = SHA(path)
            assert digest == meta['checkpoint_sha256']
            assert (meta['fit_lock_sha256'] == SHA(prior.PRIOR / 'inputs-lock.json') if name == 'L'
                    else meta['lock_sha256'] == SHA(SOURCE / 'lock.json'))
            state = torch.load(path, map_location='cpu', weights_only=True)
            assert state['seed'] == seed and state['device'] == 'cpu'
            steps = len(meta['trace'])
            assert len(state['trace']) == meta.get('steps', steps) == steps and state['total'] == meta['work']
            assert abs(meta['work'] - 2**power) < .05 * 2**power
            assert PAIR.old_high.same_trace(state['trace'], meta['trace'])
            adamw_steps = {int(v['step']) for v in state['optimizer']['state'].values()}
            assert adamw_steps == {steps} and state['rng'].dtype == torch.uint8
            model = PAIR.NATIVE_ENDPOINT(1280).eval()
            model.load_state_dict(state['model'], strict=True)
            models[seed, name] = model
            bindings[f'{seed}-{name}'] = {'path': str(path), 'checkpoint_sha256': digest,
                'steps': steps, 'training_flop': meta['work'], 'training_rng_sha256': sha256(state['rng'].numpy()).hexdigest()}
            states[name] = state
            if name == 'H':
                assert meta['parent_sha256'] == bindings[f'{seed}-L']['checkpoint_sha256']
                assert lock['bpe40'][str(seed)]['parent_sha256'] == meta['parent_sha256']
        low, high = (states[k] for k in POWERS)
        assert low['initial'] == high['initial'] and PAIR.old_high.same_trace(low['trace'], high['trace'][:len(low['trace'])])
    return models, bindings


def dimensions():
    assert shards.pilot.STEPS == STEPS and shards.pilot.SIZE == 3072
    lock = prior.locked(SOURCE)
    ancestry = READ(prior.PRIOR / 'inputs-lock.json')
    authority = READ(PAIR.LOW / 'protocol.json')
    assert not any(x.get('formal_or_sealed_read', x.get('formal_data_read', x.get('formal_read', True)))
                   for x in (lock, ancestry, authority))
    assert lock['fit'] == ancestry['fit'] == authority['fit'] and lock['ref'] == authority['reference']
    assert len(set(lock['fit'] + lock['ref'])) == 100
    assert SHA(PAIR.WORDS) in ancestry['sources'].values()
    codec = PAIR.med.baseline.table(PAIR.WORDS)
    assert len(codec[1]) == 1280
    assets = {k: SHA(METRIC.cover.ASSET / k) for k in lock['feature_assets']}
    assert assets == lock['feature_assets']
    for key in ('identity', 'flow_seed', 'constraint_seed'):
        assert len({row[key] for keys in lock['panels'].values() for row in keys}) == 24
    return lock, codec, assets


def native_archives(lock, bindings):
    result = {}
    for panel, keys in lock['panels'].items():
        for seed in SEEDS:
            for name, power in POWERS.items():
                path, _, parent = bands.archive_paths(lock, panel, power, seed, 'bpe')
                meta = READ(path.with_suffix('.json'))
                assert SHA(path) == meta['sha256'] and meta['attempted'] == 12 and meta['steps'] == STEPS
                assert parent == meta['checkpoint_sha256'] == bindings[f'{seed}-{name}']['checkpoint_sha256']
                assert all(row['failure'] is None and all(row[k] == v for k, v in key.items())
                           for key, row in zip(keys, meta['rows'], strict=True))
                result[f'{panel}-{seed}-{name}'] = {'path': str(path), 'sha256': meta['sha256'],
                    'receipt_sha256': SHA(path.with_suffix('.json'))}
    return result


def one_request(models, key, words, codec, reach):
    observer = FlowObserver(models)
    extras, timing = {}, {}
    endpoint = PAIR.bpe_endpoint(words, codec, reach, key, extras)
    started = perf_counter()
    active_cpu = process_time()
    with patch.object(shards, 'torch', observer):
        status, ids, free, rgb = shards.generate(observer, words, None, [key], timings=timing, endpoint=endpoint)[0]
    if status['failure'] is not None:
        raise ValueError(status['failure'])
    assert len(observer.masks) == STEPS and observer.masks[-1].all()
    assert ids.shape == free.shape == extras['reach_ids'].shape == (key['bpe_length'],)
    assert rgb.shape == extras['reach_rgb'].shape == (32, 32, 3) and rgb.dtype == np.uint8
    payload = observer.boundary | {'final_rng': observer.generator.get_state().numpy().copy(),
        'masks': np.stack(observer.masks), 'exact_ids': ids, 'free_ids': free, 'reach_ids': extras['reach_ids'],
        'exact_rgb': rgb, 'reach_rgb': extras['reach_rgb']}
    decoded = 3072 if status['free_bytes'] == 3072 else None
    if decoded is not None:
        payload['free_rgb'] = PAIR.exact.decode(words, free)
    timing.update(elapsed_seconds=perf_counter() - started, process_seconds=process_time() - active_cpu,
                  first_half_path_s=observer.ticks[MIDPOINT] - observer.ticks[0],
                  first_half_conv_flop=observer.conv[0], second_half_conv_flop=observer.conv[1],
                  first_half_model_s=sum(observer.forward[:MIDPOINT]), second_half_model_s=sum(observer.forward[MIDPOINT:]),
                  reach_constraint_s=extras['reach_seconds'])
    row = status | {'negative_log_mass': extras['negative_log_mass'], 'score_sha256': extras['score_sha256'],
        'exact_rgb_sha256': PAIR.med.hash_array(rgb), 'reach_rgb_sha256': PAIR.med.hash_array(payload['reach_rgb']),
        'free_exact': decoded is not None, 'exact_free_changed': int(np.count_nonzero(ids != free)),
        'exact_reach_changed': int(np.count_nonzero(ids != extras['reach_ids'])), 'timing': timing}
    return payload, row


def native_match(payload, row, source, archive_row, i):
    for here, original in (('exact_ids', 'ids'), ('free_ids', 'free'), ('reach_ids', 'reach_ids'),
                           ('exact_rgb', 'bpe'), ('reach_rgb', 'reach_rgb')):
        np.testing.assert_array_equal(payload[here], source[f'{original}_{i:02}'])
    assert row['score_sha256'] == archive_row['score_sha256'] and row['free_bytes'] == archive_row['free_bytes']
    assert row['negative_log_mass'] == archive_row['negative_log_mass']


def write_cell(out, panel, seed, cell, models, keys, codec, binding):
    pick = tuple(models[seed, k] for k in cell)
    words = codec[1]
    reach = shards.pilot.reachability(np.array(list(map(len, words))), max(k['bpe_length'] for k in keys))
    arrays, rows = {}, []
    original = np.load(binding['path'], allow_pickle=False) if binding else None
    archive = READ(Path(binding['path']).with_suffix('.json')) if binding else None
    try:
        for i, key in enumerate(keys):
            try:
                payload, row = one_request(pick, key, words, codec, reach)
                if binding:
                    native_match(payload, row, original, archive['rows'][i], i)
                arrays.update({f'{k}_{i:02}': a for k, a in payload.items()})
            except (ValueError, AssertionError) as error:
                row = {'failure': type(error).__name__ + ': ' + str(error)}
            rows.append(key | row)
    finally:
        if original is not None:
            original.close()
    path = out / f'{panel}-{seed}-{cell}.npz'
    np.savez_compressed(path, **arrays)
    passed = sum(row['failure'] is None for row in rows)
    SAVE(path.with_suffix('.json'), {'panel': panel, 'seed': seed, 'cell': cell, 'attempted': len(keys),
                                     'valid': passed, 'sha256': SHA(path), 'rows': rows})
    print(f'{panel} {seed} {cell}: {passed}/{len(keys)}', flush=True)
    return passed == len(keys)


def sample(out):
    original, codec, assets = dimensions()
    models, bindings = load_models(original)
    old = native_archives(original, bindings)
    measures = bands.ROOT / 'run-r01'
    prior_report = READ(measures / 'report.json')
    facts = READ(measures / 'lock.json')
    assert prior_report['lock_sha256'] == SHA(measures / 'lock.json') and not prior_report['formal_or_sealed_read']
    assert facts['references'] == original['ref']
    for panel in PANELS:
        assert facts['identities'][f'budget-{panel}'] == {r['identity']: r['flow_seed'] for r in original['panels'][panel]}
        for suffix in ('features.npz', '.json'):
            name = f'budget-{panel}' + ('-' if suffix[0] != '.' else '') + suffix
            assert prior_report['outputs'][name] == SHA(measures / name)
    out.mkdir(exist_ok=False)
    SAVE(out / 'lock.json', {'source_lock_sha256': SHA(SOURCE / 'lock.json'), 'archive': old,
        'protocol_sha256': SHA(ROOT / 'protocol.md'), 'code_sha256': SHA(Path(__file__)),
        'native_sampler_sha256': SHA(Path(shards.__file__)), 'endpoint_sha256': SHA(Path(PAIR.__file__)),
        'checkpoints': bindings, 'vocabulary_sha256': SHA(PAIR.WORDS), 'feature_assets': assets,
        'panels': original['panels'], 'fit': original['fit'], 'references': original['ref'],
        'band_report_sha256': SHA(measures / 'report.json'), 'formal_or_sealed_read': False, 'training_updates': 0})
    for cells in (CELLS[:2], CELLS[2:]):
        results = [write_cell(out, panel, seed, cell, models, original['panels'][panel], codec,
                              old.get(f'{panel}-{seed}-{cell[0]}') if cell[0] == cell[1] else None)
                   for panel in PANELS for seed in SEEDS for cell in cells]
        assert all(results), 'Incomplete native replay or switch; see original attempt manifests'


def sample_readback(out, lock, panel, seed):
    files, rows = {}, {}
    for cell in CELLS:
        path = out / f'{panel}-{seed}-{cell}.npz'
        meta = READ(path.with_suffix('.json'))
        assert SHA(path) == meta['sha256'] and meta['valid'] == meta['attempted'] == 12
        rows[cell] = meta['rows']
        with np.load(path, allow_pickle=False) as archive:
            files[cell] = dict(archive)
    images, metrics = {}, {}
    for cell, file in files.items():
        same_prefix = files[cell[0] * 2]
        negative = files['LL']
        for i, key in enumerate(lock['panels'][panel]):
            assert all(rows[cell][i][k] == v for k, v in key.items())
            for name in ('initial_ids', 'initial_rng', 'masks', 'final_rng'):
                np.testing.assert_array_equal(file[f'{name}_{i:02}'], negative[f'{name}_{i:02}'])
            for name in ('midpoint_ids', 'midpoint_rng'):
                np.testing.assert_array_equal(file[f'{name}_{i:02}'], same_prefix[f'{name}_{i:02}'])
        metrics[cell] = np.column_stack([[row[k] for row in rows[cell]] for k in
            ('free_bytes', 'negative_log_mass', 'exact_free_changed', 'exact_reach_changed')])
        images[cell] = {kind: np.stack([file[f'{kind}_rgb_{i:02}'] for i in range(12)]) for kind in ('exact', 'reach')}
    return images, metrics, rows


EFFECTS = {'front': (-.5, .5, -.5, .5), 'back': (-.5, .5, .5, -.5),
           'interaction': (1, 1, -1, -1), 'native_high_low': (-1, 1, 0, 0),
           'switch_after_low': (-1, 0, 1, 0), 'switch_after_high': (0, -1, 0, 1),
           'mixed_minus_native': (-.5, -.5, .5, .5)}
STATS = ('free_bytes', 'negative_log_mass', 'exact_free_changed', 'exact_reach_changed')


def assess(cells):
    assert len(cells) == 2
    series = {key: np.stack([sum(c * row[cell] for c, cell in zip(w, CELLS, strict=True)) for row in cells])
              for key, w in EFFECTS.items()}
    np.testing.assert_allclose(series['native_high_low'], series['front'] + series['back'], atol=1e-12, rtol=0)
    np.testing.assert_allclose(series['interaction'], -2 * series['mixed_minus_native'], atol=1e-12, rtol=0)
    return {label: {'mean': bands.get_summary(v.mean(0)),
                    'seeds': dict(zip(SEEDS, map(bands.get_summary, v), strict=True)),
                    'leave_class_points': v.mean(0)[2000:].tolist()} for label, v in series.items()}


def score_panel(out, panel, lock, labels, reference, model, proc):
    old = bands.ROOT / 'run-r01'
    historic = READ(old / f'budget-{panel}.json')['score_points']
    rgb = {kind: bands.split(reference)[kind] for kind in ('rgb', 'low', 'detail')}
    ref = {k: METRIC.cover.features(a, model, proc) for k, a in rgb.items()}
    g, r = bands.weight_arrays(labels, panel)
    scores = {k: [] for k in CHANNELS}
    diagnostics = {k: [] for k in STATS}
    exported, all_rows, raw = {}, {}, {}
    for seed in SEEDS:
        images, metrics, rows = sample_readback(out, lock, panel, seed)
        all_rows[seed] = rows
        for kind in STATS:
            i = STATS.index(kind)
            diagnostics[kind].append({cell: g @ vector[:, i] / g.sum(1) for cell, vector in metrics.items()})
        for path in ('exact', 'reach'):
            for name in ('rgb', 'low', 'detail'):
                view = f'{path}-{name}'
                vectors = {k: METRIC.cover.features(bands.split(v[path])[name], model, proc) for k, v in images.items()}
                exported.update({f'{view}__{seed}__{k}': a for k, a in vectors.items()})
                value = {k: bands.score(a, ref[name], g, r) for k, a in vectors.items()}
                old_tag = 'bpe' if path == 'exact' else 'reach'
                for phase in POWERS:
                    archive_point = historic[name][f'{POWERS[phase]}-{seed}-{old_tag}']
                    assert abs(value[phase * 2][0] - archive_point) < 1e-5
                scores[view].append(value)
        with np.load(old / f'budget-{panel}-features.npz', allow_pickle=False) as archive:
            for name, features in ref.items():
                np.testing.assert_array_equal(archive[f'{name}__reference'], features)
                raw.setdefault(name, []).append({k: bands.score(archive[f'{name}__{p}-{seed}-raw'], features, g, r)
                                                for k, p in POWERS.items()})
                exported.update({f'{name}__raw__{seed}__{k}': archive[f'{name}__{p}-{seed}-raw'] for k, p in POWERS.items()})
    results = {view: assess(cells) for view, cells in scores.items()}
    for view, cells in scores.items():
        band = view.split('-')[1]
        raw_change = np.stack([row['H'] - row['L'] for row in raw[band]]).mean(0)
        relative = np.stack([row['HH'] - row['LL'] for row in cells]).mean(0) - raw_change
        results[view].update(raw_high_low=bands.get_summary(raw_change), relative_high_low=bands.get_summary(relative))
    times = {}
    for cell in CELLS:
        rows = [row for seed in SEEDS for row in all_rows[seed][cell]]
        times[cell] = {'attempted': len(rows), 'valid_both_constraints': len(rows),
                       'free_exact': sum(row['free_exact'] for row in rows),
                       'absolute_free_error': float(np.mean([abs(row['free_bytes']-3072) for row in rows])),
                       'timing_sum': {k: sum(row['timing'][k] for row in rows) for k in rows[0]['timing']}}
    np.savez_compressed(out / f'{panel}-features.npz', g=g, r=r, labels=labels,
                        **{f'{k}__reference': a for k, a in ref.items()}, **exported)
    return {'comparisons': results, 'endpoint_effects': {name: assess(cells) for name, cells in diagnostics.items()},
            'points': {view: {s: {k: float(v[0]) for k, v in x.items()} for s, x in zip(SEEDS, cells, strict=True)}
                       for view, cells in scores.items()}, 'cell_receipts': times}


def evaluate(out):
    lock = READ(out / 'lock.json')
    assert not lock['formal_or_sealed_read'] and SHA(ROOT / 'protocol.md') == lock['protocol_sha256']
    assert SHA(Path(__file__)) == lock['code_sha256']
    assert SHA(bands.ROOT / 'run-r01' / 'report.json') == lock['band_report_sha256']
    assert all(SHA(METRIC.cover.ASSET / k) == v for k, v in lock['feature_assets'].items())
    role = READ(PAIR.LOW / 'protocol.json')
    with np.load(PAIR.LOW / 'inputs.npz', allow_pickle=False) as source:
        reference = source['reference']
    assert list(map(PAIR.med.hash_array, reference)) == lock['references']
    asset = str(METRIC.cover.ASSET)
    model = METRIC.ViTForImageClassification.from_pretrained(asset, local_files_only=True).eval()
    processor = METRIC.ViTImageProcessor.from_pretrained(asset, local_files_only=True)
    results = {}
    for panel in PANELS:
        results[panel] = score_panel(out, panel, lock, np.array(role['labels']), reference, model, processor)
        print('Scored complete RGB8 and fixed bands', panel, flush=True)
    decisions = {view: {label: bands.direction(*(results[p]['comparisons'][view][label] for p in PANELS))
                        for label in EFFECTS} for view in CHANNELS}
    SAVE(out / 'report.json', {'panels': results, 'decisions': decisions, 'lock_sha256': SHA(out / 'lock.json'),
        'sizing': {k: SHA(p) for p in out.iterdir() if p.is_file() for k in (p.name,)},
        'formal_or_sealed_read': False, 'new_training_updates': 0, 'midpoint_states_and_common_rng_verified': True})


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('sample', 'score'))
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    {'sample': sample, 'score': evaluate}[args.phase](args.out)
