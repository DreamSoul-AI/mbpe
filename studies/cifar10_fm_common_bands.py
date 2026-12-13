"""Re-score frozen CIFAR-10 endpoints under a common 2x2 band split."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import psutil
import torch

import cifar10_fm_med_bpe_budget40 as budget
import cifar10_fm_med_marginal as marginal


ROOT = Path('tmp/2026-12-10-cifar-fm-common-bands')
MARGINAL = marginal.ROOT / 'run-r01'
BUDGET = budget.ROOT / 'run-r01'
SEEDS = budget.SEEDS
PANELS = ('main', 'supplement')
VIEWS = ('rgb', 'low', 'detail', 'low_floor', 'detail_floor')
METRIC = marginal.pair.base.metric
READ, SAVE, SHA = budget.READ, budget.SAVE, budget.SHA
PHYSICAL = marginal.METRICS


def split(rgb):
    assert rgb.dtype == np.uint8 and rgb.shape[1:] == (32, 32, 3)
    byte = rgb.astype(np.int16)
    block = byte.reshape(-1, 16, 2, 16, 2, 3).sum(axis=(2, 4), dtype=np.int16)
    low = block.repeat(2, axis=1).repeat(2, axis=2)
    detail = 4 * byte - low
    np.testing.assert_array_equal(low + detail, 4 * byte)
    assert not detail.reshape(-1, 16, 2, 16, 2, 3).sum(axis=(2, 4)).any()
    mapped = (byte, (low + 2) // 4, (1024 + detail + 4) // 8, low // 4, (1024 + detail) // 8)
    assert all(array.min() >= 0 and array.max() <= 255 for array in mapped)
    assert all(np.max(np.abs(a-b)) <= 1 for a, b in zip(mapped[1:3], mapped[3:5], strict=True))
    return {k: a.astype(np.uint8) for k, a in zip(VIEWS, mapped, strict=True)}


def controls():
    y, x = np.mgrid[:32, :32]
    i = np.arange(20)[:, None, None, None]
    channels = np.array([-18, 4, 14])
    low = 66 + 3 * (y // 2) + 3 * (x // 2)
    box = low[None, :, :, None] + i * 2 + channels
    phase = (1 - 2 * ((x+y) % 2))[None, :, :, None]
    strength = 18 + i % 7
    gradient = 2 * (x // 2 - 7) + 2 * (y // 2 - 7)
    data = {'reference': box, 'gradient': box + gradient[None, :, :, None],
            'checker': box + strength * phase,
            'chroma_checker': box + strength * phase * np.array([1, -1, 0])}
    assert all(a.min() >= 0 and a.max() <= 255 for a in data.values())
    data = {k: split(a.astype(np.uint8)) for k, a in data.items()}
    np.testing.assert_array_equal(data['gradient']['detail'], data['reference']['detail'])
    for k in ('checker', 'chroma_checker'):
        np.testing.assert_array_equal(data[k]['low'], data['reference']['low'])
    return data


def archive_paths(lock, panel, power, seed, arm):
    if panel == 'main' and arm != 'bpe':
        parent = lock['known'][f'{power}-{seed}-{arm}']
        return Path(parent['sample']), parent['sample_sha256'], None
    if arm == 'bpe':
        origin = budget.PRIOR if power == 38 else BUDGET
        parent = READ(origin / 'train' / f'{power}-{seed}-bpe.json')['checkpoint_sha256']
    else:
        parent = lock['known'][f'{power}-{seed}-{arm}']['checkpoint_sha256']
    folder = BUDGET / panel if panel == 'supplement' or power == 40 else budget.PRIOR / 'samples'
    return folder / f'{power}-{seed}-{arm}.npz', None, parent


def budget_images(path, identities, arm, words, data_sha, parent):
    meta = READ(path.with_suffix('.json'))
    actual_sha = SHA(path)
    assert actual_sha in meta.values() and (data_sha is None or data_sha == actual_sha)
    assert parent is None or meta.get('checkpoint_sha256') == parent
    rows = meta['rows']
    assert meta['attempted'] == len(rows) == len(identities) == 12 and meta['steps'] == 16
    images = {'bpe': [], 'reach': []} if arm == 'bpe' else {arm: []}
    med = budget.pair.med
    with np.load(path, allow_pickle=False) as data:
        for i, (row, key) in enumerate(zip(rows, identities, strict=True)):
            keys = key if arm == 'bpe' else ('identity', 'flow_seed')
            assert all(row[k] == key[k] for k in keys) and row['failure'] is None
            if arm == 'bpe':
                for tag, token, pixel, digest in (('bpe', 'ids', 'bpe', row.get('exact_sha256', row.get('rgb_sha256'))),
                                                   ('reach', 'reach_ids', 'reach_rgb', row['reach_sha256'])):
                    ids = data[f'{token}_{i:02}']
                    assert len(ids) == key['bpe_length'] and ids.min() >= 0 and ids.max() < len(words)
                    expanded = b''.join(words[j] for j in ids)
                    assert len(expanded) == 3072
                    rgb = med.offset_inverse(np.frombuffer(expanded, dtype=np.uint8), 32, 32)
                    np.testing.assert_array_equal(rgb, data[f'{pixel}_{i:02}'])
                    assert med.hash_array(rgb) == digest
                    images[tag].append(rgb)
            else:
                ids = data[f'ids_{i:02}']
                assert len(ids) == row['free_bytes'] == 3072 and ids.min() >= 0 and ids.max() <= 255
                rgb = med.restore(med.offset_inverse(ids.astype(np.uint8), 32, 32), arm)
                name = f'rgb_{i:02}' if f'rgb_{i:02}' in data else f'{arm}_{i:02}'
                np.testing.assert_array_equal(rgb, data[name])
                assert med.hash_array(rgb) == row['rgb_sha256']
                images[arm].append(rgb)
    return {k: np.stack(v) for k, v in images.items()}


def inputs():
    mlock = marginal.locked(MARGINAL)
    block = budget.locked(BUDGET)
    assert mlock['fit'] == block['fit'] and mlock['reference'] == block['ref']
    assert len(set(mlock['fit'] + mlock['reference'])) == 100
    assert mlock['feature_assets'] == block['feature_assets']
    original = marginal.factor.low / 'inputs.npz'
    with np.load(original, allow_pickle=False) as data:
        reference = data['reference']
    assert list(map(budget.pair.med.hash_array, reference)) == mlock['reference']
    labels = np.array(mlock['labels'])
    assert np.array_equal(np.bincount(labels), np.full(10, 2))
    words_path = budget.pair.WORDS
    prior = READ(budget.PRIOR / 'inputs-lock.json')
    assert SHA(words_path) in prior['sources'].values()
    words = budget.pair.med.baseline.table(words_path)[1]
    assert len(words) == 1280
    sources = [Path(__file__), ROOT / 'protocol.md', original, words_path,
               MARGINAL / 'lock.json', MARGINAL / 'report.json', BUDGET / 'lock.json', BUDGET / 'report.json']
    panels = {}
    for panel in PANELS:
        mkeys, bkeys = mlock['panels'][panel], block['panels'][panel]
        med_images, curve = {}, {}
        for arm in marginal.ARMS:
            stems = [f'iid-{arm}'] + [f'{seed}-{arm}-{mode}' for seed in SEEDS for mode in ('natural', 'shuffle')]
            for stem in stems:
                path = MARGINAL / panel / f'{stem}.npz'
                sources.extend((path, path.with_suffix('.json')))
                image, direct = marginal.read_group(MARGINAL, panel, stem, mkeys)
                med_images[stem] = image
                if direct is not None:
                    med_images['iid-direct'] = direct
        for power in (38, 40):
            for seed in SEEDS:
                for arm in ('raw', 'bpe', 'med'):
                    path, digest, parent = archive_paths(block, panel, power, seed, arm)
                    sources.extend((path, path.with_suffix('.json')))
                    for tag, rgb in budget_images(path, bkeys, arm, words, digest, parent).items():
                        curve[f'{power}-{seed}-{tag}'] = rgb
        panels[panel] = {'marginal': med_images, 'budget': curve}
    locks = {f'{family}-{panel}': dict((r['identity'], r['flow_seed']) for r in source['panels'][panel])
             for family, source in (('marginal', mlock), ('budget', block)) for panel in PANELS}
    for family in ('marginal', 'budget'):
        assert set(locks[f'{family}-main']).isdisjoint(locks[f'{family}-supplement'])
    assets = METRIC.cover.ASSET
    for filename, digest in mlock['feature_assets'].items():
        path = assets / filename
        assert SHA(path) == digest
        sources.append(path)
    return reference, labels, panels, {'sources': {str(p): SHA(p) for p in sources}, 'identities': locks,
                                      'fit': mlock['fit'], 'references': mlock['reference'],
                                      'formal_or_sealed_read': False, 'training_updates': 0}


def definitions(family):
    axes = []
    for seed in SEEDS:
        if family == 'marginal':
            for arm in ('raw', 'spatial'):
                natural = f'{seed}-{arm}-natural'
                axes.extend(((f'{arm}-natural-iid', {natural: 1, f'iid-{arm}': -1}),
                             (f'{arm}-natural-shuffle', {natural: 1, f'{seed}-{arm}-shuffle': -1})))
            for mode in ('natural', 'shuffle', 'iid'):
                arms = [f'iid-{a}' if mode == 'iid' else f'{seed}-{a}-{mode}' for a in ('spatial', 'raw')]
                axes.append((f'{mode}-med-raw', {arms[0]: 1, arms[1]: -1}))
            axes.append(('iid-inverse-direct', {'iid-spatial': 1, 'iid-direct': -1}))
        else:
            for arm in ('bpe', 'med', 'reach'):
                axes.extend((f'{power}-{arm}-raw', {f'{power}-{seed}-{arm}': 1, f'{power}-{seed}-raw': -1})
                            for power in (38, 40))
                axes.append((f'did-{arm}-raw', {f'40-{seed}-{arm}': 1, f'40-{seed}-raw': -1,
                                                f'38-{seed}-{arm}': -1, f'38-{seed}-raw': 1}))
            axes.extend((f'{power}-bpe-med', {f'{power}-{seed}-bpe': 1, f'{power}-{seed}-med': -1})
                        for power in (38, 40))
    return {label: [weights for name, weights in axes if name == label] for label, _ in axes}


def score(features, ref, g, r):
    return METRIC.Decomposition(features, ref, ref).evaluate(g, r, unbiased=True)[:, 0]


def get_summary(values):
    return marginal.pair.base.summarize(float(values[0]), values[1:2000])


def contrast(values, weights):
    seedwise = np.stack([sum(coef * values[key] for key, coef in w.items()) for w in weights])
    mean = seedwise.mean(axis=0)
    reverse = np.stack([sum(-coef * values[key] for key, coef in w.items()) for w in weights])
    np.testing.assert_array_equal(seedwise, -reverse)
    return {'mean': get_summary(mean), 'seeds': dict(zip(SEEDS, map(get_summary, seedwise), strict=True)),
            'leave_class_points': mean[2000:].tolist()}


def kernels(data, ref):
    return METRIC.kernel(data, data), METRIC.kernel(data, ref)


def quantization(primary, alternate, weights, g, r):
    ref, changed_ref = primary['reference'], alternate['reference']
    bounds = {}
    for key in primary.keys() - {'reference'}:
        gg, gr = kernels(primary[key], ref)
        gga, gra = kernels(alternate[key], changed_ref)
        bounds[key] = (np.abs(gga - gg), np.abs(gra - gr))
    # Each contrast sums to zero, hence the shared reference diagonal cancels.
    g, r = g[:2000], r[:2000]
    n, m = g.sum(1), r.sum(1)
    possible = {k: (((g @ a) * g).sum(1) - g @ a.diagonal())/(n*(n-1)) +
                   2*((g @ b) * r).sum(1)/(n*m) for k, (a, b) in bounds.items()}
    return np.mean([sum(abs(c) * possible[key] for key, c in row.items()) for row in weights], axis=0)


def weight_arrays(labels, panel):
    rng = np.random.default_rng(291210841 + PANELS.index(panel))
    g = np.vstack((np.ones((1, 12)), METRIC.frequencies(rng, np.zeros(12), 1999), np.ones((10, 12))))
    r = np.vstack((np.ones((1, 20)), METRIC.frequencies(rng, labels, 1999),
                   np.not_equal(np.arange(10)[:, None], labels[None, :])))
    return g, r


def feature_splits(images, extract):
    return {view: extract(array) for view, array in split(images).items()}


def check_replayed(family, panel, values):
    if family == 'marginal':
        old = READ(MARGINAL / 'report.json')['panels'][panel]['all_points_mmd2']
        old = {k.replace('_', '-') if not k.endswith('_iid') else 'iid-' + k[:-4]: v for k, v in old.items()}
        old['iid-direct'] = old.pop('iid-med-direct')
    else:
        old = READ(BUDGET / 'report.json')['panels'][panel]['points']
    error = max(abs(x[0] - old[k]) for k, x in values.items())
    assert error <= 1e-5, (family, panel, error)
    return error


def measure_panel(groups, reference, labels, family, panel, extract, out):
    g, r = weight_arrays(labels, panel)
    features = {view: {'reference': f} for view, f in reference['features'].items()}
    pixel_stats = {view: {'reference': marginal.physical(reference['pixels'][view])} for view in ('rgb', 'detail')}
    hashed = {}
    for group, images in groups.items():
        hashed[group] = [budget.pair.med.hash_array(a) for a in images]
        split_images = split(images)
        for view, data in split_images.items():
            features[view][group] = extract(data)
            if view in pixel_stats:
                pixel_stats[view][group] = marginal.physical(data)
    weights = definitions(family)
    comparisons, scores, gaps, bounds = {}, {}, {}, {}
    for view, parts in features.items():
        values = {key: score(x, parts['reference'], g, r) for key, x in parts.items() if key != 'reference'}
        comparisons[view] = {label: contrast(values, w) for label, w in weights.items()}
        scores[view] = values
    for view, parts in pixel_stats.items():
        ref_means = r @ parts['reference'] / r.sum(1, keepdims=True)
        group_means = {k: g @ a / g.sum(1, keepdims=True) for k, a in parts.items() if k != 'reference'}
        distance = {k: np.abs(a - ref_means) for k, a in group_means.items()}
        observables = {name: {k: a[:, i] for k, a in distance.items()} for i, name in enumerate(PHYSICAL)}
        observables['gradient-gap'] = {k: a[:, :2].mean(1) for k, a in distance.items()}
        observables['correlation-gap'] = {k: a[:, 3:].mean(1) for k, a in distance.items()}
        gaps[view] = {name: {label: contrast(v, w) for label, w in weights.items()} for name, v in observables.items()}
    for view in ('low', 'detail'):
        delta = {k: scores[f'{view}_floor'][k] - a for k, a in scores[view].items()}
        bounds[view] = {}
        for label, w in weights.items():
            effect = contrast(delta, w)
            bound = quantization(features[view], features[f'{view}_floor'], w, g, r)
            observed = np.abs(np.mean([sum(c * delta[k][:2000] for k, c in row.items()) for row in w], axis=0))
            assert np.all(observed <= bound + 1e-12)
            bounds[view][label] = {'difference': effect, 'bound_point': float(bound[0]),
                                   'bound_max_over_repeated_draws': float(bound.max())}
    np.savez_compressed(out / f'{family}-{panel}-features.npz', g=g, r=r, labels=labels,
                        **{f'{v}__{k}': a for v, parts in features.items() for k, a in parts.items()})
    np.savez_compressed(out / f'{family}-{panel}-physical.npz',
                        **{f'{v}__{k}': a for v, parts in pixel_stats.items() for k, a in parts.items()})
    replay_error = check_replayed(family, panel, scores['rgb'])
    record = {'comparisons': comparisons, 'quantization': bounds, 'gap_to_reference': gaps,
              'score_points': {v: {k: float(y[0]) for k, y in x.items()} for v, x in scores.items()},
              'definitions': weights, 'rgb_sha256': hashed, 'rgb_replay_max_error': replay_error,
              'generated_rgb8_count': sum(map(len, groups.values())), 'failure_count': 0}
    SAVE(out / f'{family}-{panel}.json', record)
    print(f'{family} {panel}: {record["generated_rgb8_count"]} RGB8, replay error {replay_error:.3g}', flush=True)
    return record


def measure_controls(out, extract):
    fixtures = controls()
    np.savez_compressed(out / 'controls-rgb8.npz', **{f'{k}__{v}': a for k, views in fixtures.items() for v, a in views.items()})
    data = {k: {v: extract(a) for v, a in views.items()} for k, views in fixtures.items()}
    summary = {}
    for view in VIEWS[:3]:
        ref = data['reference'][view]
        ref_gen = ref[:12]
        baseline = score(ref_gen, ref, np.ones((1, 12)), np.ones((1, 20)))[0]
        summary[view] = {}
        for name, groups in data.items():
            effect = score(groups[view][:12], ref, np.ones((1, 12)), np.ones((1, 20)))[0] - baseline
            summary[view][name] = float(effect)
    assert summary['detail']['gradient'] == 0
    assert summary['low']['checker'] == summary['low']['chroma_checker'] == 0
    assert summary['low']['gradient'] != 0 and summary['detail']['checker'] != 0 and summary['detail']['chroma_checker'] != 0
    return summary


def direction(a, b):
    points = [point['estimate'] for source in (a, b) for point in source['seeds'].values()]
    limits = [source['mean']['conditional_95_basic'] for source in (a, b)]
    if max(points) < 0 and max(band[1] for band in limits) < 0:
        return 'lower'
    if min(points) > 0 and min(band[0] for band in limits) > 0:
        return 'higher'
    if max(map(abs, points + sum(limits, []))) < .25:
        return 'equivalent_within_0.25'
    return 'unresolved'


def analyze(out):
    out.mkdir(exist_ok=False)
    reference, labels, panels, lock = inputs()
    SAVE(out / 'lock.json', lock)
    asset = str(METRIC.cover.ASSET)
    model = METRIC.ViTForImageClassification.from_pretrained(asset, local_files_only=True).eval()
    processor = METRIC.ViTImageProcessor.from_pretrained(asset, local_files_only=True)

    def extract(images):
        return METRIC.cover.features(images, model, processor)

    control = measure_controls(out, extract)
    ref = {'pixels': split(reference), 'features': feature_splits(reference, extract)}
    emitted = {family: {} for family in ('marginal', 'budget')}
    for panel, families in panels.items():
        for family, groups in families.items():
            emitted[family][panel] = measure_panel(groups, ref, labels, family, panel, extract, out)
    decisions = {}
    for family, paired in emitted.items():
        a, b = (paired[p]['comparisons'] for p in PANELS)
        decisions[family] = {label: {view: direction(a[view][label], b[view][label]) for view in VIEWS[:3]}
                             for label in a['rgb']}
    SAVE(out / 'report.json', {'decisions': decisions, 'controls_mmd2_difference': control,
                               'lock_sha256': SHA(out / 'lock.json'), 'formal_or_sealed_read': False,
                               'outputs': {p.name: SHA(p) for p in out.iterdir() if p.is_file()}})


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    analyze(args.out)
