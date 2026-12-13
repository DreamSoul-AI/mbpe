"""Diagnose fixed latent codecs using balanced cross-image coordinate permutations."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import psutil
import torch
from transformers import ViTForImageClassification, ViTImageProcessor

from cifar10_fm_blind_decision import frequencies, kernel
from cifar10_fm_bpe212_delivery import sample_pixels
from cifar10_fm_common_bands import controls, split
from cifar10_fm_five_budget_quality import ASSET, FROZEN, ROOT, features, mmd
from cifar10_fm_five_exclusive38 import CODECS, codec_model, decoded
from cifar10_fm_first_budget_support import ARCHIVE, read_panel, rgb_hash
from cifar10_fm_length_template import save
from cifar10_fm_cost_ledger import read, sha


FAMILIES = ('vae', 'vq')
N, SIDE = 12, 8
SEEDS = tuple(range(2120401, 2120407))
TREATMENTS = {'position': 1, 'block': 2}
PARENT = ROOT / '2026-12-12-cifar-bpe212-delivery/run-r01'
HERE = ROOT / '2026-12-12-cifar-latent-shuffle'
BOOT_SEED = 291203047


def cycle(rng):
    order = rng.permutation(N)
    results = np.empty(N, dtype=np.int64)
    results[order] = np.roll(order, -1)
    return results


def donor_grid(seed, width):
    rng = np.random.default_rng(seed)
    slots = np.array([cycle(rng) for _ in range((SIDE // width)**2)])
    tiles = slots.T.reshape(N, SIDE // width, SIDE // width)
    return tiles.repeat(width, axis=1).repeat(width, axis=2)


def delete_donor(mapping, omitted):
    keep = np.arange(N) != omitted
    retained = mapping[keep]
    return np.where(retained == omitted, mapping[omitted][None], retained), np.flatnonzero(keep)


def margins(mapping, slots, block):
    np.testing.assert_array_equal(np.sort(mapping, axis=0), np.broadcast_to(slots[:, None, None], mapping.shape))
    assert np.all(mapping != slots[:, None, None])
    if block > 1:
        stable = mapping[:, ::block, ::block].repeat(block, axis=1).repeat(block, axis=2)
        np.testing.assert_array_equal(mapping, stable)


def transplant(latent, mapping):
    y, x = np.ogrid[:SIDE, :SIDE]
    return latent[mapping, y, x]


def native_decode(family, module, grid):
    results = []
    for item in grid:
        payload = item.transpose(2, 0, 1).copy().reshape(1, -1)
        result = decoded(family, payload, module)
        assert result.shape == (1, 32, 32, 3) and result.dtype == np.uint8
        results.append(result[0])
    return np.stack(results)


def original_noise(family, roster):
    values = []
    for row in roster:
        rng = torch.Generator(device='cpu').manual_seed(row['flow_seed'])
        if family == 'vae':
            value = torch.randn((1, 16 * SIDE**2), generator=rng).reshape(16, SIDE, SIDE).permute(1, 2, 0)
        else:
            value = torch.randint(128, (1, SIDE**2), generator=rng).reshape(SIDE, SIDE, 1)
        values.append(value.numpy())
    return np.stack(values)


def bound_latent(family, prior_rgb, roster):
    endpoint = ARCHIVE / family / 'endpoint.npz'
    summary = read(ARCHIVE / family / 'samples.json')
    cost = read(ARCHIVE / family / 'train.json')
    assert sha(ARCHIVE / family / 'flow.pt') == cost['flow_sha256']
    assert sha(endpoint) == summary['rgb_archive_sha256']
    assert summary['attempted'] == summary['successes'] == len(roster) == N
    assert summary['batch'] == 1 and summary['device'] == 'cpu'
    for actual, row, key in zip(prior_rgb, summary['rows'], roster, strict=True):
        assert all(row[k] == key[k] for k in ('identity', 'flow_seed'))
        assert row['steps'] == 16 and row['failure'] is None and row['rgb_sha256'] == rgb_hash(actual)
    with np.load(endpoint, allow_pickle=False) as src:
        np.testing.assert_array_equal(src['rgb'], prior_rgb)
        if family == 'vae':
            data = src['normalized']
            assert data.shape == (N, 1024) and data.dtype == np.float32
            data = data.reshape(N, 16, SIDE, SIDE).transpose(0, 2, 3, 1)
        else:
            data = src['codes']
            assert data.shape == (N, SIDE**2) and data.dtype == np.int64
            assert data.min() >= 0 and data.max() < 128
            data = data.reshape(N, SIDE, SIDE, 1)
    assert np.isfinite(data).all()
    return data, {'endpoint': str(endpoint), 'endpoint_sha256': sha(endpoint), 'codec': str(CODECS[family]),
                  'codec_sha256': sha(CODECS[family]), 'checkpoint_sha256': cost['flow_sha256']}


def relationships(latent, edited, mapping, slots, block):
    # A donor match measures the retained original adjacency, even when VQ
    # assigns the same code to distinct donors.
    joins, boundary = [], []
    for axis in (1, 2):
        first = [slice(None)] * 3
        second = first.copy()
        first[axis], second[axis] = slice(None, -1), slice(1, None)
        same = mapping[tuple(first)] == mapping[tuple(second)]
        joins.append(same.ravel())
        boundary.append(np.take(same, np.arange(block - 1, SIDE - 1, block), axis=axis).ravel())
    source = latent[slots]
    neighbors = np.concatenate(joins)
    return {'same_donor_neighbor': float(neighbors.mean()),
            'same_donor_across_boundaries': float(np.concatenate(boundary).mean()),
            'unchanged_site_value': float((edited == source).all(axis=-1).mean())}


def copy_checks(rgb, original, seen_fit):
    left = rgb.reshape(len(rgb), -1).astype(np.int16)
    right = original.reshape(len(original), -1).astype(np.int16)
    mad = np.abs(left[:, None] - right[None]).mean(axis=-1)
    return {'nearest_original_rgb_mad': mad.min(axis=1).tolist(),
            'exact_original_pixel_copy': (mad.min(axis=1) == 0).tolist(),
            'exact_source_fit_or_seen_rgb_hash': [rgb_hash(im) in seen_fit for im in rgb]}


@torch.inference_mode()
def make_panel(out):
    primary, _, reference, labels, _, roster, _ = read_panel()
    bpe, binding = sample_pixels(PARENT, 212, roster)
    assert read(PARENT / 'cost.json')['in_five_percent_band']
    inputs = read(FROZEN)['roles']
    seen_fit = set(inputs['fit'] + inputs['seen_diagnostic'])
    assert len(seen_fit) == 100 and len(roster) == N
    full = np.arange(N)
    trivial = np.broadcast_to(full[:, None, None], (N, SIDE, SIDE)).copy()
    whole = np.broadcast_to(cycle(np.random.default_rng(SEEDS[0]))[:, None, None], trivial.shape).copy()
    all_maps = {mode: [donor_grid(seed, size) for seed in SEEDS] for mode, size in TREATMENTS.items()}
    images = {'reference': reference, 'raw': primary['raw'], 'bpe': bpe}
    dataset = {}
    for family in FAMILIES:
        original = primary[family]
        latent, source = bound_latent(family, original, roster)
        module = codec_model(family)
        cases = {}

        def capture(name, lat, mapping, kept, validated):
            began = perf_counter()
            rgb = native_decode(family, module, lat)
            key = f'{family}__{name}'
            images.update({key + '__rgb': rgb, key + '__latent': lat})
            if mapping is not None:
                images[key + '__donor'] = mapping
            pixel_audit = copy_checks(rgb, original, seen_fit)
            cases[name] = {'attempted': len(kept), 'valid': len(rgb), 'slots': kept.tolist(),
                'b1_decode_wall_s': perf_counter() - began, 'rgb_sha256': list(map(rgb_hash, rgb)),
                'mixing': validated, 'copy': pixel_audit}
            return rgb

        np.testing.assert_array_equal(capture('original', latent, trivial, full, None), original)
        margins(whole, full, SIDE)
        shuffled = capture('whole', transplant(latent, whole), whole, full, None)
        np.testing.assert_array_equal(shuffled, original[whole[:, 0, 0]])
        capture('noise', original_noise(family, roster), None, full, None)
        for mode, width in TREATMENTS.items():
            for i, mapping in enumerate(all_maps[mode]):
                margins(mapping, full, width)
                changed = transplant(latent, mapping)
                capture(f'{mode}_s{i}', changed, mapping, full, relationships(latent, changed, mapping, full, width))
            initial = all_maps[mode][0]
            for omitted in full:
                mapping, keep = delete_donor(initial, omitted)
                margins(mapping, keep, width)
                changed = transplant(latent, mapping)
                capture(f'{mode}_drop{omitted:02}', changed, mapping, keep,
                        relationships(latent, changed, mapping, keep, width))
        dataset[family] = {'source': source, 'cases': cases, 'ndhwc_shape': list(latent.shape),
                           'dtype': str(latent.dtype), 'distinct_codec_values': family == 'vq' and int(np.unique(latent).size)}
    target = out / 'panel.npz'
    with target.open('xb') as stream:
        np.savez_compressed(stream, **images)
    save(out / 'decode.json', {'data': dataset, 'panel_sha256': sha(target), 'roster': roster,
        'draw_seeds': list(SEEDS), 'main_draw': 0, 'reference_ids': list(map(rgb_hash, reference)),
        'reference_labels': labels.tolist(), 'bpe_checkpoint_sha256': binding['checkpoint_sha256'],
        'original_and_entire_donor_permutation_bit_exact': True, 'decoder_device': 'cpu',
        'decoder_batch': 1, 'new_training': 0, 'formal_data_read': False,
        'protocol_sha256': sha(HERE / 'protocol.md')})
    print('Native CPU B1 decoder readback complete. Identity and whole-donor controls bit-exact.', flush=True)


class ScorePanel:
    def __init__(self, gallery, labels):
        self.gallery = gallery
        rng = np.random.default_rng(BOOT_SEED)
        self.resamples = frequencies(rng, labels, 999) / len(gallery)
        self.values = {}
        self.draws = {}

    def add(self, name, values):
        self.values[name] = mmd(values, self.gallery)
        mat = kernel(values, values)
        n = len(values)
        within = (mat.sum() - mat.trace()) / (n * (n - 1))
        self.draws[name] = within - 2 * self.resamples @ kernel(values, self.gallery).mean(axis=0)

    def contrast(self, weights):
        point = sum(weight * self.values[name] for name, weight in weights.items())
        draws = sum(weight * self.draws[name] for name, weight in weights.items())
        assert sum(weights.values()) == 0
        return {'effect': point, 'conditional_reference_basic95': (2 * point - np.quantile(draws, [.975, .025])).tolist()}


def gap(panel, family, observed, altered, anchor):
    original = f'{family}__{observed}'
    variant = f'{family}__{altered}'
    improvement = panel.contrast({anchor: 1, original: -1})
    new = panel.contrast({anchor: 1, variant: -1})
    return {'original_advantage': improvement, 'variant_advantage': new,
        'retained_fraction': new['effect'] / improvement['effect'] if improvement['effect'] > 0 else None,
        'degradation_vs_original': panel.contrast({variant: 1, original: -1}),
        'over_half': panel.contrast({anchor: .5, original: .5, variant: -1})}


def read_scores(all_features, labels):
    gallery = all_features['reference']
    main = ScorePanel(gallery, labels)
    for name, values in all_features.items():
        if name != 'reference' and '_drop' not in name:
            main.add(name, values)
    return main


def stability(full, gallery, labels, family, level, main):
    repeats = [gap(main, family, 'original', f'{level}_s{i}', 'bpe') for i in range(len(SEEDS))]
    drop = []
    for i in range(N):
        keep = np.arange(N) != i
        moment = ScorePanel(gallery, labels)
        edited = f'{family}__{level}_drop{i:02}'
        for key in ('bpe', f'{family}__original'):
            moment.add(key, full[key][keep])
        moment.add(edited, full[edited])
        drop.append(gap(moment, family, 'original', f'{level}_drop{i:02}', 'bpe'))
    limits = repeats[0]['over_half']['conditional_reference_basic95']
    effects = np.array([x['over_half']['effect'] for x in repeats + drop])
    choice = 'unresolved'
    if repeats[0]['original_advantage']['conditional_reference_basic95'][0] > 0:
        if limits[0] > 0 and np.all(effects > 0):
            choice = 'retains_most'
        elif limits[1] < 0 and np.all(effects < 0):
            choice = 'loses_most'
    return {'fixed_seed_contrasts': repeats, 'leave_one_donor_redecoded': drop, 'decision': choice}


def score(out):
    source = read(out / 'decode.json')
    assert not source['formal_data_read']
    path = out / 'panel.npz'
    assert sha(path) == source['panel_sha256']
    labels = np.array(source['reference_labels'])
    assert np.bincount(labels).tolist() == [2] * 10
    with np.load(path, allow_pickle=False) as fp:
        all_rgb = {key: fp[key] for key in ('reference', 'raw', 'bpe')}
        for family, group in source['data'].items():
            for case, details in group['cases'].items():
                name = f'{family}__{case}'
                rgb = fp[name + '__rgb']
                assert list(map(rgb_hash, rgb)) == details['rgb_sha256']
                all_rgb[name] = rgb
    assert list(map(rgb_hash, all_rgb['reference'])) == source['reference_ids']
    model = ViTForImageClassification.from_pretrained(str(ASSET), local_files_only=True).eval()
    processor = ViTImageProcessor.from_pretrained(str(ASSET), local_files_only=True)
    full = {name: features(value, model, processor) for name, value in all_rgb.items()}
    with np.load(PARENT / 'features.npz', allow_pickle=False) as old:
        for name, key in {'reference': 'reference', 'raw': 'raw', 'bpe': 'bpe_cpu212',
                          'vae__original': 'vae', 'vq__original': 'vq'}.items():
            np.testing.assert_array_equal(full[name], old[key])
    main = read_scores(full, labels)
    for family in FAMILIES:
        assert abs(main.values[f'{family}__whole'] - main.values[f'{family}__original']) < 1e-5
    decisive = {family: {level: stability(full, full['reference'], labels, family, level, main)
                         for level in TREATMENTS} for family in FAMILIES}
    basis = {family: {anchor: {variant: gap(main, family, 'original', variant, anchor)
                               for variant in ('position_s0', 'block_s0', 'noise')}
                      for anchor in ('raw', 'bpe')} for family in FAMILIES}
    original_check = controls()
    assert np.array_equal(original_check['gradient']['detail'], original_check['reference']['detail'])
    band_inputs = {'reference', 'raw', 'bpe'} | {f'{f}__{v}' for f in FAMILIES
                  for v in ('original', 'position_s0', 'block_s0', 'noise')}
    bands, features_all = {}, dict(full)
    band_groups = {name: split(all_rgb[name]) for name in band_inputs}
    for view in ('low', 'detail'):
        filtered = {name: features(data[view], model, processor) for name, data in band_groups.items()}
        features_all.update({f'{view}__{name}': feat for name, feat in filtered.items()})
        other = read_scores(filtered, labels)
        bands[view] = {'mmd2': other.values,
            'degradation_vs_original': {name: other.contrast({name: 1, name.split('__')[0] + '__original': -1})
                                        for name in filtered if name.endswith(('s0', '__noise'))}}
    nearest = {}
    for family in FAMILIES:
        original = full[f'{family}__original']
        for variant in ('position_s0', 'block_s0', 'noise'):
            name = f'{family}__{variant}'
            distance = np.linalg.norm(full[name][:, None] - original[None], axis=-1)
            nearest[name] = distance.min(axis=1).tolist()
    path = out / 'features.npz'
    with path.open('xb') as fp:
        np.savez_compressed(fp, **features_all)
    save(out / 'quality.json', {'mmd2': main.values, 'comparison_by_anchor': basis, 'decisive': decisive,
        'median_nearest_original_deit_l2': {name: float(np.median(vals)) for name, vals in nearest.items()},
        'nearest_original_deit_l2': nearest, 'rgb_2x2_band_diagnostics': bands,
        'features_sha256': sha(path), 'conditional_only_reference_bootstrap': True,
        'new_training': 0, 'formal_data_read': False})
    print('Completed five-way anchored score, six seeds per shuffle and 12 realized donor leave-outs.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('phase', choices=('decode', 'score'))
    args = parser.parse_args()
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    torch.set_num_threads(1)
    if psutil.virtual_memory().available < 4 * 1024**3:
        raise RuntimeError('Insufficient host memory for the CPU latent diagnostic')
    {'decode': make_panel, 'score': score}[args.phase](args.out)


if __name__ == '__main__':
    main()
