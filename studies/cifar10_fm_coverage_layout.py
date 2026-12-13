"""Qualify two existing-data diagnostics before opening archived generated RGB8."""
import argparse
from pathlib import Path

import numpy as np
import psutil
import torch
from transformers import ViTForImageClassification, ViTImageProcessor

from cifar10_fm_cost_ledger import FROZEN, read, sha
from cifar10_fm_five_budget_quality import ASSET, ATTRIBUTION, ROOT, features, images
from cifar10_fm_first_budget_support import rgb_hash
from cifar10_fm_length_template import save


OUT = ROOT / '2026-12-12-cifar-coverage-layout'
TRUE = ROOT / '2026-12-11-cifar-semantic-probe/run-r01'
LATENT = ROOT / '2026-12-12-cifar-latent-shuffle/run-r01'
TILES = 4
SETS = tuple(range(2125011, 2125017))
SLOTS = (0, 4, 8)
MODES = ('position', 'block')
FAMILIES = ('vae', 'vq')
Y, X = np.mgrid[:TILES, :TILES]
SHUFFLE = ((Y + 2 * X + 1) % TILES * TILES + (2 * Y + X + 1) % TILES).ravel()
U, V = np.triu_indices(TILES**2, 1)
NEIGHBORS = (np.abs(U // TILES - V // TILES) + np.abs(U % TILES - V % TILES)) == 1


def truth():
    lock = read(TRUE / 'input-lock.json')
    check = read(TRUE / 'qualification.json')
    roles = read(FROZEN)['roles']
    assert not lock['formal_or_sealed_read'] and not check['formal_or_sealed_read']
    assert sha(TRUE / 'probe-rgb8.npz') == check['rgb8_archive_sha256']
    assert sha(TRUE / 'probe-inputs.npz') == check['feature_archive_sha256']
    assert sha(TRUE / 'input-lock.json') == check['input_lock_sha256']
    assert lock['fit'] == roles['fit'] and lock['development'] == roles['seen_diagnostic']
    with np.load(TRUE / 'probe-rgb8.npz', allow_pickle=False) as archive:
        fit, reference = archive['fit'], archive['original']
    with np.load(TRUE / 'probe-inputs.npz', allow_pickle=False) as archive:
        fit_labels, labels = archive['fit_labels'], archive['development_labels']
        fit_features, ref_features = archive['fit'], archive['rgb__original']
    assert fit.shape == (80, 32, 32, 3) and reference.shape == (20, 32, 32, 3)
    assert fit.dtype == reference.dtype == np.uint8
    assert list(map(rgb_hash, fit)) == lock['fit'] and list(map(rgb_hash, reference)) == lock['development']
    assert len(set(lock['fit'] + lock['development'])) == 100
    assert np.bincount(fit_labels).tolist() == [8] * 10 and np.bincount(labels).tolist() == [2] * 10
    return fit, reference, fit_labels, labels, fit_features, ref_features


def distances(query, reference):
    return np.linalg.norm(query[:, None] - reference[None], axis=-1)


def cover(query, gallery, radius, slots=None):
    sources = np.arange(len(gallery)) if slots is None else np.asarray(slots)
    dist = distances(query, gallery[sources])
    local = dist.argmin(axis=1)
    hits = sources[local]
    closest = dist[np.arange(len(dist)), local]
    accepted = closest <= radius
    seen = np.unique(hits[accepted]).tolist()
    return {'n': len(query), 'gallery_n': len(sources), 'covered': len(seen), 'covered_slots': seen,
            'unfiltered_nearest_slots': int(np.unique(hits).size), 'supported': int(accepted.sum()),
            'nearest_slots': hits.tolist(), 'nearest_distances': closest.tolist(), 'accepted': accepted.tolist()}


def split_tiles(rgb):
    assert rgb.shape[1:] == (32, 32, 3) and rgb.dtype == np.uint8
    return rgb.reshape(-1, 4, 8, 4, 8, 3).transpose(0, 1, 3, 2, 4, 5).reshape(-1, 16, 8, 8, 3)


def join_tiles(tiles):
    return tiles.reshape(-1, 4, 4, 8, 8, 3).transpose(0, 1, 3, 2, 4, 5).reshape(-1, 32, 32, 3)


def layout(tile_features):
    norm = np.linalg.norm(tile_features, axis=-1, keepdims=True)
    if np.any(norm <= 1e-12):
        raise ValueError('Unexpected zero-norm DeiT tile descriptor')
    unit = tile_features / norm
    # The squared difference divided by two is 1 - cosine with stable nonnegative values.
    pairs = .5 * ((unit[:, U] - unit[:, V])**2).sum(axis=-1)
    mean = pairs.mean(axis=1)
    near = pairs[:, NEIGHBORS].mean(axis=1)
    return np.divide(near, mean, out=np.full(len(mean), np.nan), where=mean > 1e-8), mean


def numeric(array):
    return [float(x) if np.isfinite(x) else None for x in array]


def model_assets():
    net = ViTForImageClassification.from_pretrained(str(ASSET), local_files_only=True).eval()
    processor = ViTImageProcessor.from_pretrained(str(ASSET), local_files_only=True)
    return net, processor


def tile_vectors(rgb, model, processor):
    tiles = split_tiles(rgb)
    return features(tiles.reshape(-1, 8, 8, 3), model, processor).reshape(len(rgb), 16, 192)


def make_views(rgb):
    row, col = np.ogrid[:32, :32]
    padded = np.pad(rgb, ((0, 0), (1, 1), (1, 1), (0, 0)), mode='reflect')
    shifted_x = padded[:, row + 1, col].copy()
    shifted_y = padded[:, row + 2, col + 1].copy()
    original_tiles = split_tiles(rgb)
    swapped = join_tiles(original_tiles[:, SHUFFLE])
    np.testing.assert_array_equal(split_tiles(swapped), original_tiles[:, SHUFFLE])
    np.testing.assert_array_equal(join_tiles(split_tiles(swapped)[:, np.argsort(SHUFFLE)]), rgb)
    # A rearrangement of complete RGB triplets keeps the joint color histogram.
    packed = lambda x: (x.astype(np.int64) * [65536, 256, 1]).sum(axis=-1).reshape(len(rgb), -1)
    np.testing.assert_array_equal(np.sort(packed(swapped), axis=1), np.sort(packed(rgb), axis=1))
    return {'original': rgb, 'shuffle': swapped, 'shift_x': shifted_x, 'shift_y': shifted_y}


def known_coverage(fit_features, ref_features, labels):
    by_class = [np.flatnonzero(labels == i) for i in range(10)]
    calibration = np.concatenate([slots[:4] for slots in by_class])
    validation = np.stack([slots[4:] for slots in by_class])
    cal_dist = distances(fit_features[calibration], ref_features).min(axis=1)
    radius = float(np.sort(cal_dist)[35])
    records = []
    for i, seed in enumerate(SETS):
        rng = np.random.default_rng(seed)
        sample = np.stack([rng.permutation(row) for row in validation])
        chosen = np.r_[sample[:, 0], sample[i, 1], sample[(i + 5) % 10, 1]]
        collapse = np.repeat(sample[[i, i + 3, (i + 6) % 10], 0], 4)
        assert len(np.unique(chosen)) == 12 and len(np.unique(collapse)) == 3
        good = cover(fit_features[chosen], ref_features, radius)
        bad = cover(fit_features[collapse], ref_features, radius)
        records.append({'seed': seed, 'distinct_slots': chosen.tolist(), 'collapse_slots': collapse.tolist(),
                        'true': good, 'repeated': bad, 'gap': good['covered'] - bad['covered']})
    self_check = cover(ref_features, ref_features, radius)
    assert self_check['covered'] == 20
    summary = {'good_panels': sum(r['gap'] >= 3 for r in records),
        'median_true_covered': float(np.median([r['true']['covered'] for r in records])),
        'largest_collapsed_covered': max(r['repeated']['covered'] for r in records)}
    passed = summary['good_panels'] >= 5 and summary['median_true_covered'] >= 6 and summary['largest_collapsed_covered'] <= 3
    return {'radius': radius, 'ordered_calibration_distances': np.sort(cal_dist).tolist(),
            'panels': records, 'summary': summary, 'validated': passed,
            'calibration_fit_slots': calibration.tolist(), 'validation_fit_slots': validation.flatten().tolist()}


def known_layout(rgb, model, processor):
    views = make_views(rgb)
    # Full tile encodes of shuffled and original views are compared to the exact
    # permutation, so the control isolates ordering with no feature drift.
    vectors = {mode: tile_vectors(image, model, processor) for mode, image in views.items()}
    np.testing.assert_array_equal(vectors['shuffle'], vectors['original'][:, SHUFFLE])
    scores, denominators = {}, {}
    for mode, feats in vectors.items():
        scores[mode], denominators[mode] = layout(feats)
    np.testing.assert_allclose(denominators['shuffle'], denominators['original'], atol=1e-14, rtol=1e-12)
    control = {mode: numeric(value) for mode, value in scores.items()}
    delta = scores['shuffle'] - scores['original']
    magnitude = np.maximum(np.abs(scores['shift_x'] - scores['original']),
                           np.abs(scores['shift_y'] - scores['original']))
    readable = all(np.isfinite(value).all() for value in scores.values())
    summary = {'median_shuffle_delta': float(np.median(delta)) if readable else None,
               'median_max_shift_delta': float(np.median(magnitude)) if readable else None,
               'fraction_more_sensitive_to_shuffle': float(np.mean(delta > magnitude)) if readable else None}
    passed = readable and (summary['median_shuffle_delta'] >= .12 and summary['median_max_shift_delta'] <= .10
                           and summary['fraction_more_sensitive_to_shuffle'] >= .75)
    whole = {mode: features(image, model, processor) for mode, image in views.items()}
    cls_move = {mode: np.linalg.norm(values - whole['original'], axis=1).tolist() for mode, values in whole.items()}
    return {'views': control, 'tile_pair_means': {k: numeric(v) for k, v in denominators.items()},
            'shuffle_minus_original': numeric(delta), 'largest_abs_shift': numeric(magnitude),
            'whole_cls_distance_from_original': cls_move, 'validated': passed, 'summary': summary}, views, vectors


def qualify(out):
    sorted_mapped = np.sort(SHUFFLE)
    assert np.array_equal(sorted_mapped, np.arange(TILES**2)) and NEIGHBORS.sum() == 24
    assert not (((np.abs(SHUFFLE[U] // 4 - SHUFFLE[V] // 4) + np.abs(SHUFFLE[U] % 4 - SHUFFLE[V] % 4)) == 1)
                & NEIGHBORS).any()
    fit, reference, fit_labels, labels, fit_features, ref_features = truth()
    coverage = known_coverage(fit_features, ref_features, fit_labels)
    chosen = coverage['validation_fit_slots']
    model, processor = model_assets()
    sources = {'reference': reference, 'independent': fit[chosen]}
    results = {panel: known_layout(rgb, model, processor) for panel, rgb in sources.items()}
    constant = np.full((1, 32, 32, 3), 127, dtype=np.uint8)
    degenerate, _ = layout(tile_vectors(constant, model, processor))
    assert np.isnan(degenerate[0])
    qualified = [name for name, flag in {'coverage': coverage['validated'],
                 'layout': all(x[0]['validated'] for x in results.values())}.items() if flag]
    arrays = {'true_ref_cls': ref_features, 'true_fit_cls': fit_features, 'ref_labels': labels}
    for dataset, (_, images_, tile_feats) in results.items():
        arrays.update({f'{dataset}__{k}__rgb': v for k, v in images_.items()})
        arrays.update({f'{dataset}__{k}__features': v for k, v in tile_feats.items()})
    artifact = out / 'controls.npz'
    with artifact.open('xb') as stream:
        np.savez_compressed(stream, **arrays)
    save(out / 'qualification.json', {'coverage': coverage, 'layout': {key: values[0] for key, values in results.items()},
        'gated_readouts': qualified, 'compound_histograms_unchanged': True, 'unchanged_grid_neighbor_count': 0,
        'constant_layout_unreadable': True, 'shuffle_donor_tile': SHUFFLE.tolist(), 'controls_sha256': sha(artifact),
        'protocol_sha256': sha(OUT / 'protocol.md'), 'generated_inputs_opened': False, 'formal_or_sealed_read': False})
    print('Qualification before generated RGB:', qualified, flush=True)


def endpoint_inputs():
    # This entry is reached only after a persisted qualification gate.
    parents = read(LATENT / 'decode.json')
    assert not parents['formal_data_read'] and sha(LATENT / 'panel.npz') == parents['panel_sha256']
    scores = read(LATENT / 'quality.json')
    assert sha(LATENT / 'features.npz') == scores['features_sha256']
    assert sha(LATENT / 'prior-replicates.npz') == read(LATENT / 'prior-sensitivity.json')['artifact_sha256']
    proof = read(ATTRIBUTION / 'endpoints.json')
    manifest = read(ATTRIBUTION / 'manifest.json')
    assert not manifest['formal_reference_or_output_read'] and not proof['failed']
    assert sha(ATTRIBUTION / 'manifest.json') == proof['manifest_sha256']
    plist = proof['proofs']['pixels_continuous']
    assert [r['identity'] for r in plist] == [r['identity'] for r in parents['roster']]
    pixels = []
    for row in plist:
        path = Path(row['path'])
        assert sha(path) == row['sha256']
        pixels.append(images(path, 1)[0])
    sources = {'pixel': np.stack(pixels)}
    with np.load(LATENT / 'panel.npz', allow_pickle=False) as data:
        for key in ('reference', 'raw', 'bpe'):
            sources[key] = data[key]
        for family in FAMILIES:
            for case, details in parents['data'][family]['cases'].items():
                if case == 'whole':
                    continue
                name = f'{family}__{case}'
                values = data[name + '__rgb']
                assert list(map(rgb_hash, values)) == details['rgb_sha256']
                sources[name] = values
    with np.load(LATENT / 'features.npz', allow_pickle=False) as data:
        all_cls = {key: data[key] for key in sources if key != 'pixel'}
    with np.load(ROOT / '2026-12-12-cifar-first-budget-support/run-r01/features.npz', allow_pickle=False) as data:
        all_cls['pixel'] = data['pixel']
    return sources, all_cls, parents


def candidate_names():
    return ('raw', 'bpe', 'pixel', *(f'{family}__{case}' for family in FAMILIES
             for case in ('original', 'noise', 'position_s0', 'block_s0')))


def coverage_diagnostic(all_cls, parents, radius):
    gallery = all_cls['reference']
    labels = np.array(parents['reference_labels'])
    calls = {name: cover(feats, gallery, radius) for name, feats in all_cls.items() if name != 'reference'}
    primary = {name: calls[name] for name in candidate_names()}
    omissions = [[i] for i in range(len(gallery))]
    omissions += [np.flatnonzero(labels == c).tolist() for c in np.unique(labels)]
    compared = {}
    for name in candidate_names():
        feats = all_cls[name]
        base = all_cls['bpe']
        moved = []
        for skip in omissions:
            keep = np.setdiff1d(np.arange(len(labels)), skip)
            observed = cover(feats, gallery, radius, keep)['covered']
            anchor = cover(base, gallery, radius, keep)['covered']
            moved.append({'reference_drop': skip, 'covered': observed, 'bpe_covered': anchor, 'paired_difference': observed - anchor})
        compared[name] = {'bpe_difference': calls[name]['covered'] - calls['bpe']['covered'], 'reference_deletions': moved}
    donor_side = {}
    for family in FAMILIES:
        for mode in MODES:
            cases = []
            for i in range(12):
                name = f'{family}__{mode}_drop{i:02}'
                case = calls[name]
                kept = parents['data'][family]['cases'][f'{mode}_drop{i:02}']['slots']
                ref_score = cover(all_cls['bpe'][kept], gallery, radius)['covered']
                cases.append({'drop': i, 'covered': case['covered'], 'n': case['n'],
                              'paired_difference': case['covered'] - ref_score})
            donor_side[f'{family}__{mode}'] = cases
    with np.load(LATENT / 'prior-replicates.npz', allow_pickle=False) as archive:
        priors = {family: [cover(archive[f'{family}_{i}__features'], gallery, radius) for i in range(1, 6)]
                  for family in FAMILIES}
    return {'radius': radius, 'primary': primary, 'primary_coverage_comparisons_to_bpe': compared, 'all': calls,
            'new_draws_prior': priors, 'donor_leave_one_redecoded': donor_side}


def layout_diagnostic(sources, parents, qualification, out):
    model, processor = model_assets()
    raw_needed = {'reference', *candidate_names()}
    for family in FAMILIES:
        for mode in MODES:
            raw_needed.update(f'{family}__{mode}_s{i}' for i in range(1, 6))
            raw_needed.update(f'{family}__{mode}_drop{i:02}' for i in SLOTS)
    all_vectors = {name: tile_vectors(sources[name], model, processor) for name in sorted(raw_needed)}
    scores, denominators = {}, {}
    for name, vector in all_vectors.items():
        scores[name], denominators[name] = layout(vector)
    np.testing.assert_array_equal(scores['reference'], qualification['layout']['reference']['views']['original'])
    with (out / 'generated-tiles.npz').open('xb') as stream:
        np.savez_compressed(stream, **all_vectors)
    base = scores['bpe']
    output = {}
    for name, value in scores.items():
        if name == 'reference':
            continue
        if '_drop' in name:
            family, case = name.split('__', 1)
            slots = parents['data'][family]['cases'][case]['slots']
        else:
            slots = list(range(len(base)))
        delta = value - base[slots]
        paired = np.isfinite(delta)
        output[name] = {'n': len(value), 'readable': int(np.isfinite(value).sum()), 'score_by_slot': numeric(value),
                        'tile_pair_denominator': numeric(denominators[name]), 'median': float(np.nanmedian(value)) if np.isfinite(value).any() else None,
                        'paired_n': int(paired.sum()), 'paired_difference_by_slot': numeric(delta),
                        'paired_median_difference_from_bpe': float(np.nanmedian(delta)) if paired.any() else None}
    ref_vals = scores['reference']
    rlabels = np.array(parents['reference_labels'])
    ref_sensitivity = [float(np.median(np.delete(ref_vals, i))) for i in range(len(ref_vals))]
    ref_sensitivity += [float(np.median(ref_vals[rlabels != c])) for c in np.unique(rlabels)]
    return {'arms': output, 'reference': numeric(ref_vals),
            'reference_median_on_slot_and_class_deletion': ref_sensitivity,
            'generated_tile_features_sha256': sha(out / 'generated-tiles.npz')}


def evaluate(out):
    gate = read(out / 'qualification.json')
    assert sha(out / 'controls.npz') == gate['controls_sha256'] and not gate['generated_inputs_opened']
    assert sha(OUT / 'protocol.md') == gate['protocol_sha256']
    admitted = gate['gated_readouts']
    if not admitted:
        save(out / 'endpoints.json', {'generated_inputs_opened': False, 'gated_readouts': []})
        print('No true-image gate passed; generated endpoints remain unread.', flush=True)
        return
    sources, full, parents = endpoint_inputs()
    with np.load(out / 'controls.npz', allow_pickle=False) as archive:
        np.testing.assert_array_equal(full['reference'], archive['true_ref_cls'])
        np.testing.assert_array_equal(parents['reference_labels'], archive['ref_labels'])
    result = {'gated_readouts': admitted, 'generated_inputs_opened': True, 'formal_or_sealed_read': False,
              'roles': {'reference': parents['reference_ids'], 'identity_roster': parents['roster']},
              'main_comparison_groups': list(candidate_names()), 'source_scores_sha256': sha(LATENT / 'quality.json')}
    if 'coverage' in admitted:
        result['coverage'] = coverage_diagnostic(full, parents, gate['coverage']['radius'])
    if 'layout' in admitted:
        result['layout'] = layout_diagnostic(sources, parents, gate, out)
    save(out / 'endpoints.json', result)
    print('Frozen gated readouts applied once to archived development RGB.', admitted, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('phase', choices=('qualify', 'evaluate'))
    args = parser.parse_args()
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    torch.set_num_threads(1)
    if psutil.virtual_memory().available < 4 * 1024**3:
        raise RuntimeError('Insufficient host memory for the CPU development controls')
    {'qualify': qualify, 'evaluate': evaluate}[args.phase](args.out)


if __name__ == '__main__':
    main()
