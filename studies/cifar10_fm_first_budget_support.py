"""Recompute the first five-arm development panel from saved RGB8 and cost receipts."""
import argparse
from fractions import Fraction
from hashlib import sha256
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np
import psutil
import torch
from torch import nn
from transformers import ViTForImageClassification, ViTImageProcessor

from cifar10_fm_five_budget_quality import (
    ARMS, ASSET, ATTRIBUTION, QUALITY_NAMES, ROOT, discrete_pixels, features, images,
    one_time, rgb8, summarize_panel,
)
from cifar10_fm_five_exclusive38 import (
    OUT, ROLLUP, TARGET, bind, codec_model, decoded,
)
from cifar10_fm_cost_ledger import cost, read, sha
from cifar10_fm_length_template import save
import cifar10_bpe_fit_exposure as bpe_codec


ARCHIVE = OUT / 'run-r01'
FIVE = ROOT / '2026-12-04-cifar-five-endpoint'
LATENT = ('vae', 'vq')


def rgb_hash(image):
    return sha256(image.tobytes()).hexdigest()


def decode_native(arm, payload, expected, module):
    layers = []

    def trace(layer, args, result):
        src, dst = args[0], result
        # Transposed convolution scatters from its input grid. This dense shape
        # convention includes border operations and matches the training ledger.
        sites = src.shape if isinstance(layer, nn.ConvTranspose2d) else dst.shape
        flop = 2 * sites[0] * sites[2] * sites[3] * layer.weight.numel()
        layers.append({'layer': type(layer).__name__, 'input': list(src.shape),
                       'output': list(dst.shape), 'dtype': str(dst.dtype), 'flop': flop})

    hooks = [layer.register_forward_hook(trace) for layer in module.decoder
             if isinstance(layer, (nn.Conv2d, nn.ConvTranspose2d))]
    started = perf_counter()
    try:
        actual = decoded(arm, payload, module)
    finally:
        for hook in hooks:
            hook.remove()
    native_s = perf_counter() - started
    np.testing.assert_array_equal(expected, actual)
    assert len(layers) == 3
    return {'layers': layers, 'flop': sum(row['flop'] for row in layers),
            'native_s_diagnostic': native_s}


def read_panel():
    roles, codecs, _, _, _ = bind()
    manifest = read(ATTRIBUTION / 'manifest.json')
    proof = read(ATTRIBUTION / 'endpoints.json')
    assert sha(ATTRIBUTION / 'manifest.json') == proof['manifest_sha256']
    assert not proof['failed'] and not manifest['formal_reference_or_output_read']
    identities = manifest['identities']
    assert len({row['identity'] for row in identities}) == len(identities) == proof['attempted_each'] == 12
    pinned = read(FIVE / 'cpu/frozen.json')
    words = bpe_codec.table(ROOT / '2026-12-02-cifar-bpe-fit80/verified/fit80-bpe.json')[1]
    assert len(words) == 1280
    raw_words = [bytes([index]) for index in range(256)]
    primary, alternate, receipts = {}, {}, {}
    for arm in ARMS:
        name = QUALITY_NAMES[arm]
        entries = proof['proofs'][name]
        assert [row['identity'] for row in entries] == [row['identity'] for row in identities]
        if arm in ('raw', 'bpe'):
            model = pinned['discrete']['raw' if arm == 'raw' else 'bpe_reference']
            assert sha(Path(model['path'])) == model['sha256']
            checkpoint = model['sha256']
        else:
            model = pinned['packages'][name]
            assert sha(Path(model['root']) / 'flow.pt') == model['flow_sha256']
            checkpoint = model['flow_sha256']
        module = codec_model(arm) if arm in LATENT else None
        if arm in LATENT:
            assert sha(Path(model['codec'])) == codecs[arm]['codec_sha256']
            samples = read(ARCHIVE / arm / 'samples.json')
            train = read(ARCHIVE / arm / 'train.json')
            train_file = ARCHIVE / arm / 'flow.pt'
            assert sha(train_file) == train['flow_sha256'] != checkpoint
            assert samples['attempted'] == samples['successes'] == 12
            assert samples['device'] == 'cpu' and samples['batch'] == 1
            path = ARCHIVE / arm / 'endpoint.npz'
            assert sha(path) == samples['rgb_archive_sha256']
            with np.load(path, allow_pickle=False) as archive:
                primary[arm] = rgb8(archive['rgb'], 12)
                payloads = archive['normalized' if arm == 'vae' else 'codes']
            receipt = {'primary_checkpoint_sha256': train['flow_sha256'],
                       'alternate_checkpoint_sha256': checkpoint, 'archive_sha256': sha(path),
                       'primary': [], 'alternate': []}
        else:
            receipt = {'primary_checkpoint_sha256': checkpoint, 'primary': []}
        pixels = []
        for i, (entry, identity) in enumerate(zip(entries, identities, strict=True)):
            path = Path(entry['path'])
            assert sha(path) == entry['sha256']
            record = {'identity': identity['identity'], 'source': str(path), 'sha256': entry['sha256']}
            if arm in ('raw', 'bpe'):
                pixel = discrete_pixels(path, words if arm == 'bpe' else raw_words)
                with np.load(path, allow_pickle=False) as archive:
                    record['scheduled_slots'] = int(archive['ids'].size)
                assert record['scheduled_slots'] == (3072 if arm == 'raw' else identity['bpe_length'])
            else:
                pixel = images(path, 1)[0]
                with np.load(path, allow_pickle=False) as archive:
                    if arm == 'pixel':
                        scan = archive['scan_bytes'].ravel()
                        np.testing.assert_array_equal(bpe_codec.pilot.pixels(scan), pixel)
                    else:
                        packet = archive['normalized' if arm == 'vae' else 'codes']
                        record['decoder'] = decode_native(arm, packet, pixel[None], module)
            record['rgb_sha256'] = rgb_hash(pixel)
            pixels.append(pixel)
            if arm in LATENT:
                receipt['alternate'].append(record)
                item = samples['rows'][i]
                assert all(item[key] == identity[key] for key in ('identity', 'flow_seed'))
                assert item['steps'] == 16 and item['failure'] is None
                value = primary[arm][i:i + 1]
                assert rgb_hash(value) == item['rgb_sha256']
                receipt['primary'].append({
                    'identity': identity['identity'], 'rgb_sha256': item['rgb_sha256'],
                    'timing_receipt': item['timing'],
                    'decoder': decode_native(arm, payloads[i:i + 1], value, module)})
            else:
                receipt['primary'].append(record)
        if arm in LATENT:
            alternate[arm] = np.stack(pixels)
        else:
            primary[arm] = np.stack(pixels)
        receipts[arm] = receipt
    reference = ROOT / '2026-12-04-cifar-codec-drift/run'
    refmeta = read(reference / 'manifest.json')
    assert not refmeta['formal_reference_or_output_read']
    assert refmeta['ref_keys'] == manifest['ref_keys'] == roles['seen_diagnostic']
    assert all(sha(ASSET / file) == digest for file, digest in refmeta['feature_assets'].items())
    assert sha(reference / 'panel.npz') == read(reference / 'report.json')['panel_sha256']
    with np.load(reference / 'panel.npz', allow_pickle=False) as pack:
        truth, labels = rgb8(pack['truth'], 20), pack['labels']
    assert list(map(rgb_hash, truth)) == refmeta['ref_keys']
    assert np.bincount(labels).tolist() == [2] * 10
    assert len(set(roles['fit'] + roles['seen_diagnostic'])) == 100
    return primary, alternate, truth, labels, receipts, identities, refmeta


def run_quality(out):
    primary, alternate, truth, labels, receipts, ids, refmeta = read_panel()
    processor = ViTImageProcessor.from_pretrained(str(ASSET), local_files_only=True)
    extractor = ViTForImageClassification.from_pretrained(str(ASSET), local_files_only=True).eval()
    ref = features(truth, extractor, processor)
    observed = {arm: features(images_, extractor, processor) for arm, images_ in primary.items()}
    compared = {arm: features(images_, extractor, processor) for arm, images_ in alternate.items()}
    with np.load(ARCHIVE / 'features.npz', allow_pickle=False) as old:
        np.testing.assert_array_equal(ref, old['reference'])
        for arm in observed:
            np.testing.assert_array_equal(observed[arm], old[arm])
    with np.load(ATTRIBUTION / 'features.npz', allow_pickle=False) as old:
        for arm in compared:
            np.testing.assert_array_equal(compared[arm], old['cpu12_' + QUALITY_NAMES[arm]])
    all_primary = summarize_panel(observed, ref, labels, 1)
    pairs = {arm: summarize_panel({'raw': observed['bpe'], arm: observed[arm]}, ref, labels, 1)
             for arm in ('pixel', *LATENT)}
    changes = {arm: summarize_panel({'raw': observed[arm], arm: compared[arm]}, ref, labels, 1)
               for arm in LATENT}
    with (out / 'features.npz').open('xb') as stream:
        np.savez_compressed(stream, reference=ref, **observed,
                            **{f'{arm}_generator_38': x for arm, x in compared.items()})
    save(out / 'quality.json', {'counts_primary': dict.fromkeys(ARMS, [12, 12]),
        'counts_alternate': dict.fromkeys(LATENT, [12, 12]), 'reference': refmeta['ref_keys'],
        'identity_rows': ids, 'primary': all_primary, 'contrasts_to_bpe': pairs,
        'generator_38': summarize_panel(observed | compared, ref, labels, 1),
        'generator_38_minus_exclusive': changes, 'receipts': receipts, 'new_generation': 0,
        'formal_data': False, 'features_sha256': sha(out / 'features.npz')})
    print('Recomputed 60 primary and 24 alternate final RGB8, 20 originals; all archives matched.')


def fraction(value):
    return {'exact': str(value), 'gflop': float(value) / 1e9}


def in_budget(values, target=TARGET):
    return (max(abs(work - target) for work in values) * 20 <= target
            and (max(values) - min(values)) * 20 <= target)


def center(values):
    low, high = min(values), max(values)
    start = max(20 * high / 21, 20 * (high - low))
    stop = 20 * low / 19
    return [fraction(start), fraction(stop)] if start <= stop else None


def run_cost(out):
    quality = read(out / 'quality.json')
    roles, codecs, _, primary, _ = bind()
    assert codecs == one_time(roles)
    old = read(ROLLUP)
    gpu = read(FIVE / 'gpu-cost.json')
    assert gpu['current_report_sha256'] == sha(FIVE / 'gpu/report.json')
    gpu_run = read(FIVE / 'gpu/report.json')
    assert gpu_run['frozen_sha256'] == sha(FIVE / 'gpu/frozen.json')
    gpu_assets = read(FIVE / 'gpu/frozen.json')
    rows, first_tier = {}, {}
    for arm in ARMS:
        archived = old['costs'][arm]['38']
        receipt = quality['receipts'][arm]
        gen = archived['generator_flop']
        if arm in LATENT:
            train = read(ARCHIVE / arm / 'train.json')
            primary_gen, steps = train['generation_flop'], train['steps']
            fit, enc = (codecs[arm]['fit_flop'], codecs[arm]['encode_convolution_flop']
                        + codecs[arm]['encode_matmul_flop'])
            request = receipt['primary']
            decoder = {item['decoder']['flop'] for item in request + receipt['alternate']}
            assert decoder == {codecs[arm]['decoder_convolution_flop_per_generated_rgb8']}
            decoder = decoder.pop()
            assert gpu_assets['packages'][QUALITY_NAMES[arm]]['flow_sha256'] == receipt['alternate_checkpoint_sha256']
        else:
            primary_gen, steps = gen, archived['steps']
            fit = enc = decoder = 0
            if arm == 'pixel':
                assert gpu_assets['packages'][QUALITY_NAMES[arm]]['flow_sha256'] == receipt['primary_checkpoint_sha256']
            else:
                assert gpu_assets['discrete']['raw' if arm == 'raw' else 'bpe_reference']['sha256'] == receipt['primary_checkpoint_sha256']
        assert primary_gen + fit + enc == primary[arm]
        widths = [row['scheduled_slots'] for row in receipt['primary']] if arm in ('raw', 'bpe') else [
            {'pixel': 3072, 'vae': 1024, 'vq': 64}[arm]] * 12
        delivery = [16 * sum(x['forward'] for x in cost(arm, width)[1].values()) // 2 + decoder
                    for width in widths]
        rows[arm] = {'generator_primary': primary_gen, 'generator_alt': gen,
            'updates_primary': steps, 'updates_alt': archived['steps'], 'codec_fit': fit, 'preencode': enc,
            'exclusive_training_primary': primary[arm], 'delivery_per_id_flop': delivery,
            'generator_delivery_sum_12': sum(delivery) - 12 * decoder,
            'decoder_per_id_flop': decoder, 'delivery_sum_12': sum(delivery),
            'historical_gpu_uses_primary_checkpoint': arm not in LATENT,
            'historical_gpu_four_identity_b1': gpu['matched_b1'][QUALITY_NAMES[arm]]}
        first_tier[arm] = old['costs'][arm].get('36')

    def paid(arm, alt, reuse, share_encode, deliver):
        row = rows[arm]
        fixed = row['codec_fit'] + (row['preencode'] if share_encode else 0)
        cached = Fraction(fixed, reuse) if reuse else Fraction(0)
        return (Fraction(row['generator_alt' if alt else 'generator_primary']) + cached
                + (0 if share_encode else row['preencode'])
                + (row['delivery_sum_12'] if deliver else 0))

    scenarios, thresholds = {}, {}
    for share_encode, deliver in product((False, True), repeat=2):
        name = f'{"codec_and_cache" if share_encode else "codec_only"}_{"rgb8x12" if deliver else "training"}'
        def real_costs(reuse, mask):
            return {arm: paid(arm, mask[i - 3] if arm in LATENT else False, reuse, share_encode, deliver)
                    for i, arm in enumerate(ARMS)}
        for mask in product((False, True), repeat=2):
            point = ('gen' if mask[0] else 'exclusive') + '_' + ('gen' if mask[1] else 'exclusive')
            costs = {r: real_costs(r, mask) for r in (*range(1, 257), None)}
            good = [r for r, values in costs.items() if in_budget(list(values.values()))]
            thresholds[f'{name}/{point}'] = {
                'first_supported_reuse': good[0] if good else None,
                'last_supported_reuse_through_256': next((r for r in reversed(good) if r), None),
                'supported_reuse_1_to_256': [r for r in good if r],
                'marginal_supported': None in good}
            pivots = {1, 2, 4, 8, 19, 20, 21, None, *good[:1]}
            if good and good[0] and good[0] > 1:
                pivots.add(good[0] - 1)
            for r in sorted(pivots, key=lambda v: (v is None, v)):
                work = costs[r]
                all_values = list(work.values())
                scenarios[f'{name}/{point}/{r or "marginal"}'] = {
                    'cost_by_arm': {arm: fraction(v) for arm, v in work.items()},
                    'budget_38': in_budget(all_values),
                    'eligible_under_strict_cap': [arm for arm, v in work.items() if v <= TARGET],
                    'span': fraction(max(all_values) - min(all_values)),
                    'common_budget_center_interval': center(all_values)}
    save(out / 'cost.json', {'steps': 16, 'same_requests': 12, 'rows': rows,
         'earlier_36_cost_only': first_tier, 'cpu_bpe_receipt': old['cpu_bpe'],
         'scenarios': scenarios, 'thresholds': thresholds,
         'observed_sharing_count': 1, 'nested_checkpoints_are_not_independent': True,
         'timing_binding': {'gpu_cost_sha256': sha(FIVE / 'gpu-cost.json'),
                            'gpu_timing_four_identity_b1': gpu_run['completed_timed'],
                            'gpu_release_sha256': sha(FIVE / 'release.json')},
         'uncounted': ['integer work and dictionary costs', 'mixing and sampling', 'loss and optimizer',
                       'bias, nonlinearities and normalization', 'memory and I/O', 'output file serialization']})
    print('Recomputed observed-only cost support, including 12 actual RGB8 request shapes.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('phase', choices=('quality', 'cost'))
    args = parser.parse_args()
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    torch.set_num_threads(1)
    if psutil.virtual_memory().available < 4 * 1024**3:
        raise RuntimeError('Insufficient host memory for the archived CPU replay')
    {'quality': run_quality, 'cost': run_cost}[args.phase](args.out)


if __name__ == '__main__':
    main()
