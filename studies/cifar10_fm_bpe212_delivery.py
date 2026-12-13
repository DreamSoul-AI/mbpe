"""Fill the BPE-only gap in the five-arm CIFAR-10 delivery budget."""
import argparse
from hashlib import sha256
from pathlib import Path
import runpy
from time import perf_counter

import numpy as np
import psutil
import torch
from transformers import ViTForImageClassification, ViTImageProcessor

import cifar10_bpe_fit80_flow as fit80
import cifar10_discrete_fm_budget as flow
from cifar10_bpe80_seed40 import planned_trace, trace_matches
from cifar10_fm_common_lowpass import filter_kernel, lowpass
from cifar10_fm_cost_ledger import cost, read, sha
from cifar10_fm_five_budget_quality import ASSET, ATTRIBUTION, ROOT, SEED, features, mmd, summarize_panel
from cifar10_fm_first_budget_support import ARMS, FIVE, TARGET, in_budget, read_panel, rgb_hash
from cifar10_fm_length_template import save
from cifar10_fm_reach_index import ReachIndex


CPU = torch.device('cpu')
LEGACY = ROOT / '2026-12-02-cifar-bpe-fit80-flow38/verified'
PRIOR = ROOT / '2026-12-12-cifar-first-budget-support/run-r01'
CURRENT = ROOT / '2026-12-12-cifar-bpe212-delivery'
EARLY, LATE = 212, 243
NEW = {EARLY: 'bpe_cpu212', LATE: 'bpe_cpu243'}


def validate_optimizer(state, steps):
    slot = state['optimizer']['state']
    assert len(slot) == len(state['model']) == 7
    assert all(int(group['step']) == steps for group in slot.values())
    assert all(torch.isfinite(x).all() for x in state['model'].values())
    assert all(torch.isfinite(group[name]).all() for group in slot.values() for name in ('exp_avg', 'exp_avg_sq'))


def prepare(out):
    stream, order, words, rows, binding, meta = fit80.prepare(38, SEED)
    archived = fit80.read_ancestor(LEGACY, binding | {'device': 'cuda:0'}, meta)
    validate_optimizer(archived, LATE)
    assert archived['device'] == 'cuda:0'
    assert binding['batch'] == 2 and binding['classes'] == 1280
    assert binding['training_seed'] == binding['schedule_seed'] == SEED
    assert sha(LEGACY / 'bpe80-38.pt') == read(PRIOR / 'bridge.json')['existing_bpe_final_weight_checked']['sha256']
    assert not read(ATTRIBUTION / 'manifest.json')['formal_reference_or_output_read']
    proposal = read(PRIOR / 'bridge.json')['single_replacement_development_proposal']['bpe']['closest_complete_to_target']
    schedule = planned_trace('bpe', list(map(len, rows)), LATE)
    trace_matches(archived['trace'], schedule)
    assert schedule[EARLY - 1]['cumulative'] == proposal['generator_flop']
    image_data, _, image_roles = flow.roles.image_roles(load_diagnostic=False)
    assert binding['fit_sha256'] == image_roles['fit'] and len(set(image_roles['fit'])) == 80
    for raw, token in zip(image_data, rows, strict=True):
        expanded = flow.pilot.pixel_rows(words, token)
        np.testing.assert_array_equal(expanded, raw)
        np.testing.assert_array_equal(stream.decode_reference(order[token]), raw)
    files = [CURRENT / 'protocol.md', Path(__file__), LEGACY / 'bpe80-38.pt',
             LEGACY / 'protocol.json', LEGACY / 'report.json', ATTRIBUTION / 'manifest.json',
             PRIOR / 'cost.json', PRIOR / 'bridge.json', FIVE / 'cpu/frozen.json']
    preflight = {'binding': binding, 'files': {str(f): sha(f) for f in files},
        'fit_rgb8_roundtrips': 80, 'positions': schedule, 'matched_init_sha256': archived['initial'],
        'archived_training_device': 'cuda:0', 'cpu_training_device': 'cpu',
        'resume_from_cuda': False, 'old_steps': len(archived['trace']), 'planned_steps': EARLY,
        'optional_same_cpu_stop': LATE, 'planned_delivery': proposal, 'formal_data_read': False}
    if (out / 'preflight.json').exists():
        assert preflight == read(out / 'preflight.json')
    else:
        save(out / 'preflight.json', preflight)
    return rows, binding, archived


def load(out, stop):
    path = out / f'state-{stop}.pt'
    meta = read(out / f'train-{stop}.json')
    assert sha(path) == meta['checkpoint_sha256'] and meta['steps'] == stop
    packet = torch.load(path, map_location='cpu', weights_only=True)
    assert packet['preflight_sha256'] == sha(out / 'preflight.json')
    assert packet['updates'] == stop and packet['state']['device'] == 'cpu'
    validate_optimizer(packet['state'], stop)
    rng = torch.Generator(device=CPU)
    rng.set_state(packet['state']['rng'])
    assert rng.initial_seed() == SEED + 1
    return packet


def train(out, stop):
    rows, binding, archived = prepare(out)
    previous = load(out, EARLY)['state'] if stop == LATE else None
    state = {}
    started = perf_counter()
    _, initial, trace, accounted, elapsed, _, _ = flow.train(
        rows, 1280, 1280, CPU, TARGET, step_limit=stop, resume=previous, capture=state)
    assert initial == archived['initial'] and len(trace) == stop
    trace_matches(trace, read(out / 'preflight.json')['positions'])
    assert accounted == archived['trace'][stop - 1]['cumulative_conv_flop']
    if previous is not None:
        assert previous['trace'] == trace[:EARLY]
    validate_optimizer(state, stop)
    path = out / f'state-{stop}.pt'
    with path.open('xb') as fp:
        torch.save({'state': state, 'binding': binding, 'updates': stop,
                    'preflight_sha256': sha(out / 'preflight.json')}, fp)
    difference = np.abs([x['loss'] - y['loss'] for x, y in zip(trace, archived['trace'][:stop], strict=True)])
    save(out / f'train-{stop}.json', {
        'steps': stop, 'new_updates': stop - (EARLY if previous is not None else 0),
        'work': accounted, 'checkpoint_sha256': sha(path), 'initial': initial, 'train_s': elapsed,
        'cpu_phase_s': perf_counter() - started, 'training_device': 'cpu',
        'resume_sha256': sha(out / f'state-{EARLY}.pt') if previous is not None else None,
        'rng_sha256': sha256(state['rng'].numpy().tobytes()).hexdigest(),
        'archived_cuda_loss_delta': {'mean_abs': float(difference.mean()), 'max_abs': float(difference.max())},
        'within_cpu_resume': previous is not None, 'archived_cuda_noise_used': False})
    print(stop, accounted, elapsed, flush=True)


def paired_assets():
    manifest = read(ATTRIBUTION / 'manifest.json')
    assert not manifest['formal_reference_or_output_read']
    ids = manifest['identities']
    assert len({i['identity'] for i in ids}) == len(ids) == 12
    measure = runpy.run_path(str(FIVE / 'measure.py'))
    sources, words, widths, dll = measure['evidence']()
    pinned = read(FIVE / 'cpu/frozen.json')
    for info in sources['packages'].values():
        info['root'] = str(Path(info['root']).resolve())
    assert sources == pinned
    return manifest, measure, sources, words['bpe'], widths, dll


@torch.inference_mode()
def sample(out, stop):
    packet = load(out, stop)
    manifest, measure, sources, words, widths, dll = paired_assets()
    assert [x.hex() for x in words] == read(fit80.SOURCE / 'verified/report.json')['fit80_words']
    ids = manifest['identities']
    network = measure['Package']('bpe', sources)
    network.network.load_state_dict(packet['state']['model'], strict=True)
    network.move(CPU)
    started = perf_counter()
    index = ReachIndex(dll, widths, tuple(x['bpe_length'] for x in ids), 3072)
    construction = perf_counter() - started
    receipts = []
    dest = out / f'objects-{stop}'
    dest.mkdir()
    shapes = []

    def count(layer, args, result):
        width = args[0].shape[-1]
        assert args[0].shape[0] == result.shape[0] == 1 and result.shape[-1] == width
        shapes.append((width, 2 * width * layer.weight.numel()))

    hooks = [layer.register_forward_hook(count) for layer in
             (network.network.input, network.network.body, network.network.head)]
    try:
        for item in ids:
            row = dict(item, steps=16, failure=None)
            try:
                shapes.clear()
                value, timing = measure['request'](network, item, words, index, CPU)
                assert value['rgb'].shape == (1, 32, 32, 3) and value['rgb'].dtype == np.uint8
                ids_in_order, free = value['ids'].ravel(), value['free'].ravel()
                assert ids_in_order.size == free.size == item['bpe_length']
                assert all(ids_.min() >= 0 and ids_.max() < 1280 for ids_ in (ids_in_order, free))
                raw = flow.pilot.pixel_rows(words, ids_in_order)
                assert len(raw) == 3072
                np.testing.assert_array_equal(flow.pilot.pixels(raw), value['rgb'][0])
                assert len(shapes) == 48 and {a for a, _ in shapes} == {item['bpe_length']}
                work = sum(f for _, f in shapes)
                expected = 16 * sum(part['forward'] for part in cost('bpe', item['bpe_length'])[1].values()) // 2
                assert work == expected
                path = dest / f"{item['identity']}.npz"
                with path.open('xb') as stream:
                    np.savez_compressed(stream, **value)
                row.update(timing=timing, rgb_sha256=rgb_hash(value['rgb']), archive_sha256=sha(path),
                           free_bytes=int(widths[free].sum()), path=str(path), forward_flop=work)
            except (ValueError, RuntimeError, AssertionError) as error:
                row['failure'] = f'{type(error).__name__}: {error}'
            receipts.append(row)
    finally:
        for hook in hooks:
            hook.remove()
    valid = [row for row in receipts if row['failure'] is None]
    save(out / f'sample-{stop}.json', {'rows': receipts, 'attempted': len(receipts), 'valid': len(valid),
        'device': 'cpu', 'batch': 1, 'sampler': 'historical Rust reachability and CPU B1 Torch draws',
        'index_construction_s': construction, 'index_bytes': index.allocation_bytes, 'dll_sha256': sha(Path(dll)),
        'checkpoint_sha256': sha(out / f'state-{stop}.pt'),
        'forward_flop': sum(row['forward_flop'] for row in valid)})
    if len(valid) != len(ids):
        raise ValueError('A frozen generation identity failed; no substitution or partial score.')
    print(stop, 'RGB8', len(valid), '/', len(receipts), flush=True)


def contrasts(groups, ref, labels, arms):
    treatment, others = arms
    gap = {name: summarize_panel({'raw': groups[name], treatment: groups[treatment]}, ref, labels, 1)
           ['contrasts'][treatment + '_minus_raw'] for name in others}
    return gap


def sensitivity(a, b, ref, labels):
    n = len(a)
    def evaluate(keep, gallery):
        return mmd(a[keep], gallery) - mmd(b[keep], gallery)
    by_id = [evaluate(np.arange(n) != i, ref) for i in range(n)]
    by_class = [evaluate(np.arange(n), ref[labels != c]) for c in np.unique(labels)]
    return {'leave_one_identity': by_id, 'leave_one_reference_class': by_class}


def sample_pixels(out, stop, identity_rows):
    reported = read(out / f'sample-{stop}.json')
    assert reported['attempted'] == reported['valid'] == len(identity_rows)
    assert all(row.get('failure') is None for row in reported['rows'])
    result = []
    for row, identity in zip(reported['rows'], identity_rows, strict=True):
        assert all(row[k] == v for k, v in identity.items())
        path = Path(row['path'])
        assert sha(path) == row['archive_sha256']
        with np.load(path, allow_pickle=False) as fp:
            arr = fp['rgb']
        assert rgb_hash(arr) == row['rgb_sha256']
        result.append(arr[0])
    return np.stack(result), reported


def score(out):
    primary, _, ref_images, labels, _, identities, _ = read_panel()
    reference_cost = read(PRIOR / 'cost.json')
    locked = read(out / 'preflight.json')
    pts, recorded = {}, {}
    for stop, alias in NEW.items():
        pts[alias], recorded[stop] = sample_pixels(out, stop, identities)
    images = primary | pts
    processor = ViTImageProcessor.from_pretrained(str(ASSET), local_files_only=True)
    extractor = ViTForImageClassification.from_pretrained(str(ASSET), local_files_only=True).eval()

    def read_features(panels, reference):
        return {arm: features(img, extractor, processor) for arm, img in panels.items()}, features(reference, extractor, processor)

    groups, ref = read_features(images, ref_images)
    with np.load(PRIOR / 'features.npz', allow_pickle=False) as fp:
        np.testing.assert_array_equal(fp['reference'], ref)
        for arm in primary:
            np.testing.assert_array_equal(fp[arm], groups[arm])
    costs = {}
    for arm in ARMS:
        info = reference_cost['rows'][arm]
        train_work = read(out / 'train-212.json')['work'] if arm == 'bpe' else info['generator_primary']
        delivery = recorded[EARLY]['forward_flop'] if arm == 'bpe' else info['delivery_sum_12']
        assert delivery == info['delivery_sum_12']
        setup = info['codec_fit'] + info['preencode']
        costs[arm] = {'train_generator': train_work, 'codec_fit': info['codec_fit'], 'preencode': info['preencode'],
                      'delivery': delivery, 'total': train_work + setup + delivery, 'decoder_per_id': info['decoder_per_id_flop']}
    totals = [row['total'] for row in costs.values()]
    assert in_budget(totals) and costs['bpe']['total'] == locked['planned_delivery']['total_delivered_flop']
    assert costs['bpe']['total'] == 274922982048
    save(out / 'cost.json', {'arms': costs, 'span': max(totals) - min(totals), 'target': TARGET,
        'in_five_percent_band': True, 'strict_cap_excess': costs['bpe']['total'] - TARGET,
        'cpu_bpe_work': reference_cost['cpu_bpe_receipt'], 'unmetered': reference_cost['uncounted'],
        'requests_each': 12, 'fit_data_preparation': 'frozen old word table and real CPU fit re-encoding'})
    options = (
        (NEW[EARLY], ('raw', 'pixel', 'vae', 'vq', NEW[LATE], 'bpe')),
        (NEW[LATE], ('bpe',)),
    )
    _, transfer = filter_kernel()
    filtered = {arm: lowpass(img, transfer) for arm, img in images.items()}
    ref_filter, ref_checks = lowpass(ref_images, transfer)
    assert all(row['matched'] for _, evidence in filtered.values() for row in evidence)
    assert all(row['matched'] for row in ref_checks)
    lp, rp = read_features({arm: arr for arm, (arr, _) in filtered.items()}, ref_filter)

    def score_view(group, gallery):
        return {'mmd2': {arm: mmd(x, gallery) for arm, x in group.items()},
                **{a: contrasts(group, gallery, labels, (a, others)) for a, others in options}}

    with (out / 'features.npz').open('xb') as stream:
        np.savez_compressed(stream, reference=ref, lowpass_reference=rp, **groups,
                            **{f'lowpass_{arm}': x for arm, x in lp.items()})
    save(out / 'quality.json', {'original': score_view(groups, ref), 'lowpass': score_view(lp, rp),
        'sensitivity': {arm: sensitivity(groups[NEW[EARLY]], groups[arm], ref, labels) for arm in options[0][1]},
        'reference_images': len(ref), 'reference_labels': labels.tolist(), 'roster': identities,
        'samples_each': {arm: len(x) for arm, x in groups.items()},
        'lowpass_controls': {'reference': ref_checks, **{a: checks for a, (_, checks) in filtered.items()}},
        'features_sha256': sha(out / 'features.npz'), 'same_cuda_training_trajectory': False, 'formal_data': False})
    print('Five-way development costs and paired RGB8 scores saved with within-CPU bridge.', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('phase', choices=('train-212', 'sample-212', 'train-243', 'sample-243', 'score'))
    args = parser.parse_args()
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    torch.set_num_threads(1)
    if psutil.virtual_memory().available < 4 * 1024**3:
        raise RuntimeError('Insufficient host memory for this CPU-only replay')
    if args.phase == 'score':
        score(args.out)
    else:
        action, steps = args.phase.split('-')
        {'train': train, 'sample': sample}[action](args.out, int(steps))


if __name__ == '__main__':
    main()
