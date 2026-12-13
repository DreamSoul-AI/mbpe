"""CPU bit-plane flow with a shared sampled high plane and matched low-plane heads."""
import argparse
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np
import psutil
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.flop_counter import FlopCounterMode
from transformers import ViTForImageClassification, ViTImageProcessor

import cifar10_discrete_fm_budget as flow
import cifar10_fm_med_bpe_budget as anchors
from cifar10_fm_compute import CompleteBudget, convolution_terms
from cifar10_fm_cost_ledger import FROZEN, batches, read, sha
from cifar10_fm_coverage_layout import cover
from cifar10_fm_five_budget_quality import ASSET, ROOT, features, summarize_panel
from cifar10_fm_first_budget_support import in_budget, rgb_hash
from cifar10_fm_length_template import save


HERE = ROOT / '2026-12-12-cifar-bit44-flow'
OLD = anchors.ROOT / 'run-r01'
TRUE = ROOT / '2026-12-11-cifar-semantic-probe/run-r01'
QC = ROOT / '2026-12-12-cifar-coverage-layout/run-r01'
SEED, SIZE, STEPS = flow.SEED, flow.SIZE, flow.pilot.STEPS
HEAD = 16
WHOLE, HALF = 2**36, 2**35
ONE_STEP = 115015680
STAGES = ('upper', 'conditional', 'control')
ARMS = ('conditional', 'control', 'wrong_high', 'midpoint')


def digest(values):
    array = values.detach().cpu().contiguous().numpy() if torch.is_tensor(values) else np.asarray(values)
    return sha256(array.tobytes()).hexdigest()


def split(bits):
    assert bits.dtype == np.uint8
    return bits >> 4, bits & 15


def join(high, low):
    assert high.shape == low.shape and high.dtype == low.dtype == np.uint8
    assert high.max() < HEAD and low.max() < HEAD
    return (high << 4) | low


def scan(rgb):
    return flow.pilot.baseline.roles.vq.scan(rgb.transpose(0, 3, 1, 2).copy())


def restore(high, low):
    return flow.pilot.pixels(join(high, low))


def seed_for(identity):
    return int.from_bytes(sha256(f'mbpe-bit44-low-v1/{identity}'.encode()).digest()[:8], 'little')


def normalized_context(high):
    return (2 * high.float() - 15) / 15


class BitEndpoint(flow.pilot.Endpoint):
    def __init__(self):
        super().__init__(HEAD)
        self.input = nn.Conv1d(flow.pilot.EMBED + 2, flow.pilot.WIDTH, 3, padding=1)

    def forward(self, state, time, active, condition):
        assert state.shape == active.shape == condition.shape
        mask = active[:, None]
        word = self.embedding(state.masked_fill(~active, self.embedding.padding_idx)).transpose(1, 2)
        values = torch.cat((word, time[:, None, None].expand(-1, 1, state.shape[1]), condition[:, None]), dim=1)
        hidden = F.silu(self.input(values * mask)) * mask
        return self.head(hidden + F.silu(self.body(hidden)) * mask)


def truth():
    roles = read(FROZEN)['roles']
    meta = read(TRUE / 'qualification.json')
    binding = read(TRUE / 'input-lock.json')
    assert not meta['formal_or_sealed_read'] and not binding['formal_or_sealed_read']
    assert sha(TRUE / 'input-lock.json') == meta['input_lock_sha256']
    assert sha(TRUE / 'probe-rgb8.npz') == meta['rgb8_archive_sha256']
    assert sha(TRUE / 'probe-inputs.npz') == meta['feature_archive_sha256']
    assert roles['fit'] == binding['fit'] and roles['seen_diagnostic'] == binding['development']
    with np.load(TRUE / 'probe-rgb8.npz', allow_pickle=False) as p:
        fit, reference = p['fit'], p['original']
    with np.load(TRUE / 'probe-inputs.npz', allow_pickle=False) as p:
        labels = p['development_labels']
    assert list(map(rgb_hash, fit)) == roles['fit'] and list(map(rgb_hash, reference)) == roles['seen_diagnostic']
    assert len(set(roles['fit'] + roles['seen_diagnostic'])) == 100
    return fit, reference, labels, roles


def read_anchors(roster, roles):
    prior = read(OLD / 'inputs-lock.json')
    report = read(OLD / 'report.json')
    assert not prior['formal_read'] and not report['formal_or_sealed_read']
    assert prior['fit'] == roles['fit'] and prior['ref'] == roles['seen_diagnostic']
    assert prior['identities'] == roster and report['inputs_lock_sha256'] == sha(OLD / 'inputs-lock.json')
    assert sha(OLD / 'features.npz') == report['features_sha256']
    result, proof = {}, {}
    for name in ('raw', 'med'):
        item = prior['known'][f'36-{SEED}-{name}']
        archive, ckpt = Path(item['sample']), Path(item['path'])
        assert sha(archive) == item['sample_sha256'] and sha(ckpt) == item['checkpoint_sha256']
        sample = read(archive.with_suffix('.json'))
        train = read(ckpt.with_suffix('.json'))
        assert item['steps'] == train['steps'] == 212 and item['work'] == train['total_flop'] == 68835999744
        assert train['checkpoint_sha256'] == item['checkpoint_sha256'] and sample['seed'] == SEED
        assert sample['attempted'] == sample['successes'] == 12 and sample['steps'] == 16
        rgbs = []
        with np.load(archive, allow_pickle=False) as packet:
            for j, (entry, identity) in enumerate(zip(sample['rows'], roster, strict=True)):
                assert all(entry[k] == identity[k] for k in ('identity', 'flow_seed'))
                assert entry['failure'] is None
                rgb, ids = packet[f'rgb_{j:02}'], packet[f'ids_{j:02}']
                assert rgb_hash(rgb) == entry['rgb_sha256'] and ids.shape == (SIZE,)
                np.testing.assert_array_equal(anchors.med.scan(anchors.med.residual(rgb, name)), ids)
                rgbs.append(rgb)
        result[name], proof[name] = np.stack(rgbs), item
    archive = OLD / f'samples/36-{SEED}-bpe.npz'
    ckpt = OLD / f'train/36-{SEED}-bpe.pt'
    train, sample = (read(p.with_suffix('.json')) for p in (ckpt, archive))
    assert train['work'] == 68854900608 and len(train['trace']) == 61
    assert sha(ckpt) == train['checkpoint_sha256'] == sample['checkpoint_sha256']
    assert sha(archive) == sample['sha256'] and sample['attempted'] == 12 and sample['steps'] == 16
    words = anchors.med.baseline.table(anchors.WORDS)[1]
    assert len(words) == 1280
    exact, reach = [], []
    with np.load(archive, allow_pickle=False) as packet:
        for j, (entry, identity) in enumerate(zip(sample['rows'], roster, strict=True)):
            assert all(entry[k] == v for k, v in identity.items()) and entry['failure'] is None
            for which, dst, pixels, ids in (('exact', exact, 'bpe', 'ids'), ('reach', reach, 'reach_rgb', 'reach_ids')):
                rgb = packet[f'{pixels}_{j:02}']
                decoded = flow.pilot.pixels(flow.pilot.pixel_rows(words, packet[f'{ids}_{j:02}']))
                np.testing.assert_array_equal(decoded, rgb)
                assert rgb_hash(rgb) == entry[f'{which}_sha256']
                dst.append(rgb)
    result.update(bpe=np.stack(exact), bpe_reach=np.stack(reach))
    proof['bpe'] = {'checkpoint': str(ckpt), 'checkpoint_sha256': sha(ckpt), 'sample': str(archive),
                    'sample_sha256': sha(archive), 'steps': 61, 'work': train['work']}
    return result, proof


def prepare(out):
    fit, ref, labels, roles = truth()
    packed = scan(np.concatenate((fit, ref)))
    high, low = split(packed)
    np.testing.assert_array_equal(join(high, low), packed)
    np.testing.assert_array_equal(np.stack([restore(h, l) for h, l in zip(high, low, strict=True)]),
                                  np.concatenate((fit, ref)))
    all_values = np.arange(256, dtype=np.uint8)
    np.testing.assert_array_equal(join(*split(all_values)), all_values)
    role288 = read(OLD / 'inputs-lock.json')['identities']
    assert len({row['identity'] for row in role288}) == 12 and len({row['flow_seed'] for row in role288}) == 12
    _, pinned = read_anchors(role288, roles)
    roster = [dict(row, low_seed=seed_for(row['identity'])) for row in role288]
    assert len({i[key] for i in roster for key in ('flow_seed', 'low_seed')}) == 24
    ledger = CompleteBudget(HALF)
    while ledger.fits_closer(ONE_STEP):
        ledger.commit(ONE_STEP)
    assert ledger.steps == 299 and ledger.total == 34389688320
    covered = read(QC / 'qualification.json')
    assert 'coverage' in covered['gated_readouts'] and not covered['formal_or_sealed_read']
    assert sha(QC / 'controls.npz') == covered['controls_sha256']
    with np.load(QC / 'controls.npz', allow_pickle=False) as pc:
        np.testing.assert_array_equal(pc['reference__original__rgb'], ref)
        np.testing.assert_array_equal(pc['ref_labels'], labels)
    file = out / 'planes.npz'
    with file.open('xb') as fp:
        np.savez_compressed(fp, high=high, low=low, fit=fit, reference=ref, labels=labels)
    save(out / 'lock.json', {'fit': roles['fit'], 'reference': roles['seen_diagnostic'], 'roster': roster,
         'anchors': pinned, 'planes_sha256': sha(file), 'protocol_sha256': sha(HERE / 'protocol.md'),
         'coverage_qualification_sha256': sha(QC / 'qualification.json'),
         'radius': covered['coverage']['radius'], 'images_verified': len(packed),
         'all_byte_values_verified': 256, 'per_stage_target': HALF, 'per_stage_updates': ledger.steps,
         'per_stage_work': ledger.total, 'per_arm_work': ledger.total * 2, 'formal_or_sealed_read': False})
    print('All 100 RGB8 sources round trip; same-budget CPU anchors verified.', flush=True)


def forward_meter(model):
    record = []
    def trace(_, args, output):
        record.append((list(args[0].shape), list(output.shape)))
    handles = [layer.register_forward_hook(trace) for layer in (model.input, model.body, model.head)]
    weights = [tuple(layer.weight.shape) for layer in (model.input, model.body, model.head)]
    return record, handles, weights


def train_stage(out, stage, high, low, target_updates):
    torch.manual_seed(SEED)
    model = BitEndpoint()
    initial = digest(torch.cat([p.detach().flatten() for p in model.parameters()]))
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
    ledger = CompleteBudget(HALF)
    shape, hooks, weights = forward_meter(model)
    truth = high if stage == 'upper' else low
    information = normalized_context(high) if stage == 'conditional' else torch.zeros_like(high, dtype=torch.float32)
    active = torch.ones((2, SIZE), dtype=torch.bool)
    records = []
    started = perf_counter()
    profiled = None
    try:
        for step, selection in enumerate(batches(SEED, len(high))):
            if not ledger.fits_closer(ONE_STEP):
                break
            ids, context = truth[selection], information[selection]
            seed = anchors.old_high.noise_seed(SEED, step)
            rng = torch.Generator().manual_seed(seed)
            time = torch.rand(2, generator=rng)
            noisy = flow.pilot.transition(ids, time, HEAD, rng)
            optimizer.zero_grad(set_to_none=True)
            shape.clear()
            if step == 0:
                with FlopCounterMode(display=False) as counter:
                    loss = F.cross_entropy(model(noisy, time, active, context), ids)
                    loss.backward()
                profiled = counter.get_total_flops()
                assert profiled == ONE_STEP
            else:
                loss = F.cross_entropy(model(noisy, time, active, context), ids)
                loss.backward()
            assert torch.isfinite(loss)
            terms = convolution_terms(shape, weights)
            work = sum(sum(k.values()) for k in terms.values())
            assert work == ONE_STEP
            optimizer.step()
            ledger.commit(work)
            records.append({'step': step + 1, 'fit_slots': selection, 'loss': float(loss.detach()),
                'terms': terms, 'shapes': list(shape), 'seed': seed, 'time': time.tolist(),
                'active_model_positions': ids.numel(), 'noisy_sha256': digest(noisy), 'target_sha256': digest(ids),
                'context_sha256': digest(context), 'work': work, 'cumulative': ledger.total})
    finally:
        for hook in hooks:
            hook.remove()
    ledger.check()
    assert ledger.steps == target_updates and all(int(x['step']) == ledger.steps for x in optimizer.state.values())
    path = out / f'stage_{stage}.pt'
    with path.open('xb') as target:
        torch.save({'model': model.state_dict(), 'optimizer': optimizer.state_dict(), 'rng': rng.get_state(),
                    'stage': stage, 'initial': initial, 'work': ledger.total, 'steps': ledger.steps,
                    'lock_sha256': sha(out / 'lock.json')}, target)
    return {'stage': stage, 'sha256': sha(path), 'initial': initial, 'steps': ledger.steps,
            'work': ledger.total, 'first_traced_conv_flop': profiled, 'seconds': perf_counter() - started,
            'positions': sum(row['active_model_positions'] for row in records), 'trace': records}


def train(out):
    lock = read(out / 'lock.json')
    path = out / 'planes.npz'
    assert sha(path) == lock['planes_sha256']
    with np.load(path, allow_pickle=False) as arrays:
        high = torch.tensor(arrays['high'][:80], dtype=torch.long)
        low = torch.tensor(arrays['low'][:80], dtype=torch.long)
    result = {stage: train_stage(out, stage, high, low, lock['per_stage_updates']) for stage in STAGES}
    assert len({part['initial'] for part in result.values()}) == 1
    compare = ('fit_slots', 'terms', 'shapes', 'seed', 'time', 'noisy_sha256', 'target_sha256', 'work')
    for a, b in zip(result['conditional']['trace'], result['control']['trace'], strict=True):
        assert all(a[k] == b[k] for k in compare)
        assert a['context_sha256'] != b['context_sha256']
    assert all(r['work'] == lock['per_stage_work'] for r in result.values())
    save(out / 'train.json', {'lock_sha256': sha(out / 'lock.json'), 'models': result,
        'low_positions_targets_and_noise_equal': True, 'actual_training_examples': 80,
        'stages_executed': len(STAGES), 'two_stage_work_each': result['upper']['work'] + result['control']['work']})
    print('Trained common high and both matched low heads at 299 actual updates per stage.', flush=True)


def trained(out):
    proto = read(out / 'train.json')
    assert proto['lock_sha256'] == sha(out / 'lock.json')
    models = {}
    for stage in STAGES:
        path = out / f'stage_{stage}.pt'
        assert sha(path) == proto['models'][stage]['sha256']
        data = torch.load(path, map_location='cpu', weights_only=True)
        assert data['stage'] == stage and data['lock_sha256'] == proto['lock_sha256']
        model = BitEndpoint()
        model.load_state_dict(data['model'], strict=True)
        models[stage] = model.eval()
    return models


@torch.inference_mode()
def plane(model, seed, information):
    context = normalized_context(torch.tensor(information)[None]) if information is not None else torch.zeros((1, SIZE))
    shape, hook, weights = forward_meter(model)
    tick = perf_counter()
    try:
        def forward(state, time, active):
            return model(state, time, active, context)
        selected, free, sizes, errors, _ = flow.pilot.sample(forward, [SIZE], HEAD, np.ones(HEAD, dtype=int),
            None, seed - (SEED + 3), torch.device('cpu'))
    finally:
        for h in hook:
            h.remove()
    assert not errors and sizes == [SIZE] and selected.shape == (1, SIZE)
    np.testing.assert_array_equal(free, selected)
    assert selected.min() >= 0 and selected.max() < HEAD and len(shape) == 3 * STEPS
    work = 0
    for start in range(0, len(shape), 3):
        terms = convolution_terms(shape[start:start + 3], weights)
        work += sum(part['forward'] for part in terms.values())
    assert work == 306708480
    ids = selected[0].astype(np.uint8)
    return ids, {'seed': seed, 'condition_high_sha256': digest(information) if information is not None else None,
                 'end_sha256': digest(ids), 'forward_calls': STEPS, 'forward_flop': work,
                 'positions_per_call': SIZE, 'seconds': perf_counter() - tick}


def sample(out):
    lock = read(out / 'lock.json')
    roster = lock['roster']
    models = trained(out)
    highs, high_proof = zip(*(plane(models['upper'], item['flow_seed'], None) for item in roster), strict=True)
    images, lows, cases = {a: [] for a in ARMS}, {a: [] for a in ARMS}, {a: [] for a in ARMS}
    for i, row in enumerate(roster):
        wrong = (i + 1) % len(roster)
        arms = {'conditional': (models['conditional'], highs[i], i), 'control': (models['control'], None, None),
                'wrong_high': (models['conditional'], highs[wrong], wrong)}
        for arm in ARMS:
            started = perf_counter()
            if arm == 'midpoint':
                low, detail, source = np.full(SIZE, 8, dtype=np.uint8), None, None
            else:
                model, context, source = arms[arm]
                low, detail = plane(model, row['low_seed'], context)
            rgb = restore(highs[i], low)
            restored_h, restored_l = split(scan(rgb[None])[0])
            np.testing.assert_array_equal(restored_h, highs[i])
            np.testing.assert_array_equal(restored_l, low)
            images[arm].append(rgb)
            lows[arm].append(low)
            cases[arm].append({'identity': row['identity'], 'high_sha256': digest(highs[i]),
                'low_sha256': digest(low), 'rgb_sha256': rgb_hash(rgb), 'low': detail,
                'condition_source_slot': source, 'low_stage_to_verified_rgb_seconds': perf_counter() - started})
    with (out / 'samples.npz').open('xb') as file:
        np.savez_compressed(file, high=np.stack(highs), **{f'{a}__rgb': np.stack(x) for a, x in images.items()},
                            **{f'{a}__low': np.stack(x) for a, x in lows.items()})
    save(out / 'sample.json', {'samples_sha256': sha(out / 'samples.npz'), 'train_receipt_sha256': sha(out / 'train.json'),
        'high': [{**row, **p} for row, p in zip(roster, high_proof, strict=True)], 'arms': cases,
        'attempted_each': len(roster), 'valid_each': {a: len(x) for a, x in images.items()},
        'output_shape': [32, 32, 3], 'symbol_slots_per_stage': SIZE, 'forward_calls_per_main_rgb': 32,
        'forward_flop_per_main_rgb': 613416960, 'target_high_read_at_sampling': False})
    print('All main and fixed condition controls decoded and re-encoded to RGB8.', flush=True)


def diagnostic(out, models):
    with np.load(out / 'planes.npz', allow_pickle=False) as arrays:
        high = torch.tensor(arrays['high'][80:], dtype=torch.long)
        low = torch.tensor(arrays['low'][80:], dtype=torch.long)
    cases = {'true_high': (models['conditional'], normalized_context(high)),
             'wrong_high': (models['conditional'], normalized_context(high.roll(-1, 0))),
             'zero_high': (models['conditional'], torch.zeros_like(high, dtype=torch.float32)),
             'control': (models['control'], torch.zeros_like(high, dtype=torch.float32))}
    result = {}
    with torch.inference_mode():
        for j, t in enumerate((0., .5, 15/16)):
            rows = []
            for i in range(len(low)):
                seed = 291203400 + j * len(low) + i
                time = torch.tensor([t])
                target = low[i:i+1]
                noisy = flow.pilot.transition(target, time, HEAD, torch.Generator().manual_seed(seed))
                active = torch.ones_like(target, dtype=torch.bool)
                observed = {}
                for name, (model, context) in cases.items():
                    logits = model(noisy, time, active, context[i:i+1])
                    observed[name] = {'nll': float(F.cross_entropy(logits, target)),
                                      'accuracy': float((logits.argmax(1) == target).float().mean())}
                rows.append({'development_slot': i, 'seed': seed, 'noisy_sha256': digest(noisy), 'cases': observed})
            result[str(t)] = rows
    return result


def score(out):
    lock = read(out / 'lock.json')
    train = read(out / 'train.json')
    sample = read(out / 'sample.json')
    assert not lock['formal_or_sealed_read'] and not sample['target_high_read_at_sampling']
    assert sha(out / 'samples.npz') == sample['samples_sha256']
    _, ref, labels, roles = truth()
    roster = read(OLD / 'inputs-lock.json')['identities']
    anchors_rgb, old = read_anchors(roster, roles)
    assert old == lock['anchors'] and set(sample['valid_each'].values()) == {12}
    assert sha(QC / 'qualification.json') == lock['coverage_qualification_sha256']
    with np.load(out / 'samples.npz', allow_pickle=False) as packet:
        rgbs = anchors_rgb | {a: packet[a + '__rgb'] for a in ARMS}
        high = packet['high']
        low = {arm: packet[f'{arm}__low'] for arm in ARMS}
    planned = [item['work'] for item in old.values()] + [train['two_stage_work_each']]*2
    assert in_budget(planned, WHOLE) and train['two_stage_work_each'] == 68779376640
    model = ViTForImageClassification.from_pretrained(str(ASSET), local_files_only=True).eval()
    processor = ViTImageProcessor.from_pretrained(str(ASSET), local_files_only=True)
    ref_feat = features(ref, model, processor)
    with np.load(QC / 'controls.npz', allow_pickle=False) as archive:
        np.testing.assert_array_equal(ref_feat, archive['true_ref_cls'])
    panels = {arm: features(im, model, processor) for arm, im in rgbs.items()}
    with np.load(OLD / 'features.npz', allow_pickle=False) as archive:
        np.testing.assert_array_equal(ref_feat, archive['reference'])
        for arm in ('raw', 'med', 'bpe', 'bpe_reach'):
            slot = 'reach' if arm == 'bpe_reach' else arm
            np.testing.assert_array_equal(panels[arm], archive[f'36-{SEED}-{slot}'.replace('-', '_')])
    q = {}
    for other in ('control', 'wrong_high', 'midpoint', 'raw', 'med', 'bpe', 'bpe_reach'):
        pair = summarize_panel({'raw': panels[other], 'conditional': panels['conditional']}, ref_feat, labels, 1)
        q[other] = pair['contrasts']['conditional_minus_raw']
    coverage = {arm: cover(im, ref_feat, lock['radius']) for arm, im in panels.items()}
    changed = [[k] for k in range(len(labels))] + [np.flatnonzero(labels == c).tolist() for c in np.unique(labels)]
    dropped = []
    for idx in changed:
        kept = np.setdiff1d(np.arange(len(labels)), idx)
        counts = [cover(panels[arm], ref_feat, lock['radius'], kept)['covered'] for arm in ('conditional', 'control')]
        dropped.append({'dropped_reference_slots': idx, 'conditional_minus_control': counts[0] - counts[1]})
    cov_delta = coverage['conditional']['covered'] - coverage['control']['covered']
    mmd_gate = q['control']['effect'] <= -.25 and q['control']['basic95'][1] < 0
    cover_gate = cov_delta >= 2 and min(row['conditional_minus_control'] for row in dropped) > 0
    opposite = (mmd_gate and cov_delta < 0) or (cover_gate and q['control']['effect'] > 0)
    for arm in ARMS:
        np.testing.assert_array_equal(np.stack([restore(h, u) for h, u in zip(high, low[arm], strict=True)]), rgbs[arm])
    from cifar10_discrete_fm_smoke import mmd
    with (out / 'features.npz').open('xb') as fp:
        np.savez_compressed(fp, reference=ref_feat, **panels)
    save(out / 'report.json', {'mmd2': {arm: mmd(x, ref_feat) for arm, x in panels.items()},
         'conditional_minus': q, 'coverage': coverage, 'coverage_delta': cov_delta, 'coverage_reference_delete': dropped,
         'gates': {'mmd': mmd_gate, 'coverage': cover_gate, 'opposite': opposite,
                   'advance': bool((mmd_gate or cover_gate) and not opposite)},
         'development_diagnostics': diagnostic(out, trained(out)), 'features_sha256': sha(out / 'features.npz'),
         'low_rgb_byte_difference_limit': 15,
         'changed_low_fraction': {arm: float((low['conditional'] != low[arm]).mean()) for arm in ARMS if arm != 'conditional'},
         'budget': {'target': WHOLE, 'values': planned, 'shared_high_plus_one_low_each': True},
         'formal_or_sealed_read': False})
    print('Scored actual RGB8 on the frozen panel and tested real low-bit conditioning.', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('phase', choices=('prepare', 'train', 'sample', 'score'))
    opts = parser.parse_args()
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    torch.set_num_threads(1)
    if psutil.virtual_memory().available < 4 * 1024**3:
        raise RuntimeError('Insufficient host memory for the CPU bit-plane pilot')
    {'prepare': prepare, 'train': train, 'sample': sample, 'score': score}[opts.phase](opts.out)


if __name__ == '__main__':
    main()
