"""Compare one native segmented joint readout with the existing FM group readout."""

from argparse import ArgumentParser
import ctypes
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import psutil
import torch
from torch.nn import functional as F

import cifar10_fm_firstbyte as old
from cifar10_fm_sample_shards import generate


ROOT = Path('tmp/2026-12-11-cifar-fm-firstbyte-packed')
ARMS = ('dense', 'legacy', 'segmented')


class JointReadout:
    def __init__(self, head, library):
        self.packed = old.PackedProjection(head)
        roots, sizes = [], []
        for size, groups, _, _ in self.packed.segments:
            roots.extend(groups.tolist())
            sizes.extend([size] * len(groups))
        self.roots = np.ascontiguousarray(roots, dtype=np.int32)
        self.offsets = np.ascontiguousarray(np.r_[0, np.cumsum(sizes)], dtype=np.int32)
        self.ids = np.argsort(self.packed.restore.numpy()).astype(np.int32)
        expected = [i for g in self.roots for i in head.layout.groups[g]]
        assert self.ids.tolist() == expected and len(set(expected)) == self.offsets[-1]
        assert len(self.packed.weight) == sum(group_size for group_size in sizes if group_size > 1)
        self.library = ctypes.CDLL(str(library.resolve()))
        self.kernel = self.library.firstbyte_normalize
        addr = ctypes.c_void_p
        n = ctypes.c_size_t
        self.kernel.argtypes = [addr, addr, n, addr, addr, addr, n, n, n, ctypes.c_int, addr]
        self.kernel.restype = None

    def project(self, hidden):
        root = self.packed.root(hidden).log_softmax(-1)
        members = F.linear(hidden, self.packed.weight, self.packed.bias)
        return root, members

    def group_reference(self, root, members):
        output = torch.empty((*root.shape[:-1], len(self.ids)), dtype=root.dtype)
        for size, groups, segment, ids in self.packed.segments:
            value = root[..., groups]
            if size > 1:
                shape = (*root.shape[:-1], len(groups), size)
                value = (value.unsqueeze(-1) + members[..., segment].reshape(shape).log_softmax(-1)).flatten(-2)
            output[..., ids] = value
        return output

    def normalize(self, root, members):
        if root.device.type != 'cpu' or members.device.type != 'cpu':
            raise ValueError('Segmented readout requires CPU tensors')
        if root.dtype not in (torch.float32, torch.bfloat16) or members.dtype != root.dtype:
            raise ValueError('Expected matching FP32 or BF16 projections')
        if root.shape[-1] != len(self.roots) or members.shape != (*root.shape[:-1], len(self.packed.weight)):
            raise ValueError('Projection shape does not match frozen vocabulary')
        r = root.float().contiguous().reshape(-1, len(self.roots))
        m = members.float().contiguous().reshape(len(r), -1) if len(r) else members.float().reshape(0, len(self.packed.weight))
        out = torch.empty((*root.shape[:-1], len(self.ids)), dtype=torch.float32)
        self.kernel(r.data_ptr(), m.data_ptr(), len(r), self.roots.ctypes.data, self.offsets.ctypes.data,
                    self.ids.ctypes.data, len(self.roots), m.shape[1], len(self.ids),
                    int(root.dtype == torch.bfloat16), out.data_ptr())
        return out.to(root.dtype)


class Observer:
    def __init__(self, model, arm, readout, capture=False):
        self.model, self.arm, self.readout = model, arm, readout
        self.capture = capture
        self.states = []
        self.times = dict.fromkeys(('trunk_s', 'projection_s', 'normalize_s', 'restore_s', 'normalize_restore_s'), 0.)
        self.steps = 0

    def __call__(self, state, time, active):
        if self.capture:
            self.states.append(digest(state))
        began = perf_counter()
        hidden = self.model.hidden(state, time, active)
        present = perf_counter()
        self.times['trunk_s'] += present - began
        if self.arm == 'dense':
            output = self.model.head(hidden).transpose(1, 2)
            self.times['projection_s'] += perf_counter() - present
        else:
            root, members = self.readout.project(hidden.transpose(1, 2))
            projected = perf_counter()
            self.times['projection_s'] += projected - present
            if self.arm == 'legacy':
                packed = self.readout.group_reference(root, members)
                ready = perf_counter()
                output = packed.index_select(-1, self.readout.packed.restore)
                self.times['normalize_s'] += ready - projected
                self.times['restore_s'] += perf_counter() - ready
            else:
                output = self.readout.normalize(root, members)
            self.times['normalize_restore_s'] += perf_counter() - projected
        self.steps += 1
        return output.transpose(1, 2)


def digest(tensor):
    return sha256(tensor.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def cache_case(readout, root, members, mask, widths):
    previous = readout.group_reference(root, members).index_select(-1, readout.packed.restore)
    updated = readout.normalize(root, members)
    old_prob, new_prob = [a[mask].float().double().softmax(-1) for a in (previous, updated)]
    old_width, new_width = [
        torch.stack([a[:, widths == w].sum(1) for w in np.unique(widths)], 1)
        for a in (old_prob, new_prob)
    ]
    n = len(old_prob)
    score_delta = (previous.float()[mask] - updated.float()[mask]).abs()
    width_delta = (old_width - new_width).abs()
    draws, states = [], []
    for scores in (previous, updated):
        rng = torch.Generator().manual_seed(773827)
        draws.append(digest(torch.multinomial(scores[mask].softmax(1), 1, generator=rng)))
        states.append(digest(rng.get_state()))
    groups = readout.roots[np.diff(readout.offsets) == 1]
    ids = readout.ids[readout.offsets[:-1][np.diff(readout.offsets) == 1]]
    assert torch.equal(updated[..., ids], root[..., groups])
    max_prob = float((old_prob - new_prob).abs().max())
    max_width = float(width_delta.max())
    max_score = float(score_delta.max())
    mass_error = float((updated[mask].float().double().exp().sum(1) - 1).abs().max())
    if root.dtype == torch.float32:
        numeric_ok = max(max_prob, max_width, max_score, mass_error) <= 2e-6
    else:
        _, exponent = torch.frexp(previous.float()[mask].abs())
        ulp = torch.ldexp(torch.ones_like(score_delta), exponent - 8)
        numeric_ok = bool((score_delta <= ulp).all())
    return {'rows': n, 'pad': int(mask.numel()) - n, 'max_abs_logp': max_score,
            'changed_score_cells': int(score_delta.count_nonzero()), 'max_abs_prob': max_prob,
            'max_abs_width_prob': max_width, 'max_abs_joint_mass_error': mass_error,
            'numeric_ok': numeric_ok, 'draw_equal': draws[0] == draws[1],
            'rng_equal': states[0] == states[1], 'draw_digests': draws, 'rng_digests': states}


def verify_cache(model, readout, fit, layout):
    indices = next(iter(old.pair.base.batches(old.SEED, 80)))
    x, time, _, active = old.make_batch(fit, old.SEED, 0, indices)
    hidden = model.hidden(x, time, active).transpose(1, 2)
    root, members = readout.project(hidden)
    expected = readout.packed(hidden)
    actual = readout.group_reference(root, members).index_select(-1, readout.packed.restore)
    assert torch.equal(expected, actual), 'Instrumented legacy path changed'
    assert not active.all(), 'Cached arithmetic must cover PAD'
    np.testing.assert_array_equal(np.sort(readout.ids), np.arange(len(layout.first)))
    # Small logit differences near the BF16 spacing, with nearly tied roots and group members.
    near_root_logits = torch.arange(256).remainder(9).float().mul(0.0007).repeat(77, 1)
    near_member = torch.arange(members.shape[-1]).remainder(7).float().mul(0.001).repeat(77, 1)
    near_mask = torch.arange(77) < 71
    cases = {}
    for dtype in (torch.float32, torch.bfloat16):
        cases[f'true_b2_{dtype}'] = cache_case(readout, root.to(dtype), members.to(dtype), active, layout.widths)
        near_root = near_root_logits.to(dtype).log_softmax(-1)
        cases[f'near_tie_{dtype}'] = cache_case(readout, near_root, near_member.to(dtype), near_mask, layout.widths)
    return cases


def one_image(model, arm, readout, words, codec, key, capture):
    timer, details, draws = {}, {}, []
    observer = Observer(model, arm, readout, capture)
    original = torch.multinomial

    def sampled(*args, **kwargs):
        value = original(*args, **kwargs)
        draws.append({'shape': list(args[0].shape), 'ids': digest(value),
                      'rng': digest(kwargs['generator'].get_state())})
        return value

    with patch.object(torch, 'multinomial', sampled if capture else original):
        began = perf_counter()
        status, ids, free, rgb = generate(observer, words, None, [key], timings=timer,
                                         endpoint=old.exact_endpoint(words, codec, details))[0]
        elapsed = perf_counter() - began
    table = details.pop('width_log_mass', None)
    assert observer.steps == 16
    output = {'ids': ids, 'free': free, 'rgb': rgb}
    if table is not None:
        output['width_log_mass'] = table
    stats = key | status | observer.times | timer | details | {'arm': arm, 'total_s': elapsed, 'steps': observer.steps}
    return stats, output, {'states': observer.states, 'draws': draws}


def equal_outputs(before, after):
    return {k: np.array_equal(before[k], after[k]) for k in ('ids', 'free', 'rgb')}


def median_by_panel(rows, names):
    fields = ['total_s', 'flow_s', 'trunk_s', 'projection_s', 'normalize_s', 'restore_s',
              'normalize_restore_s', 'prepare_fp64_s', 'suffix_s', 'exact_draw_s', 'decode_s']
    result = {}
    for panel in names:
        result[panel] = {}
        for arm in ARMS:
            subset = [x for x in rows if x['panel'] == panel and x['arm'] == arm]
            result[panel][arm] = {}
            for field in fields:
                identities = sorted({row['identity'] for row in subset})
                per_identity = [np.median([row[field] for row in subset if row['identity'] == identity])
                                for identity in identities]
                result[panel][arm][field] = float(np.median(per_identity))
    return result


@torch.inference_mode()
def run(out, library):
    out.mkdir(exist_ok=False)
    began = perf_counter()
    words, codec, streams, _, _, lock, models, checks = old.read_models()
    dense = models[old.SEED, 'dense']
    reference = old.ar.old.Stream('bpe')
    assert reference.words == words
    layout = old.ar.Layout(reference)
    factor = old.FactorFlow(dense, layout).eval()
    readout = JointReadout(factor.head, library)
    models = {'dense': dense, 'legacy': factor, 'segmented': factor}
    cold = perf_counter() - began
    previous = old.ROOT / 'run-r01'
    previous_lock = old.READ(previous / 'lock.json')
    panels = {'original': lock['identities'][:4], 'second': lock['identities'][4:8]}
    assert panels['original'] == previous_lock['identities']
    assert len({k['identity'] for values in panels.values() for k in values}) == 8
    old.SAVE(out / 'lock.json', {'protocol': old.SHA(ROOT / 'protocol.md'), 'script': old.SHA(Path(__file__)),
        'c_source': old.SHA(Path(__file__).with_suffix('.c')), 'library': old.SHA(library),
        'previous_lock': old.SHA(previous / 'lock.json'), 'checkpoints': checks, 'panels': panels,
        'word_sha256': old.SHA(old.pair.WORDS), 'torch': str(torch.__version__), 'cpu_threads': torch.get_num_threads(),
        'formal_or_sealed_read': False})
    checks = verify_cache(factor, readout, streams['fit', 'bpe'], layout)
    old.SAVE(out / 'cache.json', checks)
    print('Validated real cached group projections and BF16 near ties', flush=True)
    paired = []
    for panel, keys in panels.items():
        for j, key in enumerate(keys):
            samples, traces, failures = {}, {}, {}
            for arm in ('legacy', 'segmented'):
                stats, samples[arm], traces[arm] = one_image(models[arm], arm, readout, words, codec, key, True)
                np.savez_compressed(out / f'{panel}-{j}-{arm}.npz', **samples[arm])
                assert stats['steps'] == 16
                failures[arm] = stats['failure']
            values = equal_outputs(samples['legacy'], samples['segmented'])
            archive = None
            if panel == 'original':
                with np.load(previous / f'factor-{j:02}.npz', allow_pickle=False) as record:
                    archive = equal_outputs(record, samples['legacy'])
            width_difference = None
            if all(failure is None for failure in failures.values()):
                width_difference = float(np.max(abs(samples['legacy']['width_log_mass']
                                                   - samples['segmented']['width_log_mass'])))
            paired.append({'panel': panel, 'key': key, 'equal_outputs': values, 'failures': failures,
                'legacy_matches_archive': archive, 'equal_states': traces['legacy']['states'] == traces['segmented']['states'],
                'equal_draws_rng': traces['legacy']['draws'] == traces['segmented']['draws'],
                'max_width_log_mass_diff': width_difference,
                'trace': traces})
        print(f'Paired original trajectories and RGB8 for {panel}', flush=True)
    old.SAVE(out / 'paired.json', paired)
    for arm in ARMS:
        one_image(models[arm], arm, readout, words, codec, panels['original'][0], False)
    rows = []
    for panel, keys in panels.items():
        for trial in range(3):
            for j, key in enumerate(keys):
                shift = (j + trial) % len(ARMS)
                for arm in ARMS[shift:] + ARMS[:shift]:
                    stats, data, _ = one_image(models[arm], arm, readout, words, codec, key, False)
                    rows.append(stats | {'panel': panel, 'trial': trial,
                                        'rgb_sha256': sha256(data['rgb'].tobytes()).hexdigest()})
        print(f'Completed three interleaved timing repeats for {panel}', flush=True)
    old.SAVE(out / 'timed.json', rows)
    summaries = median_by_panel(rows, panels)
    ratios = {k: {'segmented_over_dense': s['segmented']['total_s'] / s['dense']['total_s'],
                  'segmented_over_legacy': s['segmented']['total_s'] / s['legacy']['total_s'],
                  'normalize_restore_recovered': 1 - s['segmented']['normalize_restore_s'] / s['legacy']['normalize_restore_s']}
              for k, s in summaries.items()}
    eq = all(v['numeric_ok'] and v['draw_equal'] and v['rng_equal'] for v in checks.values())
    eq = eq and all(all(v is None for v in r['failures'].values())
                    and all(r['equal_outputs'].values()) and r['equal_states'] and r['equal_draws_rng']
                    and (r['legacy_matches_archive'] is None or all(r['legacy_matches_archive'].values())) for r in paired)
    costs = old.READ(previous / 'report.json')['engineering_gates']
    gates = {'strict_equivalence': eq, 'output_legal': all(r['failure'] is None for r in rows),
             'training_flop_unchanged': costs['flop'], 'training_update_unchanged': costs['cpu_update'],
             'normalize_restore': all(r['normalize_restore_recovered'] >= .8 for r in ratios.values()),
             'rgb_endpoint': all(r['segmented_over_dense'] <= 1.1 for r in ratios.values())}
    old.SAVE(out / 'report.json', {'cold_model_and_setup_s': cold, 'by_panel': summaries, 'ratios': ratios,
        'timed_rows': len(rows), 'gates': gates, 'eligible_for_short_training': all(gates.values())})


if __name__ == '__main__':
    ap = ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--library', type=Path, required=True)
    args = ap.parse_args()
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    assert psutil.virtual_memory().available >= 4 * 2**30
    run(args.out, args.library)
