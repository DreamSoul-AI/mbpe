"""Audit observed CIFAR-10 generation scores at generator-only and setup-inclusive cost."""
import argparse
from hashlib import sha256
from itertools import combinations, product
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
import psutil
import torch
from transformers import ViTForImageClassification, ViTImageProcessor

import cifar10_bpe_fit_exposure as bpe_codec
from cifar10_discrete_fm_smoke import ASSET, features, mmd
from cifar10_fm_blind_decision import frequencies, kernel, sampled_effect
from cifar10_fm_cost_ledger import FROZEN, cost, encoder_work, read, sha, stop
from cifar10_fm_length_template import save

ROOT = Path('tmp')
ARMS = ('raw', 'bpe', 'pixel', 'vae', 'vq')
QUALITY_NAMES = dict(zip(ARMS, ('raw', 'bpe', 'pixels_continuous', 'vae_latent', 'vq_latent'), strict=True))
SOURCES = {
    'pixel': ('2026-12-01-cifar-cont-flow/gpu', '2026-12-01-cifar-cont-flow-38/gpu', '2026-12-02-cifar-cont-flow-40/verified'),
    'vae': ('2026-12-01-cifar-vae-flow/gpu', '2026-12-02-cifar-vae-flow-38/gpu', '2026-12-02-cifar-vae-flow-40/verified'),
    'vq': ('2026-12-01-cifar-vq-flow/matched-gpu', '2026-12-02-cifar-vq-flow-38/gpu', '2026-12-02-cifar-vq-flow-40/verified'),
}
ATTRIBUTION = ROOT/'2026-12-04-cifar-codec-attribution/run-r02'
BENCH = ROOT/'2026-12-04-cifar-dev-budget24/run'
FIT80 = ROOT/'2026-12-02-cifar-bpe-fit80/verified'
BPE_RUNS = {power: ROOT/f'2026-12-02-cifar-bpe-fit80-flow{power}/verified' for power in (38, 40)}
RAW_HIGH = ROOT/'2026-12-02-cifar-fm-40/verified'
SEED = 291203


def fit_codec(roles):
    panel = ROOT/'2026-12-08-cifar-vocab-coverage/run'
    assert read(panel/'frozen-roles.json')['hashes_ordered'] == roles['fit'] + roles['seen_diagnostic']
    binding = read(panel/'protocol.json')
    assert binding['streams_sha256'] == sha(panel/'streams.npz') and not binding['formal_data_read']
    trained = read(FIT80/'report.json')
    with np.load(panel/'streams.npz', allow_pickle=False) as data:
        raw = data['raw']
    table_path = FIT80/'fit80-bpe.json'
    assert trained['fit80_sha256'] == sha(table_path) and trained['fit_identity'] == roles['fit']
    assert bpe_codec.__version__ == trained['tokenizers_version']
    loaded = bpe_codec.table(table_path)
    wall, cpu = perf_counter(), process_time()
    rows = bpe_codec.encode(loaded, raw)
    wall, cpu = perf_counter()-wall, process_time()-cpu
    for original, row, digest in zip(raw, rows, roles['fit'] + roles['seen_diagnostic'], strict=True):
        decoded = b''.join(loaded[1][index] for index in row)
        assert decoded == original.tobytes()
        assert sha256(bpe_codec.pilot.pixels(np.frombuffer(decoded, np.uint8)).tobytes()).hexdigest() == digest
    lengths = list(map(len, rows[:80]))
    with np.load(FIT80/'streams.npz', allow_pickle=False) as archive:
        np.testing.assert_array_equal(np.concatenate(rows[:80]), archive['fit80_ids'])
        np.testing.assert_array_equal(lengths, archive['fit80_lengths'])
    return lengths, loaded[1], {'historical_fit': trained['train_cost'], 'dict_bytes': table_path.stat().st_size,
        'dictionary_sha256': sha(table_path), 'tokenizers': bpe_codec.__version__, 'replayed_and_decoded': len(rows),
        'fit_bytes': int(raw[:80].size), 'fit_tokens': sum(lengths), 'seen_bytes': int(raw[80:].size),
        'seen_tokens': sum(map(len, rows[80:])), 'replay_encode_and_verify_wall_s': wall,
        'replay_encode_and_verify_cpu_s': cpu, 'production_preencode_wall_s_by_power': {
            str(power): read(path/'protocol.json')['fitting_preencode_s'] for power, path in BPE_RUNS.items()}}


def one_time(roles):
    root = {'vae': ROOT/'2026-12-01-cifar-vae-flow/cpu', 'vq': ROOT/'2026-12-01-cifar-vq-flow/matched-verified'}
    result = {}
    for arm, folder in root.items():
        report = read(folder/'codec-report.json')
        assert read(folder/'codec-protocol.json')['fit'] == roles['fit'] and report['gate']
        train = report.get('train_flop', report.get('counted_training_flop'))
        conv, matmul = encoder_work(arm == 'vq', len(roles['fit']))
        decoder_convolution = 2*(8**2*16*32*3**2 + 8**2*32*32*4**2 + 16**2*32*3*4**2)
        result[arm] = {'fit_flop': train, 'encode_convolution_flop': conv, 'encode_matmul_flop': matmul,
            'exclusive_flop': train+conv+matmul, 'codec_sha256': sha(folder/f'{arm}{"vae" if arm == "vq" else ""}.pt'),
            'fit_device': 'cpu', 'prep_execution_device': 'cuda:0',
            'decoder_convolution_flop_per_generated_rgb8': decoder_convolution}
    return result


def encoder_reuse_receipts(codec):
    for arm, info in codec.items():
        artifacts = []
        for rel in SOURCES[arm]:
            folder = ROOT/rel
            report = read(folder/'report.json')
            if arm == 'vae':
                array = np.load(folder/'fit-normalized.npy', allow_pickle=False)
                assert array.shape == (80,1024) and array.dtype == np.float32
            else:
                with np.load(folder/'endpoint.npz', allow_pickle=False) as archived:
                    array = archived['fit_codes']
                assert array.shape == (80,64) and array.dtype == np.int64
            assert report['encode_s'] > 0
            artifacts.append({'stored_payload_sha256': sha256(array.tobytes()).hexdigest(),
                              'reencoded_wall_s': report['encode_s'], 'source': str(folder)})
        assert len({row['stored_payload_sha256'] for row in artifacts}) == 1
        info['cache_binding'] = artifacts


def archived_training(roles, codec, lengths):
    old = read(ROOT/'2026-12-01-cifar-cost-ledger/final.json')['archived']
    rows = {'raw': {p: {k: old['raw'][str(p)][k] for k in ('steps', 'generator_flop')} for p in (36, 38)}, 'bpe': {}}
    raw_protocol = read(RAW_HIGH/'protocol.json')
    assert raw_protocol['fit_sha256'] == read(BPE_RUNS[40]/'protocol.json')['fit_sha256']
    assert raw_protocol['training_seed'] == raw_protocol['schedule_seed'] == SEED
    raw = read(RAW_HIGH/'report.json')['raw']['40']
    rows['raw'][40] = {'steps': raw['steps'], 'generator_flop': raw['work']}
    for power, folder in BPE_RUNS.items():
        report, proto = read(folder/'report.json'), read(folder/'protocol.json')
        assert proto['training_seed'] == proto['schedule_seed'] == SEED
        assert proto['vocabulary_sha256'] == sha(FIT80/'fit80-bpe.json') and not proto['reference_loaded']
        rows['bpe'][power] = {'steps': report['steps'], 'generator_flop': report['work']}
    for arm, paths in SOURCES.items():
        rows[arm] = {}
        for power, rel in zip((36, 38, 40), paths, strict=True):
            folder = ROOT/rel
            report, proto = read(folder/'report.json'), read(folder/'protocol.json')
            assert proto['fit'] == roles['fit'] and proto['seed'] == SEED and proto['device'] == 'cuda:0'
            assert not proto['reference_loaded']
            if arm in codec:
                assert proto['codec_sha256'] == codec[arm]['codec_sha256']
            trace = report.get('trace', report.get('train'))
            work = report.get('flop', report.get('generator_shape_flop'))
            for step in trace:
                shapes = step.get('conv_shapes', step.get('shapes'))
                expected_shapes, parts = cost(arm, shapes[0][0][-1])
                assert [[list(s) for s in pair] for pair in expected_shapes] == shapes
                measured = step.get('conv_train_flop', {k:sum(v.values()) for k,v in step.get('terms', {}).items()})
                assert measured == {k:sum(v.values()) for k,v in parts.items()}
            assert work == len(trace)*sum(measured.values())
            rows[arm][power] = {'steps': len(trace), 'generator_flop': work}
    for arm, powers in rows.items():
        fixed = codec.get(arm, {}).get('exclusive_flop', 0)
        for power, row in powers.items():
            planned = stop(arm, 2**power, SEED, lengths)
            assert (planned['steps'], planned['generator_flop']) == (row['steps'], row['generator_flop'])
            row['setup_flop'] = fixed
            row['exclusive_flop'] = row['generator_flop'] + fixed
            if arm in codec:
                setup = codec[arm]
                row['gpu_generator_and_encode_flop'] = row['generator_flop'] + setup['encode_convolution_flop'] + setup['encode_matmul_flop']
    return rows


def passes(values, target):
    return max(abs(work-target) for work in values)*20 <= target and (max(values)-min(values))*20 <= target


def common_budget(values):
    low, high = min(values),max(values)
    lower = max((20*high+20)//21,20*(high-low))
    upper = (20*low)//19
    return [lower,upper] if lower <= upper else None


def compare_budgets(training, codec, lengths):
    exact = {str(p): {scenario: [arm for arm in ARMS if p in training[arm]
        and passes([training[arm][p][scenario]], 2**p)] for scenario in ('generator_flop', 'exclusive_flop')}
        for p in (36, 38, 40)}
    def align(sets):
        tested = 0
        accepted = []
        for arms in sets:
            for points in product(*(sorted(training[arm]) for arm in arms)):
                tested += 1
                range_ = common_budget([training[arm][p]['exclusive_flop'] for arm, p in zip(arms, points, strict=True)])
                if range_:
                    accepted.append({'arms': arms, 'powers': points, 'centers': range_})
        return {'tested': tested, 'accepted': accepted}

    options = {n: align(combinations(ARMS,n)) for n in (5,4,3)}
    assert not options[5]['accepted'] and not options[4]['accepted'] and options[3]['accepted']
    assert passes([training[arm][38]['generator_flop'] for arm in ARMS], 2**38)
    planned = {str(p): {arm: stop(arm, 2**p, SEED, lengths, codec[arm]['exclusive_flop'])
        for arm in codec} for p in (36, 38, 40)}
    for arm in codec:
        for power in (38, 40):
            status = planned[str(power)][arm]
            assert status['status'] == 'planned'
            status['within_adjacent_saved_training_range'] = training[arm][power-2]['steps'] < status['steps'] < training[arm][power]['steps']
            folder = ROOT/SOURCES[arm][2]
            report = read(folder/'report.json')
            step = report.get('trace', report.get('train'))[status['steps']-1]
            actual = step.get('cumulative', step.get('cumulative_conv_flop'))
            assert actual == status['generator_flop']
            status['trace_prefix_flop'] = actual
            status['trace_receipt_sha256'] = sha(folder/'report.json')
    latent_pair = {str(p): common_budget([training[arm][p]['exclusive_flop'] for arm in codec]) for p in (36,38,40)}
    return {'nominal_support': exact, 'all_archived_candidates_by_arm_count': options, 'planned_latent_full_updates': planned,
        'latent_pair_center_ranges': latent_pair,
        'shared_definition': 'Existing immutable codec marginal generation, prior fit and encoding remain charged to the asset; archival generator processes re-encoded fitting arrays, and nested checkpoints are one training trajectory.'}


def rgb8(image, n):
    assert image.dtype == np.uint8 and image.shape == (n,32,32,3)
    return image


def images(path, n):
    with np.load(path, allow_pickle=False) as data:
        return rgb8(data['rgb'].reshape(n,32,32,3), n)


def discrete_pixels(path, words):
    stored = images(path, 1)[0]
    with np.load(path, allow_pickle=False) as packet:
        ids = packet['ids'].ravel()
    raw = b''.join(words[index] for index in ids)
    assert len(raw) == 3072 and ids.min() >= 0
    np.testing.assert_array_equal(bpe_codec.pilot.pixels(np.frombuffer(raw, np.uint8)), stored)
    return stored


def engine_endpoints(roles, words, training):
    source = read(ATTRIBUTION/'manifest.json')
    proof = read(ATTRIBUTION/'endpoints.json')
    bind = read(ROOT/'2026-12-04-cifar-five-endpoint/cpu/frozen.json')
    assert sha(ATTRIBUTION/'manifest.json') == proof['manifest_sha256'] and not proof['failed']
    assert source['ref_keys'] == roles['seen_diagnostic'] and not source['formal_reference_or_output_read']
    all_ids = [item['identity'] for item in source['identities']]
    assert all_ids == [f'mbpe-dev-budget24-v1-{SEED}-{k:02d}' for k in range(12)]
    assert proof['attempted_each'] == len(all_ids)
    raw_words = [bytes([i]) for i in range(256)]
    result = {'b1_38': {}, 'b1_40': {}, 'b2_38': {}, 'b2_40': {}}
    for arm in ARMS:
        name = QUALITY_NAMES[arm]
        if arm in ('raw','bpe'):
            package = bind['discrete']['raw' if arm == 'raw' else 'bpe_reference']
            assert package['work'] == training[arm][38]['generator_flop']
            assert package['sha256'] == sha(Path(package['path']))
        else:
            package = bind['packages'][name]
            assert package['counted_generator_training_work'] == training[arm][38]['generator_flop']
            folder = Path(package['root'])
            assert package['flow_sha256'] == sha(folder/'flow.pt') and package['protocol_sha256'] == sha(folder/'protocol.json')
        arm_proof = proof['proofs'][name]
        assert [row['identity'] for row in arm_proof] == all_ids
        rows = []
        for row in arm_proof:
            path = Path(row['path'])
            assert sha(path) == row['sha256']
            rows.append(discrete_pixels(path, words if arm == 'bpe' else raw_words)
                        if arm in ('raw','bpe') else images(path,1)[0])
        result['b1_38'][arm] = np.stack(rows)

    design = read(BENCH/'manifest.json')
    assert design['pairs'] == source['identities'] and design['steps'] == 16 and design['batch'] == 1
    for arm, key, table, checkpoint in (('raw','raw40',raw_words,RAW_HIGH/'raw-40.pt'),
                                        ('bpe','bpe80-40',words,BPE_RUNS[40]/'bpe80-40.pt')):
        rows = read(BENCH/f'gen-{key}.json')
        digest = sha(checkpoint)
        assert sha(BENCH/'manifest.json') == rows['manifest_sha256']
        assert len(rows['rows']) == len(all_ids)
        output = []
        for row, item in zip(rows['rows'], design['pairs'], strict=True):
            path = Path(row['path'])
            assert all(row[k] == v for k,v in item.items())
            assert (row['steps'], row['tensor_batch'], row['power'], row['failure']) == (16, 1, 40, None)
            assert row['checkpoint_sha256'] == digest and sha(path) == row['sha256']
            output.append(discrete_pixels(path, table))
        result['b1_40'][arm] = np.stack(output)

    for arm, folders in SOURCES.items():
        for power, rel in zip((38,40),folders[1:],strict=True):
            folder = ROOT/rel
            proto, report = read(folder/'protocol.json'), read(folder/'report.json')
            assert proto['sample_identities'] == list(range(20)) and proto.get('batch',2) == 2
            assert proto.get('steps',proto.get('solver_steps')) == 16 and proto['seed'] == SEED
            recs = report.get('sample',report.get('samples',report.get('stages')))
            assert [row.get('first',row.get('first_identity')) for row in recs] == list(range(0,20,2))
            assert report['generated'] == 20 and report['failed'] == 0
            result[f'b2_{power}'][arm] = images(folder/'endpoint.npz',20)
    return result


def summarize_panel(panels, ref, labels, cluster):
    rng = np.random.default_rng(291203047)
    n = len(next(iter(panels.values())))
    rw = frequencies(rng, labels, 999)
    generated = frequencies(rng, np.zeros(n//cluster),999).repeat(cluster,axis=1)
    absolute = {arm:float(mmd(values,ref)) for arm,values in panels.items()}
    # Same generated requests and reference resamples for every contrast.
    cross = {arm:kernel(x,ref) for arm,x in panels.items()}
    within = {arm:kernel(x,x) for arm,x in panels.items()}
    reference = 'raw' if 'raw' in panels else 'vae'
    effects = {}
    for arm in set(panels)-{reference}:
        point = absolute[arm]-absolute[reference]
        draw = sampled_effect(within[arm]-within[reference],cross[arm]-cross[reference],generated,rw)
        effects[f'{arm}_minus_{reference}'] = {'effect':point,'basic95':(2*point-np.quantile(draw,[.975,.025])).tolist()}
    return {'mmd2':absolute,'contrasts':effects,'requests_each':n,'legal_each':n,'resampling_cluster_size':cluster,
            'reference_images':len(labels),'training_seed':SEED}


def run(out):
    started = perf_counter()
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    torch.set_num_threads(1)
    frozen = read(FROZEN)
    roles = frozen['roles']
    assert len(set(roles['fit'] + roles['seen_diagnostic'])) == 100
    lengths, words, cpu = fit_codec(roles)
    codecs = one_time(roles)
    encoder_reuse_receipts(codecs)
    training = archived_training(roles, codecs, lengths)
    options = compare_budgets(training, codecs, lengths)
    save(out/'cost.json',{'costs':training,'codecs':codecs,'cpu_bpe':cpu,'support':options,'source_sha256':sha(Path(__file__))})
    print('Archived shapes, BPE round trips and budget ceilings verified.',flush=True)

    gallery = ROOT/'2026-12-04-cifar-codec-drift/run'
    ref_protocol = read(gallery/'manifest.json')
    assert ref_protocol['ref_keys'] == roles['seen_diagnostic']
    assert not ref_protocol['formal_reference_or_output_read']
    assert read(gallery/'report.json')['panel_sha256'] == sha(gallery/'panel.npz')
    with np.load(gallery/'panel.npz', allow_pickle=False) as data:
        assert data['ref_keys'].tolist() == roles['seen_diagnostic']
        truth, labels, old_ref = rgb8(data['truth'],20),data['labels'],data['truth_feat']
    assert [sha256(im.tobytes()).hexdigest() for im in truth] == roles['seen_diagnostic']
    assert np.bincount(labels).tolist() == [2]*10
    assert all(sha(ASSET/name)==digest for name,digest in ref_protocol['feature_assets'].items())
    endpoints = engine_endpoints(roles,words,training)
    processor = ViTImageProcessor.from_pretrained(str(ASSET),local_files_only=True)
    model = ViTForImageClassification.from_pretrained(str(ASSET),local_files_only=True).eval()
    score_panels, matrices = {}, {}
    with torch.inference_mode():
        ref = features(truth,model,processor)
        np.testing.assert_array_equal(ref,old_ref)
        matrices['reference'] = ref
        for panel, arms in endpoints.items():
            projected = {arm:features(rgb,model,processor) for arm,rgb in arms.items()}
            if panel == 'b1_38':
                with np.load(ATTRIBUTION/'features.npz',allow_pickle=False) as checked:
                    for arm,x in projected.items():
                        np.testing.assert_array_equal(x,checked['cpu12_'+QUALITY_NAMES[arm]])
            matrices.update({panel+'_'+arm:x for arm,x in projected.items()})
            score_panels[panel] = summarize_panel(projected,ref,labels,int(panel[1]))
    np.savez_compressed(out/'features.npz',**matrices)
    save(out/'quality.json',{'panels':score_panels,'features_sha256':sha(out/'features.npz'),
         'new_generation_attempts':0,'formal_or_locked_images_read':False,
         'duration_s':perf_counter()-started})
    print('Recomputed all frozen RGB8 panels.',flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    args = parser.parse_args()
    run(args.out)
