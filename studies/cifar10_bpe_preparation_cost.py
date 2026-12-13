"""Measure the frozen CIFAR BPE preparation path and accounting boundaries."""

import argparse
from collections import Counter
from hashlib import sha256
import heapq
import json
from pathlib import Path
from statistics import median
from time import perf_counter, process_time

import numpy as np
import psutil
import tokenizers
import torch

import cifar10_generation_controls as generation
from cifar10_fm_cost_ledger import BPE, DENSE, FROZEN, HIGH, fit_digest, read, sha, stop
from rust_bpe_bytes import pack_text


ROOT = Path('tmp')
HISTORY = ROOT/'2026-12-01-cifar-cont-flow-38'/'audit'/'cost-provenance.json'
THIRD = ROOT/'2026-12-02-cifar-fm-40'/'verified'
ARCHIVE = ROOT/'2026-12-02-cifar-vq-flow-38'/'ledger.json'
FIVE = ROOT/'2026-12-02-cifar-vq-flow-40'/'third-budget-five-arm.json'
POWERS = (36,38,40)


def rank_maps(words, pairs):
    ids = {word:index for index,word in enumerate(words)}
    alphabet = [ids[bytes([byte])] for byte in range(256)]
    rules = {}
    for rank,(left,right) in enumerate(pairs):
        a,b = (bytes(ord(char)-256 for char in word) for word in (left,right))
        rules[ids[a],ids[b]] = (rank,ids[a+b])
    return alphabet,rules


def replay(raw, alphabet, rules, stats, hits):
    tokens = [alphabet[byte] for byte in raw]
    before = list(range(-1,len(tokens)-1))
    after = list(range(1,len(tokens)))+[-1]
    queue = []

    def offer(left, right):
        stats['candidate_lookups'] += 1
        rule = rules.get((tokens[left],tokens[right]))
        if rule is not None:
            rank,target = rule
            heapq.heappush(queue,(rank,left,right,target))
            stats['queue_inserts'] += 1

    for left in range(len(tokens)-1):
        offer(left,left+1)
    while queue:
        rank,left,right,target = heapq.heappop(queue)
        if tokens[left]<0 or after[left]!=right or rules.get((tokens[left],tokens[right]))!=(rank,target):
            stats['stale_queue_removals'] += 1
            continue
        stats['applied_merges'] += 1
        hits[rank] += 1
        tokens[left],tokens[right] = target,-1
        after[left] = after[right]
        if after[left]>=0:
            before[after[left]] = left
            offer(left,after[left])
        if before[left]>=0:
            offer(before[left],left)
    return np.asarray([token for token in tokens if token>=0],dtype=np.int64)


def timed(stages, name, fn, *params, **options):
    start,cpu = perf_counter(),process_time()
    result = fn(*params,**options)
    stages[name]['wall_s'] += perf_counter()-start
    stages[name]['cpu_s'] += process_time()-cpu
    return result


def split_encode(stream, fit, remap):
    stages = {key:Counter() for key in ('pack','rust_encode','export_ids','inverse_verify','remap')}
    decoded = []
    for raw in fit:
        packed = timed(stages,'pack',pack_text,raw.reshape(1,-1),256)[0]
        encoded = timed(stages,'rust_encode',stream.tokenizer.encode,packed,add_special_tokens=False)
        ids = timed(stages,'export_ids',lambda:np.asarray(encoded.ids).reshape(-1,1))
        timed(stages,'inverse_verify',lambda:np.testing.assert_array_equal(raw,stream.decode(ids)))
        decoded.append(timed(stages,'remap',lambda:remap[ids.ravel()]))
    return decoded,stages


def load_cache(path, expected, digest):
    if sha(path)!=digest:
        raise ValueError('Fit cache digest differs')
    with np.load(path,allow_pickle=False) as bundle:
        if json.loads(bundle['binding'].item())!=expected:
            raise ValueError('Fit cache identity differs')
        lengths,ids = bundle['lengths'],bundle['ids']
    if (lengths.shape!=(80,) or lengths.dtype!=np.dtype('<i4') or ids.ndim!=1 or ids.dtype!=np.dtype('<u2')
            or np.any(lengths<1) or lengths.sum()!=ids.size or ids.max()>=1280
            or sha256(ids.tobytes()).hexdigest()!=expected['id_bytes']):
        raise ValueError('Invalid fit cache contents')
    return [row.astype(np.int64) for row in np.split(ids,np.cumsum(lengths)[:-1])]


def assert_rows(actual, expected):
    if len(actual)!=len(expected):
        raise ValueError('Unexpected prepared image count')
    for a,b in zip(actual,expected):
        np.testing.assert_array_equal(a,b)


def repeated_cpu_cost(fit, remap, cache, binding, digest):
    # Each measured interval covers enough full calls to avoid per-row CPU timer quantization.
    clocks = {name:Counter() for name in ('three_prepares','one_prepare_two_cached_reads')}
    count = 12
    for index in range(count):
        names = tuple(clocks)[::(-1 if index%2 else 1)]
        for name in names:
            stream = generation.Stream('bpe')
            encode = lambda:[remap[stream.encode(raw).ravel()] for raw in fit]
            start,cpu = perf_counter(),process_time()
            if name=='three_prepares':
                results = [encode(),encode(),encode()]
            else:
                results = [encode(),load_cache(cache,binding,digest),load_cache(cache,binding,digest)]
            clocks[name]['wall_s'] += perf_counter()-start
            clocks[name]['cpu_s'] += process_time()-cpu
            for row in results[1:]:
                assert_rows(row,results[0])
    return {'replicates':count,'scope':'one loaded table, three requests, existing disk cache, no persistence cost',
            'per_three_requests':{name:{key:total/count for key,total in measures.items()} for name,measures in clocks.items()}}


def prepare(out, fit, frozen):
    path = generation.vocab_source.DIRECT
    vocabulary = sha(path)
    binding = {'vocab':vocabulary,'protocol':sha(FROZEN),'fit':fit_digest(frozen['roles']['fit'])}
    order = np.asarray(frozen['shared_to_native'])
    remap = np.argsort(order)
    lookup = generation.Stream('bpe')
    assert [lookup.words[i].hex() for i in order]==frozen['words_hex']
    ordinary = [remap[lookup.encode(row).ravel()] for row in fit]
    lengths = list(map(len,ordinary))
    assert lengths==frozen['fit_bpe_lengths']
    flat = np.concatenate(ordinary).astype('<u2')
    binding['id_bytes'] = sha256(flat.tobytes()).hexdigest()
    cache = out/'fit-token-cache.npz'
    write_clocks = {'save':Counter()}
    if cache.exists():
        raise FileExistsError(cache)
    timed(write_clocks,'save',np.savez,cache,ids=flat,lengths=np.asarray(lengths,dtype='<i4'),
          binding=json.dumps(binding,sort_keys=True))
    digest = sha(cache)
    phases,trials = [],[]
    for index in range(9):
        clocks = {name:Counter() for name in ('load_table','ordinary_preencode','cached_read_verify')}
        stream = timed(clocks,'load_table',generation.Stream,'bpe')
        operations = ('ordinary_preencode','cached_read_verify')
        for stage in operations[::(-1 if index%2 else 1)]:
            if stage=='ordinary_preencode':
                actual = timed(clocks,stage,lambda:[remap[stream.encode(raw).ravel()] for raw in fit])
            else:
                actual = timed(clocks,stage,load_cache,cache,binding,digest)
            assert_rows(actual,ordinary)
        phased,stage_times = split_encode(generation.Stream('bpe'),fit,remap)
        assert_rows(phased,ordinary)
        phases.append(stage_times)
        trials.append(clocks)
    for expected,digest_arg in (({**binding,'fit':'wrong'},digest),(binding,'wrong')):
        try:
            load_cache(cache,expected,digest_arg)
        except ValueError:
            pass
        else:
            raise ValueError('Invalid cached preparation was accepted')
    changed_ids = flat.copy()
    changed_ids[0] = (int(changed_ids[0])+1)%1280
    tampered = out/'different-id-cache.npz'
    np.savez(tampered,ids=changed_ids,lengths=np.asarray(lengths,dtype='<i4'),binding=json.dumps(binding))
    try:
        load_cache(tampered,binding,sha(tampered))
    except ValueError:
        pass
    else:
        raise ValueError('Changed cache token was accepted')
    dense = np.bincount(((fit[:,:-1].astype(np.uint16)<<8)|fit[:,1:]).ravel(),minlength=65536)
    stats,hits = Counter(),Counter()
    alphabet,rules = rank_maps(lookup.words,read(path)['model']['merges'])
    for raw,expected in zip(fit,ordinary):
        ids = replay(raw,alphabet,rules,stats,hits)
        np.testing.assert_array_equal(remap[ids],expected)
    assert stats['applied_merges']==fit.size-sum(lengths)
    assert stats['queue_inserts']==stats['applied_merges']+stats['stale_queue_removals']
    def summarize(rows):
        return {phase:{clock:median(row[phase][clock] for row in rows) for clock in ('wall_s','cpu_s')}
                for phase in rows[0]}
    return {'binding':binding,'cache_sha256':digest,'cache_file_bytes':cache.stat().st_size,
        'original_bytes':int(fit.size),'output_tokens':len(flat),'sequence_count':len(fit),'lengths':lengths,
        'initial_adjacent_occurrences':int(dense.sum()),'distinct_initial_pairs':int(np.count_nonzero(dense)),
        'initial_pairs_frequency_ge_2':int(np.count_nonzero(dense>=2)),
        'rank_replay':dict(stats),'used_frozen_rules':len(hits),'merge_hits':dict(hits),
        'stage_medians':summarize(phases),'production_medians':summarize(trials),'cache_write':write_clocks,
        'reuse_measurement':repeated_cpu_cost(fit,remap,cache,binding,digest),
        'process_memory_sample':psutil.Process().memory_info()._asdict(),'stage_trials':phases,'production_trials':trials}


def archived_cost(frozen):
    previous,new = read(ARCHIVE),read(FIVE)
    lengths,seed = frozen['fit_bpe_lengths'],frozen['seed']
    fit,words = frozen['roles']['fit'],frozen['words_hex']
    assert read(THIRD/'protocol.json')['vocabulary_sha256']==generation.vocab_source.DIRECT_SHA
    rows = {}
    position_ledger = {}
    for power,path in zip(POWERS,(DENSE,HIGH,THIRD)):
        protocol = read(path/'protocol.json')
        assert protocol.get('fit_sha256',protocol.get('identity',{}).get('fit'))==fit
        assert protocol.get('schedule_seed',protocol.get('seed'))==seed
        if power==40:
            assert protocol['frozen_protocol_sha256']==sha(FROZEN) and 40 in protocol['powers']
            saved = torch.load(path/'bpe-40.pt',weights_only=True,map_location='cpu')
            trace = saved['state']['trace']
        else:
            assert protocol['words_hex']==words and protocol['training_flop_target']==2**power
            trace = read(path/'report.json')['bpe']['updates']
        runs = new['arms'] if power==40 else {arm:data[str(power)] for arm,data in previous['archived'].items()}
        for arm,record in runs.items():
            expected = stop(arm,2**power,seed,lengths)
            assert record['generator_flop']==expected['generator_flop'] and record['steps']==expected['steps']
        assert len(trace)==runs['bpe']['steps']
        active,charged = 0,0
        for update in trace:
            batch_lengths = [lengths[index] for index in update['fit_indices']]
            assert update['active_lengths']==batch_lengths
            physical_width = update['conv_shapes'][0][0][-1]
            assert physical_width==max(batch_lengths)
            active += sum(batch_lengths)
            charged += len(batch_lengths)*physical_width
        position_ledger[str(power)] = {'updates':len(trace),'active_token_positions':active,
            'charged_token_positions':charged,'raw_byte_positions_for_these_batches':len(trace)*2*3072}
        rows[str(power)] = runs
    fit_once = {name:previous['codecs'][name]['fixed_flop'] for name in ('vq','vae')}
    compare = {str(power):{arm:stop(arm,2**power,seed,lengths,fixed) for arm,fixed in fit_once.items()}
               for power in POWERS}
    totals = {name:{'setup_once':value,'setup_three_times':len(POWERS)*value,
        'fit_once_encode_three_times':value+2*previous['codecs'][name]['events']['encode']['flop'],
        'min_runs_for_setup_below_amortized_target':{str(power):value//(2**power)+1 for power in POWERS},
        'separate_runs_with_reused_codec':sum(rows[str(power)][name]['generator_flop'] for power in POWERS)+value,
        'nested_checkpoints_with_reused_codec':rows['40'][name]['generator_flop']+value}
        for name,value in fit_once.items()}
    return {'runs':rows,'same_total_codec_projections':compare,'reuse_scenarios':totals,'bpe_billed_widths':position_ledger,
            'bpe_gpu_total':'unknown because historical CPU fit and new CPU preparation are a separate unit'}


def main(out):
    frozen = read(FROZEN)
    fit,_,identity = generation.image_roles(load_diagnostic=False)
    assert identity['fit']==frozen['roles']['fit'] and len(set(identity['fit']))==80
    historical = read(HISTORY)
    table = read(BPE/'inputs.json')['tables']['cifar']
    for path in (generation.vocab_source.DIRECT,BPE/'cifar-raw-bpe.json'):
        assert sha(path)==table['sha256']==historical['codec_sha256']==generation.vocab_source.DIRECT_SHA
    corpus = table['corpus']
    model = read(generation.vocab_source.DIRECT)['model']
    historical['logical_work_from_metadata'] = {'bytes':corpus['original_bytes'],'sequences':corpus['sequences'],
        'initial_adjacent_occurrences':corpus['original_bytes']-corpus['sequences'],
        'learned_rules':len(model['merges']),'trainer_candidate_and_update_count':None}
    historical['training_wall_envelope'] = {'upper_observed_s':historical['historical_stage_seconds']['pre_raw_arm_combined_envelope'],
        'scope':'mixed interval before raw arm materialization; includes both fits, KMeans and preparation',
        'separate_fit_wall_s':None,'separate_fit_cpu_s':None}
    clock = perf_counter()
    preparation = prepare(out,fit,frozen)
    report = {'historical':historical,'preparation':preparation,'budget':archived_cost(frozen),
              'tokenizers_version':tokenizers.__version__,'prepared_wall_s':perf_counter()-clock,
              'real_image_roles':'fitting only','gpu_used':False}
    generation.source.write_result(out/'report.json',report)
    print({'preparation':preparation['production_medians'],'cache_file_bytes':preparation['cache_file_bytes'],
           'rank_replay':preparation['rank_replay'],'tokens':preparation['output_tokens']},flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--cpu',type=int,required=True)
    args = parser.parse_args()
    psutil.Process().cpu_affinity([args.cpu])
    generation.source.history.configure_cpu()
    main(args.run)
