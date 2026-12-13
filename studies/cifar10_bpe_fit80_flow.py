"""Train or resume a frozen equal-exposure BPE-80 engineering point."""

import argparse
from hashlib import sha256
from itertools import islice
from pathlib import Path
import struct
from time import perf_counter

import numpy as np
import psutil
import torch

import cifar10_discrete_fm_budget as flow
from cifar10_bpe_fit_exposure import count_positions, guard
from cifar10_fm_cost_ledger import FROZEN, HIGH, batches, read, sha, stop
from cifar10_fm_seed_pair import save_state


SOURCE = Path('tmp/2026-12-02-cifar-bpe-fit80')
THIRD = Path('tmp/2026-12-02-cifar-fm-40')
IDENTITIES = (0,1,2,3)
ADDITIONAL_SEEDS = (291204,291205)


def prepare(power, seed=flow.SEED):
    manifest = SOURCE/'verified'/'report.json'
    audit = read(SOURCE/'audit'/'independent.json')
    if sha(manifest)!=audit['report_sha256']:
        raise ValueError('Fit80 typed receipt changed after independent verification')
    verified = read(manifest)
    frozen = read(FROZEN)
    path = manifest.parent/'fit80-bpe.json'
    if sha(path)!=verified['fit80_sha256'] or verified['fit80_merge_count']!=1024:
        raise ValueError('Incorrect BPE-80 vocabulary')
    if audit['vocab_sha256']!=verified['fit80_sha256'] or audit['matched_original_rgb_hashes']!=80:
        raise ValueError('BPE-80 independent identity receipt differs')
    fit,_,identity = flow.roles.image_roles(load_diagnostic=False)
    guard(fit,identity['fit'],frozen)
    if identity['fit']!=verified['fit_identity'] or verified['frozen_sha256']!=sha(FROZEN):
        raise ValueError('Incorrect BPE-80 fit identity')
    reference_protocol, reference = (read(HIGH/name) for name in ('protocol.json','report.json'))
    if (reference_protocol['identity']['fit']!=identity['fit'] or reference_protocol['seed']!=flow.SEED
            or reference_protocol['words_hex']!=frozen['words_hex'] or reference_protocol['reference_loaded']
            or reference_protocol['training_flop_target']!=2**38
            or reference_protocol['generation_bpe_lengths'][:len(IDENTITIES)]!=frozen['generation_bpe_lengths'][:len(IDENTITIES)]):
        raise ValueError('Incompatible archived second-budget reference')
    try:
        flow.roles.Stream('bpe',vocabulary=(flow.roles.vocab_source.DIRECT,verified['fit80_sha256']))
    except ValueError:
        pass
    else:
        raise ValueError('Wrong BPE-1000 file was accepted under BPE-80 identity')
    stream = flow.roles.Stream('bpe',vocabulary=(path,verified['fit80_sha256']))
    order = np.asarray(verified['fit80_shared_to_native'])
    words = [stream.words[i] for i in order]
    if len(words)!=1280 or [word.hex() for word in words]!=verified['fit80_words']:
        raise ValueError('BPE-80 shared ID map differs')
    start = perf_counter()
    remap = np.argsort(order)
    rows = [remap[stream.encode(row).ravel()] for row in fit]
    preencode_s = perf_counter()-start
    fit_ids_sha = sha256(np.concatenate(rows).astype('<u2').tobytes()).hexdigest()
    if fit_ids_sha!=verified['fit80_id_payload_sha256']:
        raise ValueError('Live preparation does not match frozen BPE-80 ID fingerprint')
    lengths = list(map(len,rows))
    expected = stop('bpe',2**power,flow.SEED,lengths)
    if expected!=verified['stops'][str(power)]['fit80'] or expected['steps']!={38:243,40:972}[power]:
        raise ValueError('Unexpected BPE-80 complete-update budget')
    schedule = list(islice(batches(flow.SEED,80),expected['steps']))
    position_plan = count_positions(rows,schedule,'bpe')
    assert position_plan['training_conv_flop']==expected['generator_flop']
    seeds = [flow.SEED+3+i for i in range(0,len(IDENTITIES),2)]
    sample_lengths = reference_protocol['generation_bpe_lengths'][:len(IDENTITIES)]
    references = {}
    archive = HIGH
    if seed in ADDITIONAL_SEEDS:
        archive = Path(f'tmp/2026-12-02-cifar-fm-seed{seed-291202}/gpu')
        matched = read(archive/'protocol.json')
        if (matched['fit_sha256']!=identity['fit'] or 38 not in matched['powers']
                or matched['training_seed']!=seed or matched['schedule_seed']!=flow.SEED
                or matched['batch']!=flow.BATCH or matched['precision']!='FP32, TF32 off'
                or matched['references_loaded'] or matched['frozen_protocol_sha256']!=sha(FROZEN)):
            raise ValueError('Incompatible archived seed-specific second-budget reference')
        reference = read(archive/'report.json')
    elif power==40:
        archive = THIRD/'verified'
        matched = read(archive/'protocol.json')
        if (matched['fit_sha256']!=identity['fit'] or 40 not in matched['powers']
                or matched['training_seed']!=flow.SEED or matched['schedule_seed']!=flow.SEED
                or matched['batch']!=flow.BATCH or matched['precision']!='FP32, TF32 off'
                or matched['vocabulary_sha256']!=frozen['vocabulary_sha256']
                or matched['references_loaded'] or matched['frozen_protocol_sha256']!=sha(FROZEN)):
            raise ValueError('Incompatible archived third-budget reference')
        reference = read(archive/'report.json')
        archive_audit = read(THIRD/'audit'/'gpu-independent.json')
    for label,arm in (('raw','raw'),('bpe1000','bpe')):
        if seed in ADDITIONAL_SEEDS:
            entry = reference[arm]['38']
            digest = sha(archive/f'{arm}-38.pt')
            if digest!=entry['sha256']:
                raise ValueError('Archived seed-specific comparator digest changed')
            item = {'work':entry['work'],'steps':entry['steps'],'initial':entry['initial_sha256'],
                    'weight_sha256':digest}
        elif power==38:
            entry = reference[arm]
            item = {'work':entry['training_flop'],'steps':entry['steps'],
                'initial':entry['shared_initial_sha256'],'weight_sha256':sha(archive/f'{arm}.pt'),
                'samples':entry['samples'][:len(IDENTITIES)]}
        else:
            entry = reference[arm]['40']
            digest = sha(archive/f'{arm}-40.pt')
            if digest!=entry['sha256'] or digest!=archive_audit[arm]['40']['sha256']:
                raise ValueError('Archived third-budget comparator digest changed')
            item = {'work':entry['work'],'steps':entry['steps'],'initial':entry['initial_sha256'],
                    'weight_sha256':digest}
        recorded = verified['stops'][str(power)]['raw' if arm=='raw' else 'old']
        assert (item['work'],item['steps'])==(recorded['generator_flop'],recorded['steps'])
        assert abs(item['work']-expected['generator_flop'])<=.05*2**power
        references[label] = item
    assert references['raw']['initial']==references['bpe1000']['initial']
    binding = {'arm':'bpe80','fit_sha256':identity['fit'],'vocabulary_sha256':verified['fit80_sha256'],
        'fit_id_payload_sha256':fit_ids_sha,'frozen_protocol_sha256':sha(FROZEN),'training_seed':seed,
        'schedule_seed':flow.SEED,'batch':flow.BATCH,'classes':1280,'precision':'FP32, TF32 off'}
    meta = {**binding,'power':power,'target_flop':2**power,'sample_identities':list(IDENTITIES),
        'sample_lengths':sample_lengths,'sample_batch_seeds':seeds,'sampler_steps':flow.pilot.STEPS,
        'reference_loaded':False,'wrong_vocabulary_rejected':True,'plan':expected,'position_plan':position_plan,
        'fitting_preencode_s':preencode_s,'archived_protocol_sha256':sha(archive/'protocol.json'),
        'archived_report_sha256':sha(archive/'report.json'),'comparators':references}
    return stream,order,words,rows,binding,meta


def resume_binding(checkpoint, binding):
    if checkpoint['power']!=38 or checkpoint['binding']!=binding:
        raise ValueError('Checkpoint is not the frozen BPE-80 second-budget state')


def read_ancestor(directory, binding, meta):
    audit = read(directory.parent/'audit'/'independent.json')
    for name in ('protocol.json','report.json','bpe80-38.pt'):
        if sha(directory/name)!=audit['sha256'][name]:
            raise ValueError(f'Independent ancestor artifact digest differs: {name}')
    reference = read(directory/'protocol.json')
    keys = ('sample_identities','sample_lengths','sample_batch_seeds','sampler_steps')
    if any(reference[key]!=meta[key] for key in keys):
        raise ValueError('Ancestor sampling contract changed')
    ancestor = torch.load(directory/'bpe80-38.pt',map_location='cpu',weights_only=True)
    resume_binding(ancestor,binding)
    state = ancestor['state']
    previous = len(state['trace'])
    seed,offset = struct.unpack('<QQ',bytes(state['rng'].tolist()))
    if (previous,state['total'],state['initial'],seed,offset)!=(243,274523041728,
            meta['comparators']['raw']['initial'],flow.SEED+1,2916):
        raise ValueError('Ancestor schedule, budget or RNG cursor differs')
    if len(state['optimizer']['state'])!=7 or any(int(item['step'])!=previous for item in state['optimizer']['state'].values()):
        raise ValueError('Ancestor optimizer cursor differs')
    wrong = torch.load(THIRD/'verified'/'bpe-38.pt',map_location='cpu',weights_only=True)
    try:
        resume_binding(wrong,binding)
    except ValueError:
        pass
    else:
        raise ValueError('BPE-1000 checkpoint accepted as BPE-80 ancestor')
    meta.update(ancestor_checkpoint_sha256=audit['sha256']['bpe80-38.pt'],ancestor_steps=previous,
                ancestor_flop=state['total'],wrong_checkpoint_rejected=True)
    return state


def run(out, device, preflight, resume_from=None, *, seed=flow.SEED, training_only=False):
    power = 38 if resume_from is None else 40
    stream,order,words,rows,binding,meta = prepare(power,seed)
    write = flow.roles.source.write_result
    binding['device'] = 'cuda:0'
    ancestor = read_ancestor(resume_from,binding,meta) if resume_from is not None else None
    if training_only:
        torch.manual_seed(seed)
        initial = flow.overlay(flow.pilot.Endpoint(1280))
        if initial!=meta['comparators']['raw']['initial']:
            raise ValueError('Seed does not reproduce archived raw shared initialization')
        meta.update(training_only=True,sample_identities=[],sample_lengths=[],sample_batch_seeds=[],
                    cpu_verified_initial=initial)
    if preflight:
        write(out/'preflight.json',meta)
        print(meta['plan'],meta['position_plan'],flush=True)
        return
    write(out/'protocol.json',{**meta,'device':str(device),'pid':psutil.Process().pid})
    state = {}
    model,initial,trace,billed,train_s,train_ms,train_peak = flow.train(rows,1280,1280,device,2**power,
                                                                     seed=seed,capture=state,resume=ancestor)
    if (len(trace),billed)!=(meta['plan']['steps'],meta['plan']['generator_flop']) or initial!=meta['comparators']['raw']['initial']:
        raise ValueError('Actual update count, work or original initialization differs')
    checkpoint = out/f'bpe80-{power}.pt'
    prior_steps = meta.get('ancestor_steps',0)
    if ancestor is not None and (trace[:prior_steps]!=ancestor['trace'] or trace[prior_steps]['fit_indices']!=[76,66]):
        raise ValueError('Resumed BPE-80 prefix or first continued batch differs')
    save_state(checkpoint,{'binding':binding,'power':power,'state':state})
    if training_only:
        rng_seed,offset = struct.unpack('<QQ',bytes(state['rng'].tolist()))
        if (rng_seed,offset)!=(seed+1,12*len(trace)) or any(
                int(item['step'])!=len(trace) for item in state['optimizer']['state'].values()):
            raise ValueError('Training-only state RNG or optimizer cursor differs')
        report = {'steps':len(trace),'work':billed,'initial':initial,'checkpoint_sha256':sha(checkpoint),
            'train_s':train_s,'train_conv_ms':train_ms,'train_peak_bytes':train_peak,'training_only':True,
            'generated':0,'rng_seed':rng_seed,'rng_offset':offset}
        write(out/'report.json',report)
        print(report,flush=True)
        return
    lengths = np.asarray(meta['sample_lengths'])
    stages = []
    rgb,records,ids,free,setup,forward_ms,peak = flow.generate(model,stream,order,words,lengths,stages,device)
    np.savez_compressed(out/'endpoint.npz',rgb=rgb,ids=ids,free=free,lengths=lengths)
    report = {'steps':len(trace),'work':billed,'initial':initial,'checkpoint_sha256':sha(checkpoint),
        'endpoint_sha256':sha(out/'endpoint.npz'),'train_s':train_s,'train_conv_ms':train_ms,'train_peak_bytes':train_peak,
        'samples':records,'sample_stages':stages,'constraint_setup_s':setup,'sample_conv_ms':forward_ms,'sample_peak_bytes':peak,
        'free_length_failures':sum(row['free_bytes']!=flow.SIZE for row in records),
        'constraint_failures':sum(row['failure'] is not None for row in records),'generated':len(rgb)}
    if ancestor is not None:
        report.update(resumed_from_steps=prior_steps,segment_steps=len(trace)-prior_steps,
                      segment_flop=billed-ancestor['total'])
    write(out/'report.json',report)
    print(report,flush=True)
    if len(rgb)!=len(IDENTITIES) or report['constraint_failures']:
        raise ValueError('BPE-80 failed a locked generation identity')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--cpu',type=int,required=True)
    parser.add_argument('--preflight',action='store_true')
    parser.add_argument('--resume-from',type=Path)
    parser.add_argument('--seed',type=int,choices=(flow.SEED,*ADDITIONAL_SEEDS),default=flow.SEED)
    parser.add_argument('--training-only',action='store_true')
    args = parser.parse_args()
    if args.training_only!=(args.seed in ADDITIONAL_SEEDS) or (args.training_only and args.resume_from is not None):
        parser.error('Additional second-budget seeds require --training-only and start fresh')
    psutil.Process().cpu_affinity([args.cpu])
    flow.roles.source.history.configure_cpu()
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    run(args.run,torch.device('cpu' if args.preflight else 'cuda:0'),args.preflight,args.resume_from,
        seed=args.seed,training_only=args.training_only)
