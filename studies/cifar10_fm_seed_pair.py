"""Run or resume the second frozen CIFAR-10 discrete-flow training seed."""

import argparse
import json
from pathlib import Path

import numpy as np
import psutil
import torch

import cifar10_discrete_fm_budget as flow
from cifar10_fm_cost_ledger import FROZEN, HIGH, read, sha, stop


SEED = 291204


def save_state(path, state):
    temporary = path.with_suffix('.partial')
    with temporary.open('xb') as handle:
        torch.save(state,handle)
    temporary.rename(path)


def compare_archived_prefix(arm,state):
    archived = read(HIGH/'report.json')[arm]
    prior = archived['updates']
    # The older trace was serialized as JSON, which encodes tuples as lists.
    current = json.loads(json.dumps(state['trace']))
    if len(prior)!=len(current) or state['initial']!=archived['shared_initial_sha256']:
        raise ValueError('Archived initialization or trace length differs')
    if any({k:v for k,v in a.items() if k!='loss'} != {k:v for k,v in b.items() if k!='loss'}
           for a,b in zip(prior,current)):
        raise ValueError('Archived prefix schedule or work differs')
    path = HIGH/f'{arm}.pt'
    old = torch.load(path,map_location='cpu',weights_only=True)
    model = state['model']
    if set(old)!=set(model):
        raise ValueError('Archived checkpoint fields differ')
    loss_delta = max(abs(a['loss']-b['loss']) for a,b in zip(prior,current))
    weight_delta = max(float((old[key]-value.cpu()).abs().max()) for key,value in model.items())
    if not np.isfinite(loss_delta+weight_delta) or max(loss_delta,weight_delta)>1e-5:
        raise ValueError(f'Archived prefix diverged: loss {loss_delta}, weights {weight_delta}')
    return {'archived_sha256':sha(path),'loss_abs_max':loss_delta,'weight_abs_max':weight_delta}


def run(out, device, powers, previous, step_limit, seed=SEED, archive_gate=False, resume_power=None):
    frozen = read(FROZEN)
    fit, _, identity = flow.roles.image_roles(load_diagnostic=False)
    if identity['fit']!=frozen['roles']['fit'] or frozen['seed']!=flow.SEED:
        raise ValueError('Frozen fitting panel or schedule changed')
    stream = flow.roles.Stream('bpe')
    order = np.asarray(frozen['shared_to_native'])
    if [stream.words[i].hex() for i in order]!=frozen['words_hex']:
        raise ValueError('Vocabulary changed')
    remap = np.argsort(order)
    bpe = [remap[stream.encode(row).ravel()] for row in fit]
    if list(map(len,bpe))!=frozen['fit_bpe_lengths']:
        raise ValueError('Fitting token lengths changed')
    write = flow.roles.source.write_result
    contract = {'training_seed':seed,'schedule_seed':flow.SEED,'fit_sha256':identity['fit'],
                'vocabulary_sha256':flow.roles.vocab_source.DIRECT_SHA,'frozen_protocol_sha256':sha(FROZEN),
                'batch':flow.BATCH,'precision':'FP32, TF32 off','device':str(device)}
    write(out/'protocol.json',{**contract,'powers':powers,'step_limit':step_limit,'references_loaded':False,
                              'pid':psutil.Process().pid,'previous':str(previous) if previous else None,
                              'resume_power':resume_power})
    report = {}
    for arm,rows,classes in (('raw',fit,256),('bpe',bpe,len(order))):
        history = None
        binding = {**contract,'arm':arm,'classes':classes}
        if previous is not None:
            saved_power = powers[0] if resume_power is None else resume_power
            previous_report = read(previous/'report.json')[arm][str(saved_power)]
            saved_path = previous/f'{arm}-{saved_power}.pt'
            if sha(saved_path)!=previous_report['sha256']:
                raise ValueError('Checkpoint digest differs from receipt')
            saved = torch.load(saved_path,map_location='cpu',weights_only=True)
            if saved['binding']!=binding or saved['power']!=saved_power:
                raise ValueError('Checkpoint cannot resume requested arm and budget')
            history = saved['state']
            if resume_power is not None:
                planned = stop(arm,2**saved_power,flow.SEED,frozen['fit_bpe_lengths'])
                if (len(history['trace']),history['total'])!=(planned['steps'],planned['generator_flop']):
                    raise ValueError('Incomplete previous budget state')
        report[arm] = {}
        for power in powers:
            expected = stop(arm,2**power,flow.SEED,frozen['fit_bpe_lengths'])
            if expected['status']!='planned':
                raise ValueError('Frozen schedule has no admissible budget point')
            state = {}
            _, initial, trace, work, seconds, events, peak = flow.train(rows,len(order),classes,device,2**power,
                         seed=seed,resume=history,capture=state,step_limit=step_limit)
            if step_limit is None and (len(trace),work)!=(expected['steps'],expected['generator_flop']):
                raise ValueError('Actual budget did not match frozen prediction')
            path = out/f'{arm}-{power}.pt'
            save_state(path,{'binding':binding,'power':power,'state':state})
            report[arm][power] = {'steps':len(trace),'work':work,'initial_sha256':initial,'sha256':sha(path),
                                  'segment_s':seconds,'forward_events_ms':events,'peak_allocated':peak}
            if archive_gate and power==38:
                report[arm][power]['archive_prefix'] = compare_archived_prefix(arm,state)
            print(arm,power,report[arm][power],flush=True)
            history = state
    write(out/'report.json',report)
    for power in powers:
        raw,bpe = (report[name][power] for name in ('raw','bpe'))
        if raw['initial_sha256']!=bpe['initial_sha256']:
            raise ValueError('Paired shared weights differ')
        if step_limit is None and abs(raw['work']-bpe['work'])>.05*(2**power):
            raise ValueError('Paired generator work differs')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--cpu',type=int,required=True)
    parser.add_argument('--device',choices=('cpu','cuda:0'),default='cpu')
    parser.add_argument('--previous',type=Path)
    parser.add_argument('--stop-after',type=int)
    parser.add_argument('--seed',type=int,choices=(291203,291204,291205),default=SEED)
    parser.add_argument('--replay-to-40',action='store_true')
    parser.add_argument('--resume-to-42',action='store_true')
    args = parser.parse_args()
    if args.resume_to_42 and (args.device!='cuda:0' or args.seed!=291203 or args.previous is None or args.replay_to_40):
        parser.error('Fourth budget requires the archived 291203 CUDA checkpoint and --previous')
    if args.device=='cuda:0' and ((args.previous is not None and not args.resume_to_42) or args.stop_after is not None):
        parser.error('CPU exercise state must not be used for the paired CUDA run')
    if args.stop_after is not None and args.stop_after<=0:
        parser.error('--stop-after must be positive')
    if args.replay_to_40 and (args.device!='cuda:0' or args.seed!=291203):
        parser.error('Third-budget replay requires archived seed 291203 on CUDA')
    psutil.Process().cpu_affinity([args.cpu])
    flow.roles.source.history.configure_cpu()
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    powers = [42] if args.resume_to_42 else [38,40] if args.replay_to_40 else [34] if args.device=='cpu' else [36,38]
    run(args.run,torch.device(args.device),powers,args.previous,args.stop_after,args.seed,args.replay_to_40,
        resume_power=40 if args.resume_to_42 else None)
