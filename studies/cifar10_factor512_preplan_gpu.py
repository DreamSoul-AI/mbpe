"""Time the existing CIFAR 512-rule routing paths without updating weights."""

import argparse
from collections import Counter
from dataclasses import replace
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import psutil
import torch
from torch.nn import functional as F

from cifar10_factor512_preplan import (
    GPU, PRIOR, BatchPlan, GroupPlan, flow, grouped_loss, mechanism, pilot, planned_loss,
    prepare, read, sha, table, target_batch,
)


RUN = Path('tmp/2026-12-02-cifar-factor512-preplan')
MODES = ('dense','dynamic','cached')
PROBES = (0,9,120,239)


def move(plan, device):
    groups = plan.groups
    members = torch.cat(groups.grouped_labels).to(device)
    resident = GroupPlan(groups.group.to(device),groups.order.to(device),groups.counts,members.split(groups.counts))
    return BatchPlan(plan.pair,plan.shape,plan.image.to(device),plan.column.to(device),resident)


def run(out, *, use_blocks=False):
    device = torch.device('cuda:0')
    sync = torch.cuda.synchronize
    write = flow.roles.source.write_result
    old = read(RUN/'run'/'report.json')
    audit = read(RUN/'audit'/'independent.json')
    archived = read(GPU/'verified'/'protocol.json')
    parent = read(PRIOR/'report.json')
    asset = GPU/'verified'/'models.pt'
    vocab = PRIOR/'prefix-512.json'
    assert sha(asset)==old['model_sha256'] and sha(vocab)==old['vocabulary_sha256']
    assert archived['fit']==old['fit']==parent['fit']
    assert sha(PRIOR/'streams.npz')==parent['streams_sha256'] and audit['cpu_only']
    modes = MODES
    identity = {}
    if use_blocks:
        from cifar10_factor512_blocks import BLOCK, block_loss, pack

        cpu_path = Path('tmp/2026-12-02-cifar-factor512-blocks/run/report.json')
        cpu = read(cpu_path)
        independent = read(Path('tmp/2026-12-02-cifar-factor512-block-audit/report-check.json'))
        assert cpu['cpu_admit_device_probe'] and independent['cpu_admit_device_probe']
        assert sha(cpu_path)==independent['report_sha256'] and independent['compared_steps']==478
        assert cpu['model_sha256']==sha(asset) and cpu['vocabulary_sha256']==sha(vocab)
        assert cpu['archived_stream_sha256']==parent['streams_sha256'] and cpu['block_width']==BLOCK==16
        assert [(p['batch'],p['pair']) for p in cpu['checks']]==[(p['batch'],p['pair']) for p in old['probes']]
        identity = {'block_width':BLOCK,'cpu_report_sha256':sha(cpu_path),
                    'streams_sha256':parent['streams_sha256'],'fit':archived['fit']}
        modes = ('dense','dynamic','blocked')
    candidate = modes[-1]
    words = table(vocab)[1]
    assert [w.hex() for w in words]==archived['words_hex']
    slots,_ = mechanism.single_width_layout(np.asarray(list(map(len,words))))
    valid = slots>=0
    mapping = torch.empty(768,dtype=torch.long)
    mapping[slots[valid]] = torch.where(valid.flatten())[0]
    checkpoint = torch.load(asset,weights_only=True,map_location='cpu')
    dense_state = checkpoint['factor']  # use the exact same trunk for every path
    trunk = pilot.Endpoint(768).eval()
    trunk.load_state_dict(dense_state)
    head = mechanism.Factored(pilot.WIDTH,len(slots),valid).eval()
    head.load_state_dict(checkpoint['head'])
    with np.load(PRIOR/'streams.npz',allow_pickle=False) as payload:
        rows = np.split(payload['ids_512'],np.cumsum(payload['lengths_512'])[:-1])
    write(out/'protocol.json',{'pid':psutil.Process().pid,'device':str(device),'batches':list(PROBES),
          'model_sha256':sha(asset),'vocabulary_sha256':sha(vocab),'reference_loaded':False,
          'optimizer_updates':0,'warmup_rounds':2,'measurement_rounds':6,'modes':modes,
          'precision':'float32','tf32':False,
          **identity})
    fixed,construction,packing,packed = {},{},{},{}
    for item in old['probes']:
        index,pair = item['batch'],item['pair']
        started = perf_counter()
        target = target_batch(rows,pair)
        plan = prepare(head,pair,target,mapping)
        construction[index] = perf_counter()-started
        fixed[index] = (pair,target,plan)
        if use_blocks:
            started = perf_counter()
            packed[index] = pack(plan)
            packing[index] = perf_counter()-started
    assert tuple(sorted(fixed))==PROBES
    trunk,head,map_gpu = trunk.to(device),head.to(device),mapping.to(device)
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    sync()
    start = perf_counter()
    if use_blocks:
        plans = {}
        for i,(_,_,plan) in fixed.items():
            plans[i] = replace(plan,image=plan.image.to(device),column=plan.column.to(device),
                               groups=replace(plan.groups,group=plan.groups.group.to(device)))
            route = packed[i]
            packed[i] = replace(route,group=route.group.to(device),row=route.row.to(device),
                                label=route.label.to(device))
    else:
        plans = {i:move(item[2],device) for i,item in fixed.items()}
    sync()
    storage = {'h2d_s':perf_counter()-start,'resident':torch.cuda.memory_allocated()-base,
               'h2d_peak_increment':torch.cuda.max_memory_allocated()-base,'cold_construction_s':construction}
    if use_blocks:
        storage['cold_pack_s'] = packing
        storage['logical_route_bytes'] = sum(cpu['costs'][i]['index_bytes'] for i in PROBES)
    inputs = {}
    for index,(pair,target,_) in fixed.items():
        rng = torch.Generator(device=device).manual_seed(flow.SEED+1+index)
        target = target.to(device)
        time = torch.rand(2,device=device,generator=rng)
        state = pilot.transition(target,time,768,rng)
        inputs[index] = (pair,target,time,state,target!=-100)

    def invoke(index, mode):
        pair,target,time,state,active = inputs[index]
        hidden = trunk.hidden(state,time,active)
        shared = (hidden,*trunk.embedding.parameters(),*trunk.input.parameters(),*trunk.body.parameters())
        if mode=='dense':
            loss = F.cross_entropy(trunk.head(hidden),target)
            params = (*shared,*trunk.head.parameters())
        else:
            if mode=='blocked':
                loss = block_loss(head,hidden,pair,plans[index],packed[index])
            elif mode=='cached':
                loss = planned_loss(head,hidden,pair,plans[index])
            else:
                loss = grouped_loss(head,hidden.transpose(1,2)[active],map_gpu[target[active]])
            params = (*shared,*head.parameters())
        return loss.detach(),torch.autograd.grad(loss,params)

    checks = {}
    for index in PROBES:
        a,ga = invoke(index,'dynamic')
        sync()
        t = perf_counter()
        b,gb = invoke(index,candidate)
        sync()
        first = perf_counter()-t
        torch.testing.assert_close(a,b,atol=1e-6,rtol=1e-6)
        torch.testing.assert_close(ga,gb,atol=1e-6,rtol=1e-5)
        checks[index] = {'loss':float(a),'loss_abs_delta':float((a-b).abs()),
            'gradient_max_abs_delta':max(float((x-y).abs().max()) for x,y in zip(ga,gb)),
            f'first_{candidate}_call_s':first,'gradient_tensors':len(ga)}
        del a,b,ga,gb
    timings = {}
    for index in PROBES:
        timings[index] = {name:[] for name in modes}
        for round_number in range(8):
            order = modes[round_number%3:]+modes[:round_number%3]
            for name in order:
                sync()
                base = torch.cuda.memory_allocated()
                torch.cuda.reset_peak_memory_stats()
                start = perf_counter()
                result = invoke(index,name)
                sync()
                duration = perf_counter()-start
                peak = torch.cuda.max_memory_allocated()-base
                if round_number>=2:
                    timings[index][name].append({'s':duration,'peak_increment':peak})
                del result
    medians = {i:{k:median(x['s'] for x in values) for k,values in arms.items()} for i,arms in timings.items()}
    grouped = {k:median(medians[i][k] for i in PROBES) for k in modes}
    improvement = 1-grouped[candidate]/grouped['dense']
    # Save the main response before optional platform-sensitive CUPTI collection.
    result = {'checks':checks,'timings':timings,'batch_medians':medians,'equal_batch_medians':grouped,
              'storage':storage,'speed_improvement':improvement,'keep_candidate':improvement>=.10,
              'profiler':{},'optimizer_updates':0}
    write(out/'timing.json',result)
    for name in modes:
        try:
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                   torch.profiler.ProfilerActivity.CUDA]) as prof:
                stuff = invoke(9,name)
                sync()
            prof.export_chrome_trace(str(out/f'profile-{name}.json'))
            events = prof.events()
            count = Counter(event.name for event in events)
            result['profiler'][name] = {'counts':{k:v for k,v in count.items() if any(term in k.lower() for term in
                ('synchron','memcpy','launch','nonzero','bincount','argsort','aten::linear','cross_entropy',
                 'aten::bmm','aten::index','scatter','aten::pad'))},
                'device_events':sum(event.device_type==torch.autograd.DeviceType.CUDA for event in events),
                'path':f'profile-{name}.json'}
            del stuff
        except (RuntimeError,ValueError) as error:
            result['profiler'][name] = {'error':str(error)}
    write(out/'report.json',result)
    print(grouped,improvement,'keep',result['keep_candidate'],flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--cpu',type=int,required=True)
    parser.add_argument('--blocks',action='store_true')
    args = parser.parse_args()
    psutil.Process().cpu_affinity([args.cpu])
    flow.roles.source.history.configure_cpu()
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    run(args.run,use_blocks=args.blocks)
