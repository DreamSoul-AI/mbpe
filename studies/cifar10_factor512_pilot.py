"""Bounded training and timing of the 512-rule same-width endpoint."""

import argparse
from itertools import islice
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import psutil
import torch
from torch.nn import functional as F
from torch.utils.flop_counter import FlopCounterMode

from cifar10_bpe80_factor512 import PRIOR, flow, guard, mechanism, pilot, sample, table, target_batch
from cifar10_fm_compute import CompleteBudget
from cifar10_fm_cost_ledger import FROZEN, batches, read, sha
from cifar10_fm_grouped_backward import grouped_loss


TARGET, CAP = 2**36, 500
PROBES = (0,120,239)


def plans(rows, classes, groups=0):
    ledger = CompleteBudget(TARGET)
    result = []
    model = pilot.Endpoint(classes)
    for pair in islice(batches(flow.SEED,80),CAP+1):
        active = sum(len(rows[i]) for i in pair)
        width = max(len(rows[i]) for i in pair)
        terms = flow.cost(model,2*width)
        if groups:
            terms['head'] = 6*active*pilot.WIDTH*(groups+mechanism.MEMBERS)
        work = sum(terms.values())
        if not ledger.fits_closer(work):
            break
        if work+ledger.total>1.05*TARGET or len(result)==CAP:
            raise ValueError('Update or work cap exceeded')
        ledger.commit(work)
        result.append({'pair':pair,'active':active,'width':width,'layers':terms,'cumulative':ledger.total})
    ledger.check()
    return result


def objective(model, target, time, transition, head=None, mapping=None):
    active = target!=-100
    xs = model.hidden(transition,time,active)
    if head is None:
        return F.cross_entropy(model.head(xs),target)
    return grouped_loss(head,xs.transpose(1,2)[active],mapping[target[active]])


def train(model, rows, plan, device, *, head=None, mapping=None):
    parameters = list(model.parameters()) if head is None else [
        *model.embedding.parameters(),*model.input.parameters(),*model.body.parameters(),*head.parameters()]
    optimizer = torch.optim.AdamW(parameters,lr=.001)
    rng = torch.Generator(device=device).manual_seed(flow.SEED+1)
    losses = []
    sample.sync(device)
    torch.cuda.reset_peak_memory_stats(device)
    start = perf_counter()
    for item in plan:
        target = target_batch(rows,item['pair']).to(device)
        time = torch.rand(2,generator=rng,device=device)
        active,width = int((target!=-100).sum()),target.shape[1]
        observed = flow.cost(model,2*width)
        if head is not None:
            observed['head'] = 6*active*pilot.WIDTH*(len(head.valid)+mechanism.MEMBERS)
        if (active,width,observed)!=(item['active'],item['width'],item['layers']):
            raise ValueError('Live batch disagrees with budget plan')
        transition = pilot.transition(target,time,model.head.out_channels,rng)
        loss = objective(model,target,time,transition,head,mapping)
        if not torch.isfinite(loss):
            raise FloatingPointError('Nonfinite factor objective')
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach()))
    sample.sync(device)
    return {'train_s':perf_counter()-start,'peak':torch.cuda.max_memory_allocated(device),'losses':losses}


def timing(dense, factor, head, mapping, rows, device):
    schedule = list(islice(batches(flow.SEED,80),240))
    result = []
    for index in PROBES:
        pair = schedule[index]
        target = target_batch(rows,pair).to(device)
        rng = torch.Generator(device=device).manual_seed(flow.SEED+1+index)
        time = torch.rand(2,generator=rng,device=device)
        transitions = pilot.transition(target,time,768,rng)
        times = {name:[] for name in ('dense','factored')}
        for i in range(8):
            for name in tuple(times)[::(-1 if i%2 else 1)]:
                model = dense if name=='dense' else factor
                module = head if name=='factored' else None
                model.zero_grad(set_to_none=True)
                head.zero_grad(set_to_none=True)
                sample.sync(device)
                with FlopCounterMode(display=False) as counter:
                    loss = objective(model,target,time,transitions,module,mapping)
                    loss.backward()
                sample.sync(device)
                work = counter.get_total_flops()
                measured = {'flop':work}
                shape = flow.cost(dense,2*target.shape[1])
                if module is not None:
                    shape['head'] = 6*int((target!=-100).sum())*pilot.WIDTH*(len(head.valid)+mechanism.MEMBERS)
                assert work==sum(shape.values())
                # Time the actual uninstrumented path, after the shape check.
                model.zero_grad(set_to_none=True)
                head.zero_grad(set_to_none=True)
                sample.sync(device)
                base = torch.cuda.memory_allocated(device)
                torch.cuda.reset_peak_memory_stats(device)
                begun = perf_counter()
                objective(model,target,time,transitions,module,mapping).backward()
                sample.sync(device)
                measured.update(wall_s=perf_counter()-begun,peak_increment=torch.cuda.max_memory_allocated(device)-base)
                if i>=2:
                    times[name].append(measured)
        result.append({'batch':index,'pair':pair,'arms':times})
    return result


def endpoint(raw_model, factor, head, slots, group_width, words, lengths, device):
    recs = {}
    images, records, ids, free, _, _, _ = flow.generate(raw_model,None,np.arange(256),
        [bytes([i]) for i in range(256)],np.asarray([3072,3072]),[],device)
    recs['raw'] = (images,records,np.asarray(ids),np.asarray(free))
    reach = pilot.reachability(np.asarray(list(map(len,words))),max(lengths))
    ids,free,errors,stages = sample.generate(factor,head,slots.flatten().to(device),group_width,reach,
                                             lengths,0,device)
    images,records = [],[]
    for i,n in enumerate(lengths):
        record = {'identity':i,'tokens':n,'free_bytes':sum(len(words[x]) for x in free[i,:n]),'failure':errors.get(i)}
        if i not in errors:
            raw = pilot.pixel_rows(words,ids[i,:n])
            rgb = pilot.pixels(raw)
            np.testing.assert_array_equal(flow.roles.vq.scan(rgb.transpose(2,0,1)[None])[0],raw)
            images.append(rgb)
        records.append(record)
    recs['factor'] = (np.asarray(images),records,ids,free)
    return recs,stages


def run(out, device):
    formal = read(FROZEN)
    parent = read(PRIOR/'report.json')
    fit,_,roles = flow.roles.image_roles(load_diagnostic=False)
    guard(fit,roles['fit'],formal)
    assert roles['fit']==parent['fit'] and sha(PRIOR/'streams.npz')==parent['streams_sha256']
    words = table(PRIOR/'prefix-512.json')[1]
    with np.load(PRIOR/'streams.npz',allow_pickle=False) as z:
        rows = np.split(z['ids_512'],np.cumsum(z['lengths_512'])[:-1])
    for row,original in zip(rows,fit,strict=True):
        np.testing.assert_array_equal(pilot.pixel_rows(words,row),original)
    slots, group_width = mechanism.single_width_layout(np.asarray(list(map(len,words))))
    valid = slots>=0
    mapping = torch.empty(768,dtype=torch.long)
    mapping[slots[valid]] = torch.where(valid.flatten())[0]
    plan = {'raw':plans(fit,256),'factor':plans(rows,768,len(slots))}
    write = flow.roles.source.write_result
    meta = {'pid':psutil.Process().pid,'device':str(device),'fit':roles['fit'],'seed':flow.SEED,
             'precision':'FP32 TF32 off','target':TARGET,'cap':CAP,'groups':len(slots),'steps':pilot.STEPS,
             'sample_identities':[0,1],'reference_loaded':False,'words_hex':[w.hex() for w in words]}
    write(out/'protocol.json',meta)
    torch.manual_seed(flow.SEED)
    dense = pilot.Endpoint(768).to(device)
    torch.manual_seed(flow.SEED)
    factor = pilot.Endpoint(768).to(device)
    head = mechanism.Factored(pilot.WIDTH,len(slots),valid).to(device)
    mapping = mapping.to(device)
    if device.type=='cpu':
        pair = plan['factor'][0]['pair']
        target = target_batch(rows,pair)
        time = torch.full((2,),.5)
        state = pilot.transition(target,time,768,torch.Generator().manual_seed(flow.SEED+1))
        with FlopCounterMode(display=False) as counter:
            objective(factor,target,time,state,head,mapping).backward()
        assert counter.get_total_flops()==sum(plan['factor'][0]['layers'].values())
        write(out/'report.json',{'plans':plan,'cpu_route_flop':counter.get_total_flops(),'trained':False})
        return
    measurements = timing(dense,factor,head,mapping,rows,device)
    del dense
    factor.zero_grad(set_to_none=True)
    head.zero_grad(set_to_none=True)
    fingerprint = flow.overlay(factor.cpu())
    head.cpu()
    mapping = mapping.cpu()
    torch.manual_seed(flow.SEED)
    raw_model = pilot.Endpoint(768)
    assert flow.overlay(raw_model)==fingerprint
    compact = torch.nn.Conv1d(pilot.WIDTH,256,1)
    with torch.no_grad():
        compact.weight.copy_(raw_model.head.weight[:256])
        compact.bias.copy_(raw_model.head.bias[:256])
    raw_model.head = compact
    raw_trained = train(raw_model.to(device),fit,plan['raw'],device)
    raw_model.zero_grad(set_to_none=True)
    raw_model.cpu()
    trained = train(factor.to(device),rows,plan['factor'],device,head=head.to(device),mapping=mapping.to(device))
    assert abs(plan['factor'][-1]['cumulative']-plan['raw'][-1]['cumulative'])<=.05*TARGET
    lengths = [len(rows[i]) for i in plan['factor'][0]['pair']]
    recs,stages = endpoint(raw_model.to(device).eval(),factor.eval(),head.eval(),slots,group_width,words,lengths,device)
    samples = {}
    for name,(rgb,records,ids,free) in recs.items():
        np.savez(out/f'{name}.npz',rgb=rgb,ids=ids,free=free,lengths=lengths if name=='factor' else [3072,3072])
        samples[name] = {'records':records,'images':len(rgb),'bytes':int(rgb.size),
                         'range': [int(rgb.min()),int(rgb.max())] if rgb.size else None}
    times = {name:median(x['wall_s'] for row in measurements for x in row['arms'][name]) for name in ('dense','factored')}
    speed = 1-times['factored']/times['dense']
    good = all(item['images']==2 and item['bytes']==6144 for item in samples.values())
    decision = (speed>=.10 and len(plan['factor'])>=1.8*len(plan['raw'])
                and trained['train_s']<=1.25*raw_trained['train_s']
                and trained['peak']<=1.25*raw_trained['peak'] and good)
    write(out/'report.json',{'plans':plan,'trained':True,'shared_initial':fingerprint,
          'raw':raw_trained,'factor':trained,
          'timing':measurements,'timing_median_s':times,'timing_improvement':speed,'samples':samples,
          'factor_sampling':stages,'expand':decision})
    torch.save({'raw':raw_model.cpu().state_dict(),'factor':factor.cpu().state_dict(),'head':head.cpu().state_dict()},out/'models.pt')
    if not good:
        raise ValueError('Incomplete RGB8 outputs')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--cpu',type=int,required=True)
    parser.add_argument('--device',choices=('cpu','cuda:0'),required=True)
    args = parser.parse_args()
    psutil.Process().cpu_affinity([args.cpu])
    flow.roles.source.history.configure_cpu()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    run(args.run,torch.device(args.device))
