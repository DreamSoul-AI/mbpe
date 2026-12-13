"""Verify precomputed routing at the normal 512-rule factored loss entry."""

import argparse
from collections import Counter
from dataclasses import dataclass
from itertools import islice
from pathlib import Path

import numpy as np
import psutil
import torch

from cifar10_bpe80_factor512 import PRIOR, flow, guard, mechanism, pilot, table, target_batch
from cifar10_fm_cost_ledger import FROZEN, batches, read, sha
from cifar10_fm_grouped_backward import GroupPlan, grouped_loss, prepare_groups


GPU = Path('tmp/2026-12-02-cifar-factor512-pilot')


@dataclass(frozen=True)
class BatchPlan:
    pair: tuple
    shape: tuple
    image: torch.Tensor
    column: torch.Tensor
    groups: GroupPlan


def prepare(head, pair, target, mapping):
    image,column = (target!=-100).nonzero(as_tuple=True)
    labels = mapping[target[image,column]]
    groups = prepare_groups(head,labels)
    return BatchPlan(tuple(pair),tuple(target.shape),image,column,groups)


def planned_loss(head, hidden, pair, plan):
    if (tuple(pair)!=plan.pair or (hidden.shape[0],hidden.shape[2])!=plan.shape
            or hidden.device!=plan.image.device):
        raise ValueError('Batch identity, shape or device differs from route plan')
    return grouped_loss(head,hidden.transpose(1,2)[plan.image,plan.column],plan=plan.groups)


def report_profile(model, head, mapping, target, pair, plan, noise_seed, cached):
    rng = torch.Generator().manual_seed(noise_seed)
    time = torch.rand(2,generator=rng)
    states = pilot.transition(target,time,768,rng)
    active = target!=-100
    with torch.autograd.profiler.profile() as profiler:
        hidden = model.hidden(states,time,active)
        if cached:
            loss = planned_loss(head,hidden,pair,plan)
        else:
            loss = grouped_loss(head,hidden.transpose(1,2)[active],mapping[target[active]])
        values = (hidden,*model.embedding.parameters(),*model.input.parameters(),
                  *model.body.parameters(),*head.parameters())
        gradients = torch.autograd.grad(loss,values)
    count = Counter(event.name for event in profiler.function_events)
    return loss.detach(),gradients,dict(count)


def run(out):
    receipt = read(GPU/'verified'/'report.json')
    archived = read(GPU/'verified'/'protocol.json')
    prior = read(PRIOR/'report.json')
    frozen = read(FROZEN)
    fit,_,roles = flow.roles.image_roles(load_diagnostic=False)
    guard(fit,roles['fit'],frozen)
    assert roles['fit']==archived['fit']==prior['fit'] and sha(PRIOR/'streams.npz')==prior['streams_sha256']
    words = table(PRIOR/'prefix-512.json')[1]
    assert [w.hex() for w in words]==archived['words_hex']
    with np.load(PRIOR/'streams.npz',allow_pickle=False) as z:
        rows = np.split(z['ids_512'],np.cumsum(z['lengths_512'])[:-1])
    for row,rgb in zip(rows,fit,strict=True):
        np.testing.assert_array_equal(pilot.pixel_rows(words,row),rgb)
    slots,width = mechanism.single_width_layout(np.asarray(list(map(len,words))))
    valid = slots>=0
    mapping = torch.empty(768,dtype=torch.long)
    mapping[slots[valid]] = torch.where(valid.flatten())[0]
    asset = GPU/'verified'/'models.pt'
    states = torch.load(asset,weights_only=True,map_location='cpu')
    model = pilot.Endpoint(768).eval()
    model.load_state_dict(states['factor'])
    head = mechanism.Factored(pilot.WIDTH,len(slots),valid).eval()
    head.load_state_dict(states['head'])
    pairs = list(islice(batches(flow.SEED,80),478))
    assert pairs==[item['pair'] for item in receipt['plans']['factor']]
    plans = {}
    uses, launches,active_total = Counter(),0,0
    probes = {0,120,239}
    tail = None
    for index,(pair,observed) in enumerate(zip(pairs,receipt['plans']['factor'],strict=True)):
        key = tuple(pair)
        uses[key] += 1
        if key not in plans:
            plans[key] = prepare(head,pair,target_batch(rows,pair),mapping)
        plan = plans[key]
        assert plan.shape[1]==observed['width'] and plan.groups.order.numel()==observed['active']
        assert sum(plan.groups.counts)==observed['active']
        launches += sum(n>0 for n in plan.groups.counts)
        active_total += observed['active']
        if tail is None and plan.groups.counts[-1]>0:
            tail = index
    assert tail is not None and width[-1]==max(width)
    probes.add(tail)
    outcomes = []
    for batch in sorted(probes):
        pair = pairs[batch]
        target = target_batch(rows,pair)
        plan = plans[tuple(pair)]
        active = target!=-100
        assert torch.equal(target[active],target[plan.image,plan.column])
        assert torch.equal(plan.groups.group,mapping[target[active]]//mechanism.MEMBERS)
        loss_a,grad_a,ops_a = report_profile(model,head,mapping,target,pair,plan,flow.SEED+1+batch,False)
        loss_b,grad_b,ops_b = report_profile(model,head,mapping,target,pair,plan,flow.SEED+1+batch,True)
        torch.testing.assert_close(loss_a,loss_b,rtol=0,atol=0)
        torch.testing.assert_close(grad_a,grad_b,rtol=0,atol=0)
        assert ops_a['aten::sort']>0 and ops_a['aten::bincount']>0 and ops_a['aten::nonzero']>=2
        assert all(not ops_b.get(name) for name in ('aten::sort','aten::bincount','aten::nonzero'))
        groups = sum(n>0 for n in plan.groups.counts)
        assert ops_a['aten::cross_entropy_loss']==ops_b['aten::cross_entropy_loss']==groups+1
        with torch.no_grad():
            hidden = model.hidden(target.masked_fill(~active,0),torch.zeros(2),active)
            baseline = planned_loss(head,hidden,pair,plan)
            changed = hidden.masked_fill(~active[:,None],9999)
            torch.testing.assert_close(planned_loss(head,changed,pair,plan),baseline,rtol=0,atol=0)
            for wrong,wrong_hidden in ((pair[::-1],hidden),(pair,hidden[:,:,:-1])):
                try:
                    planned_loss(head,wrong_hidden,wrong,plan)
                except ValueError:
                    pass
                else:
                    raise AssertionError('Invalid pair or width accepted')
        outcomes.append({'batch':batch,'pair':pair,'loss':float(loss_a),'gradients_exact':True,
                         'active':int(active.sum()),'pad':target.numel()-int(active.sum()),
                         'tail':plan.groups.counts[-1],'nonempty_groups':groups,'old_ops':ops_a,'planned_ops':ops_b})
    vectors = sum(p.groups.order.numel() for p in plans.values())
    # Member labels are views of one sorted vector per pair. Group counts are host tuples.
    resident = 5*vectors*8
    saved = len(pairs)-len(plans)
    gate = resident<=128*1024**2 and len(uses)==len(plans) and all(
        p['gradients_exact'] and p['old_ops']['aten::nonzero']>=2 for p in outcomes)
    result = {'fit':roles['fit'],'model_sha256':sha(asset),'vocabulary_sha256':sha(PRIOR/'prefix-512.json'),
              'steps':len(pairs),'unique_pairs':len(plans),'repeated_steps':saved,'unique_active_positions':vectors,
              'resident_tensor_bytes':resident,'host_count_slots':len(plans)*len(slots),
              'count_d2h_logical_bytes_removed':len(pairs)*len(slots)*8,'boolean_gathers_removed_per_step':2,
              'head_active_positions':active_total,'retained_member_launches':launches,
              'retained_ce_calls':launches+len(pairs),'tail_probe':tail,'probes':outcomes,
              'wrong_batch_and_width_rejected':True,'padding_invariance':True,'minimum_gpu_probe_candidate':gate,
              'reference_loaded':False,'gpu_used':False,'trained':False}
    flow.roles.source.write_result(out/'report.json',result)
    print({name:result[name] for name in ('steps','unique_pairs','repeated_steps','resident_tensor_bytes',
                                         'retained_member_launches','minimum_gpu_probe_candidate')},flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--cpu',type=int,required=True)
    args = parser.parse_args()
    psutil.Process().cpu_affinity([args.cpu])
    flow.roles.source.history.configure_cpu()
    run(args.run)
