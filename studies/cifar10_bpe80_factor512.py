"""Measure a same-width factored endpoint on frozen 512-rule CIFAR streams."""

import argparse
from itertools import islice
from pathlib import Path

import numpy as np
import psutil
import torch
from torch.nn import functional as F
from torch.utils.flop_counter import FlopCounterMode

import cifar10_discrete_fm_factored as sample
import cifar10_discrete_fm_head as mechanism
from cifar10_bpe80_prefix_cost import bill
from cifar10_bpe_fit_exposure import guard, table
from cifar10_fm_cost_ledger import FROZEN, batches, read, sha
from cifar10_fm_grouped_backward import grouped_loss


flow, pilot = mechanism.budget, mechanism.budget.pilot
PRIOR = Path('tmp/2026-12-02-cifar-bpe80-prefix/run')
PROBES = (0,120,239)
SAMPLE_STEPS = 4


def target_batch(rows, ids):
    target = torch.full((2,max(len(rows[i]) for i in ids)),-100)
    for slot,i in enumerate(ids):
        target[slot,:len(rows[i])] = torch.from_numpy(rows[i].astype(np.int64))
    return target


def ledger(model, rows, schedule, group_count=0):
    active = sum(len(rows[i]) for pair in schedule for i in pair)
    paid = sum(2*max(len(rows[i]) for i in pair) for pair in schedule)
    layers = bill(model,paid//2)
    if group_count:
        layers['head'] = 6*active*pilot.WIDTH*(group_count+mechanism.MEMBERS)
    return {'paid':paid,'active':active,'flop':sum(layers.values()),'layers':layers}


def execute(model, target, seed, *, head=None, mapping=None):
    model.zero_grad(set_to_none=True)
    if head is not None:
        head.zero_grad(set_to_none=True)
    rng = torch.Generator().manual_seed(seed)
    time = torch.rand(2,generator=rng)
    active = target!=-100
    classes = model.head.out_channels
    state = pilot.transition(target,time,classes,rng)
    with torch.autograd.profiler.profile(record_shapes=True) as operators:
        with FlopCounterMode(display=False) as counter:
            hidden = model.hidden(state,time,active)
            if head is None:
                scores = model.head(hidden).masked_fill(~active[:,None,:],0)
                loss = F.cross_entropy(scores,target)
            else:
                ids = mapping[target[active]]
                loss = grouped_loss(head,hidden.transpose(1,2)[active],ids)
            loss.backward()
    assert torch.isfinite(loss)
    assert torch.isfinite(model.input.weight.grad).all()
    operations = {str(op):num for op,num in counter.get_flop_counts()['Global'].items()}
    projected = bill(model,target.shape[1])
    active_count = int(active.sum())
    route = None
    if head is not None:
        groups = len(head.valid)
        projected['head'] = 6*active_count*pilot.WIDTH*(groups+mechanism.MEMBERS)
        assert all(torch.isfinite(p.grad).all() for p in head.parameters())
        names = ('aten::sort','aten::bincount','aten::index','aten::_index_put_impl_','aten::scatter_add_',
                 'aten::split_with_sizes','aten::_log_softmax','aten::_log_softmax_backward_data')
        route = {'operators':{name:sum(event.name==name for event in operators.function_events) for name in names},
                 'sorted_label_positions':active_count,'mask_selected_hidden_elements':active_count*pilot.WIDTH,
                 'stable_gather_hidden_elements':active_count*pilot.WIDTH,
                 'backward_scatter_hidden_elements':2*active_count*pilot.WIDTH,
                 'group_logit_elements':active_count*groups,
                 'member_logit_elements':active_count*mechanism.MEMBERS,
                 'member_parameter_elements_read':int(torch.unique(ids//mechanism.MEMBERS).numel())
                                                 *mechanism.MEMBERS*(pilot.WIDTH+1)}
    assert sum(operations.values())==sum(projected.values())
    return {'target_shape':list(target.shape),'active':active_count,'flop':projected,'aten':operations,'route':route}


def run(out):
    prior = read(PRIOR/'report.json')
    fit,_,roles = flow.roles.image_roles(load_diagnostic=False)
    guard(fit,roles['fit'],read(FROZEN))
    assert roles['fit']==prior['fit'] and sha(PRIOR/'streams.npz')==prior['streams_sha256']
    words = table(PRIOR/'prefix-512.json')[1]
    widths = np.asarray(list(map(len,words)))
    slots, group_width = mechanism.single_width_layout(widths)
    valid = slots>=0
    flat = slots.flatten()
    mapping = torch.empty(768,dtype=torch.long)
    mapping[slots[valid]] = torch.where(valid.flatten())[0]
    assert len(words)==768 and torch.equal(flat[mapping],torch.arange(768))
    with np.load(PRIOR/'streams.npz',allow_pickle=False) as z:
        compressed = np.split(z['ids_512'],np.cumsum(z['lengths_512'])[:-1])
    for row,raw in zip(compressed,fit,strict=True):
        np.testing.assert_array_equal(pilot.pixel_rows(words,row),raw)
    schedule = list(islice(batches(flow.SEED,80),240))
    torch.manual_seed(flow.SEED)
    raw = pilot.Endpoint(256)
    torch.manual_seed(flow.SEED)
    bpe = pilot.Endpoint(768)
    head = mechanism.Factored(pilot.WIDTH,len(slots),valid)
    probes = []
    for index in PROBES:
        pair = schedule[index]
        x,y = target_batch(fit,pair),target_batch(compressed,pair)
        probes.append({'batch':index,'fit_indices':pair,'raw':execute(raw,x,flow.SEED+1+index),
            'dense':execute(bpe,y,flow.SEED+1+index),
            'factored':execute(bpe,y,flow.SEED+1+index,head=head,mapping=mapping)})
    paired = {key:ledger(model,rows,schedule,groups) for key,model,rows,groups in
              [('raw',raw,fit,0),('dense',bpe,compressed,0),('factored',bpe,compressed,len(slots))]}
    tallies = np.bincount(np.concatenate([mapping[compressed[i]].numpy()//mechanism.MEMBERS
                              for pair in schedule for i in pair]),minlength=len(slots))
    most,least = int(np.argmax(tallies)),min((i for i,x in enumerate(tallies) if x),key=lambda i:tallies[i])
    group_load = [{'group':i,'positions':int(tallies[i]),'width':int(group_width[i]),
                   'valid_members':int(valid[i].sum()),'member_projection_logits':int(tallies[i])*mechanism.MEMBERS}
                  for i in (most,least)]
    # Validate the selected path against this head's own distribution on real hidden states.
    target = target_batch(compressed,schedule[0])
    active = target!=-100
    time = torch.full((2,),.5)
    rng = torch.Generator().manual_seed(flow.SEED+1)
    with torch.no_grad():
        values = bpe.hidden(pilot.transition(target,time,768,rng),time,active).transpose(1,2)[active][:32]
    reference_head = mechanism.Factored(pilot.WIDTH,len(slots),valid).double()
    reference_head.load_state_dict(head.state_dict())
    small = values.double().requires_grad_()
    labels = mapping[target[active][:32]]
    gathered = grouped_loss(reference_head,small,labels)
    full = F.nll_loss(reference_head.joint(small).flatten(1),labels)
    torch.testing.assert_close(gathered,full,atol=1e-11,rtol=1e-11)
    params = (small,*reference_head.parameters())
    torch.testing.assert_close(torch.autograd.grad(gathered,params,retain_graph=True),
                               torch.autograd.grad(full,params),atol=1e-11,rtol=1e-11)
    lengths = [len(compressed[i]) for i in schedule[0]]
    reach = pilot.reachability(widths,max(lengths))
    ids,free,fail,timing = sample.generate(bpe.eval(),head.eval(),flat,group_width,reach,lengths,0,
                                          torch.device('cpu'),steps=SAMPLE_STEPS)
    results,images = [],[]
    for i,n in enumerate(lengths):
        entry = {'identity':i,'tokens':n,'free_bytes':int(widths[free[i,:n]].sum()),'failure':fail.get(i)}
        if entry['failure'] is None:
            value = pilot.pixel_rows(words,ids[i,:n])
            rgb = pilot.pixels(value)
            np.testing.assert_array_equal(flow.roles.vq.scan(rgb.transpose(2,0,1)[None])[0],value)
            images.append(rgb)
        results.append(entry)
    rgb8 = np.stack(images) if images else np.empty((0,32,32,3),dtype=np.uint8)
    np.savez(out/'endpoint.npz',ids=ids,free=free,lengths=lengths,rgb=rgb8)
    draws = sum(timing['refresh_counts'])
    final = sum(lengths)
    physical = 2*max(lengths)
    sampling = {'records':results,'steps':SAMPLE_STEPS,'stages':timing,'flow_group_logits':draws*len(slots),
                'flow_member_logits':draws*mechanism.MEMBERS,'constraint_group_logits':physical*len(slots),
                'constraint_member_logits':final*mechanism.MEMBERS,
                'member_weight_gather_elements':(draws+final)*mechanism.MEMBERS*pilot.WIDTH,
                'group_selection_rows':draws+final,'free_scatter_tokens':draws,'constraint_scatter_tokens':final,
                'trunk_flop_forward':2*physical*SAMPLE_STEPS*(bpe.input.weight.numel()+bpe.body.weight.numel()),
                'head_flop_forward':2*pilot.WIDTH*(draws*(len(slots)+mechanism.MEMBERS)
                                             +physical*len(slots)+final*mechanism.MEMBERS)}
    fraction = 1-paired['factored']['layers']['head']/paired['dense']['layers']['head']
    decision = fraction>=.63 and paired['factored']['flop']<=paired['raw']['flop'] and not fail and len(rgb8)==2
    report = {'fit':roles['fit'],'groups':len(slots),'members':mechanism.MEMBERS,'slots':slots.tolist(),
              'widths':group_width.tolist(),'group_label_counts':tallies.tolist(),'common_and_tail':group_load,
              'matched_240':paired,'probes':probes,'same_head_joint_probability_and_gradients':True,
              'sampling':sampling,'endpoint_sha256':sha(out/'endpoint.npz'),'head_reduction':fraction,
              'arithmetic_and_legality_pass':decision,'trained':False,'reference_loaded':False}
    flow.roles.source.write_result(out/'report.json',report)
    print({'head_reduction':fraction,'work':{k:v['flop'] for k,v in paired.items()},
           'rgb':len(rgb8),'candidate':decision},flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--cpu',type=int,required=True)
    args = parser.parse_args()
    psutil.Process().cpu_affinity([args.cpu])
    flow.roles.source.history.configure_cpu()
    run(args.run)
