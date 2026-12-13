"""Check that stable group batching preserves the factored head's gradients."""

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import psutil
import torch
from torch import nn
from torch.nn import functional as F

import cifar10_discrete_fm_factored as experiment


@dataclass(frozen=True)
class GroupPlan:
    group: torch.Tensor
    order: torch.Tensor
    counts: tuple
    grouped_labels: tuple


def prepare_groups(head, labels):
    group, member = labels//experiment.mechanism.MEMBERS,labels%experiment.mechanism.MEMBERS
    order = torch.argsort(group,stable=True)
    counts = tuple(torch.bincount(group,minlength=len(head.valid)).tolist())
    return GroupPlan(group,order,counts,member[order].split(counts))


def grouped_loss(head, state, labels=None, *, plan=None):
    """Use a shared matrix for each observed group instead of gathering per token."""
    if plan is None:
        plan = prepare_groups(head,labels)
    elif (labels is not None or state.shape[0]!=plan.group.numel()
          or state.device!=plan.group.device or len(plan.counts)!=len(head.valid)):
        raise ValueError('Prepared groups do not match active states')
    grouped_states = state[plan.order].split(plan.counts)
    losses = []
    for i, count in enumerate(plan.counts):
        if count:
            scores = F.linear(grouped_states[i],head.weight[i],head.bias[i]).masked_fill(~head.valid[i],-torch.inf)
            losses.append(F.cross_entropy(scores,plan.grouped_labels[i],reduction='sum'))
    return F.cross_entropy(head.groups(state),plan.group)+torch.stack(losses).sum()/len(state)


def run(output):
    roles = experiment.roles
    read = roles.source.history.read_json
    root = experiment.RUN/'factored-gpu'
    protocol = read(root/'protocol.json')
    paired = read(experiment.pilot.RUN/'verified'/'protocol.json')
    fit, _, identity = roles.image_roles()
    assert identity['fit']==protocol['fit_sha256']
    slots = torch.tensor(protocol['slots'])
    valid = slots>=0
    labels = torch.empty(1280,dtype=torch.long)
    labels[slots[valid]] = torch.where(valid.flatten())[0]
    checkpoint = torch.load(root/'model.pt',map_location='cpu',weights_only=True)
    trunk = experiment.pilot.Endpoint(1280)
    trunk.head = nn.Identity()
    trunk.load_state_dict(checkpoint['backbone'])
    head = experiment.mechanism.Factored(experiment.pilot.WIDTH,len(slots),valid).double()
    head.load_state_dict(checkpoint['head'])
    stream = roles.Stream('bpe')
    shared = np.argsort(paired['shared_to_native'])
    rng = torch.Generator().manual_seed(experiment.budget.SEED+5)
    result = []
    for index in (0,30,59):
        indices = protocol['training_schedule'][index]
        tokens = [shared[stream.encode(fit[i]).ravel()] for i in indices]
        target = torch.full((len(tokens),max(map(len,tokens))),-100)
        for row, ids in zip(target,tokens):
            row[:len(ids)] = torch.from_numpy(ids)
        active = target!=-100
        time = torch.tensor([.25,.75])
        noisy = experiment.pilot.transition(target,time,1280,rng)
        with torch.no_grad():
            state = trunk.hidden(noisy,time,active).transpose(1,2)[active].double()
        state.requires_grad_()
        actual_labels = labels[target[active]]
        params = (state,*head.parameters())
        old = head.loss(state,actual_labels)
        new = grouped_loss(head,state,actual_labels)
        left = torch.autograd.grad(old,params)
        right = torch.autograd.grad(new,params)
        torch.testing.assert_close(old,new,atol=1e-10,rtol=1e-8)
        torch.testing.assert_close(left,right,atol=1e-10,rtol=1e-8)
        occupied = len(torch.unique(actual_labels//experiment.mechanism.MEMBERS))
        result.append({'update':index,'active':len(state),'occupied_groups':occupied,
            'gathered_member_weight_elements':len(state)*32*state.shape[1],
            'shared_member_weight_elements':occupied*32*state.shape[1],
            'nll_difference':float((old-new).abs().detach()),
            'gradient_differences':[float((a-b).abs().max()) for a,b in zip(left,right)]})
    roles.source.write_result(output,{'batches':result,'device':'cpu','optimizer_updates':0,
        'unbilled':['stable sort','histogram host read','row permutation','multiple launches','loss reductions']})
    print(result)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--cpu',type=int,required=True)
    args = parser.parse_args()
    psutil.Process().cpu_affinity([args.cpu])
    experiment.roles.source.history.configure_cpu()
    run(args.output)
