"""Check a factored endpoint head without changing the dense generation pair."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import psutil
import torch
from torch import nn
from torch.nn import functional as F

import cifar10_discrete_fm_budget as budget


RUN = Path('tmp/2026-12-01-cifar-fm-head')
GROUPS, MEMBERS = 40, 32


class Factored(nn.Module):
    def __init__(self, width, count=GROUPS, valid=None):
        super().__init__()
        self.groups = nn.Linear(width,count)
        self.weight = nn.Parameter(torch.empty(count,MEMBERS,width))
        self.bias = nn.Parameter(torch.zeros(count,MEMBERS))
        self.register_buffer('valid',torch.ones(count,MEMBERS,dtype=torch.bool) if valid is None else valid)
        nn.init.normal_(self.weight,std=.1)

    def conditional(self, states, group):
        scores = torch.bmm(self.weight[group],states.unsqueeze(-1)).squeeze(-1) + self.bias[group]
        return scores.masked_fill(~self.valid[group],-torch.inf)

    def loss(self, states, target):
        groups, members = target // MEMBERS, target % MEMBERS
        return F.cross_entropy(self.groups(states),groups) + F.cross_entropy(self.conditional(states,groups),members)

    def joint(self, states):
        conditional = F.linear(states,self.weight.flatten(0,1),self.bias.flatten()).unflatten(-1,self.valid.shape)
        conditional = conditional.masked_fill(~self.valid,-torch.inf)
        return self.groups(states).log_softmax(-1).unsqueeze(-1) + conditional.log_softmax(-1)

    def sample(self, states, rng, allowed=None):
        score = self.groups(states)
        if allowed is not None:
            if not bool(allowed.any(-1).all()):
                raise ValueError('No legal endpoint group')
            score = score.masked_fill(~allowed,-torch.inf)
        group = torch.multinomial(score.softmax(-1),1,generator=rng).ravel()
        member = torch.multinomial(self.conditional(states,group).softmax(-1),1,generator=rng).ravel()
        return group * MEMBERS + member


def restrict(joint, allowed):
    """Return exact group and conditional probabilities given a per-position mask."""
    masked = joint.masked_fill(~allowed,-torch.inf)
    log_mass = masked.logsumexp(-1)
    support = allowed.any(-1)
    if not bool(support.any(-1).all()):
        raise ValueError('No legal endpoint member')
    group = log_mass.softmax(-1)
    conditional = (masked - log_mass.masked_fill(~support,0).unsqueeze(-1)).exp()
    return group, conditional


def single_width_layout(widths):
    slots, size = [], []
    for width in np.unique(widths):
        ids = np.flatnonzero(widths == width)
        for start in range(0,len(ids),MEMBERS):
            chunk = ids[start:start+MEMBERS]
            slots.append(np.pad(chunk,(0,MEMBERS-len(chunk)),constant_values=-1))
            size.append(width)
    return torch.as_tensor(np.stack(slots)),np.asarray(size)


def check_single_width(states, target, widths, reach):
    slots, group_width = single_width_layout(widths)
    valid = slots>=0
    labels = torch.empty(len(widths),dtype=torch.long)
    labels[slots[valid]] = torch.where(valid.flatten())[0]
    assert torch.equal(slots.flatten()[labels],torch.arange(len(widths)))
    head = Factored(states.shape[-1],len(slots),valid)
    check = Factored(states.shape[-1],len(slots),valid).double()
    check.load_state_dict(head.state_dict())
    small = states[:128].detach().double().requires_grad_()
    real_target = labels[target[:len(small)]]
    joint = check.joint(small)
    loss = check.loss(small,real_target)
    exhaustive = F.nll_loss(joint.flatten(1),real_target)
    torch.testing.assert_close(loss,exhaustive,rtol=1e-12,atol=1e-12)
    estimates = (small,*check.parameters())
    left = torch.autograd.grad(loss,estimates,retain_graph=True)
    right = torch.autograd.grad(exhaustive,estimates,retain_graph=True)
    torch.testing.assert_close(left,right,rtol=1e-12,atol=1e-12)
    scores = check.groups(small)
    cases = ((0,32),(3,36),(64,90))
    for remaining, byte_count in cases:
        allowed = torch.from_numpy(reach[remaining,byte_count-group_width])
        legal_ids = torch.from_numpy(reach[remaining,byte_count-widths])
        assert torch.equal((allowed[:,None]&valid).flatten()[labels],legal_ids)
        g,c = restrict(joint,allowed[:,None]&valid)
        p = scores.masked_fill(~allowed,-torch.inf).softmax(-1)
        torch.testing.assert_close(p,g,atol=1e-12,rtol=1e-12)
        torch.testing.assert_close((p.unsqueeze(-1)*c).sum((1,2)),torch.ones(len(small),dtype=small.dtype))

    rng = torch.Generator().manual_seed(budget.SEED+3)
    allowed = torch.from_numpy(reach[cases[-1][0],cases[-1][1]-group_width]).expand(len(states),-1)
    timings = {'training':[],'constrained_sampling':[]}
    for repeat in range(6):
        for mode in (timings if repeat%2==0 else reversed(timings)):
            tick = perf_counter()
            if mode == 'training':
                torch.autograd.grad(head.loss(states,labels[target]),(states,*head.parameters()))
            else:
                with torch.no_grad():
                    got = head.sample(states,rng,allowed)
                    assert bool((slots.flatten()[got]>=0).all())
                    assert bool(allowed[torch.arange(len(states)),got//MEMBERS].all())
            if repeat:
                timings[mode].append(perf_counter()-tick)
    return {'groups':len(slots),'padding_slots':int((~valid).sum()),'scores_per_state_upper':len(slots)+MEMBERS,
            'maximum_gradient_difference':max(float((a-b).abs().max()) for a,b in zip(left,right)),
            'medians':{name:float(np.median(t)) for name,t in timings.items()},'seconds':timings}


@torch.no_grad()
def hidden_batch(previous):
    panel = budget.roles.source.history.read_json(previous/'protocol.json')
    fit, _, identity = budget.roles.image_roles()
    assert identity['fit'] == panel['identity']['fit']
    stream = budget.roles.Stream('bpe')
    with (budget.pilot.RUN/'verified'/'protocol.json').open(encoding='utf-8') as handle:
        order = np.asarray(json.load(handle)['shared_to_native'])
    words = [stream.words[i] for i in order]
    assert [word.hex() for word in words] == panel['words_hex']
    rows = budget.roles.source.history.read_json(previous/'report.json')['bpe']['updates'][0]['fit_indices']
    targets = [np.argsort(order)[stream.encode(fit[i]).ravel()] for i in rows]
    target = torch.full((len(rows),max(map(len,targets))),-100)
    for row, ids in zip(target,targets):
        row[:len(ids)] = torch.from_numpy(ids)
    model = budget.pilot.Endpoint(len(words))
    model.load_state_dict(torch.load(previous/'bpe.pt',weights_only=True))
    observed = []
    active = target != -100
    time = torch.full((len(rows),),.5)
    rng = torch.Generator().manual_seed(budget.SEED+1)
    with model.head.register_forward_pre_hook(lambda _,args: observed.append(args[0])):
        model(budget.pilot.transition(target,time,len(words),rng),time,active)
    return observed[0].transpose(1,2)[active], target[active], np.array([len(word) for word in words]), rows


def run(out, previous):
    states, target, widths, rows = hidden_batch(previous)
    torch.manual_seed(budget.SEED)
    head = Factored(states.shape[-1])
    # Frozen real inputs in both float32 timings and double-precision checks.
    check = Factored(states.shape[-1]).double()
    check.load_state_dict(head.state_dict())
    common = states[:128].double().clone().requires_grad_()
    labels = target[:len(common)]
    factored = check.loss(common,labels)
    joint = check.joint(common).flatten(1)
    exhaustive = F.nll_loss(joint,labels)
    torch.testing.assert_close(factored,exhaustive,atol=1e-12,rtol=1e-12)
    torch.testing.assert_close(joint.exp().sum(1),torch.ones(len(common),dtype=joint.dtype),atol=1e-12,rtol=1e-12)
    parameters = (common,*check.parameters())
    grad_a = torch.autograd.grad(factored,parameters)
    grad_b = torch.autograd.grad(exhaustive,parameters)
    torch.testing.assert_close(grad_a,grad_b,atol=1e-12,rtol=1e-12)
    # The first feasible token must allow the residual to be encoded in the remaining positions.
    reach = budget.pilot.reachability(widths,64)
    allowed = torch.from_numpy(np.stack([reach[n,remaining-widths] for n,remaining in ((0,32),(3,36),(64,90))]))
    full = check.joint(common[:len(allowed)])
    mask = allowed.unflatten(-1,(GROUPS,MEMBERS))
    group, member = restrict(full,mask)
    direct = full.flatten(1).masked_fill(~allowed,-torch.inf).softmax(-1)
    torch.testing.assert_close((group.unsqueeze(-1)*member).flatten(1),direct,atol=1e-12,rtol=1e-12)
    assert bool(((group.unsqueeze(-1)*member)[~mask]==0).all())
    toy_joint = torch.tensor([[.005,.495],[.495,.005]],dtype=torch.float64).log()
    toy_mask = torch.tensor([[True,False],[True,False]])
    corrected, _ = restrict(toy_joint,toy_mask)
    torch.testing.assert_close(corrected,torch.tensor([.01,.99],dtype=torch.float64))
    counterexample = float((corrected-.5).abs().sum()/2)
    try:
        restrict(full,torch.zeros_like(mask))
    except ValueError:
        pass
    else:
        raise AssertionError('Empty support was accepted')

    states = states.clone().requires_grad_()
    shared_size = len(states)
    rng = torch.Generator().manual_seed(budget.SEED+2)
    dense = nn.Linear(states.shape[-1],GROUPS*MEMBERS)
    real_mask = mask[2].expand(len(states),-1,-1)

    def step(name):
        if name in ('dense_training','factored_training'):
            if name == 'dense_training':
                layer = dense
                loss = F.cross_entropy(layer(states), target)
            else:
                layer = head
                loss = head.loss(states,target)
            torch.autograd.grad(loss,(states,*layer.parameters()))
            return
        with torch.no_grad():
            if name == 'free_sampling':
                ids = head.sample(states,rng)
            else:
                p_group,p_member = restrict(head.joint(states),real_mask)
                chosen = torch.multinomial(p_group,1,generator=rng).ravel()
                member_id = torch.multinomial(p_member[torch.arange(len(states)),chosen],1,generator=rng).ravel()
                ids = chosen*MEMBERS+member_id
                assert bool(allowed[2,ids].all())
            assert bool(((ids>=0)&(ids<GROUPS*MEMBERS)).all())

    timings = {name:[] for name in ('dense_training','factored_training','free_sampling','constrained_sampling')}
    for name in timings:
        step(name)
    for repeat in range(5):
        for name in (timings if repeat%2==0 else reversed(timings)):
            tick = perf_counter()
            step(name)
            timings[name].append(perf_counter()-tick)
    result = {'fit_indices':rows,'real_active_states':shared_size,'width':states.shape[-1],
              'nll_abs_difference':float((factored-exhaustive).abs().detach()),
              'max_gradient_difference':max(float((a-b).abs().max()) for a,b in zip(grad_a,grad_b)),
              'allowed_token_counts':allowed.sum(1).tolist(),'naive_group_max_total_variation':counterexample,
              'seconds':timings,'medians':{k:float(np.median(v)) for k,v in timings.items()},
              'scores_per_state':{'dense_training':GROUPS*MEMBERS,'factored_training':GROUPS+MEMBERS,
                                  'free_sampling':GROUPS+MEMBERS,'constrained_sampling':GROUPS*(MEMBERS+1)},
              'single_width':check_single_width(states,target,widths,reach),'full_generation':False,'device':'cpu'}
    budget.roles.source.write_result(out/'report.json',result)
    print(result)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,default=RUN)
    parser.add_argument('--previous',type=Path,default=budget.RUN/'verified')
    parser.add_argument('--cpu',type=int,required=True)
    args = parser.parse_args()
    psutil.Process().cpu_affinity([args.cpu])
    budget.roles.source.history.configure_cpu()
    run(args.run,args.previous)
