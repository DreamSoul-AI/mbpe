"""Train and sample the independent single-width factored BPE flow ablation."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import psutil
import torch
from torch import nn

import cifar10_discrete_fm_head as mechanism


budget = mechanism.budget
pilot, roles, baseline = budget.pilot, budget.roles, budget.baseline
RUN = Path('tmp/2026-12-01-cifar-fm-full')
UPDATES = 60


def sync(device):
    if device.type == 'cuda':
        torch.cuda.synchronize(device)


def draw_groups(scores, widths, reach, rng):
    """Choose groups serially. The remaining byte count depends only on group widths."""
    left = pilot.SIZE
    groups = np.empty(len(scores),dtype=np.int64)
    for pos, row in enumerate(scores):
        remaining = left-widths
        valid = np.flatnonzero((remaining>=0) & reach[len(scores)-pos-1,remaining.clip(min=0)])
        if not valid.size:
            raise ValueError(f'No feasible group at position {pos} with {left} bytes left')
        logits = row[valid].astype(np.float64)
        mass = np.exp(logits-logits.max()).cumsum()
        groups[pos] = valid[np.searchsorted(mass,rng.random()*mass[-1],side='right')]
        left -= widths[groups[pos]]
    if left:
        raise ValueError(f'Remaining bytes: {left}')
    return groups


@torch.inference_mode()
def generate(backbone, head, slots, group_width, reach, lengths, offset, device, *, steps=pilot.STEPS):
    started = perf_counter()
    rng = torch.Generator(device=device).manual_seed(budget.SEED+3+offset)
    active = torch.arange(max(lengths),device=device)[None,:] < torch.as_tensor(lengths,device=device)[:,None]
    classes = int((slots>=0).sum())
    x = torch.randint(classes,active.shape,device=device,generator=rng)
    refreshed = []
    for i in range(steps):
        t = torch.full((len(lengths),),i/steps,device=device)
        hidden = backbone.hidden(x,t,active).transpose(1,2)
        refresh = active & (torch.rand(x.shape,device=device,generator=rng)<1/(steps-i))
        state = hidden[refresh]
        x[refresh] = slots[head.sample(state,rng)]
        refreshed.append(len(state))
    assert refreshed[-1] == int(sum(lengths))
    sync(device)
    flow_s = perf_counter()-started
    started = perf_counter()
    free = x.cpu().numpy()
    result = free.copy()
    # Final hidden is frozen. Score all groups together, then run only the selected member heads.
    scores = head.groups(hidden).cpu().numpy()
    errors = {}
    for i,n in enumerate(lengths):
        try:
            group = draw_groups(scores[i,:n],group_width,reach,np.random.default_rng(budget.SEED+1000+offset+i))
            group = torch.as_tensor(group,device=device)
            member_rng = torch.Generator(device=device).manual_seed(budget.SEED+2000+offset+i)
            p = head.conditional(hidden[i,:n],group).softmax(-1)
            member = torch.multinomial(p,1,generator=member_rng).ravel()
            result[i,:n] = slots[group*mechanism.MEMBERS+member].cpu().numpy()
        except ValueError as exc:
            errors[offset+i] = str(exc)
    sync(device)
    return result, free, errors, {'flow_s':flow_s,'constraint_s':perf_counter()-started,
                                 'refresh_counts':refreshed,'model_width':int(max(lengths))}


def run(folder, device):
    frozen = roles.source.history.read_json(pilot.RUN/'verified'/'protocol.json')
    dense = roles.source.history.read_json(budget.RUN/'verified'/'report.json')['bpe']
    fit, dev, identity = roles.image_roles()
    assert identity['fit']==frozen['roles']['fit'] and identity['seen_diagnostic']==frozen['roles']['seen_diagnostic']
    stream = roles.Stream('bpe')
    order = np.asarray(frozen['shared_to_native'])
    to_shared = np.argsort(order)
    words = [stream.words[i] for i in order]
    widths = np.array([len(word) for word in words])
    rows = [to_shared[stream.encode(row).ravel()] for row in fit]
    assert list(map(len,rows)) == frozen['fit_bpe_lengths']
    assert [word.hex() for word in words] == frozen['words_hex']
    slots, group_width = mechanism.single_width_layout(widths)
    valid = slots>=0
    labels = torch.empty(len(words),dtype=torch.long)
    labels[slots[valid]] = torch.where(valid.flatten())[0]
    labels, flat_slots = labels.to(device),slots.flatten().to(device)
    write = roles.source.write_result
    lengths = frozen['generation_bpe_lengths']
    schedule = [row['fit_indices'] for row in dense['updates']]
    assert len(schedule)==UPDATES
    assets = {name:roles.source.history.digest_file(baseline.ASSET/name) for name in frozen['feature_assets']}
    assert assets==frozen['feature_assets']
    write(folder/'protocol.json',{'fit_sha256':identity['fit'],'seen_sha256':identity['seen_diagnostic'],
          'training_schedule':schedule,'words_hex':frozen['words_hex'],'slots':slots.tolist(),
          'group_width':group_width.tolist(),'device':str(device),'pid':psutil.Process().pid,
          'lengths':lengths,'steps':pilot.STEPS,'seed':budget.SEED,'precision':'FP32, TF32 off'})
    torch.manual_seed(budget.SEED)
    backbone = pilot.Endpoint(len(words))
    shared_initial = budget.overlay(backbone)
    assert shared_initial==dense['shared_initial_sha256']
    backbone.head = nn.Identity()
    head = mechanism.Factored(pilot.WIDTH,len(slots),valid)
    backbone.to(device)
    head.to(device)
    optim = torch.optim.AdamW([*backbone.parameters(),*head.parameters()],lr=.001)
    rng = torch.Generator(device=device).manual_seed(budget.SEED+1)
    cuda = device.type=='cuda'
    sync(device)
    if cuda:
        torch.cuda.reset_peak_memory_stats(device)
    trace = []
    started = perf_counter()
    for indices in schedule:
        lengths_batch = [len(rows[i]) for i in indices]
        width = max(lengths_batch)
        target = torch.full((len(indices),width),-100)
        for i, index in enumerate(indices):
            target[i,:lengths_batch[i]] = torch.from_numpy(rows[index])
        target = target.to(device)
        active = target!=-100
        time = torch.rand(len(indices),device=device,generator=rng)
        hidden = backbone.hidden(pilot.transition(target,time,len(words),rng),time,active)
        assert tuple(hidden.shape)==(len(indices),pilot.WIDTH,width)
        features = hidden.transpose(1,2)[active]
        loss = head.loss(features,labels[target[active]])
        if not torch.isfinite(loss):
            raise FloatingPointError('Nonfinite training objective')
        optim.zero_grad(set_to_none=True)
        loss.backward()
        optim.step()
        physical = len(indices)*width
        count = len(features)
        trace.append({'fit_indices':indices,'lengths':lengths_batch,'paid_slots':physical,'active':count,
            'trunk_flop':6*physical*(backbone.input.weight.numel()+backbone.body.weight.numel()),
            'head_flop':6*count*pilot.WIDTH*(len(slots)+mechanism.MEMBERS),'loss':float(loss.detach())})
    sync(device)
    train_s = perf_counter()-started
    train_peak = torch.cuda.max_memory_allocated(device) if cuda else None
    del optim, features, hidden, loss, target, active, time
    model_states = {name:{key:value.cpu() for key,value in model.state_dict().items()}
                    for name,model in (('backbone',backbone),('head',head))}
    torch.save(model_states,folder/'model.pt')
    if cuda:
        torch.cuda.reset_peak_memory_stats(device)
    started = perf_counter()
    reach = pilot.reachability(widths,max(lengths))
    setup_s = perf_counter()-started
    stream_tokens, free_tokens = np.full((len(lengths),pilot.SIZE),-1),np.full((len(lengths),pilot.SIZE),-1)
    sample_rows, samples, images = [], [], []
    for start in range(0,len(lengths),budget.BATCH):
        group = lengths[start:start+budget.BATCH]
        taken, free, errors, stages = generate(backbone.eval(),head.eval(),flat_slots,group_width,reach,group,start,device)
        started = perf_counter()
        for j,n in enumerate(group):
            i = start+j
            ids = taken[j,:n]
            stream_tokens[i,:n],free_tokens[i,:n] = ids,free[j,:n]
            row = {'identity':i,'tokens':n,'free_bytes':int(widths[free[j,:n]].sum()),'failure':errors.get(i)}
            if row['failure'] is None:
                try:
                    raw = pilot.pixel_rows(words,ids)
                    np.testing.assert_array_equal(stream.decode_reference(order[ids]),raw)
                    image = pilot.pixels(raw)
                    np.testing.assert_array_equal(roles.vq.scan(image.transpose(2,0,1)[None])[0],raw)
                    row['canonical'] = bool(np.array_equal(stream.encode(raw).ravel(),order[ids]))
                    images.append(image)
                except (ValueError,AssertionError) as exc:
                    row['failure'] = str(exc)
            samples.append(row)
        sample_rows.append({**stages,'decode_s':perf_counter()-started})
    sample_peak = torch.cuda.max_memory_allocated(device) if cuda else None
    rgb = np.stack(images) if images else np.empty((0,32,32,3),dtype=np.uint8)
    metric = baseline.ViTForImageClassification.from_pretrained(str(baseline.ASSET),local_files_only=True).eval()
    processor = baseline.ViTImageProcessor.from_pretrained(str(baseline.ASSET),local_files_only=True)
    reference = baseline.features(np.stack([pilot.pixels(row) for row in dev]),metric,processor)
    found = baseline.features(rgb,metric,processor) if len(rgb)==len(dev) else np.empty((0,192))
    np.savez_compressed(folder/'endpoint.npz',rgb=rgb,ids=stream_tokens,free=free_tokens,lengths=lengths,
                        features=found,reference=reference)
    report = {'shared_initial_sha256':shared_initial,'updates':trace,'training_s':train_s,
              'train_cuda_peak_allocated_bytes':train_peak,'sample_cuda_peak_allocated_bytes':sample_peak,
              'samples':samples,'sampling':sample_rows,'constraint_setup_s':setup_s,
              'mmd':baseline.mmd(found,reference) if len(rgb)==len(dev) else None}
    write(folder/'report.json',report)
    print('updates',len(trace),'training seconds',train_s,'complete RGB8',len(rgb),'MMD',report['mmd'],flush=True)
    if len(rgb)!=len(dev):
        raise RuntimeError('Incomplete endpoint; see sample receipt')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,default=RUN/'factored')
    parser.add_argument('--device',choices=('cpu','cuda:0'),default='cpu')
    parser.add_argument('--cpu',type=int,required=True)
    args = parser.parse_args()
    psutil.Process().cpu_affinity([args.cpu])
    roles.source.history.configure_cpu()
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    run(args.run,torch.device(args.device))
