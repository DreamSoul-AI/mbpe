"""Continuous pixel flow with the CIFAR-10 shared engineering contract."""

import argparse
from itertools import islice
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import psutil
import torch
from torch import nn
from torch.nn import functional as F

import cifar10_discrete_fm_budget as flow
from cifar10_fm_compute import CompleteBudget, convolution_terms
from cifar10_fm_cost_ledger import read, sha, stop


RUN = Path('tmp/2026-12-01-cifar-cont-flow')
BATCH, SIZE, SEED, STEPS = flow.BATCH,flow.SIZE,flow.SEED,flow.pilot.STEPS


class Velocity(nn.Module):
    def __init__(self):
        super().__init__()
        width = flow.pilot.WIDTH
        self.input = nn.Conv1d(2,width,3,padding=1)
        self.body = nn.Conv1d(width,width,3,padding=1)
        self.head = nn.Conv1d(width,1,1)

    def forward(self, x, time):
        values = torch.stack((x,time[:,None].expand_as(x)),dim=1)
        hidden = F.silu(self.input(values))
        return self.head(hidden+F.silu(self.body(hidden))).squeeze(1)


def bridge(source, clean, time):
    return torch.lerp(source,clean,time[:,None]),clean-source


def euler(field, source, steps):
    state = source
    for step in range(steps):
        time = torch.full((len(source),),step/steps,device=source.device,dtype=source.dtype)
        state = state + field(state,time)/steps
    return state


def to_byte(state):
    if not torch.isfinite(state).all():
        raise ValueError('Nonfinite continuous endpoint')
    return ((state.clamp(-1,1)+1)*127.5).round().to(torch.uint8)


def sync(device):
    if device.type=='cuda':
        torch.cuda.synchronize(device)


def train(clean, device, target_budget, *, capture=None, prefix_step=None, prefix_check=None, resume=None):
    torch.manual_seed(SEED)
    model = Velocity().to(device)
    ledger = CompleteBudget(target_budget)
    opt = torch.optim.AdamW(model.parameters(),lr=.001)
    rng = torch.Generator(device=device).manual_seed(SEED+1)
    kernels = [tuple(layer.weight.shape) for layer in (model.input,model.body,model.head)]
    expected = flow.cost(model,BATCH*clean.shape[1])
    # Raw scalar inputs are constants, so the first convolution skips dInput.
    expected['input'] -= expected['input']//3
    cost = sum(expected.values())
    trace = []
    if resume is not None:
        trace = list(resume['trace'])
        ledger.steps, ledger.total = resume['steps'], resume['total']
        if (not trace or ledger.steps!=len(trace) or ledger.total!=len(trace)*cost
                or trace[-1]['cumulative']!=ledger.total or ledger.total>ledger.target):
            raise ValueError('Invalid continuous resume cursor or work')
        model.load_state_dict(resume['model'])
        opt.load_state_dict(resume['optimizer'])
        rng.set_state(resume['rng'].cpu())
    timing = flow.ForwardTiming(model,device)
    shapes = []
    hooks = [layer.register_forward_hook(lambda _, ins, out: shapes.append((list(ins[0].shape),list(out.shape))))
             for layer in (model.input,model.body,model.head)]
    cuda = device.type=='cuda'
    if cuda:
        torch.cuda.reset_peak_memory_stats(device)
    sync(device)
    start = perf_counter()
    for rows in islice(flow.groups(len(clean)),ledger.steps,None):
        if not ledger.fits_closer(cost):
            break
        batch = clean[rows].to(device)
        time = torch.rand(BATCH,device=device,generator=rng)
        noise = torch.randn(batch.shape,device=device,generator=rng)
        x, target = bridge(noise,batch,time)
        shapes.clear()
        loss = F.mse_loss(model(x,time),target)
        actual = convolution_terms(shapes,kernels)
        actual['input']['input_grad'] = 0
        assert {key:sum(value.values()) for key,value in actual.items()} == expected
        if not torch.isfinite(loss):
            raise FloatingPointError('Nonfinite velocity loss')
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        ledger.commit(cost)
        trace.append({'rows':rows.tolist(),'shapes':list(shapes),'terms':actual,'cumulative':ledger.total,'loss':float(loss.detach())})
        if prefix_check is not None and ledger.steps==prefix_step:
            prefix_check(model,opt,rng,trace,ledger.total)
    seen_timing = timing.finish()
    for hook in hooks:
        hook.remove()
    ledger.check()
    if capture is not None:
        capture.update(model=model.state_dict(),optimizer=opt.state_dict(),rng=rng.get_state(),
                       steps=ledger.steps,total=ledger.total)
    return model.eval(),trace,{'train_s':perf_counter()-start,'flop':ledger.total,'steps':ledger.steps,
        'exposures':ledger.steps*BATCH,'forward_convolution_ms':seen_timing,
        'allocated_peak_bytes':torch.cuda.max_memory_allocated(device) if cuda else None}


@torch.inference_mode()
def sample(model, count, device):
    endpoints, images, records, sources = [],[],[],[]
    timing = flow.ForwardTiming(model,device)
    for offset in range(0,count,BATCH):
        rng = torch.Generator(device=device).manual_seed(SEED+3+offset)
        if device.type=='cuda':
            torch.cuda.reset_peak_memory_stats(device)
        started = perf_counter()
        source = torch.randn((min(BATCH,count-offset),SIZE),generator=rng,device=device)
        values = euler(model,source,STEPS)
        sync(device)
        integration_s = perf_counter()-started
        started = perf_counter()
        byte = to_byte(values)
        sync(device)
        convert_s = perf_counter()-started
        started = perf_counter()
        host_values,host_byte = values.cpu().numpy(),byte.cpu().numpy()
        sources.extend(source.cpu().numpy())
        transfer_s = perf_counter()-started
        started = perf_counter()
        for v,row in zip(host_values,host_byte):
            image = flow.pilot.pixels(row)
            np.testing.assert_array_equal(flow.roles.vq.scan(image.transpose(2,0,1)[None])[0],row)
            images.append(image)
            endpoints.append(v)
        records.append({'first_identity':offset,'integration_s':integration_s,'convert_s':convert_s,
                        'transfer_s':transfer_s,'inverse_scan_s':perf_counter()-started,
                        'clipped_positions':((host_values<-1)|(host_values>1)).sum(1).tolist(),
                        'allocated_peak_bytes':torch.cuda.max_memory_allocated(device) if device.type=='cuda' else None})
    return np.stack(endpoints),np.stack(images),records,timing.finish(),np.stack(sources)


def replay_options(prior_dir, output, protocol):
    keys = set(protocol)-{'pid','budget'}
    old_protocol = read(prior_dir/'protocol.json')
    if old_protocol['budget']!=2**38 or any(old_protocol[key]!=protocol[key] for key in keys):
        raise ValueError('Archived second-budget protocol differs')
    prior = read(prior_dir/'report.json')
    archived = prior['trace']
    expected = stop('pixel',2**38,SEED,[])
    if (len(archived),prior['flop'])!=(expected['steps'],expected['generator_flop']):
        raise ValueError('Archived second-budget trace is incomplete')
    old_path = prior_dir/'flow.pt'
    old_sha = sha(old_path)
    old = torch.load(old_path,map_location='cpu',weights_only=True)
    binding = {key:protocol[key] for key in sorted(keys)}
    binding.update(archived_weight_sha256=old_sha,schedule_seed=SEED)
    write = flow.roles.source.write_result
    capture = {}

    def verify(model, opt, rng, trace, total):
        actual = json.loads(json.dumps(trace))
        fields = ('rows','shapes','terms','cumulative')
        for index,(a,b) in enumerate(zip(archived,actual),1):
            if any(a[key]!=b[key] for key in fields):
                raise ValueError(f'Second-budget training record differs at update {index}')
        state = model.state_dict()
        if total!=prior['flop'] or set(state)!=set(old):
            raise ValueError('Second-budget cumulative work or parameter schema differs')
        losses = np.asarray([a['loss']-b['loss'] for a,b in zip(archived,actual)])
        loss_delta = float(np.abs(losses).max())
        weight_delta = max(float((value.cpu()-old[key]).abs().max()) for key,value in state.items())
        evidence = {'archived_weight_sha256':old_sha,'prefix_steps':len(trace),'prefix_flop':total,
                    'loss_delta_max':loss_delta,'weight_delta_max':weight_delta}
        write(output/'prefix.json',evidence)
        if not np.isfinite(loss_delta+weight_delta) or max(loss_delta,weight_delta)>1e-5:
            raise ValueError(f'Second-budget numerical prefix differs: {evidence}')
        torch.save({'binding':binding,'budget':2**38,'model':state,'optimizer':opt.state_dict(),
                    'rng':rng.get_state(),'steps':len(trace),'total':total},output/'state-38.pt')

    return binding, {'capture':capture,'prefix_step':len(archived),'prefix_check':verify}


def run(output, device, power, replay_from=None):
    if (power==40)!=(replay_from is not None) or (replay_from is not None and device.type!='cuda'):
        raise ValueError('Third-budget CUDA execution requires an archived second-budget path')
    fit, _, identity = flow.roles.image_roles(load_diagnostic=False)
    frozen = flow.roles.source.history.read_json(flow.pilot.RUN/'verified'/'protocol.json')
    assert identity['fit']==frozen['roles']['fit']
    count = len(frozen['generation_bpe_lengths'])
    stamp = perf_counter()
    clean = torch.from_numpy(fit).float()/127.5-1
    normalize_s = perf_counter()-stamp
    np.testing.assert_array_equal(to_byte(clean).numpy(),fit)
    x0 = torch.arange(8,dtype=torch.float64).reshape(2,4)/8
    x1 = -x0
    torch.testing.assert_close(bridge(x0,x1,x0.new_zeros(2))[0],x0)
    torch.testing.assert_close(bridge(x0,x1,x0.new_ones(2))[0],x1)
    torch.testing.assert_close(euler(lambda x,t:x1-x0,x0,STEPS),x1,rtol=0,atol=0)
    torch.testing.assert_close(euler(lambda x,t:t[:,None],x0,STEPS),x0+15/32,rtol=0,atol=0)
    write = flow.roles.source.write_result
    protocol = {'fit':identity['fit'],'seed':SEED,'sample_identities':list(range(count)),
        'budget':2**power,'batch':BATCH,'steps':STEPS,'device':str(device),'pid':psutil.Process().pid,
        'fp32_tf32_off':True,'reference_loaded':False,'solver':'euler-left','target':'x1-x0',
        'source':'standard normal independent by byte','time':'uniform iid by image','grid':'2x2 RGB scan'}
    options = {}
    if replay_from is not None:
        binding,options = replay_options(replay_from,output,protocol)
        protocol['replay_from'] = str(replay_from)
    write(output/'protocol.json',protocol)
    model,trace,report = train(clean,device,2**power,**options)
    if replay_from is not None:
        expected = stop('pixel',2**power,SEED,[])
        if (report['steps'],report['flop'])!=(expected['steps'],expected['generator_flop']) or not (output/'state-38.pt').is_file():
            raise ValueError('Third-budget complete update or verified ancestor missing')
        torch.save({'binding':binding,'budget':2**power,**options['capture']},output/'state-40.pt')
        report['normalize_s'] = normalize_s
        report['cost_ledger'] = {'generator_flop':report['flop'],'codec_fit_flop':0,'preencode_flop':0,
                                 'total_counted_flop':report['flop']}
    torch.save({key:value.cpu() for key,value in model.state_dict().items()},output/'flow.pt')
    continuous,rgb,records,forward_ms,sources = sample(model,count,device)
    fail = rgb.shape!=(count,32,32,3) or rgb.dtype!=np.uint8
    same_seed = None
    if device.type=='cpu':
        other, replay, *_ = sample(model,count,device)
        np.testing.assert_array_equal(continuous,other)
        np.testing.assert_array_equal(rgb,replay)
        same_seed = True
    np.savez_compressed(output/'endpoint.npz',continuous=continuous,rgb=rgb,source=sources)
    write(output/'report.json',{**report,'trace':trace,'sample':records,'sample_forward_ms':forward_ms,
        'generated':len(rgb),'failed':0 if not fail else count,'same_seed_cpu_replay':same_seed})
    if fail:
        raise ValueError('Invalid RGB8 endpoints')
    print(report,'complete RGB8',len(rgb),flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--cpu',type=int,required=True)
    parser.add_argument('--device',choices=('cpu','cuda:0'),default='cpu')
    parser.add_argument('--budget-power',type=int,choices=(28,36,38,40),default=28)
    parser.add_argument('--replay-from',type=Path)
    args = parser.parse_args()
    psutil.Process().cpu_affinity([args.cpu])
    flow.roles.source.history.configure_cpu()
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    run(args.run,torch.device(args.device),args.budget_power,args.replay_from)
