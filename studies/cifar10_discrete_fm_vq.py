"""Run a genuine VQ-VAE pixel endpoint through the common discrete flow."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import psutil
import torch
from torch.nn import functional as F
from torch.utils.flop_counter import FlopCounterMode

import cifar10_discrete_fm_budget as flow
import cifar10_vqvae_endpoint as codec
from cifar10_fm_cost_ledger import encoder_work, sha, stop


RUN = Path('tmp/2026-12-01-cifar-vq-flow')
POSITIONS = 64


def sync(device):
    if device.type=='cuda':
        torch.cuda.synchronize(device)


def pixels(rows):
    return torch.from_numpy(np.stack([flow.roles.vq.unscan(row) for row in rows])).float()/255


def encode_and_check(model, images, device):
    sync(device)
    start = perf_counter()
    with torch.inference_mode():
        codes = torch.cat([model.quantize(model.features(row)) for row in images.split(codec.BATCH)])
    sync(device)
    return codes,perf_counter()-start


def training_work(model, batch):
    stages = {}
    for quantized in (False,True):
        model.zero_grad(set_to_none=True)
        with FlopCounterMode(display=False) as counter:
            z = model.features(batch)
            if quantized:
                q = model.vectors(model.quantize(z))
                reconstructed = model.decoder(z+(q-z).detach())
                auxiliary = F.mse_loss(q,z.detach())+.25*F.mse_loss(z,q.detach())
            else:
                reconstructed = model.decoder(z)
                auxiliary = 0
            (F.mse_loss(reconstructed,batch)+auxiliary).backward()
        key = 'quantized' if quantized else 'warm'
        stages[key] = {'registered_total':counter.get_total_flops(),
                       'registered_operations':{str(op):value for op,value in counter.get_flop_counts()['Global'].items()}}
    model.zero_grad(set_to_none=True)
    return stages


def fit_codec(out):
    fit, dev, roles = flow.roles.image_roles()
    train, seen = pixels(fit),pixels(dev)
    rng = np.random.default_rng(codec.SEED)
    updates = codec.WARMUP+codec.STEPS
    schedule = np.concatenate([rng.permutation(len(train)) for _ in range(updates*codec.BATCH//len(train)+1)])
    schedule = schedule[:updates*codec.BATCH].reshape(-1,codec.BATCH)
    flow.roles.source.write_result(out/'codec-protocol.json',{'fit':roles['fit'],'seen_diagnostic':roles['seen_diagnostic'],
        'schedule':schedule.tolist(),'seed':codec.SEED,'batch':codec.BATCH,'warm':codec.WARMUP,'quantized':codec.STEPS})
    model, trace, times = codec.train_model(train,schedule)
    torch.save(model.state_dict(),out/'vqvae.pt')
    costs = training_work(model,train[schedule[0]])
    work = costs['warm']['registered_total']*codec.WARMUP+costs['quantized']['registered_total']*codec.STEPS
    with torch.inference_mode():
        codes, _ = encode_and_check(model,seen,torch.device('cpu'))
        image = codec.rgb8(model.decode(codes))
        mse = (image.float()/255-seen.permute(0,2,3,1)).square().mean().item()
    counts = torch.bincount(codes.flatten(),minlength=codec.CODES)
    prob = counts[counts>0].double()/counts.sum()
    psnr, effective = float(-10*np.log10(mse)),float((-prob*prob.log()).sum().exp())
    passed = psnr>=20 and prob.numel()>=24 and effective>=12
    details = {'psnr':psnr,'active_codes':prob.numel(),'perplexity':effective,'gate':passed,'times':times,
               'counted_training_flop':work,'training_work_probe':costs,'exposures':int(schedule.size),'trace':trace}
    flow.roles.source.write_result(out/'codec-report.json',details)
    np.savez_compressed(out/'codec-endpoint.npz',code=codes.numpy(),rgb=image.numpy())
    print('matched codec',psnr,prob.numel(),effective,'pass',passed,'registered work',work,flush=True)
    return model,roles,details


def third_budget(rows, out, device, protocol, prior_dir):
    read = flow.roles.source.history.read_json
    write = flow.roles.source.write_result
    old_protocol = read(prior_dir/'protocol.json')
    keys = set(protocol)-{'pid','target_flop'}
    if old_protocol['target_flop']!=2**38 or any(old_protocol[key]!=protocol[key] for key in keys):
        raise ValueError('Archived VQ second-budget protocol differs')
    with np.load(prior_dir/'endpoint.npz',allow_pickle=False) as archive:
        np.testing.assert_array_equal(rows,archive['fit_codes'])
    old = read(prior_dir/'report.json')
    ancestor = stop('vq',2**38,flow.SEED,[])
    terminal = stop('vq',2**40,flow.SEED,[])
    if (len(old['train']),old['generator_shape_flop'])!=(ancestor['steps'],ancestor['generator_flop']):
        raise ValueError('Incomplete archived VQ second-budget trace')
    weight_path = prior_dir/'flow.pt'
    binding = {key:protocol[key] for key in sorted(keys)}
    binding.update(archived_weight_sha256=sha(weight_path),schedule_seed=flow.SEED)
    saved = {}
    caps = (ancestor['steps'],2*ancestor['steps'],3*ancestor['steps'],terminal['steps'])
    times, peaks, forward = [], [], {name:0.0 for name in ('input','body','head')}
    for limit in caps:
        captured = {}
        result = flow.train(rows,codec.CODES,codec.CODES,device,2**40,resume=saved or None,
                            capture=captured,step_limit=limit)
        network, initial, trace, billed, train_s, cuda_pass, train_peak = result
        if len(trace)!=limit:
            raise ValueError(f'Incomplete VQ training segment at {limit}')
        times.append(train_s)
        peaks.append(train_peak)
        for name,value in cuda_pass.items():
            forward[name] += value
        if limit==ancestor['steps']:
            fields = ('fit_indices','active_lengths','logit_values','conv_train_flop',
                      'conv_flop_terms','cumulative_conv_flop')
            for index,(a,b) in enumerate(zip(old['train'],trace),1):
                if any(a[key]!=b[key] for key in fields) or a['conv_shapes']!=[list(pair) for pair in b['conv_shapes']]:
                    raise ValueError(f'Historical VQ step differs at {index}')
            old_weights = torch.load(weight_path,map_location='cpu',weights_only=True)
            if set(old_weights)!=set(captured['model']) or old['initial_sha256']!=initial or billed!=ancestor['generator_flop']:
                raise ValueError('Historical VQ initialization, parameters or budget differ')
            loss_delta = max(abs(a['loss']-b['loss']) for a,b in zip(old['train'],trace))
            weight_delta = max(float((tensor.cpu()-old_weights[key]).abs().max())
                               for key,tensor in captured['model'].items())
            write(out/'prefix.json',{'archived_weight_sha256':binding['archived_weight_sha256'],
                'prefix_steps':limit,'prefix_flop':billed,'loss_delta_max':loss_delta,'weight_delta_max':weight_delta})
            if not np.isfinite(loss_delta+weight_delta) or max(loss_delta,weight_delta)>1e-5:
                raise ValueError('VQ second-budget numerical prefix exceeds tolerance')
            del old,old_weights
        if limit in (ancestor['steps'],terminal['steps']):
            power = 38 if limit==ancestor['steps'] else 40
            if power==40 and billed!=terminal['generator_flop']:
                raise ValueError('Third-budget VQ work differs from planned complete update')
            state = {key:captured[key] for key in ('model','optimizer','rng','initial','device','seed','total')}
            torch.save({'binding':binding,'budget':2**power,'steps':limit,**state},out/f'state-{power}.pt')
        saved = captured
        print('VQ segment',limit,billed,train_s,flush=True)
    return (network,initial,trace,billed,sum(times),forward,max(peaks)),times


def run(out, device, power, matched, replay_from=None):
    if (power==40)!=(replay_from is not None) or (replay_from is not None and (device.type!='cuda' or not matched)):
        raise ValueError('VQ third-budget execution requires matched CUDA and archived second-budget evidence')
    read = flow.roles.source.history.read_json
    fit, _, identity = flow.roles.image_roles(load_diagnostic=False)
    if matched and device.type=='cpu':
        model, roles, details = fit_codec(out)
        assert roles['fit']==identity['fit']
        if not details['gate']:
            raise ValueError('Matched codec did not pass its registered reconstruction gate')
        codec_source = out
    else:
        codec_source = RUN/'matched-verified' if matched else codec.RUN
        model = codec.VQVAE().eval()
        model.load_state_dict(torch.load(codec_source/'vqvae.pt',map_location='cpu',weights_only=True))
        if matched:
            record = read(codec_source/'codec-protocol.json')
            assert record['fit']==identity['fit'] and read(codec_source/'codec-report.json')['gate']
        else:
            record = read(codec_source/'protocol.json')['roles']
            assert set(identity['fit'])<=set(record['fit']) and len(record['fit'])==1000
    model.to(device)
    codec_sha = flow.roles.source.history.digest_file(codec_source/'vqvae.pt')
    count = len(read(flow.pilot.RUN/'verified'/'protocol.json')['generation_bpe_lengths'])
    write = flow.roles.source.write_result
    protocol = {'fit':identity['fit'],'codec_path':str(codec_source/'vqvae.pt'),'codec_sha256':codec_sha,
        'matched_unique_fit':matched,'seed':flow.SEED,'batch':flow.BATCH,'positions':POSITIONS,'classes':codec.CODES,
        'target_flop':2**power,'device':str(device),'precision':'FP32, TF32 off','pid':psutil.Process().pid,
        'sample_identities':list(range(count)),'steps':flow.pilot.STEPS,'reference_loaded':False}
    write(out/'protocol.json',protocol)
    images = pixels(fit).to(device)
    cuda = device.type=='cuda'
    if cuda:
        torch.cuda.reset_peak_memory_stats(device)
    codes, encode_s = encode_and_check(model,images,device)
    encode_peak = torch.cuda.max_memory_allocated(device) if cuda else None
    started = perf_counter()
    rows = codes.flatten(1).cpu().numpy()
    code_transfer_s = perf_counter()-started
    assert rows.shape==(80,POSITIONS) and int(rows.min())>=0 and int(rows.max())<codec.CODES
    del images,codes
    evidence = {}
    if replay_from is None:
        result = flow.train(rows,codec.CODES,codec.CODES,device,2**power)
    else:
        result,segment_s = third_budget(rows,out,device,protocol,replay_from)
        fit_work = read(codec_source/'codec-report.json')['counted_training_flop']
        preencode = sum(encoder_work(True,len(rows)))
        evidence = {'segment_train_s':segment_s,'cost_ledger':{'generator_flop':result[3],
                    'codec_fit_flop':fit_work,'preencode_flop':preencode,
                    'total_counted_flop':result[3]+fit_work+preencode}}
    network, initial, trace, billed, train_s, cuda_pass, train_peak = result
    torch.save({key:value.cpu() for key,value in network.state_dict().items()},out/'flow.pt')
    stages = []
    generated, decoded = [],[]
    for offset in range(0,count,flow.BATCH):
        length = np.full(min(flow.BATCH,count-offset),POSITIONS)
        stage = {'first_identity':offset}
        if cuda:
            torch.cuda.reset_peak_memory_stats(device)
        started = perf_counter()
        ids, _, _, failures, _ = flow.pilot.sample(network,length,codec.CODES,np.ones(codec.CODES,dtype=int),
            None,offset,device,stage,canvas=POSITIONS)
        assert not failures and ids.shape==(len(length),POSITIONS) and ids.min()>=0 and ids.max()<codec.CODES
        stage['sample_s'] = perf_counter()-started
        stage['sample_peak'] = torch.cuda.max_memory_allocated(device) if cuda else None
        ids = ids.reshape(-1,*codec.GRID)
        generated.extend(ids)
        started = perf_counter()
        device_codes = torch.as_tensor(ids,device=device)
        sync(device)
        stage['decode_input_transfer_s'] = perf_counter()-started
        if cuda:
            torch.cuda.reset_peak_memory_stats(device)
        started = perf_counter()
        with torch.inference_mode():
            x = codec.rgb8(model.decode(device_codes))
        sync(device)
        stage['decode_s'] = perf_counter()-started
        stage['decode_peak'] = torch.cuda.max_memory_allocated(device) if cuda else None
        started = perf_counter()
        rgb = x.cpu().numpy()
        stage['rgb_transfer_s'] = perf_counter()-started
        assert rgb.shape==(len(length),32,32,3) and rgb.dtype==np.uint8
        decoded.extend(rgb)
        stages.append(stage)
    np.savez_compressed(out/'endpoint.npz',fit_codes=rows,generated_codes=generated,rgb=decoded)
    report = {'codec_sha256':codec_sha,'codebook_fitting_device':'cpu','train_s':train_s,'train_peak':train_peak,
        'generator_shape_flop':billed,'train_cuda_conv_forward_ms':cuda_pass,'train':trace,'encode_s':encode_s,
        'encode_peak':encode_peak,'code_transfer_s':code_transfer_s,'initial_sha256':initial,
        'stages':stages,'generated':len(decoded),'failed':0,**evidence}
    if replay_from is None:
        write(out/'report.json',report)
    else:
        partial = out/'report.partial.json'
        with partial.open('w',encoding='utf-8') as handle:
            json.dump(report,handle,separators=(',',':'))
        partial.replace(out/'report.json')
    print('VQ flow',len(trace),'updates',billed,'flop',len(decoded),'RGB8',flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--cpu',type=int,required=True)
    parser.add_argument('--device',choices=('cpu','cuda:0'),default='cpu')
    parser.add_argument('--budget-power',type=int,choices=(28,36,38,40),default=28)
    parser.add_argument('--matched',action='store_true')
    parser.add_argument('--replay-from',type=Path)
    args = parser.parse_args()
    psutil.Process().cpu_affinity([args.cpu])
    flow.roles.source.history.configure_cpu()
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    run(args.run,torch.device(args.device),args.budget_power,args.matched,args.replay_from)
