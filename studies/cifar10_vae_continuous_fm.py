"""Train a small Gaussian image VAE and a flow in its continuous latent space."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import psutil
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.flop_counter import FlopCounterMode

import cifar10_continuous_fm as flow
import cifar10_discrete_fm_vq as vq
from cifar10_fm_cost_ledger import encoder_work, sha, stop


RUN = Path('tmp/2026-12-01-cifar-vae-flow')
codec = vq.codec
roles = flow.flow.roles
D, BATCH, UPDATES, BETA = codec.DIM,codec.BATCH,codec.WARMUP+codec.STEPS,.001


class GaussianVAE(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(nn.Conv2d(3,32,4,2,1),nn.ReLU(),
            nn.Conv2d(32,32,4,2,1),nn.ReLU(),nn.Conv2d(32,2*D,3,padding=1))
        self.decoder = nn.Sequential(nn.Conv2d(D,32,3,padding=1),nn.ReLU(),
            nn.ConvTranspose2d(32,32,4,2,1),nn.ReLU(),nn.ConvTranspose2d(32,3,4,2,1),nn.Sigmoid())

    def posterior(self, image):
        mean, logvar = self.encoder(image).chunk(2,dim=1)
        return mean,logvar.clamp(-12,8)

    def loss(self, image, noise):
        mean, logvar = self.posterior(image)
        reconstructed = self.decoder(mean+noise*(logvar*.5).exp())
        kl = .5*(mean.square()+logvar.exp()-1-logvar).mean()
        return F.mse_loss(reconstructed,image),kl


def noise(count, offset):
    return torch.randn((count,D,8,8),generator=torch.Generator().manual_seed(codec.SEED+offset))


@torch.inference_mode()
def encode(model, images, epsilon):
    result = []
    for x, eps in zip(images.split(BATCH),epsilon.split(BATCH)):
        mean, logvar = model.posterior(x)
        sample = mean+eps*(logvar*.5).exp()
        if not all(bool(torch.isfinite(value).all()) for value in (mean,logvar,sample)):
            raise ValueError('Nonfinite posterior')
        result.append((mean,logvar,sample))
    return tuple(torch.cat(items) for items in zip(*result))


def train_codec(out):
    fit, dev, identities = roles.image_roles()
    train, seen = vq.pixels(fit),vq.pixels(dev)
    rng = torch.Generator().manual_seed(codec.SEED+1)
    sampling = np.random.default_rng(codec.SEED)
    schedule = np.concatenate([sampling.permutation(len(train)) for _ in range(UPDATES*BATCH//len(train)+1)])[:UPDATES*BATCH]
    schedule = schedule.reshape(-1,BATCH)
    roles.source.write_result(out/'codec-protocol.json',{'fit':identities['fit'],'seen_diagnostic':identities['seen_diagnostic'],
        'training_schedule':schedule.tolist(),'seed':codec.SEED,'updates':UPDATES,'batch':BATCH,'beta':BETA,
        'posterior_noise_offsets':{'fit':2,'seen':3},'axes':'N,H,W per latent channel, population std'})
    torch.manual_seed(codec.SEED)
    model = GaussianVAE()
    opt = torch.optim.AdamW(model.parameters(),lr=.001)
    trace = []
    start = perf_counter()
    for rows in schedule:
        reconstruction, kl = model.loss(train[rows],torch.randn((BATCH,D,8,8),generator=rng))
        loss = reconstruction + BETA*kl
        if not torch.isfinite(loss):
            raise ValueError('Nonfinite VAE objective')
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        trace.append([float(reconstruction.detach()),float(kl.detach())])
    train_s = perf_counter()-start
    model.eval()
    torch.save(model.state_dict(),out/'vae.pt')
    model.zero_grad(set_to_none=True)
    with FlopCounterMode(display=False) as counter:
        recon, kl = model.loss(train[schedule[0]],noise(BATCH,4))
        (recon+BETA*kl).backward()
    model.zero_grad(set_to_none=True)
    mean, logvar, sample = encode(model,train,noise(len(train),2))
    location = sample.mean((0,2,3),keepdim=True)
    scale = sample.std((0,2,3),unbiased=False,keepdim=True)
    with torch.inference_mode():
        dm, dv, ds = encode(model,seen,noise(len(seen),3))
        by_mean = codec.rgb8(model.decoder(dm))
        by_sample = codec.rgb8(model.decoder(ds))
        psnr = lambda image:float(-10*np.log10((image.float()/255-seen.permute(0,2,3,1)).square().mean().item()))
        mean_psnr, sample_psnr = psnr(by_mean),psnr(by_sample)
    gate = bool(mean_psnr>=20 and sample_psnr>=19.5 and (scale>1e-3).all())
    np.savez_compressed(out/'codec-endpoint.npz',fit_mean=mean.numpy(),fit_logvar=logvar.numpy(),
        fit_sample=sample.numpy(),location=location.numpy(),scale=scale.numpy(),seen_mean=dm.numpy(),
        seen_logvar=dv.numpy(),seen_sample=ds.numpy(),seen_rgb_mean=by_mean.numpy(),seen_rgb_sample=by_sample.numpy())
    report = {'mean_psnr':mean_psnr,'sample_psnr':sample_psnr,'gate':gate,'train_s':train_s,'trace':trace,
              'registered_flop_per_batch':counter.get_total_flops(),
              'train_flop':counter.get_total_flops()*UPDATES,'exposures':int(schedule.size),
              'registered_ops':{str(k):v for k,v in counter.get_flop_counts()['Global'].items()},
              'scale_range':[float(scale.min()),float(scale.max())],
              'parameters':sum(p.numel() for p in model.parameters())}
    roles.source.write_result(out/'codec-report.json',report)
    print({key:value for key,value in report.items() if key!='trace'},flush=True)
    if not gate:
        raise ValueError('Gaussian VAE failed registered reconstruction or scale gate')


@torch.inference_mode()
def generate(network, vae, location, scale, count, device):
    states, latents, rgb, seeds, phases = [],[],[],[],[]
    for first in range(0,count,flow.BATCH):
        generator = torch.Generator(device=device).manual_seed(flow.SEED+3+first)
        if device.type=='cuda':
            torch.cuda.reset_peak_memory_stats(device)
        stamp = perf_counter()
        initial = torch.randn((min(count-first,flow.BATCH),D*64),device=device,generator=generator)
        endpoint = flow.euler(network,initial,flow.STEPS)
        flow.sync(device)
        phase = {'first':first,'integration_s':perf_counter()-stamp,
                 'integrate_peak':torch.cuda.max_memory_allocated(device) if device.type=='cuda' else None}
        if device.type=='cuda':
            torch.cuda.reset_peak_memory_stats(device)
        stamp = perf_counter()
        z = endpoint.reshape(-1,D,8,8)*scale+location
        decoded = vae.decoder(z)
        packed = codec.rgb8(decoded)
        flow.sync(device)
        phase['decode_s'] = perf_counter()-stamp
        phase['decode_peak'] = torch.cuda.max_memory_allocated(device) if device.type=='cuda' else None
        if not bool(torch.isfinite(decoded).all()) or packed.shape!=(len(initial),32,32,3) or packed.dtype!=torch.uint8:
            raise ValueError(f'Malformed image for generation batch {first}')
        stamp = perf_counter()
        states.extend(endpoint.cpu().numpy())
        latents.extend(z.cpu().numpy())
        rgb.extend(packed.cpu().numpy())
        seeds.extend(initial.cpu().numpy())
        phase['archive_transfer_s'] = perf_counter()-stamp
        phases.append(phase)
    return {'normalized':np.stack(states),'latent':np.stack(latents),'rgb':np.stack(rgb),'noise':np.stack(seeds)},phases


def run(out, device, power, codec_dir, replay_from=None):
    if codec_dir is None:
        if device.type!='cpu':
            raise ValueError('GPU endpoint requires a verified frozen CPU codec')
        codec_dir = out
        train_codec(codec_dir)
    fit, _, identities = roles.image_roles(load_diagnostic=False)
    read = roles.source.history.read_json
    assert read(codec_dir/'codec-report.json')['gate']
    assert read(codec_dir/'codec-protocol.json')['fit']==identities['fit']
    count = len(read(flow.flow.pilot.RUN/'verified'/'protocol.json')['generation_bpe_lengths'])
    vae = GaussianVAE().eval()
    vae.load_state_dict(torch.load(codec_dir/'vae.pt',map_location='cpu',weights_only=True))
    vae.to(device)
    protocol = {'fit':identities['fit'],'codec':str(codec_dir/'vae.pt'),
        'codec_sha256':roles.source.history.digest_file(codec_dir/'vae.pt'),'pid':psutil.Process().pid,
        'device':str(device),'budget':2**power,'seed':flow.SEED,'solver_steps':flow.STEPS,
        'sample_identities':list(range(count)),'reference_loaded':False,'latent_shape':[D,8,8],
        'fp32_tf32_off':True,'posterior':'one deterministically drawn training sample per fitting image'}
    if replay_from is not None:
        prior_protocol = read(replay_from/'protocol.json')
        keys = ('fit','codec_sha256','seed','sample_identities','solver_steps','latent_shape','posterior','device',
                'fp32_tf32_off','reference_loaded')
        if prior_protocol['budget']!=2**38 or any(prior_protocol[key]!=protocol[key] for key in keys):
            raise ValueError('Archived second-budget protocol differs')
        protocol['replay_from'] = str(replay_from)
    roles.source.write_result(out/'protocol.json',protocol)
    images, epsilon = vq.pixels(fit).to(device),noise(len(fit),2).to(device)
    flow.sync(device)
    if device.type=='cuda':
        torch.cuda.reset_peak_memory_stats(device)
    stamp = perf_counter()
    _, _, latent = encode(vae,images,epsilon)
    flow.sync(device)
    encode_s = perf_counter()-stamp
    encode_peak = torch.cuda.max_memory_allocated(device) if device.type=='cuda' else None
    with np.load(codec_dir/'codec-endpoint.npz') as archive:
        location, scale = (torch.from_numpy(archive[key]).to(device) for key in ('location','scale'))
        torch.testing.assert_close(latent.cpu(),torch.from_numpy(archive['fit_sample']),rtol=1e-4,atol=1e-4)
    stamp = perf_counter()
    normalized = ((latent-location)/scale).flatten(1).cpu()
    transport_s = perf_counter()-stamp
    np.save(out/'fit-normalized.npy',normalized.numpy())
    del images,epsilon,latent
    options, resume_state, binding = {},{},None
    if replay_from is not None:
        archived_latent=np.load(replay_from/'fit-normalized.npy',allow_pickle=False)
        np.testing.assert_array_equal(normalized.numpy(),archived_latent)
        prior=read(replay_from/'report.json')
        archived=prior['trace']
        expected=stop('vae',2**38,flow.SEED,[D*64]*len(fit))
        if (len(archived),prior['flop'])!=(expected['steps'],expected['generator_flop']):
            raise ValueError('Old second-budget trace is incomplete')
        binding={'fit':identities['fit'],'codec_sha256':protocol['codec_sha256'],
            'scaling_archive_sha256':sha(codec_dir/'codec-endpoint.npz'),'latent_sha256':sha(out/'fit-normalized.npy'),
            'seed':flow.SEED,'schedule_seed':flow.flow.SEED,'device':str(device),'precision':'FP32, TF32 off'}

        def verify_prefix(model,opt,rng,trace,total):
            old = torch.load(replay_from/'flow.pt',map_location='cpu',weights_only=True)
            state = model.state_dict()
            without_loss = lambda row:{k:v for k,v in row.items() if k!='loss'}
            # The archive stores captured shape tuples as JSON lists.
            comparable = json.loads(json.dumps(trace))
            if total!=prior['flop'] or list(map(without_loss,archived))!=list(map(without_loss,comparable)):
                raise ValueError('Second-budget shape, schedule or work differs')
            if set(old)!=set(state):
                raise ValueError('Second-budget parameter schema differs')
            loss_delta=max(abs(a['loss']-b['loss']) for a,b in zip(archived,trace))
            weight_delta=max(float((value.cpu()-old[k]).abs().max()) for k,value in state.items())
            evidence={'archived_weight_sha256':sha(replay_from/'flow.pt'),'prefix_steps':len(trace),
                      'prefix_flop':total,'loss_delta_max':loss_delta,'weight_delta_max':weight_delta}
            roles.source.write_result(out/'prefix.json',evidence)
            if not np.isfinite(loss_delta+weight_delta) or max(loss_delta,weight_delta)>1e-5:
                raise ValueError(f'Second-budget numerical prefix differs: {evidence}')
            torch.save({'binding':binding,'budget':2**38,'model':state,'optimizer':opt.state_dict(),
                        'rng':rng.get_state(),'steps':len(trace),'total':total},out/'state-38.pt')

        options={'capture':resume_state,'prefix_step':len(archived),'prefix_check':verify_prefix}
    network, trace, report = flow.train(normalized,device,2**power,**options)
    if replay_from is not None:
        expected=stop('vae',2**power,flow.SEED,[D*64]*len(fit))
        if (report['steps'],report['flop'])!=(expected['steps'],expected['generator_flop']) or not (out/'state-38.pt').is_file():
            raise ValueError('Third-budget training did not reach the verified complete update')
        torch.save({'binding':binding,'budget':2**power,**resume_state},out/'state-40.pt')
        fit_work=read(codec_dir/'codec-report.json')['train_flop']
        encode_work=sum(encoder_work(False,len(fit)))
        report['cost_ledger']={'generator_flop':report['flop'],'codec_fit_flop':fit_work,'preencode_flop':encode_work,
            'total_counted_flop':report['flop']+fit_work+encode_work}
    torch.save({key:value.cpu() for key,value in network.state_dict().items()},out/'flow.pt')
    endpoints,phases = generate(network,vae,location,scale,count,device)
    replayed = None
    if device.type=='cpu':
        replay,_ = generate(network,vae,location,scale,count,device)
        for key in endpoints:
            np.testing.assert_array_equal(endpoints[key],replay[key])
        replayed = True
    np.savez_compressed(out/'endpoint.npz',**endpoints)
    roles.source.write_result(out/'report.json',{**report,'trace':trace,'encode_s':encode_s,'encode_peak':encode_peak,
        'normalize_and_transfer_s':transport_s,'samples':phases,'generated':len(endpoints['rgb']),
        'failed':0,'same_seed_cpu_replay':replayed})
    print(report,'real RGB8',len(endpoints['rgb']),flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--codec',type=Path)
    parser.add_argument('--cpu',type=int,required=True)
    parser.add_argument('--device',choices=('cpu','cuda:0'),default='cpu')
    parser.add_argument('--budget-power',type=int,choices=(28,36,38,40),default=28)
    parser.add_argument('--replay-from',type=Path)
    args = parser.parse_args()
    if (args.budget_power==40)!=(args.replay_from is not None) or (args.replay_from and (args.device!='cuda:0' or args.codec is None)):
        parser.error('Third budget requires a frozen codec, archived second budget, and CUDA')
    psutil.Process().cpu_affinity([args.cpu])
    roles.source.history.configure_cpu()
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    run(args.run,torch.device(args.device),args.budget_power,args.codec,args.replay_from)
