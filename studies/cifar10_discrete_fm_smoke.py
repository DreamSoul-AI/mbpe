"""Train and sample a finite-step, uncompressed RGB discrete flow on CPU."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import psutil
import torch
from torch import nn
from torch.nn import functional as F
from transformers import ViTForImageClassification, ViTImageProcessor

import cifar10_generation_controls as roles
from cifar10_vit_vq_bpe import WEIGHT_SHA


RUN = Path("tmp/2026-12-01-cifar-fm")
ASSET = Path("tmp/2026-11-29-vit-vq-assets/deit-tiny")
SEED, BATCH, UPDATES, STEPS, CLASS = 291202, 4, 64, 16, 256
WIDTH, EMBED = 32, 8


class Endpoint(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(CLASS, EMBED)
        self.conv = nn.Conv2d(3*EMBED+1,WIDTH,3,padding=1)
        self.body = nn.Conv2d(WIDTH,WIDTH,3,padding=1)
        self.head = nn.Conv2d(WIDTH,3*CLASS,1)

    def forward(self, state, t):
        x = self.embedding(state).permute(0,1,4,2,3).flatten(1,2)
        time = t[:,None,None,None].expand(-1,1,*state.shape[-2:])
        x = F.silu(self.conv(torch.cat((x,time),dim=1)))
        logits = self.head(x+F.silu(self.body(x)))
        return logits.reshape(len(x),3,CLASS,*x.shape[-2:]).transpose(1,2)


def transition(clean, t, rng):
    noise = torch.randint(CLASS,clean.shape,generator=rng)
    mask = torch.rand(clean.shape,generator=rng) < t[:,None,None,None]
    return torch.where(mask,clean,noise)


def rgb8(pixels):
    return pixels.to(torch.uint8).permute(0,2,3,1).contiguous().numpy()


@torch.inference_mode()
def sample(model, count, seed):
    generator = torch.Generator().manual_seed(seed)
    x = torch.randint(CLASS,(count,3,32,32),generator=generator)
    origin = rgb8(x)
    refreshes = []
    for i in range(STEPS):
        t = torch.full((count,),i/STEPS)
        posterior = model(x,t).permute(0,2,3,4,1).reshape(-1,CLASS)
        if not torch.isfinite(posterior).all():
            raise ValueError("Nonfinite endpoint posterior")
        refresh = torch.rand(x.shape,generator=generator) < 1/(STEPS-i)
        # Sample only positions which refresh, from the same frozen current state.
        proposal = torch.multinomial(posterior[refresh.ravel()].softmax(1),1,generator=generator).ravel()
        x = x.clone()
        x[refresh] = proposal
        refreshes.append(int(refresh.sum()))
    assert refreshes[-1]==x.numel()
    return rgb8(x),origin,refreshes


@torch.inference_mode()
def features(images, model, processor):
    xs = []
    for start in range(0,len(images),8):
        inputs = processor(list(images[start:start+8]),return_tensors="pt",input_data_format="channels_last")
        hidden = model.vit(inputs.pixel_values).last_hidden_state[:,0,:]
        assert tuple(inputs.pixel_values.shape[1:])==(3,224,224)
        if hidden.shape[1]!=192 or not torch.isfinite(hidden).all():
            raise ValueError("Unexpected frozen DeiT feature shape")
        xs.append(hidden.numpy().astype(np.float64))
    return np.concatenate(xs)


def mmd(x,y):
    kernel = lambda a,b: (1+a@b.T/a.shape[1])**3
    a,b,c = kernel(x,x),kernel(y,y),kernel(x,y)
    return float((a.sum()-a.trace())/(len(x)*(len(x)-1))+
                 (b.sum()-b.trace())/(len(y)*(len(y)-1))-2*c.mean())


def run(run):
    fit,dev,identities = roles.image_roles()
    fit = torch.from_numpy(np.stack([roles.vq.unscan(row) for row in fit])).long()
    dev = torch.from_numpy(np.stack([roles.vq.unscan(row) for row in dev])).long()
    assert fit.shape==(80,3,32,32) and dev.shape==(20,3,32,32)
    paths = (ASSET/"pytorch_model.bin",ASSET/"config.json",ASSET/"preprocessor_config.json")
    assets = {path.name:roles.source.history.digest_file(path) for path in paths}
    if assets["pytorch_model.bin"]!=WEIGHT_SHA:
        raise ValueError("The frozen feature weights changed")
    gen = np.random.default_rng(SEED)
    schedule = np.concatenate([gen.permutation(len(fit)) for _ in range(4)])[:UPDATES*BATCH].reshape(-1,BATCH)
    roles.source.write_result(run/"protocol.json",{"roles":identities,"assets":assets,"schedule":schedule.tolist(),
        "steps":UPDATES,"batch":BATCH,"seed":SEED,"sampling_steps":STEPS,"device":"cpu",
        "primary_feature_readout":"frozen DeiT 224 CLS, degree three unbiased MMD on RGB8",
        "role_scope":"fit / already seen development; no formal scaling role"})
    torch.manual_seed(SEED)
    model = Endpoint()
    optim = torch.optim.AdamW(model.parameters(),lr=.001)
    rng = torch.Generator().manual_seed(SEED+1)
    edge = fit[:2]
    assert torch.equal(transition(edge,torch.ones(2),rng),edge)
    gen_a = torch.Generator().manual_seed(SEED+2)
    gen_b = torch.Generator().manual_seed(SEED+2)
    assert torch.equal(transition(edge,torch.zeros(2),gen_a),transition((edge+1)%CLASS,torch.zeros(2),gen_b))
    clock = perf_counter()
    trace = []
    for rows in schedule:
        target = fit[rows]
        time = torch.rand(BATCH,generator=rng)
        logits = model(transition(target,time,rng),time)
        loss = F.cross_entropy(logits,target)
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite flow training loss")
        optim.zero_grad(set_to_none=True)
        loss.backward()
        optim.step()
        trace.append(float(loss.detach()))
    train_s = perf_counter()-clock
    torch.save(model.state_dict(),run/"model.pt")
    model.eval()
    started = perf_counter()
    images,noise,refreshes = sample(model,len(dev),SEED+3)
    sample_s = perf_counter()-started
    replay,_,_ = sample(model,len(dev),SEED+3)
    np.testing.assert_array_equal(replay,images)
    assert images.shape==(20,32,32,3) and images.dtype==np.uint8
    processor = ViTImageProcessor.from_pretrained(str(ASSET),local_files_only=True)
    evaluator = ViTForImageClassification.from_pretrained(str(ASSET),local_files_only=True).eval()
    real = rgb8(dev)
    observed, generated, uniform = (features(item,evaluator,processor) for item in (real,images,noise))
    with (run/"endpoint.npz").open("xb") as artifact:
        np.savez_compressed(artifact,generated=images,source_noise=noise,real_features=observed,
                            generated_features=generated,noise_features=uniform)
    mac_per_image = sum(layer.weight.numel()*32*32 for layer in (model.conv,model.body,model.head))
    roles.source.write_result(run/"report.json",{"trace":trace,"train_s":train_s,"sampling_s":sample_s,
        "exposures":int(schedule.size),"unique_fit":int(np.unique(schedule).size),
        "predicted_original_bytes":int(schedule.size*3072),
        "conv_forward_mac_per_image":mac_per_image,"conv_train_approx_flop":int(mac_per_image*schedule.size*6),
        "refreshes":refreshes,"dev_reference":len(dev),"n_generated":len(images),
        "mmd_trained":mmd(generated,observed),"mmd_uniform":mmd(uniform,observed),
        "deterministic_rgb8":True,"gpu_measured":False})
    print("mmd",mmd(generated,observed),mmd(uniform,observed),"train_s",train_s,"sample_s",sample_s,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,default=RUN)
    parser.add_argument("--cpu",type=int,required=True)
    args=parser.parse_args()
    psutil.Process().cpu_affinity([args.cpu])
    roles.source.history.configure_cpu()
    run(args.run)
