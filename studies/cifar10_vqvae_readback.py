"""Measure batch padding and the quantization contribution for a saved CPU endpoint."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import psutil
import torch

import cifar10_vqvae_endpoint as endpoint


@torch.inference_mode()
def evaluate(run):
    _, dev, roles = endpoint.selected_roles()
    protocol = endpoint.source.history.read_json(run/"protocol.json")
    assert roles["seen_diagnostic"]==protocol["roles"]["seen_diagnostic"]
    model = endpoint.VQVAE().eval()
    model.load_state_dict(torch.load(run/"vqvae.pt",weights_only=True))
    with np.load(run/"endpoint.npz",allow_pickle=False) as data:
        lengths, codes, expected = (data[key] for key in ("lengths","codes","plain_pixels"))
    start = perf_counter()
    decoded, continuous = [],[]
    for part, saved in zip(dev.split(16),np.array_split(codes,[16,32,48,64,80,96]),strict=True):
        z = model.features(part)
        ids = model.quantize(z)
        np.testing.assert_array_equal(ids.numpy(),saved)
        decoded.append(endpoint.rgb8(model.decode(ids)))
        continuous.append(endpoint.rgb8(model.decoder(z)))
    measured = perf_counter()-start
    rgb = torch.cat(decoded)
    np.testing.assert_array_equal(rgb.numpy(),expected)
    target = dev.permute(0,2,3,1)
    loss = lambda value:(value.float()/255-target).square().mean((1,2,3)).numpy()
    vq, skip = loss(rgb),loss(torch.cat(continuous))
    padding = {}
    for size in (1,2,8,16):
        paid = sum(len(row)*int(row.max()) for row in (lengths[i:i+size] for i in range(0,len(lengths),size)))
        padding[size] = dict(vq_paid=len(lengths)*64,bpe_paid=paid,bpe_active=int(lengths.sum()),
                             bpe_padding=paid-int(lengths.sum()))
    psnr = lambda v:float(-10*np.log10(v.mean()))
    found = dict(padding=padding,vq_psnr_db=psnr(vq),bypass_psnr_db=psnr(skip),
                 per_image_vq_psnr_db=[float(value) for value in -10*np.log10(vq)],
                 bypass_improves_images=int((skip<vq).sum()),readback_s=measured)
    endpoint.source.write_result(run/"cpu-readback.json",found)
    print({key:val for key,val in found.items() if key!="per_image_vq_psnr_db"},flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,default=endpoint.RUN)
    parser.add_argument("--cpu",type=int,required=True)
    args = parser.parse_args()
    psutil.Process().cpu_affinity([args.cpu])
    endpoint.source.history.configure_cpu()
    evaluate(args.run)
