"""Compare exact incremental KV and prefix replay for the saved CPU AR models."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import psutil
import torch
from torch.nn import functional as F

import cifar10_generation_controls as control
from mnist_ar_bpe_study import DecoderBlock, HEADS, WIDTH


def step(model, token, address, cache):
    x = model.input_features(token[None,None],torch.tensor([[address]]))
    block = model.trunk
    q,k,v = block.qkv(block.norm(x)).reshape(1,1,3,HEADS,WIDTH//HEADS).permute(2,0,3,1,4)
    if cache is not None:
        k,v = (torch.cat((old,new),dim=2) for old,new in zip(cache,(k,v),strict=True))
    attn = F.scaled_dot_product_attention(q,k,v)
    hidden = x+block.out(attn.transpose(1,2).reshape(1,1,WIDTH))
    return model.head(hidden+block.ff(hidden)).reshape(model.arity,model.classes),(k,v)


@torch.inference_mode()
def check(run):
    output = {}
    for arm in ("bpe","patch"):
        stream = control.Stream(arm)
        model = control.AR(stream,DecoderBlock().state_dict()).eval()
        model.load_state_dict(torch.load(run/f"{arm}.pt",weights_only=True))
        max_error, verified = 0.,0
        timings = []
        for seed in (291180,291181,291182):
            with np.load(run/f"{arm}-{seed}.npz",allow_pickle=False) as archive:
                ids = archive["ids"]
                pixels = archive["pixels"]
            x,p,_ = control.batch_for(stream,[ids])
            dense = model(x,p).reshape(-1,stream.arity,stream.classes)[:len(ids)]
            for i in range(len(ids)):
                block,j = divmod(i,control.CHUNK)
                if j==0:
                    cache = None
                logits,cache = step(model,x[block,j],int(p[block,j]),cache)
                torch.testing.assert_close(logits,dense[i],rtol=0,atol=1e-5)
                max_error=max(max_error,float((logits-dense[i]).abs().max()))
                verified+=1
            generator = torch.Generator().manual_seed(seed)
            previous = torch.full((stream.arity,),stream.classes)
            raw = []
            address = 0
            start = perf_counter()
            while address < control.SIZE:
                if len(raw)%control.CHUNK==0:
                    cache = None
                logits,cache = step(model,previous,address,cache)
                if stream.lengths is not None:
                    logits = logits.masked_fill(stream.lengths>control.SIZE-address,-torch.inf)
                previous = torch.multinomial(logits.softmax(-1),1,generator=generator).ravel()
                raw.append(previous)
                address += control.PATCH if stream.patch else int(stream.lengths[previous.item()])
            generated = torch.stack(raw).numpy()
            before_decode = perf_counter()
            rebuilt = control.vq.unscan(stream.decode(generated)).transpose(1,2,0).copy()
            done = perf_counter()
            np.testing.assert_array_equal(generated,ids)
            np.testing.assert_array_equal(rebuilt,pixels)
            timings.append({"seed":seed,"sample_s":before_decode-start,"restore_s":done-before_decode,"total_s":done-start})
        output[arm] = {"positions_verified":verified,"max_abs_logit_error":max_error,"same_samples":True,
                       "incremental":timings}
    control.source.write_result(run/"cache-report.json",output)
    print(output,flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,default=control.RUN)
    parser.add_argument("--cpu",type=int,required=True)
    args = parser.parse_args()
    psutil.Process().cpu_affinity([args.cpu])
    control.source.history.configure_cpu()
    check(args.run)
