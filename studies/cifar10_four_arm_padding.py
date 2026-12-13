"""Replay identical latent inputs at natural widths under fixed row orderings."""

import argparse
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import psutil
from tokenizers import Tokenizer
import torch
from torch.nn import functional as F

import cifar10_four_arm_generation as study


def make_batches(tokens, stream, order, size):
    for start in range(0,len(order),size):
        indices = order[start:start+size]
        lengths = np.array([len(tokens[i]) for i in indices])
        shape = (len(indices),int(lengths.max()))
        x = torch.full((*shape,1),stream.classes)
        p = torch.zeros(shape,dtype=torch.int64)
        y = torch.full(shape,-100)
        for j,(i,n) in enumerate(zip(indices,lengths,strict=True)):
            row = torch.from_numpy(tokens[i].astype(np.int64))
            x[j,1:n] = row[:-1]
            p[j,:n] = torch.from_numpy(stream.addresses(tokens[i]))
            y[j,:n] = row[:,0]
        yield indices,x,p,y


@torch.inference_mode()
def evaluate(run):
    with np.load(study.endpoint.RUN/"endpoint.npz",allow_pickle=False) as data:
        latent = data["codes"]
    protocol = study.endpoint.source.history.read_json(run/"protocol.json")
    seed = protocol["group_seed"]
    shuffled = np.asarray(protocol["group_permutation"])
    np.testing.assert_array_equal(shuffled,np.random.default_rng(seed).permutation(len(latent)))
    orders = {"original":np.arange(len(latent)),"index_scramble":shuffled}
    known = study.endpoint.source.history.read_json(run/"groups.json")
    tokenizer = Tokenizer.from_file(str(study.endpoint.RUN/"latent-bpe.json"))
    cases = {}
    for arm in ("vq","vq-bpe"):
        stream = study.CodeStream(tokenizer if arm=="vq-bpe" else None)
        model = study.pixel.AR(stream,study.DecoderBlock().state_dict()).eval()
        model.load_state_dict(torch.load(run/f"{arm}.pt",weights_only=True))
        tokens = [stream.encode(x) for x in latent]
        first = None
        for size in (2,8,16):
            for name, order in orders.items():
                batches = list(make_batches(tokens,stream,order,size))
                actual = sum(x.shape[0]*x.shape[1] for _,x,_,_ in batches)
                field = "plain_paid" if arm=="vq" else "bpe_paid"
                assert actual == known[name][str(size)][field]
                scores = np.empty(len(latent))
                for indices,x,p,y in batches:
                    logits = model(x,p)[:,:,0,:]
                    nll = F.cross_entropy(logits.transpose(1,2),y,reduction="none")
                    scores[indices] = (nll.sum(1)/(y!=-100).sum(1)).numpy()
                if first is None:
                    first = scores
                np.testing.assert_allclose(first,scores,rtol=0,atol=1e-5)
                cases[arm,size,name] = (model,batches,actual,
                                       float(np.abs(first-scores).max()),[])
    for i in range(8):
        keys = list(cases)
        for key in keys[i:]+keys[:i]:
            model,batches,_,_,times = cases[key]
            start = perf_counter()
            for _,x,p,_ in batches:
                model(x,p)
            elapsed = perf_counter()-start
            if i>=2:
                times.append(elapsed)
    found = {f"{arm}.{size}.{order}":dict(paid=paid,max_delta_nll=err,median_s=median(times),trials_s=times)
             for (arm,size,order),(_,_,paid,err,times) in cases.items()}
    study.endpoint.source.write_result(run/"padding-forward.json",found)
    print({name:round(row["median_s"]*1000,3) for name,row in found.items()},flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,default=study.RUN)
    parser.add_argument("--cpu",type=int,required=True)
    args = parser.parse_args()
    psutil.Process().cpu_affinity([args.cpu])
    study.pixel.source.history.configure_cpu()
    evaluate(args.run)
