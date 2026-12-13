"""Replay two pixel controls and run two latent AR arms on the same image exposure."""

import argparse
from hashlib import sha256
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import psutil
from tokenizers import Tokenizer
import torch
from torch.nn import functional as F

import cifar10_generation_controls as pixel
from cifar10_generation_cache_check import step
import cifar10_vqvae_endpoint as endpoint
from mnist_ar_bpe_study import DecoderBlock


RUN = Path("tmp/2026-12-01-cifar-four-ar")
ARMS = ("bpe","patch","vq","vq-bpe")
SAMPLE_SEEDS = (291180,291181,291182)
GROUP_SEED = 291198


class CodeStream:
    patch, arity = False,1

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.classes = endpoint.CODES if tokenizer is None else tokenizer.get_vocab_size()
        self.lengths = torch.ones(self.classes,dtype=torch.long) if tokenizer is None else torch.tensor(
            [len(tokenizer.id_to_token(i)) for i in range(self.classes)])

    def encode(self, codes):
        row = np.asarray(codes).reshape(-1)
        ids = row if self.tokenizer is None else np.asarray(
            self.tokenizer.encode(endpoint.latent_text(row),add_special_tokens=False).ids)
        ids = ids.reshape(-1,1)
        np.testing.assert_array_equal(self.decode(ids).numpy().ravel(),row)
        return ids

    def decode(self, ids):
        if self.tokenizer is None:
            return torch.from_numpy(np.asarray(ids,dtype=np.int64)).reshape(1,*endpoint.GRID)
        return endpoint.unbpe(self.tokenizer,[ids.ravel().tolist()])

    def addresses(self, ids):
        return np.r_[0,np.cumsum(self.lengths[ids[:,0]].numpy())[:-1]]


def verify_files(root, files):
    record = pixel.source.history.read_json(root/"sha256.json")
    result = {}
    for name in files:
        path = root/name
        actual = sha256(path.read_bytes()).hexdigest()
        if actual != record[path.as_posix()]:
            raise ValueError(f"Earlier artifact changed: {path}")
        result[path.as_posix()] = actual
    return result


def align(codes, identities, request):
    table = {key:i for i,key in enumerate(identities)}
    if len(table)!=len(identities) or not set(request)<=set(table):
        raise ValueError("Earlier latent role cannot reproduce the pixel generator exposure")
    return codes[[table[key] for key in request]]


def fit(stream, train, seen, trunk, schedule):
    torch.manual_seed(pixel.SEED)
    model = pixel.AR(stream,trunk)
    optimizer = torch.optim.AdamW(model.parameters(),lr=.001)
    train_ids, dev_ids = ([stream.encode(x) for x in images] for images in (train,seen))
    trace, active, paid = [],0,0
    before = perf_counter()
    for idx in schedule:
        x,p,y = pixel.batch_for(stream,[train_ids[i] for i in idx])
        optimizer.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(x,p).flatten(0,2),y.flatten())
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite latent AR loss")
        loss.backward()
        optimizer.step()
        trace.append(float(loss.detach()))
        active += int((y[:,:,0]>=0).sum())
        paid += x.shape[0]*x.shape[1]
    duration = perf_counter()-before
    model.eval()
    with torch.no_grad():
        for tokens in dev_ids:
            if len(tokens)>1:
                x,p,_ = pixel.batch_for(stream,[tokens])
                initial = model(x,p)
                x[:,1:] = (x[:,1:]+1)%(stream.classes+1)
                p[:,1:] = (p[:,1:]+17)%65
                torch.testing.assert_close(initial[:,:1],model(x,p)[:,:1],atol=0,rtol=0)
    return model,dict(updates=len(schedule),train_active_positions=active,train_paid_positions=paid,
                      training_s=duration,dev_lengths=[len(x) for x in dev_ids],train_trace=trace,
                      train_original_bytes=schedule.size*pixel.SIZE,
                      total_parameters=sum(p.numel() for p in model.parameters()))


@torch.inference_mode()
def generate(model, stream, decoder, seed):
    latent = decoder is not None
    extent = 64 if latent else pixel.SIZE
    address, draws = 0,[]
    previous = torch.full((stream.arity,),stream.classes)
    generator = torch.Generator().manual_seed(seed)
    begin = perf_counter()
    while address<extent:
        if len(draws)%pixel.CHUNK==0:
            cache = None
        logits,cache = step(model,previous,address,cache)
        if stream.lengths is not None:
            logits = logits.masked_fill(stream.lengths>extent-address,-torch.inf)
        previous = torch.multinomial(logits.softmax(-1),1,generator=generator).ravel()
        draws.append(previous)
        address += pixel.PATCH if stream.patch else int(stream.lengths[previous.item()])
    ids = torch.stack(draws).numpy()
    sampled = perf_counter()
    expanded = stream.decode(ids)
    after_expansion = perf_counter()
    if latent:
        assert expanded.shape==(1,8,8)
        decoded = decoder.decode(expanded)
    else:
        decoded = pixel.vq.unscan(expanded)
    after_decode = perf_counter()
    pixels = endpoint.rgb8(decoded)[0].numpy() if latent else decoded.transpose(1,2,0).copy()
    assert pixels.dtype==np.uint8 and pixels.shape==(32,32,3)
    stop = perf_counter()
    return ids, pixels, dict(steps=len(ids),sample_s=sampled-begin,expand_s=after_expansion-sampled,
        pixel_decode_s=after_decode-after_expansion,final_rgb8_s=stop-after_decode,total_s=stop-begin)


def padding(run, codes, streams, shuffled):
    lengths = np.array([len(streams["vq-bpe"].encode(row)) for row in codes])
    orders = {"original":np.arange(len(codes)),"index_scramble":shuffled}
    output = {}
    for name, order in orders.items():
        output[name] = {}
        for size in (1,2,8,16):
            paid = sum(len(indices)*int(lengths[indices].max()) for indices in
                       (order[i:i+size] for i in range(0,len(order),size)))
            output[name][size] = {"plain_paid":len(codes)*64,"bpe_paid":paid,"bpe_active":int(lengths.sum())}
    endpoint.source.write_result(run/"groups.json",output)


def main(run):
    original, vqrun = pixel.RUN, endpoint.RUN
    evidence = verify_files(original,["protocol.json","bpe.pt","patch.pt","bpe-report.json","patch-report.json"])
    evidence.update(verify_files(vqrun,["protocol.json","vqvae.pt","endpoint.npz","latent-bpe.json","report.json"]))
    historic = pixel.source.history.read_json(original/"protocol.json")
    vqprotocol = pixel.source.history.read_json(vqrun/"protocol.json")
    vqreport = pixel.source.history.read_json(vqrun/"report.json")
    assert vqreport["reconstruction_gate"] and vqreport["same_codes"]
    schedule = np.asarray(historic["schedule"])
    assert schedule.shape==(24,2) and np.unique(schedule).size==48
    shuffled = np.random.default_rng(GROUP_SEED).permutation(100)
    endpoint.source.write_result(run/"protocol.json",dict(reused_sha=evidence,exposure=historic["roles"],
        schedule=schedule.tolist(),group_permutation=shuffled.tolist(),group_seed=GROUP_SEED,
        sample_seeds=list(SAMPLE_SEEDS),cpu_precision="float32",repeats=3))
    with np.load(vqrun/"endpoint.npz",allow_pickle=False) as data:
        train = align(data["fit_codes"],vqprotocol["roles"]["fit"],historic["roles"]["fit"])
        all_seen = data["codes"]
        seen = align(all_seen,vqprotocol["roles"]["seen_diagnostic"],historic["roles"]["seen_diagnostic"])
    decoder = endpoint.VQVAE().eval()
    decoder.load_state_dict(torch.load(vqrun/"vqvae.pt",weights_only=True))
    streams = {"bpe":pixel.Stream("bpe"),"patch":pixel.Stream("patch"),
               "vq":CodeStream(None),"vq-bpe":CodeStream(Tokenizer.from_file(str(vqrun/"latent-bpe.json")))}
    padding(run,all_seen,streams,shuffled)
    torch.manual_seed(pixel.SEED)
    trunk = DecoderBlock().state_dict()
    models, reports = {},{}
    for arm in ARMS:
        if arm in ("bpe","patch"):
            model = pixel.AR(streams[arm],trunk).eval()
            model.load_state_dict(torch.load(original/f"{arm}.pt",weights_only=True))
            old = pixel.source.history.read_json(original/f"{arm}-report.json")
            reports[arm] = {**{key:old[key] for key in ("updates","train_active_positions","train_paid_positions",
                "train_original_bytes","training_s","total_parameters","dev_lengths")},"weights_reused":True}
        else:
            model, reports[arm] = fit(streams[arm],train,seen,trunk,schedule)
            torch.save(model.state_dict(),run/f"{arm}.pt")
        models[arm] = model
        reports[arm]["samples"] = []
    for arm in ARMS:
        generate(models[arm],streams[arm],decoder if arm.startswith("vq") else None,pixel.SEED)
    for cycle in range(3):
        for i,seed in enumerate(SAMPLE_SEEDS):
            rotation = (cycle+i)%len(ARMS)
            for arm in ARMS[rotation:]+ARMS[:rotation]:
                ids,pixels,event = generate(models[arm],streams[arm],decoder if arm.startswith("vq") else None,seed)
                path = run/f"{arm}-{seed}.npz"
                if cycle==0 and arm in ("bpe","patch"):
                    path = original/f"{arm}-{seed}.npz"
                if path.exists():
                    with np.load(path,allow_pickle=False) as previous:
                        np.testing.assert_array_equal(ids,previous["ids"])
                        np.testing.assert_array_equal(pixels,previous["pixels"])
                if cycle==0:
                    np.savez_compressed(run/f"{arm}-{seed}.npz",ids=ids,pixels=pixels)
                reports[arm]["samples"].append({"seed":seed,"cycle":cycle,**event})
    for arm in ARMS:
        samples = reports[arm]["samples"]
        reports[arm]["median"] = {key:median(s[key] for s in samples) for key in
                                  ("steps","sample_s","expand_s","pixel_decode_s","final_rgb8_s","total_s")}
        print(arm,reports[arm]["median"],flush=True)
    endpoint.source.write_result(run/"report.json",reports)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,default=RUN)
    parser.add_argument("--cpu",type=int,required=True)
    args = parser.parse_args()
    psutil.Process().cpu_affinity([args.cpu])
    pixel.source.history.configure_cpu()
    main(args.run)
