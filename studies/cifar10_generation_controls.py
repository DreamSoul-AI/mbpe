"""Small CIFAR-10 CPU Transformer controls with sampling all the way to pixels."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import psutil
from tokenizers import Tokenizer
import torch
from torch import nn
from torch.nn import functional as F

import cifar10_window_loss_support as source
import kmnist_window_factor as vocab_source
from mnist_ar_bpe_study import DecoderBlock, WIDTH
from rust_bpe_bytes import pack_text


RUN = Path("tmp/2026-12-01-cifar-generation")
SEED, CHUNK, BATCH, STEPS, SIZE, PATCH = 291179, 64, 2, 24, 3072, 12
vq = source.codecs.vq


class Stream:
    def __init__(self, arm, *, vocabulary=None):
        self.patch = arm == "patch"
        self.arity = PATCH if self.patch else 1
        self.words = None
        if not self.patch:
            path,digest = vocabulary if vocabulary is not None else (vocab_source.DIRECT,vocab_source.DIRECT_SHA)
            if source.history.digest_file(path) != digest:
                raise ValueError("Direct CIFAR frequency BPE changed")
            self.tokenizer = Tokenizer.from_file(str(path))
            vocabulary = self.tokenizer.get_vocab()
            self.words = [None]*len(vocabulary)
            for word, token in vocabulary.items():
                self.words[token] = bytes(ord(c)-256 for c in word)
            if not set(bytes([v]) for v in range(256)) <= set(self.words):
                raise ValueError("Missing byte fallback")
        self.classes = 256 if self.patch else len(self.words)
        self.lengths = torch.tensor([len(word) for word in self.words]) if self.words else None

    def encode(self, raw):
        ids = raw.reshape(-1,PATCH) if self.patch else np.asarray(
            self.tokenizer.encode(pack_text(raw.reshape(1,-1),256)[0],add_special_tokens=False).ids).reshape(-1,1)
        np.testing.assert_array_equal(raw,self.decode(ids))
        return ids

    def decode_reference(self, ids):
        raw = ids.ravel().astype(np.uint8) if self.patch else np.frombuffer(
            b"".join(self.words[int(token)] for token in ids.ravel()),dtype=np.uint8)
        if len(raw)!=SIZE:
            raise ValueError("The representation did not produce one complete CIFAR image")
        return raw

    def decode(self, ids):
        return self.decode_reference(ids)

    def addresses(self, ids):
        widths = np.full(len(ids),PATCH) if self.patch else self.lengths[ids[:,0]].numpy()
        return np.r_[0,np.cumsum(widths)[:-1]]


class AR(nn.Module):
    def __init__(self, stream, trunk):
        super().__init__()
        self.trunk = DecoderBlock()
        self.trunk.load_state_dict(trunk)
        self.positions = nn.Embedding(SIZE+1,WIDTH)
        self.embed = nn.Embedding(stream.classes+1,WIDTH,padding_idx=stream.classes)
        self.patch_projection = nn.Linear(PATCH*WIDTH,WIDTH) if stream.patch else None
        self.head = nn.Sequential(nn.LayerNorm(WIDTH),nn.Linear(WIDTH,stream.classes*stream.arity))
        self.arity, self.classes = stream.arity,stream.classes

    def input_features(self, ids, position):
        encoded = self.embed(ids)
        encoded = encoded[:,:,0] if self.patch_projection is None else self.patch_projection(encoded.flatten(2))
        return encoded+self.positions(position)

    def forward(self, ids, position):
        state = self.trunk(self.input_features(ids,position))
        return self.head(state).reshape(*ids.shape[:2], self.arity,self.classes)


def image_roles(*, load_diagnostic=True):
    fit_roles, dev_roles, selected, receipt = source.source_roles()
    fit = np.load(source.history.frozen(source.codecs.SOURCE,"fit-bytes.npy"),mmap_mode="r",allow_pickle=False)
    train = [np.flatnonzero([item["label"]==c for item in fit_roles])[:8] for c in range(10)]
    diagnose = [[int(i) for i in selected if dev_roles[i]["label"]==c][:2] for c in range(10)]
    def take(images, ids, records):
        indices = np.asarray(ids).ravel()
        chosen = images[indices]
        source.check_image_hashes(chosen,[records[i] for i in indices])
        return chosen, [records[i]["sha256"] for i in indices]
    fit_pixels, fit_sha = take(fit,train,fit_roles)
    dev_sha = [dev_roles[i]["sha256"] for indices in diagnose for i in indices]
    dev_pixels = None
    if load_diagnostic:
        dev = np.load(source.codecs.SOURCE/"dev-bytes.npy",mmap_mode="r",allow_pickle=False)
        dev_pixels, checked = take(dev,diagnose,dev_roles)
        assert checked==dev_sha and dev_pixels.shape==(20,SIZE)
    assert fit_pixels.shape==(80,SIZE) and len(dev_sha)==20
    assert not set(fit_sha)&set(dev_sha)
    return fit_pixels,dev_pixels,{**receipt,"fit":fit_sha,"seen_diagnostic":dev_sha}


def batch_for(stream, images):
    # Every image is shifted before blocking, so the boundary input is the previous token.
    batches = []
    inputs, targets, positions = [],[],[]
    for tokens in images:
        n = len(tokens)
        padded = (-n)%CHUNK
        seen = np.vstack((np.full((1,stream.arity),stream.classes),tokens[:-1]))
        inputs.append(np.pad(seen,((0,padded),(0,0)),constant_values=stream.classes))
        targets.append(np.pad(tokens,((0,padded),(0,0)),constant_values=-100))
        positions.append(np.pad(stream.addresses(tokens),(0,padded)))
    for arrays, width in ((inputs,stream.arity),(positions,1),(targets,stream.arity)):
        tensor = torch.from_numpy(np.concatenate(arrays).astype(np.int64)).reshape(-1,CHUNK,width)
        batches.append(tensor[:,:,0] if arrays is positions else tensor)
    return batches


@torch.no_grad()
def sample(model, stream, seed):
    model.eval()
    generator = torch.Generator().manual_seed(seed)
    beginning = perf_counter()
    played, block_ids, addresses = [], [], []
    previous = torch.full((stream.arity,),stream.classes)
    remaining = SIZE
    while remaining:
        if len(block_ids)==CHUNK:
            block_ids, addresses = [], []
        block_ids.append(previous)
        addresses.append(SIZE-remaining)
        logits = model(torch.stack(block_ids)[None],torch.tensor([addresses]))[0,-1]
        if stream.lengths is not None:
            logits = logits.masked_fill(stream.lengths>remaining,-torch.inf)
        previous = torch.multinomial(logits.softmax(-1),1,generator=generator).ravel()
        played.append(previous)
        remaining -= PATCH if stream.patch else int(stream.lengths[previous.item()])
    ids = torch.stack(played).numpy()
    before_decode = perf_counter()
    pixels = vq.unscan(stream.decode(ids)).transpose(1,2,0).copy()
    done = perf_counter()
    return ids,pixels,{"steps":len(ids),"sample_s":before_decode-beginning,
                       "pixel_restore_s":done-before_decode,"total_s":done-beginning}


def run_arm(run, arm, fit, dev, trunk, schedule):
    stream = Stream(arm)
    start = perf_counter()
    train = [stream.encode(row) for row in fit]
    scan = [stream.encode(row) for row in dev]
    encoding = perf_counter()-start
    torch.manual_seed(SEED)
    model = AR(stream,trunk)
    optimizer = torch.optim.AdamW(model.parameters(),lr=.001)
    paid, active, trace = 0,0,[]
    start = perf_counter()
    for idx in schedule:
        x,p,y = batch_for(stream,[train[i] for i in idx])
        optimizer.zero_grad(set_to_none=True)
        logits = model(x,p)
        loss = F.cross_entropy(logits.flatten(0,2),y.flatten())
        loss.backward()
        optimizer.step()
        trace.append(float(loss.detach()))
        paid += int(x.shape[0]*x.shape[1])
        active += int(torch.count_nonzero(y[:,:,0]>=0))
    train_s = perf_counter()-start
    x,p,y = batch_for(stream,scan[:1])
    with torch.no_grad():
        expected = model(x[:1],p[:1])
        mutated, shifted = x[:1].clone(),p[:1].clone()
        mutated[:,32:] = (mutated[:,32:]+1)%(stream.classes+1)
        shifted[:,32:] = (shifted[:,32:]+103)%(SIZE+1)
        torch.testing.assert_close(model(mutated,shifted)[:,:32],expected[:,:32],rtol=0,atol=0)
        test = []
        for series in scan:
            x,p,y = batch_for(stream,[series])
            test.append(F.cross_entropy(model(x,p).flatten(0,2),y.flatten(),reduction="sum").item())
    sample(model,stream,SEED)
    records = []
    for seed in (291180,291181,291182):
        ids,pixels,metrics = sample(model,stream,seed)
        assert pixels.shape==(32,32,3) and pixels.dtype==np.uint8
        np.savez_compressed(run/f"{arm}-{seed}.npz",ids=ids,pixels=pixels)
        records.append({"seed":seed,**metrics})
    torch.save(model.state_dict(),run/f"{arm}.pt")
    return {"tokenization_and_roundtrip_s":encoding,"training_s":train_s,"updates":STEPS,
            "train_active_positions":active,"train_paid_positions":paid,"train_original_bytes":STEPS*BATCH*SIZE,
            "train_trace":trace,"dev_lengths":[len(x) for x in scan],
            "dev_path_nll_per_byte":sum(test)/(SIZE*len(scan)),"samples":records,
            "cpu_rss_after_arm":psutil.Process().memory_info().rss,
            "total_parameters":sum(p.numel() for p in model.parameters())}


def main(run):
    fit,dev,receipt = image_roles()
    schedule = np.random.default_rng(SEED).permutation(len(fit))[:STEPS*BATCH].reshape(STEPS,BATCH)
    torch.manual_seed(SEED)
    trunk = DecoderBlock().state_dict()
    with (run/"protocol.json").open("x",encoding="utf-8") as f:
        json.dump({"roles":receipt,"schedule":schedule.tolist(),"seed":SEED,"attention_block":CHUNK,
                   "shared_width":WIDTH,"device":"cpu"},f,indent=2)
    output = {}
    for arm in ("bpe","patch"):
        output[arm]=run_arm(run,arm,fit,dev,trunk,schedule)
        source.write_result(run/f"{arm}-report.json",output[arm])
        print(arm,output[arm]["training_s"],output[arm]["samples"],flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,default=RUN)
    parser.add_argument("--cpu",type=int,required=True)
    args = parser.parse_args()
    psutil.Process().cpu_affinity([args.cpu])
    source.history.configure_cpu()
    main(args.run)
