"""Fit one small CIFAR VQ-VAE and check two representations of its fixed codes."""

import argparse
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import psutil
from sklearn.cluster import KMeans
from tokenizers import Tokenizer, models, trainers
import torch
from torch import nn
from torch.nn import functional as F

import cifar10_window_loss_support as source
from rust_bpe_bytes import decode_rows, pack_text


RUN = Path("tmp/2026-12-01-cifar-vqvae")
SEED, BATCH, WARMUP, STEPS, CODES, DIM, MERGES = 291196, 16, 96, 640, 128, 16, 64
ALPHABET = [chr(256+i) for i in range(CODES)]
GRID = (8,8)


class VQVAE(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(nn.Conv2d(3,32,4,2,1),nn.ReLU(),
            nn.Conv2d(32,32,4,2,1),nn.ReLU(),nn.Conv2d(32,DIM,3,padding=1))
        self.book = nn.Parameter(torch.randn(CODES,DIM))
        self.decoder = nn.Sequential(nn.Conv2d(DIM,32,3,padding=1),nn.ReLU(),
            nn.ConvTranspose2d(32,32,4,2,1),nn.ReLU(),nn.ConvTranspose2d(32,3,4,2,1),nn.Sigmoid())

    def features(self, pixels):
        return F.normalize(self.encoder(pixels),dim=1)

    def book_values(self):
        return F.normalize(self.book,dim=1)

    def quantize(self, z):
        scores = z.permute(0,2,3,1) @ self.book_values().T
        return scores.argmax(dim=-1)

    def vectors(self, ids):
        return self.book_values()[ids].permute(0,3,1,2).contiguous()

    def decode(self, ids):
        return self.decoder(self.vectors(ids))


def selected_roles():
    fit, dev, selected, receipts = source.source_roles()
    fit_pixels = np.load(source.history.frozen(source.codecs.SOURCE,"fit-bytes.npy"),mmap_mode="r",allow_pickle=False)
    dev_pixels = np.load(source.codecs.SOURCE/"dev-bytes.npy",mmap_mode="r",allow_pickle=False)

    def pick(records, allowed, images, per_class):
        ids = np.asarray([int(i) for c in range(10)
                          for i in [j for j in allowed if records[j]["label"]==c][:per_class]])
        picked = images[ids]
        named = [records[i] for i in ids]
        source.check_image_hashes(picked,named)
        raw = np.stack([source.codecs.vq.unscan(row) for row in picked])
        return torch.from_numpy(raw).float()/255, [row["sha256"] for row in named]
    train, train_sha = pick(fit,range(len(fit)),fit_pixels,100)
    seen, seen_sha = pick(dev,selected,dev_pixels,10)
    assert train.shape==(1000,3,32,32) and seen.shape==(100,3,32,32)
    assert not set(train_sha)&set(seen_sha)
    return train,seen,dict(source=receipts,fit=train_sha,seen_diagnostic=seen_sha)


def train_model(images, schedule):
    torch.manual_seed(SEED)
    model = VQVAE()
    optimizer = torch.optim.AdamW(model.parameters(),lr=.001)
    log = []
    start = perf_counter()
    for i, ids in enumerate(schedule):
        if i==WARMUP:
            warm_elapsed = perf_counter()-start
            initializing = perf_counter()
            with torch.no_grad():
                sample = model.features(images[schedule[0]]).permute(0,2,3,1).reshape(-1,DIM).numpy()
                fitted = KMeans(n_clusters=CODES,n_init=1,random_state=SEED).fit(sample)
                model.book.copy_(torch.from_numpy(fitted.cluster_centers_))
            init_elapsed = perf_counter()-initializing
            vq_start = perf_counter()
        real = images[ids]
        z = model.features(real)
        if i < WARMUP:
            rec = model.decoder(z)
            auxiliary = torch.zeros(())
            used = None
        else:
            codes = model.quantize(z)
            q = model.vectors(codes)
            rec = model.decoder(z+(q-z).detach())
            auxiliary = F.mse_loss(q,z.detach())+.25*F.mse_loss(z,q.detach())
            used = int(codes.unique().numel())
        distortion = F.mse_loss(rec,real)
        loss = distortion+auxiliary
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Nonfinite VQ loss at step {i}")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        log.append({"mse":float(distortion.detach()),"aux":float(auxiliary.detach()),"used":used})
    return model.eval(),log,dict(warmup_s=warm_elapsed,codebook_init_s=init_elapsed,
                                 vq_updates_s=perf_counter()-vq_start,total_s=perf_counter()-start)


def latent_text(row):
    return "".join(ALPHABET[int(code)] for code in row)


def fit_bpe(fit_codes):
    tokenizer = Tokenizer(models.BPE())
    tokenizer.train_from_iterator(map(latent_text,fit_codes.reshape(-1,64)),length=len(fit_codes),
        trainer=trainers.BpeTrainer(vocab_size=CODES+MERGES,initial_alphabet=ALPHABET,min_frequency=2,
                                    show_progress=False))
    if len(tokenizer.get_vocab()) != CODES+MERGES:
        raise ValueError("The BPE trainer did not fill the fixed latent vocabulary")
    return tokenizer


def tokenize_reference(tokenizer, codes):
    return [entry.ids for entry in tokenizer.encode_batch(
        [latent_text(row) for row in codes.numpy().reshape(-1,64)],add_special_tokens=False)]


def tokenize(tokenizer, codes):
    if len(codes)==1:
        return tokenize_reference(tokenizer,codes)
    texts = pack_text(codes.numpy().reshape(-1,64),CODES)
    return [entry.ids for entry in tokenizer.encode_batch(texts,add_special_tokens=False)]


def unbpe_reference(tokenizer, tokens):
    expansion = ["".join(tokenizer.id_to_token(int(i)) for i in row) for row in tokens]
    if any(len(row)!=64 for row in expansion):
        raise ValueError("The latent BPE stream did not expand to a full grid")
    return torch.tensor([[ord(c)-256 for c in row] for row in expansion]).reshape(-1,*GRID)


def unbpe(tokenizer, tokens):
    if len(tokens)==1:
        return unbpe_reference(tokenizer,tokens)
    rows = decode_rows(tokenizer,tokens,64,CODES)
    return torch.from_numpy(rows.reshape(-1,*GRID)).long()


def rgb8(pixels):
    return (pixels.clamp(0,1)*255).round().to(torch.uint8).permute(0,2,3,1).contiguous()


@torch.inference_mode()
def measure(model, tokenizer, images, size):
    records = []
    for i in range(10):
        start = perf_counter()
        z = model.features(images[:size])
        encoded = perf_counter()
        codes = model.quantize(z)
        quantized = perf_counter()
        tokens = tokenize(tokenizer,codes)
        packed = perf_counter()
        rebuilt = unbpe(tokenizer,tokens)
        unpacked = perf_counter()
        first, second = (codes,rebuilt) if i%2==0 else (rebuilt,codes)
        p = rgb8(model.decode(first))
        initially = perf_counter()
        q = rgb8(model.decode(second))
        finally_at = perf_counter()
        torch.testing.assert_close(codes,rebuilt,atol=0,rtol=0)
        torch.testing.assert_close(p,q,atol=0,rtol=0)
        d = [initially-unpacked,finally_at-initially]
        if i>=2:
            records.append(dict(encoder_s=encoded-start,quantize_s=quantized-encoded,
                                bpe_pack_s=packed-quantized,bpe_unpack_s=unpacked-packed,
                                decode_raw_s=d[i%2],decode_bpe_s=d[1-i%2]))
    metrics = {key:median(row[key] for row in records) for key in records[0]}
    return {"batch":size,"precision":"FP32","median":metrics,"trials":records}


@torch.inference_mode()
def endpoint(model, train, dev, run):
    codes_for = lambda images:torch.cat([model.quantize(model.features(x)) for x in images.split(BATCH)])
    bpe_time = perf_counter()
    fit_codes = codes_for(train)
    encoded_at = perf_counter()
    tokenizer = fit_bpe(fit_codes)
    trained_at = perf_counter()
    tokenizer.save(str(run/"latent-bpe.json"))
    original = codes_for(dev)
    tokens = tokenize(tokenizer,original)
    rebuilt = unbpe(tokenizer,tokens)
    torch.testing.assert_close(original,rebuilt,atol=0,rtol=0)
    left = torch.cat([model.decode(ids) for ids in original.split(BATCH)])
    right = torch.cat([model.decode(ids) for ids in rebuilt.split(BATCH)])
    torch.testing.assert_close(left,right,atol=0,rtol=0)
    x,y = rgb8(left),rgb8(right)
    torch.testing.assert_close(x,y,atol=0,rtol=0)
    baseline = F.interpolate(F.avg_pool2d(dev,4),scale_factor=4,mode="nearest")
    metric = lambda value: -10*np.log10(float((rgb8(value).float()/255-dev.permute(0,2,3,1)).square().mean()))
    psnr, baseline_psnr = float(metric(left)),float(metric(baseline))
    count = original.bincount(minlength=CODES) if original.ndim==1 else original.flatten().bincount(minlength=CODES)
    prob = count[count>0].double()/count.sum()
    effective = float((-prob*prob.log()).sum().exp())
    lengths = np.array([len(row) for row in tokens])
    flat = np.concatenate(tokens)
    np.savez_compressed(run/"endpoint.npz",codes=original.numpy(),fit_codes=fit_codes.numpy(),
                        lengths=lengths,ids=flat,plain_pixels=x.numpy(),bpe_pixels=y.numpy())
    return {"psnr_rgb8_db":psnr,"average_pool_psnr_rgb8_db":baseline_psnr,
            "active_codes":len(prob),"perplexity":effective,"counts":count.tolist(),
            "reconstruction_gate":psnr>=20 and len(prob)>=24 and effective>=12,
            "code_grid":list(GRID),"n_images":len(dev),"plain_positions":original.numel(),
            "latent_bpe_positions":int(lengths.sum()),"latent_bpe_range":[int(lengths.min()),int(lengths.max())],
            "fit_latent_encoding_s":encoded_at-bpe_time,"bpe_train_s":trained_at-encoded_at,
            "cpu_stage_timing":[measure(model,tokenizer,dev,size) for size in (1,BATCH)],
            "same_codes":True,"same_float_pixels":True,"same_rgb8":True,"gpu_measured":False}


def run(run):
    train,dev,roles = selected_roles()
    rng = np.random.default_rng(SEED)
    schedule = np.concatenate([rng.permutation(len(train)) for _ in range(12)])[:(WARMUP+STEPS)*BATCH]
    schedule = schedule.reshape(-1,BATCH)
    source.write_result(run/"protocol.json",dict(roles=roles,schedule=schedule.tolist(),seed=SEED,
                        warmup=WARMUP,vq_steps=STEPS,code_count=CODES,latent_dimension=DIM,
                        batch=BATCH,minimum_psnr=20,minimum_used=24,minimum_perplexity=12,device="cpu"))
    model,trace,times = train_model(train,schedule)
    torch.save(model.state_dict(),run/"vqvae.pt")
    source.write_result(run/"train.json",{"times":times,"trace":trace,"parameters":sum(p.numel() for p in model.parameters())})
    results = endpoint(model,train,dev,run)
    source.write_result(run/"report.json",results)
    print({key:value for key,value in results.items() if key not in ("counts","cpu_stage_timing")},flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,default=RUN)
    parser.add_argument("--cpu",type=int,required=True)
    args = parser.parse_args()
    psutil.Process().cpu_affinity([args.cpu])
    source.history.configure_cpu()
    run(args.run)
