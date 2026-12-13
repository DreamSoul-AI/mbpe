"""Matched CPU discrete flow endpoints for original RGB bytes and pixel BPE."""

import argparse
import hashlib
from pathlib import Path
from time import perf_counter

import numpy as np
import psutil
import torch
from torch import nn
from torch.nn import functional as F

import cifar10_discrete_fm_smoke as baseline


RUN = Path("tmp/2026-12-01-cifar-bpe-fm")
SIZE, SEED, BATCH, UPDATES, STEPS = 3072, 291203, 2, 64, 16
EMBED, WIDTH = 12, 24


class Endpoint(nn.Module):
    def __init__(self, classes):
        super().__init__()
        self.embedding = nn.Embedding(classes+1, EMBED, padding_idx=classes)
        self.input = nn.Conv1d(EMBED+1, WIDTH, 3, padding=1)
        self.body = nn.Conv1d(WIDTH, WIDTH, 3, padding=1)
        self.head = nn.Conv1d(WIDTH, classes, 1)

    def hidden(self, state, time, active):
        mask = active[:, None, :]
        word = self.embedding(state.masked_fill(~active, self.embedding.padding_idx)).transpose(1, 2)
        values = torch.cat((word, time[:, None, None].expand(-1, 1, state.shape[1])), dim=1)
        hidden = F.silu(self.input(values * mask)) * mask
        return hidden + F.silu(self.body(hidden)) * mask

    def forward(self, state, time, active):
        return self.head(self.hidden(state,time,active))


def transition(clean, time, classes, rng):
    noise = torch.randint(classes, clean.shape, generator=rng,device=clean.device)
    keep = torch.rand(clean.shape, generator=rng,device=clean.device) < time[:, None]
    return torch.where(keep, clean, noise)


def reachability(widths, number):
    """Reachable byte counts for each remaining token count."""
    reach = np.zeros((number+1, SIZE+1), dtype=bool)
    reach[0, 0] = True
    distinct = np.unique(widths)
    for remaining in range(1, number+1):
        for width in distinct:
            reach[remaining, width:] |= reach[remaining-1, :-width]
    return reach


def feasible_sample(logits, widths, reach, seed):
    rng = np.random.default_rng(seed)
    byte_budget = SIZE
    output = np.empty(len(logits), dtype=np.int64)
    for i, scores in enumerate(logits):
        remaining = byte_budget - widths
        allowed = np.flatnonzero((remaining >= 0) & reach[len(logits)-i-1, remaining.clip(min=0)])
        if not len(allowed):
            raise ValueError(f"No feasible token at {i}, {byte_budget} bytes left")
        weights = scores[allowed].astype(np.float64)
        weights = np.exp(weights-weights.max()).cumsum()
        output[i] = allowed[np.searchsorted(weights, rng.random()*weights[-1], side="right")]
        byte_budget -= widths[output[i]]
    if byte_budget:
        raise ValueError(f"Nonempty endpoint byte budget {byte_budget}")
    return output


def pixel_rows(words, ids):
    raw = np.frombuffer(b"".join(words[int(token)] for token in ids), dtype=np.uint8)
    if len(raw) != SIZE:
        raise ValueError(f"Decoded {len(raw)} bytes instead of {SIZE}")
    return raw


def pixels(raw):
    return baseline.roles.vq.unscan(raw).transpose(1, 2, 0)


@torch.inference_mode()
def sample(model, lengths, classes, widths, reach, offset, device='cpu', costs=None, canvas=SIZE):
    rng = torch.Generator(device=device).manual_seed(SEED+3+offset)
    active = torch.arange(canvas,device=device)[None, :] < torch.as_tensor(lengths,device=device)[:, None]
    state = torch.randint(classes, active.shape, generator=rng,device=device)
    for step in range(STEPS):
        time = torch.full((len(lengths),), step/STEPS,device=device)
        logits = model(state, time, active).transpose(1, 2)[..., :classes]
        refresh = active & (torch.rand(active.shape, generator=rng,device=device) < 1/(STEPS-step))
        scores = logits[refresh]
        if not torch.isfinite(scores).all():
            raise FloatingPointError("Nonfinite sampled logits")
        state[refresh] = torch.multinomial(scores.softmax(1), 1, generator=rng).ravel()
    if costs is not None and torch.device(device).type == 'cuda':
        torch.cuda.synchronize(device)
    started = perf_counter()
    proposals = state.cpu().numpy().copy()
    if reach is not None:
        logits = logits[:, :max(lengths)].cpu()
    if costs is not None:
        costs['endpoint_host_transfer_s'] = perf_counter()-started
    widths_out = [int(widths[row[:n]].sum()) for row, n in zip(proposals, lengths)]
    projected = proposals.copy()
    failures = []
    started = perf_counter()
    if reach is not None:
        for i, n in enumerate(lengths):
            try:
                projected[i, :n] = feasible_sample(logits[i, :n].numpy(), widths, reach, SEED+1000+offset+i)
            except ValueError as exc:
                failures.append({"identity": offset+i, "cause": str(exc)})
    return projected, proposals, widths_out, failures, perf_counter()-started


def fit_model(clean, schedule, vocabulary, classes):
    torch.manual_seed(SEED)
    model = Endpoint(vocabulary)
    initial = hashlib.sha256(b"".join(p.detach().numpy().tobytes() for p in model.parameters())).hexdigest()
    rng = torch.Generator().manual_seed(SEED+1)
    optim = torch.optim.AdamW(model.parameters(), lr=.001)
    target = clean[:2]
    active = target != -100
    # Exercise padding even for the original byte arm.
    active[:, -1] = False
    t = torch.tensor([.25, .75])
    with torch.no_grad():
        torch.testing.assert_close(model(target,t,active),model(target.masked_fill(~active,0),t,active),rtol=0,atol=0)
    assert torch.equal(transition(target,torch.ones(2),classes,rng),target)
    left, right = (torch.Generator().manual_seed(SEED+2) for _ in range(2))
    assert torch.equal(transition(target,torch.zeros(2),classes,left),transition(target+1,torch.zeros(2),classes,right))
    trace = []
    started = perf_counter()
    for rows in schedule:
        target = clean[rows]
        active = target != -100
        time = torch.rand(BATCH, generator=rng)
        logits = model(transition(target,time,classes,rng),time,active)
        if classes < vocabulary:
            logits = logits.masked_fill(torch.arange(vocabulary)[None, :, None] >= classes, -torch.inf)
        loss = F.cross_entropy(logits, target)
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite training loss")
        optim.zero_grad(set_to_none=True)
        loss.backward()
        optim.step()
        trace.append(float(loss.detach()))
    return model.eval(), initial, trace, perf_counter()-started


def run(path):
    roles = baseline.roles
    fit, dev, identities = roles.image_roles()
    stream = roles.Stream("bpe")
    order = sorted(range(len(stream.words)), key=lambda token: (len(stream.words[token]) != 1,
                     stream.words[token][0] if len(stream.words[token]) == 1 else token))
    words = [stream.words[token] for token in order]
    assert words[:256] == [bytes([code]) for code in range(256)] and len(set(words)) == len(words)
    native_to_shared = np.argsort(order)
    bpe = [native_to_shared[stream.encode(raw).ravel()] for raw in fit]
    for raw, ids in zip(fit, bpe):
        np.testing.assert_array_equal(pixel_rows(words, ids), raw)
    n = np.array([len(ids) for ids in bpe])
    assert len(np.unique(n)) > 1
    rng = np.random.default_rng(SEED)
    schedule = np.concatenate([rng.permutation(len(fit)) for _ in range(2)])[:UPDATES*BATCH].reshape(-1,BATCH)
    # Preselect each generation length from fit alone, without any model calls.
    drawn = np.random.default_rng(SEED+2).choice(n, size=len(dev))
    asset_names = ("pytorch_model.bin", "config.json", "preprocessor_config.json")
    assets = {name: roles.source.history.digest_file(baseline.ASSET/name) for name in asset_names}
    assert assets["pytorch_model.bin"] == baseline.WEIGHT_SHA
    write = roles.source.write_result
    write(path/"protocol.json", {"roles": identities, "feature_assets": assets, "schedule": schedule.tolist(),
          "shared_to_native": order, "words_hex": [word.hex() for word in words], "fit_bpe_lengths": n.tolist(),
          "generation_bpe_lengths": drawn.tolist(), "seed": SEED, "steps": STEPS, "batch": BATCH,
          "updates": UPDATES, "positions": SIZE, "learning_rate": .001, "embedding": EMBED, "channels": WIDTH,
          "vocabulary_sha256":roles.vocab_source.DIRECT_SHA, "device": "cpu", "development_only": True})
    metric = baseline.ViTForImageClassification.from_pretrained(str(baseline.ASSET),local_files_only=True).eval()
    processor = baseline.ViTImageProcessor.from_pretrained(str(baseline.ASSET),local_files_only=True)
    reference = baseline.features(np.stack([pixels(row) for row in dev]), metric, processor)
    results = {}
    for name, rows, classes, lengths in (("raw", fit, 256, np.full(len(dev),SIZE)), ("bpe",bpe,len(words),drawn)):
        padded = np.full((len(fit), SIZE), -100, dtype=np.int64)
        for i, row in enumerate(rows):
            padded[i,:len(row)] = row
        model, initial, trace, train_s = fit_model(torch.from_numpy(padded),schedule,len(words),classes)
        torch.save(model.state_dict(),path/f"{name}.pt")
        widths = np.array([len(word) for word in words[:classes]])
        made, proposals, byte_counts, images, failures = [], [], [], [], []
        constraint_s = 0.
        started = perf_counter()
        reach = reachability(widths,int(max(lengths))) if name == "bpe" else None
        feasibility_s = perf_counter()-started
        started = perf_counter()
        canonical_matches = 0
        for offset in range(0,len(dev),BATCH):
            group = lengths[offset:offset+BATCH]
            tokens, free, counts, rejected, elapsed = sample(model,group,classes,widths,reach,offset)
            if offset == 0:
                # Separate this repeat from the primary sample time.
                first = tokens.copy()
            made.extend(tokens)
            proposals.extend(free)
            byte_counts.extend(counts)
            errors = {item["identity"] for item in rejected}
            failures.extend(rejected)
            constraint_s += elapsed
            for i, length in enumerate(group):
                if offset+i in errors:
                    continue
                ids = tokens[i,:length]
                try:
                    raw = pixel_rows(words[:classes],ids)
                    if name == "bpe":
                        np.testing.assert_array_equal(stream.decode_reference(np.asarray(order)[ids]),raw)
                        canonical_matches += int(np.array_equal(native_to_shared[stream.encode(raw).ravel()],ids))
                    image = pixels(raw)
                    np.testing.assert_array_equal(roles.vq.scan(image.transpose(2,0,1)[None])[0],raw)
                    images.append(image)
                except (ValueError, AssertionError) as exc:
                    failures.append({"identity":offset+i,"cause":str(exc)})
        sample_s = perf_counter()-started
        replay, *_ = sample(model,lengths[:BATCH],classes,widths,reach,0)
        np.testing.assert_array_equal(replay,first)
        generated = np.stack(images) if images else np.empty((0,32,32,3),dtype=np.uint8)
        observed = baseline.features(generated,metric,processor) if not failures else np.empty((0,192))
        np.savez_compressed(path/f"{name}-endpoint.npz", tokens=made, unconstrained_tokens=proposals,
                            lengths=lengths, generated=generated, generated_features=observed, real_features=reference)
        schedule_lengths = np.asarray([len(row) for row in rows])[schedule]
        mac = sum(layer.weight.numel()*SIZE for layer in (model.input,model.body,model.head))
        results[name] = {"initial_sha256":initial,"parameters":sum(p.numel() for p in model.parameters()),
            "trace":trace,"train_s":train_s,"sample_decode_s":sample_s,"constraint_s":constraint_s,
            "feasibility_table_s":feasibility_s,"fit_lengths": [int(min(map(len,rows))),int(max(map(len,rows)))],
            "train_slots":int(schedule.size*SIZE),"active_slots":int(schedule_lengths.sum()),
            "dynamic_slots_unmeasured":int(schedule_lengths.max(1).sum()*BATCH),
            "exposures":int(schedule.size),"conv_train_approx_flop":int(mac*schedule.size*6),
            "unconstrained_byte_counts":byte_counts,"unconstrained_failures":sum(count!=SIZE for count in byte_counts),
            "constrained_failures":failures,"canonical_matches":canonical_matches if name=="bpe" else None,
            "generated_count":len(generated),"deterministic_first_batch":True,
            "mmd":baseline.mmd(observed,reference) if not failures else None}
        write(path/f"{name}-report.json",results[name])
        print(name,{key:value for key,value in results[name].items() if key!="trace"},flush=True)
    assert results["raw"]["initial_sha256"] == results["bpe"]["initial_sha256"]
    write(path/"report.json",results)
    if any(arm["constrained_failures"] for arm in results.values()):
        raise RuntimeError("Incomplete endpoint, see per-arm reports")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,default=RUN)
    parser.add_argument("--cpu",type=int,required=True)
    args = parser.parse_args()
    psutil.Process().cpu_affinity([args.cpu])
    baseline.roles.source.history.configure_cpu()
    run(args.run)
