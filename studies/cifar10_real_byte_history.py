"""Measure the value of older observed RGB bytes on a fixed CIFAR-10 development panel."""

import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from cifar10_ar_nll_eval import paired_intervals
from cifar10_lossless_vq_bpe import BATCH, BLOCK, GRID, event, scan
from cifar10_vq_tail_replication import configure_cpu
from rgb_capacity_study import digest_file, read_json, save_json


SOURCE = Path("tmp/2026-11-29-cifar10-bpe-scale/run-01")
SOURCE_HASHES = {
    "learn.npz": "471c6e50857f64f9f80f65fdd06eb0a754a0eced0a2a04d2610749c0ec1336e6",
    "holdout.npz": "b3ac77f0135fad8fa5a1dd41004183e1d7381b074c7444c578507400ad2b1db6",
    "split.json": "32d82d13c36a184d0c534f0d57fe0f37f49beaf87bfeaf3d5c9e971789bc3686",
}
SEEDS = (291171, 291172)
CHECKPOINTS = (0, 1000, 2000, 4000)
FIT_MODES = ("full", "tail", "recent96", "half")
CONDITIONS = (*FIT_MODES, "swap", "far120", "future")
MASK = 256
INDEX = torch.arange(GRID)
RAW_LAGS = (1, 2, 3, 6, 12, 24, 48, 96, 192)
SPATIAL_TAPS = ((0, -1), (0, -2), (-1, 0), (-1, -1), (-1, 1), (-2, 0), (-2, -1),
                (-3, 0), (-4, 0), (-6, 0), (-8, 0), (-12, 0), (-16, 0), (1, -1))
BYTE_EXPERTS = (0, 1, 2, 9, 11, 12, 14)
EXPERT_SCALE = (20, 18, 10, 8, 10, 15, 16)


def read_pack(path):
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def verify_source():
    for name, expected in SOURCE_HASHES.items():
        if digest_file(SOURCE/name) != expected:
            raise ValueError(f"Registered source changed: {name}")
    manifest = read_json(SOURCE/"split.json")
    sets = {}
    for role, name, batches, count in (("fit", "learn", {1, 2, 3, 5}, 6000),
                                        ("dev", "holdout", {4}, 1000)):
        images = read_pack(SOURCE/f"{name}.npz")["images"]
        identities = manifest["splits"][name]["samples"]
        if images.shape != (count, 3, 32, 32) or images.dtype != np.uint8 or len(identities) != count:
            raise ValueError(f"Unexpected shape or identity count: {name}")
        hashes = [sample["sha256"] for sample in identities]
        if (len(set(hashes)) != count or {sample["batch"] for sample in identities} != batches
                or any(sha256(image.transpose(1, 2, 0).tobytes()).hexdigest() != expected
                       for image, expected in zip(images, hashes, strict=True))):
            raise ValueError(f"Frozen HWC image identities failed: {name}")
        sets[role] = (scan(images), identities)
    if {item["sha256"] for item in sets["fit"][1]} & {item["sha256"] for item in sets["dev"][1]}:
        raise ValueError("An image crosses fitting and scoring")
    return sets, manifest["sources"]


def dev_schedule(images, classes):
    rng = np.random.default_rng(291173)
    cuts = np.empty((len(images), 24), dtype=np.int64)
    for i in range(len(images)):
        offsets = rng.permutation(np.tile(np.arange(BLOCK), 2))
        blocks = np.concatenate([rng.choice(group, 6, replace=False)
                                 for group in np.array_split(np.arange(32, GRID//BLOCK), 4)])
        cuts[i] = blocks*BLOCK + offsets
    order = np.repeat(np.arange(len(images)), 24)
    cuts = cuts.ravel()
    donors = np.empty(len(classes), dtype=np.int64)
    for label in np.unique(classes):
        pool = rng.permutation(np.flatnonzero(classes == label))
        donors[pool] = np.roll(pool, 1)
    if np.any(donors == np.arange(len(classes))):
        raise ValueError("The control requires distinct same-class donors")
    return {"rows": order, "cuts": cuts, "labels": images[order, cuts], "donor": donors}


def prepare(run):
    event("real_history.prepare_started")
    sets, source_batches = verify_source()
    run.mkdir(parents=True, exist_ok=True)
    if (run/"protocol.json").exists():
        raise FileExistsError(run/"protocol.json")
    tracked = []
    for role, (images, identities) in sets.items():
        blob, id_file = run/f"{role}-bytes.npy", run/f"{role}-identities.json"
        np.save(blob, images)
        save_json(id_file, identities)
        tracked.extend((blob, id_file))
    dev, ids = sets["dev"]
    schedule = run/"dev-schedule.npz"
    np.savez_compressed(schedule, **dev_schedule(dev, np.array([item["label"] for item in ids])))
    tracked.append(schedule)
    for seed in SEEDS:
        rng = np.random.default_rng(seed+100)
        count = CHECKPOINTS[-1]*BATCH
        rows = np.concatenate([rng.permutation(len(sets["fit"][0])) for _ in range(6)])[:count]
        cuts = rng.integers(32*BLOCK, GRID, count)
        modes = rng.choice(len(FIT_MODES), size=count, p=(.7, .1, .1, .1))
        path = run/f"train-{seed}.npz"
        np.savez_compressed(path, rows=rows, cuts=cuts, mode=modes)
        tracked.append(path)
    save_json(run/"protocol.json", {"batch": BATCH, "updates": CHECKPOINTS, "seeds": SEEDS,
              "conditions": CONDITIONS, "source_artifacts": SOURCE_HASHES, "official_training_receipts": source_batches,
              "status": "previously exposed training and development identities; no terminal roles",
              "source_code": digest_file(Path(__file__)), "sha256": {p.name: digest_file(p) for p in tracked},
              "counts": {role: dict(Counter(row["batch"] for row in identities)) for role, (_, identities) in sets.items()}})
    event("real_history.prepare_complete", fit=6000, dev=1000, dev_targets=len(dev)*24)


def frozen(run, name):
    path = run/name
    protocol = read_json(run/"protocol.json")
    if digest_file(path) != protocol["sha256"][name]:
        raise ValueError(f"Frozen artifact changed: {name}")
    return path


def layout():
    order = scan(np.arange(GRID).reshape(1, 3, 32, 32))[0]
    inverse = np.argsort(order).reshape(3, 32, 32)
    channel, row, column = order//1024, order//32 % 32, order % 32
    columns = [np.arange(GRID)-lag for lag in RAW_LAGS]
    for y, x in SPATIAL_TAPS:
        iy, ix = row+y, column+x
        in_grid = (iy >= 0)&(ix >= 0)&(iy < 32)&(ix < 32)
        columns.append(np.where(in_grid, inverse[channel, iy.clip(0, 31), ix.clip(0, 31)], -1))
    taps = np.stack(columns, axis=1)
    taps = np.where((taps < 0)|(taps >= np.arange(GRID)[:, None]), GRID, taps)
    return map(torch.as_tensor, (taps, channel, row, column))


class ByteHistory(nn.Module):
    def __init__(self):
        super().__init__()
        taps, channel, row, column = layout()
        for name, values in (("taps", taps), ("channel", channel), ("row", row), ("column", column),
                             ("levels", torch.arange(256)), ("scales", torch.tensor(EXPERT_SCALE))):
            self.register_buffer(name, values, persistent=False)
        self.byte = nn.Embedding(MASK+1, 16, padding_idx=MASK)
        self.coordinate = nn.Embedding(3*16, 16)
        self.query = nn.Linear(16*(taps.shape[1]+1), 32)
        self.attention = nn.Linear(32, 16)
        self.row_bias = nn.Embedding(33, 1)
        self.channel_bias = nn.Embedding(3, 1)
        self.combine = nn.Linear(48, 32)
        self.category = nn.Linear(32, 256)
        self.mixture = nn.Linear(32, len(BYTE_EXPERTS)+1)

    def forward(self, ids, cuts, embeddings=None):
        visible = ids != MASK
        embeds = self.byte(ids) if embeddings is None else embeddings
        embeds = embeds.masked_fill(~visible[:, :, None], 0.)
        taps = self.taps[cuts]
        gather = taps[:, :, None].expand(-1, -1, embeds.shape[-1])
        tapped = F.pad(embeds, (0, 0, 0, 1)).gather(1, gather).flatten(1)
        coordinate = self.channel[cuts]*16 + self.row[cuts]//8*4 + self.column[cuts]//8
        query = F.gelu(self.query(torch.cat((tapped, self.coordinate(coordinate)), dim=1)))
        keys = self.attention(query)[:, :, None].contiguous()
        weights = torch.bmm(embeds, keys).squeeze(2)*.25
        row_lag = (self.row[cuts, None]-self.row[None, :]).clamp(0, 32)
        channel = (self.channel[cuts, None]-self.channel[None, :]) % 3
        bias = self.row_bias(row_lag).squeeze(2) + self.channel_bias(channel).squeeze(2)
        weights = (weights+bias).masked_fill(~visible, torch.finfo(weights.dtype).min)
        weights = weights.softmax(dim=1).masked_fill(~visible, 0.)
        memory = torch.bmm(weights[:, None, :], embeds).squeeze(1)
        hidden = F.gelu(self.combine(torch.cat((query, memory), dim=1)))
        values = F.pad(ids, (0, 1), value=MASK).gather(1, taps[:, BYTE_EXPERTS])
        laplace = -(self.levels[None, None, :]-values[:, :, None]).abs()/self.scales[None, :, None]
        distributions = torch.cat((self.category(hidden).log_softmax(-1)[:, None, :], laplace.log_softmax(-1)), dim=1)
        unavailable = F.pad(values == MASK, (1, 0), value=False)
        mixing = self.mixture(hidden).masked_fill(unavailable, -torch.inf).log_softmax(dim=1)
        return (distributions+mixing[:, :, None]).logsumexp(dim=1)


def masked_input(pixels, cuts, mode):
    left = torch.zeros_like(cuts)
    if isinstance(mode, str):
        mode = torch.tensor(FIT_MODES.index(mode) if mode in FIT_MODES else 0)
    left = torch.where(mode == 1, (cuts//BLOCK-1)*BLOCK, left)
    left = torch.where(mode == 2, cuts-96, left)
    left = torch.where(mode == 3, cuts//(2*BLOCK)*BLOCK, left)
    keep = (INDEX[None, :] < cuts[:, None]) & (INDEX[None, :] >= left.clamp_min(0)[:, None])
    return pixels.masked_fill(~keep, MASK)


def images_batch(images, rows):
    return torch.from_numpy(images[rows].astype(np.int64))


def intervention(pixels, cuts, condition, donor=None):
    if condition == "future":
        return torch.where(INDEX[None, :] >= cuts[:, None], pixels ^ 255, pixels)
    if condition == "swap":
        return torch.where(INDEX[None, :] < cuts[:, None]-96, donor, pixels)
    if condition == "far120":
        edited = pixels.clone()
        edited[:, :120] = pixels[:, :120].reshape(-1, 10, BLOCK).roll(3, dims=1).flatten(1)
        return edited
    return pixels


def new_model(seed):
    torch.manual_seed(seed)
    return ByteHistory()


def self_check(run):
    event("real_history.causality_started")
    dev = np.load(frozen(run, "dev-bytes.npy"), mmap_mode="r", allow_pickle=False)
    meta = read_pack(frozen(run, "dev-schedule.npz"))
    pixels = images_batch(dev, meta["rows"][::23][:24])
    cuts = torch.from_numpy(meta["cuts"][::23][:24])
    labels = torch.from_numpy(meta["labels"][::23][:24].astype(np.int64))
    model = new_model(SEEDS[0])
    unchanged = intervention(pixels, cuts, "future")
    detail = {}
    with torch.enable_grad():
        for condition in FIT_MODES:
            ids = masked_input(pixels, cuts, condition)
            shifted = masked_input(unchanged, cuts, condition)
            if not torch.equal(ids, shifted):
                raise ValueError("Future mutation changed observed IDs")
            embeddings = model.byte(ids).detach().requires_grad_(True)
            base = model(ids, cuts, embeddings)
            altered = model(shifted, cuts)
            torch.testing.assert_close(base, altered, atol=0, rtol=0)
            torch.testing.assert_close(base.logsumexp(1), torch.zeros(len(base)), atol=1e-6, rtol=0)
            gradient = torch.autograd.grad(F.nll_loss(base, labels), embeddings)[0]
            if torch.count_nonzero(gradient[ids == MASK]):
                raise ValueError("A masked byte contributed to the backward pass")
            old = INDEX[None, :] < (cuts[:, None]-96)
            distal = int(torch.count_nonzero(gradient[old].abs().amax(1)))
            if ((condition in {"tail", "recent96"} and distal)
                    or (condition == "full" and not distal)):
                raise ValueError("The gradient does not distinguish available old bytes")
            detail[condition] = {"targets": len(labels), "score_identical_under_future_flip": True,
                                 "future_or_hidden_nonzero_gradient": 0, "old_nonzero_gradient_positions": distal}
    taps = model.taps
    if not ((taps < INDEX[:, None]) | (taps == GRID)).all():
        raise ValueError("A public coordinate tap reads a target or future")
    save_json(run/"causality.json", detail)
    event("real_history.causality_complete", targets=24)


def fit(run, seed):
    protocol = read_json(run/"protocol.json")
    if protocol["source_code"] != digest_file(Path(__file__)):
        raise ValueError("The frozen study source changed after preparation")
    if not all(section["score_identical_under_future_flip"] for section in read_json(run/"causality.json").values()):
        raise ValueError("The causal contract must pass before fitting")
    image = np.load(frozen(run,"fit-bytes.npy"), mmap_mode="r", allow_pickle=False)
    schedule = read_pack(frozen(run, f"train-{seed}.npz"))
    target = image[schedule["rows"], schedule["cuts"]]
    model = new_model(seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
    destination = run/f"fit-{seed}"
    destination.mkdir()
    torch.save(model.state_dict(), destination/"checkpoint-0.pt")
    event("real_history.fit_started", seed=seed, parameters=sum(x.numel() for x in model.parameters()))
    started = time.perf_counter()
    active = 0
    cumulative = 0
    for step in range(1, CHECKPOINTS[-1]+1):
        batch = slice((step-1)*BATCH, step*BATCH)
        cuts = torch.from_numpy(schedule["cuts"][batch])
        data = images_batch(image, schedule["rows"][batch])
        ids = masked_input(data, cuts, torch.from_numpy(schedule["mode"][batch]))
        labels = torch.from_numpy(target[batch].astype(np.int64))
        optimizer.zero_grad(set_to_none=True)
        loss = F.nll_loss(model(ids, cuts),labels)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Nonfinite training loss at step {step}")
        loss.backward()
        optimizer.step()
        active += int((ids!=MASK).sum())
        cumulative += float(loss.detach())
        if step in CHECKPOINTS:
            torch.save(model.state_dict(), destination/f"checkpoint-{step}.pt")
        if step%250 == 0:
            event("real_history.fit_chunk", seed=seed, step=step, seconds=time.perf_counter()-started,
                  padded=250*BATCH*GRID, visible=active, nll=cumulative/250)
            started, active, cumulative = time.perf_counter(), 0, 0.
    event("real_history.fit_complete", seed=seed)


@torch.inference_mode()
def score(run, seed, step):
    event("real_history.score_started", seed=seed, step=step)
    path = run/f"scores-{seed}-{step}.npz"
    if path.exists():
        raise FileExistsError(path)
    model = new_model(seed).eval()
    model.load_state_dict(torch.load(run/f"fit-{seed}/checkpoint-{step}.pt", weights_only=True))
    images = np.load(frozen(run, "dev-bytes.npy"), mmap_mode="r", allow_pickle=False)
    schedule = read_pack(frozen(run, "dev-schedule.npz"))
    rows, cuts, labels = (schedule[key] for key in ("rows", "cuts", "labels"))
    if not np.array_equal(images[rows, cuts], labels):
        raise ValueError("A frozen target no longer matches its original image")
    detail = {"visible_"+method: [] for method in CONDITIONS}
    detail.update({"loss_"+method: [] for method in CONDITIONS})
    seconds = Counter()
    for i in range(0, len(labels), BATCH):
        batch = slice(i,i+BATCH)
        pixels = images_batch(images, rows[batch])
        target = torch.from_numpy(labels[batch].astype(np.int64))
        cut = torch.from_numpy(cuts[batch])
        donor = images_batch(images, schedule["donor"][rows[batch]])
        for condition in CONDITIONS:
            begin = time.perf_counter()
            treated = intervention(pixels, cut, condition, donor)
            ids = masked_input(treated, cut, condition)
            if condition == "full":
                original = model(ids, cut)
                logits = original
            elif condition == "future":
                logits = model(ids, cut)
                if not torch.equal(logits, original):
                    raise ValueError("Flipped targets/future bytes changed true scores")
            else:
                logits = model(ids, cut)
            loss = F.nll_loss(logits, target, reduction="none").numpy()
            detail["loss_"+condition].append(loss)
            detail["visible_"+condition].append((ids!=MASK).sum(1).numpy())
            seconds[condition] += time.perf_counter()-begin
    np.savez_compressed(path, rows=rows, cuts=cuts, labels=labels, **{k: np.concatenate(v) for k,v in detail.items()})
    event("real_history.score_complete", seed=seed, step=step, targets=len(labels),
          tensor_positions=len(labels)*GRID, seconds=dict(seconds), sha256=digest_file(path))


def report(run, seed, step):
    score = read_pack(run/f"scores-{seed}-{step}.npz")
    frozen_schedule = read_pack(frozen(run, "dev-schedule.npz"))
    for key in ("rows", "cuts", "labels"):
        np.testing.assert_array_equal(score[key], frozen_schedule[key])
    ids = read_json(frozen(run, "dev-identities.json"))
    classes = np.array([item["label"] for item in ids])
    length = len(score["rows"])
    base = score["loss_full"].astype(np.float64).reshape(len(ids),24)
    result = {"targets": length, "images": len(ids), "tensor_positions": length*GRID, "conditions": {}}
    for cond in CONDITIONS:
        nll = score["loss_"+cond].astype(np.float64).reshape(base.shape)
        if not np.isfinite(nll).all():
            raise ValueError("A paired model loss is nonfinite")
        delta = nll-base
        intervals = paired_intervals(delta.mean(1), classes)
        intervals["one_sided_lower_95"] = -paired_intervals(-delta.mean(1),classes)["one_sided_upper_95"]
        result["conditions"][cond] = {"nll": float(nll.mean()), "delta": intervals,
                                       "visible": int(score["visible_"+cond].sum())}
    future = result["conditions"]["future"]["delta"]
    if future["one_sided_upper_95"]!=0 or future["one_sided_lower_95"]!=0:
        raise ValueError("Future alteration must be exactly inert")
    result["passed"] = all(result["conditions"][name]["delta"]["one_sided_lower_95"]>.01
                           for name in ("tail","recent96"))
    save_json(run/f"report-{seed}-{step}.json",result)
    event("real_history.reported", seed=seed, step=step, nll=result["conditions"]["full"]["nll"],
          main_deltas={k: result["conditions"][k]["delta"]["mean_image_delta"] for k in ("tail","recent96")},
          passed=result["passed"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare","self-check","fit","score","report"))
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--seed", type=int, choices=SEEDS, default=SEEDS[0])
    parser.add_argument("--step", type=int, choices=CHECKPOINTS, default=CHECKPOINTS[-1])
    args = parser.parse_args()
    configure_cpu()
    if args.action == "prepare":
        prepare(args.run)
    elif args.action == "self-check":
        self_check(args.run)
    elif args.action == "fit":
        fit(args.run, args.seed)
    elif args.action == "score":
        score(args.run, args.seed, args.step)
    else:
        report(args.run, args.seed, args.step)


if __name__ == "__main__":
    main()
