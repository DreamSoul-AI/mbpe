"""Compare equal-update AR prediction of frozen ViT/VQ code IDs with and without BPE."""

import argparse
from datetime import datetime, timezone
from pathlib import Path
import json
import os
import time

import numpy as np
import psutil
import torch
from torch import nn
from torch.nn import functional as F
from tokenizers import Tokenizer

from cifar10_ar_nll_eval import paired_intervals
from rgb_capacity_study import digest_file, read_json, resource_receipt, save_json


CLASSES, BOS, PAD, WIDTH = 512, 1536, 1537, 192
GRID, BATCH, ALPHABET = 196, 8, 0xE000
CHECKPOINTS = (0, 750, 1500, 2250, 3000)
SEEDS = (291141, 291142)
ARMS = ("plain", "bpe")
VQ_SHA = "93f596030235b2a135d51dac4f3fec595ea35c0e20115533e4d9fc97700324ae"
TOKENIZER_SHA = "a86c26104949cb03ecc97572e07b616c5158e7c57f3a377e19cfb0ce2558f374"
SOURCE_PROTOCOL_SHA = "e9eb97eec19dabdcedd5e192ba68320b2b411c051c8e065115056eefb31bfbd1"


def event(kind, **details):
    print(json.dumps({"event": kind, "time_utc": datetime.now(timezone.utc).isoformat(), **details}), flush=True)


def verify(path, expected):
    if digest_file(path) != expected:
        raise ValueError(f"Frozen file changed: {path}")
    return path


class CodeGru(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(PAD + 1, WIDTH, padding_idx=PAD)
        self.gru = nn.GRU(WIDTH, WIDTH, batch_first=True)
        self.head = nn.Linear(WIDTH, CLASSES)
        phase = torch.arange(GRID + 1)[:, None] * (10000 ** (-torch.arange(0, WIDTH, 2) / WIDTH))
        pos = torch.stack((phase.sin(), phase.cos()), dim=-1).flatten(1)
        self.register_buffer("positions", pos, persistent=False)

    def forward(self, ids, ends, lengths):
        hidden, _ = self.gru(self.embedding(ids) + self.positions[ends])
        return self.head(hidden[torch.arange(len(ids)), lengths - 1])


def make_schedule(fit, dev, classes):
    rng = np.random.default_rng(291143)
    strata = np.array_split(np.arange(GRID), 8)
    schedule = {"classes": classes}
    for panel, codes in (("fit", fit), ("dev", dev)):
        # Sample independently by image, with 3 unique cuts per depth stratum.
        grid = np.stack([np.argsort(rng.random((len(codes), len(band))), axis=1)[:, :3] + band[0]
                         for band in strata], axis=1)
        base_rows = np.repeat(np.arange(len(codes)), len(strata))
        groups = {"fit": range(3)} if panel == "fit" else {"dev": range(1), "extra": (1, 2)}
        for name, layers in groups.items():
            draws = []
            for layer in layers:
                cuts = grid[:, :, layer].ravel()
                draws.append(np.column_stack((base_rows, cuts))[rng.permutation(len(cuts))])
            ordered = np.concatenate(draws)
            rows, cuts = ordered.T
            schedule.update({f"{name}_rows": rows, f"{name}_cuts": cuts, f"{name}_labels": codes[rows, cuts]})
    return schedule


def vocabulary(tokenizer):
    vocab = tokenizer.get_vocab()
    if len(vocab) != BOS or sorted(vocab.values()) != list(range(BOS)):
        raise ValueError("Expected 512 base codes and 1,024 frozen merges")
    words = [[i] for i in range(CLASSES)]
    remap = np.full(BOS, -1, dtype=np.int32)
    for word, index in sorted(vocab.items(), key=lambda entry: entry[1]):
        decoded = [ord(symbol) - ALPHABET for symbol in word]
        if not decoded or min(decoded) < 0 or max(decoded) >= CLASSES:
            raise ValueError("Vocabulary contains something other than VQ code symbols")
        if len(decoded) == 1:
            remap[index] = decoded[0]
        else:
            remap[index] = len(words)
            words.append(decoded)
    if len(words) != BOS or len(set(remap.tolist())) != BOS:
        raise ValueError("BPE model-ID remapping is not bijective")
    return words, remap


def pack(sequences, words, tokenizer=None, remap=None):
    if tokenizer is None:
        tokens = sequences
    else:
        texts = ["".join(chr(ALPHABET + int(code)) for code in row) for row in sequences]
        tokens = [remap[out.ids] for out in tokenizer.encode_batch(texts, add_special_tokens=False)]
    lengths = np.fromiter((len(row) + 1 for row in tokens), dtype=np.int16)
    ids = np.full((len(tokens), int(lengths.max())), PAD, dtype=np.int16)
    ends = np.zeros_like(ids)
    ids[:, 0] = BOS
    for index, (row, observed) in enumerate(zip(tokens, sequences, strict=True)):
        start, stop = 1, lengths[index]
        ids[index, start:stop] = row
        ends[index, start:stop] = np.cumsum([len(words[token]) for token in row], dtype=np.int16)
        if [c for token in row for c in words[token]] != list(observed):
            raise ValueError(f"Invalid reconstruction of observed prefix {index}")
    return ids, ends, lengths


def freeze(source, run):
    started = time.perf_counter()
    event("vq_ar.freeze_started")
    previous = read_json(verify(source / "protocol.json", SOURCE_PROTOCOL_SHA))
    split_file = verify(Path(previous["source_split"]) / "split.json", previous["split_sha256"])
    identities = read_json(split_file)["splits"]
    samples = {name: identities[key]["samples"] for name, key in (("fit", "learn"), ("dev", "holdout"))}
    if len({row["sha256"] for group in samples.values() for row in group}) != 2000:
        raise ValueError("Fitting and development identities overlap")
    with np.load(verify(source / "224" / "vq.npz", VQ_SHA), allow_pickle=False) as artifact:
        fit, dev = artifact["fit_ids"], artifact["holdout_ids"]
    for codes in (fit, dev):
        if codes.shape != (1000, GRID) or codes.min() < 0 or codes.max() >= CLASSES:
            raise ValueError("Wrong VQ code grid")
    tokenizer = Tokenizer.from_file(str(verify(source / "224" / "tokenizer-1024.json", TOKENIZER_SHA)))
    words, remap = vocabulary(tokenizer)
    schedule = make_schedule(fit, dev, np.array([row["label"] for row in samples["dev"]]))
    run.mkdir(parents=True, exist_ok=False)
    np.savez(run / "schedule.npz", **schedule)
    save_json(run / "model-vocabulary.json", {"words": words, "bos": BOS, "pad": PAD})
    prep = {}
    for arm in ARMS:
        start = time.perf_counter()
        args = (tokenizer, remap) if arm == "bpe" else ()
        packed = {}
        for panel, codes in (("fit", fit), ("dev", dev), ("extra", dev)):
            rows, cuts = schedule[f"{panel}_rows"], schedule[f"{panel}_cuts"]
            inputs = pack([codes[row, :cut] for row, cut in zip(rows, cuts, strict=True)], words, *args)
            packed.update({f"{panel}_{key}": value for key, value in zip(("ids", "ends", "lengths"), inputs, strict=True)})
        # Changing every unseen symbol keeps the packed prefix exactly identical.
        for cut in (0, 1, 13, 14, 15, 27, 28, 98, 195):
            old = dev[cut].copy()
            changed = old.copy()
            changed[cut:] = (changed[cut:] + 1) % CLASSES
            if old[cut] == changed[cut] or any(not np.array_equal(a, b) for a, b in zip(
                pack([old[:cut]], words, *args), pack([changed[:cut]], words, *args), strict=True)):
                raise ValueError("A change in an unobserved code changed the packed prefix")
        np.savez_compressed(run / f"{arm}-batches.npz", **packed)
        prep[arm] = time.perf_counter() - start
    for seed in SEEDS:
        torch.manual_seed(seed)
        torch.save(CodeGru().state_dict(), run / f"initial-{seed}.pt")
    saved = ["schedule.npz", "plain-batches.npz", "bpe-batches.npz", "model-vocabulary.json",
             *(f"initial-{seed}.pt" for seed in SEEDS)]
    save_json(run / "protocol.json", {"source": str(source), "vq_sha256": VQ_SHA, "tokenizer_sha256": TOKENIZER_SHA,
              "identity_split_sha256": previous["split_sha256"], "resources": resource_receipt(),
              "train_updates": CHECKPOINTS[-1], "batch_size": BATCH, "cut_seed": 291143,
              "prep_seconds": prep, "causal_boundary_cases_per_arm": 9,
              "sha256": {name: digest_file(run / name) for name in saved}})
    event("vq_ar.frozen", seconds=time.perf_counter()-started, prep_seconds=prep)


def load_panel(run, protocol, arm, panel):
    name = f"{arm}-batches.npz"
    with np.load(verify(run / name, protocol["sha256"][name]), allow_pickle=False) as archive:
        ids, ends, lengths = [torch.from_numpy(archive[f"{panel}_{key}"].astype(np.int64)) for key in ("ids", "ends", "lengths")]
    with np.load(verify(run / "schedule.npz", protocol["sha256"]["schedule.npz"]), allow_pickle=False) as schedule:
        meta = {key: schedule[f"{panel}_{key}"] for key in ("rows", "cuts", "labels")}
    label = torch.from_numpy(meta["labels"].astype(np.int64))
    if len(ids) % BATCH or not torch.equal(ends[torch.arange(len(ids)), lengths - 1], torch.as_tensor(meta["cuts"])):
        raise ValueError("Batch shape or final observed endpoint changed")
    batches = []
    for start in range(0, len(ids), BATCH):
        end = start + BATCH
        width = int(lengths[start:end].max())
        batches.append((ids[start:end, :width].contiguous(), ends[start:end, :width].contiguous(),
                        lengths[start:end], label[start:end]))
    return batches, meta


@torch.inference_mode()
def score(model, batches, meta, path):
    started = time.perf_counter()
    model.eval()
    collected = [model(ids, ends, lengths).numpy() for ids, ends, lengths, _ in batches]
    logits = np.concatenate(collected)
    if not np.isfinite(logits).all():
        raise ValueError("Non-finite AR predictions")
    shapes = np.array([ids.shape for ids, _, _, _ in batches])
    np.savez(path, logits=logits, batch_shapes=shapes, **meta)
    event("vq_ar.scored", panel=path.name, model=path.parent.name, targets=len(logits),
          padded=int(np.prod(shapes, axis=1).sum()), seconds=time.perf_counter()-started)


def fit_model(run, seed, arm):
    started = time.perf_counter()
    protocol = read_json(run / "protocol.json")
    name = f"initial-{seed}.pt"
    model = CodeGru()
    model.load_state_dict(torch.load(verify(run / name, protocol["sha256"][name]), map_location="cpu", weights_only=True))
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    train, _ = load_panel(run, protocol, arm, "fit")
    if len(train) != CHECKPOINTS[-1] or optimizer.state:
        raise ValueError("Wrong number of updates or nonempty initial optimizer state")
    batches, meta = load_panel(run, protocol, arm, "dev")
    out = run / f"{seed}-{arm}"
    out.mkdir()
    event("vq_ar.fit_started", arm=arm, seed=seed, cpu=psutil.Process().cpu_affinity())
    prior = 0
    records = []
    for step in CHECKPOINTS:
        model.train()
        now = time.perf_counter()
        batch_losses, actual_shapes, effective = [], [], 0
        for ids, ends, lengths, label in train[prior:step]:
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(ids, ends, lengths), label)
            loss.backward()
            optimizer.step()
            batch_losses.append(float(loss.detach()))
            actual_shapes.append(ids.shape)
            effective += int(lengths.sum())
        seconds = time.perf_counter() - now
        if step > 0:
            padded = sum(m * n for m, n in actual_shapes)
            record = {"prior_step": prior, "step": step, "updates": step - prior, "update_seconds": seconds,
                      "updates_per_second": (step-prior)/seconds, "training_nll": float(np.mean(batch_losses)),
                      "effective_positions_with_bos": effective, "padded_positions_with_bos": padded,
                      "padded_activation_bytes_192_bf16": padded*384}
            records.append(record)
            event("vq_ar.update_block", arm=arm, seed=seed, **record)
        torch.save(model.state_dict(), out / f"checkpoint-{step}.pt")
        score(model, batches, meta, out / f"dev-{step}.npz")
        prior = step
    save_json(out / "result.json", {"seed": seed, "arm": arm, "parameters": sum(p.numel() for p in model.parameters()),
              "initial_sha256": protocol["sha256"][name], "updates": records, "resources": resource_receipt(),
              "seconds": time.perf_counter() - started})
    event("vq_ar.fit_complete", arm=arm, seed=seed, seconds=time.perf_counter()-started)


def supplemental(run, seed, arm):
    protocol = read_json(run / "protocol.json")
    out = run / f"{seed}-{arm}"
    model = CodeGru()
    model.load_state_dict(torch.load(out / "checkpoint-3000.pt", map_location="cpu", weights_only=True))
    batches, meta = load_panel(run, protocol, arm, "extra")
    score(model, batches, meta, out / "extra-3000.npz")


def nll(logits, labels):
    values = logits.astype(np.float64)
    maximum = values.max(axis=1)
    return maximum + np.log(np.exp(values - maximum[:, None]).sum(axis=1)) - values[np.arange(len(labels)), labels]


def summarize(run, seed, panel, step, schedule, fit_labels):
    artifacts = [run / f"{seed}-{arm}" / f"{panel}-{step}.npz" for arm in ARMS]
    aligned = {key: schedule[f"{panel}_{key}"] for key in ("rows", "cuts", "labels")}
    by_arm = {}
    for arm, artifact in zip(ARMS, artifacts, strict=True):
        with np.load(artifact, allow_pickle=False) as s:
            if any(not np.array_equal(s[key], val) for key, val in aligned.items()):
                raise ValueError(f"Original target differs: {artifact}")
            by_arm[arm] = (nll(s["logits"], s["labels"]), int(np.prod(s["batch_shapes"], axis=1).sum()))
    a, a_pos = by_arm["plain"]
    b, b_pos = by_arm["bpe"]
    rows, cuts, labels = (aligned[key] for key in ("rows", "cuts", "labels"))
    classes = schedule["classes"]
    delta = b-a
    mean_delta = np.bincount(rows, weights=delta, minlength=len(classes))/np.bincount(rows, minlength=len(classes))
    interval = paired_intervals(mean_delta, classes)
    prior = np.bincount(fit_labels[:step*BATCH], minlength=CLASSES) + 1
    marginal = -np.log(prior[labels]/prior.sum())
    fit_prior = np.bincount(fit_labels, minlength=CLASSES) + 1
    strata = {name: {"targets": int(mask.sum()), "plain_nll": float(a[mask].mean()),
                     "bpe_nll": float(b[mask].mean()), "delta": float(delta[mask].mean())}
              for name, mask in (("cut_below_28", cuts < 28), ("cut_at_least_28", cuts >= 28),
                                 ("first_patch_column", cuts % 14 == 0), ("other_patch_columns", cuts % 14 != 0))}
    ratio = b_pos/a_pos
    return {"step": step, "targets": len(rows), "images": len(classes), "plain_nll": float(a.mean()),
            "bpe_nll": float(b.mean()), "uniform_nll": float(np.log(CLASSES)), "seen_fit_marginal_nll": float(marginal.mean()),
            "full_fit_marginal_nll": float(-np.log(fit_prior[labels]/fit_prior.sum()).mean()),
            "paired_bpe_minus_plain": interval, "plain_padded": a_pos, "bpe_padded": b_pos, "padded_ratio": ratio,
            "joint_gate": interval["one_sided_upper_95"] <= .01 and ratio <= .8, "strata": strata}


def report(run, seed):
    with np.load(run / "schedule.npz", allow_pickle=False) as f:
        schedule = dict(f)
    fit_labels = schedule["fit_labels"]
    dev = [summarize(run, seed, "dev", step, schedule, fit_labels) for step in CHECKPOINTS]
    extra = None
    if all((run / f"{seed}-{arm}" / "extra-3000.npz").is_file() for arm in ARMS):
        extra = summarize(run, seed, "extra", 3000, schedule, fit_labels)
    training = {arm: read_json(run / f"{seed}-{arm}" / "result.json") for arm in ARMS}
    save_json(run / f"report-{seed}.json", {"seed": seed, "dev": dev, "extra": extra, "training": training})
    event("vq_ar.report_complete", seed=seed, final=dev[-1], extra=extra is not None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "fit", "supplemental", "report"))
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--arm", choices=ARMS)
    parser.add_argument("--seed", type=int, choices=SEEDS, default=SEEDS[0])
    args = parser.parse_args()
    if (args.stage == "freeze" and args.source is None) or (args.stage in {"fit", "supplemental"} and args.arm is None):
        parser.error("freeze requires --source, fit and supplemental require --arm")
    process = psutil.Process()
    process.nice(psutil.IDLE_PRIORITY_CLASS if os.name == "nt" else 19)
    utilization = psutil.cpu_percent(interval=.2, percpu=True)
    allowed = [cpu for cpu in process.cpu_affinity() if cpu < 4] or process.cpu_affinity()
    process.cpu_affinity([min(allowed, key=utilization.__getitem__)])
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if psutil.virtual_memory().available < 4*1024**3:
        raise RuntimeError("Need at least 4 GiB available memory")
    if args.stage == "freeze":
        freeze(args.source, args.run)
    elif args.stage == "fit":
        fit_model(args.run, args.seed, args.arm)
    elif args.stage == "supplemental":
        supplemental(args.run, args.seed, args.arm)
    else:
        report(args.run, args.seed)


if __name__ == "__main__":
    main()
