"""Compare next-pixel MNIST AR training at equal optimizer update budgets."""

import argparse
import gzip
from hashlib import sha256
import json
import os
from pathlib import Path
import struct
import time

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import numpy as np
import psutil
import tokenizers
from tokenizers import Tokenizer, models, trainers
import torch
from torch import nn
from torch.nn import functional as F

PIXELS = 28 * 28
BUDGETS = (0, 32, 128)
BOS = 256 + max(BUDGETS)
PAD = BOS + 1
WIDTH = 64
HEADS = 4
SEED = 291129
CHECKPOINTS = (0, 50, 100, 250, 500, 750, 1000)


def text_bytes(values):
    return "".join(chr(256 + value) for value in values)


def load_idx(path):
    data = gzip.decompress(path.read_bytes()) if path.suffix == ".gz" else path.read_bytes()
    if len(data) < 16:
        raise ValueError("Truncated image IDX header")
    magic, count, rows, cols = struct.unpack_from(">4I", data)
    if magic != 2051 or (rows, cols) != (28, 28) or len(data) != 16 + count * PIXELS:
        raise ValueError("Expected 28×28 uint8 MNIST image IDX")
    return np.frombuffer(data, dtype=np.uint8, offset=16).reshape(count, PIXELS)


def split_images(images, sizes):
    seen = set()
    ids, hashes = [], []
    requested = sum(sizes.values())
    for index in np.random.default_rng(SEED).permutation(len(images)):
        digest = sha256(images[index]).hexdigest()
        if digest not in seen:
            seen.add(digest)
            ids.append(int(index))
            hashes.append(digest)
        if len(ids) == requested:
            break
    if len(ids) != requested:
        raise ValueError("Not enough distinct MNIST images for the requested splits")
    splits = {}
    offset = 0
    for name, size in sizes.items():
        splits[name] = {"indices": ids[offset:offset + size], "sha256": hashes[offset:offset + size]}
        offset += size
    return splits


def fit_merges(texts):
    alphabet = list(text_bytes(range(256)))
    encoder = Tokenizer(models.BPE())
    encoder.train_from_iterator(texts, trainer=trainers.BpeTrainer(
        vocab_size=BOS, min_frequency=1, initial_alphabet=alphabet, show_progress=False,
    ))
    merges = [tuple(pair) for pair in json.loads(encoder.to_str())["model"]["merges"]]
    if len(merges) < max(BUDGETS):
        raise ValueError("Learning split did not support the largest BPE budget")
    return merges


class PrefixEncoder:
    def __init__(self, merges):
        alphabet = list(text_bytes(range(256)))
        entries = alphabet + [left + right for left, right in merges]
        vocab = {word: index for index, word in enumerate(entries)}
        if len(vocab) != len(entries):
            raise ValueError("Duplicate BPE expansion")
        self.words = [bytes(ord(symbol) - 256 for symbol in word) for word in entries]
        self.word_lengths = np.array([len(word) for word in self.words])
        self.tokenizer = Tokenizer(models.BPE(vocab=vocab, merges=merges))

    def encode(self, texts):
        return [item.ids for item in self.tokenizer.encode_batch(texts, add_special_tokens=False)]

    def verify_images(self, texts, originals):
        lengths = []
        for ids, image in zip(self.encode(texts), originals, strict=True):
            if b"".join(self.words[token] for token in ids) != image.tobytes():
                raise ValueError("Independent BPE expansion differs from the original MNIST image")
            lengths.append(len(ids))
        return lengths

    def batch(self, texts, owners, positions):
        encoded = self.encode([texts[owner][:position] for owner, position in zip(owners, positions, strict=True)])
        lengths = np.array([len(ids) + 1 for ids in encoded])
        ids = np.full((len(lengths), int(lengths.max())), PAD, dtype=np.int64)
        ids[:, 0] = BOS
        ends = np.zeros_like(ids)
        for row, (prefix, length) in enumerate(zip(encoded, lengths, strict=True)):
            ids[row, 1:length] = prefix
            ends[row, 1:length] = self.word_lengths[prefix].cumsum()
        if not np.array_equal(ends[np.arange(len(lengths)), lengths - 1], positions):
            raise ValueError("Encoded context did not end just before the target byte")
        return ids, ends, lengths


class DecoderBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(WIDTH)
        self.qkv = nn.Linear(WIDTH, 3 * WIDTH)
        self.out = nn.Linear(WIDTH, WIDTH)
        self.ff = nn.Sequential(nn.LayerNorm(WIDTH), nn.Linear(WIDTH, 4 * WIDTH),
                                nn.GELU(), nn.Linear(4 * WIDTH, WIDTH))

    def forward(self, x):
        batch, size, width = x.shape
        q, k, v = self.qkv(self.norm(x)).reshape(batch, size, 3, HEADS, width // HEADS).permute(2, 0, 3, 1, 4)
        z = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.out(z.transpose(1, 2).reshape(batch, size, width))
        return x + self.ff(x)


class PixelAR(nn.Module):
    def __init__(self):
        super().__init__()
        self.tokens = nn.Embedding(PAD + 1, WIDTH, padding_idx=PAD)
        self.positions = nn.Embedding(PIXELS + 1, WIDTH)
        self.blocks = nn.Sequential(DecoderBlock(), DecoderBlock())
        self.head = nn.Sequential(nn.LayerNorm(WIDTH), nn.Linear(WIDTH, 256))

    def forward(self, ids, ends, lengths):
        state = self.blocks(self.tokens(ids) + self.positions(ends))
        last = state[torch.arange(len(lengths), device=ids.device), lengths - 1]
        return self.head(last).float()


def logits(model, batch, device):
    tensors = [torch.from_numpy(values).to(device) for values in batch]
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        return model(*tensors)


def target_batches(texts, images, encoder, positions, batch_size):
    targets_per_image = positions.shape[1]
    owners = np.repeat(np.arange(len(images)), targets_per_image)
    positions = positions.ravel()
    # Nearby target coordinates keep evaluation padding small and comparable.
    order = np.argsort(positions, kind="stable")
    for begin in range(0, len(order), batch_size):
        group = order[begin:begin + batch_size]
        selected = owners[group]
        offsets = positions[group]
        yield selected, encoder.batch(texts, selected, offsets), images[selected, offsets].astype(np.int64)


@torch.inference_mode()
def evaluate(model, batches, image_count, device):
    totals = np.zeros(image_count)
    counts = np.zeros(image_count, dtype=np.int64)
    model.eval()
    for owners, batch, targets in batches:
        loss = F.cross_entropy(logits(model, batch, device), torch.from_numpy(targets).to(device), reduction="none")
        np.add.at(totals, owners, loss.cpu().numpy())
        np.add.at(counts, owners, 1)
    return (totals / counts).tolist()


def train(args, budget, encoder, training, development, test, schedule, positions, device):
    torch.manual_seed(SEED)
    model = PixelAR().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
    texts, images = training
    dev_texts, dev_images = development
    test_texts, test_images = test
    points = ({point for point in CHECKPOINTS if point <= args.steps} | {args.steps})
    dev_batches = list(target_batches(dev_texts, dev_images, encoder, positions, args.batch_size))
    curve = []
    effective = padded = 0
    started = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    for step in range(args.steps + 1):
        if step:
            owners, offsets = schedule[:, step - 1]
            batch = encoder.batch(texts, owners, offsets)
            effective += int(batch[2].sum())
            padded += batch[0].size
            targets = torch.from_numpy(images[owners, offsets].astype(np.int64)).to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(logits(model, batch, device), targets)
            loss.backward()
            optimizer.step()
        if step in points:
            dev_by_image = evaluate(model, dev_batches, len(dev_images), device)
            point = {"step": step, "training_targets": step * args.batch_size,
                     "effective_positions": effective, "padded_positions": padded,
                     "dev_nats_per_byte": float(np.mean(dev_by_image)),
                     "dev_by_image": dev_by_image}
            curve.append(point)
            print(f"{budget=} {step=} dev={point['dev_nats_per_byte']:.6f} "
                  f"train_positions={effective}/{padded}", flush=True)
            model.train()
    final_offsets = np.arange(0, PIXELS, 28 if args.smoke else 1)
    test_positions = np.broadcast_to(final_offsets, (len(test_images), len(final_offsets)))
    test_by_image = evaluate(model, target_batches(test_texts, test_images, encoder, test_positions,
                                                  args.batch_size), len(test_images), device)
    result = {"rules": budget, "parameters": sum(p.numel() for p in model.parameters()), "curve": curve,
              "first_observed_step": {str(threshold): next((p["step"] for p in curve
                  if p["dev_nats_per_byte"] <= threshold), None) for threshold in (1.2, 1.0)},
              "final_nats_per_byte": float(np.mean(test_by_image)), "final_by_image": test_by_image,
              "final_targets_per_image": len(final_offsets),
              "full_image_tokens": encoder.verify_images(test_texts, test_images),
              "wall_seconds_including_evaluation": time.perf_counter() - started}
    if device.type == "cuda":
        result["cuda_peak_allocated_bytes"] = torch.cuda.max_memory_allocated(device)
        result["cuda_peak_reserved_bytes"] = torch.cuda.max_memory_reserved(device)
    torch.save(model.state_dict(), args.out / f"weights-{budget}.pt")
    save_json(args.out / f"final-token-ids-{budget}.json", encoder.encode(test_texts))
    return result


def self_check():
    torch.manual_seed(SEED)
    zero = text_bytes([0])
    encoder = PrefixEncoder([(zero, zero)])
    images = np.array([[0, 0, 5, 6], [0, 0, 8, 9], [0, 5, 0, 0]], dtype=np.uint8)
    texts = [text_bytes(image.tobytes()) for image in images]
    assert encoder.verify_images(texts, images) == [3, 3, 3]
    batch = encoder.batch(texts, [0, 1, 2], [2, 2, 3])
    assert batch[0].tolist() == [[BOS, 256, PAD, PAD], [BOS, 256, PAD, PAD], [BOS, 0, 5, 0]]
    assert encoder.batch(texts, [0], [1])[0].tolist() == [[BOS, 0]]
    assert encoder.batch(texts, [0], [0])[0].tolist() == [[BOS]]
    model = PixelAR().eval()
    with torch.inference_mode():
        device = torch.device("cpu")
        actual = logits(model, batch, device)
        torch.testing.assert_close(actual[0], actual[1])
        single = encoder.batch(texts, [0], [2])
        torch.testing.assert_close(actual[0], logits(model, single, device)[0])
        future = (batch[0].copy(), batch[1].copy(), batch[2])
        future[0][0, 2:] = [5, 6]
        future[1][0, 2:] = [3, 4]
        torch.testing.assert_close(actual[0], logits(model, future, device)[0])
    print("MNIST AR self-check passed", flush=True)


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--idx", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--threads", type=int, choices=range(1, 9), default=1)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--self-check", action="store_true")
    args = parser.parse_args()
    process = psutil.Process()
    process.nice(psutil.IDLE_PRIORITY_CLASS if os.name == "nt" else 19)
    affinity = process.cpu_affinity()[:args.threads]
    process.cpu_affinity(affinity)
    torch.set_num_threads(len(affinity))
    torch.set_num_interop_threads(1)
    self_check()
    if args.self_check:
        return
    if args.idx is None or args.out is None or args.steps < 1 or args.batch_size < 1:
        parser.error("training requires --idx, --out, and positive steps and batch size")
    device = torch.device("cuda:0" if args.device == "cuda" else "cpu")
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA device is unavailable")
        free, total = torch.cuda.mem_get_info(device)
        if free < 4 * 1024**3:
            raise RuntimeError(f"GPU has only {free / 1024**3:.2f} GiB free, training not started")
        torch.set_float32_matmul_precision("high")
    else:
        free = total = None
    images = load_idx(args.idx)
    sizes = {"vocab": 512, "train": 512 if args.smoke else 8192,
             "dev": 8 if args.smoke else 192, "final": 2 if args.smoke else 32}
    splits = split_images(images, sizes)
    datasets = {}
    for name, split in splits.items():
        subset = images[split["indices"]]
        datasets[name] = ([text_bytes(image.tobytes()) for image in subset], subset)
    merges = fit_merges(datasets["vocab"][0])
    rng = np.random.default_rng(SEED + 1)
    shape = (args.steps, args.batch_size)
    schedule = np.stack([rng.integers(sizes["train"], size=shape), rng.integers(PIXELS, size=shape)])
    dev_positions = np.arange(0, PIXELS, 28) + rng.integers(28, size=(sizes["dev"], PIXELS // 28))
    args.out.mkdir(parents=True, exist_ok=False)
    np.savez(args.out / "target_schedule.npz", train=schedule, dev=dev_positions)
    idx_hash = sha256(args.idx.read_bytes()).hexdigest()
    save_json(args.out / "protocol.json", {"seed": SEED, "idx": str(args.idx.resolve()), "idx_sha256": idx_hash,
        "splits": splits, "steps": args.steps, "batch_size": args.batch_size, "budgets": BUDGETS,
        "shape": [28, 28], "scan": "row", "bos_id": BOS, "pad_id": PAD, "worker_count": 0,
        "cpu_affinity": affinity, "cpu_threads": torch.get_num_threads(),
        "device": str(device), "gpu": torch.cuda.get_device_name(device) if free else None,
        "gpu_free_bytes_at_entry": free, "gpu_total_bytes": total, "torch": torch.__version__,
        "numpy": np.__version__, "tokenizers": tokenizers.__version__, "smoke": args.smoke,
        "script_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
        "merges": [[bytes(ord(c) - 256 for c in word).hex() for word in pair] for pair in merges]})
    for budget in BUDGETS:
        encoder = PrefixEncoder(merges[:budget])
        for texts, originals in datasets.values():
            encoder.verify_images(texts, originals)
        save_json(args.out / f"vocab-{budget}.json", [word.hex() for word in encoder.words])
        result = train(args, budget, encoder, datasets["train"], datasets["dev"], datasets["final"],
                       schedule, dev_positions, device)
        save_json(args.out / f"result-{budget}.json", result)
        print(f"{budget=} final={result['final_nats_per_byte']:.6f} "
              f"image_tokens={np.mean(result['full_image_tokens']):.2f}", flush=True)


if __name__ == "__main__":
    main()
