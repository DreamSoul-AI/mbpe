"""Measure CIFAR-10 VQ code positions with and without frequency BPE."""

import argparse
from pathlib import Path
import os
import time

import numpy as np
import psutil
import torch
from sklearn.cluster import MiniBatchKMeans
from threadpoolctl import threadpool_limits
from tokenizers import Tokenizer, models, trainers
from transformers import ViTForImageClassification, ViTImageProcessor

from cifar10_rgb_bpe_pilot import load_images
from rgb_capacity_study import digest_file, log, read_json, resource_receipt, save_json


CODEBOOK_SIZE = 512
ALPHABET_START = 0xE000
RULE_BUDGETS = (64, 256, 1024)
BATCH_SIZE = 8
WEIGHT_SHA = "e1a51b0c81ff812e079d2189352747947879fee56429e4480064a6695cb34b2c"


@torch.inference_mode()
def encode(encoder, processor, images, resize):
    batches = []
    expected = 196 if resize else 4
    for start in range(0, len(images), BATCH_SIZE):
        batch = images[start:start + BATCH_SIZE]
        inputs = processor(list(batch), do_resize=resize, input_data_format="channels_first", return_tensors="pt")
        hidden = encoder(inputs.pixel_values, interpolate_pos_encoding=not resize).last_hidden_state[:, 1:, :]
        if hidden.shape != (len(batch), expected, 192) or not torch.isfinite(hidden).all():
            raise ValueError(f"Unexpected ViT patch hidden states at image {start}: {hidden.shape}")
        batches.append(hidden.numpy())
    return np.concatenate(batches)


def quantize(encoder, processor, fit, holdout, resize):
    fit_hidden = encode(encoder, processor, fit, resize)
    flat = fit_hidden.reshape(-1, fit_hidden.shape[-1])
    # Bound fitting work without using any features from the held-out images.
    rng = np.random.default_rng(291140)
    indices = rng.choice(len(flat), min(len(flat), 12000), replace=False)
    quantizer = MiniBatchKMeans(n_clusters=CODEBOOK_SIZE, batch_size=512, n_init=1, random_state=291140)
    quantizer.fit(flat[indices])
    fit_ids = quantizer.predict(flat).reshape(fit_hidden.shape[:2])
    del flat, fit_hidden
    hidden = encode(encoder, processor, holdout, resize)
    holdout_ids = quantizer.predict(hidden.reshape(-1, hidden.shape[-1])).reshape(hidden.shape[:2])
    return quantizer.cluster_centers_, fit_ids, holdout_ids


def positions(lengths):
    # One shared BOS per image. Shape and grid order are fixed by the run protocol.
    padded = sum(len(batch) * (int(batch.max()) + 1) for batch in
                 (lengths[i:i + BATCH_SIZE] for i in range(0, len(lengths), BATCH_SIZE)))
    return {"content_positions": int(lengths.sum()), "mean_per_image": float(lengths.mean()),
            "effective_positions_with_bos": int(lengths.sum() + len(lengths)),
            "padded_positions_with_bos": padded, "padded_activation_bytes_192_bf16": padded * 384}


def evaluate_bpe(fit_ids, holdout_ids, out):
    alphabet = [chr(ALPHABET_START + i) for i in range(CODEBOOK_SIZE)]
    fit = ["".join(alphabet[i] for i in row) for row in fit_ids]
    holdout = ["".join(alphabet[i] for i in row) for row in holdout_ids]
    base_lengths = np.full(len(holdout), holdout_ids.shape[1], dtype=np.int32)
    base = positions(base_lengths)
    results = []
    for budget in RULE_BUDGETS:
        tokenizer = Tokenizer(models.BPE())
        tokenizer.train_from_iterator(fit, length=len(fit), trainer=trainers.BpeTrainer(
            vocab_size=CODEBOOK_SIZE + budget, min_frequency=2, initial_alphabet=alphabet, show_progress=False))
        rows = [entry.ids for entry in tokenizer.encode_batch(holdout, add_special_tokens=False)]
        vocab = tokenizer.get_vocab()
        if not set(alphabet).issubset(vocab) or sorted(vocab.values()) != list(range(len(vocab))):
            raise ValueError("The BPE vocabulary does not preserve all VQ code IDs")
        expansion = sorted(vocab, key=vocab.__getitem__)
        words_path = out / f"words-{budget}.json"
        save_json(words_path, {"code_id_offset": ALPHABET_START, "words_by_token_id": expansion})
        tokenizer.save(str(out / f"tokenizer-{budget}.json"))
        lengths = np.array([len(row) for row in rows])
        offsets = np.concatenate(([0], lengths.cumsum()))
        token_path = out / f"holdout-bpe-{budget}.npz"
        np.savez_compressed(token_path, offsets=offsets, ids=np.fromiter((i for row in rows for i in row), dtype=np.int32))

        # Decode the persisted artifact using only the published ID-to-code rules.
        words = read_json(words_path)["words_by_token_id"]
        with np.load(token_path, allow_pickle=False) as saved:
            flat, offsets = saved["ids"], saved["offsets"]
        for index, expected in enumerate(holdout_ids):
            decoded = [ord(code) - ALPHABET_START for token in flat[offsets[index]:offsets[index + 1]]
                       for code in words[token]]
            if len(decoded) != len(expected) or not np.array_equal(decoded, expected):
                raise ValueError(f"BPE artifact failed VQ ID round trip on image {index}")
        bpe = positions(lengths)
        result = {"rule_budget": budget, "learned_rules": len(vocab) - CODEBOOK_SIZE, **bpe,
                  "content_reduction": 1 - bpe["content_positions"] / base["content_positions"],
                  "padded_reduction": 1 - bpe["padded_positions_with_bos"] / base["padded_positions_with_bos"],
                  "shorter_images": int((lengths < base_lengths).sum()), "verified_images": len(holdout)}
        results.append(result)
        log("vit_vq.bpe_verified", grid_codes=int(base_lengths[0]), **result)
    return base, results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split-run", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    process = psutil.Process()
    process.nice(psutil.IDLE_PRIORITY_CLASS if os.name == "nt" else 19)
    utilization = psutil.cpu_percent(interval=0.2, percpu=True)
    process.cpu_affinity([min(process.cpu_affinity(), key=utilization.__getitem__)])
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if psutil.virtual_memory().available < 4 * 1024**3:
        raise RuntimeError("The ViT pilot requires at least 4 GiB available CPU memory")
    if digest_file(args.weights / "pytorch_model.bin") != WEIGHT_SHA:
        raise ValueError("The local weights do not match Facebook's published DeiT-Tiny weights")
    fit, fit_meta = load_images(args.split_run, "learn")
    holdout, holdout_meta = load_images(args.split_run, "holdout")
    if len({row["sha256"] for row in fit_meta + holdout_meta}) != len(fit) + len(holdout):
        raise ValueError("Learn and holdout are not unique and disjoint by raw-image hash")
    args.out.mkdir(parents=True, exist_ok=False)
    save_json(args.out / "protocol.json", {"source_split": str(args.split_run),
              "split_sha256": digest_file(args.split_run / "split.json"), "learn": len(fit), "holdout": len(holdout),
              "weight_sha256": WEIGHT_SHA, "weight_path": str(args.weights),
              "config_sha256": digest_file(args.weights / "config.json"),
              "processor_sha256": digest_file(args.weights / "preprocessor_config.json"),
              "codebook_size": CODEBOOK_SIZE, "rule_budgets": RULE_BUDGETS, "batch_size": BATCH_SIZE})
    processor = ViTImageProcessor.from_pretrained(args.weights, local_files_only=True)
    model, loading = ViTForImageClassification.from_pretrained(
        args.weights, local_files_only=True, weights_only=True, output_loading_info=True)
    if any(loading.get(key) for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
        raise ValueError(f"Incomplete pretrained model load: {loading}")
    encoder = model.eval().vit
    log("vit_vq.pretrained_loaded", **resource_receipt())
    with threadpool_limits(limits=1):
        for size in (32, 224):
            started = time.monotonic()
            out = args.out / str(size)
            out.mkdir()
            centers, fit_ids, holdout_ids = quantize(encoder, processor, fit, holdout, resize=size == 224)
            np.savez_compressed(out / "vq.npz", centers=centers, fit_ids=fit_ids, holdout_ids=holdout_ids)
            log("vit_vq.codes_ready", size=size, grid_codes=fit_ids.shape[1], seconds=time.monotonic() - started)
            base, results = evaluate_bpe(fit_ids, holdout_ids, out)
            report = {"pixel_size": size, "grid_codes_per_image": int(fit_ids.shape[1]),
                      "distinct_fit_codes": int(len(np.unique(fit_ids))),
                      "distinct_holdout_codes": int(len(np.unique(holdout_ids))),
                      "no_bpe": base, "bpe": results, "resource": resource_receipt()}
            save_json(out / "result.json", report)


if __name__ == "__main__":
    main()
