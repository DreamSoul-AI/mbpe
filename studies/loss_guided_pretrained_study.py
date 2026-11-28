"""Prepare and score a small, single-rule raw-RGB BPE pilot."""
import argparse
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
from time import perf_counter

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "RAYON_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np

from loss_guided_rules import merge, pair_counts

BASE = [bytes([value]) for value in range(256)]
BOS = 257
SHAPE = (32, 32, 3)


def encode(raw, pair):
    return list(raw) if pair is None else merge(raw, pair, 256)


def read_split(path, seen):
    with np.load(path, allow_pickle=False) as archive:
        images = archive["images"]
    if images.dtype != np.uint8 or images.ndim != 4 or images.shape[1:] != (3, 32, 32):
        raise ValueError(f"Expected uint8 [N,3,32,32] images in {path}")
    if not 1 <= len(images) <= 64:
        raise ValueError("Use 1 to 64 frozen images per split")
    rows = []
    for image in images:
        raw = image.transpose(1, 2, 0).tobytes()
        identity = sha256(raw).hexdigest()
        if identity in seen:
            raise ValueError(f"Repeated raw image: {identity}")
        seen.add(identity)
        rows.append((identity, raw))
    return rows


def prepare(paths, candidate_pairs=None):
    seen = set()
    splits = {name: read_split(path, seen) for name, path in paths.items()}
    return splits, prepare_rows(splits, candidate_pairs)


def prepare_rows(splits, candidate_pairs=None):
    fit = [raw for _, raw in splits["fit"]]
    counts = Counter(pair for raw in fit for pair in zip(raw, raw[1:]))
    if candidate_pairs is None:
        pairs = sorted(counts, key=lambda pair: (-counts[pair], pair))[:4]
    else:
        pairs = [tuple(pair) for pair in candidate_pairs]
        if len(set(pairs)) != len(pairs) or any(pair not in counts for pair in pairs):
            raise ValueError("Candidate pairs must be distinct and observed in fit")
    realized = pair_counts(fit, 256)
    receipt = {
        "protocol": {"shape": SHAPE, "order": "HWC raster RGB", "activation_bytes_per_position": 384,
                     "base_ids": "0 through 255 are the corresponding byte",
                     "model_only_bos_id": BOS},
        "splits": {name: [{"sha256": identity, "index": index} for index, (identity, _) in enumerate(rows)]
                   for name, rows in splits.items()},
        "candidates": [],
    }
    for pair in [None, *pairs]:
        words = BASE if pair is None else [*BASE, bytes(pair)]
        entry = {"pair": pair, "word_256_expands_to": pair,
                 "fit_overlap_frequency": 0 if pair is None else counts[pair],
                 "fit_actual_merges": 0 if pair is None else int(realized[pair]), "images": {}}
        for name, rows in splits.items():
            entry["images"][name] = []
            for identity, raw in rows:
                ids = encode(raw, pair)
                decoded = b"".join(words[token] for token in ids)
                if decoded != raw or sha256(decoded).hexdigest() != identity:
                    raise ValueError("Decoded RGB differs")
                entry["images"][name].append({
                    "sha256": identity, "ids": ids, "positions": len(ids),
                    "activation_bytes": 384 * len(ids),
                })
        receipt["candidates"].append(entry)
    return receipt


def model_inputs(raw, target_index, pair):
    ids = encode(raw[:target_index], pair)
    endpoints = np.cumsum([2 if token == 256 else 1 for token in ids]).tolist()
    return [BOS, *ids], [0, *endpoints]


def score(splits, receipt, checkpoint, device, targets_per_image, topology="compressed", calibration=None,
          only_split=None, fit_steps=None, fitted=None):
    import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    started = perf_counter()
    from loss_guided_full_prefix import full_prefix_log_probs, prefix_totals
    from loss_guided_sparse_cifar import load
    model, native, forward, byte_embeddings, bos_embedding, provenance = load(checkpoint, device)
    model.eval().requires_grad_(False)
    if byte_embeddings.ndim != 2 or byte_embeddings.shape[0] != 256:
        raise ValueError("Adapter must supply 256 byte embeddings")
    if bos_embedding.shape != byte_embeddings.shape[1:]:
        raise ValueError("Adapter BOS embedding width differs")
    receipt["model"] = provenance
    receipt["attention_topology"] = topology
    receipt["extra_model_inputs"] = ["one BOS per prefix", "one original endpoint per input position"]
    full = targets_per_image == 3072
    stride = {16: 193, 64: 47, 128: 23, 3072: 1}[targets_per_image]
    indices = [index * stride for index in range(targets_per_image)]
    probes = [0, 1, 94, 95, 96, 97, 1536, 3071] if full else indices
    receipt["sampled_target_indices"] = indices
    receipt["scoring_path"] = "causal boundary reuse and explicit interiors" if full else "explicit prefixes"
    base_table = torch.cat((byte_embeddings, byte_embeddings[:1], bos_embedding[None])).detach()
    vectors = {}
    receipt["adaptation"] = "arithmetic mean of two frozen input embeddings; zero optimization steps"
    if fitted is not None:
        if calibration is not None or fitted["model"] != provenance or fitted["attention_topology"] != topology:
            raise ValueError("Fitted vectors require the same frozen model and topology")
        vectors = {tuple(row["pair"]): torch.as_tensor(row["embedding"], dtype=byte_embeddings.dtype,
                                                       device=byte_embeddings.device)
                   for row in fitted["adapter_vectors"]}
        pairs = {tuple(row["pair"]) for row in receipt["candidates"][1:]}
        if vectors.keys() != pairs or any(value.shape != bos_embedding.shape or not torch.isfinite(value).all()
                                         for value in vectors.values()):
            raise ValueError("Fitted vectors differ from the candidate table")
        receipt["adaptation"] = fitted["adaptation"]
        receipt["adapter_vectors"] = fitted["adapter_vectors"]
    if calibration is not None:
        from loss_guided_fit_embeddings import FIT_LR, FIT_STEPS, fit_embeddings

        rows, indices_by_image = calibration
        bank = [(raw, int(index)) for (_, raw), indices in zip(rows, indices_by_image, strict=True)
                for index in indices]
        steps = FIT_STEPS if fit_steps is None else fit_steps
        vectors, traces = fit_embeddings(forward, base_table, receipt["candidates"][1:],
                                         bank, topology, model_inputs, steps)
        receipt["adaptation"] = {"steps": steps, "learning_rate": FIT_LR, "optimizer": "Adam",
                                 "calibration": [{"sha256": identity, "targets": list(map(int, indices))}
                                                 for (identity, _), indices in zip(rows, indices_by_image, strict=True)]}
        receipt["adapter_traces"] = traces
        receipt["adapter_vectors"] = [{"pair": pair, "embedding": value.tolist()}
                                      for pair, value in vectors.items()]

    def predict(table, raw, index, pair):
        ids, endpoints = model_inputs(raw, index, pair)
        embeddings = table[ids][None]
        coordinates = torch.tensor([endpoints], device=embeddings.device)
        logits = forward(embeddings, coordinates, topology)
        if logits.shape != (1, len(ids), 256):
            raise ValueError("Expected a 256-way output at each actual input position")
        return logits[0, -1].float().log_softmax(-1)

    def measure(name, entries):
        rows = splits[name]
        baseline = []
        native_losses = []
        for _, raw in rows:
            logits = native(raw)
            if logits.shape != (len(raw), 256):
                raise ValueError("Native forward must align a 256-way prediction with every byte")
            native_lp = logits.float().log_softmax(-1)
            targets = torch.tensor(list(raw), device=logits.device)
            all_nll = -native_lp.gather(1, targets[:, None]).squeeze(1)
            native_losses.append(float(all_nll.mean()))
            base = []
            for index in probes:
                actual = predict(base_table, raw, index, None)
                torch.testing.assert_close(actual, native_lp[index], atol=0.02, rtol=0.002)
                altered = raw[:index] + bytes([raw[index] ^ 255]) + raw[index + 1:]
                if model_inputs(altered, index, None) != model_inputs(raw, index, None):
                    raise ValueError("Changing the target changed its prediction input")
                base.append(float(-actual[raw[index]]))
            baseline.append(all_nll.tolist() if full else base)
        receipt.setdefault("native_full_image_nats_per_byte", {})[name] = native_losses
        for entry in entries:
            pair = entry["pair"]
            table = base_table.clone()
            if pair is not None:
                key = tuple(pair)
                table[256] = vectors[key] if key in vectors else byte_embeddings[list(pair)].mean(dim=0)
            losses = []
            affected = 0
            prefix_positions = 0
            for row, (_, raw) in enumerate(rows):
                if full:
                    ids, endpoints = model_inputs(raw, len(raw), pair)
                    positions, changed = prefix_totals(ids, endpoints)
                    prefix_positions += positions
                    affected += changed
                    image_losses = baseline[row].copy()
                    if changed:
                        def predict_prefix(index):
                            return predict(table, raw, index, pair)

                        log_probs = full_prefix_log_probs(forward, table, ids, endpoints, topology, predict_prefix)
                        first_affected = len(raw) - changed
                        checks = {*probes, first_affected - 1, first_affected}
                        for index in sorted(checks):
                            torch.testing.assert_close(log_probs[index], predict_prefix(index), atol=0.02, rtol=0.002)
                        targets = torch.tensor(list(raw), device=table.device)
                        nll = -log_probs.gather(1, targets[:, None]).squeeze(1)
                        image_losses[first_affected:] = nll[first_affected:].tolist()
                    losses.append(image_losses)
                    continue
                image_losses = []
                for column, index in enumerate(indices):
                    ids, endpoints = model_inputs(raw, index, pair)
                    prefix_positions += len(ids)
                    loss = baseline[row][column]
                    if 256 in ids:
                        actual = predict(table, raw, index, pair)
                        altered = raw[:index] + bytes([raw[index] ^ 255]) + raw[index + 1:]
                        if model_inputs(altered, index, pair) != (ids, endpoints):
                            raise ValueError("Changing the target changed its merged prediction input")
                        loss = float(-actual[raw[index]])
                        affected += 1
                    image_losses.append(loss)
                losses.append(image_losses)
            if not np.isfinite(losses).all():
                raise ValueError("Non-finite byte prediction loss")
            entry[name] = {"nats_per_sampled_byte": float(np.mean(losses)), "per_image_target_nll": losses,
                           "affected_targets": affected,
                           "mean_model_prefix_positions_including_bos": prefix_positions / np.size(losses),
                           "mean_positions": float(np.mean([row["positions"] for row in entry["images"][name]]))}
            entry[name]["delta_nats"] = float(np.mean(np.array(losses) - baseline))

    with torch.inference_mode():
        entries = receipt["candidates"]
        first = splits[only_split or "score"][0][1]
        logits = native(first)
        reference = native(first, reference=True)
        torch.testing.assert_close(logits, reference, atol=0.01, rtol=0.002)
        receipt["native_max_dense_reference_logit_error"] = float((logits - reference).abs().max())
        if only_split:
            measure(only_split, entries)
        else:
            measure("score", entries)
            freq = entries[1]
            minimum = 0.85 * (3072 - freq["score"]["mean_positions"])
            eligible = [entry for entry in entries[1:]
                        if 3072 - entry["score"]["mean_positions"] >= minimum
                        and entry["score"]["affected_targets"] > 0]
            selected = min(eligible, key=lambda entry: entry["score"]["delta_nats"], default=None)
            receipt["frequency_choice"] = freq["pair"]
            receipt["loss_choice"] = None if selected is None else selected["pair"]
            measure("test", entries)
    if device == "cuda":
        torch.cuda.synchronize()
        receipt["cuda_peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
        receipt["cuda_peak_reserved_bytes"] = torch.cuda.max_memory_reserved()
    receipt["elapsed_seconds"] = perf_counter() - started


def self_check():
    raw = bytes([7, 7, 7, 3])
    assert model_inputs(raw, 1, (7, 7)) == ([BOS, 7], [0, 1])
    assert model_inputs(raw, 2, (7, 7)) == ([BOS, 256], [0, 2])
    assert model_inputs(raw, 2, (7, 7)) == model_inputs(raw[:2] + b"\xff\xff", 2, (7, 7))
    words = [*BASE, b"\x07\x07"]
    assert b"".join(words[token] for token in encode(raw, (7, 7))) == raw


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("fit", "score", "test", "output"):
        parser.add_argument(f"--{name}", type=Path)
    parser.add_argument("--checkpoint", type=Path, help="Official OpenAI c10-15m-baseline.npz")
    parser.add_argument("--calibration", type=Path, help="Disjoint image NPZ with two target indices per image")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--targets", type=int, choices=(16, 64, 128, 3072), default=16)
    parser.add_argument("--topology", default="compressed", choices=(
        "compressed", "original", "original-local", "original-strided", "original-endpoint", "original-key-count",
        "original-coordinate-pair"))
    parser.add_argument("--development-only", action="store_true", help="Score without opening a test split")
    parser.add_argument("--self-check", action="store_true")
    args = parser.parse_args()
    self_check()
    if args.self_check:
        print("Prefix boundaries, actual merge and decode checks passed")
        return
    if not all((args.fit, args.score, args.output)):
        parser.error("--fit, --score and --output are required")
    if args.development_only == (args.test is not None):
        parser.error("Choose either --development-only or --test")
    if args.calibration and not args.checkpoint:
        parser.error("--calibration requires --checkpoint")
    import psutil

    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS if os.name == "nt" else 19)
    names = ("fit", "score") if args.development_only else ("fit", "score", "test")
    splits, receipt = prepare({name: getattr(args, name) for name in names})
    receipt["input_files"] = {name: str(getattr(args, name).resolve()) for name in splits}
    calibration = None
    if args.calibration:
        rows = read_split(args.calibration, {identity for rows in splits.values() for identity, _ in rows})
        with np.load(args.calibration, allow_pickle=False) as archive:
            targets = archive["targets"]
        if (targets.shape != (len(rows), 2) or targets.dtype.kind not in "iu"
                or np.any(targets < 1) or np.any(targets > 1536) or np.any(targets[:, 0] >= targets[:, 1])):
            raise ValueError("Calibration requires two increasing targets from 1 to 1536 per image")
        calibration = (rows, targets)
        receipt["input_files"]["calibration"] = str(args.calibration.resolve())
    if args.checkpoint:
        score(splits, receipt, args.checkpoint, args.device, args.targets, args.topology, calibration,
              only_split="score" if args.development_only else None)
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(receipt, output, allow_nan=False)


if __name__ == "__main__":
    main()
