"""Check paired next-original-byte CIFAR-10 inputs on CPU without a model."""

import cifar10_bpe_usage_study as usage

import argparse
from dataclasses import dataclass, replace
from itertools import chain
import os
from pathlib import Path
import threading

import numpy as np
import psutil
import torch

from rgb_capacity_study import digest_file, read_json, resource_receipt, save_json


PILOT = usage.pilot
PIXELS = PILOT.RAW_POSITIONS
CHANNEL = PILOT.CHANNEL_SIZE
LAYOUT = usage.LAYOUT
BUDGET = 200000
BOS = 256 + BUDGET
PAD = BOS + 1
ARMS = ("raw", "transformed", "bpe")
BORDER_CUTS = (0, 1, 31, 32, 33, 1023, 1024, 1025, 1055, 1056, 2047, 2048, 2049, 2079, 2080, 3071)


def raw_order(image):
    return image[[1, 0, 2]].transpose(0, 2, 1).ravel()


def from_raw_order(values):
    return values.reshape(PILOT.SHAPE).transpose(0, 2, 1)[[1, 0, 2]]


def transformed_prefix(observed):
    original = np.zeros(PIXELS, dtype=np.uint8)
    original[:len(observed)] = observed
    return PILOT.scanned(from_raw_order(original), *LAYOUT).ravel()[:len(observed)]


def restore_prefix(data):
    transformed = np.zeros(PIXELS, dtype=np.uint8)
    transformed[:len(data)] = np.frombuffer(data, dtype=np.uint8)
    image = PILOT.restore(transformed.reshape(PILOT.SHAPE), *LAYOUT)
    return raw_order(image)[:len(data)].tobytes()


@dataclass(frozen=True)
class Batch:
    input_ids: torch.Tensor
    endpoints: torch.Tensor
    valid_mask: torch.Tensor
    last_index: torch.Tensor
    labels: torch.Tensor
    image_rows: torch.Tensor
    cuts: torch.Tensor


def select_next_logits(logits, batch):
    """Select one 256-class next-original-byte vector per observed prefix."""
    if tuple(logits.shape) != (*batch.input_ids.shape, 256):
        raise ValueError("Expected [batch, padded input positions, 256] class scores")
    rows = torch.arange(len(batch.labels), device=logits.device)
    return logits[rows, batch.last_index.to(logits.device)]


def as_long(values):
    return torch.from_numpy(np.ascontiguousarray(values, dtype=np.int64))


def tensor_batch(ids, width, labels, rows, cuts):
    last = np.array([len(row) for row in ids], dtype=np.int64)
    shape = (len(last), int(last.max()) + 1)
    tokens = np.full(shape, PAD, dtype=np.int64)
    tokens[:, 0] = BOS
    endpoints = np.zeros(shape, dtype=np.int64)
    for i, row in enumerate(ids):
        tokens[i, 1:last[i] + 1] = row
        endpoints[i, 1:last[i] + 1] = width[np.asarray(row, dtype=np.int64)].cumsum()
    mask = np.arange(shape[1]) <= last[:, None]
    return Batch(as_long(tokens), as_long(endpoints), torch.from_numpy(mask), as_long(last),
                 labels, rows, cuts)


class PrefixPacker:
    """Three representations sharing the same raw target rows and class space."""

    def __init__(self, words):
        if words[:256] != PILOT.ALPHABET or not 256 <= len(words) <= BOS:
            raise ValueError("The vocabulary does not have the common byte alphabet")
        self.words = [bytes(ord(symbol) - 256 for symbol in word) for word in words]
        if any(not word for word in self.words):
            raise ValueError("An expanded word is empty")
        self.width = np.array([len(word) for word in words], dtype=np.int64)
        self.bytes_width = np.ones(256, dtype=np.int64)
        self.parser = usage.minimum_parser(words)

    def parse(self, prefixes):
        blocks = [tuple(bytes(prefix[i:i + CHANNEL]) for i in range(0, len(prefix), CHANNEL))
                  for prefix in prefixes]
        strings = ["".join(PILOT.ALPHABET[c] for c in block) for block in chain.from_iterable(blocks)]
        encoded = iter(self.parser.encode_batch(strings, add_special_tokens=False))
        return [list(chain.from_iterable(next(encoded).ids for _ in row)) for row in blocks]

    def pack_paired(self, originals, rows, cuts):
        """Given raw scan-ordered images and targets, return real CPU batches."""
        rows, cuts = np.asarray(rows), np.asarray(cuts)
        if (rows.ndim != 1 or cuts.shape != rows.shape or len(rows) == 0
                or rows.dtype.kind not in "iu" or cuts.dtype.kind not in "iu"
                or np.any(rows < 0) or np.any(rows >= len(originals))
                or np.any(cuts < 0) or np.any(cuts >= PIXELS)):
            raise ValueError("Invalid paired image row or next-byte cut")
        observed = [originals[row, :cut] for row, cut in zip(rows, cuts, strict=True)]
        transformed = [transformed_prefix(prefix) for prefix in observed]
        labels, image_rows, targets = as_long(originals[rows, cuts]), as_long(rows), as_long(cuts)
        return {name: tensor_batch(ids, widths, labels, image_rows, targets) for name, (ids, widths) in {
            "raw": (observed, self.bytes_width),
            "transformed": (transformed, self.bytes_width),
            "bpe": (self.parse(transformed), self.width),
        }.items()}


def verify_batch(batch, packer, arm, originals):
    ids, ends, mask = (batch.input_ids.numpy(), batch.endpoints.numpy(), batch.valid_mask.numpy())
    last, rows, cuts, labels = (batch.last_index.numpy(), batch.image_rows.numpy(),
                                batch.cuts.numpy(), batch.labels.numpy())
    if mask.dtype != np.bool_ or tuple(ids.shape) != tuple(ends.shape) or ids.shape != mask.shape:
        raise ValueError("Inconsistent model tensor shape")
    if (not np.array_equal(mask, np.arange(ids.shape[1]) <= last[:, None]) or not np.all(ids[:, 0] == BOS)
            or not np.all(ends[:, 0] == 0) or not np.all(ids[~mask] == PAD) or not np.all(ends[~mask] == 0)
            or not np.array_equal(labels, originals[rows, cuts])):
        raise ValueError("Padding, BOS or next original byte differs from contract")
    widths = packer.width if arm == "bpe" else packer.bytes_width
    for i, (row, cut, tail) in enumerate(zip(rows, cuts, last, strict=True)):
        tokens = ids[i, 1:tail + 1]
        if np.any(tokens < 0) or np.any(tokens >= len(widths)):
            raise ValueError("Content token is outside its arm's vocabulary")
        stops = ends[i, 1:tail + 1]
        if not np.array_equal(np.cumsum(widths[tokens]), stops) or ends[i, tail] != cut:
            raise ValueError("A token endpoint does not cover exactly the observed prefix")
        if np.any((stops - widths[tokens]) // CHANNEL != (stops - 1) // CHANNEL):
            raise ValueError("A token crosses a channel boundary")
        if arm == "bpe":
            expanded = b"".join(packer.words[token] for token in tokens)
        else:
            expanded = tokens.astype(np.uint8).tobytes()
        decoded = expanded if arm == "raw" else restore_prefix(expanded)
        if decoded != originals[row, :cut].tobytes():
            raise ValueError("The observed raw prefix cannot be recovered from the input IDs")


def actual_tensor_bytes(tensor):
    size = tensor.numel() * tensor.element_size()
    if not tensor.is_cpu or not tensor.is_contiguous() or tensor.untyped_storage().nbytes() != size:
        raise ValueError("Expected an owned contiguous CPU tensor of the reported size")
    return size


def load_inputs(usage_run):
    conditions = usage.check_seal(usage_run)
    condition = conditions[f"prefix-{BUDGET}"]
    words, _, _ = usage.vocabulary(usage.verified(Path(condition["path"]), condition["sha256"]))
    if len(words) != BOS or condition["rules"] != BUDGET:
        raise ValueError("Bad frequency prefix budget")
    images, identities = [], []
    for panel in usage.PANELS:
        source, samples = PILOT.load_images(usage_run, panel)
        rows = [i for i in range(len(source)) if i % 100 < 10]
        images.extend(source[rows])
        identities.extend(samples[i] for i in rows)
    if len({row["sha256"] for row in identities}) != 200:
        raise ValueError("Expected 200 unique paired image identities")
    return PrefixPacker(words), images, identities, condition


def full_boundaries(packer, images, originals):
    transformed = [PILOT.scanned(image, *LAYOUT).ravel() for image in images]
    token_ids = packer.parse(transformed)
    ends = []
    for image, original, values, tokens in zip(images, originals, transformed, token_ids, strict=True):
        decoded = b"".join(packer.words[token] for token in tokens)
        boundaries = np.cumsum(packer.width[tokens])
        if (decoded != values.tobytes() or restore_prefix(decoded) != original.tobytes()
                or restore_prefix(values.tobytes()) != original.tobytes()
                or PILOT.image_sha(from_raw_order(original)) != PILOT.image_sha(image)
                or not {CHANNEL, 2 * CHANNEL, PIXELS}.issubset(set(boundaries))):
            raise ValueError("Full image did not round trip at all channel boundaries")
        ends.append({0, *boundaries})
    return ends


def select_check(batch):
    # The fixture marks positions, so selecting the final padded column is visible.
    scores = torch.arange(batch.input_ids.shape[1], dtype=torch.float32)[None, :, None]
    scores = scores.expand(len(batch.labels), -1, 256)
    result = select_next_logits(scores, batch)
    if result.shape != (len(batch.labels), 256) or not torch.equal(result[:, 0], batch.last_index.float()):
        raise ValueError("Next-byte scores did not come from the last observed position")


def save_sample(out, name, batches):
    payload, activations = {}, {}
    for arm, batch in batches.items():
        for field, tensor in vars(batch).items():
            payload[f"{arm}__{field}"] = tensor.numpy()
        shape = (*batch.input_ids.shape, 192)
        allocation = torch.zeros(shape, dtype=torch.bfloat16, device="cpu")
        activations[arm] = {"shape": list(shape), "bytes": actual_tensor_bytes(allocation)}
    path = out / f"sample-{name}.npz"
    with path.open("xb") as handle:
        np.savez_compressed(handle, **payload)
    return {"path": path.name, "sha256": digest_file(path), "activation_probe": activations}


def schedules():
    random = np.random.default_rng(291131)
    shape = (1000, 32)
    yield "matched", random.integers(200, size=shape).ravel(), random.integers(PIXELS, size=shape).ravel()
    yield "boundary", np.repeat(np.arange(100), len(BORDER_CUTS)), np.tile(BORDER_CUTS, 100)
    yield "exhaustive", np.repeat([100, 110], PIXELS), np.tile(np.arange(PIXELS), 2)


def verify_unknown_suffix(packer, originals, images):
    count = 0
    for row, image in enumerate(images):
        original = originals[row]
        distribution = PILOT.scanned(image, *LAYOUT).ravel()
        altered = np.repeat(original[None, :], len(BORDER_CUTS), axis=0)
        for i, cut in enumerate(BORDER_CUTS):
            altered[i, cut:] ^= np.uint8(255)
            rival = PILOT.scanned(from_raw_order(altered[i]), *LAYOUT).ravel()
            if not np.array_equal(rival[:cut], distribution[:cut]):
                raise ValueError("Unknown suffix changed transformed prefix")
        cuts = np.array(BORDER_CUTS)
        original_batch = packer.pack_paired(originals, np.full(len(cuts), row), cuts)
        suffix_batch = packer.pack_paired(altered, np.arange(len(cuts)), cuts)
        for arm in ARMS:
            same, changed = original_batch[arm], suffix_batch[arm]
            if any(not torch.equal(getattr(same, field), getattr(changed, field))
                   for field in ("input_ids", "endpoints", "valid_mask", "last_index", "cuts")):
                raise ValueError("Unknown suffix changed a model input tensor")
            if not torch.all(same.labels != changed.labels):
                raise ValueError("The replacement did not change all raw target bytes")
        count += len(cuts)
    return count


def run(out, usage_run, position_receipt):
    packer, images, identities, vocabulary = load_inputs(usage_run)
    originals = np.stack([raw_order(image) for image in images])
    reference = read_json(position_receipt)
    if reference["images"] != [row["sha256"] for row in identities] or reference["batch_size"] != 32:
        raise ValueError("The independent position receipt has different input identities or batch size")
    out.mkdir(parents=True, exist_ok=False)
    boundaries = full_boundaries(packer, images, originals)
    suffix_pairs = verify_unknown_suffix(packer, originals, images)
    stats, samples, schedule_data = {}, {}, {}
    for name, rows, cuts in schedules():
        number = len(rows)
        totals = {arm: {"allocated_input_tensor_bytes": {field: 0 for field in Batch.__dataclass_fields__},
                        "effective_positions": 0, "padded_positions": 0, "examples": 0,
                        "max_padded_width": 0} for arm in ARMS}
        cuts_inside = sum(int(cut) not in boundaries[row] for row, cut in zip(rows, cuts, strict=True))
        schedule_data[f"{name}_rows"], schedule_data[f"{name}_cuts"] = rows, cuts
        for start in range(0, number, 32):
            paired = packer.pack_paired(originals, rows[start:start + 32], cuts[start:start + 32])
            baseline = paired["raw"]
            for arm, batch in paired.items():
                if any(not torch.equal(getattr(baseline, field), getattr(batch, field))
                       for field in ("labels", "image_rows", "cuts")):
                    raise ValueError("Paired arms do not have the same labels and source identities")
                verify_batch(batch, packer, arm, originals)
                select_check(batch)
                counts = totals[arm]
                counts["effective_positions"] += int(batch.valid_mask.sum())
                counts["padded_positions"] += batch.input_ids.numel()
                counts["examples"] += batch.labels.numel()
                counts["max_padded_width"] = max(counts["max_padded_width"], batch.input_ids.shape[1])
                for field, tensor in vars(batch).items():
                    counts["allocated_input_tensor_bytes"][field] += actual_tensor_bytes(tensor)
            if start == 0:
                samples[name] = save_sample(out, name, paired)
        for arm, counts in totals.items():
            if counts["examples"] != number or counts["effective_positions"] > counts["padded_positions"]:
                raise ValueError("Unexpected denominator or storage positions")
            counts["bf16_padded_capacity_bytes"] = 384 * counts["padded_positions"]
        if totals["raw"] != totals["transformed"]:
            raise ValueError("Bytewise transform changed tensor accounting")
        if name == "matched":
            for arm, old_name in (("raw", "raw"), ("bpe", "prefix-200000")):
                for count, previous in (("effective_positions", "effective"), ("padded_positions", "right_padded")):
                    if totals[arm][count] != reference["results"][old_name][f"sampled_batch32_{previous}_positions_with_bos"]:
                        raise ValueError("Actual tensor positions do not match the independent prefix DP")
        stats[name] = {"targets_each_arm": number, "full_bpe_tokens_crossing_cut": cuts_inside, "arms": totals}
        print(name, {arm: (row["effective_positions"], row["padded_positions"]) for arm, row in totals.items()}, flush=True)
    schedule_path = out / "schedule.npz"
    np.savez(schedule_path, **schedule_data)
    save_json(out / "report.json", {"stats": stats, "samples": samples, "image_identities": identities,
        "full_images_each_arm": len(images), "unknown_suffix_pairs": suffix_pairs,
        "vocabulary": vocabulary, "prior_position_sha256": digest_file(position_receipt),
        "schedule_sha256": digest_file(schedule_path), "usage_run": str(usage_run), "resource": resource_receipt()})


def replay(out):
    report = read_json(out / "report.json")
    packer, images, identities, condition = load_inputs(Path(report["usage_run"]))
    if identities != report["image_identities"] or condition != report["vocabulary"]:
        raise ValueError("Replay sources differ from the run report")
    originals = np.stack([raw_order(image) for image in images])
    schedule = usage.verified(out / "schedule.npz", report["schedule_sha256"])
    counts = {}
    with np.load(schedule, allow_pickle=False) as targets:
        for name, sample in report["samples"].items():
            path = usage.verified(out / sample["path"], sample["sha256"])
            rows, cuts = targets[f"{name}_rows"][:32], targets[f"{name}_cuts"][:32]
            regenerated = packer.pack_paired(originals, rows, cuts)
            with np.load(path, allow_pickle=False) as proof:
                for arm, fresh in regenerated.items():
                    replayed = Batch(**{field: torch.from_numpy(proof[f"{arm}__{field}"]) for field in vars(fresh)})
                    verify_batch(replayed, packer, arm, originals)
                    select_check(replayed)
                    if any(not torch.equal(getattr(replayed, field), tensor) for field, tensor in vars(fresh).items()):
                        raise ValueError("Saved tensors differ from the independently regenerated batch")
            counts[name] = len(rows)
    save_json(out / "replay.json", {"exact_targets_each_arm": counts, "resource": resource_receipt()})


def expect_error(operation):
    try:
        operation()
    except ValueError:
        return
    raise AssertionError("Invalid input was accepted")


def self_check():
    packer = PrefixPacker([*PILOT.ALPHABET, PILOT.ALPHABET[0] * 2])
    original = np.zeros((3, PIXELS), dtype=np.uint8)
    original[2, 1:] = 255
    pairs = packer.pack_paired(original, [0, 1, 2], [0, 1025, 1])
    batch = pairs["bpe"]
    assert batch.last_index.tolist() == [0, 513, 1]
    assert batch.labels.tolist() == [0, 0, 255]
    for arm, tensor_batch_row in pairs.items():
        verify_batch(tensor_batch_row, packer, arm, original)
        select_check(tensor_batch_row)
    expect_error(lambda: packer.pack_paired(original, [2], [PIXELS]))
    expect_error(lambda: verify_batch(replace(batch, labels=batch.labels ^ 1), packer, "bpe", original))
    changed = batch.input_ids.clone()
    changed[0, 1] = 0
    expect_error(lambda: verify_batch(replace(batch, input_ids=changed), packer, "bpe", original))
    changed = batch.input_ids.clone()
    changed[2, 1] = 256
    expect_error(lambda: verify_batch(replace(batch, input_ids=changed), packer, "bpe", original))
    print("Causal prefix tensor self-check passed", flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("self-check", "run", "replay"))
    cli.add_argument("--out", type=Path)
    cli.add_argument("--usage-run", type=Path)
    cli.add_argument("--position-receipt", type=Path)
    args = cli.parse_args()
    process = psutil.Process()
    process.nice(psutil.IDLE_PRIORITY_CLASS if os.name == "nt" else 19)
    process.cpu_affinity(process.cpu_affinity()[:1])
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if args.stage == "self-check":
        self_check()
        return
    if args.out is None or (args.stage == "run" and (args.usage_run is None or args.position_receipt is None)):
        cli.error("Run requires --out, --usage-run and --position-receipt, replay requires --out")
    if psutil.virtual_memory().available < PILOT.MIN_FREE:
        raise RuntimeError("Insufficient free memory")
    threading.Thread(target=PILOT.memory_watch, args=(process,), daemon=True).start()
    PILOT.event("stage.started", "Started CPU paired input verification", stage_name=args.stage, **resource_receipt())
    if args.stage == "run":
        run(args.out.resolve(), args.usage_run.resolve(), args.position_receipt.resolve())
    else:
        replay(args.out.resolve())
    PILOT.event("stage.completed", "Completed CPU paired input verification", stage_name=args.stage, **resource_receipt())


if __name__ == "__main__":
    main()
