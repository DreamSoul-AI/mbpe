"""Freeze, fit, score and independently decode a CPU-only CIFAR-10 RGB pilot."""

import os

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "NUMBA_NUM_THREADS", "RAYON_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[name] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse
from datetime import datetime, timezone
from hashlib import md5, sha256
import json
from pathlib import Path
import pickle
import sys
import threading
import time
import zlib

import numpy as np
import psutil

import grid_bpe_file as archive
from color_template_codec import color_basis, inverse_color_basis
from rgb_capacity_study import digest_file, read_json, resource_receipt, save_json
from rgb_input_codec import difference, restore_difference


# Reference digests also recorded in loss_guided_fit_size.py.
TRAIN_MD5 = (
    "c99cafc152244af753f735de768cd75f", "d4bba439e000b95fd0a9bffe97cbabec",
    "54ebc095f3ab1f0389bbae665268c751", "634d18415352ddfa80567beed471001a",
    "482c414d41f54cd18b22e5b47cb7c3cb",
)
SEED = b"2026-11-29-cifar10-bpe-pilot-v1"
SHAPE = (3, 32, 32)
CHANNEL_SIZE = 1024
RAW_POSITIONS = 3072
BASE = tuple(range(256))
ALPHABET = [chr(256 + value) for value in BASE]
BUDGETS = (256, 4096, 65536)
LAYOUTS = {
    "raw-row": ("raw", "row"),
    "left-row": ("left", "row"),
    "left-column": ("left", "column"),
    "color-left-column": ("color-left", "column"),
}
MIN_FREE = 4 * 1024 ** 3
MAX_RSS = 8 * 1024 ** 3


def event(stage, message, **details):
    print(json.dumps({
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z"),
        "level": "INFO", "event": stage, "logger": "cifar10_rgb_bpe_pilot", "message": message,
        "app_name": "mbpe-cifar10-pilot", "app_version": "v1", "runtime_id": str(os.getpid()),
        "process_name": Path(sys.executable).name, "pid": os.getpid(), **details,
    }), flush=True)


def image_sha(image):
    return sha256(image.transpose(1, 2, 0).tobytes()).hexdigest()


def freeze(out, source, learn_per_class=100):
    out.mkdir(parents=True, exist_ok=False)
    seen = set()
    groups = {name: [[] for _ in range(10)] for name in ("learn", "holdout")}
    sources = []
    for batch, expected in enumerate(TRAIN_MD5, 1):
        name = f"data_batch_{batch}"
        payload = (source / name).read_bytes()
        if md5(payload).hexdigest() != expected:
            raise ValueError(f"{name} failed the reference MD5 check")
        data = pickle.loads(payload, encoding="bytes")
        values, labels = data[b"data"], data[b"labels"]
        if values.shape != (10_000, RAW_POSITIONS) or values.dtype != np.uint8 or len(labels) != 10_000:
            raise ValueError(f"unexpected image data in {name}")
        sources.append({"file": name, "md5": expected, "sha256": sha256(payload).hexdigest(), "images": len(labels)})
        split = "holdout" if batch == 4 else "learn"
        for index, (image, label) in enumerate(zip(values.reshape(-1, *SHAPE), labels, strict=True)):
            if type(label) is not int or not 0 <= label < 10:
                raise ValueError(f"invalid CIFAR-10 label in {name}")
            digest = image_sha(image)
            if digest in seen:
                continue
            seen.add(digest)
            rank = sha256(SEED + bytes.fromhex(digest)).digest()
            groups[split][label].append((rank, batch, index, digest, image))

    splits = {}
    for name, classes in groups.items():
        count = learn_per_class if name == "learn" else 100
        samples, images = [], []
        for label, group in enumerate(classes):
            if len(group) < count:
                raise ValueError(f"{name} has insufficient unique images for label {label}")
            for _, batch, index, digest, image in sorted(group, key=lambda item: item[0])[:count]:
                samples.append({"batch": batch, "index": index, "label": label, "sha256": digest})
                images.append(image)
        path = out / f"{name}.npz"
        with path.open("xb") as handle:
            np.savez(handle, images=np.stack(images))
        splits[name] = {"samples": samples, "array_sha256": digest_file(path)}

    save_json(out / "split.json", {
        "source": str(source), "sources": sources, "seed": SEED.decode("ascii"),
        "sha256_convention": "raw RGB uint8 HWC, C order", "deduplication": "earliest batch and index",
        "unique_source_images": len(seen), "duplicate_source_rows": 50_000 - len(seen), "splits": splits,
    })
    event("split.frozen", "Frozen learning and holdout images", unique_source_images=len(seen), **resource_receipt())


def load_images(out, split):
    meta = read_json(out / "split.json")["splits"][split]
    path = out / f"{split}.npz"
    if digest_file(path) != meta["array_sha256"]:
        raise ValueError(f"frozen {split} array changed")
    with np.load(path, allow_pickle=False) as saved:
        images = saved["images"]
    samples = meta["samples"]
    if (images.shape != (1000, *SHAPE) or images.dtype != np.uint8
            or any(image_sha(im) != row["sha256"] for im, row in zip(images, samples, strict=True))):
        raise ValueError(f"frozen {split} identities differ")
    return images, samples


def scanned(image, transform, scan):
    if transform == "color-left":
        image = color_basis(image)
    if transform != "raw":
        image = difference(image)
    return image.transpose(0, 2, 1) if scan == "column" else image


def restore(image, transform, scan):
    if scan == "column":
        image = image.transpose(0, 2, 1)
    if transform != "raw":
        image = restore_difference(image)
    return inverse_color_basis(image) if transform == "color-left" else image


def texts(image):
    return ["".join(ALPHABET[value] for value in channel.ravel()) for channel in image]


def grammar(model):
    vocab, merges = model["vocab"], model["merges"]
    if len(vocab) != len(ALPHABET) + len(merges) or any(vocab[word] != i for i, word in enumerate(ALPHABET)):
        raise ValueError("unexpected byte alphabet or rule count")
    rules = []
    for index, (left, right) in enumerate(merges, len(ALPHABET)):
        pair = (vocab[left], vocab[right])
        if vocab[left + right] != index or any(child >= index for child in pair):
            raise ValueError("BPE vocabulary IDs do not match the ordered grammar")
        rules.append(pair)
    return tuple(rules)


def fit(out):
    from tokenizers import Tokenizer, __version__, models, trainers

    images, _ = load_images(out, "learn")
    directory = out / "vocabularies"
    directory.mkdir()
    entries = {}
    for method, (transform, scan) in LAYOUTS.items():
        started = time.perf_counter()
        tokenizer = Tokenizer(models.BPE())
        tokenizer.train_from_iterator(
            (text for image in images for text in texts(scanned(image, transform, scan))),
            trainer=trainers.BpeTrainer(vocab_size=len(ALPHABET) + max(BUDGETS), min_frequency=1,
                                        initial_alphabet=ALPHABET, show_progress=False),
            length=len(images) * SHAPE[0],
        )
        full = json.loads(tokenizer.to_str())["model"]
        if len(grammar(full)) != max(BUDGETS):
            raise ValueError(f"{method} did not reach the requested equal budget")
        budgets = (0, *BUDGETS) if method == "raw-row" else BUDGETS
        for budget in budgets:
            name = f"{method}-{budget}"
            pairs = [tuple(pair) for pair in full["merges"][:budget]]
            words = {word: index for index, word in enumerate(ALPHABET)}
            words.update((left + right, full["vocab"][left + right]) for left, right in pairs)
            prefix = Tokenizer(models.BPE(vocab=words, merges=pairs))
            path = directory / (name + ".json")
            prefix.save(str(path))
            entries[name] = {"method": method, "transform": transform, "scan": scan, "rules": budget,
                             "entries": len(words), "tokenizer": path.relative_to(out).as_posix(),
                             "tokenizer_sha256": digest_file(path)}
        event("vocabulary.fit", "Frozen frequency BPE prefixes", method=method, rules=max(BUDGETS),
              elapsed=time.perf_counter() - started, **resource_receipt())
    save_json(out / "sealed.json", {"split_sha256": digest_file(out / "split.json"), "tokenizers": __version__,
                                     "min_frequency": 1, "conditions": entries, "resource": resource_receipt()})


def sealed(out):
    receipt = read_json(out / "sealed.json")
    if digest_file(out / "split.json") != receipt["split_sha256"]:
        raise ValueError("split differs from vocabulary seal")
    for row in receipt["conditions"].values():
        if digest_file(out / row["tokenizer"]) != row["tokenizer_sha256"]:
            raise ValueError("vocabulary differs from seal")
    return receipt["conditions"]


def evaluate(out):
    from tokenizers import Tokenizer

    conditions = sealed(out)
    images, _ = load_images(out, "holdout")
    directory = out / "conditions"
    directory.mkdir()
    results = {}
    for name, row in conditions.items():
        started = time.perf_counter()
        transform, scan = row["transform"], row["scan"]
        tokenizer = Tokenizer.from_file(str(out / row["tokenizer"]))
        spec = archive.Spec("row", 3, BASE, (grammar(read_json(out / row["tokenizer"])["model"]),))
        packets = []
        for image in images:
            token_ids = tuple(token for text in texts(scanned(image, transform, scan))
                              for token in tokenizer.encode(text, add_special_tokens=False).ids)
            packets.append(archive.Packet(SHAPE, None, (), token_ids))
        file = directory / (name + ".mbpg")
        layout = directory / (name + ".layout.json")
        save_json(layout, {"version": 1, "transform": transform, "scan": scan, "output": "RGB uint8 HWC"})
        with file.open("xb") as handle:
            cost = archive.write_archive(handle, spec, [0] * len(packets), packets, "zlib")
        if file.stat().st_size != cost["total_bytes"]:
            raise ValueError("archive size differs from byte accounting")
        counts = cost["token_counts"]
        mean = sum(counts) / len(counts)
        full_file = cost["total_bytes"] + layout.stat().st_size
        result = {
            **row, "per_image_tokens": counts, "mean_tokens": mean, "min_tokens": min(counts),
            "median_tokens": float(np.median(counts)), "p90_tokens": float(np.quantile(counts, 0.90)),
            "max_tokens": max(counts), "images_at_least_half": sum(n <= RAW_POSITIONS // 2 for n in counts),
            "positions_saved_percent": 100 * (1 - mean / RAW_POSITIONS), "extra_positions_per_image": 0,
            "bf16_bytes_per_position": 384, "mean_bf16_input_bytes": mean * 384,
            "embedding_table_bf16_bytes": row["entries"] * 384,
            "archive": file.relative_to(out).as_posix(), "archive_sha256": digest_file(file),
            "layout": layout.relative_to(out).as_posix(), "layout_sha256": digest_file(layout),
            "archive_cost": cost, "layout_bytes": layout.stat().st_size, "full_file_bytes": full_file,
            "file_saved_percent": 100 * (1 - full_file / (len(counts) * RAW_POSITIONS)),
        }
        results[name] = result
        save_json(directory / (name + ".json"), result)
        event("condition.evaluated", "Wrote holdout tokens and complete disk archive", condition=name,
              mean_tokens=mean, full_file_bytes=full_file, elapsed=time.perf_counter() - started, **resource_receipt())
    save_json(out / "report.json", {"conditions": results, "zlib": zlib.ZLIB_RUNTIME_VERSION,
                                     "zlib_level": archive.ZLIB_LEVEL, "resource": resource_receipt()})


def check_boundaries(tokens, lengths):
    position = 0
    for token in tokens:
        end = position + lengths[token]
        if end > RAW_POSITIONS or (end - 1) // CHANNEL_SIZE != position // CHANNEL_SIZE:
            raise ValueError("token crosses a fixed channel boundary")
        position = end
    if position != RAW_POSITIONS:
        raise ValueError("token expansions do not fill the image")


def decode(out):
    conditions = sealed(out)
    results = read_json(out / "report.json")["conditions"]
    if conditions.keys() != results.keys():
        raise ValueError("evaluation conditions differ from seal")
    splits = read_json(out / "split.json")["splits"]
    identities = splits["holdout"]["samples"]
    hashes = {split: {row["sha256"] for row in data["samples"]} for split, data in splits.items()}
    if any(len(values) != 1000 for values in hashes.values()) or hashes["learn"] & hashes["holdout"]:
        raise ValueError("learning and holdout image identities are not disjoint and unique")
    receipts = {}
    for name, result in results.items():
        for field in ("archive", "layout"):
            if digest_file(out / result[field]) != result[field + "_sha256"]:
                raise ValueError(f"frozen {field} changed: {name}")
        layout = read_json(out / result["layout"])
        transform, scan = LAYOUTS[conditions[name]["method"]]
        if layout != {"version": 1, "transform": transform, "scan": scan, "output": "RGB uint8 HWC"}:
            raise ValueError(f"archive layout differs from sealed contract: {name}")
        with (out / result["archive"]).open("rb") as handle:
            spec, directions, packets, codec, _, _, cost = archive.read_archive(handle)
        expected_rules = grammar(read_json(out / conditions[name]["tokenizer"])["model"])
        if (spec != archive.Spec("row", 3, BASE, (expected_rules,)) or any(directions) or codec != "zlib"
                or cost["total_bytes"] != result["archive_cost"]["total_bytes"]
                or cost["token_counts"] != result["per_image_tokens"]):
            raise ValueError(f"archive grammar or accounting differs: {name}")
        lengths = [1] * len(BASE)
        for left, right in expected_rules:
            lengths.append(lengths[left] + lengths[right])
        checked = []
        for packet, source in zip(packets, identities, strict=True):
            if packet.shape != SHAPE or packet.domain is not None or packet.literals:
                raise ValueError("expected one dense fixed-shape RGB image")
            check_boundaries(packet.tokens, lengths)
            cells = archive.decode_packet(spec, 0, packet, None)
            scanned_image = np.fromiter(cells.values(), dtype=np.uint8, count=RAW_POSITIONS).reshape(SHAPE)
            recovered = image_sha(restore(scanned_image, transform, scan))
            if recovered != source["sha256"]:
                raise ValueError(f"restored RGB bytes differ: {name}, batch {source['batch']}, index {source['index']}")
            checked.append({"batch": source["batch"], "index": source["index"], "sha256": recovered,
                            "tokens": len(packet.tokens)})
        receipts[name] = checked
        event("condition.decoded", "Independently recovered every RGB image", condition=name,
              images=len(checked), **resource_receipt())
    save_json(out / "independent-decode.json", {"checked": receipts, "resource": resource_receipt()})


def memory_watch(process):
    while True:
        if process.memory_info().rss > MAX_RSS or psutil.virtual_memory().available < MIN_FREE:
            print("Memory limit reached during CIFAR-10 pilot", file=sys.stderr, flush=True)
            os._exit(75)
        time.sleep(0.5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "fit", "evaluate", "decode"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--source", type=Path)
    args = parser.parse_args()
    if (args.stage == "freeze") != (args.source is not None):
        parser.error("--source is required for freeze only")
    process = psutil.Process()
    process.nice(psutil.IDLE_PRIORITY_CLASS if os.name == "nt" else 19)
    process.cpu_affinity(process.cpu_affinity()[:1])
    if psutil.virtual_memory().available < MIN_FREE:
        raise RuntimeError("insufficient available memory for the CIFAR-10 pilot")
    threading.Thread(target=memory_watch, args=(process,), daemon=True).start()
    out = args.out.resolve()
    event("stage.started", "Started pilot stage", stage_name=args.stage, **resource_receipt())
    if args.stage == "freeze":
        freeze(out, args.source.resolve())
    else:
        {"fit": fit, "evaluate": evaluate, "decode": decode}[args.stage](out)
    event("stage.completed", "Completed pilot stage", stage_name=args.stage, **resource_receipt())


if __name__ == "__main__":
    main()
