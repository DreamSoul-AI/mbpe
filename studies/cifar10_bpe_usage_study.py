"""Select reversible BPE subsets by observed use in the full shortest parse."""

import cifar10_rgb_bpe_pilot as pilot

import argparse
from hashlib import md5, sha256
from itertools import chain
import os
from pathlib import Path
import pickle
import threading

import numpy as np
import psutil
from tokenizers import Tokenizer, models

from rgb_capacity_study import digest_file, read_json, resource_receipt, save_json


BASE = 256
METHOD = "color-left-column"
LAYOUT = ("color-left", "column")
BUDGETS = (200000, 400000)
MAXIMUM = 600000
PANELS = ("primary", "replication")
SEED = b"2026-11-29-cifar10-usage-selection-v1"


def verified(path, expected):
    if digest_file(path) != expected:
        raise ValueError(f"Digest mismatch for {path}")
    return path


def frozen_parent(parent):
    protocol_path = parent / "protocol.json"
    protocol = read_json(protocol_path)
    parent_seal = read_json(parent / "sealed.json")
    seal_path = parent / METHOD / "seal.json"
    verified(protocol_path, parent_seal["protocol_sha256"])
    verified(seal_path, parent_seal["methods"][METHOD])
    split = verified(parent / "split.json", protocol["split_sha256"])
    seal = read_json(seal_path)
    if (seal["transform"], seal["scan"], seal["spatial_order"], seal["spatial_direction"]) != (
            "color", "column", 1, "horizontal"):
        raise ValueError("Parent layout differs from the frozen color difference layout")
    dictionaries = {}
    for budget in (*BUDGETS, MAXIMUM):
        entry = seal["dictionaries"]["cifar"]["6000"][str(budget)]
        if entry["rules"] != budget:
            raise ValueError("The parent did not reach the requested vocabulary size")
        path = verified(parent / METHOD / "cifar" / entry["path"], entry["sha256"])
        dictionaries[str(budget)] = {"path": str(path), "sha256": entry["sha256"], "rules": budget}
    return split, dictionaries


def candidates(path, expected, excluded, batch):
    payload = path.read_bytes()
    if md5(payload).hexdigest() != pilot.TRAIN_MD5[batch - 1] or sha256(payload).hexdigest() != expected:
        raise ValueError(f"Source does not match the verified CIFAR-10 batch {batch}")
    data = pickle.loads(payload, encoding="bytes")
    values = data[b"data"]
    if values.shape != (10000, pilot.RAW_POSITIONS) or values.dtype != np.uint8:
        raise ValueError("Unexpected CIFAR-10 image shape or type")
    groups = [[] for _ in range(10)]
    for index, (image, label) in enumerate(zip(values.reshape(-1, *pilot.SHAPE), data[b"labels"], strict=True)):
        if type(label) is not int or not 0 <= label < 10:
            raise ValueError("Invalid CIFAR-10 label")
        key = pilot.image_sha(image)
        if key in excluded:
            continue
        excluded.add(key)
        rank = sha256(SEED + bytes.fromhex(key)).digest()
        groups[label].append((rank, index, key, image))
    return [sorted(group, key=lambda row: row[0]) for group in groups]


def save_panel(out, name, groups, batch, start):
    images, samples = [], []
    for label, group in enumerate(groups):
        if len(group) < start + 100:
            raise ValueError(f"Insufficient unique images for {name}, class {label}")
        for _, index, digest, image in group[start:start + 100]:
            images.append(image)
            samples.append({"batch": batch, "index": index, "label": label, "sha256": digest})
    path = out / f"{name}.npz"
    with path.open("xb") as handle:
        np.savez(handle, images=np.stack(images))
    return {"samples": samples, "array_sha256": digest_file(path)}


def freeze(out, parent, source):
    split_path, dictionaries = frozen_parent(parent)
    old = read_json(split_path)
    seen = {row["sha256"] for split in old["splits"].values() for row in split["samples"]}
    if len(seen) != 7000:
        raise ValueError("The parent learning and holdout identities are incomplete or overlapping")
    batch4, batch5 = [candidates(source / f"data_batch_{batch}", old["sources"][batch - 1]["sha256"], seen, batch)
                       for batch in (4, 5)]
    out.mkdir(parents=True, exist_ok=False)
    splits = {"calibration": save_panel(out, "calibration", batch4, 4, 0),
              "primary": save_panel(out, "primary", batch4, 4, 100),
              "replication": save_panel(out, "replication", batch5, 5, 0)}
    save_json(out / "split.json", {"splits": splits, "dictionaries": dictionaries,
                                   "parent_split_sha256": digest_file(split_path), "parent_split": str(split_path),
                                   "source": str(source), "seed": SEED.decode(), "layout": LAYOUT,
                                   "source_batches": old["sources"][3:], "resource": resource_receipt()})


def channel_texts(image):
    return pilot.texts(pilot.scanned(image, *LAYOUT))


def vocabulary(path):
    model = read_json(path)["model"]
    rules = pilot.grammar(model)
    words = sorted(model["vocab"], key=model["vocab"].__getitem__)
    return words, model["merges"], rules


def minimum_parser(words):
    return Tokenizer(models.Unigram([(word, -1.0) for word in words]))


def missing_ancestors(token, selected, rules, base):
    pending = [token]
    missing = set()
    while pending:
        child = pending.pop()
        if not selected[child] and child not in missing:
            missing.add(child)
            pending.extend(rules[child - base])
    return missing


def fill_subset(selected, rules, priority, budget, base=BASE):
    room = budget + base - int(selected.sum())
    ranked = forced = fallback = 0
    for token in priority:
        if not room:
            break
        if selected[token]:
            continue
        missing = missing_ancestors(int(token), selected, rules, base)
        if len(missing) <= room:
            selected[list(missing)] = True
            room -= len(missing)
            ranked += 1
            forced += len(missing) - 1
    for token in range(base, len(selected)):
        if not room:
            break
        if not selected[token]:
            selected[token] = True
            room -= 1
            fallback += 1
    if room or any(not (selected[left] and selected[right])
                   for i, (left, right) in enumerate(rules, base) if selected[i]):
        raise ValueError("The selected vocabulary is not budget-exact and dependency-closed")
    return {"ranked_additions": ranked, "dependency_additions": forced, "fallback_additions": fallback}


def subset(out, budget, original_ids, words, merges):
    path = out / f"usage-{budget}.json"
    vocab = {words[index]: new for new, index in enumerate(original_ids)}
    selected_merges = [tuple(merges[index - BASE]) for index in original_ids[BASE:]]
    Tokenizer(models.BPE(vocab=vocab, merges=selected_merges)).save(str(path))
    map_path = out / f"usage-{budget}-parent-ids.npy"
    np.save(map_path, original_ids.astype(np.uint32), allow_pickle=False)
    return {"path": str(path), "sha256": digest_file(path), "rules": budget,
            "parent_ids": str(map_path), "parent_ids_sha256": digest_file(map_path)}


def calibrate(out):
    split = read_json(out / "split.json")
    full = split["dictionaries"][str(MAXIMUM)]
    words, merges, rules = vocabulary(verified(Path(full["path"]), full["sha256"]))
    images, _ = pilot.load_images(out, "calibration")
    full_parser = minimum_parser(words)
    split_texts = list(chain.from_iterable(map(channel_texts, images)))
    counts = np.bincount(np.fromiter(chain.from_iterable(
        row.ids for row in full_parser.encode_batch(split_texts, add_special_tokens=False)), dtype=np.int32),
        minlength=len(words))
    lengths = np.fromiter(map(len, words), dtype=np.int64)
    scores = counts * (lengths - 1)
    priority = np.flatnonzero(scores > 0)
    priority = priority[np.argsort(-scores[priority], kind="stable")]
    selected = np.arange(len(words)) < BASE
    conditions = {f"prefix-{budget}": split["dictionaries"][str(budget)] for budget in BUDGETS}
    conditions["full"] = full
    for budget in BUDGETS:
        counts_added = fill_subset(selected, rules, priority, budget)
        ids = np.flatnonzero(selected)
        conditions[f"usage-{budget}"] = {**subset(out, budget, ids, words, merges), **counts_added,
                                          "outside_frequency_prefix": int(np.count_nonzero(ids >= BASE + budget)),
                                          "used_on_calibration": int(np.count_nonzero(counts[ids[BASE:]]))}
    np.save(out / "calibration-counts.npy", counts, allow_pickle=False)
    save_json(out / "sealed.json", {"split_sha256": digest_file(out / "split.json"),
                                    "counts_sha256": digest_file(out / "calibration-counts.npy"),
                                    "conditions": conditions, "resource": resource_receipt()})


def check_seal(out):
    seal = read_json(out / "sealed.json")
    verified(out / "split.json", seal["split_sha256"])
    return seal["conditions"]


def evaluate(out, panel):
    conditions = check_seal(out)
    images, _ = pilot.load_images(out, panel)
    split_texts = list(chain.from_iterable(map(channel_texts, images)))
    results = {}
    for name, condition in conditions.items():
        words, _, _ = vocabulary(verified(Path(condition["path"]), condition["sha256"]))
        encoded = minimum_parser(words).encode_batch(split_texts, add_special_tokens=False)
        lengths = np.fromiter((len(row.ids) for row in encoded), dtype=np.int32).reshape(-1, 3).sum(axis=1)
        ids = np.fromiter(chain.from_iterable(row.ids for row in encoded), dtype=np.uint32)
        packet = out / f"{panel}-{name}.npy"
        with packet.open("xb") as handle:
            np.save(handle, ids, allow_pickle=False)
        results[name] = {"lengths": lengths.tolist(), "ids": packet.name, "sha256": digest_file(packet)}
        print(panel, name, "mean", float(lengths.mean()), flush=True)
    save_json(out / f"{panel}-evaluation.json", {"by_condition": results, "resource": resource_receipt()})


def minimum_size(data, words, lengths_by_first):
    costs = [0] + [len(data)] * len(data)
    for start, first in enumerate(data):
        cost = costs[start] + 1
        for length in lengths_by_first[first]:
            end = start + length
            if end <= len(data) and cost < costs[end] and data[start:end] in words:
                costs[end] = cost
    return costs[-1]


def audit(out, panel):
    conditions = check_seal(out)
    inputs, samples = pilot.load_images(out, panel)
    results = read_json(out / f"{panel}-evaluation.json")["by_condition"]
    audit_rows = {}
    for name, condition in conditions.items():
        words, _, _ = vocabulary(verified(Path(condition["path"]), condition["sha256"]))
        raw_words = [word.encode("utf-16-le")[::2] for word in words]
        lookup = set(raw_words)
        lengths_by_first = [set() for _ in range(BASE)]
        for word in raw_words:
            lengths_by_first[word[0]].add(len(word))
        result = results[name]
        ids = np.load(verified(out / result["ids"], result["sha256"]), allow_pickle=False)
        if ids.dtype != np.uint32 or ids.ndim != 1 or len(ids) == 0 or ids.max() >= len(words):
            raise ValueError("Invalid input IDs")
        cursor = dp_checked = 0
        seen_labels = set()
        for source, sample, size in zip(inputs, samples, result["lengths"], strict=True):
            end_image = cursor + size
            image = bytearray()
            channel_sizes = []
            for channel in range(3):
                boundary = (channel + 1) * pilot.CHANNEL_SIZE
                start_channel = cursor
                while len(image) < boundary and cursor < min(end_image, len(ids)):
                    image.extend(raw_words[ids[cursor]])
                    cursor += 1
                if len(image) != boundary:
                    raise ValueError("Decoded token crosses a channel boundary or input ends early")
                channel_sizes.append(cursor - start_channel)
            if cursor != end_image:
                raise ValueError("The reported image length differs from the ID stream")
            decoded = np.frombuffer(image, dtype=np.uint8).reshape(pilot.SHAPE)
            if pilot.image_sha(pilot.restore(decoded, *LAYOUT)) != sample["sha256"]:
                raise ValueError("Decoding differs from the frozen RGB image")
            if sample["label"] not in seen_labels:
                seen_labels.add(sample["label"])
                source_bytes = pilot.scanned(source, *LAYOUT)
                for channel, expected in zip(source_bytes, channel_sizes, strict=True):
                    if minimum_size(channel.tobytes(), lookup, lengths_by_first) != expected:
                        raise ValueError("Independent byte-string DP disagrees with the parser")
                    dp_checked += 1
        if cursor != len(ids):
            raise ValueError("Trailing token IDs")
        audit_rows[name] = {"exact_images": len(samples), "dp_channels": dp_checked}
        print(panel, name, audit_rows[name], flush=True)
    save_json(out / f"{panel}-audit.json", {"conditions": audit_rows, "resource": resource_receipt()})


def estimate(delta, labels):
    generator = np.random.default_rng(291130)
    bootstrap = np.zeros(10000)
    classes = {}
    for label in range(10):
        values = delta[labels == label]
        bootstrap += values[generator.integers(len(values), size=(10000, len(values)))].sum(axis=1)
        classes[str(label)] = float(values.mean())
    return {"mean_delta": float(delta.mean()), "interval_95": np.quantile(bootstrap / len(delta), [0.025, 0.975]).tolist(),
            "shorter": int(np.count_nonzero(delta < 0)), "equal": int(np.count_nonzero(delta == 0)),
            "longer": int(np.count_nonzero(delta > 0)), "by_class": classes}


def analyze(out):
    conditions = check_seal(out)
    split = read_json(out / "split.json")["splits"]
    panel_reports = {}
    supported = []
    for panel in PANELS:
        audited = read_json(out / f"{panel}-audit.json")["conditions"]
        if any(audited[name]["exact_images"] != 1000 or audited[name]["dp_channels"] != 30 for name in conditions):
            raise ValueError("Incomplete decode or DP audit")
        lengths = {name: np.array(row["lengths"]) for name, row in
                   read_json(out / f"{panel}-evaluation.json")["by_condition"].items()}
        full = lengths["full"]
        labels = np.array([row["label"] for row in split[panel]["samples"]])
        if any(np.any(values < full) for values in lengths.values()):
            raise ValueError("The parent full vocabulary cannot have a longer optimal parse")
        comparisons = {}
        for budget in BUDGETS:
            prefix, usage = lengths[f"prefix-{budget}"], lengths[f"usage-{budget}"]
            report = estimate(usage - prefix, labels)
            gap = float((prefix - full).mean())
            report.update(prefix_to_full_gap=gap, gap_recovered=-report["mean_delta"] / gap if gap else None)
            comparisons[str(budget)] = report
        primary = comparisons[str(BUDGETS[0])]
        supported.append(primary["interval_95"][1] < 0 and (primary["gap_recovered"] or 0) >= 0.25)
        panel_reports[panel] = {"comparisons": comparisons, "images": len(labels),
                                "positions_per_image": {name: float(values.mean()) for name, values in lengths.items()}}
    save_json(out / "decision.json", {"supported_at_200000": all(supported), "panels": panel_reports})


def self_check():
    rules = [(0, 0), (2, 1), (3, 0), (1, 1)]
    selected = np.array([True, True, False, False, False, False])
    assert fill_subset(selected, rules, [4, 5], 2, base=2)["fallback_additions"] == 1
    assert np.flatnonzero(selected).tolist() == [0, 1, 2, 5]
    assert fill_subset(selected, rules, [4, 5], 4, base=2)["dependency_additions"] == 1
    assert all(selected)
    words = {b"a", b"b", b"ab", b"bc", b"c"}
    lengths = [set() for _ in range(BASE)]
    for word in words:
        lengths[word[0]].add(len(word))
    assert minimum_size(b"abcab", words, lengths) == 3
    print("Usage subset and independent DP self-check passed", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("self-check", "freeze", "calibrate", "evaluate", "audit", "analyze"))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--parent", type=Path)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--panel", choices=PANELS)
    args = parser.parse_args()
    if args.stage == "self-check":
        self_check()
        return
    if args.out is None:
        parser.error("--out is required")
    process = psutil.Process()
    process.nice(psutil.IDLE_PRIORITY_CLASS if os.name == "nt" else 19)
    process.cpu_affinity(process.cpu_affinity()[:1])
    if psutil.virtual_memory().available < pilot.MIN_FREE:
        raise RuntimeError("Insufficient free memory")
    threading.Thread(target=pilot.memory_watch, args=(process,), daemon=True).start()
    pilot.event("stage.started", "Started CPU usage subset stage", stage_name=args.stage, **resource_receipt())
    out = args.out.resolve()
    if args.stage == "freeze":
        if args.parent is None or args.source is None:
            parser.error("freeze requires --parent and --source")
        freeze(out, args.parent.resolve(), args.source.resolve())
    elif args.stage in ("evaluate", "audit"):
        if args.panel is None:
            parser.error(f"{args.stage} requires --panel")
        {"evaluate": evaluate, "audit": audit}[args.stage](out, args.panel)
    else:
        {"calibrate": calibrate, "analyze": analyze}[args.stage](out)
    pilot.event("stage.completed", "Completed CPU usage subset stage", stage_name=args.stage, **resource_receipt())


if __name__ == "__main__":
    main()
