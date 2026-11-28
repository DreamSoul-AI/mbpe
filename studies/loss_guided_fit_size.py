"""Check how nested CIFAR-10 fit sizes change single-rule development support."""
import argparse
from collections import Counter
from hashlib import md5, sha256
import json
import os
from pathlib import Path
import pickle
import re

import numpy as np
import psutil

from loss_guided_candidate_support import reasons, support, write_json


MD5 = ("c99cafc152244af753f735de768cd75f", "d4bba439e000b95fd0a9bffe97cbabec",
       "54ebc095f3ab1f0389bbae665268c751", "634d18415352ddfa80567beed471001a",
       "482c414d41f54cd18b22e5b47cb7c3cb")


def sample(images, order, count, excluded):
    rows = []
    seen = set(excluded)
    for index in order:
        raw = images[index].transpose(1, 2, 0).tobytes()
        identity = sha256(raw).hexdigest()
        if identity not in seen:
            rows.append((int(index), identity, raw))
            seen.add(identity)
        if len(rows) == count:
            return rows
    raise ValueError("Insufficient unique images")


def counts(raw):
    pixels = np.frombuffer(raw, dtype=np.uint8).astype(np.uint16)
    keys, frequencies = np.unique(256 * pixels[:-1] + pixels[1:], return_counts=True)
    return Counter(dict(zip(map(int, keys), map(int, frequencies))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("history", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS if os.name == "nt" else 19)
    batches = []
    for batch, expected in enumerate(MD5, 1):
        payload = (args.source / f"data_batch_{batch}").read_bytes()
        if md5(payload).hexdigest() != expected:
            raise ValueError(f"CIFAR-10 batch {batch} failed its reference checksum")
        batches.append(pickle.loads(payload, encoding="bytes")[b"data"].reshape(-1, 3, 32, 32))
    images = np.concatenate(batches)
    exposed = set()
    manifests = sorted(args.history.glob("2026-11-19-*/*.json"))
    if not manifests:
        raise ValueError("Historical hash receipts are missing")
    for receipt in manifests:
        exposed.update(re.findall(r'"sha256"\s*:\s*"([0-9a-f]{64})"', receipt.read_text(encoding="utf-8")))

    split = np.random.RandomState(11172018).permutation(len(images))
    dev = sample(images, np.random.RandomState(201140).permutation(split[:2000]), 128, exposed)
    fit_excluded = exposed | {identity for _, identity, _ in dev}
    fits = {seed: sample(images, np.random.RandomState(seed).permutation(split[2000:]), 512, fit_excluded)
            for seed in range(201120, 201133)}
    write_json(args.output / "frozen-data.json", {
        "source": str(args.source), "batch_md5": MD5, "history": [str(path) for path in manifests],
        "excluded_hashes": sorted(exposed),
        "dev": [(index, identity) for index, identity, _ in dev],
        "fits": {seed: [(index, identity) for index, identity, _ in rows] for seed, rows in fits.items()},
    })
    dev_support = {}

    def measure(pair):
        hits = [(raw.count(bytes(pair)), max(0, len(raw) - raw.find(bytes(pair)) - 2))
                for _, _, raw in dev if bytes(pair) in raw]
        return {"positions_saved": sum(saved for saved, _ in hits),
                "affected_targets": sum(targets for _, targets in hits),
                "affected_images": sum(targets > 0 for _, targets in hits)}

    draws = {}
    for seed, rows in fits.items():
        image_counts = [counts(raw) for _, _, raw in rows]
        total = Counter()
        sizes = {}
        for size, image_count in enumerate(image_counts, 1):
            total.update(image_count)
            if size not in (64, 128, 256, 512):
                continue
            top = sorted(total, key=lambda key: (-total[key], key))[:32]
            candidates = []
            for key in top:
                pair = divmod(key, 256)
                if pair not in dev_support:
                    dev_support[pair] = measure(pair)
                candidates.append({"pair": pair, "fit_frequency": total[key],
                                   "max_image_count": max(row[key] for row in image_counts[:size]),
                                   "score": dev_support[pair]})
            for row in candidates:
                row["exclusions"] = reasons(row, candidates[0], 12, 4096)
            sizes[size] = candidates
        draws[seed] = sizes

    for row in draws[201120][256]:
        expected = support([(identity, raw) for _, identity, raw in dev], row["pair"])
        assert all(expected[key] == value for key, value in row["score"].items())
    for _, _, raw in fits[201120][:4]:
        expected = Counter(zip(raw, raw[1:]))
        assert counts(raw) == {256 * a + b: number for (a, b), number in expected.items()}
    write_json(args.output / "screen.json", draws)


if __name__ == "__main__":
    main()
