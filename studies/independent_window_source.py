"""Admit a pinned non-test KMNIST distribution and disjoint original-image roles."""

import argparse
from collections import Counter
from gzip import open as gunzip
from hashlib import sha256
import json
from pathlib import Path
import re
import struct

import numpy as np


RUN = Path("tmp/2026-12-01-independent-source")
SOURCE_URL = "https://codh.rois.ac.jp/kmnist/dataset/kmnist/"
SOURCE_INFO = "https://codh.rois.ac.jp/kmnist/index.html.en"
SOURCE_CHECKSUMS = "https://raw.githubusercontent.com/tensorflow/datasets/master/tensorflow_datasets/url_checksums/kmnist.txt"
LICENCE = "CC BY-SA 4.0"
ATTRIBUTION = "KMNIST Dataset (CODH), adapted from Kuzushiji Dataset (NIJL and others), doi:10.20676/00000341"
FILES = {
    "train-images-idx3-ubyte.gz": (18165135, "51467d22d8cc72929e2a028a0428f2086b092bb31cfb79c69cc0a90ce135fde4", (2051, 60000, 28, 28)),
    "train-labels-idx1-ubyte.gz": (29497, "e38f9ebcd0f3ebcdec7fc8eabdcdaef93bb0df8ea12bee65224341c8183d8e17", (2049, 60000)),
}
HISTORY = tuple(Path(f"tmp/2026-11-29-mnist-ar-{trial}/protocol.json") for trial in ("main", "smoke-cpu"))
UNAVAILABLE_HISTORY = tuple(f"tmp/2026-11-29-mnist-ar-{trial}/protocol.json" for trial in ("smoke", "smoke-retry"))
SALT = b"2026-12-01-kmnist-independent-gray-readout-v1\x00"
SHAPE, FIT_PER_CLASS, DEV_PER_CLASS = (28, 28), 64, 12


def digest(path):
    with path.open("rb") as stream:
        return sha256(stream.read()).hexdigest()


def write_json(path, data):
    with path.open("x", encoding="utf-8") as file:
        json.dump(data, file, indent=2, ensure_ascii=False)
        file.write("\n")


def metadata(path):
    return json.loads(path.read_text(encoding="utf-8"))


def strict_idx(path, size, fingerprint, header):
    if path.stat().st_size != size or digest(path) != fingerprint:
        raise ValueError(f"Source does not match the admitted training distribution: {path.name}")
    leader = 4*len(header)
    data_size = int(np.prod(header[1:]))
    with gunzip(path, "rb") as input_stream:
        content = input_stream.read(leader + data_size + 1)
    if len(content) != leader+data_size or struct.unpack(f">{len(header)}I", content[:leader]) != header:
        raise ValueError(f"Unexpected IDX header or length: {path.name}")
    return np.frombuffer(content, offset=leader, dtype=np.uint8).reshape(header[1:])


def train_distribution(folder):
    images, labels = (strict_idx(folder / name, *spec) for name, spec in FILES.items())
    if not np.array_equal(np.bincount(labels, minlength=10), np.full(10, 6000)):
        raise ValueError("The admitted training labels must have the registered class counts")
    return images, labels


def historical_hashes(manifests=HISTORY):
    original_hashes, read = set(), {}
    for path in manifests:
        old = metadata(path)
        if tuple(old["shape"]) != SHAPE:
            raise ValueError(f"This historical roster has an incompatible original shape: {path}")
        lists = {role: entries["sha256"] for role, entries in old["splits"].items()}
        if any(not re.fullmatch(r"[0-9a-f]{64}", value) for group in lists.values() for value in group):
            raise ValueError(f"A historical fingerprint does not name an original image: {path}")
        original_hashes.update(value for group in lists.values() for value in group)
        read[path.as_posix()] = {"sha256": digest(path), "counts": {role: len(entries) for role, entries in lists.items()}}
    return original_hashes, read


def deterministic_roles(images, labels, deny, *, fit=FIT_PER_CLASS, dev=DEV_PER_CLASS, classes=range(10)):
    if (images.ndim != 3 or images.dtype != np.uint8 or images.shape[1:] != SHAPE or labels.ndim != 1
            or labels.dtype.kind not in "iu" or len(images) != len(labels) or fit < 1 or dev < 1):
        raise ValueError("Original image and label arrays violate the declared shape/identity contract")
    buckets = {int(label): [] for label in classes}
    if not set(map(int, np.unique(labels))) <= buckets.keys():
        raise ValueError("Unexpected class in the admitted original labels")
    fingerprints = [sha256(row.tobytes()).hexdigest() for row in images]
    collisions = Counter(fingerprints)
    rejected = Counter()
    for index, (fingerprint, label) in enumerate(zip(fingerprints, labels, strict=True)):
        if collisions[fingerprint] > 1:
            rejected["duplicate_source_rows"] += 1
        elif fingerprint in deny:
            rejected["historical_overlap_rows"] += 1
        else:
            buckets[int(label)].append((sha256(SALT + bytes.fromhex(fingerprint)).digest(), index, fingerprint))
    groups = {role: [] for role in ("train", "dev")}
    eligible_classes = {}
    for label, items in sorted(buckets.items()):
        ordered = sorted(items)
        eligible_classes[label] = len(ordered)
        if len(ordered) < fit + dev:
            raise ValueError(f"Class {label} has insufficient independently usable images")
        for role, chosen in (("train", ordered[:fit]), ("dev", ordered[fit:fit+dev])):
            groups[role].extend(dict(index=k, label=label, sha256=h) for _, k, h in chosen)
    separated = [{image["sha256"] for image in groups[key]} for key in ("train", "dev")]
    if separated[0] & separated[1] or (separated[0] | separated[1]) & deny:
        raise ValueError("Prior use or cross-role original-image overlap")
    return groups, dict(rows=len(images), source_duplicate_rows=sum(v for v in collisions.values() if v > 1),
                        source_duplicate_groups=sum(v > 1 for v in collisions.values()),
                        original_history_overlap=sum(h in deny for h in fingerprints),
                        eligible_per_class=eligible_classes, rejection_counts=dict(rejected))


def admit(run):
    images, labels = train_distribution(run / "kmnist")
    deny, read = historical_hashes()
    roles, audit = deterministic_roles(images, labels, deny)
    write_json(run / "source-admission.json", dict(dataset="KMNIST official training distribution", role="nonterminal development",
               published_description=SOURCE_INFO, download_base=SOURCE_URL, independent_checksum_source=SOURCE_CHECKSUMS,
               license=LICENCE, attribution=ATTRIBUTION, ordering_salt=SALT[:-1].decode(), historical_identity_manifests=read,
               known_prior_original_hashes=len(deny), source_artifacts={key: val[1] for key, val in FILES.items()},
               unavailable_historical_manifests=UNAVAILABLE_HISTORY,
               audit=audit, roles=roles))
    print(audit, {role: len(entries) for role, entries in roles.items()}, flush=True)


def open_roles(run, *, witness=None):
    images, labels = train_distribution(run / "kmnist")
    signed = metadata(run / "source-admission.json")
    deny, manifest = historical_hashes()
    actual, counters = deterministic_roles(images, labels, deny)
    if actual != signed["roles"] or manifest != signed["historical_identity_manifests"]:
        raise ValueError("The frozen original-image roles changed")
    if counters["rows"] != signed["audit"]["rows"]:
        raise ValueError("The frozen identity accounting changed")
    if witness is not None:
        reviewed = metadata(witness)
        if {key: reviewed[key] for key in actual} != actual or reviewed["training_gz_sha256"] != signed["source_artifacts"]:
            raise ValueError("Independent source admission does not match the frozen roles")
    selected = {role: images[[entry["index"] for entry in part]].reshape(-1, 784) for role, part in actual.items()}
    return selected, actual


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=RUN)
    args = parser.parse_args()
    admit(args.run)
