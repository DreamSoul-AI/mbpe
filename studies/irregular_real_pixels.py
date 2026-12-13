"""Freeze already exposed real pixels and generate public masks from source IDs."""

from hashlib import sha256
from itertools import zip_longest
from pathlib import Path
import struct

import numpy as np

import irregular_domain_codec as codec
import irregular_domain_study as study


RUN = Path("tmp/2026-11-30-irregular-real/balanced")
CIFAR = Path("tmp/2026-11-30-cifar10-real-history")
CIFAR_ROLES = Path("tmp/2026-11-30-cifar10-window-loss/roles.json")
CIFAR_LOCK = Path("tmp/2026-11-30-cifar10-window-coverage/locked.json")
MNIST_ROLES = Path("tmp/2026-11-30-external-window-mnist/source-roles.json")
MNIST_ORIGINAL = Path("tmp/2026-11-29-mnist-ar-main/protocol.json")
SHAPES = {"cifar10": (32, 32, 3), "mnist": (28, 28, 1)}
COUNTS = {"fit": 64, "calibration": 32, "development": 96}
FAMILIES = ("rectangle", "hole", "sparse20")
CONTROL = "connected20"
SEED = 781401


def interleave_classes(indices, identities):
    groups = {label: [] for label in range(10)}
    for index in indices:
        groups[identities[index]["label"]].append(index)
    if not all(groups.values()):
        raise ValueError("an eligible CIFAR source is missing a class")
    return [index for step in zip_longest(*groups.values()) for index in step if index is not None]


def cifar_roles(remainder=False):
    protocol = study.read(CIFAR / "protocol.json")
    roles, lock = study.read(CIFAR_ROLES), study.read(CIFAR_LOCK)
    select, sealed = roles["selection_rows"], roles["evaluation_rows"]
    if not (select == lock["selected_rows"] and len(select) == 400 and len(sealed) == lock["locked_evaluation_images"] == 600
            and set(select).isdisjoint(sealed) and set(select + sealed) == set(range(1000))):
        raise ValueError("the CIFAR development eligibility records disagree")
    identities = {role: study.read(study.checked(CIFAR / f"{role}-identities.json",
                                                   protocol["sha256"][f"{role}-identities.json"]))
                  for role in ("fit", "dev")}
    fit_hashes = [row["sha256"] for row in identities["fit"]]
    dev_hashes = [row["sha256"] for row in identities["dev"]]
    if (roles["role_sha256"]["fit"] != fit_hashes
            or roles["role_sha256"]["select"] != [dev_hashes[i] for i in select]
            or roles["role_sha256"]["eval"] != [dev_hashes[i] for i in sealed]
            or len(set(fit_hashes + dev_hashes)) != 7000):
        raise ValueError("CIFAR role hashes or exclusion do not match")
    dev_order = interleave_classes(select, identities["dev"])
    if remainder:
        choices = (("development", "dev", dev_order[96:]),)
    else:
        fit_order = interleave_classes(range(6000), identities["fit"])
        choices = (("fit", "fit", fit_order[:64]), ("calibration", "fit", fit_order[64:96]),
                   ("development", "dev", dev_order[:96]))
    for role, source, indices in choices:
        path = CIFAR / f"{source}-bytes.npy"
        # The development file also contains excluded rows. Verify selected rows only.
        if source == "fit":
            study.checked(path, protocol["sha256"][path.name])
        with path.open("rb", buffering=0) as stream:
            readers = {(1, 0): np.lib.format.read_array_header_1_0, (2, 0): np.lib.format.read_array_header_2_0}
            read_header = readers.get(np.lib.format.read_magic(stream))
            if read_header is None:
                raise ValueError("unexpected CIFAR array header version")
            shape, fortran, dtype = read_header(stream)
            if dtype != np.uint8 or fortran or shape != (len(identities[source]), 3072):
                raise ValueError("unexpected CIFAR pixel array layout")
            origin = stream.tell()
            for index in indices:
                item = identities[source][index]
                stream.seek(origin + index*3072)
                tile_order = np.frombuffer(stream.read(3072), dtype=np.uint8)
                raw = tile_order.reshape(16, 16, 2, 2, 3).transpose(0, 2, 1, 3, 4).reshape(32, 32, 3)
                source_id = (item["batch"] - 1) * 10000 + item["index"]
                yield role, {"id": source_id, "cache_row": index, **item}, raw


def mnist_roles(remainder=False):
    protocol, eligible = study.read(MNIST_ORIGINAL), study.read(MNIST_ROLES)
    if study.digest(MNIST_ORIGINAL) != eligible["roles_sha256"] or protocol["idx_sha256"] != eligible["source_sha256"]:
        raise ValueError("the MNIST role receipts disagree")
    roles = eligible["source_indices"]
    index_hash = {name: dict(zip(protocol["splits"][name]["indices"], protocol["splits"][name]["sha256"], strict=True))
                  for name in ("train", "dev", "final", "vocab")}
    final = set(index_hash["final"])
    for name in ("train", "dev"):
        if len(roles[name]) != eligible[name] or not set(roles[name]) <= index_hash[name].keys() or not final.isdisjoint(roles[name]):
            raise ValueError("the MNIST source includes an unregistered or excluded row")
    if not set(roles["train"]).isdisjoint(roles["dev"]):
        raise ValueError("MNIST fit and development identities overlap")
    choices = (("development", "dev", roles["dev"][96:]),) if remainder else (
        ("fit", "train", roles["train"][:64]), ("calibration", "train", roles["train"][64:96]),
        ("development", "dev", roles["dev"][:96]))
    with Path(protocol["idx"]).open("rb", buffering=0) as dataset:
        if struct.unpack(">4I", dataset.read(16)) != (2051, 60000, 28, 28):
            raise ValueError("unexpected MNIST training source header")
        for role, source, indices in choices:
            for index in indices:
                dataset.seek(16 + 784 * index)
                raw = np.frombuffer(dataset.read(784), dtype=np.uint8).reshape(28, 28, 1)
                yield role, {"id": index, "sha256": index_hash[source][index]}, raw


def support(dataset, source_id, family):
    height, width, _ = SHAPES[dataset]
    family_index = (*FAMILIES, CONTROL).index(family)
    rng = np.random.default_rng(np.random.SeedSequence((SEED, tuple(SHAPES).index(dataset), source_id, family_index)))
    if family == "rectangle":
        h, w = (int(rng.integers(size // 2, size * 7 // 8 + 1)) for size in (height, width))
        y, x = int(rng.integers(height - h + 1)), int(rng.integers(width - w + 1))
        mask = np.zeros((height, width), dtype=np.uint8)
        mask[y:y+h, x:x+w] = 1
    elif family == "hole":
        h, w = (int(rng.integers(size // 3, size // 2 + 1)) for size in (height, width))
        y, x = int(rng.integers(2, height - h - 1)), int(rng.integers(2, width - w - 1))
        mask = np.ones((height, width), dtype=np.uint8)
        mask[y:y+h, x:x+w] = 0
    else:
        count = (height * width + 4) // 5
        mask = np.zeros((height, width), dtype=np.uint8)
        if family == "sparse20":
            mask.flat[rng.choice(height * width, count, replace=False)] = 1
        else:
            w = (width + 1) // 2
            h = (count + w - 1) // w
            y, x = int(rng.integers(height - h + 1)), int(rng.integers(width - w + 1))
            mask[y:y+h-1, x:x+w] = 1
            mask[y+h-1, x:x + count - (h-1)*w] = 1
    return mask.ravel()


def freeze(run, remainder=False):
    parent = run / "protocol.json"
    if remainder:
        reference = study.read(parent)
        for path, expected in reference["registered_receipts"].items():
            study.checked(Path(path), expected)
        run = run / "remainder"
    if (run / "protocol.json").exists():
        raise FileExistsError(run / "protocol.json")
    start = study.utc()
    run.mkdir(parents=True, exist_ok=True)
    assets = {}
    for dataset, source in (("cifar10", cifar_roles), ("mnist", mnist_roles)):
        counts = {"development": 304 if dataset == "cifar10" else 96} if remainder else COUNTS
        rows = {role: [] for role in counts}
        arrays = {role: [] for role in counts}
        hashes, ids = set(), set()
        if remainder:
            identity_file = parent.parent / f"{dataset}-identities.json"
            previous = study.read(study.checked(identity_file, reference["assets"][identity_file.name]))
            hashes.update(item["sha256"] for row in previous.values() for item in row)
            ids.update(item["id"] for row in previous.values() for item in row)
        for role, identity, image in source(remainder):
            if (sha256(image.tobytes()).hexdigest() != identity["sha256"] or identity["sha256"] in hashes
                    or identity["id"] in ids):
                raise ValueError("image identity or position changed")
            hashes.add(identity["sha256"])
            ids.add(identity["id"])
            rows[role].append(identity)
            arrays[role].append(image.copy())
        if {role: len(rows[role]) for role in rows} != counts:
            raise ValueError("unexpected frozen role dimensions")
        identity_file = run / f"{dataset}-identities.json"
        study.save(identity_file, rows)
        assets[identity_file.name] = study.digest(identity_file)
        for role in rows:
            path = run / f"{dataset}-{role}.npz"
            masks = [[support(dataset, item["id"], family) for family in (*FAMILIES, CONTROL)] for item in rows[role]]
            with path.open("xb") as stream:
                np.savez_compressed(stream, images=np.stack(arrays[role]), masks=np.asarray(masks, dtype=np.uint8))
            assets[path.name] = study.digest(path)
    receipts = (CIFAR/"protocol.json", CIFAR_ROLES, CIFAR_LOCK, MNIST_ROLES, MNIST_ORIGINAL)
    counts_by_role = {"cifar10": {"development": 304}, "mnist": {"development": 96}} if remainder else COUNTS
    study.save(run / "protocol.json", dict(start_utc=start, end_utc=study.utc(), seed=SEED, families=FAMILIES,
                control=CONTROL, shapes=SHAPES, counts=counts_by_role, prefix_percents=(25, 50, 75),
                primary_protocol_sha256=study.digest(parent) if remainder else None,
                cifar_order="eligible source order within each class, then round-robin from 0 to 9",
                registered_receipts={path.as_posix(): study.digest(path) for path in receipts}, assets=assets))


def frozen(run, dataset, role):
    protocol = study.read(run / "protocol.json")
    name = run / f"{dataset}-{role}.npz"
    identity = run / f"{dataset}-identities.json"
    with np.load(study.checked(name, protocol["assets"][name.name]), allow_pickle=False) as source:
        images, masks = source["images"], source["masks"]
    rows = study.read(study.checked(identity, protocol["assets"][identity.name]))[role]
    return images, masks, rows


def snapshot(mask, percent):
    points = np.flatnonzero(mask)
    cut = len(points) * percent // 100
    target = int(points[cut]) if percent < 100 else None
    states = mask.copy()
    states[points[:cut]] = codec.OBSERVED
    return states.tobytes(), target


def grids(image, states):
    height, width, channels = image.shape
    visible = np.frombuffer(states, dtype=np.uint8) == codec.OBSERVED
    return tuple(codec.Grid(height, width, states, tuple(map(int, plane.ravel()[visible])))
                 for plane in image.transpose(2, 0, 1))
