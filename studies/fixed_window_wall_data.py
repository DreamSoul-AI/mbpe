"""Freeze the already admitted image identities, targets, and shared initial weights."""

from hashlib import sha256
from pathlib import Path
import struct

import numpy as np
import torch

import cifar10_rgb_cold_check as rgb_check
import cifar10_window_loss_rules as rgb_rules
import external_window_mnist as mnist
import irregular_real_pixels as source
import mnist_window_cold_codec as mono
import mnist_window_vocab_attribution as local_vocab
import irregular_domain_study as files


RUN = Path("tmp/2026-11-30-fixed-wall")
BATCH, CHUNK, WINDOW = 8, 1024, 192
DATASETS = ("cifar", "mnist")
SEEDS = (291171, 291172)
BUDGETS = (20, 55)
KEYS = ("rows", "cuts", "labels")
ORDER = (("cifar", 291171, "raw"), ("cifar", 291171, "native"),
         ("mnist", 291171, "native"), ("mnist", 291171, "raw"),
         ("mnist", 291172, "raw"), ("mnist", 291172, "native"),
         ("cifar", 291172, "native"), ("cifar", 291172, "raw"))
RGB_ROOT = rgb_check.rgb.PRIOR
SOURCES = {"cifar": source.CIFAR, "mnist": mnist.RUN}


def digest(path):
    with path.open("rb") as stream:
        result = sha256()
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            result.update(chunk)
        return result.hexdigest()


def check_path(path, expected):
    if digest(path) != expected:
        raise ValueError(f"The registered asset changed: {path}")
    return path


def fields(path, keys):
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in keys}


def write_arrays(path, **maps):
    with path.open("xb") as stream:
        np.savez(stream, **maps)


def read_rgb(path, selected, identities):
    result = []
    with path.open("rb", buffering=0) as stream:
        if np.lib.format.read_magic(stream) != (1, 0):
            raise ValueError("Unexpected registered RGB source header")
        shape, fortran, dtype = np.lib.format.read_array_header_1_0(stream)
        if shape != (len(identities), 3072) or fortran or dtype != np.uint8:
            raise ValueError("The RGB cache shape or byte order changed")
        origin = stream.tell()
        for row in selected:
            stream.seek(origin+int(row)*3072)
            tiled = np.frombuffer(stream.read(3072), dtype=np.uint8)
            hwc = tiled.reshape(16,16,2,2,3).transpose(0,2,1,3,4).reshape(32,32,3)
            if sha256(hwc.tobytes()).hexdigest() != identities[row]["sha256"]:
                raise ValueError("A registered RGB image failed its original-byte identity")
            result.append(tiled)
    return np.stack(result)


def cifar_inputs():
    protocol = files.read(source.CIFAR/"protocol.json")
    identities = {role: files.read(check_path(source.CIFAR/f"{role}-identities.json",
                                                protocol["sha256"][f"{role}-identities.json"]))
                  for role in ("fit", "dev")}
    roles, locked = files.read(source.CIFAR_ROLES), files.read(source.CIFAR_LOCK)
    fit_hashes, dev_hashes = ([row["sha256"] for row in identities[role]] for role in ("fit","dev"))
    selection, sealed = roles["selection_rows"], roles["evaluation_rows"]
    if (selection != locked["selected_rows"] or len(selection) != 400 or len(sealed) != 600
            or set(selection) & set(sealed) or len(set(fit_hashes + dev_hashes)) != 7000):
        raise ValueError("The CIFAR role and seal records disagree")
    if roles["role_sha256"] != {"fit": fit_hashes, "select": [dev_hashes[i] for i in selection],
                                "eval": [dev_hashes[i] for i in sealed]}:
        raise ValueError("A fitted or held-out image fingerprint moved")
    account = files.read(RGB_ROOT/"dense-account-050.json")
    roster = np.array(sorted(account["owners"]), dtype=np.int64)
    if len(roster) != 50 or len(np.unique(roster)) != 50 or not set(roster) <= set(selection):
        raise ValueError("The dense panel contains a locked or unknown image")
    archive = check_path(RGB_ROOT/"dense-group-050.npz", account["score_sha256"])
    development = fields(archive, KEYS)
    if not np.array_equal(np.unique(development["rows"]), roster):
        raise ValueError("The dense labels use different images")
    dev = read_rgb(source.CIFAR/"dev-bytes.npy", roster, identities["dev"])
    keep = (development["cuts"] - development["rows"]) % 16 == 0
    development = {key: values[keep] for key, values in development.items()}
    development["rows"] = np.searchsorted(roster, development["rows"])
    development["cross"], development["strong"] = rgb_rules.edge_flags(dev, development["rows"], development["cuts"])
    fit_path = check_path(source.CIFAR/"fit-bytes.npy", protocol["sha256"]["fit-bytes.npy"])
    fit = np.load(fit_path, allow_pickle=False)
    if fit.shape != (6000, 3072) or fit.dtype != np.uint8:
        raise ValueError("The registered RGB learning panel changed shape")
    schedules = {}
    for seed in SEEDS:
        name = f"train-{seed}.npz"
        track = fields(check_path(source.CIFAR/name, protocol["sha256"][name]), KEYS[:2])
        track["labels"] = fit[track["rows"], track["cuts"]]
        schedules[seed] = track
    role_ids = {"fit": identities["fit"], "dev": [identities["dev"][i] | {"cache_row": int(i)} for i in roster]}
    return fit, dev, schedules, development, role_ids


def mnist_inputs():
    roles, historical = files.read(source.MNIST_ROLES), files.read(source.MNIST_ORIGINAL)
    smoke_path = mnist.SMOKE_ROLES
    smoke = files.read(smoke_path)
    check_path(source.MNIST_ORIGINAL, roles["roles_sha256"])
    check_path(smoke_path, roles["smoke_roles_sha256"])
    if historical["idx_sha256"] != roles["source_sha256"] or smoke["idx_sha256"] != roles["source_sha256"]:
        raise ValueError("MNIST source receipts disagree")
    excluded = [item["splits"]["final"] for item in (historical, smoke)]
    forbidden_rows = set().union(*(item["indices"] for item in excluded))
    forbidden_sha = set().union(*(item["sha256"] for item in excluded))
    order = mnist.tiled(4)[0]
    panels, identities = {}, {}
    with Path(historical["idx"]).open("rb", buffering=0) as stream:
        if struct.unpack(">4I", stream.read(16)) != (2051, 60000, 28, 28):
            raise ValueError("The registered MNIST training source changed")
        for role, n in (("train", 8190), ("dev", 192)):
            receipt = historical["splits"][role]
            expected = dict(zip(receipt["indices"], receipt["sha256"], strict=True))
            indices = roles["source_indices"][role]
            if (len(indices) != n or len(set(indices)) != n or set(indices) & forbidden_rows):
                raise ValueError("A MNIST role attempts to use an excluded or repeated image")
            panel = np.empty((n, len(order)), dtype=np.uint8)
            identities[role] = []
            for local, index in enumerate(indices):
                required = expected[index]
                if required in forbidden_sha:
                    raise ValueError("An MNIST image fingerprint is held out")
                stream.seek(16+784*index)
                content = stream.read(784)
                if sha256(content).hexdigest() != required:
                    raise ValueError("A registered MNIST image failed its original-byte identity")
                panel[local] = np.frombuffer(content, dtype=np.uint8)[order]
                identities[role].append({"id": index, "sha256": required})
            panels[role] = panel
    protocol = files.read(mnist.RUN/"protocol.json")
    archive = protocol["files"]
    data = fields(check_path(mnist.RUN/"4-dev-raw.npz", archive["4-dev-raw.npz"]), KEYS)
    flags = fields(check_path(mnist.RUN/"dev-flags-4.npz", archive["dev-flags-4.npz"]), ("cross","strong"))
    for key, flag in flags.items():
        data[key] = flag
    take = (np.arange(len(data["rows"])) - data["rows"]) % 12 == 0
    development = {key: field[take] for key, field in data.items()}
    schedules = {}
    for seed in SEEDS:
        name = f"4-fit-{seed}-raw.npz"
        schedules[seed] = fields(check_path(mnist.RUN/name, archive[name]), KEYS)
    return panels["train"], panels["dev"], schedules, development, {"fit": identities["train"], "dev": identities["dev"]}


def initial_paths(dataset, seed):
    if dataset == "cifar":
        return [(RGB_ROOT, RGB_ROOT/f"{arm}-{seed}"/"initial.pt") for arm in ("raw", "diff")]
    return [(mnist.RUN, mnist.RUN/f"4-{seed}-{arm}"/"step-0.pt") for arm in ("raw", "diff")]


def read_shared_initial(dataset, seed):
    states = []
    for folder, path in initial_paths(dataset, seed):
        manifest = files.read(folder/"artifact-sha256.json")
        states.append(torch.load(check_path(path, manifest[path.as_posix()]), weights_only=True))
    first, second = states
    if first.keys() != second.keys() or any(not torch.equal(first[key], second[key]) for key in first):
        raise ValueError("Historical raw and BPE did not share exactly the same initial tensors")
    return first


def check_metadata(meta, image, target_count, unique=False):
    rows, cuts, labels = (meta[key] for key in KEYS)
    if (rows.shape != (target_count,) or any(row.shape != rows.shape for row in (cuts,labels))
            or len(rows) % BATCH or rows.min() < 0 or rows.max() >= len(image)
            or cuts.min() < WINDOW or cuts.max() >= image.shape[1]):
        raise ValueError("The registered training or scoring schedule changed")
    np.testing.assert_array_equal(image[rows, cuts], labels)
    if unique and len(set(zip(rows, cuts))) != target_count:
        raise ValueError("A development target was duplicated")


def seal_encoders():
    gate = files.read(rgb_check.rgb.RUN/"gate.json")
    if gate["sources"] != rgb_check.source_files(rgb_check.rgb.RUN):
        raise ValueError("RGB cold-path provenance diverged")
    mfolder = mono.RUN
    mgate = files.read(mfolder/"gate.json")
    mpaths = {mfolder/mono.LIBRARY: "library_sha256", Path(mono.__file__): "codec_code_sha256",
              Path(mono.__file__).with_name("mnist_window_cold_kernel.c"): "kernel_source_sha256"}
    for path, key in mpaths.items():
        check_path(path, mgate[key])
    rgb_check.registered_dictionary()
    local_vocab.get_codec(local_vocab.RUN, "mnist")
    return {path.as_posix(): digest(path) for path in
            (rgb_check.rgb.RUN/"gate.json", mfolder/"gate.json", local_vocab.RUN/"gate.json",
             local_vocab.RUN/"mnist-bpe.json", rgb_check.codecs.previous.PREDICTOR_RUN/"predictor-bpe.json",
             rgb_check.rgb.RUN/rgb_check.rgb.LIBRARY, mfolder/mono.LIBRARY)}


def prepare(run):
    run.mkdir(exist_ok=True, parents=True)
    started = files.utc()
    inputs = {}
    encoders = seal_encoders()
    for name, supplier, expected_train, expected_dev in (("cifar",cifar_inputs,32000,8400),
                                                         ("mnist",mnist_inputs,64000,9216)):
        path = run/name
        path.mkdir()
        train, development, schedules, scoring, identities = supplier()
        if {item["sha256"] for item in identities["dev"]} & {item["sha256"] for item in identities["fit"]}:
            raise ValueError("Fit and scoring images overlap by raw hash")
        check_metadata(scoring, development, expected_dev, unique=True)
        if not all(int(scoring[k].sum()) for k in ("cross","strong")):
            raise ValueError("At least one registered scoring subset is empty")
        np.save(path/"fit-images.npy", train, allow_pickle=False)
        np.save(path/"dev-images.npy", development, allow_pickle=False)
        write_arrays(path/"dev.npz", **scoring)
        files.save(path/"identities.json", identities)
        for seed in SEEDS:
            track = schedules[seed]
            check_metadata(track, train, expected_train)
            if len(track["rows"]) % CHUNK:
                # The registered order resets at its epoch even when the last input block is short.
                if len(track["rows"]) % BATCH:
                    raise ValueError("A data epoch would split a model update")
            write_arrays(path/f"train-{seed}.npz", **track)
            torch.save(read_shared_initial(name, seed), path/f"initial-{seed}.pt")
        inputs[name] = dict(source_images={"fit":len(train),"dev":len(development)}, train_epoch=expected_train,
                            dev_targets=expected_dev, cross=int(scoring["cross"].sum()), strong=int(scoring["strong"].sum()),
                            assets={p.name:digest(p) for p in path.iterdir() if p.is_file()})
    files.save(run/"protocol.json", dict(start_utc=started, end_utc=files.utc(), budget_s=BUDGETS, roles=inputs,
               batch=BATCH, window=WINDOW, chunk=CHUNK, seeds=SEEDS, order=ORDER, learning_rate=.001, encoder_sources=encoders))
