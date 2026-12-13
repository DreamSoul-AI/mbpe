"""Prepare the missing original-byte BPE cell under the existing window contract."""

import argparse
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

import cifar10_vq_tail_predictor as cifar_origin
import generic_window_data as inputs


RUN = Path("tmp/2026-11-30-raw-bpe-factor")
OLD = inputs.RUN
DATA = inputs.DATA
WINDOW, TAIL, BATCH, PAD = inputs.WINDOW, inputs.TAIL, inputs.BATCH, inputs.PAD
CODECS = inputs.prior.CODECS
VOCAB = CODECS.vq
ROLES = ("dev", *(f"train-{seed}" for seed in DATA.SEEDS))


def prior_manifest(old):
    path = old / "artifact-sha256.json"
    receipts = DATA.files.read(path)
    for script in ("generic_window_data", "generic_window_head", "generic_window_eval"):
        key = f"studies/{script}.py"
        DATA.check_path(Path(key), receipts[key])
    return path, receipts


def fit_corpus(previous, name):
    location, protocol, _ = inputs.source(previous)
    if name == "cifar":
        tail = cifar_origin.tail
        settings = tail.source_settings()
        path = tail.ar.verify(tail.SOURCE, "pixels.npz", settings)
        with np.load(path, allow_pickle=False) as historic:
            original = historic["fit"]
        train, _ = inputs.prior.frozen_inputs(name, ROLES[1], location, protocol)
        dev, _ = inputs.prior.frozen_inputs(name, "dev", location, protocol)
        fingerprint = lambda rows: {sha256(row.tobytes()).hexdigest() for row in rows}
        old_images = fingerprint(original)
        if original.shape != (1000, 3072) or len(old_images) != 1000 or not old_images <= fingerprint(train):
            raise ValueError("The historic vocabulary images must all belong to the registered fit roster")
        if old_images & fingerprint(dev):
            raise ValueError("A source of the BPE fitting vocabulary is also present in development scoring")
        history = tail.ar.verify(tail.SOURCE, "raw-bpe.json", settings)
        details = dict(kind="complete scanned fit images", fit_source=path.as_posix(), role="fit",
                       source_sha256=DATA.digest(path), image_count=len(old_images), scoring_overlap=0,
                       historical_raw_table=history.as_posix(), historical_raw_sha256=DATA.digest(history))
    else:
        earlier = DATA.local_vocab
        sample = earlier.prior_data("fit-291171", "raw")
        current, streams, _ = inputs.panel(previous, name, ROLES[1])
        for key in DATA.KEYS:
            np.testing.assert_array_equal(current[key], sample[key])
        np.testing.assert_array_equal(streams["raw"], sample["ids"])
        original = sample["ids"][:, :WINDOW - TAIL].astype(np.uint8)
        if original.shape != (64000, 96):
            raise ValueError("The existing difference vocabulary used a different fitting panel")
        role_path = location / name / "identities.json"
        identity_sha = protocol["roles"][name]["assets"][role_path.name]
        identities = DATA.files.read(DATA.check_path(role_path, identity_sha))
        fit_rows = np.unique(sample["rows"])
        owners = {identities["fit"][row]["sha256"] for row in fit_rows}
        if len(owners) != len(fit_rows) or owners & {item["sha256"] for item in identities["dev"]}:
            raise ValueError("An MNIST vocabulary image is repeated or also present in development")
        path = earlier.PRIOR / "4-fit-291171-raw.npz"
        details = dict(kind="independent earlier observed windows", fit_source=path.as_posix(),
                       source_sha256=DATA.digest(path), role="4-fit-291171-raw", scoring_overlap=0,
                       image_count=len(owners), original_role_sha256=identity_sha)
    return original, {**details, "sequences": len(original), "original_bytes": original.size}


def direct_codec(tokenizer):
    remap, dictionary = VOCAB.token_table(tokenizer, VOCAB.RESIDUAL_FIRST, VOCAB.RESIDUAL_MERGE)
    raw_id = np.where(remap < VOCAB.RESIDUAL_MERGE, remap - VOCAB.RESIDUAL_FIRST, remap).astype(np.uint16)
    if (len(set(raw_id)) != 1280 or not set(range(256)) <= set(raw_id)
            or any(dictionary[byte + VOCAB.RESIDUAL_FIRST] != bytes([byte]) for byte in range(256))):
        raise ValueError("Direct BPE must preserve the full literal alphabet and 1024 actual merges")
    return CODECS.Codec(tokenizer, raw_id, dictionary)


def exact_words(codec):
    return {**{i: bytes([i]) for i in range(256)},
            **{slot: word for slot, word in codec.words.items() if len(word) > 1}}


def pack(codec, observed):
    early = VOCAB.bpe_encode(codec.tokenizer, codec.remap, observed[:, :WINDOW - TAIL])
    widths = np.fromiter((len(row) + TAIL for row in early), dtype=np.int16, count=len(observed))
    if np.any((widths <= TAIL) | (widths > WINDOW)):
        raise ValueError("An early prefix of 96 bytes must produce one to 96 words")
    ids = np.full((len(observed), WINDOW), PAD, dtype=np.uint16)
    for i, left in enumerate(early):
        n = len(left)
        ids[i, :n] = left
        ids[i, n:n + TAIL] = observed[i, -TAIL:]
    return ids, widths


def decode(ids, widths, words):
    starts = widths - TAIL
    owned = np.arange(ids.shape[1])[None, :] < widths[:, None]
    if not np.array_equal(owned, ids != PAD):
        raise ValueError("A direct code contains a non-trailing pad")
    sizes = np.zeros(PAD + 1, dtype=np.int16)
    for token, word in words.items():
        sizes[token] = len(word)
    older = np.arange(ids.shape[1])[None, :] < starts[:, None]
    if np.any(((sizes[ids] * older).sum(1) != WINDOW - TAIL) | np.any(older & (sizes[ids] == 0), axis=1)):
        raise ValueError("An earlier word crosses the exact raw-byte fence")
    early = [row[:n] for row, n in zip(ids, starts, strict=True)]
    pixels = CODECS.expand_all(early, words, WINDOW - TAIL)
    tail = ids[np.arange(len(ids))[:, None], starts[:, None] + np.arange(TAIL)]
    if np.any(tail >= 256):
        raise ValueError("The final 96 positions must carry literal observed bytes")
    return np.concatenate((pixels, tail.astype(np.uint8)), axis=1)


def build_role(run, previous, name, role, codec, covered):
    location, protocol, _ = inputs.source(previous)
    meta, prior, _ = inputs.panel(previous, name, role)
    images, reference = inputs.prior.frozen_inputs(name, role, location, protocol)
    for key in meta:
        np.testing.assert_array_equal(meta[key], reference[key])
    DATA.check_metadata(meta, images, len(meta["rows"]), unique=role == "dev")
    rows, cuts = (meta[key] for key in DATA.KEYS[:2])
    all_ids = np.empty((len(rows), WINDOW), dtype=np.uint16)
    all_lengths = np.empty(len(rows), dtype=np.int16)
    words = exact_words(codec)
    for begin in range(0, len(rows), DATA.CHUNK):
        batch = slice(begin, begin + DATA.CHUNK)
        seen = CODECS.windows(images, rows[batch], cuts[batch])
        np.testing.assert_array_equal(seen, prior["raw"][batch])
        all_ids[batch], all_lengths[batch] = pack(codec, seen)
        np.testing.assert_array_equal(decode(all_ids[batch], all_lengths[batch], words), seen)

    group_widths = all_lengths.reshape(-1, BATCH).max(1)
    first = np.unique(group_widths, return_index=True)[1]
    positions = (first[:, None] * BATCH + np.arange(BATCH)).flatten()
    cropped = images[rows[positions]].copy()
    test_cuts = cuts[positions]
    axis = np.arange(cropped.shape[1])[None, :]
    cropped[(axis < (test_cuts - WINDOW)[:, None]) | (axis >= test_cuts[:, None])] ^= np.uint8(255)
    recut, lengths = pack(codec, CODECS.windows(cropped, np.arange(len(test_cuts)), test_cuts))
    np.testing.assert_array_equal(recut, all_ids[positions])
    np.testing.assert_array_equal(lengths, all_lengths[positions])
    path = run / f"{name}-{role}.npz"
    DATA.write_arrays(path, **meta, ids=all_ids, lengths=all_lengths)
    return dict(sha256=DATA.digest(path), previous_packet_sha256=covered["roles"][f"{name}-{role}"]["archive_sha256"],
                cost=inputs.positions(all_ids), proved_future_and_before_window=len(positions))


def prepare(run, old):
    run.mkdir(parents=True, exist_ok=True)
    if (run / "inputs.json").exists():
        raise FileExistsError(run / "inputs.json")
    manifest, _ = prior_manifest(old)
    previous, covered = inputs.qualified(old)
    tables, boards = {}, {}
    for name in DATA.DATASETS:
        corpus, details = fit_corpus(previous, name)
        path = run / f"{name}-raw-bpe.json"
        tokenizer = VOCAB.fit_vocab(corpus, path)
        codec = direct_codec(tokenizer)
        if name == "cifar":
            historical = Tokenizer.from_file(details["historical_raw_table"])
            old_merges = DATA.files.read(Path(details["historical_raw_table"]))["model"]["merges"]
            details["same_historic_merged_expansions"] = set(historical.get_vocab()) == set(tokenizer.get_vocab())
            details["same_historic_merge_order"] = old_merges == DATA.files.read(path)["model"]["merges"]
        tables[name] = dict(corpus=details, sha256=DATA.digest(path), learned_rules=len(codec.words) - 256)
        for role in ROLES:
            key = f"{name}-{role}"
            boards[key] = build_role(run, previous, name, role, codec, covered)
            print(key, boards[key], flush=True)
    DATA.files.save(run / "inputs.json", dict(old=old.resolve().as_posix(), prior_manifest_sha256=DATA.digest(manifest),
                    old_inputs_sha256=DATA.digest(old / "inputs.json"), previous=previous.as_posix(), tables=tables, boards=boards,
                    utc=DATA.files.utc()))


def checked(run):
    gate = DATA.files.read(run / "inputs.json")
    old, prior = Path(gate["old"]), Path(gate["previous"])
    DATA.check_path(old / "inputs.json", gate["old_inputs_sha256"])
    DATA.check_path(old / "artifact-sha256.json", gate["prior_manifest_sha256"])
    return gate, old, prior


def case(run, name, role, gate):
    proof = gate["boards"][f"{name}-{role}"]
    archive = DATA.check_path(run / f"{name}-{role}.npz", proof["sha256"])
    with np.load(archive, allow_pickle=False) as items:
        return {key: items[key] for key in items.files}


def context(run, name, gate):
    path = DATA.check_path(run / f"{name}-raw-bpe.json", gate["tables"][name]["sha256"])
    codec = direct_codec(Tokenizer.from_file(str(path)))
    original = inputs.prior.context(name)
    if set(original.dictionary.words) != set(codec.words):
        raise ValueError("The shared model slots and parameter count changed")
    return replace(original, dictionary=codec)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=RUN)
    parser.add_argument("--old", type=Path, default=OLD)
    args = parser.parse_args()
    inputs.prior.HISTORY.configure_cpu()
    prepare(args.run, args.old)
