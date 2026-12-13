"""Reuse the physical raw-byte root table in a two-event BPE integer code."""

from argparse import ArgumentParser
from hashlib import sha256
from io import BytesIO
from math import log2
from pathlib import Path
from shutil import copyfile
from struct import Struct
from time import perf_counter
import zlib

import numpy as np
import psutil

import cifar10_causal_entropy as prior
from cifar10_ar_firstbyte import Range


ROOT = Path("tmp/2026-12-11-cifar-firstbyte-entropy")
BASELINE = prior.ROOT / "run-r01"
HEADER, OFFSET, RECORD = prior.HEADER, prior.OFFSET, prior.RECORD
EXTRA = Struct("<4s32sII")
AC, WIRE, MOSAIC = prior.AC, prior.WIRE, prior.MOSAIC
PIXELS = prior.PIXELS
ARMS = ("raw", "bpe", "firstbyte")
read, save, sha = prior.read, prior.save, prior.sha


class TwoEventModel:
    def __init__(self, root, words, counts):
        if len(counts) != len(words) or len(set(words)) != len(words) or not all(words):
            raise ValueError("Incorrect word or count support")
        if len(root.rows) != 257 or root.vocab != 256:
            raise ValueError("Root must be the 256-class physical context model")
        self.root, self.words = root.rows[:, :257], words
        self.first = [word[0] for word in words]
        self.groups = [[] for _ in range(256)]
        self.slots = []
        for token, first in enumerate(self.first):
            self.slots.append(len(self.groups[first]))
            self.groups[first].append(token)
        if not all(self.groups):
            raise ValueError("A raw first byte has no legal word")
        self.members = [[0, *np.cumsum(counts[group].astype(np.int64) + 1).tolist()]
                        for group in self.groups]


def make_extra(raw_side, counts, dictionary):
    packed = zlib.compress(np.asarray(counts, dtype="<u4").tobytes(), 9)
    return EXTRA.pack(b"MFS1", sha256(raw_side).digest(), len(packed), len(dictionary)) + packed + dictionary


def open_models(raw_side, extra):
    if len(extra) < EXTRA.size:
        raise ValueError("Missing first-byte side header")
    sign, root_hash, count_bytes, dictionary_bytes = EXTRA.unpack_from(extra)
    split = EXTRA.size + count_bytes
    if (sign != b"MFS1" or root_hash != sha256(raw_side).digest()
            or not count_bytes or not dictionary_bytes or len(extra) != split + dictionary_bytes):
        raise ValueError("Wrong root side or malformed first-byte side")
    packed = extra[EXTRA.size:split]
    try:
        raw_counts = zlib.decompress(packed)
        words, _ = AC.read_dictionary(extra[split:])
        root, _, raw_parts = prior.context.open_conditional(raw_side, "raw")
    except (ValueError, zlib.error) as exc:
        raise ValueError("Malformed first-byte count, dictionary or root table") from exc
    if len(words) != 1280 or len(raw_counts) != len(words) * 4 or zlib.compress(raw_counts, 9) != packed:
        raise ValueError("Noncanonical count packet or vocabulary size")
    counts = np.frombuffer(raw_counts, dtype="<u4")
    return (TwoEventModel(root, words, counts), counts,
            {"root_side_bytes": len(raw_side), "root_frequency_bytes": raw_parts["table_bytes"],
             "group_frequency_bytes": count_bytes, "dictionary_bytes": dictionary_bytes,
             "extra_header_bytes": EXTRA.size, "extra_bytes": len(extra),
             "standalone_side_bytes": len(raw_side) + len(extra)})


def transcode(model, *, tokens=None, payload=None, width=PIXELS, trace=None):
    if (tokens is None) == (payload is None):
        raise ValueError("Pass either a known token stream or a coded payload")
    coder = Range(payload)
    context = 256
    raw, result = bytearray(), []
    root_bits = member_bits = 0.0
    member_events = 0
    while len(raw) < width:
        given = None if tokens is None else int(tokens[len(result)])
        row = model.root[context]
        first = coder.event(row, None if given is None else model.first[given], total=int(row[-1]))
        root_bits += log2(int(row[-1]) / int(row[first + 1] - row[first]))
        group = model.groups[first]
        row = model.members[first]
        if len(group) == 1:
            slot = 0
        else:
            slot = coder.event(row, None if given is None else model.slots[given], total=row[-1])
            member_bits += log2(row[-1] / (row[slot + 1] - row[slot]))
            member_events += 1
        token = group[slot]
        if trace is not None:
            trace.append((len(raw), context, first, slot, token))
        word = model.words[token]
        if len(raw) + len(word) > width:
            raise ValueError("Decoded word crosses the RGB8 block end")
        raw.extend(word)
        context = word[-1]
        result.append(token)
    if tokens is not None and len(tokens) != len(result):
        raise ValueError("Extra source tokens beyond the RGB8 block")
    stats = {"root_bits": root_bits, "member_bits": member_bits,
             "root_events": len(result), "member_events": member_events,
             "singleton_events": len(result) - member_events}
    return bytes(raw), result, stats, coder.finish() if tokens is not None else None


def write_frames(path, extra, model, records):
    frames = []
    with path.open("xb") as stream:
        stream.write(HEADER.pack(b"MFB1", 0, 2, len(records), sha256(extra).digest()))
        stream.write(bytes(OFFSET.size * len(records)))
        for index, (i, identity, raw, tokens) in enumerate(records):
            reconstructed, _, stats, encoded = transcode(model, tokens=tokens)
            assert reconstructed == raw.tobytes()
            payload, bits = encoded
            frames.append(stats | {"offset": stream.tell(), "payload_bytes": len(payload),
                                   "bits": bits, "source_index": i, "rgb8_sha256": identity})
            stream.write(RECORD.pack(len(payload), bits, prior.crc32(raw, index)))
            stream.write(payload)
        stream.seek(HEADER.size)
        for frame in frames:
            stream.write(OFFSET.pack(frame["offset"]))
    return frames


class FirstBytePacket:
    def __init__(self, stream, extra, model):
        self.stream, self.model = stream, model
        sign, mode, label, count, digest = HEADER.unpack(WIRE.read_exact(stream, HEADER.size))
        if (sign, mode, label) != (b"MFB1", 0, 2) or not 0 < count <= 20 or digest != sha256(extra).digest():
            raise ValueError("Invalid first-byte stream header or side hash")
        self.offsets = [OFFSET.unpack(WIRE.read_exact(stream, OFFSET.size))[0] for _ in range(count)]
        self.offsets.append(stream.seek(0, 2))
        if (self.offsets[0] != HEADER.size + count * OFFSET.size
                or any(end - start <= RECORD.size for start, end in zip(self.offsets, self.offsets[1:]))):
            raise ValueError("Invalid block offsets")

    def block(self, i, *, at=None, trace=None):
        if not 0 <= i < len(self.offsets) - 1:
            raise ValueError("Block outside index")
        start, stop = self.offsets[i:i + 2]
        if at is not None and at != start:
            raise ValueError("Interior byte is not an independent restart")
        self.stream.seek(start)
        length, bits, crc = RECORD.unpack(WIRE.read_exact(self.stream, RECORD.size))
        if not 0 < bits <= 40 * PIXELS or length != (bits + 7) // 8 or stop - start != RECORD.size + length:
            raise ValueError("Malformed interval size or truncated block")
        payload = WIRE.read_exact(self.stream, length)
        raw, tokens, stats, _ = transcode(self.model, payload=payload, trace=trace)
        if prior.crc32(raw, i) != crc or transcode(self.model, tokens=tokens)[3] != (payload, bits):
            raise ValueError("Invalid CRC, finish bits or padding")
        return raw, tokens, stats


def require_rejection(action):
    try:
        action()
    except ValueError as err:
        return str(err)
    raise AssertionError("Invalid first-byte data accepted")


def verify_candidate(path, raw_side, extra, model, records, frames, do_controls):
    with path.open("rb") as stream:
        packet = FirstBytePacket(stream, extra, model)
        for j, (_, identity, raw, tokens) in enumerate(records):
            trace = []
            got, ids, stats = packet.block(j, trace=trace)
            assert got == raw.tobytes() and len(trace) == len(ids)
            assert stats == {k: frames[j][k] for k in stats}
            np.testing.assert_array_equal(tokens, ids)
            assert all(h == (256 if address == 0 else got[address - 1])
                       and first == got[address] for address, h, first, _, _ in trace)
            rgb = MOSAIC.offset_inverse(np.frombuffer(got, dtype=np.uint8), 32, 32)
            assert MOSAIC.hash_array(rgb) == identity
            frames[j]["integer_finish_residual_bits"] = frames[j]["bits"] - stats["root_bits"] - stats["member_bits"]
            assert abs(frames[j]["integer_finish_residual_bits"]) < 3
        for j in prior.INDEXES:
            got, _, _ = packet.block(j, at=packet.offsets[j])
            assert got == records[j][2].tobytes()
    if not do_controls:
        return {}
    blob = path.read_bytes()
    wrong = bytearray(extra)
    wrong[4] ^= 1
    bad_crc = bytearray(blob)
    bad_crc[packet.offsets[0] + 8] ^= 1
    amended = FirstBytePacket(BytesIO(bad_crc), extra, model)
    controls = {
        "truncated_final": require_rejection(lambda: FirstBytePacket(BytesIO(blob[:-1]), extra, model).block(19)),
        "wrong_side": require_rejection(lambda: FirstBytePacket(BytesIO(blob), wrong, model)),
        "wrong_root": require_rejection(lambda: open_models(raw_side, wrong)),
        "bad_crc": require_rejection(lambda: amended.block(0)),
        "interior": require_rejection(lambda: amended.block(19, at=packet.offsets[19] + 1)),
    }
    assert amended.block(19)[0] == records[19][2].tobytes()
    return controls | {"independent_block_after_bad_crc": True}


def fit_counts(native, train_indices, fit_identities):
    fit = prior.FOLDS / "source-rgb"
    reverse = np.argsort(native[2])
    counts = np.zeros(len(native[1]), dtype=np.int64)
    for i in train_indices:
        data = (fit / f"{i:02}.rgb").read_bytes()
        assert sha256(data).hexdigest() == fit_identities[i]
        row = MOSAIC.scan(np.frombuffer(data, dtype=np.uint8).reshape(32, 32, 3))
        ids = WIRE.rust_ids(native, row, reverse)
        assert b"".join(native[1][int(t)] for t in ids) == row.tobytes()
        np.add.at(counts, ids, 1)
    return counts


def reuse_static(folder, role, arm, side, records):
    path = folder / f"{arm}-static.mca"
    original = BASELINE / role / path.name
    old = read(BASELINE / role / "receipt.json")["arms"][arm]["modes"]["static"]
    assert sha(original) == old["container_sha256"]
    copyfile(original, path)
    seed, words, parts = prior.make_seed(side, arm)
    with path.open("rb") as stream:
        packet = prior.Packet(stream, seed, words, side)
        assert packet.mode == prior.STATIC
        for j, (i, identity, raw, ids) in enumerate(records):
            decoded, tokens, _ = packet.block(j)
            assert (i, identity) == (old["frames"][j]["source_index"], old["frames"][j]["rgb_sha256"])
            assert decoded == raw.tobytes()
            np.testing.assert_array_equal(ids, tokens)
    return {"frames": old["frames"], "container_bytes": path.stat().st_size,
            "container_sha256": sha(path), "side_bytes": len(side), "side_parts": parts}


def run_panel(out, role, source, ids, vocabulary, sides, side_hashes, fold_lock):
    folder = out / role
    folder.mkdir()
    native = MOSAIC.bpe.table(vocabulary)
    sources = {arm: path.read_bytes() for arm, path in sides.items()}
    assert all(sha256(data).hexdigest() == side_hashes[arm] for arm, data in sources.items())
    for arm, data in sources.items():
        (folder / f"{arm}.side").write_bytes(data)
    _, _, frequency_bytes, _ = WIRE.SIDE.unpack_from(sources["bpe"])
    dictionary = sources["bpe"][WIRE.SIDE.size + frequency_bytes:]
    dense, words, _ = prior.context.open_conditional(sources["bpe"], "bpe")
    assert words == native[1]
    train = list(range(80)) if role == "dev" else fold_lock["folds"][int(role[-1])]["fit_indices"]
    assert not {fold_lock["fit"][i] for i in train} & {digest for _, digest in ids}
    counts = fit_counts(native, train, fold_lock["fit"])
    np.testing.assert_array_equal(counts, dense.marginal[:len(words)])
    extra = folder / "firstbyte.extra"
    extra.write_bytes(make_extra(sources["raw"], counts, dictionary))
    raw_side = (folder / "raw.side").read_bytes()
    packed = extra.read_bytes()
    model, observed, side = open_models(raw_side, packed)
    np.testing.assert_array_equal(observed, counts)
    records = prior.load_records(role, source, ids, native)
    raw_records = [(i, identity, raw, raw) for i, identity, raw, _ in records]
    report = {
        "raw": reuse_static(folder, role, "raw", raw_side, raw_records),
        "bpe": reuse_static(folder, role, "bpe", sources["bpe"], records),
    }
    path = folder / "firstbyte.mca"
    start = perf_counter()
    frames = write_frames(path, packed, model, records)
    encoded_s = perf_counter() - start
    controls = verify_candidate(path, raw_side, packed, model, records, frames, role == "dev")
    report["firstbyte"] = {
        "frames": frames, "container_bytes": path.stat().st_size, "container_sha256": sha(path),
        "side_bytes": side["standalone_side_bytes"], "side_parts": side,
        "random_access_indices": prior.INDEXES, "encode_s": encoded_s,
        "source_groups": len(model.groups), "singleton_groups": sum(len(g) == 1 for g in model.groups),
        "max_group": max(map(len, model.groups)), "positive_unseen_words": int((counts == 0).sum())
    }
    assert len(set(doc["container_bytes"] - sum(row["payload_bytes"] for row in doc["frames"])
                   for doc in report.values())) == 1
    save(folder / "receipt.json", {"role": role, "fit_indices": train, "vocabulary_sha256": sha(vocabulary),
         "original_context_side_sha256": sha256(raw_side).hexdigest(), "arms": report, "controls": controls})
    print(f"{role}: all three physical arms verified", flush=True)
    values = {arm: np.array([f["payload_bytes"] for f in report[arm]["frames"]]) * prior.BIT_SCALE for arm in ARMS}
    first = report["firstbyte"]["frames"]
    root = np.array([f["root_bits"] for f in first]) / PIXELS
    member = np.array([f["member_bits"] for f in first]) / PIXELS
    return ({"dense_minus_raw": values["bpe"] - values["raw"],
             "firstbyte_minus_raw": values["firstbyte"] - values["raw"],
             "firstbyte_minus_dense": values["firstbyte"] - values["bpe"],
             "root_minus_raw": root - values["raw"], "member_bits": member,
             "finish_and_padding_bits": values["firstbyte"] - root - member},
            side["standalone_side_bytes"] < report["bpe"]["side_bytes"])


def synthetic():
    words = [*AC.BYTE_WORDS, b"AA", b"AZ"]
    fit = [np.frombuffer(b"AABAZZ", dtype=np.uint8)]
    root = prior.context.physical.PhysicalModel.fit(fit, AC.BYTE_WORDS)
    model = TwoEventModel(root, words, np.zeros(len(words), dtype=np.uint32))
    assert model.groups[65] == [65, 256, 257] and len(model.groups[66]) == 1
    assert all(row[-1] == len(group) for row, group in zip(model.members, model.groups))
    trace, alternate = [], []
    _, _, _, encoded = transcode(model, tokens=(256, 66, 257), width=5, trace=trace)
    transcode(model, tokens=(256, 66, 256), width=5, trace=alternate)
    assert trace[:2] == alternate[:2] and trace[1] == (2, 65, 66, 0, 66)
    image, tokens, stats, _ = transcode(model, payload=encoded[0], width=5)
    assert image == b"AABAZ" and tokens == [256, 66, 257] and stats["singleton_events"] == 1
    require_rejection(lambda: transcode(model, payload=encoded[0], width=4))
    return {"singleton_unit_mass": True, "all_unseen_words_positive": True,
            "matching_history_under_future_change": True, "crossing_rgb8_end_rejected": True}


def run(out):
    out.mkdir(parents=True, exist_ok=False)
    fold_lock = read(prior.FOLDS / "lock.json")
    save(out / "lock.json", {"protocol_sha256": sha(ROOT / "protocol.md"),
         "implementation_sha256": sha(Path(__file__)),
         "range_source_sha256": sha(Path(__file__).with_name("cifar10_ar_firstbyte.py")),
         "frozen_dev_lock_sha256": sha(prior.DEV / "layout-lock.json"),
         "frozen_fold_lock_sha256": sha(prior.FOLDS / "lock.json"), "opened_formal_or_sealed": False})
    controls = synthetic()
    panels = {}
    for role, source, ids, vocabulary, sides, hashes, _ in prior.load_panels():
        panels[role] = run_panel(out, role, source, ids, vocabulary, sides, hashes, fold_lock)
    dev = prior.aggregate([panels["dev"][0]], prior.DRAW_SEED)
    heldout = prior.aggregate([panels[f"fold-{i}"][0] for i in range(4)], prior.DRAW_SEED)
    gates = {"improves_every_heldout_fold": all(mean < 0 for mean in heldout["firstbyte_minus_dense"]["panel_means"]),
             "heldout_near_raw": heldout["firstbyte_minus_raw"]["interval95"][1] <= .10,
             "dev_improves_vs_dense": dev["firstbyte_minus_dense"]["mean"] < 0,
             "smaller_side_in_every_panel": all(side for _, side in panels.values())}
    save(out / "report.json", {"heldout80": heldout, "dev20": dev, "gates": gates,
         "synthetic": controls, "bootstrap_seed": prior.DRAW_SEED, "draws": prior.DRAWS})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    run(parser.parse_args().out)
