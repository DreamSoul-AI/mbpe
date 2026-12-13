"""Compare two fixed layouts of an exactly reversible two-level RGB8 lift."""

from argparse import ArgumentParser
from hashlib import sha256
from io import BytesIO
from itertools import islice
from pathlib import Path
from shutil import copyfile
from struct import Struct
from time import perf_counter
import zlib

import numpy as np
import psutil
import torch

from cifar10_bpe80_prefix_cost import account
from cifar10_bpe_fit_exposure import encode, table, fit_table
from cifar10_bpe_physical_context import PhysicalModel, verify_positions
from cifar10_med_residual_codec import residual, restore as restore_med
from cifar10_mosaic_codecs import scan, offset_inverse, hash_array, save_json
from cifar10_fm_cost_ledger import batches, read, sha
import cifar10_mosaic_entropy as wire


ROOT = Path("tmp/2026-12-11-cifar-lifting")
SOURCE = Path("tmp/2026-12-08-cifar-med-byte-flow/run-r01")
BPE = Path("tmp/2026-12-02-cifar-bpe-fit80/verified/fit80-bpe.json")
ARMS = ("raw", "med", "band-byte", "block-byte", "raw-bpe", "band-bpe", "block-bpe")
LAYOUTS = ("band", "block")
BASE = wire.ac.BYTE_WORDS
SIDE = Struct("<4sII")
GEOMETRY = Struct("<4sH")
SEED, BOOT, DRAWS, BYTES = 291203, 291211611, 1999, 3072
SIZES = (8, 8, 8, 8, 16, 16, 16)
ENDS = np.cumsum([s * s * 3 for s in SIZES])
GEOM_FLOOR = 4 * 1024**3


def resource():
    mem = psutil.virtual_memory()
    if mem.available < GEOM_FLOOR:
        raise RuntimeError(f"Available RAM below the frozen 4 GiB run limit: {mem.available}")
    return {"available_ram": mem.available, "current_rss": psutil.Process().memory_info().rss,
            "cpu_threads": torch.get_num_threads()}


def signed(x):
    return ((x.astype(np.int16) + 128) & 255) - 128


def lift(a, b):
    delta = signed(b.astype(np.int16) - a.astype(np.int16))
    center = (a.astype(np.int16) + delta // 2) & 255
    return center.astype(np.uint8), (delta & 255).astype(np.uint8)


def inverse_lift(center, delta):
    diff = signed(delta)
    first = (center.astype(np.int16) - diff // 2) & 255
    return first.astype(np.uint8), ((first + diff) & 255).astype(np.uint8)


def interleave(a, b, axis):
    size = list(a.shape)
    size[axis] *= 2
    output = np.empty(size, dtype=np.uint8)
    index = [slice(None)] * len(size)
    index[axis] = slice(0, None, 2)
    output[tuple(index)] = a
    index[axis] = slice(1, None, 2)
    output[tuple(index)] = b
    return output


def level(x):
    lo, hi = lift(x[:, ::2], x[:, 1::2])
    ll, v = lift(lo[::2], lo[1::2])
    h, d = lift(hi[::2], hi[1::2])
    return ll, h, v, d


def inverse_level(ll, h, v, d):
    lo = interleave(*inverse_lift(ll, v), 0)
    hi = interleave(*inverse_lift(h, d), 0)
    return interleave(*inverse_lift(lo, hi), 1)


def permutations():
    fields = [row.reshape(s, s, 3) for row, s in zip(
        np.split(np.arange(BYTES), ENDS[:-1]), SIZES, strict=True)]
    blocks = []
    for y in range(8):
        for x in range(8):
            subbands = [a[y, x] for a in fields[:4]]
            detail = [a[2 * y + dy, 2 * x + dx] for dy in range(2) for dx in range(2) for a in fields[4:]]
            blocks.extend((*subbands, *detail))
    block = np.concatenate(blocks)
    np.testing.assert_array_equal(np.sort(block), np.arange(BYTES))
    return {"band": np.arange(BYTES), "block": block}


ORDER = permutations()
TAGS = np.repeat(np.arange(7), np.diff(np.r_[0, ENDS]))


def lifted(image):
    ll, *details = level(image)
    return np.concatenate([band.ravel() for band in (*level(ll), *details)])


def decode_layout(values, name):
    if name == "raw" or name == "med":
        spatial = offset_inverse(values, 32, 32)
        return spatial if name == "raw" else restore_med(spatial, "med")
    if len(values) != BYTES:
        raise ValueError("Incomplete RGB8 coefficient frame")
    numeric = np.empty(BYTES, dtype=np.uint8)
    numeric[ORDER[name]] = values
    bands = [v.reshape(s, s, 3) for v, s in zip(np.split(numeric, ENDS[:-1]), SIZES, strict=True)]
    return inverse_level(inverse_level(*bands[:4]), *bands[4:])


def controls():
    a, b = np.indices((256, 256), dtype=np.int16).astype(np.uint8)
    p, q = inverse_lift(*lift(a, b))
    np.testing.assert_array_equal(p, a)
    np.testing.assert_array_equal(q, b)
    rng = np.random.default_rng(291211612)
    for _ in range(4):
        image = rng.integers(256, size=(32, 32, 3), dtype=np.uint8)
        coeff = lifted(image)
        for layout in LAYOUTS:
            np.testing.assert_array_equal(decode_layout(coeff[ORDER[layout]], layout), image)
    return {"two_byte_pairs": 65536, "random_rgb8_full_support_roundtrips_per_layout": 4}


def coefficient_rows(images):
    result = {"raw": np.stack([scan(im) for im in images]),
              "med": np.stack([scan(residual(im, "med")) for im in images])}
    coeff = np.stack([lifted(im) for im in images])
    for name, layout in ORDER.items():
        result[name] = coeff[:, layout]
        assert np.array_equal(np.sort(result[name], axis=1), np.sort(coeff, axis=1))
    for name, symbols in result.items():
        for row, image in zip(symbols, images, strict=True):
            np.testing.assert_array_equal(decode_layout(row, name), image)
    return result


def image_source():
    p = SOURCE / "inputs.npz"
    lock = read(SOURCE / "protocol.json")
    old = read(BPE.with_name("report.json"))
    assert not lock["formal_data_read"] and lock["sources"][str(p)] == sha(p)
    assert lock["fit"] == old["fit_identity"] and len(set(lock["fit"] + lock["reference"])) == 100
    assert sha(BPE) == old["fit80_sha256"]
    with np.load(p, allow_pickle=False) as data:
        fit = np.stack([offset_inverse(x, 32, 32) for x in data["raw_fit"]])
        assert np.array_equal(coefficient_rows(fit)["med"], data["med_fit"])
    assert list(map(hash_array, fit)) == lock["fit"]
    return p, fit, {"fit": lock["fit"], "dev": lock["reference"], "labels": lock["labels"],
                    "sources": {str(q): sha(q) for q in (p, SOURCE/"protocol.json", BPE, Path(__file__), ROOT/"protocol.md")},
                    "formal_or_sealed_read": False}


def arm_layout(name):
    return name.split("-")[0]


def arm_tokens(arm, data, lexicons):
    name = arm_layout(arm)
    return encode(lexicons[name], data[name]) if arm.endswith("-bpe") else list(data[name].astype(np.int64))


def save_rows(folder, tokens, words, layout, identities):
    packed = {}
    for role, rows in tokens.items():
        packed[f"{role}_ids"] = np.concatenate(rows).astype("<u2")
        packed[f"{role}_lengths"] = np.array([len(row) for row in rows], dtype="<u4")
    path = folder / "streams.npz"
    np.savez_compressed(path, **packed)
    with np.load(path, allow_pickle=False) as data:
        for role in tokens:
            split = np.split(data[f"{role}_ids"], np.cumsum(data[f"{role}_lengths"])[:-1])
            for ids, digest in zip(split, identities[role], strict=True):
                values = np.frombuffer(b"".join(words[i] for i in ids), dtype=np.uint8)
                assert len(values) == BYTES and hash_array(decode_layout(values, layout)) == digest
    return sha(path)


def save_side(path, model, words, merges):
    counts = model.packet()
    dictionary = wire.ac.dictionary(merges, words)
    path.write_bytes(SIDE.pack(b"MLS1", len(counts), len(dictionary)) + counts + dictionary)
    packet = path.read_bytes()
    magic, n, d = SIDE.unpack_from(packet)
    assert magic == b"MLS1" and len(packet) == SIDE.size + n + d
    opened, _ = wire.ac.read_dictionary(packet[SIDE.size + n:])
    assert opened == words
    restored = PhysicalModel.load(packet[SIDE.size:SIDE.size + n], opened)
    np.testing.assert_array_equal(restored.counts, model.counts)
    return packet, restored, {"file_bytes": len(packet), "frequency_bytes": n, "dictionary_bytes": d,
                              "side_header_bytes": SIDE.size, "sha256": sha(path)}


def write_frame(path, header, payload, bits, image):
    raw_crc = zlib.crc32(image.tobytes())
    path.write_bytes(header + wire.RECORD.pack(len(payload), bits, raw_crc) + payload)


def open_frame(blob, header):
    stream = BytesIO(blob)
    if wire.read_exact(stream, len(header)) != header:
        raise ValueError("Wrong geometry, scan identifier or side")
    size, bits, crc = wire.RECORD.unpack(wire.read_exact(stream, wire.RECORD.size))
    if size != (bits + 7) // 8 or not 0 < bits <= 40 * BYTES:
        raise ValueError("Invalid lifting payload length")
    payload = wire.read_exact(stream, size)
    if stream.read(1) or payload[-1] & ((1 << (8 * size - bits)) - 1):
        raise ValueError("Invalid physical tail")
    return payload, bits, crc


def physical_payload(path, mode, arm, layout, original, ids, side, model, words):
    header = wire.HEADER.pack(b"MLF1", 32, 32, mode, arm, 0, sha256(side).digest())
    payload, bits = wire.ac.arithmetic_encode(ids, model)
    write_frame(path, header, payload, bits, original)
    found, exact, crc = open_frame(path.read_bytes(), header)
    values, result = wire.ac.arithmetic_decode(found, model, words, BYTES)
    decoded = decode_layout(np.frombuffer(values, dtype=np.uint8), layout)
    np.testing.assert_array_equal(original, decoded)
    np.testing.assert_array_equal(result, ids)
    assert zlib.crc32(decoded.tobytes()) == crc and wire.ac.arithmetic_encode(result, model) == (found, exact)
    return {"path": str(path), "bits": exact, "payload_bytes": len(found), "file_bytes": path.stat().st_size, "sha256": sha(path)}


def spans(ids, words, layout):
    if layout not in LAYOUTS:
        return None
    lengths = np.array([len(words[i]) for i in ids])
    end = np.cumsum(lengths)
    start = np.r_[0, end[:-1]]
    limits = ENDS[:-1] if layout == "band" else np.arange(48, BYTES, 48)
    labels = TAGS[ORDER[layout]]
    change = np.r_[0, np.cumsum(np.diff(labels) != 0)]
    crosses = np.searchsorted(limits, start, side="right") != np.searchsorted(limits, end - 1, side="right")
    return {"tokens": len(ids), "cross_fixed_axis_groups": int(crosses.sum()),
            "mixed_band_tokens": int((change[end - 1] != change[start]).sum())}


def paid_dev(tokens, pairs):
    return [2 * max(len(tokens[a]), len(tokens[b])) for a, b in pairs]


def measure(out, arm, tokens, sources, images, lexicons, lock, pairs):
    folder = out / arm
    folder.mkdir()
    layout = arm_layout(arm)
    words, merges = (lexicons[layout][1], lexicons[layout][3]) if arm.endswith("-bpe") else (BASE, [])
    expected = 1280 if arm.endswith("-bpe") else 256
    assert len(words) == expected
    save_json(folder/"words.json", [w.hex() for w in words])
    payload_hash = save_rows(folder, tokens, words, layout, lock)
    side, model, cost = save_side(folder/"predictor.side", PhysicalModel.fit(tokens["fit"], words), words, merges)
    rows = []
    for i, (ids, coeff, rgb) in enumerate(zip(tokens["dev"], sources["dev"][layout], images, strict=True)):
        context = verify_positions(model, ids, words, coeff.tobytes())
        stats = model.score(ids, context)
        receipt = physical_payload(folder/f"dev-{i:02d}.ac", 0, ARMS.index(arm), layout, rgb, ids, side, model, words)
        assert abs(receipt["bits"] - stats["nll_bits"]) < 3
        rows.append(receipt | {"rgb8_sha256": lock["dev"][i], "tokens": len(ids),
                    "nll_source_bpb": stats["nll_bits"] / BYTES, "boundary": spans(ids, words, layout)})
    paid = paid_dev(tokens["dev"], pairs)
    native = account(tokens["fit"], expected - 256)
    matching = native if expected == 1280 else account(tokens["fit"], 1024)
    return {"side": cost, "stream_sha256": payload_hash, "images": rows, "dev_B2_by_pair": paid,
            "dev_B2_paid": sum(paid), "native": native, "same_dense_1280_head": matching}


def paired(first, second):
    rng = np.random.default_rng(BOOT)
    i = rng.integers(20, size=(DRAWS, 20))
    j = rng.integers(10, size=(DRAWS, 10))
    a, b = (np.array(d["dev_B2_by_pair"]) for d in (first, second))
    aa, bb = (np.array([im["nll_source_bpb"] for im in d["images"]]) for d in (first, second))
    return {"B2_relative": {"point": float(a.sum()/b.sum()-1),
                            "ci95": np.quantile(a[j].sum(1)/b[j].sum(1)-1, [.025,.975]).tolist()},
            "NLL_delta": {"point": float((aa-bb).mean()),
                          "ci95": np.quantile((aa-bb)[i].mean(1), [.025,.975]).tolist()}}


def cross_codec(out, dev, lexicons, lock, pairs, main):
    counts = {}
    cross = {}
    for layout, other in (("band", "block"), ("block", "band")):
        rows = encode(lexicons[other], dev[layout])
        values = paid_dev(rows, pairs)
        cross[f"{layout}_with_{other}_table_ids"] = np.concatenate(rows).astype("<u2")
        cross[f"{layout}_with_{other}_table_lengths"] = np.asarray(list(map(len, rows)), dtype="<u4")
        counts[f"{layout}_with_{other}_table"] = {"active": sum(map(len, rows)), "paid": sum(values),
                                                  "by_pair": values, "lengths": list(map(len, rows))}
    path = out/"cross-layout.npz"
    np.savez_compressed(path, **cross)
    with np.load(path, allow_pickle=False) as data:
        for layout, other in (("band", "block"), ("block", "band")):
            tag = f"{layout}_with_{other}_table"
            decoded = np.split(data[f"{tag}_ids"], np.cumsum(data[f"{tag}_lengths"])[:-1])
            words = lexicons[other][1]
            for row, identity in zip(decoded, lock["dev"], strict=True):
                coeff = np.frombuffer(b"".join(words[i] for i in row), dtype=np.uint8)
                assert hash_array(decode_layout(coeff, layout)) == identity
    diagonal = {p: main[f"{p}-bpe"]["dev_B2_paid"] for p in LAYOUTS}
    cross_effect = {"band_minus_block_on_band_table": diagonal["band"]-counts["block_with_band_table"]["paid"],
                    "band_minus_block_on_block_table": counts["band_with_block_table"]["paid"]-diagonal["block"]}
    return {"cells": counts, "scan_effect": cross_effect, "files_sha256": sha(path)}


class GeometricClock:
    """Use public byte positions and only the resolved preceding symbol."""
    def __init__(self, frequencies, layout):
        self.rows = np.pad(np.cumsum(frequencies, axis=1, dtype=np.int64), ((0, 0), (1, 0)))
        self.positions = 3 * TAGS[ORDER[layout]] + (np.arange(BYTES) % 3)
        self.vocab, self.cdf, self.cursor = 256, self, 0

    def __getitem__(self, previous):
        base = int(self.positions[self.cursor])
        self.cursor += 1
        if len(self.rows) > 21 and previous != 256:
            base = 21 + 16 * base + previous // 16
        return self.rows[base]


def geometric_rows(fit, layout):
    contexts = 3*TAGS[ORDER[layout]] + np.arange(BYTES)%3
    marginal = np.zeros((21, 256), dtype=np.int64)
    neighbors = np.zeros((336, 256), dtype=np.int64)
    for row in fit:
        np.add.at(marginal, (contexts, row), 1)
        np.add.at(neighbors, (16*contexts[1:] + row[:-1]//16, row[1:]), 1)
    base = np.stack([wire.StaticModel.fit(row).freq for row in marginal])
    extra = [wire.StaticModel.fit(row*wire.TOTAL + 128*base[i//16].astype(np.int64) - 1).freq
             if row.any() else base[i//16] for i, row in enumerate(neighbors)]
    return base, np.vstack([base, extra]).astype("<u2")


def geometry_supplement(out, fit, dev, images):
    result = {}
    bases = [geometric_rows(fit[layout], layout) for layout in LAYOUTS]
    np.testing.assert_array_equal(bases[0][0], bases[1][0])
    for layout, both in zip(LAYOUTS, bases, strict=True):
        folder = out/"geometry"/layout
        folder.mkdir(parents=True)
        result[layout] = {}
        for mode, freq in zip(("marginal", "previous"), both, strict=True):
            side = GEOMETRY.pack(b"MLG1", len(freq)) + zlib.compress(freq.astype("<u2").tobytes(), 9)
            side_path = folder/f"{mode}.side"
            side_path.write_bytes(side)
            frozen = side_path.read_bytes()
            magic, n = GEOMETRY.unpack_from(frozen)
            decoded = np.frombuffer(zlib.decompress(frozen[GEOMETRY.size:]), dtype="<u2").reshape(n, 256)
            assert magic == b"MLG1" and (decoded > 0).all() and (decoded.sum(1) == wire.TOTAL).all()
            np.testing.assert_array_equal(decoded, freq)
            rows = []
            for i, (source, rgb) in enumerate(zip(dev[layout], images, strict=True)):
                header = wire.HEADER.pack(b"MLG1", 32, 32, int(mode == "previous"), LAYOUTS.index(layout), 0, sha256(frozen).digest())
                payload, bits = wire.ac.arithmetic_encode(source, GeometricClock(decoded, layout))
                path = folder/f"{mode}-{i:02d}.ac"
                write_frame(path, header, payload, bits, rgb)
                actual, nb, crc = open_frame(path.read_bytes(), header)
                raw, ids = wire.ac.arithmetic_decode(actual, GeometricClock(decoded, layout), BASE, BYTES)
                rgb8 = decode_layout(np.frombuffer(raw, dtype=np.uint8), layout)
                np.testing.assert_array_equal(rgb8, rgb)
                assert zlib.crc32(rgb8.tobytes()) == crc
                assert wire.ac.arithmetic_encode(ids, GeometricClock(decoded, layout)) == (actual, nb)
                rows.append({"path": str(path), "payload_bytes": len(actual), "file_bytes": path.stat().st_size,
                             "bits": nb, "sha256": sha(path)})
            result[layout][mode] = {"rows": rows, "payload_bytes": sum(r["payload_bytes"] for r in rows),
                                    "side_bytes": len(side), "side_sha256": sha(side_path)}
    return result


def run(out, reuse_fit=None):
    start = perf_counter()
    available = resource()
    out.mkdir(parents=True, exist_ok=False)
    path, fit_images, lock = image_source()
    save_json(out/"lock.json", lock)
    fixtures = controls()
    fit = coefficient_rows(fit_images)
    lexicons, fitting = {"raw": table(BPE)}, {}
    previous = None
    if reuse_fit is not None:
        old_lock = read(reuse_fit/"lock.json")
        previous = read(reuse_fit/"fit-freeze.json")
        assert previous["fitting_only"] and old_lock["fit"] == lock["fit"] and old_lock["dev"] == lock["dev"]
        assert old_lock["sources"][str(ROOT/"protocol.md")] == lock["sources"][str(ROOT/"protocol.md")]
    for layout in LAYOUTS:
        resource()
        saved = out/f"{layout}-bpe.json"
        if previous is None:
            fitting[layout] = fit_table(fit[layout], saved)
        else:
            archived = reuse_fit/saved.name
            assert sha(archived) == previous["vocabularies"][layout]["sha256"]
            copyfile(archived, saved)
            fitting[layout] = previous["vocabularies"][layout] | {"reused_from": str(archived)}
        lexicons[layout] = table(saved)
        assert len(lexicons[layout][1]) == 1280 and len(lexicons[layout][3]) == 1024
        fitting[layout]["sha256"] = sha(saved)
    fit_tokens = {arm: arm_tokens(arm, fit, lexicons) for arm in ARMS}
    token_sha = {key: sha256(np.concatenate(rows).astype("<u2").tobytes()).hexdigest()
                 for key, rows in fit_tokens.items()}
    if previous is not None:
        assert previous["token_sha256"] == token_sha
    save_json(out/"fit-freeze.json", {"vocabularies": fitting, "fitting_only": True, "token_sha256": token_sha})
    with np.load(path, allow_pickle=False) as inputs:
        images = inputs["reference"]
    assert list(map(hash_array, images)) == lock["dev"]
    dev = coefficient_rows(images)
    pairs = list(islice(batches(SEED, 20), 10))
    report = {}
    for arm in ARMS:
        resource()
        report[arm] = measure(out, arm, {"fit": fit_tokens[arm], "dev": arm_tokens(arm, dev, lexicons)},
                              {"fit": fit, "dev": dev}, images, lexicons, lock, pairs)
        print(f"{arm}: 100 exact coefficient streams, 20 physical integer codefiles", flush=True)
    contrasts = {f"{arm}_minus_raw": paired(report[f"{arm}-bpe"], report["raw-bpe"]) for arm in LAYOUTS}
    gates = {}
    for layout in LAYOUTS:
        result = contrasts[f"{layout}_minus_raw"]
        gates[layout] = {
            "fit_paid": report[f"{layout}-bpe"]["native"]["paid"] <= .95 * report["raw-bpe"]["native"]["paid"],
            "dev_paid": result["B2_relative"]["ci95"][1] < -.05,
            "dev_NLL": result["NLL_delta"]["ci95"][1] <= .05,
        }
    candidates = [c for c in LAYOUTS if all(gates[c].values())]
    winner = min(candidates, key=lambda c: report[f"{c}-bpe"]["dev_B2_paid"]) if candidates else None
    sample = report["band-bpe"]["images"][0]
    raw_file = Path(sample["path"]).read_bytes()
    side = (out/"band-bpe"/"predictor.side").read_bytes()
    try:
        open_frame(raw_file[:-1], wire.HEADER.pack(b"MLF1",32,32,0,ARMS.index("band-bpe"),0,sha256(side).digest()))
    except ValueError as error:
        fixtures["truncation"] = str(error)
    else:
        raise AssertionError("Corrupt physical frame accepted")
    save_json(out/"primary.json", {"arms": report, "dev_pairs": pairs, "contrasts": contrasts, "gates": gates,
              "eligible_layout": winner, "fixtures": fixtures, "elapsed_seconds": perf_counter()-start,
              "initial_resource": available, "formal_or_sealed_read": False})
    resource()
    save_json(out/"supplement.json", {"fixed_lexicon": cross_codec(out, dev, lexicons, lock, pairs, report),
              "conditioned_byte_codec": geometry_supplement(out, fit, dev, images),
              "primary_sha256": sha(out/"primary.json"), "elapsed_seconds": perf_counter()-start,
              "final_resource": resource()})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--reuse-fit", type=Path)
    args = parser.parse_args()
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    run(args.out, args.reuse_fit)
