"""Compare byte and BPE representations of causal RGB8 residuals."""

from argparse import ArgumentParser
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from time import perf_counter
import zlib

import numpy as np
import psutil
import torch

import cifar10_fm_delta_cross as baseline
import cifar10_mosaic_entropy as wire
from cifar10_bpe80_prefix_cost import bill, probe
from cifar10_mosaic_codecs import SIDES, TILE, coords, hash_array, offset_inverse, scan, save_json
from rust_bpe_bytes import decode_rows


ROOT = Path("tmp/2026-12-08-cifar-med-residual")
OLD = Path("tmp/2026-12-02-cifar-fm-delta-cross/run")
MOSAIC = wire.PREVIOUS
MODES = ("frame", "tile")
ARMS = ("raw", "raw_bpe", "left", "left_bpe", "med", "med_bpe")
RULES = baseline.RULES
PAD = 65535


class Static512(wire.StaticModel):
    def __init__(self, freq):
        self.freq = np.asarray(freq, dtype="<u2")
        self.vocab = len(self.freq)
        if self.vocab not in (256, 256 + RULES) or np.any(self.freq == 0) or self.freq.sum() != wire.TOTAL:
            raise ValueError("Invalid frequency table")
        self.row = np.r_[0, np.cumsum(self.freq, dtype=np.int64)]
        self.cdf = (tuple(self.row.tolist()),) * (1 + self.vocab)


def med(left, up, upper_left):
    left, up, upper_left = (x.astype(np.int16, copy=False) for x in (left, up, upper_left))
    return np.clip(left + up - upper_left, np.minimum(left, up), np.maximum(left, up))


def residual(image, transform):
    if transform == "raw":
        return image
    red, green, blue = image.transpose(2, 0, 1)
    grid = np.stack((green, red - green, blue - green), axis=-1)
    result = grid.copy()
    result[:, 1:] = grid[:, 1:] - grid[:, :-1]
    if transform == "med":
        result[1:, 1:] = (grid[1:, 1:].astype(np.int16)
                           - med(grid[1:, :-1], grid[:-1, 1:], grid[:-1, :-1])) & 255
    return result


def restore(residual_grid, transform):
    if transform == "raw":
        return residual_grid
    if transform == "left":
        image = np.cumsum(residual_grid, axis=1, dtype=np.uint8)
    else:
        image = np.empty_like(residual_grid)
        h, w, _ = image.shape
        image[:, 0] = residual_grid[:, 0]
        image[0] = np.cumsum(residual_grid[0], axis=0, dtype=np.uint8)
        for diagonal in range(2, h + w - 1):
            y = np.arange(max(1, diagonal - w + 1), min(h - 1, diagonal - 1) + 1)
            x = diagonal - y
            prediction = med(image[y, x - 1], image[y - 1, x], image[y - 1, x - 1])
            image[y, x] = (residual_grid[y, x].astype(np.int16) + prediction) & 255
    g, dr, db = image.transpose(2, 0, 1)
    return np.stack((g + dr, g, g + db), axis=-1)


def frame_regions(h, w, mode):
    if mode == "frame":
        return [(0, 0, h, w)]
    return [(y, x, TILE, TILE) for y, x in coords(h)]


def build_side(arm, model, merged):
    frequencies = zlib.compress(model.freq.tobytes(), 9)
    dictionary = wire.ac.dictionary(merged[3], merged[1]) if merged is not None else b""
    return (wire.SIDE.pack(b"MDS1", ARMS.index(arm), len(frequencies), len(dictionary)) + frequencies + dictionary,
            {"side_header_bytes": wire.SIDE.size, "frequency_bytes": len(frequencies),
             "dictionary_bytes": len(dictionary)})


def open_side(side, kind):
    if len(side) < wire.SIDE.size:
        raise ValueError("Truncated side")
    magic, arm, f, d = wire.SIDE.unpack_from(side)
    if (magic != b"MDS1" or arm != kind or len(side) != wire.SIDE.size + f + d
            or bool(d) != ARMS[kind].endswith("_bpe")):
        raise ValueError("Side arm or length mismatch")
    start = wire.SIDE.size
    try:
        freq = zlib.decompress(side[start:start + f])
        words, pairs = wire.ac.read_dictionary(side[start + f:])
    except (zlib.error, ValueError) as exc:
        raise ValueError("Invalid side payload") from exc
    expected = 256 + RULES if d else 256
    if len(freq) != 2 * expected or len(words) != expected or len(pairs) != expected - 256:
        raise ValueError("Side alphabet or merge count mismatch")
    return Static512(np.frombuffer(freq, dtype="<u2")), words


def read_frame(stream, supplied=None, *, check_finish=False):
    fields = wire.HEADER.unpack(wire.read_exact(stream, wire.HEADER.size))
    magic, h, w, mode, kind, count, digest = fields
    if magic != b"MED1" or h != w or h not in SIDES or mode >= len(MODES) or kind >= len(ARMS) or count > 65536:
        raise ValueError("Invalid frame geometry, mode or representation")
    side = wire.read_exact(stream, count) if count else supplied
    if side is None or sha256(side).digest() != digest:
        raise ValueError("Missing or altered side")
    model, words = open_side(side, kind)
    transform = ARMS[kind].split("_")[0]
    image = np.empty((h, w, 3), dtype=np.uint8)
    lengths = []
    for y, x, rh, rw in frame_regions(h, w, MODES[mode]):
        size, bits, crc = wire.RECORD.unpack(wire.read_exact(stream, wire.RECORD.size))
        width = rh * rw * 3
        if not 0 < bits <= 24 * width or size != (bits + 7) // 8:
            raise ValueError("Invalid arithmetic record length")
        payload = wire.read_exact(stream, size)
        values, ids = wire.ac.arithmetic_decode(payload, model, words, width)
        pixels = restore(offset_inverse(np.frombuffer(values, dtype=np.uint8), rh, rw), transform)
        if zlib.crc32(pixels.tobytes()) != crc:
            raise ValueError("Original RGB8 checksum mismatch")
        if check_finish and wire.ac.arithmetic_encode(ids, model) != (payload, bits):
            raise ValueError("Invalid finish or byte padding")
        image[y:y+rh, x:x+rw] = pixels
        lengths.append(len(ids))
    if stream.read(1):
        raise ValueError("Trailing frame bytes")
    return image, lengths


def normal_ids(rows, table):
    if table is None:
        return rows
    reverse = np.argsort(table[2])
    return [wire.rust_ids(table, row, reverse) for row in rows]


def write_frames(base, image, mode, arm, table, model, side):
    packet = bytearray()
    records = []
    regions = frame_regions(*image.shape[:2], mode)
    transform = arm.split("_")[0]
    for y, x, h, w in regions:
        block = image[y:y+h, x:x+w]
        row = scan(residual(block, transform))
        ids, = normal_ids([row], table)
        if table is not None:
            native = decode_rows(table[0], [table[2][ids]], len(row), 256)[0]
            np.testing.assert_array_equal(native, row)
        payload, bits = wire.ac.arithmetic_encode(ids, model)
        packet.extend(wire.RECORD.pack(len(payload), bits, zlib.crc32(block.tobytes())))
        packet.extend(payload)
        records.append({"tokens": len(ids), "bytes": row.nbytes, "payload_bytes": len(payload),
                        "arithmetic_bits": bits, "padding_bits": len(payload)*8-bits,
                        "anchors_in_band": h*3 if transform != "raw" else 0,
                        "predecessor_row_state_bytes": 3*w if transform == "med" else 0,
                        "restored_domain_bytes": block.size})
    files = {}
    for variant in ("shared", "standalone"):
        path = base.with_suffix("." + variant)
        embedded = side if variant == "standalone" else b""
        header = wire.HEADER.pack(b"MED1", *image.shape[:2], MODES.index(mode), ARMS.index(arm),
                                  len(embedded), sha256(side).digest())
        with path.open("xb") as handle:
            handle.write(header)
            handle.write(embedded)
            handle.write(packet)
        with path.open("rb") as handle:
            decoded, lengths = read_frame(handle, side if not embedded else None, check_finish=not embedded)
        np.testing.assert_array_equal(decoded, image)
        assert lengths == [r["tokens"] for r in records]
        assert path.stat().st_size == wire.HEADER.size + len(packet) + len(embedded)
        files[variant] = {"bytes": path.stat().st_size, "sha256": wire.sha(path)}
    return {"records": records, "files": files, "image_sha256": hash_array(image),
            "token_count": sum(row["tokens"] for row in records), "side_bytes": len(side)}


def padded_counts(lengths, schedule, rows=None):
    # Materialize the true B2 widths and pack IDs when the per-image streams are in memory.
    pairs = np.asarray(schedule)
    counts = np.asarray(lengths)[pairs]
    active = paid = 0
    for indices, pair in zip(pairs, counts, strict=True):
        batch = np.full((2, int(pair.max())), PAD, dtype=np.uint16)
        for slot, (index, n) in enumerate(zip(indices, pair, strict=True)):
            batch[slot, :n] = rows[index] if rows is not None else 0
            if rows is not None:
                np.testing.assert_array_equal(batch[slot, :n], rows[index])
        assert np.count_nonzero(batch != PAD) == pair.sum()
        paid += batch.size
        active += int(pair.sum())
    return {"batches": len(pairs), "active": active, "paid": paid,
            "padding": paid-active, "max_width": int(counts.max())}


def b2(rows, schedule, classes):
    lengths = [len(row) for row in rows]
    paid = padded_counts(lengths, schedule, rows)
    model = baseline.flow.pilot.Endpoint(classes)
    shape_work = bill(model, 1)
    parts = {name: count * (paid["paid"] // 2) for name, count in shape_work.items()}
    return {**paid, "classes": classes, "per_layer_flop": parts, "counted_flop": sum(parts.values())}


def fixtures(out):
    rng = np.random.default_rng(32189)
    for shape in ((1, 1, 3), (1, 7, 3), (9, 1, 3), (32, 32, 3)):
        image = rng.integers(0, 256, shape, dtype=np.uint8)
        for method in ("raw", "left", "med"):
            np.testing.assert_array_equal(restore(residual(image, method), method), image)
    for side in SIDES:
        order = offset_inverse(np.arange(side*side*3),side,side)
        assert np.all(order[1:, 1:] > order[:-1, :-1])
        assert np.all(order[1:] > order[:-1]) and np.all(order[:, 1:] > order[:, :-1])
    reset = rng.integers(0, 256, (64, 64, 3), dtype=np.uint8)
    modified = reset.copy()
    modified[:, :32] ^= 255
    np.testing.assert_array_equal(residual(reset[:32, 32:], "med"), residual(modified[:32, 32:], "med"))
    assert np.any(residual(reset, "med")[:32, 32:] != residual(modified, "med")[:32, 32:])
    a = (out / "objects/dev-00-frame-med_bpe.shared").read_bytes()
    s = (out / "med_bpe.side").read_bytes()
    idx = wire.HEADER.size + 8
    malformed = {"truncated": (a[:-1], s), "trailing": (a + b"\0", s), "missing_side": (a, None),
                 "wrong_side": (a, (out / "left_bpe.side").read_bytes()),
                 "changed_crc": (a[:idx] + bytes([a[idx] ^ 1]) + a[idx+1:], s)}
    errors = {}
    for name, (data, side) in malformed.items():
        try:
            read_frame(BytesIO(data), side, check_finish=True)
        except ValueError as exc:
            errors[name] = str(exc)
        else:
            raise AssertionError(f"Damaged {name} accepted")
    return errors


def file_totals(items):
    shared = sum(p["files"]["shared"]["bytes"] for p in items)
    exclusive = sum(p["files"]["standalone"]["bytes"] for p in items)
    encoded_bytes = sum(row["bytes"] for p in items for row in p["records"])
    return {"bytes": encoded_bytes, "shared_bytes": shared,
            "with_once_side_bytes": shared + items[0]["side_bytes"], "standalone_bytes": exclusive}


def qualifies(dev, fit, files, mosaics):
    ref = ("left_bpe", "med")
    checks = {"dev_b2": all(dev["med_bpe"]["paid"] <= .95 * dev[r]["paid"] for r in ref),
              "fit_b2_direction": all(fit["med_bpe"]["paid"] <= fit[r]["paid"] for r in ref),
              "fit_cost_vs_raw": fit["med_bpe"]["counted_flop"] < fit["raw"]["counted_flop"],
              "development_file": all(files["med_bpe"]["with_once_side_bytes"] <=
                                      .95 * files[r]["with_once_side_bytes"] for r in ref)}
    for n in (128, 256):
        for mode in MODES:
            row = mosaics[n][mode]
            k = "with_once_side_bytes"
            checks[f"mosaic_{n}_{mode}_side"] = all(row["med_bpe"][k] <= .95 * row[r][k] for r in ref)
            if n == 256:
                checks[f"mosaic_{n}_{mode}_standalone"] = all(row["med_bpe"]["standalone_bytes"] <=
                                                           row[r]["standalone_bytes"] for r in ref)
    return {"passed": all(checks.values()), "checks": checks}


def run(out):
    objects = out / "objects"
    objects.mkdir(parents=True, exist_ok=False)
    inputs = baseline.read(baseline.FROZEN)["roles"]
    fit, dev, roles = baseline.flow.roles.image_roles()
    assert all(roles[k] == inputs[k] for k in ("fit", "seen_diagnostic"))
    old = baseline.read(OLD / "protocol.json")
    assert old["fit"] == roles["fit"] and old["merge_rules"] == RULES
    old_tokens = baseline.read_streams(OLD / "main", roles["fit"])
    pictures = {role: np.stack([offset_inverse(row, 32, 32) for row in rows])
                for role, rows in (("fit", fit), ("dev", dev))}
    mpath = MOSAIC / "objects/input-256.npy"
    mosaic_report = baseline.read(MOSAIC / "report.json")
    assert not mosaic_report["formal_data_read"] and mosaic_report["original_object_sha256"] == wire.sha(mpath)
    canvas = np.load(mpath, allow_pickle=False)
    vocab_paths = {"raw_bpe": OLD / "main/raw-bpe.json", "left_bpe": OLD / "main/delta-bpe.json",
                   "med_bpe": out / "med-bpe.json"}
    med_fit = np.stack([scan(residual(image, "med")) for image in pictures["fit"]])
    fit_start = perf_counter()
    baseline.fit_vocab(med_fit, vocab_paths["med_bpe"], budget=RULES)
    fit_s = perf_counter() - fit_start
    tables = {arm: baseline.table(path) for arm, path in vocab_paths.items()}
    assert all(len(arm[1]) == 256 + RULES and len(arm[3]) == RULES for arm in tables.values())
    inputs_paths = [Path(__file__), ROOT/"protocol.md", baseline.FROZEN, OLD/"protocol.json", OLD/"main/streams.npz",
                    MOSAIC/"report.json", mpath, *vocab_paths.values()]
    save_json(out / "locked-inputs.json", {"sources": {str(p): wire.sha(p) for p in inputs_paths},
               "fit": roles["fit"], "dev": roles["seen_diagnostic"], "rules": RULES, "formal_data_read": False})
    sources = {"raw": "raw", "left": "delta", "raw_bpe": "raw_bpe", "left_bpe": "delta_bpe"}
    occurrences, side_stats, outputs, fit_cost, dev_cost, mosaic_files, proofs = {}, {}, {}, {}, {}, {}, {}
    for arm in ARMS:
        tick = perf_counter()
        transform = arm.split("_")[0]
        table = tables.get(arm)
        rows = {role: normal_ids([scan(residual(img, transform)) for img in data], table)
                for role, data in pictures.items()}
        if arm in sources:
            for a, b in zip(rows["fit"], old_tokens[sources[arm]], strict=True):
                np.testing.assert_array_equal(a, b)
        classes = 256 + RULES if table is not None else 256
        model = Static512.fit(np.bincount(np.concatenate(rows["fit"]), minlength=classes))
        side, side_stats[arm] = build_side(arm, model, table)
        (out / f"{arm}.side").write_bytes(side)
        reload, words = open_side(side, ARMS.index(arm))
        np.testing.assert_array_equal(reload.freq, model.freq)
        assert words == (table[1] if table is not None else wire.ac.BYTE_WORDS)
        fit_cost[arm] = b2(rows["fit"], old["schedule"], classes)
        dev_cost[arm] = b2(rows["dev"], list(zip(range(0,20,2), range(1,20,2), strict=True)), classes)
        if arm in ("raw", "med_bpe"):
            proofs[arm] = probe(baseline.flow.pilot.Endpoint(classes), rows["fit"], old["schedule"][0], classes)
        per_arm = {"fit": [], "dev": [], "mosaic": {}}
        for role, data in pictures.items():
            for i, image in enumerate(data):
                path = objects / f"{role}-{i:02d}-frame-{arm}"
                per_arm[role].append(write_frames(path, image, "frame", arm, table, model, side))
        for side_length in SIDES:
            image = canvas[:side_length, :side_length].copy()
            assert hash_array(image) == mosaic_report["sizes"][str(side_length)]["original_sha256"]
            run_info = {}
            for mode in MODES:
                record = write_frames(objects / f"mosaic-{side_length}-{mode}-{arm}", image, mode, arm, table, model, side)
                lens = [item["tokens"] for item in record["records"]]
                schedule = [(i, i+1) for i in range(0, len(lens), 2)] if len(lens)>1 else [(0, 0)]
                charge = padded_counts(lens, schedule)
                if len(lens) == 1:
                    charge = {"batches": 1, "active": lens[0], "paid": lens[0], "padding": 0, "max_width": lens[0]}
                run_info[mode] = {**record, "positions": charge}
                mosaic_files.setdefault(side_length, {}).setdefault(mode, {})[arm] = file_totals([record])
            per_arm["mosaic"][side_length] = run_info
        outputs[arm] = per_arm
        occurrences[arm] = {"fit_symbols": sum(map(len, rows["fit"])), "dev_symbols": sum(map(len, rows["dev"])),
                            "wall_seconds": perf_counter() - tick, "side_sha256": sha256(side).hexdigest()}
        print(arm, fit_cost[arm]["paid"], dev_cost[arm]["paid"], occurrences[arm], flush=True)
    dev_files = {arm: file_totals(outputs[arm]["dev"]) for arm in ARMS}
    fit_files = {arm: file_totals(outputs[arm]["fit"]) for arm in ARMS}
    report = {"fit_b2": fit_cost, "dev_b2": dev_cost, "firstrun_validation": proofs,
              "fit_files": fit_files, "dev_files": dev_files, "mosaic_files": mosaic_files,
              "side_stats": side_stats, "med_vocab_fit_seconds": fit_s, "occurrences": occurrences,
              "outputs": outputs, "rejected_fixtures": fixtures(out),
              "gate": qualifies(dev_cost,fit_cost,dev_files,mosaic_files), "formal_data_read": False}
    save_json(out / "report.json", report)
    print("candidate:", report["gate"], flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    torch.set_num_threads(1)
    run(args.out)
