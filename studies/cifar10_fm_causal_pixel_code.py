"""Measure horizontal and vertical RGB8 predictability with real integer files."""

from argparse import ArgumentParser
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from time import perf_counter
import zlib

import numpy as np
import psutil

import cifar10_fm_semantic_probe as panel_source
import cifar10_med_spatial_context as spatial


ROOT = Path("tmp/2026-12-11-cifar-causal-pixel-code")
ORIGINAL = panel_source.bands.marginal.factor.low
PROBE = panel_source.ROOT / "run-r01"
BANDS, MED = panel_source.bands, panel_source.MED
WIRE, AC = spatial.wire, spatial.wire.ac
READ, SAVE, SHA = panel_source.READ, panel_source.SAVE, panel_source.SHA
CHANNELS = np.arange(3072) % 3
MODES = ("z", "h", "v")
PANELS, SEEDS = panel_source.PANELS, panel_source.SEEDS
WORDS = AC.BYTE_WORDS
TOTAL = WIRE.TOTAL
SHUFFLE_SEED, STAT_SEED, DRAWS = 291211411, 291211412, 1999


def predecessors():
    order = np.array(spatial.pixel_order(32, 32))
    scanned = np.argsort(order)
    by_axis = []
    for axis, offset in enumerate((1, 32)):
        visible = (order % 32 > 0) if axis == 0 else (order >= 32)
        prior = scanned[np.maximum(order - offset, 0)]
        assert (prior[visible] < np.arange(1024)[visible]).all()
        indices = (3 * prior[:, None] + np.arange(3)).ravel()
        by_axis.append(np.where(visible.repeat(3), indices, -1))
    return np.stack(by_axis)


NEIGHBORS = predecessors()


def key_for(mode, cursor, prefix):
    channel = cursor % 3
    if mode == 0:
        return channel
    prior = int(NEIGHBORS[mode - 1, cursor])
    if prior == -1:
        return channel
    return 3 + (mode - 1) * 48 + channel * 16 + int(prefix[prior]) // 16


def source_rows(mode, symbols):
    if mode == 0:
        return CHANNELS
    previous = NEIGHBORS[mode - 1]
    return np.where(previous < 0, CHANNELS,
                    3 + (mode - 1) * 48 + CHANNELS * 16 + symbols[np.maximum(previous, 0)] // 16)


class CausalCDF:
    def __init__(self, rows, mode):
        self.vocab, self.cdf = 256, self
        self.rows, self.mode = rows, mode
        self.prefix = bytearray()
        self.query = []

    def __getitem__(self, previous):
        if self.query:
            if not 0 <= previous < self.vocab:
                raise ValueError("Unexpected BOS at a live byte position")
            self.prefix.append(previous)
        elif previous != self.vocab:
            raise ValueError("Missing BOS")
        index = key_for(self.mode, len(self.prefix), self.prefix)
        self.query.append(index)
        return self.rows[index]


def fit_frequency(fit):
    marginal = np.zeros((3, 256), dtype=np.int64)
    condition = np.zeros((96, 256), dtype=np.int64)
    for image in fit:
        scan = MED.scan(image)
        np.add.at(marginal, (CHANNELS, scan), 1)
        for mode in (1, 2):
            history = source_rows(mode, scan)
            has_neighbor = history >= 3
            np.add.at(condition, (history[has_neighbor] - 3, scan[has_neighbor]), 1)
    assert int(marginal.sum()) == len(fit) * 3072
    assert int(condition.sum()) == 2 * len(fit) * 32 * 31 * 3
    basic = np.stack([WIRE.StaticModel.fit(c).freq for c in marginal])
    rows = [*basic]
    for i, count in enumerate(condition):
        prior = basic[(i % 48) // 16].astype(np.int64)
        freq = WIRE.StaticModel.fit(count * TOTAL + 256 * prior - 1).freq if count.any() else prior
        rows.append(freq)
    return np.stack(rows).astype("<u2"), marginal, condition


def side_packet(freq):
    packed = zlib.compress(freq.tobytes(), 9)
    return WIRE.SIDE.pack(b"MSP1", 0, len(packed), 0) + packed


def open_side(side):
    if len(side) < WIRE.SIDE.size:
        raise ValueError("Missing pixel table header")
    sign, kind, packed_size, dictionary = WIRE.SIDE.unpack_from(side)
    if (sign, kind, dictionary) != (b"MSP1", 0, 0) or len(side) != WIRE.SIDE.size + packed_size:
        raise ValueError("Bad pixel table header")
    try:
        data = zlib.decompress(side[WIRE.SIDE.size:])
    except zlib.error as exc:
        raise ValueError("Bad compressed pixel table") from exc
    if len(data) != 99 * 256 * 2:
        raise ValueError("Wrong spatial table shape")
    freq = np.frombuffer(data, dtype="<u2").reshape(99, 256)
    if (freq == 0).any() or (freq.sum(1) != TOTAL).any():
        raise ValueError("Invalid pixel frequencies")
    return freq, np.pad(np.cumsum(freq, axis=1, dtype=np.int64), ((0, 0), (1, 0)))


def expected_header(mode, side):
    return WIRE.HEADER.pack(b"MPC1", 32, 32, mode, 0, 0, sha256(side).digest())


def frame_read(blob, side, rows, mode):
    stream = BytesIO(blob)
    if WIRE.read_exact(stream, WIRE.HEADER.size) != expected_header(mode, side):
        raise ValueError("Frame mode/geometry or side digest mismatch")
    size, bits, crc = WIRE.RECORD.unpack(WIRE.read_exact(stream, WIRE.RECORD.size))
    if not 0 < bits <= 16 * 3072 + 2 or size != (bits + 7) // 8:
        raise ValueError("Invalid arithmetic record size")
    payload = WIRE.read_exact(stream, size)
    if stream.read(1) or payload[-1] & ((1 << (size * 8 - bits)) - 1):
        raise ValueError("Trailing data or nonzero padding")
    read_clock = CausalCDF(rows, mode)
    raw, ids = AC.arithmetic_decode(payload, read_clock, WORDS, 3072)
    if zlib.crc32(raw) != crc:
        raise ValueError("RGB8 checksum mismatch")
    replay = CausalCDF(rows, mode)
    if AC.arithmetic_encode(ids, replay) != (payload, bits) or replay.query != read_clock.query:
        raise ValueError("Arithmetic re-encoding did not reproduce the frame")
    return MED.offset_inverse(np.frombuffer(raw, dtype=np.uint8), 32, 32), read_clock.query


def frame_write(path, image, side, freq, rows, mode):
    symbols = MED.scan(image)
    context = CausalCDF(rows, mode)
    payload, bits = AC.arithmetic_encode(symbols, context)
    predicted = source_rows(mode, symbols)
    np.testing.assert_array_equal(context.query, predicted)
    expected_bits = float((-np.log2(freq[predicted, symbols] / TOTAL)).sum())
    frame = expected_header(mode, side) + WIRE.RECORD.pack(len(payload), bits, zlib.crc32(symbols)) + payload
    with path.open("xb") as stream:
        stream.write(frame)
    restored, observed = frame_read(path.read_bytes(), side, rows, mode)
    np.testing.assert_array_equal(observed, context.query)
    np.testing.assert_array_equal(restored, image)
    assert abs(bits - expected_bits) <= 3
    return {"path": str(path), "sha256": SHA(path), "file_bytes": path.stat().st_size,
            "payload_bytes": len(payload), "arithmetic_bits": bits, "ideal_bits": expected_bits,
            "padding_bits": 8 * len(payload) - bits, "header_bytes": path.stat().st_size - len(payload),
            "boundary_fallback_bytes": int((predicted < 3).sum()) if mode else 0}


def physical_panel(folder, keys, images, side, freq, rows):
    folder.mkdir(parents=True, exist_ok=False)
    report = []
    for i, (key, image) in enumerate(zip(keys, images, strict=True)):
        frames = {name: frame_write(folder / f"{i:02d}-{name}.mpc", image, side, freq, rows, index)
                  for index, name in enumerate(MODES)}
        report.append(key | {"rgb_sha256": MED.hash_array(image), "frames": frames, "failure": None})
    return report


def gain(rows):
    return np.asarray([[8 * (item["frames"]["z"]["payload_bytes"] - item["frames"][axis]["payload_bytes"]) / 3072
                       for axis in ("h", "v")] for item in rows])


def real_inputs():
    old = READ(ORIGINAL / "protocol.json")
    probe = READ(PROBE / "input-lock.json")
    qualification = READ(PROBE / "qualification.json")
    archive = ORIGINAL / "inputs.npz"
    controls = PROBE / "probe-rgb8.npz"
    assert not old["formal_data_read"] and not probe["formal_or_sealed_read"]
    assert old["sources"][str(archive)] == SHA(archive)
    assert qualification["input_lock_sha256"] == SHA(PROBE / "input-lock.json")
    assert qualification["rgb8_archive_sha256"] == SHA(controls)
    with np.load(archive, allow_pickle=False) as data:
        fit = np.stack([MED.offset_inverse(row, 32, 32) for row in data["raw_fit"]])
        real = data["reference"]
    with np.load(controls, allow_pickle=False) as data:
        assert np.array_equal(real, data["original"])
        shuffle = data["shuffle"]
    assert list(map(MED.hash_array, fit)) == old["fit"] == probe["fit"]
    assert list(map(MED.hash_array, real)) == old["reference"] == probe["development"]
    assert len(set(old["fit"] + old["reference"])) == 100
    source = [archive, ORIGINAL / "protocol.json", controls, PROBE / "input-lock.json",
              PROBE / "qualification.json", Path(__file__), ROOT / "protocol.md"]
    return fit, real, shuffle, {"fit": old["fit"], "development": old["reference"],
                                "sources": {str(p): SHA(p) for p in source}, "formal_or_sealed_read": False}


def confirm_histograms(native, shuffled):
    for a, b in zip(native, shuffled, strict=True):
        np.testing.assert_array_equal(np.sort(a.reshape(-1, 3).view("V3").ravel()),
                                      np.sort(b.reshape(-1, 3).view("V3").ravel()))


def same_marginal(native, shuffled):
    a, b = ([row["frames"]["z"]["ideal_bits"] for row in group] for group in (native, shuffled))
    np.testing.assert_allclose(a, b, atol=1e-9, rtol=0)
    return max(abs(row["frames"]["z"]["arithmetic_bits"] - alternate["frames"]["z"]["arithmetic_bits"])
               for row, alternate in zip(native, shuffled, strict=True))


def require_rejection(action):
    try:
        action()
    except ValueError as error:
        return str(error)
    raise AssertionError("Invalid physical file accepted")


def physical_controls(orig, real, side, rows):
    controls = {}
    prefix = MED.scan(real[0])
    other = prefix.copy()
    other[128:] ^= 255
    for mode, name in enumerate(MODES[1:], 1):
        old, alternative = CausalCDF(rows, mode), CausalCDF(rows, mode)
        AC.arithmetic_encode(prefix, old)
        AC.arithmetic_encode(other, alternative)
        assert old.query[:129] == alternative.query[:129]
        path = Path(orig[0]["frames"][name]["path"])
        packet = path.read_bytes()
        corrupt = bytearray(packet)
        corrupt[WIRE.HEADER.size + 8] ^= 1
        controls[name] = {
            "same_prefix_contexts_with_altered_future": 129,
            "truncated": require_rejection(lambda: frame_read(packet[:-1], side, rows, mode)),
            "wrong_side": require_rejection(lambda: frame_read(packet, side + b"!", rows, mode)),
            "wrong_mode": require_rejection(lambda: frame_read(packet, side, rows, 3 - mode)),
            "wrong_crc": require_rejection(lambda: frame_read(corrupt, side, rows, mode)),
        }
    return controls


def qualify(out):
    start = perf_counter()
    out.mkdir(parents=True, exist_ok=False)
    fit, real, shuffle, lock = real_inputs()
    SAVE(out / "lock.json", lock)
    confirm_histograms(real, shuffle)
    trained, marginal, condition = fit_frequency(fit)
    side_path = out / "spatial.side"
    side_path.write_bytes(side_packet(trained))
    side = side_path.read_bytes()
    freq, rows = open_side(side)
    np.testing.assert_array_equal(trained, freq)
    np.savez_compressed(out / "fit-counts.npz", marginal=marginal, condition=condition)
    keys = [{"identity": f"real-{i:02d}", "parent_rgb_sha256": digest}
            for i, digest in enumerate(lock["development"])]
    native = physical_panel(out / "frames" / "dev" / "native" / "real", keys, real, side, freq, rows)
    shuffled = physical_panel(out / "frames" / "dev" / "shuffle" / "real", keys, shuffle, side, freq, rows)
    z_gap = same_marginal(native, shuffled)
    native_gain, shuffled_gain = gain(native), gain(shuffled)
    difference = native_gain - shuffled_gain
    rng = np.random.default_rng(STAT_SEED)
    draw = rng.integers(len(difference), size=(DRAWS, len(difference)))
    interval = np.quantile(difference[draw].mean(1), [.025, .975], axis=0).T
    gates = (native_gain.mean(0) >= .25) & (interval[:, 0] > .25)
    SAVE(out / "qualification.json", {"groups": {"real": native, "shuffle": shuffled},
         "real_gain": native_gain.mean(0).tolist(), "shuffle_gain": shuffled_gain.mean(0).tolist(),
         "real_minus_shuffle": difference.mean(0).tolist(), "paired_interval95": interval.tolist(),
         "axis_passes": gates.tolist(), "passed": bool(gates.all()), "max_zero_order_arithmetic_bit_shift": z_gap,
         "physical_controls": physical_controls(native, real, side, rows),
         "side_bytes": len(side), "unpacked_frequency_bytes": freq.nbytes, "side_sha256": SHA(side_path),
         "fit_count_sha256": SHA(out / "fit-counts.npz"), "lock_sha256": SHA(out / "lock.json"),
         "generated_inputs_opened": False, "elapsed_seconds": perf_counter() - start})
    print(f"Horizontal/vertical true-picture qualification: {gates.tolist()}", flush=True)


def paired_statistics(data, baseline, mode):
    rng = np.random.default_rng(STAT_SEED)
    draws = [rng.integers(12, size=(DRAWS, 12)) for _ in PANELS]
    dev_draws = rng.integers(20, size=(DRAWS, 20))
    target, resampled = baseline.mean(0), baseline[dev_draws].mean(1)
    pairs = {
        "med_minus_iid_med": ("med", "iid-spatial"),
        "bpe_minus_iid_med": ("bpe", "iid-spatial"),
        "raw_minus_iid_med": ("raw", "iid-spatial"),
        "iid_raw_minus_iid_med": ("iid-raw", "iid-spatial"),
    }
    output = {}
    for name, (arm, other) in pairs.items():
        seed_tags = SEEDS if not arm.startswith("iid") else (None,)
        get = lambda arm, seed, board: data[board][mode][arm if seed is None or arm.startswith("iid")
                                                        else f"38-{seed}-{arm}"]
        first = np.array([[get(arm, seed, p) for p in PANELS] for seed in seed_tags])
        second = np.array([[get(other, seed, p) for p in PANELS] for seed in seed_tags])
        diffs = np.abs(first - target) - np.abs(second - target)
        bootstrap = []
        for panel, draw in enumerate(draws):
            error = (np.abs(first[:, panel, draw] - resampled[:, None, :])
                     - np.abs(second[:, panel, draw] - resampled[:, None, :]))
            bootstrap.append(error.mean(axis=(0, 2)))
        pool = np.mean(bootstrap, axis=0)
        axis_limits = np.quantile(pool, [.025, .975], axis=0).T
        limits = np.quantile(pool.mean(1), [.025, .975])
        by_panel = diffs.mean(axis=(0, 2, 3))
        by_seed = diffs.mean(axis=(1, 2, 3))
        output[name] = {
            "distance_difference": float(diffs.mean()), "interval95": limits.tolist(),
            "axis_distance_difference": diffs.mean(axis=(0, 1, 2)).tolist(),
            "axis_interval95": axis_limits.tolist(), "by_panel": by_panel.tolist(), "by_seed": by_seed.tolist(),
            "stable_closer": bool(limits[1] < 0 and (by_panel < 0).all() and (by_seed < 0).all()),
        }
    return output


def generated(out):
    start = perf_counter()
    q = READ(out / "qualification.json")
    if not q["passed"]:
        raise ValueError("Real-picture structure measurement did not qualify")
    lock = READ(out / "lock.json")
    side_path = out / "spatial.side"
    assert q["lock_sha256"] == SHA(out / "lock.json") and q["side_sha256"] == SHA(side_path)
    assert lock["sources"][str(Path(__file__))] == SHA(Path(__file__))
    side = side_path.read_bytes()
    freq, rows = open_side(side)
    marginal, budget = BANDS.marginal.locked(BANDS.MARGINAL), BANDS.budget.locked(BANDS.BUDGET)
    assert lock["fit"] == marginal["fit"] == budget["fit"]
    assert lock["development"] == marginal["reference"] == budget["ref"]
    vocabulary = BANDS.budget.pair.WORDS
    assert SHA(vocabulary) in READ(BANDS.budget.PRIOR / "inputs-lock.json")["sources"].values()
    words = MED.baseline.table(vocabulary)[1]
    panels, scores = {}, {}
    rng = np.random.default_rng(SHUFFLE_SEED)
    for panel in PANELS:
        groups, sources, identity = panel_source.generation_data(panel, marginal, budget, words)
        order = np.stack([rng.permutation(1024) for _ in identity])
        root = out / "frames" / panel
        board = {"keys": identity, "sources": sources, "native": {}, "shuffle": {}, "summary": {}}
        scores[panel] = {"direct": {}, "local": {}}
        for arm, images in groups.items():
            permuted = images.reshape(-1, 1024, 3)[np.arange(len(images))[:, None], order].reshape(images.shape)
            confirm_histograms(images, permuted)
            native = physical_panel(root / "native" / arm, identity, images, side, freq, rows)
            shuffled = physical_panel(root / "shuffle" / arm, identity, permuted, side, freq, rows)
            zero_delta = same_marginal(native, shuffled)
            direct, local = gain(native), gain(native) - gain(shuffled)
            scores[panel]["direct"][arm], scores[panel]["local"][arm] = direct, local
            board["native"][arm], board["shuffle"][arm] = native, shuffled
            board["summary"][arm] = {"mean_gain": direct.mean(0).tolist(), "mean_local_gain": local.mean(0).tolist(),
                                    "max_zero_order_arithmetic_bit_shift": zero_delta}
        panels[panel] = board
        print(f"{panel}: eight groups with self-permutation controls validated", flush=True)
    assert not {x["identity"] for x in panels["main"]["keys"]} & {x["identity"] for x in panels["supplement"]["keys"]}
    target = gain(q["groups"]["real"])
    subtract = gain(q["groups"]["shuffle"])
    SAVE(out / "report.json", {"panels": panels, "paired": {
        "direct": paired_statistics(scores, target, "direct"),
        "local": paired_statistics(scores, target - subtract, "local")},
        "real_target": target.mean(0).tolist(), "real_local_target": (target - subtract).mean(0).tolist(),
        "qualify_sha256": SHA(out / "qualification.json"), "side_bytes_shared": len(side),
        "source_generated": 192, "generated_with_permutations": 384, "physical_generated_files": 1152,
        "failed": 0, "formal_or_sealed_read": False, "elapsed_seconds": perf_counter() - start})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("qualify", "generated"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    {"qualify": qualify, "generated": generated}[args.phase](args.out)
