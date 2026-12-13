"""Measure paid input positions on paired, synthetic two-dimensional visible domains."""

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np
import psutil

import irregular_domain_codec as codec


RUN = Path("tmp/2026-11-30-irregular-domain")
SPLITS = {"fit": (781331, 96), "calibration": (781333, 32), "development": (781337, 128),
          "sweep": (781349, 64)}
SIDES = (16, 24, 32, 40, 48, 56)
WIDTHS = (24, 32, 40, 48, 56, 72)
FAMILIES = ("rectangle", "holes", "stripes", "sparse20", "sparse05", "prefix")
SWEEP = (5, 10, 20, 40, 60, 80, 100)
SIGNALS = ("plane", "horizontal", "vertical", "edges", "noise")
BATCH = 8


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def utc():
    return datetime.now(timezone.utc).isoformat()


def save(path, value):
    with path.open("x", encoding="utf-8") as file:
        json.dump(value, file, indent=2)
        file.write("\n")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def checked(path, fingerprint):
    if digest(path) != fingerprint:
        raise ValueError(f"frozen source changed: {path}")
    return path


def write_lines(path, rows):
    with path.open("x", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, separators=(",", ":")) + "\n")


def read_lines(path):
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file]


def source(rng, signal, height, width, counter):
    row, col = np.indices((height, width), dtype=np.int64)
    base = int(rng.integers(-1500, 1501))
    if signal == "plane":
        slope1, slope2 = rng.integers(-13, 14, size=2)
        values = base + row * slope1 + col * slope2 + rng.integers(-2, 3, (height, width))
    elif signal == "horizontal":
        levels = rng.integers(-100, 101, (height, 1))
        values = base + levels + col * int(rng.integers(-4, 5)) + rng.integers(-2, 3, (height, width))
    elif signal == "vertical":
        levels = rng.integers(-100, 101, (1, width))
        values = base + levels + row * int(rng.integers(-4, 5)) + rng.integers(-2, 3, (height, width))
    elif signal == "edges":
        levels = rng.integers(-100, 101, (4, 5))
        values = base + levels[row * 4 // height, col * 5 // width] + rng.integers(-1, 2, (height, width))
    else:
        values = base + rng.integers(-127, 128, (height, width))
    if counter % 11 == 0:
        values[height // 3, width // 3] = codec.MIN_VALUE
        values[height // 3, width // 3 + 1] = codec.MAX_VALUE
    return values.astype("<i4")


def snapshot(values, present, until):
    if values.shape != present.shape or values.ndim != 2 or not 0 <= until <= values.size:
        raise ValueError("invalid public observation cut")
    reveal = present.ravel()[:until]
    states = np.full(values.size, codec.UNKNOWN, dtype=np.uint8)
    states[:until] = np.where(reveal, codec.OBSERVED, codec.HOLE)
    return codec.Grid(*values.shape, states.tobytes(), tuple(values.ravel()[:until][reveal].tolist()))


def domains(values, rng, sweep):
    height, width = values.shape
    present = np.ones(values.shape, dtype=bool)
    order = rng.permutation(values.size)
    if sweep:
        for rate in SWEEP:
            selected = np.zeros(values.size, dtype=bool)
            selected[order[:max(1, values.size * rate // 100)]] = True
            yield f"density{rate:03d}", selected.reshape(values.shape), values.size
        return
    yield "rectangle", present, values.size
    holes = present.copy()
    holes[height // 5:height // 2, width // 6:width // 2] = False
    holes[height * 3 // 5:height * 4 // 5, width * 2 // 3:width * 5 // 6] = False
    yield "holes", holes, values.size
    rows, columns = np.indices(values.shape)
    stripes = ((rows + int(rng.integers(0, 8))) % 9 < 3) | (columns == width // 3)
    yield "stripes", stripes, values.size
    for key, rate in (("sparse20", 20), ("sparse05", 5)):
        sparse = np.zeros(values.size, dtype=bool)
        sparse[order[:values.size * rate // 100]] = True
        yield key, sparse.reshape(values.shape), values.size
    yield "prefix", holes, values.size * int(rng.choice((45, 65, 80))) // 100


def make_cases(split):
    seed, count = SPLITS[split]
    rng = np.random.default_rng(seed)
    for parent in range(count):
        shape = int(rng.choice(SIDES)), int(rng.choice(WIDTHS))
        signal = SIGNALS[parent % len(SIGNALS)]
        height, width = shape
        if height == width:
            width += 8
        values = source(rng, signal, height, width, parent)
        identity = sha256(bytes((height, width)) + values.tobytes()).hexdigest()
        for family, present, until in domains(values, rng, split == "sweep"):
            grid = snapshot(values, present, until)
            if until != values.size:
                changed_values, changed_mask = values.copy(), present.copy()
                changed_values.ravel()[until:] ^= np.int32(0x6C1ADCBA)
                changed_mask.ravel()[until:] = ~present.ravel()[until:]
                if snapshot(changed_values, changed_mask, until) != grid:
                    raise ValueError("future values or an undisclosed mask changed the observation")
            yield dict(id=f"{split}-{parent:03d}-{family}", parent=parent, identity=identity,
                       family=family, signal=signal, h=grid.height, w=grid.width, cut=until,
                       states=grid.states.translate(b"012" + bytes(range(3, 256))).decode("ascii"),
                       values=grid.values)


def grid_at(row):
    return codec.Grid(row["h"], row["w"], bytes(ord(char) - ord("0") for char in row["states"]), tuple(row["values"]))


def freeze(path):
    path.mkdir(parents=True, exist_ok=True)
    started = utc()
    files = {}
    known = set()
    for name in SPLITS:
        target = path / f"inputs-{name}.jsonl"
        rows = list(make_cases(name))
        identities = {row["identity"] for row in rows}
        if len(identities) != SPLITS[name][1] or identities & known:
            raise ValueError("duplicate synthetic mother sample across roles")
        known.update(identities)
        write_lines(target, rows)
        files[name] = {"sha256": digest(target), "samples": len(rows), "parents": len(identities),
                       "seed": SPLITS[name][0], "early_prefixes": sum(row["cut"] < row["h"] * row["w"] for row in rows)}
    save(path / "protocol.json", dict(splits=files, budget=codec.BUDGET, batch=BATCH,
                                      signals=SIGNALS, families=FAMILIES, sweep=SWEEP, start_utc=started, end_utc=utc()))


def cases_at(path, split):
    protocol = read(path / "protocol.json")["splits"][split]
    return read_lines(checked(path / f"inputs-{split}.jsonl", protocol["sha256"]))


def batches_for(cases, grouping):
    if len(cases) % BATCH:
        raise ValueError("the recorded schedule requires complete B8 batches")
    order = list(range(len(cases)))
    if grouping == "family":
        order.sort(key=lambda i: (cases[i]["family"], cases[i]["parent"]))
    return np.asarray(order, dtype=np.int32).reshape(-1, BATCH)


def pad_examples(records, indices):
    lengths = np.asarray([len(atoms) for atoms in records], dtype=np.int32)[indices]
    widths = lengths.max(axis=1)
    arrays, masks = [], []
    for positions, length_row, width in zip(indices, lengths, widths, strict=True):
        matrix = np.full((BATCH, int(width)), codec.PAD, dtype=np.int64)
        for target, index in zip(matrix, positions, strict=True):
            atoms = records[index]
            target[:len(atoms)] = atoms
        valid = matrix != codec.PAD
        if not np.array_equal(valid.sum(axis=1), length_row):
            raise ValueError("padding sentinel collided with an input position")
        arrays.append(matrix.ravel())
        masks.append(valid.ravel())
    return dict(widths=widths, members=indices, lengths=lengths,
                ids=np.concatenate(arrays), valid=np.concatenate(masks))


def fit(path):
    started = utc()
    samples = [grid_at(row) for row in cases_at(path, "fit")]
    calibrate = cases_at(path, "calibration")
    schedule = batches_for(calibrate, "family")
    fingerprints, costs = {}, {}
    for layout in codec.LAYOUTS:
        vocabulary = codec.Vocabulary.fit(samples, layout)
        target = path / f"vocabulary-{layout}.json"
        save(target, {"layout": layout, "base_min": -codec.SMALL, "base_max": codec.SMALL,
                      "rules": vocabulary.rules, "escape": vocabulary.escape})
        fingerprints[layout] = digest(target)
        if layout in ("row", "column"):
            packets = [codec.encode(grid_at(record), layout, vocabulary)[0] for record in calibrate]
            batch = pad_examples(packets, schedule)
            costs[layout] = {"actual_positions": batch["ids"].size, "active_positions": int(batch["valid"].sum())}
    baseline = min(("column", "row"), key=lambda layout: costs[layout]["actual_positions"])
    save(path / "seal.json", dict(protocol_sha256=digest(path / "protocol.json"), vocabularies=fingerprints,
                                  baseline=baseline, calibration=costs, start_utc=started, end_utc=utc()))


def frozen(path):
    seal = read(path / "seal.json")
    checked(path / "protocol.json", seal["protocol_sha256"])
    vocabularies = {}
    for layout, source_hash in seal["vocabularies"].items():
        rule_file = checked(path / f"vocabulary-{layout}.json", source_hash)
        vocabularies[layout] = codec.Vocabulary(read(rule_file)["rules"])
    return seal["baseline"], vocabularies


def measure_arrays(batch):
    paid = batch["ids"].size
    active = int(batch["valid"].sum())
    return dict(positions=paid, active=active, padding=paid - active, batches=len(batch["widths"]),
                nominal_bf16_bytes=384 * paid, ids_bytes=batch["ids"].nbytes,
                attention_mask_bytes=batch["valid"].nbytes, length_bytes=batch["lengths"].nbytes)


def paired_interval(treatment, control):
    if treatment.shape != control.shape or treatment.ndim != 1:
        raise ValueError("paired maternal block counts differ")
    picks = np.random.default_rng(781351).integers(0, len(control), size=(4096, len(control)))
    fraction = 1 - treatment[picks].sum(axis=1) / control[picks].sum(axis=1)
    return [float(value) for value in np.quantile(fraction, (0.025, 0.975))]


def evaluate(path, phase):
    start, process_start = utc(), time.process_time()
    baseline, vocabularies = frozen(path)
    cases = cases_at(path, "sweep" if phase == "sweep" else "development")
    if phase == "shuffled":
        generator = np.random.default_rng(781353)
        cases = [{**row, "values": generator.permutation(row["values"]).tolist()} for row in cases]
        write_lines(path / "inputs-shuffled.jsonl", cases)
    arms = ("raw", baseline, "tile-linear", "tile-local")
    families = sorted({row["family"] for row in cases})
    schedule = {key: batches_for(cases, key) for key in ("family", "mixed")}
    family_batch = np.asarray([cases[i]["family"] for i in schedule["family"][:, 0]])
    samples = [grid_at(row) for row in cases]
    summaries, arms_paid = {}, {}
    with (path / f"packets-{phase}.jsonl").open("x", encoding="utf-8") as packet_file:
        for arm in arms:
            vocabulary = vocabularies.get(arm)
            packets, per_family = [], defaultdict(Counter)
            for index, grid in enumerate(samples):
                atoms, positions = codec.encode(grid, arm, vocabulary)
                if codec.decode(atoms, arm, vocabulary) != grid or sum(positions.values()) != len(atoms):
                    raise ValueError(f"incorrect inverse or position decomposition for {arm}, {index}")
                alternatives = {}
                if phase == "main" and vocabulary is not None:
                    ordinary, _ = codec.encode(grid, arm, vocabulary, parser="frequency")
                    if codec.decode(ordinary, arm, vocabulary) != grid or len(ordinary) < len(atoms):
                        raise ValueError("frequency and minimum parse codecs failed the matched contract")
                    alternatives["ranked_positions"] = len(ordinary)
                label = cases[index]["family"]
                per_family[label].update(positions)
                per_family[label].update({"observed": len(grid.values), "unknown": grid.states.count(codec.UNKNOWN),
                                          "holes": grid.states.count(codec.HOLE), "samples": 1, **alternatives})
                packet_file.write(json.dumps(dict(sample=index, id=cases[index]["id"], arm=arm, atoms=atoms,
                                                  parts=positions, **alternatives), separators=(",", ":")) + "\n")
                packets.append(atoms)
            bill = {}
            for grouping, indices in schedule.items():
                batch = pad_examples(packets, indices)
                target = path / f"batch-{phase}-{grouping}-{arm}.npz"
                if target.exists():
                    raise FileExistsError(target)
                np.savez_compressed(target, **batch)
                bill[grouping] = measure_arrays(batch)
                if grouping == "family":
                    arms_paid[arm] = {}
                    for family in families:
                        selected = family_batch == family
                        paid = batch["widths"][selected].astype(np.int64) * BATCH
                        active = int(batch["lengths"][selected].sum())
                        per_family[family].update(dict(positions=int(paid.sum()), active=active,
                                                       padding=int(paid.sum()) - active))
                        arms_paid[arm][family] = paid
            summaries[arm] = dict(groupings=bill, families=per_family)
            print(f"{phase} {arm} {len(cases)} reversible inputs, {bill['family']['positions']} paid slots", flush=True)
    effects = {}
    for reference in (baseline, "raw"):
        grouped = {arm: {**arms_paid[arm], "total": np.stack(list(arms_paid[arm].values())).sum(axis=0)}
                   for arm in (reference, "tile-local")}
        effects[reference] = {family: {"saved_fraction": float(1 - grouped["tile-local"][family].sum() /
                                                              grouped[reference][family].sum()),
                                       "paired_95_interval": paired_interval(grouped["tile-local"][family], grouped[reference][family])}
                              for family in grouped[reference]}
    save(path / f"result-{phase}.json", dict(baseline=baseline, arms=summaries, effects=effects,
                                             start_utc=start, end_utc=utc(), cpu_seconds=time.process_time() - process_start))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("freeze", "fit", "main", "shuffled", "sweep"))
    parser.add_argument("--run", type=Path, default=RUN)
    args = parser.parse_args()
    process = psutil.Process()
    process.nice(psutil.IDLE_PRIORITY_CLASS)
    process.cpu_affinity([0])
    if args.phase == "freeze":
        freeze(args.run)
    elif args.phase == "fit":
        fit(args.run)
    else:
        evaluate(args.run, args.phase)


if __name__ == "__main__":
    main()
