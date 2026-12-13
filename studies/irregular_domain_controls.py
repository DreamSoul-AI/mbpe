"""Reversible controls for connectivity, dictionary choice, and integer scale."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import psutil

import irregular_domain_codec as codec
import irregular_domain_study as study


DENSITIES = (5, 20, 40, 60, 80, 100)
SCALES = (1, 4, 16, 64, 256)


def sequence(grid, layout):
    mapping = dict(zip((index for index, state in enumerate(grid.states) if state == codec.OBSERVED),
                       grid.values, strict=True))
    return [mapping[index] for index, _ in codec.routes(grid.width, grid.states, layout)]


def topology(path, baseline, assign):
    cases = study.cases_at(path, "sweep")
    full = {row["parent"]: study.grid_at(row) for row in cases if row["family"] == "density100"}
    for item in cases:
        if int(item["family"][-3:]) not in DENSITIES:
            continue
        original = study.grid_at(item)
        row, column = np.indices((original.height, original.width))
        distance = np.abs(row - original.height // 2) + np.abs(column - original.width // 2)
        order = np.argsort(distance.ravel(), kind="stable")
        state = np.zeros(distance.size, dtype=np.uint8)
        state[order[:len(original.values)]] = codec.OBSERVED
        visible = np.flatnonzero(state)
        if assign:
            route = codec.routes(original.width, state, baseline)
            matched = dict(zip((index for index, _ in route), sequence(original, baseline), strict=True))
            values = tuple(matched[int(index)] for index in visible)
        else:
            source = full[item["parent"]]
            values = tuple(source.values[int(index)] for index in visible)
        connected = codec.Grid(original.height, original.width, state.tobytes(), values)
        if assign and sequence(connected, baseline) != sequence(original, baseline):
            raise ValueError("the matched linear value sequence changed")
        if connected.states.count(codec.OBSERVED) != original.states.count(codec.OBSERVED):
            raise ValueError("support comparison changed the observed integer count")
        for variant, grid in (("random", original), ("connected", connected)):
            record = {**item, "id": f"{item['id']}-{variant}", "family": f"{item['family']}-{variant}"}
            yield record, grid


def scale(path):
    data = study.cases_at(path, "sweep")
    qualified = [row["parent"] for row in data if row["family"] == "density100"
                 and all(codec.MIN_VALUE <= value * max(SCALES) <= codec.MAX_VALUE for value in row["values"])]
    people = set(qualified[:56])
    if len(people) != 56:
        raise ValueError("not enough fixed synthetic sources for safe integer scaling")
    for row in data:
        if row["parent"] not in people or row["family"] not in {"density020", "density060", "density100"}:
            continue
        original = study.grid_at(row)
        for scale in SCALES:
            grid = codec.Grid(original.height, original.width, original.states, tuple(v * scale for v in original.values))
            label = f"{row['family']}-scale{scale:03d}"
            yield {**row, "id": f"{row['id']}-scale{scale:03d}", "family": label}, grid


def aspect():
    generator = np.random.default_rng(781359)
    for height, width in ((1, 96), (3, 96), (8, 64), (12, 48), (95, 96)):
        for parent in range(24):
            signal = study.SIGNALS[parent % len(study.SIGNALS)]
            values = study.source(generator, signal, height, width, parent)
            mask = np.ones((height, width), dtype=bool)
            if height == 1:
                mask[:, 3::7] = False
            else:
                mask[height // 3:height - height // 3, width // 3:width * 2 // 3] = False
            for input_values, input_mask in ((values, mask), (values.T, mask.T)):
                grid = study.snapshot(input_values, input_mask, input_values.size)
                family = f"{grid.height:02d}x{grid.width:02d}"
                yield dict(id=f"aspect-{parent:03d}-{family}", family=family, parent=parent, signal=signal), grid


def fit_axes(path, baseline, tables):
    begin = study.utc()
    originals = [study.grid_at(row) for row in study.cases_at(path, "fit")]
    calibration = study.cases_at(path, "calibration")
    schedule = study.batches_for(calibration, "family")
    costs, fingerprints = {}, {}
    candidates = (baseline, *codec.AXIS_LAYOUTS)
    for layout in candidates:
        if layout not in tables:
            table = codec.Vocabulary.fit(originals, layout)
            target = path / f"vocabulary-{layout}.json"
            study.save(target, dict(layout=layout, base_min=-codec.SMALL, base_max=codec.SMALL,
                                    rules=table.rules, escape=table.escape))
            fingerprints[layout] = study.digest(target)
            tables[layout] = table
        packets = [codec.encode(study.grid_at(row), layout, tables[layout])[0] for row in calibration]
        costs[layout] = study.measure_arrays(study.pad_examples(packets, schedule))
    winner = min(candidates, key=lambda layout: costs[layout]["positions"])
    study.save(path / "seal-axis.json", dict(baseline=winner, main_seal_sha256=study.digest(path / "seal.json"),
                                             new_vocabulary_sha256=fingerprints, calibration=costs,
                                             start_utc=begin, end_utc=study.utc()))


def measure(path, phase, cases, legs, tables):
    begin = study.utc()
    metadata = [row for row, _ in cases]
    families = study.batches_for(metadata, "family")
    labels = [metadata[first]["family"] for first in families[:, 0]]
    summary, actual = {}, {}
    with (path / f"control-{phase}-rows.jsonl").open("x", encoding="utf-8") as output:
        for label, layout, key in legs:
            table = tables.get(key)
            packets = []
            bills = defaultdict(Counter)
            for item, grid in cases:
                packet, parts = codec.encode(grid, layout, table)
                if codec.decode(packet, layout, table) != grid or len(packet) != sum(parts.values()):
                    raise ValueError(f"control failed exact reconstruction or billing: {phase}, {label}, {item['id']}")
                packets.append(packet)
                family = item["family"]
                bills[family].update(parts)
                bills[family].update(dict(observed=len(grid.values), area=len(grid.states), samples=1))
                identity = sha256(np.asarray(packet, dtype="<i8").tobytes()).hexdigest()
                payload = sha256(np.asarray(packet[4 + packet[3]:], dtype="<i8").tobytes()).hexdigest()
                output.write(json.dumps(dict(id=item["id"], parent=item["parent"], family=family, arm=label,
                                             atoms=len(packet), sha256=identity, payload_sha256=payload,
                                             parts=parts), separators=(",", ":")) + "\n")
                if phase == "topology-matched" and layout in ("row", "column"):
                    family_base, variant = family.rsplit("-", 1)
                    pair = item["parent"], family_base, label
                    if variant == "random":
                        actual[pair] = payload
                    elif actual.pop(pair, None) != payload:
                        raise ValueError("the fixed linear layout does not preserve equal masked value streams")
            batch = study.pad_examples(packets, families)
            per_family = defaultdict(list)
            for family, width, lengths in zip(labels, batch["widths"], batch["lengths"], strict=True):
                paid = int(width) * study.BATCH
                active = int(lengths.sum())
                bills[family].update(dict(positions=paid, active=active, padding=paid - active))
                per_family[family].append(paid)
            summary[label] = dict(layout=layout, vocabulary=key, total=study.measure_arrays(batch),
                                  families=bills, block_positions=per_family)
            print(f"{phase} {label} {len(cases)} reversible inputs, {batch['ids'].size} paid slots", flush=True)
    if actual:
        raise ValueError("unpaired topology controls")
    study.save(path / f"control-{phase}.json", dict(start_utc=begin, end_utc=study.utc(), cases=len(cases), arms=summary))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("vocabulary", "topology-natural", "topology-matched", "scale", "axis",
                                          "no-merge", "anchors", "aspect"))
    parser.add_argument("--run", type=Path, default=study.RUN)
    args = parser.parse_args()
    process = psutil.Process()
    process.nice(psutil.IDLE_PRIORITY_CLASS)
    process.cpu_affinity([0])
    path, phase = args.run, args.phase
    baseline, tables = study.frozen(path)
    layouts = (baseline, "tile-local")
    legs = [("raw", "raw", None), *((layout, layout, layout) for layout in layouts)]
    if phase in ("vocabulary", "axis", "no-merge", "anchors"):
        if phase == "axis":
            fit_axes(path, baseline, tables)
            legs.extend((layout, layout, layout) for layout in codec.AXIS_LAYOUTS)
        elif phase == "anchors":
            legs = [(codec.BOUNDED_LAYOUT, codec.BOUNDED_LAYOUT, "tile-local")]
        elif phase == "no-merge":
            tables["base-only"] = codec.Vocabulary(())
            legs = [("raw", "raw", None), *((layout, layout, "base-only") for layout in layouts)]
        else:
            legs = [(f"{layout}/{key}", layout, key) for layout in layouts for key in layouts]
        rows = study.cases_at(path, "development")
        cases = [(row, study.grid_at(row)) for row in rows]
    elif phase == "scale":
        cases = list(scale(path))
    elif phase == "aspect":
        cases = list(aspect())
        seal = study.read(path / "seal-axis.json")
        axis = seal["baseline"]
        if axis not in tables:
            table = study.checked(path / f"vocabulary-{axis}.json", seal["new_vocabulary_sha256"][axis])
            tables[axis] = codec.Vocabulary(study.read(table)["rules"])
        legs = [("raw", "raw", None), (axis, axis, axis), ("tile-local", "tile-local", "tile-local"),
                (codec.BOUNDED_LAYOUT, codec.BOUNDED_LAYOUT, "tile-local")]
    else:
        cases = list(topology(path, baseline, phase == "topology-matched"))
    measure(path, phase, cases, legs, tables)


if __name__ == "__main__":
    main()
