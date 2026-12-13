"""Freeze and pack paired next-original-integer targets on previously registered synthetic domains."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import psutil

import irregular_domain_codec as codec
from irregular_domain_reads import AddressedPacket
import irregular_domain_study as study


RUN = Path("tmp/2026-11-30-irregular-ar")
ROLES = ("fit", "calibration", "development")
FIT_FAMILIES = ("rectangle", "holes", "sparse20")
ARMS = ("raw", "row-up", codec.BOUNDED_LAYOUT)
CAP = 16
ADAPTER = 5
TYPES = ("pad", "height", "width", "geometry-mode", "geometry-length", "geometry", "original",
         "word", "escape", "escaped", "target-row", "target-column", "tap", "unavailable-tap")
PAD, HEIGHT, WIDTH, MODE, GLENGTH, GEOM, ORIGINAL, WORD, ESC, ESC_VALUE, QUERY_R, QUERY_C, TAP, MISSING = range(len(TYPES))


def dictionaries(source):
    _, frozen = study.frozen(source)
    axis = study.read(source / "seal-axis.json")
    study.checked(source / "seal.json", axis["main_seal_sha256"])
    if axis["baseline"] != ARMS[1]:
        raise ValueError("the registered single-axis baseline changed")
    path = study.checked(source / f"vocabulary-{ARMS[1]}.json", axis["new_vocabulary_sha256"][ARMS[1]])
    return {ARMS[0]: None, ARMS[1]: codec.Vocabulary(study.read(path)["rules"]), ARMS[2]: frozen["tile-local"]}


def target_offsets(true_support, quantity, center):
    occupied = np.flatnonzero(true_support.ravel())
    if center is None:
        selections = np.floor(np.linspace(.35, .95, quantity) * (len(occupied) - 1)).astype(int)
        chosen = occupied[selections]
    else:
        closest = np.lexsort((occupied, np.abs(occupied - center)))
        chosen = np.sort(occupied[closest[:quantity]])
    if np.unique(chosen).size != quantity:
        raise ValueError("not enough distinct true targets in the registered shape")
    return chosen.tolist()


def targets_at(source, role):
    rows = study.cases_at(source, role)
    complete = {(row["parent"], row["family"]): row for row in rows}
    chosen_families = set(FIT_FAMILIES if role == "fit" else study.FAMILIES)
    quantity = 16 if role == "fit" else 8
    for row in rows:
        family, parent = row["family"], row["parent"]
        if family not in chosen_families:
            continue
        full_record = complete[parent, "holes"] if family == "prefix" else row
        grid = study.grid_at(full_record)
        if grid.states.count(codec.UNKNOWN):
            raise ValueError("a target source must be a fully known underlying support")
        shape = grid.height, grid.width
        present = np.frombuffer(grid.states, dtype=np.uint8).reshape(shape) == codec.OBSERVED
        values = np.zeros(shape, dtype=np.int32)
        values[present] = grid.values
        cuts = target_offsets(present, quantity, row["cut"] if family == "prefix" else None)
        for cut in cuts:
            yield dict(id=f"{row['id']}:{cut}", parent=parent, identity=row["identity"], family=family,
                       signal=row["signal"], h=grid.height, w=grid.width, cut=cut, target=int(values.flat[cut])), values, present


def count_before_read(dependencies, point):
    """Only inspect public dependency edges, stopping before any integer lookup."""
    needed, pending = set(), [point]
    while pending:
        node = pending.pop()
        if node in needed:
            continue
        needed.add(node)
        if len(needed) > CAP:
            return CAP + 1
        pending.extend(dependencies[node])
    return len(needed)


def tags(packet, parts, vocabulary):
    end = codec.GEOMETRY_HEADER + parts["geometry"]
    tags = [HEIGHT, WIDTH, MODE, GLENGTH] + [GEOM] * parts["geometry"]
    if vocabulary is None:
        tags.extend([ORIGINAL] * parts["content"])
    else:
        tags.extend([ORIGINAL] * parts["anchors"])
        index = end + parts["anchors"]
        while index < len(packet):
            if packet[index] == vocabulary.escape:
                tags.extend((ESC, ESC_VALUE))
                index += 2
            else:
                tags.append(WORD)
                index += 1
    if len(tags) != len(packet):
        raise ValueError("every packed atom needs one unambiguous input field")
    return tags


def inputs_for(grid, cut, vocabularies, verify=True):
    if not 0 <= cut < len(grid.states) or grid.states[cut:] != bytes([codec.UNKNOWN]) * (len(grid.states) - cut):
        raise ValueError("no target or suffix state may be present in the model input")
    row, column = divmod(cut, grid.width)
    candidates = (cut - 1 if column else -1, cut - grid.width if row else -1,
                  cut - grid.width - 1 if row and column else -1)
    packet_by_arm, readers, paid, potential = {}, {}, {}, {}
    for arm, vocabulary in vocabularies.items():
        atoms, parts = codec.encode(grid, arm, vocabulary)
        if sum(parts.values()) != len(atoms) or (verify and codec.decode(atoms, arm, vocabulary) != grid):
            raise ValueError("a model packet could not recover its full observed integer prefix")
        reader = AddressedPacket(atoms, arm, vocabulary)
        potential[arm] = [count_before_read(reader.dependencies, point) if point in reader.dependencies else 0
                          for point in candidates]
        packet_by_arm[arm] = atoms, tags(atoms, parts, vocabulary)
        readers[arm] = reader
        paid[arm] = {**parts, "target_coordinate": 2, "read_slots": 3}
    accepted = [all(0 < lengths[i] <= CAP for lengths in potential.values()) for i in range(3)]
    selected = [p for p, usable in zip(candidates, accepted, strict=True) if usable]
    taps, costs = None, {}
    for arm, reader in readers.items():
        values, original_values, source_atoms = reader.lookup(selected)
        if original_values > CAP * len(selected):
            raise ValueError("selection exceeded the measured joint read bound")
        data = [values[p] if usable else 0 for p, usable in zip(candidates, accepted, strict=True)]
        atoms, kinds = packet_by_arm[arm]
        atoms.extend([row, column, *data])
        kinds.extend([QUERY_R, QUERY_C, *(TAP if usable else MISSING for usable in accepted)])
        if taps is not None and taps != data:
            raise ValueError("the common tap exposes a different integer between arms")
        taps = data
        costs[arm] = dict(potential=potential[arm], original_values=original_values, source_atoms=source_atoms)
    return packet_by_arm, dict(reads=costs, accepted=accepted, coordinates=list(candidates), values=taps, parts=paid)


def packed_path(run, role, arm):
    return run / f"packed-{role}-{arm}.npz"


def freeze(run, source, one_role=None):
    run.mkdir(parents=True, exist_ok=True)
    vocabularies = dictionaries(source)
    seals = {name: study.digest(file) for name, file in (
        ("protocol.json", source / "protocol.json"), ("seal.json", source / "seal.json"),
        ("seal-axis.json", source / "seal-axis.json"))}
    if not (run / "protocol.json").exists():
        study.save(run / "protocol.json", dict(source=str(source), source_seals=seals, family_fit=FIT_FAMILIES,
                                              arms=ARMS, types=TYPES, cap_per_query=CAP, adapter_positions=ADAPTER,
                                              batch=study.BATCH, role_samples=(4608, 1536, 6144), start_utc=study.utc()))
    elif study.read(run / "protocol.json")["source_seals"] != seals:
        raise ValueError("registered source changed between packing roles")
    for role in ((one_role,) if one_role else ROLES):
        freeze_role(run, source, role, vocabularies)


def freeze_role(run, source, role, vocabularies):
    began = study.utc()
    file = run / f"targets-{role}.jsonl"
    all_rows = {arm: [[], [], [0]] for arm in vocabularies}
    identities, keys, family_counts = set(), set(), Counter()
    counterfactuals = 0
    with file.open("x", encoding="utf-8") as output:
        for i, (target, values, present) in enumerate(targets_at(source, role)):
            cut = target["cut"]
            visible = study.snapshot(values, present, cut)
            packets, receipts = inputs_for(visible, cut, vocabularies)
            if i % 83 == 0:
                shadow_values, shadow_present = values.copy(), present.copy()
                shadow_values.ravel()[cut:] ^= np.int32(0x54B12F2D)
                shadow_present.ravel()[cut:] = ~present.ravel()[cut:]
                shadow = study.snapshot(shadow_values, shadow_present, cut)
                repeat, repeated_receipt = inputs_for(shadow, cut, vocabularies, verify=False)
                if (not present.flat[cut] or shadow_present.flat[cut] or shadow_values.flat[cut] == values.flat[cut]
                        or repeat != packets or repeated_receipt != receipts):
                    raise ValueError("hidden target or suffix altered the current input")
                counterfactuals += 1
            for arm, (atoms, kinds) in packets.items():
                destination, fields, offsets = all_rows[arm]
                destination.append(np.asarray(atoms, dtype=np.int64))
                fields.append(np.asarray(kinds, dtype=np.uint8))
                offsets.append(offsets[-1] + len(atoms))
            key = target["id"]
            if key in keys:
                raise ValueError("same case key appeared twice in a role")
            keys.add(key)
            identities.add(target["identity"])
            family_counts[target["family"]] += 1
            prefix_hash = sha256(visible.states + np.asarray(visible.values, dtype="<i4").tobytes()).hexdigest()
            output.write(json.dumps({**target, **receipts, "observed": len(visible.values), "prefix_sha256": prefix_hash},
                                    separators=(",", ":")) + "\n")
    contents = {}
    for arm, (atoms, kinds, offsets) in all_rows.items():
        out = packed_path(run, role, arm)
        if out.exists():
            raise FileExistsError(out)
        np.savez_compressed(out, atoms=np.concatenate(atoms), kinds=np.concatenate(kinds), offsets=np.asarray(offsets))
        contents[arm] = {"sha256": study.digest(out), "active_positions": offsets[-1]}
    study.save(run / f"seal-{role}.json", dict(target_sha256=study.digest(file), count=len(keys), identities=sorted(identities),
                                               families=family_counts, arm_inputs=contents, suffix_checks=counterfactuals,
                                               start_utc=began, end_utc=study.utc()))
    print(role, len(keys), family_counts, "counterfactuals", counterfactuals, flush=True)


def read_role(run, role, arm):
    seal = study.read(run / f"seal-{role}.json")
    target_file = study.checked(run / f"targets-{role}.jsonl", seal["target_sha256"])
    rows = study.read_lines(target_file)
    path = study.checked(packed_path(run, role, arm), seal["arm_inputs"][arm]["sha256"])
    with np.load(path, allow_pickle=False) as packed:
        atoms, kinds, offsets = (packed[name] for name in ("atoms", "kinds", "offsets"))
    if (len(rows) != seal["count"] or len(offsets) != len(rows) + 1 or offsets[0] != 0
            or offsets[-1] != len(atoms) or len(atoms) != len(kinds) or np.any(np.diff(offsets) < ADAPTER + codec.GEOMETRY_HEADER)):
        raise ValueError("packed arrays do not cover the registered role")
    return rows, atoms, kinds, offsets


def pin(cpu=0):
    process = psutil.Process()
    process.nice(psutil.IDLE_PRIORITY_CLASS)
    process.cpu_affinity([cpu])
    return process


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default=RUN, type=Path)
    parser.add_argument("--source", default=study.RUN, type=Path)
    parser.add_argument("--role", choices=ROLES)
    args = parser.parse_args()
    pin()
    freeze(args.run, args.source, args.role)
