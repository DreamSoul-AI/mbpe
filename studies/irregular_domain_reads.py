"""Resolve selected observed coordinates and measure optional coordinate positions."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import psutil

import irregular_domain_codec as codec
import irregular_domain_study as study


class AddressedPacket:
    def __init__(self, atoms, layout, vocabulary):
        self.atoms = atoms
        self.vocabulary = vocabulary
        _, width, self.states, self.header = codec.read_header(atoms)
        self.order = codec.routes(width, self.states, "row" if layout == "raw" else layout)
        if layout == "raw":
            self.order = [(index, ()) for index, _ in self.order]
        anchor_count = sum(not sources for _, sources in self.order)
        residuals = [index for index, sources in self.order if sources]
        self.slots = {}
        self.spans = []
        anchor = self.header
        for index, sources in self.order:
            if not sources:
                if anchor >= len(atoms) or not codec.integer(atoms[anchor], codec.MIN_VALUE, codec.MAX_VALUE):
                    raise ValueError("invalid addressed anchor")
                self.slots[index] = (anchor,)
                self.spans.append((index, index))
                anchor += 1
        cursor = 0
        atom = self.header + anchor_count
        while atom < len(atoms):
            token = atoms[atom]
            if vocabulary is None or not codec.integer(token, 0, vocabulary.escape):
                raise ValueError("invalid addressed content atom")
            if token == vocabulary.escape:
                if (atom + 1 == len(atoms) or not codec.integer(atoms[atom + 1], -codec.MAX_DELTA, codec.MAX_DELTA)
                        or abs(atoms[atom + 1]) <= codec.SMALL):
                    raise ValueError("invalid addressed escaped integer")
                extent = 1
                indices = (atom, atom + 1)
            else:
                extent = len(vocabulary.expansions[token])
                indices = (atom,)
            positions = residuals[cursor:cursor + extent]
            if len(positions) != extent:
                raise ValueError("token fields exceed visible residual coordinates")
            for offset, index in enumerate(positions):
                self.slots[index] = (*indices, offset)
            self.spans.append((positions[0], positions[-1]))
            atom += len(indices)
            cursor += extent
        if cursor != len(residuals) or len(self.slots) != self.states.count(codec.OBSERVED):
            raise ValueError("not all observed coordinates have a reversible address")
        self.dependencies = dict(self.order)
        self.rank = {index: position for position, (index, _) in enumerate(self.order)}

    def lookup(self, targets):
        targets = tuple(targets)
        if any(not codec.integer(index, 0, len(self.states) - 1) for index in targets):
            raise ValueError("the coordinate lies outside the declared grid")
        required, pending = set(), list(targets)
        while pending:
            index = pending.pop()
            if index in required:
                continue
            if index not in self.dependencies:
                raise ValueError("the coordinate is outside, absent, or still unknown")
            required.add(index)
            pending.extend(self.dependencies[index])
        values, data_atoms = {}, set()
        for index in sorted(required, key=self.rank.__getitem__):
            parts = self.slots[index]
            parents = self.dependencies[index]
            if not parents:
                values[index] = self.atoms[parts[0]]
                data_atoms.add(parts[0])
                continue
            data_atoms.update(parts[:-1])
            if len(parts) == 3:
                residual = self.atoms[parts[1]]
            else:
                residual = self.vocabulary.expansions[self.atoms[parts[0]]][parts[1]]
            value = codec.predict(parents, values) + residual
            if not codec.integer(value, codec.MIN_VALUE, codec.MAX_VALUE):
                raise ValueError("addressed residual reconstructs outside the integer domain")
            values[index] = value
        return {point: values[point] for point in targets}, len(required), len(data_atoms)

    def with_coordinates(self, extent):
        if not codec.integer(extent, 0, 2):
            raise ValueError("explicit coordinates must supply neither, one, or both endpoints")
        return self.atoms + [index for start, end in self.spans for index in (start, end)[:extent]]


def probe_points(case, grid):
    cut = case["cut"]
    row, column = divmod(cut, grid.width)
    candidates = (cut - 1 if column else -1, cut - grid.width if row else -1,
                  cut - grid.width - 1 if row and column else -1)
    return tuple(index for index in candidates if index >= 0 and grid.states[index] == codec.OBSERVED)


def measure(path, bounded=False):
    begin = study.utc()
    baseline, dictionaries = study.frozen(path)
    axis = study.read(path / "seal-axis.json")
    study.checked(path / "seal.json", axis["main_seal_sha256"])
    for layout, fingerprint in axis["new_vocabulary_sha256"].items():
        package = study.checked(path / f"vocabulary-{layout}.json", fingerprint)
        dictionaries[layout] = codec.Vocabulary(study.read(package)["rules"])
    cases = [row for row in study.cases_at(path, "development") if row["family"] == "prefix"]
    schedule = study.batches_for(cases, "family")
    summary = {}
    arms = (codec.BOUNDED_LAYOUT,) if bounded else tuple(dict.fromkeys(("raw", baseline, axis["baseline"], "tile-local")))
    for arm in arms:
        dictionary = dictionaries.get("tile-local" if bounded else arm)
        packets = {size: [] for size in (0, 1, 2)}
        totals = Counter()
        max_single = 0
        for case in cases:
            grid = study.grid_at(case)
            packet, _ = codec.encode(grid, arm, dictionary)
            addressed = AddressedPacket(packet, arm, dictionary)
            wanted = probe_points(case, grid)
            original = dict(zip((i for i, state in enumerate(grid.states) if state == codec.OBSERVED), grid.values, strict=True))
            values, ancestors, atoms = addressed.lookup(wanted)
            if values != {index: original[index] for index in wanted}:
                raise ValueError("selective visible-coordinate read changed an integer")
            for point in wanted:
                _, single_ancestors, _ = addressed.lookup((point,))
                max_single = max(max_single, single_ancestors)
                if bounded and single_ancestors > codec.TILE**2:
                    raise ValueError("a bounded read exceeded one tile")
            try:
                addressed.lookup((case["cut"],))
            except ValueError:
                pass
            else:
                raise ValueError("selective reader accepted an unknown coordinate")
            totals.update(dict(queried_inputs=bool(wanted), query_integers=len(wanted), inverse_integers=ancestors,
                               source_data_atoms=atoms, geometry_atoms=addressed.header,
                               explicit_start_atoms=len(addressed.spans)))
            for size in packets:
                with_coordinates = addressed.with_coordinates(size)
                explicit = with_coordinates[len(packet):]
                if (len(explicit) != size * len(addressed.spans)
                        or any(grid.states[index] != codec.OBSERVED for index in explicit)):
                    raise ValueError("explicit coordinates included a hole or an unknown cell")
                packets[size].append(with_coordinates)
        totals = dict(totals)
        totals["max_single_inverse_integers"] = max_single
        billing = {}
        for size, atoms in packets.items():
            batch = study.pad_examples(atoms, schedule)
            billing[str(size)] = study.measure_arrays(batch)
            target = path / f"coordinates-prefix-{arm}-{size}.npz"
            if target.exists():
                raise FileExistsError(target)
            np.savez_compressed(target, **batch)
        summary[arm] = dict(lookup=totals, position_billing=billing)
        print(arm, summary[arm], flush=True)
    name = "coordinate-reads-anchors.json" if bounded else "coordinate-reads.json"
    study.save(path / name, dict(panels=len(cases), chosen_axis=axis["baseline"], arms=summary,
                                start_utc=begin, end_utc=study.utc()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=study.RUN)
    parser.add_argument("--tile-anchors", action="store_true")
    args = parser.parse_args()
    process = psutil.Process()
    process.nice(psutil.IDLE_PRIORITY_CLASS)
    process.cpu_affinity([0])
    measure(args.run, args.tile_anchors)
