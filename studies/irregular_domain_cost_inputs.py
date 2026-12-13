"""First-use and explicitly cached inputs for the frozen own-read CPU experiment."""

from hashlib import sha256
from pathlib import Path
import time

import numpy as np
import torch

import irregular_domain_ar as ar
import irregular_domain_ar_data as data
import irregular_domain_ar_read_control as short
import irregular_domain_codec as codec
from irregular_domain_cost_rebuild import ARMS, RUN
from irregular_domain_reads import AddressedPacket
import irregular_domain_study as study


PHASES = ("prefix", "geometry", "transform_and_anchors", "parse", "read", "fields")
MODES = ("cold", "read-cache", "packed")
PROFILES = {"forward": "development", "update": "fit"}


class Cases:
    def __init__(self, source, role):
        self.source, self.role = source, role
        protocol = study.read(source / "protocol.json")
        self.source_grids = Path(protocol["source"])
        for name, content_hash in protocol["source_seals"].items():
            study.checked(self.source_grids / name, content_hash)
        seal = study.read(source / f"seal-{role}.json")
        self.target_hash = seal["target_sha256"]
        rows = study.read_lines(study.checked(source / f"targets-{role}.jsonl", self.target_hash))
        self.rows, self.original = rows, []
        for row, (reconstructed, values, mask) in zip(rows, data.targets_at(self.source_grids, role), strict=True):
            if any(row[key] != value for key, value in reconstructed.items()):
                raise ValueError("first-use pipeline changed the registered original target")
            self.original.append((values, mask))
        self.order = np.lexsort(([r["cut"] for r in rows], [r["parent"] for r in rows], [r["family"] for r in rows]))

    def indices(self, width):
        if width == 8:
            return self.order
        if width != 1 or self.role != "development":
            raise ValueError("only the registered B1 development profile is available")
        after = []
        for family in study.FAMILIES:
            selected = [i for i in self.order if self.rows[i]["family"] == family]
            after.extend(selected[:128])
        return np.asarray(after, dtype=np.int64)


def read_fields(grid, atoms, layout, vocab, cut, header):
    row, col = divmod(cut, grid.width)
    probes = (cut - 1 if col else -1, cut - grid.width if row else -1,
              cut - grid.width - 1 if row and col else -1)
    if layout == "raw":
        known = [p for p in probes if p >= 0 and grid.states[p] == codec.OBSERVED]
        values = {p: atoms[header + grid.states[:p].count(codec.OBSERVED)] for p in known}
        originals = touched = len(known)
        potential = [int(p in values) for p in probes]
    else:
        reader = AddressedPacket(atoms, layout, vocab)
        potential = [data.count_before_read(reader.dependencies, p) if p in reader.dependencies else 0 for p in probes]
        known = [p for p, count in zip(probes, potential, strict=True) if 0 < count <= data.CAP]
        values, originals, touched = reader.lookup(known)
    taps = [values.get(p, 0) for p in probes]
    fields = [data.TAP if p in values else data.MISSING for p in probes]
    if originals > data.CAP * len(known):
        raise ValueError("first-use queries exceeded the per-read original-value bound")
    return taps, fields, dict(probes=list(probes), potential=potential, touched=touched, originals=originals)


def first_input(cases, index, arm, vocab, saved=None, changed=None, clock=None):
    now = time.perf_counter_ns
    values, mask = cases.original[index] if changed is None else changed
    cut = cases.rows[index]["cut"]
    t0 = now()
    grid = study.snapshot(values, mask, cut)
    t1 = now()
    mode, geometry = codec.geometry(grid.states)
    header = [grid.height, grid.width, mode, len(geometry)]
    t2 = now()
    if arm == "raw":
        anchors, deltas = [], None
    else:
        anchors, deltas = codec.differences(grid, codec.routes(grid.width, grid.states, arm))
    t3 = now()
    if arm == "raw":
        content, escapes = list(grid.values), 0
    else:
        content, escapes = vocab.parse(deltas, "minimum")
    atoms = header + geometry + anchors + content
    t4 = now()
    if saved is None:
        taps, fields, reads = read_fields(grid, atoms, arm, vocab, cut, len(header) + len(geometry))
    else:
        taps, fields = saved
        reads = None
    t5 = now()
    bill = dict(shape=2, geometry_control=2, geometry=len(geometry), anchors=len(anchors),
                content=len(content) - 2 * escapes, escape_markers=escapes, escaped_values=escapes)
    kinds = data.tags(atoms, bill, vocab)
    row, column = divmod(cut, grid.width)
    atoms.extend([row, column, *taps])
    kinds.extend([data.QUERY_R, data.QUERY_C, *fields])
    if clock is not None:
        bounds = (t0, t1, t2, t3, t4, t5, now())
        for stage, a, b in zip(PHASES, bounds[:-1], bounds[1:], strict=True):
            clock[stage] += b - a
    return atoms, kinds, reads, bill


def pack_batch(items, labels):
    lengths = [len(atoms) for atoms, _ in items]
    matrix = np.full((len(items), max(lengths)), codec.PAD, dtype=np.int64)
    kinds = np.full(matrix.shape, data.PAD, dtype=np.uint8)
    for index, (atoms, fields) in enumerate(items):
        matrix[index, :lengths[index]] = atoms
        kinds[index, :lengths[index]] = fields
    return torch.from_numpy(matrix), torch.from_numpy(kinds), torch.from_numpy(np.asarray(labels, dtype=np.int64))


def cache_path(run, role, arm, mode):
    return run / f"{mode}-{role}-{arm}.npz"


class Prepared:
    def __init__(self, run, role, arm, mode, gate):
        if mode not in MODES:
            raise ValueError("unknown input reuse contract")
        self.mode = mode
        if mode == "cold":
            self.bytes = 0
            return
        path = cache_path(run, role, arm, mode)
        study.checked(path, gate["roles"][role][arm]["cache_sha256"][mode])
        with np.load(path, allow_pickle=False) as source:
            self.arrays = {name: source[name] for name in source.files}
        self.bytes = sum(value.nbytes for value in self.arrays.values())

    def cached_read(self, index):
        return self.arrays["taps"][index].tolist(), self.arrays["fields"][index].tolist()

    def packed(self, index):
        lo, hi = self.arrays["offsets"][index:index + 2]
        return self.arrays["atoms"][lo:hi], self.arrays["kinds"][lo:hi]


def checkpoint(run, arm, seed, update):
    receipt = study.read(run / f"rebuild-{arm}-{seed}.json")
    archive = study.checked(run / f"weights-{arm}-{seed}.pt", receipt["checkpoint_sha256"])
    state = torch.load(archive, map_location="cpu", weights_only=True)
    model = ar.Readout()
    model.load_state_dict(state["model"])
    model.train(update)
    optimizer = None
    if update:
        optimizer = torch.optim.AdamW(model.parameters(), lr=ar.LR)
        optimizer.load_state_dict(state["optimizer"])
    return model, optimizer


def check_cache(run, cases, arm, vocab):
    started = time.perf_counter_ns()
    prior = ar.Panel(cases.source, cases.role, arm)
    prior_reads = short.own_reads(prior, arm, vocab)
    arrays, fields, offsets, taps, tap_kinds = [], [], [0], [], []
    clock = dict.fromkeys(PHASES, 0)
    ancestors = touched = negative = 0
    matched_bills = dict()
    for index, row in enumerate(cases.rows):
        atoms, kinds, reads, bill = first_input(cases, index, arm, vocab, clock=clock)
        lo, hi = prior.offsets[index:index + 2]
        if (not np.array_equal(atoms, prior.atoms[lo:hi]) or not np.array_equal(kinds, prior.kinds[lo:hi])
                or reads["probes"] != row["coordinates"] or reads["potential"] != row["reads"][arm]["potential"]):
            raise ValueError("cold packet, types, lookup addresses, or cap differ from archived own input")
        if index % 97 == 0:
            cut = row["cut"]
            source_values, source_mask = cases.original[index]
            changed_values, changed_mask = source_values.copy(), source_mask.copy()
            changed_values.ravel()[cut:] ^= np.int32(0x643DEE5B)
            changed_mask.ravel()[cut:] = ~source_mask.ravel()[cut:]
            if first_input(cases, index, arm, vocab, changed=(changed_values, changed_mask))[:3] != (atoms, kinds, reads):
                raise ValueError("target or unseen suffix influenced a first-use input")
            negative += 1
        arrays.append(np.asarray(atoms, dtype=np.int64))
        fields.append(np.asarray(kinds, dtype=np.uint8))
        offsets.append(offsets[-1] + len(atoms))
        taps.append(atoms[-3:])
        tap_kinds.append(kinds[-3:])
        ancestors += reads["originals"]
        touched += reads["touched"]
        for field, positions in bill.items():
            matched_bills[field] = matched_bills.get(field, 0) + positions
    if (ancestors, touched) != (prior_reads["original_values"], prior_reads["source_atoms"]):
        raise ValueError("first-use selected reads do not match the original union counters")
    payload = {
        "read-cache": dict(taps=np.asarray(taps, dtype=np.int64), fields=np.asarray(tap_kinds, dtype=np.uint8)),
        "packed": dict(atoms=np.concatenate(arrays), kinds=np.concatenate(fields), offsets=np.asarray(offsets)),
    }
    digests, sizes, time_store = {}, {}, {}
    for name, entries in payload.items():
        path = cache_path(run, cases.role, arm, name)
        if path.exists():
            raise FileExistsError(path)
        before = time.perf_counter_ns()
        np.savez_compressed(path, **entries)
        time_store[name] = time.perf_counter_ns() - before
        sizes[name] = sum(array.nbytes for array in entries.values())
        digests[name] = study.digest(path)
    return dict(verified_targets=len(cases.rows), counterfactual_targets=negative, original_values=ancestors,
                source_atoms=touched, checked_active_positions=offsets[-1], build_with_verification_ns=time.perf_counter_ns()-started,
                build_stages_ns=clock, serialization_ns=time_store, cache_sha256=digests, cache_bytes=sizes,
                positions_by_field=matched_bills)
