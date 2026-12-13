"""Check canonical masks, rejected atoms and counterfactual future observations."""

import argparse
from hashlib import sha256
from itertools import product
from pathlib import Path
import time

import numpy as np
import psutil

import irregular_domain_codec as codec
import irregular_domain_study as study


def rejected(function, *args):
    try:
        function(*args)
    except ValueError:
        return
    raise AssertionError(f"invalid input accepted by {function.__name__}: {args[:-1]}")


def fixture_gate():
    table = codec.Vocabulary([(255, 255), (511, 511), (254, 255), (255, 256)])
    boundary = (codec.Grid(0, 5, b"", ()), codec.Grid(5, 0, b"", ()),
                codec.Grid(2, 3, bytes([codec.HOLE] * 6), ()),
                codec.Grid(2, 3, bytes([codec.UNKNOWN] * 6), ()),
                codec.Grid(1, 5, b"\x02\x02\x02\x02\x02", (codec.MIN_VALUE, codec.MAX_VALUE, codec.MIN_VALUE, 0, 0)),
                codec.Grid(2, 2, b"\x02\x01\x00\x02", (0, codec.MAX_VALUE)))
    normal = 0
    modes = set()
    layouts = ("raw", *codec.LAYOUTS)
    grids = (codec.Grid(2, 4, bytes(states), tuple((i % 3) - 1 for i, state in enumerate(states)
                                                   if state == codec.OBSERVED))
             for states in product(range(3), repeat=8))
    for grid in (*boundary, *grids):
        for layout in layouts:
            packet, parts = codec.encode(grid, layout, table)
            if codec.decode(packet, layout, table) != grid or sum(parts.values()) != len(packet):
                raise ValueError("fixture roundtrip or atom accounting failed")
            modes.add(packet[2])
            normal += 1
    if modes != {codec.RUNS, codec.TRITS, codec.SPARSE}:
        raise ValueError("fixtures missed a geometry mode")
    probes = {
        "negative_axis": [-1, 2, 0, 0], "axis_above_public_limit": [97, 1, 0, 0],
        "truncated": [1, 2, 0], "invalid_mode": [1, 2, 3, 0],
        "negative_mask_width": [1, 2, 0, -1], "wrong_mask_width": [1, 2, 0, 1],
        "mask_run_overflow": [1, 2, 0, 1, 14], "two_same_runs": [1, 2, 0, 2, 0, 0],
        "mask_underfill": [1, 2, 0, 1, 2], "mask_noncanonical_mode": [1, 2, 1, 1, 8, 0, 255],
        "mask_trit_padding": [1, 2, 1, 1, 9], "mask_trit_domain": [1, 2, 1, 1, 243],
        "duplicate_coordinate": [1, 2, 2, 2, 1, 1], "out_of_bounds_coordinate": [1, 2, 2, 1, 5],
        "no_anchor": [1, 2, 0, 1, 5], "out_of_bounds_original": [1, 2, 0, 1, 5, codec.MAX_VALUE + 1, 0],
        "missing_token": [1, 2, 0, 1, 5, 0], "long_expansion": [1, 2, 0, 1, 5, 0, 512],
        "extra_token": [1, 2, 0, 1, 5, 0, 255, 255], "unknown_token_id": [1, 2, 0, 1, 5, 0, table.escape + 1],
        "missing_esc_value": [1, 2, 0, 1, 5, 0, table.escape],
        "inside_base_esc": [1, 2, 0, 1, 5, 0, table.escape, -42],
        "out_of_bounds_residual": [1, 2, 0, 1, 5, 0, table.escape, -codec.MAX_DELTA - 1],
        "restoration_overflow": [1, 2, 0, 1, 5, codec.MAX_VALUE, 256],
        "padding_in_payload": [1, 2, 0, 1, 5, 0, codec.PAD],
    }
    for packet in probes.values():
        rejected(codec.decode, packet, "column", table)
    rejected(codec.Vocabulary, ((511, 255),))
    rejected(codec.Vocabulary, ((255, 255), (255, 255)))
    rejected(codec.Grid, 1, 1, b"\x01", (0,))
    rejected(codec.Grid, 1, 1, b"\x02", (True,))
    rejected(codec.Grid, 1, 1, b"\x03", ())
    original = codec.encode(codec.Grid(1, 2, b"\x00\x02", (0,)), "raw")[0]
    other = codec.encode(codec.Grid(1, 2, b"\x02\x00", (0,)), "raw")[0]
    if len(original) != len(other) or codec.decode(original, "raw") == codec.decode(other, "raw"):
        raise ValueError("same-cardinality mask witness must be a distinct valid payload")
    identity = lambda packet: sha256(np.asarray(packet, dtype="<i8").tobytes()).hexdigest()
    if identity(original) == identity(other):
        raise ValueError("the valid alternate shape did not change the external packet digest")
    return dict(normal_roundtrips=normal, geometry_modes=sorted(modes), rejected=len(probes) + 5,
                rejected_names=sorted(probes), original_mask_sha256=identity(original), different_mask_sha256=identity(other))


def complete_prefix(path):
    baseline, tables = study.frozen(path)
    rows = study.cases_at(path, "development")
    lookup = {(item["parent"], item["family"]): item for item in rows}
    arms = ("raw", baseline, "tile-linear", "tile-local")
    results = []
    for parent in range(2 * len(study.SIGNALS)):
        begin = time.perf_counter()
        full = study.grid_at(lookup[parent, "rectangle"])
        holes = study.grid_at(lookup[parent, "holes"])
        shape = full.height, full.width
        values = np.asarray(full.values, dtype=np.int32).reshape(shape)
        present = np.frombuffer(holes.states, dtype=np.uint8).reshape(shape) == codec.OBSERVED
        other_values = np.bitwise_xor(values, np.int32(0x42336789))
        packet_stream = sha256()
        for cut in range(1 + values.size):
            changed_values = values.copy()
            changed_mask = present.copy()
            changed_values.flat[cut:] = other_values.flat[cut:]
            changed_mask.flat[cut:] = ~present.flat[cut:]
            observed = study.snapshot(values, present, cut)
            changed = study.snapshot(changed_values, changed_mask, cut)
            if observed != changed or observed.states.count(codec.UNKNOWN) != values.size - cut:
                raise ValueError("future values or mask were disclosed in a prefix")
            for arm in arms:
                table = tables.get(arm)
                packet, _ = codec.encode(observed, arm, table)
                other, _ = codec.encode(changed, arm, table)
                if packet != other or codec.decode(packet, arm, table) != observed:
                    raise ValueError(f"future-mask invariance or causal inverse failure at {parent}, {cut}, {arm}")
                packet_stream.update(len(packet).to_bytes(4, "little"))
                packet_stream.update(np.asarray(packet, dtype="<i8").tobytes())
        result = dict(parent=parent, identity=lookup[parent, "rectangle"]["identity"], shape=shape,
                      comparisons=(1 + values.size) * len(arms), layouts=arms,
                      sha256=packet_stream.hexdigest(), elapsed_seconds=time.perf_counter() - begin)
        results.append(result)
        print(result, flush=True)
    return results


def address_gate():
    from irregular_domain_reads import AddressedPacket

    vocab = codec.Vocabulary([(255, 255)])
    observed = codec.Grid(2, 4, b"\x02\x02\x00\x02\x02\x02\x02\x01", (0, 0, codec.MIN_VALUE, 0, 0, codec.MAX_VALUE))
    expected = {0: 0, 1: 0, 3: codec.MIN_VALUE, 4: 0, 5: 0, 6: codec.MAX_VALUE}
    layouts = ("raw", *codec.LAYOUTS, *codec.AXIS_LAYOUTS, codec.BOUNDED_LAYOUT)
    bad = 0
    for layout in layouts:
        table = None if layout == "raw" else vocab
        packet, _ = codec.encode(observed, layout, table)
        reader = AddressedPacket(packet, layout, table)
        if reader.lookup(tuple(expected))[0] != expected:
            raise ValueError("complete coordinate check did not recover the observed integers")
        for point in (2, 7, -1, 8, True):
            rejected(reader.lookup, (point,))
            bad += 1
        rejected(reader.with_coordinates, 3)
        invalid_header = [*packet[:3], 9999, *packet[4:]]
        rejected(AddressedPacket, invalid_header, layout, table)
        append_coordinate_positions = reader.with_coordinates(2)
        rejected(AddressedPacket, append_coordinate_positions, layout, table)
        bad += 3
    rejected(AddressedPacket, [1, 2, 0, 1, 5], "column", vocab)
    rejected(AddressedPacket, [1, 2, 0, 1, 5, 0, vocab.escape], "column", vocab)
    rejected(AddressedPacket, [1, 2, 0, 1, 5, 0, vocab.escape, 42], "column", vocab)
    overflow = AddressedPacket([1, 2, 0, 1, 5, codec.MAX_VALUE, 256], "column", vocab)
    rejected(overflow.lookup, (1,))
    return dict(layouts=len(layouts), coordinates=len(expected) * len(layouts), rejected=bad + 4)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("gate", "prefix", "address-gate"))
    parser.add_argument("--run", type=Path, default=study.RUN)
    args = parser.parse_args()
    process = psutil.Process()
    process.nice(psutil.IDLE_PRIORITY_CLASS)
    process.cpu_affinity([0])
    begin = study.utc()
    if args.phase == "address-gate":
        result = address_gate()
    elif args.phase == "gate":
        result = fixture_gate()
    else:
        result = complete_prefix(args.run)
    study.save(args.run / f"{args.phase}-checks.json", {"start_utc": begin, "end_utc": study.utc(), "results": result})


if __name__ == "__main__":
    main()
