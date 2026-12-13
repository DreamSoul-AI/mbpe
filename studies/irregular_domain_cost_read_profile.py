"""Time map construction, cap checks, and selective inverse using exact observed packets."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time

import numpy as np

import irregular_domain_ar_data as data
from irregular_domain_cost_inputs import ARMS, RUN, Cases, Prepared, read_fields
from irregular_domain_reads import AddressedPacket
import irregular_domain_study as study


def profile(cases, run, arm, gate):
    table = data.dictionaries(cases.source_grids)[arm] if arm != "raw" else None
    packets = Prepared(run, cases.role, arm, "packed", gate)
    read_cache = Prepared(run, cases.role, arm, "read-cache", gate)
    now = time.perf_counter_ns
    phases = dict.fromkeys(("raw_rank_read", "build_address_map", "check_cap", "selective_inverse"), 0)
    touched = inverses = accepted = 0
    per_case = []
    for index in cases.indices(8):
        values, mask = cases.original[index]
        cut = cases.rows[index]["cut"]
        visible = study.snapshot(values, mask, cut)
        atoms, _ = packets.packed(index)
        atoms = atoms[:-data.ADAPTER].tolist()
        expected_taps, expected_kinds = read_cache.cached_read(index)
        begin = now()
        if arm == "raw":
            taps, kinds, info = read_fields(visible, atoms, arm, table, cut, 4+atoms[3])
            selected = sum(kind == data.TAP for kind in kinds)
            phases["raw_rank_read"] += now() - begin
            original, source_atoms = info["originals"], info["touched"]
        else:
            reader = AddressedPacket(atoms, arm, table)
            mapped = now()
            candidates = cases.rows[index]["coordinates"]
            allowed = [p for p in candidates if p in reader.dependencies
                       and data.count_before_read(reader.dependencies, p) <= data.CAP]
            checked = now()
            returned, original, source_atoms = reader.lookup(allowed)
            inverted = now()
            taps = [returned.get(p, 0) for p in candidates]
            kinds = [data.TAP if p in returned else data.MISSING for p in candidates]
            selected = len(allowed)
            phases["build_address_map"] += mapped - begin
            phases["check_cap"] += checked - mapped
            phases["selective_inverse"] += inverted - checked
        per_case.append(now() - begin)
        if (taps, kinds) != (expected_taps, expected_kinds) or original > data.CAP * selected:
            raise ValueError("the isolated read path changed values or bypassed the closure cap")
        accepted += selected
        inverses += original
        touched += source_atoms
    expected = gate["roles"][cases.role][arm]
    if (inverses, touched) != (expected["original_values"], expected["source_atoms"]):
        raise ValueError("the isolated read path changed the recorded source atom cost")
    return dict(arm=arm, targets=len(per_case), taps=accepted, source_atoms=touched, inverse_integers=inverses,
                phase_ns=phases, p50_read_ns=float(np.median(per_case)), p95_read_ns=float(np.quantile(per_case, .95)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=RUN)
    parser.add_argument("--source", type=Path, default=data.RUN)
    args = parser.parse_args()
    data.pin()
    gate = study.read(args.run / "gate.json")
    cases = Cases(args.source, "development")
    output = args.run / "isolated-read.jsonl"
    with output.open("x", encoding="utf-8") as file:
        for turn in range(4):
            for arm in ARMS if turn % 2 == 0 else ARMS[::-1]:
                started = datetime.now(timezone.utc).isoformat()
                outcome = profile(cases, args.run, arm, gate)
                file.write(json.dumps(dict(round=turn+1, start_utc=started, end_utc=study.utc(), **outcome)) + "\n")
                file.flush()
                print(arm, turn+1, outcome["phase_ns"], flush=True)
