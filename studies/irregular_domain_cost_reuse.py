"""Measure cumulative build and repeated in-memory B8 reuse on one fixed diagnostic panel."""

import argparse
from pathlib import Path
import time

import numpy as np
import torch

import irregular_domain_ar_data as data
from irregular_domain_cost import PHASE_KEYS, SEED, evaluate_batch
from irregular_domain_cost_inputs import ARMS, RUN, Cases, Prepared, checkpoint, first_input, pack_batch
import irregular_domain_study as study


MILESTONES = (1, 8, 32, 64, 128)


def build(run, cases, arm, gate, selected):
    now = time.perf_counter_ns
    startup = now()
    model, _ = checkpoint(run, arm, SEED, False)
    vocabulary = None if arm == "raw" else data.dictionaries(cases.source_grids)[arm]
    ready = now()
    packets = []
    for index in selected:
        atoms, kinds, _, _ = first_input(cases, index, arm, vocabulary)
        packets.append((np.asarray(atoms, dtype=np.int64), np.asarray(kinds, dtype=np.uint8)))
    duration = now() - ready
    expected = Prepared(run, cases.role, arm, "packed", gate)
    for index, packet in zip(selected, packets, strict=True):
        if any(not np.array_equal(a, b) for a, b in zip(packet, expected.packed(index), strict=True)):
            raise ValueError("the reuse diagnostic expanded or modified the fixed encoded input")
    cache_bytes = sum(atoms.nbytes + kinds.nbytes for atoms, kinds in packets)
    return dict(model=model, packets=packets, setup_ns=ready-startup, build_ns=duration, cache_array_bytes=cache_bytes)


def replay(cases, selected, prepared):
    begin = time.perf_counter_ns()
    clock = dict.fromkeys(PHASE_KEYS, 0)
    score = 0.
    paid = 0
    with torch.no_grad():
        for i, indices in enumerate(selected.reshape(-1, study.BATCH)):
            batch = pack_batch(prepared["packets"][i*study.BATCH:(i+1)*study.BATCH],
                               [cases.rows[int(index)]["target"] for index in indices])
            paid += batch[0].numel()
            score += evaluate_batch(prepared["model"], None, batch, clock)[0]
    return time.perf_counter_ns()-begin, score, paid


def measure(run, source, full=False):
    cases = Cases(source, "development")
    gate = study.read(run / "gate.json")
    selected = cases.indices(8 if full else 1)
    checkpoints = (1, 8, 32, 64, 96) if full else MILESTONES
    orders = (ARMS,) if full else (ARMS, ARMS[::-1])
    for initial_order in orders:
        stamp = study.utc()
        both = {arm: build(run, cases, arm, gate, selected) for arm in initial_order}
        totals = dict.fromkeys(ARMS, 0)
        known = {}
        milestones = {}
        for turn in range(1, checkpoints[-1]+1):
            for arm in initial_order if turn % 2 else initial_order[::-1]:
                elapsed, score, paid = replay(cases, selected, both[arm])
                if known.setdefault(arm, (score, paid)) != (score, paid):
                    raise ValueError("reused input changed full per-pass NLL or actual padding")
                totals[arm] += elapsed
            if turn in checkpoints:
                milestones[str(turn)] = {arm: dict(passes_ns=totals[arm], total_ns=totals[arm] + both[arm]["setup_ns"] + both[arm]["build_ns"])
                                          for arm in ARMS}
                print(turn, milestones[str(turn)], flush=True)
        result = {arm: {key: both[arm][key] for key in ("setup_ns", "build_ns", "cache_array_bytes")}
                  | dict(positions_per_pass=known[arm][1], NLL_per_pass=known[arm][0]) for arm in ARMS}
        output = dict(targets_per_pass=len(selected), arms=result, passes=milestones, initial_order=initial_order,
                      start_utc=stamp, end_utc=study.utc())
        name = "reuse-full-development.json" if full else f"reuse-first-{initial_order[0]}.json"
        study.save(run / name, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=RUN)
    parser.add_argument("--source", type=Path, default=data.RUN)
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args()
    data.pin()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    measure(args.run, args.source, full=args.full)
