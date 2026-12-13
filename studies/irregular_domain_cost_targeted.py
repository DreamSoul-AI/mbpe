"""Use the current encoder's public route to read only required offsets from the same BPE words."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np
import torch

import irregular_domain_ar as ar
import irregular_domain_ar_data as data
import irregular_domain_codec as codec
from irregular_domain_cost import PHASE_KEYS, SEED, bundle, evaluate_batch, optimizer_step
from irregular_domain_cost_inputs import ARMS, PROFILES, RUN, Cases, Prepared, checkpoint, pack_batch
import irregular_domain_study as study


def limited_dependencies(dependencies, start):
    closure, pending = set(), [start]
    while pending:
        point = pending.pop()
        if point in closure:
            continue
        closure.add(point)
        if len(closure) > data.CAP:
            return None
        pending.extend(dependencies[point])
    return closure


def inverse_needed(atoms, anchor_begin, anchor_count, plan, needed, vocab):
    if not needed:
        return {}, set()
    anchor, residual = anchor_begin, 0
    requested, relevant = [], []
    decoded, touched = {}, set()
    for index, parents in plan:
        if index in needed:
            relevant.append((index, parents))
            if parents:
                requested.append((residual, index))
            else:
                decoded[index] = atoms[anchor]
                touched.add(anchor)
        if parents:
            residual += 1
        else:
            anchor += 1
    word, begin, item = anchor_begin + anchor_count, 0, 0
    while item < len(requested):
        token = atoms[word]
        escaped = token == vocab.escape
        raw = (atoms[word+1],) if escaped else vocab.expansions[token]
        stop = begin + len(raw)
        while item < len(requested) and requested[item][0] < stop:
            address, index = requested[item]
            decoded[index] = raw[address - begin]
            touched.add(word)
            if escaped:
                touched.add(word+1)
            item += 1
        begin = stop
        word += 2 if escaped else 1
    for index, parents in relevant:
        if parents:
            decoded[index] += codec.predict(parents, decoded)
            if not codec.integer(decoded[index], codec.MIN_VALUE, codec.MAX_VALUE):
                raise ValueError("selective recovery left the signed integer domain")
    return decoded, touched


def targeted_input(cases, index, vocab, clock=None, changed=None):
    now = time.perf_counter_ns
    values, mask = cases.original[index] if changed is None else changed
    cut = cases.rows[index]["cut"]
    a = now()
    grid = study.snapshot(values, mask, cut)
    b = now()
    mode, geometry = codec.geometry(grid.states)
    header = [grid.height, grid.width, mode, len(geometry)]
    c = now()
    plan = codec.routes(grid.width, grid.states, codec.BOUNDED_LAYOUT)
    anchors, deltas = codec.differences(grid, plan)
    d = now()
    content, escapes = vocab.parse(deltas, "minimum")
    atoms = header + geometry + anchors + content
    e = now()
    row, col = divmod(cut, grid.width)
    probes = (cut-1 if col else -1, cut-grid.width if row else -1,
              cut-grid.width-1 if row and col else -1)
    dependencies = dict(plan) if any(p >= 0 and grid.states[p] == codec.OBSERVED for p in probes) else {}
    permitted, needed, potential = set(), set(), []
    for p in probes:
        if p not in dependencies:
            potential.append(0)
            continue
        closure = limited_dependencies(dependencies, p)
        potential.append(data.CAP + 1 if closure is None else len(closure))
        if closure is not None:
            permitted.add(p)
            needed.update(closure)
    decoded, touched = inverse_needed(atoms, len(header)+len(geometry), len(anchors), plan, needed, vocab)
    f = now()
    bill = dict(geometry=len(geometry), anchors=len(anchors), content=len(content)-2*escapes,
                escape_markers=escapes, escaped_values=escapes)
    kinds = data.tags(atoms, bill, vocab)
    atoms.extend([row, col, *(decoded[p] if p in permitted else 0 for p in probes)])
    kinds.extend([data.QUERY_R, data.QUERY_C, *(data.TAP if p in permitted else data.MISSING for p in probes)])
    if clock is not None:
        for name, delta in zip(("prefix", "geometry", "transform_and_anchors", "parse", "read", "fields"),
                               (b-a, c-b, d-c, e-d, f-e, now()-f), strict=True):
            clock[name] += delta
    return atoms, kinds, dict(potential=potential, source_atoms=len(touched), originals=len(needed))


def qualify(cases, run, vocab, gate, width):
    arm = codec.BOUNDED_LAYOUT
    checked = Prepared(run, cases.role, arm, "packed", gate)
    n = atoms = originals = alternatives = 0
    for index in cases.indices(width):
        packet, kinds, reads = targeted_input(cases, index, vocab)
        reference = checked.packed(index)
        if (not np.array_equal(packet, reference[0]) or not np.array_equal(kinds, reference[1])
                or reads["potential"] != cases.rows[index]["reads"][arm]["potential"]):
            raise ValueError("targeted map changed the observed packet or permitted sources")
        atoms += reads["source_atoms"]
        originals += reads["originals"]
        n += 1
        if n % 97 == 0:
            values, mask = cases.original[index]
            cut = cases.rows[index]["cut"]
            altered_values, altered_mask = values.copy(), mask.copy()
            altered_values.flat[cut:] ^= np.int32(0x38234D1F)
            altered_mask.flat[cut:] = ~mask.flat[cut:]
            if targeted_input(cases, index, vocab, changed=(altered_values, altered_mask)) != (packet, kinds, reads):
                raise ValueError("targeted path read unseen target or suffix")
            alternatives += 1
    baseline = gate["roles"][cases.role][arm]
    if width == 8 and (atoms, originals) != (baseline["source_atoms"], baseline["original_values"]):
        raise ValueError("targeted path changed selective support accounting")
    return dict(targets=n, unknown_suffix_cases=alternatives, source_atoms=atoms, original_values=originals)


def trial(run, cases, gate, variant, update, width):
    arm = "raw" if variant == "raw" else codec.BOUNDED_LAYOUT
    clock = dict.fromkeys(PHASE_KEYS, 0)
    wall_start, cpu_start, utc = time.perf_counter_ns(), time.process_time_ns(), study.utc()
    model, optimizer = checkpoint(run, arm, SEED, update)
    before_step = optimizer_step(optimizer)
    vocab = None if arm == "raw" else data.dictionaries(cases.source_grids)[arm]
    prepared = Prepared(run, cases.role, arm, "cold", gate)
    setup = time.perf_counter_ns()
    order = cases.indices(width)
    loss = paid = active = 0
    durations = []
    with torch.set_grad_enabled(update):
        for indices in order.reshape(-1, width):
            requested = time.perf_counter_ns()
            if variant == "targeted":
                prepared_inputs = [targeted_input(cases, index, vocab, clock)[:2] for index in indices]
                start = time.perf_counter_ns()
                tensors = pack_batch(prepared_inputs, [cases.rows[index]["target"] for index in indices])
                clock["batch"] += time.perf_counter_ns() - start
            else:
                tensors = bundle(cases, arm, vocab, prepared, indices, clock)
            score, _, _, _ = evaluate_batch(model, optimizer, tensors, clock)
            durations.append(time.perf_counter_ns() - requested)
            loss += score
            paid += tensors[0].numel()
            active += int((tensors[1] != data.PAD).sum())
    wall, cpu = time.perf_counter_ns()-wall_start, time.process_time_ns()-cpu_start
    order_sha = sha256(order.astype("<i8").tobytes()).hexdigest()
    expected = gate["roles"][cases.role][arm]["expected"][str(width)]
    if (paid, active, order_sha) != (expected["paid"], expected["active"], expected["order_sha256"]):
        raise ValueError("same-code read profile changed actual B8 positions")
    p50, p95 = np.quantile(durations, (.5, .95))
    return dict(variant=variant, arm=arm, targets=len(order), positions=paid, active=active, batch=width,
                order_sha256=order_sha, actual_updates=optimizer_step(optimizer)-before_step,
                sum_NLL=loss, weights_sha256=ar.model_hash(model), setup_ns=setup-wall_start,
                wall_ns=wall, cpu_ns=cpu, phases_ns=clock, start_utc=utc, end_utc=study.utc(),
                request_p50_ns=float(p50), request_p95_ns=float(p95))


def measure(run, source, task, width):
    started = study.utc()
    gate = study.read(run / "gate.json")
    cases = Cases(source, PROFILES[task])
    vocab = data.dictionaries(cases.source_grids)[codec.BOUNDED_LAYOUT]
    verification = qualify(cases, run, vocab, gate, width)
    label = task if width == 8 else f"{task}-b1"
    study.save(run / f"targeted-{label}-gate.json", dict(start_utc=started, end_utc=study.utc(), **verification))
    options = ("raw", "cold", "targeted")
    frozen_outcomes = {}
    with (run / f"targeted-{label}.jsonl").open("x", encoding="utf-8") as f:
        for round_number in range(3):
            for variant in options[round_number:] + options[:round_number]:
                row = trial(run, cases, gate, variant, task == "update", width)
                expected = frozen_outcomes.setdefault(row["arm"], (row["sum_NLL"], row["weights_sha256"]))
                if expected != (row["sum_NLL"], row["weights_sha256"]):
                    raise ValueError("the targeted route changed loss or the resulting weights")
                f.write(json.dumps(dict(round=round_number+1, **row)) + "\n")
                f.flush()
                print(task, round_number+1, variant, row["wall_ns"], row["phases_ns"]["read"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=tuple(PROFILES))
    parser.add_argument("--width", type=int, choices=(1, 8), default=8)
    parser.add_argument("--run", type=Path, default=RUN)
    parser.add_argument("--source", type=Path, default=data.RUN)
    args = parser.parse_args()
    data.pin()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    measure(args.run, args.source, args.task, args.width)
