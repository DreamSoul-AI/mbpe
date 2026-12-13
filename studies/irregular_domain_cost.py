"""Timed B1/B8 paths with identical original targets and exact own-read short heads."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np
import psutil
import torch

import irregular_domain_ar as ar
import irregular_domain_ar_data as data
import irregular_domain_ar_read_control as short
from irregular_domain_cost_inputs import (
    ARMS, MODES, PHASES, PROFILES, RUN, Cases, Prepared, cache_path, check_cache, checkpoint, first_input, pack_batch,
)
import irregular_domain_study as study


SEED = ar.SEEDS[0]
PHASE_KEYS = (*PHASES, "reuse_access", "batch", "forward", "score", "update")


def optimizer_step(optimizer):
    if optimizer is None:
        return 0
    steps = {int(moment["step"]) for moment in optimizer.state.values()}
    if len(steps) != 1:
        raise ValueError("optimizer histories have inconsistent update counts")
    return steps.pop()


def bundle(cases, arm, vocab, prepared, indexes, clock):
    packets = []
    for index in indexes:
        index = int(index)
        begin = time.perf_counter_ns()
        if prepared.mode == "packed":
            packets.append(prepared.packed(index))
            clock["reuse_access"] += time.perf_counter_ns() - begin
        else:
            saved = prepared.cached_read(index) if prepared.mode == "read-cache" else None
            if saved is not None:
                clock["reuse_access"] += time.perf_counter_ns() - begin
            atoms, kinds, _, _ = first_input(cases, index, arm, vocab, saved=saved, clock=clock)
            packets.append((atoms, kinds))
    begin = time.perf_counter_ns()
    output = pack_batch(packets, [cases.rows[int(i)]["target"] for i in indexes])
    clock["batch"] += time.perf_counter_ns() - begin
    return output


def evaluate_batch(model, optimizer, batch, clock):
    atoms, kinds, labels = batch
    begin = time.perf_counter_ns()
    logits, center = model(atoms, kinds)
    predicted = time.perf_counter_ns()
    nll, _ = ar.exact_integer_nll(logits.double() if optimizer is None else logits, center, labels)
    score = float(nll.detach().sum())
    scored = time.perf_counter_ns()
    if optimizer is not None:
        optimizer.zero_grad(set_to_none=True)
        nll.mean().backward()
        optimizer.step()
    clock["forward"] += predicted - begin
    clock["score"] += scored - predicted
    clock["update"] += time.perf_counter_ns() - scored if optimizer is not None else 0
    return score, predicted, logits, center


def verify_head(run, cases, arm, gate):
    model, _ = checkpoint(run, arm, SEED, False)
    path = cases.source / f"short-scores-{short.short_label('own', arm, SEED)}.npz"
    receipt = study.read(run / f"rebuild-{arm}-{SEED}.json")
    with np.load(study.checked(path, receipt["original_scores_sha256"]), allow_pickle=False) as archive:
        expected = {key: archive[key] for key in ("order", "targets", "logits", "centers", "nll", "batch_widths")}
    expected_order = cases.indices(8)
    np.testing.assert_array_equal(expected["order"], expected_order)
    prepared = Prepared(run, cases.role, arm, "packed", gate)
    clock = dict.fromkeys(PHASE_KEYS, 0)
    with torch.no_grad():
        for batch, indexes in enumerate(expected_order.reshape(-1, 8)):
            atoms, kinds, labels = bundle(cases, arm, None, prepared, indexes, clock)
            _, _, logits, center = evaluate_batch(model, None, (atoms, kinds, labels), clock)
            nll, _ = ar.exact_integer_nll(logits.double(), center, labels)
            interval = slice(batch * 8, (batch + 1) * 8)
            for key, value in (("logits", logits), ("centers", center), ("nll", nll), ("targets", labels)):
                np.testing.assert_array_equal(value.numpy(), expected[key][interval], err_msg=key)
            if atoms.shape[1] != expected["batch_widths"][batch]:
                raise ValueError("the archived own-read head saw different actual B8 padding")
    return dict(targets=len(expected_order), positions=int(expected["batch_widths"].sum()) * 8, logits_exact=True)


def verify_updates(run, cases, arm, vocab, gate):
    states = []
    for mode in MODES:
        model, opt = checkpoint(run, arm, SEED, True)
        prepared = Prepared(run, cases.role, arm, mode, gate)
        clock = dict.fromkeys(PHASE_KEYS, 0)
        losses = []
        for indexes in cases.indices(8)[:32].reshape(-1, 8):
            tensors = bundle(cases, arm, vocab, prepared, indexes, clock)
            losses.append(evaluate_batch(model, opt, tensors, clock)[0])
        states.append((ar.model_hash(model), optimizer_step(opt), losses))
    if states.count(states[0]) != len(MODES) or states[0][1] != short.SHORT + 4:
        raise ValueError("moving preparation across the timer boundary changed actual updates")
    return dict(updates=4, final_weight_sha256=states[0][0], loss=states[0][2])


def qualify(run, source):
    begin = study.utc()
    grid_source = Path(study.read(source / "protocol.json")["source"])
    vocabularies = data.dictionaries(grid_source)
    gate = {"roles": {}, "development": {}, "update": {}, "start_utc": begin}
    for role in PROFILES.values():
        cases = Cases(source, role)
        gate["roles"][role] = {}
        for arm in ARMS:
            gate["roles"][role][arm] = check_cache(run, cases, arm, vocabularies[arm])
            print("cache", role, arm, gate["roles"][role][arm]["source_atoms"], flush=True)
        with (np.load(cache_path(run, role, "raw", "read-cache"), allow_pickle=False) as raw,
              np.load(cache_path(run, role, ARMS[1], "read-cache"), allow_pickle=False) as bpe):
            if any(not np.array_equal(raw[key], bpe[key]) for key in ("taps", "fields")):
                raise ValueError("layout-dependent selected original values in the paired cost board")
        for arm in ARMS:
            row = gate["roles"][role][arm]
            row["target_sha256"] = cases.target_hash
            with np.load(cache_path(run, role, arm, "packed"), allow_pickle=False) as f:
                lengths = np.diff(f["offsets"])
            row["expected"] = {}
            for width in ((8, 1) if role == "development" else (8,)):
                order = cases.indices(width)
                row["expected"][str(width)] = dict(targets=len(order), active=int(lengths[order].sum()),
                                                  paid=width * int(lengths[order].reshape(-1, width).max(1).sum()),
                                                  order_sha256=sha256(order.astype("<i8").tobytes()).hexdigest())
            if role == "development":
                gate["development"][arm] = verify_head(run, cases, arm, gate)
            else:
                gate["update"][arm] = verify_updates(run, cases, arm, vocabularies[arm], gate)
    gate["end_utc"] = study.utc()
    study.save(run / "gate.json", gate)


def trial(run, cases, arm, mode, width, update, gate, *, memory=False):
    clock = dict.fromkeys(PHASE_KEYS, 0)
    proc = psutil.Process()
    if proc.cpu_affinity() != [0] or torch.get_num_threads() != 1:
        raise ValueError("paired timing needs the registered single CPU worker")
    measure = proc.memory_info
    samples = [measure().rss] if memory else []
    utc = study.utc()
    start, start_cpu = time.perf_counter_ns(), time.process_time_ns()
    model, optimizer = checkpoint(run, arm, SEED, update)
    initial_optimizer = optimizer_step(optimizer)
    after_model = time.perf_counter_ns()
    vocab = data.dictionaries(cases.source_grids)[arm] if arm != "raw" and mode != "packed" else None
    after_vocab = time.perf_counter_ns()
    prepared = Prepared(run, cases.role, arm, mode, gate)
    setup = time.perf_counter_ns()
    if memory:
        samples.append(measure().rss)
    order = cases.indices(width)
    batches = order.reshape(-1, width)
    paid = active = 0
    loss = 0.
    first = None
    durations = []
    with torch.set_grad_enabled(update):
        for i, indices in enumerate(batches):
            requested = time.perf_counter_ns()
            tensors = bundle(cases, arm, vocab, prepared, indices, clock)
            paid += tensors[0].numel()
            active += int((tensors[1] != data.PAD).sum())
            score, predicted, _, _ = evaluate_batch(model, optimizer, tensors, clock)
            loss += score
            if first is None:
                first = predicted - start
            durations.append(time.perf_counter_ns() - requested)
            if memory and i % 64 == 0:
                samples.append(measure().rss)
    elapsed, cpu = time.perf_counter_ns()-start, time.process_time_ns()-start_cpu
    if memory:
        samples.append(measure().rss)
    expected = gate["roles"][cases.role][arm]["expected"][str(width)]
    order_sha = sha256(order.astype("<i8").tobytes()).hexdigest()
    if (len(order), paid, active, order_sha) != (expected["targets"], expected["paid"], expected["active"], expected["order_sha256"]):
        raise ValueError("the timed target, position or B8 schedule differs from the gate")
    final_step = optimizer_step(optimizer)
    if final_step - initial_optimizer != (len(batches) if update else 0):
        raise ValueError("actual optimizer did not advance by declared profiling updates")
    p50, p95 = np.quantile(durations, (.5, .95))
    return dict(arm=arm, mode=mode, role=cases.role, update=update, batch=width,
                targets=len(order), batches=len(batches), positions=paid, active=active, nominal_bf16_bytes=384*paid,
                initial_optimizer_step=initial_optimizer, final_optimizer_step=final_step,
                final_weight_sha256=ar.model_hash(model), sum_NLL=loss,
                order_sha256=order_sha, pid=proc.pid,
                wall_ns=elapsed, cpu_ns=cpu, wall_start_utc=utc, wall_end_utc=study.utc(),
                phases_ns={**clock, "checkpoint_startup": after_model-start, "vocabulary_startup": after_vocab-after_model,
                           "cache_startup": setup-after_vocab}, cache_live_bytes=prepared.bytes,
                first_prediction_ns=first, request_p50_ns=float(p50), request_p95_ns=float(p95), rss_samples=samples)


def measure(run, source, task, width, memory, which_arm=None, which_mode=None):
    gate = study.read(run / "gate.json")
    cases = Cases(source, PROFILES[task])
    if gate["roles"][cases.role][ARMS[0]]["target_sha256"] != cases.target_hash:
        raise ValueError("the timed role changed after qualification")
    modes = MODES if width == 8 else ("cold", "packed")
    if memory:
        trial_row = trial(run, cases, which_arm, which_mode, width, task == "update", gate, memory=True)
        study.save(run / f"memory-{task}-{which_arm}-{which_mode}.json", trial_row)
        return
    output = run / f"{task}-b{width}.jsonl"
    rounds = 4 if width == 8 else 2
    with output.open("x", encoding="utf-8") as receipt:
        observed = {}
        for turn in range(rounds):
            order = turn % len(modes)
            for offset, mode in enumerate(modes[order:] + modes[:order]):
                for arm in (ARMS if (turn + offset) % 2 == 0 else ARMS[::-1]):
                    row = trial(run, cases, arm, mode, width, task == "update", gate)
                    state = row["sum_NLL"], row["final_weight_sha256"]
                    if observed.setdefault(arm, state) != state:
                        raise ValueError("identical timed inputs or updates yielded different model outcomes")
                    receipt.write(json.dumps({"round": turn + 1, **row}, separators=(",", ":")) + "\n")
                    receipt.flush()
                    print(task, width, turn + 1, mode, arm, row["wall_ns"], row["positions"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("gate", "forward", "update", "memory"))
    parser.add_argument("--source", type=Path, default=data.RUN)
    parser.add_argument("--run", type=Path, default=RUN)
    parser.add_argument("--width", type=int, default=8, choices=(1, 8))
    parser.add_argument("--arm", choices=ARMS)
    parser.add_argument("--mode", choices=MODES)
    parser.add_argument("--task", choices=tuple(PROFILES), default="forward")
    args = parser.parse_args()
    data.pin()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if args.phase == "gate":
        qualify(args.run, args.source)
    elif args.phase == "memory":
        if args.arm is None or args.mode is None:
            parser.error("memory requires one arm and one preparation mode")
        measure(args.run, args.source, args.task, 8, True, args.arm, args.mode)
    else:
        measure(args.run, args.source, args.phase, args.width, False)
