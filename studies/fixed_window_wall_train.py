"""Measure end-to-end CPU updates, then reconstruct exact time-budget checkpoints."""

import argparse
from collections import defaultdict
import math
from pathlib import Path
import time

import numpy as np
import psutil
import torch

import fixed_window_wall_data as data


RGB, MONO = data.rgb_check.rgb, data.mono
BENCH = MONO.bench
ARMS = ("raw", "native")
STEP_COLUMNS = ("begin_ns", "end_ns", "paid", "active", "block", "cursor")
BLOCK_COLUMNS = ("begin_ns", "gather_ns", "end_ns", "n", "cursor", "first_step")
MAX_STEPS = 100_000
NS = 1_000_000_000


def case_path(run, name, seed, arm):
    return run/f"{name}-{seed}-{arm}"


def model_and_kernel(run, name, seed, arm, *, initial=True, training=True):
    start = time.perf_counter_ns()
    if arm == "raw":
        dictionary = None
    elif name == "cifar":
        dictionary = data.rgb_check.registered_dictionary()
    else:
        dictionary = data.local_vocab.get_codec(data.local_vocab.RUN, "mnist")
    read = time.perf_counter_ns()
    if name == "cifar":
        if arm == "native":
            kernel = RGB.RGBKernel.create(RGB.RUN/RGB.LIBRARY, dictionary)
            model = RGB.RGBReadout(dictionary, seed)
        else:
            kernel = None
            model = RGB.original.routing.new_model("raw", seed, None, None)
    elif arm == "native":
        kernel = MONO.Kernel.create(MONO.RUN/MONO.LIBRARY, dictionary)
        model = MONO.ColdReadout(dictionary)
    else:
        kernel = None
        model = data.mnist.GrayReadout("raw", 4, None, seed)
    routed = time.perf_counter_ns()
    if initial:
        model.load_state_dict(torch.load(run/name/f"initial-{seed}.pt", weights_only=True))
    torch.manual_seed(seed)
    model.train(training)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001) if training else None
    ready = time.perf_counter_ns()
    return model, kernel, optimizer, dict(dictionary=read-start, public_route_and_head=routed-read, initial_and_optimizer=ready-routed)


def block_for(name, images, meta, kernel, cursor, n):
    selected = {key:meta[key][cursor:cursor+n] for key in data.KEYS}
    cuts = selected["cuts"]
    gather = RGB.codecs.windows if name == "cifar" else data.mnist.visible
    observed = gather(images, selected["rows"], cuts)
    loaded = time.perf_counter_ns()
    if kernel is None:
        ids = observed.astype(np.uint16)
        lengths, taps = np.full(n, data.WINDOW, dtype=np.int64), None
    else:
        ids, lengths, taps = kernel.block(observed, cuts)
    return dict(selected, ids=ids, lengths=lengths), taps, loaded


def tensor_input(model, block, taps, offset):
    ids, lengths, cuts, labels = RGB.original.tensor_batch(block, offset)
    if taps is not None:
        model.block_taps = torch.from_numpy(taps[offset:offset+data.BATCH]).long()
    return ids, lengths, cuts, labels


def load_plan(run):
    plan = data.files.read(run/"protocol.json")
    settings = (plan["budget_s"], plan["batch"], plan["chunk"], plan["window"], plan["order"])
    expected = (list(data.BUDGETS), data.BATCH, data.CHUNK, data.WINDOW, [list(case) for case in data.ORDER])
    if settings != expected or plan["learning_rate"] != .001:
        raise ValueError("The time budget, run order or model input contract changed")
    return plan


def train(run, name, seed, arm, *, replay=None):
    plan = load_plan(run)
    path = case_path(run, name, seed, arm)
    if replay is None:
        path.mkdir()
    max_steps = MAX_STEPS if replay is None else replay["terminal_steps"]
    steps = np.empty((max_steps, len(STEP_COLUMNS)), dtype=np.int64)
    losses = np.empty(max_steps, dtype=np.float64)
    block_data = []
    index, completed = 0, 0
    started_utc = data.files.utc()
    cpu_start = time.process_time_ns()
    start = time.perf_counter_ns()
    images = np.load(run/name/"fit-images.npy", allow_pickle=False)
    meta = data.fields(run/name/f"train-{seed}.npz", data.KEYS)
    loaded = time.perf_counter_ns()
    model, kernel, optimizer, portions = model_and_kernel(run, name, seed, arm)
    ready = time.perf_counter_ns()
    epoch = len(meta["rows"])
    if epoch != plan["roles"][name]["train_epoch"]:
        raise ValueError("The input schedule does not match the frozen epoch")
    deadline = start+data.BUDGETS[-1]*NS
    wanted = set() if replay is None else set(replay["score_steps"])
    replay_dir = path/"replay"
    if replay is not None:
        replay_dir.mkdir()
        if 0 in wanted:
            torch.save(model.state_dict(), replay_dir/"step-000000.pt")

    while completed < max_steps and (replay is not None or time.perf_counter_ns() < deadline):
        cursor = completed * data.BATCH % epoch
        size = min(data.CHUNK, epoch-cursor)
        block_start = time.perf_counter_ns()
        current, taps, gathered = block_for(name, images, meta, kernel, cursor, size)
        encoded = time.perf_counter_ns()
        block_data.append((block_start-start, gathered-start, encoded-start, size, cursor, completed+1))
        for offset in range(0, size, data.BATCH):
            ticking = time.perf_counter_ns()
            if (replay is None and ticking >= deadline) or completed >= max_steps:
                break
            ids, lengths, cuts, labels = tensor_input(model, current, taps, offset)
            loss = BENCH.step_for(model, ids, cuts, labels, optimizer)
            ended = time.perf_counter_ns()
            if not math.isfinite(loss):
                raise FloatingPointError("The real original-byte loss became nonfinite")
            steps[completed] = ticking-start, ended-start, ids.numel(), int(lengths.sum()), index, cursor+offset
            losses[completed] = loss
            completed += 1
            if completed in wanted:
                torch.save(model.state_dict(), replay_dir/f"step-{completed:06}.pt")
        if taps is not None:
            model.block_taps = None
        index += 1
    finish = time.perf_counter_ns()
    cpu = time.process_time_ns()-cpu_start
    ended_utc = data.files.utc()
    if completed == 0 or (replay is None and completed == MAX_STEPS):
        raise ValueError("Time budget produced no work or exhausted the safety allocation")
    payload = dict(steps=steps[:completed], loss=losses[:completed], blocks=np.asarray(block_data,dtype=np.int64))
    if replay is None:
        write_training(path, payload, model, optimizer,
                       dict(dataset=name, seed=seed, arm=arm, start_utc=started_utc, end_utc=ended_utc,
                            wall_ns=finish-start, cpu_ns=cpu, input_load_ns=loaded-start, ready_ns=ready-start,
                            preparation_ns=portions, first_block_begin_ns=int(payload["blocks"][0,0]),
                            completed_steps=completed, epoch_targets=epoch, step_columns=STEP_COLUMNS,
                            block_columns=BLOCK_COLUMNS, affinity=psutil.Process().cpu_affinity(),
                            threads=torch.get_num_threads(), protocol_sha256=data.digest(run/"protocol.json")))
    else:
        verify_replay(path, replay, payload, model, optimizer, finish-start, cpu)


def write_training(path, payload, model, optimizer, result):
    data.write_arrays(path/"trace.npz", **payload)
    torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict()), path/"terminal.pt")
    result.update(trace_sha256=data.digest(path/"trace.npz"), terminal_sha256=data.digest(path/"terminal.pt"))
    data.files.save(path/"timing.json", result)
    ends = payload["steps"][:, 1]
    print(path.name, "budget steps", [int(np.searchsorted(ends, second*NS, side="right")) for second in data.BUDGETS],
          "wall", result["wall_ns"]/NS, flush=True)


def trace_at(path):
    info = data.files.read(path/"timing.json")
    arrays = data.fields(data.check_path(path/"trace.npz", info["trace_sha256"]), ("steps", "loss", "blocks"))
    if info["step_columns"] != list(STEP_COLUMNS) or info["block_columns"] != list(BLOCK_COLUMNS):
        raise ValueError("The timed record columns changed")
    return info, arrays


def stops_for(run):
    plan = load_plan(run)
    result = {}
    for name in data.DATASETS:
        for seed in data.SEEDS:
            sides = {}
            for arm in ARMS:
                path = case_path(run,name,seed,arm)
                info, trace = trace_at(path)
                if info["protocol_sha256"] != data.digest(run/"protocol.json"):
                    raise ValueError("A timed arm belongs to a different protocol")
                ends = trace["steps"][:,1]
                if (len(ends) != info["completed_steps"] or not (np.diff(ends) > 0).all()
                        or info["wall_ns"] < max(data.BUDGETS)*NS or (ends>max(data.BUDGETS)*NS).sum() > 1):
                    raise ValueError("A live arm did not bracket the deadline correctly")
                numbers = {str(s):int(np.searchsorted(ends,s*NS,side="right")) for s in plan["budget_s"]}
                sides[arm] = dict(terminal_steps=len(ends), time_steps=numbers)
            common = {str(s):min(result["time_steps"][str(s)] for result in sides.values()) for s in data.BUDGETS}
            for arm, record in sides.items():
                record["common_steps"] = common
                record["score_steps"] = sorted({0, *record["time_steps"].values(), *common.values()})
                result[case_path(run,name,seed,arm).name] = record
    data.files.save(run/"stops.json", result)
    print(result, flush=True)


def verify_replay(path, replay, payload, model, optimizer, wall, cpu):
    info, old = trace_at(path)
    np.testing.assert_array_equal(payload["steps"][:,2:], old["steps"][:,2:])
    np.testing.assert_array_equal(payload["loss"], old["loss"])
    common_blocks = min(len(payload["blocks"]), len(old["blocks"]))
    np.testing.assert_array_equal(payload["blocks"][:common_blocks,3:], old["blocks"][:common_blocks,3:])
    final = torch.load(data.check_path(path/"terminal.pt", info["terminal_sha256"]), weights_only=True)
    torch.testing.assert_close(model.state_dict(), final["model"], rtol=0, atol=0)
    torch.testing.assert_close(optimizer.state_dict(), final["optimizer"], rtol=0, atol=0)
    proof = {key:data.digest(path/"replay"/f"step-{key:06}.pt") for key in replay["score_steps"]}
    data.files.save(path/"replay.json", dict(trace_sha256=info["trace_sha256"], terminal_sha256=info["terminal_sha256"],
                    steps=replay["terminal_steps"], step_records_exact=True, optimizer_and_model_exact=True,
                    wall_ns=wall, cpu_ns=cpu, checkpoints=proof))
    print(path.name, "deterministic replay", replay["terminal_steps"], "save", replay["score_steps"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("time", "stops", "replay"))
    parser.add_argument("--run", type=Path, default=data.RUN)
    parser.add_argument("--dataset", choices=data.DATASETS)
    parser.add_argument("--seed", type=int, choices=data.SEEDS)
    parser.add_argument("--arm", choices=ARMS)
    args = parser.parse_args()
    data.mnist.history.configure_cpu()
    torch.use_deterministic_algorithms(True)
    if psutil.Process().cpu_affinity() != [0] or torch.get_num_threads() != 1:
        raise ValueError("The experiment must use CPU 0 and a single model thread")
    if args.phase == "stops":
        stops_for(args.run)
        return
    if (args.dataset, args.seed, args.arm) not in data.ORDER:
        parser.error("a registered dataset, arm and seed are required")
    replay = None
    if args.phase == "replay":
        name = case_path(args.run,args.dataset,args.seed,args.arm).name
        replay = data.files.read(args.run/"stops.json")[name]
    train(args.run,args.dataset,args.seed,args.arm,replay=replay)


if __name__ == "__main__":
    main()
