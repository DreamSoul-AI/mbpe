"""Replay the original-value fit to the existing BPE arm's paid position budget."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

import generic_window_data as inputs
import generic_window_eval as evaluation
import generic_window_head as model


DATA = inputs.DATA
PAIRS = {"bpe-vs-capped-raw": ("capped-raw", "bpe-full"), "raw-cap-minus-full": ("raw-full", "capped-raw")}


def replay(run, previous, name, seed, ctx, out):
    original = evaluation.arm_path(run, name, seed, "raw")
    bpe = evaluation.arm_path(run, name, seed, "bpe")
    fit = DATA.files.read(original / "fit.json")
    bpe_fit = DATA.files.read(bpe / "fit.json")
    trace_file = DATA.check_path(original / "trace.npz", fit["trace_sha256"])
    with np.load(trace_file, allow_pickle=False) as trace:
        costs, nll = trace["paid"], trace["loss"]
    spent = np.cumsum(costs, dtype=np.int64)
    cap = bpe_fit["paid"]
    stop = int(np.searchsorted(spent, cap, side="right"))
    half = fit["steps"] // 2
    if not half <= stop < fit["steps"] or not spent[stop - 1] <= cap < spent[stop]:
        raise ValueError("The existing BPE budget has no comparable original-value stop in range")
    train, streams, _ = inputs.panel(previous, name, f"train-{seed}")
    initial = DATA.check_path(model.state_path(run, name, seed), fit["initial_sha256"])
    half_checkpoint = DATA.check_path(original / "half.pt", fit["half_sha256"])
    half_state = torch.load(half_checkpoint, weights_only=True)
    head = model.initialized(ctx, seed)
    head.load_state_dict(torch.load(initial, weights_only=True))
    optimizer = torch.optim.AdamW(head.parameters(), lr=0.001)
    for step in range(1, stop + 1):
        offset = (step - 1) * inputs.BATCH
        ids, cut, y, physical = model.batch(streams["raw"], train["cuts"], train["labels"], offset)
        optimizer.zero_grad(set_to_none=True)
        loss = F.cross_entropy(head(ids, cut), y)
        if loss.item() != nll[step - 1] or physical != costs[step - 1]:
            raise ValueError(f"Original-value deterministic replay diverged at update {step}")
        loss.backward()
        optimizer.step()
        if step == half:
            for key, value in head.state_dict().items():
                torch.testing.assert_close(value, half_state[key], rtol=0, atol=0)
    checkpoint = out / f"{name}-{seed}-capped-raw.pt"
    torch.save(head.state_dict(), checkpoint)
    ledger = dict(raw_steps=stop, raw_positions=int(spent[stop - 1]), bpe_steps=bpe_fit["steps"], bpe_positions=cap,
                  unspent=int(cap - spent[stop - 1]), checked_steps=stop, half_state_bitwise_equal=True,
                  raw_trace_sha256=fit["trace_sha256"], checkpoint_sha256=DATA.digest(checkpoint))
    return head.eval(), ledger


def run_study(run):
    previous, _ = inputs.qualified(run)
    destination = run / "same-paid"
    destination.mkdir()
    report = {}
    for name in DATA.DATASETS:
        ctx = inputs.prior.context(name)
        meta, streams, _ = inputs.panel(previous, name, "dev")
        classes = evaluation.images_by_class(previous, name)
        estimates, bills, values = {}, {}, {}
        for seed in DATA.SEEDS:
            head, bills[str(seed)] = replay(run, previous, name, seed, ctx, destination)
            saved = evaluation.read_scores(run, name, seed, meta, ("raw", "bpe"))
            result, paid = evaluation.score(head, meta, streams["raw"])
            assert paid == inputs.positions(streams["raw"])["paid"]
            values[seed] = {"raw-full": saved["raw-full"], "bpe-full": saved["bpe-full"], "capped-raw": result}
            estimates[str(seed)] = evaluation.summarize(values[seed], PAIRS, meta, classes, seed)
            DATA.write_arrays(destination / f"{name}-{seed}.npz", **meta, **values[seed])
            print(name, seed, bills[str(seed)], estimates[str(seed)]["bpe-vs-capped-raw"]["all"]["delta"], flush=True)
        report[name] = dict(by_seed=estimates, counts=bills,
                            seed_mean=evaluation.summarize(evaluation.merged(values), PAIRS, meta, classes, 286531))
    DATA.files.save(destination / "report.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=inputs.RUN)
    args = parser.parse_args()
    inputs.prior.HISTORY.configure_cpu()
    torch.use_deterministic_algorithms(True)
    run_study(args.run)
