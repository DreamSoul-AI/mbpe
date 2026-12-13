"""Measure archived Python input and read back the rolling study's paired results."""

import argparse
import json
from pathlib import Path
from statistics import median
import time

import numpy as np
import psutil
import torch

import fixed_window_rolling as study


def short_groups(groups, remaining=8192):
    selected = []
    for row, cuts, indices in groups:
        selected.append((row, cuts[:remaining], indices[:remaining]))
        remaining -= min(remaining, len(cuts))
        if remaining == 0:
            return selected
    raise ValueError("Too few registered targets for the short input diagnostic")


def legacy_trial(panel, groups, run):
    now = time.perf_counter_ns
    utc, start = study.bench.now(), now()
    kernel, _, _, _ = panel.setup("native", False)
    program = study.StreamProgram(run / "fixed_window_rolling_native.dll", panel.images.shape[1])
    stream = study.Stream(program, "raw")
    phases, total_width = [], 0
    setup = now() - start
    for row, cuts, _ in groups:
        stream.reset()
        values = panel.images[row]
        cursor = 0
        for cut in cuts:
            cut = int(cut)
            before = now()
            while cursor < cut:
                stream.feed(int(values[cursor]))
                cursor += 1
            tokens, lengths, taps = kernel.block(stream.snapshot()[None, :], np.asarray([cut]))
            ids = torch.from_numpy(tokens[:, :int(lengths[0])]).long()
            read_values = torch.from_numpy(taps).long()
            phases.append(now() - before)
            total_width += ids.numel()
            if read_values.shape != (1, study.TAPS):
                raise ValueError("Archived B1 code did not provide the complete read values")
            stream.feed(int(values[cut]))
            cursor += 1
    wall = now() - start
    return dict(arm="legacy", dataset=panel.name, targets=len(phases), positions=total_width,
                wall_ns=wall, setup_wall_ns=setup, order_sha256=study.board_hash(groups),
                phase_total_ns={"input": sum(phases)}, latency_ns={"input": {"p50": float(median(phases))}},
                start_utc=utc, end_utc=study.bench.now())


def validated_board(run, name):
    gate = study.history.read_json(run / "gate.json")
    if gate["sources"] != study.source_hashes(run):
        raise ValueError("The qualified sources changed")
    panel = study.work.load(name)
    groups = study.chronological(panel)
    frozen = gate["panels"][name]
    if frozen["metadata_sha256"] != panel.edge["metadata_sha256"] or frozen["order_sha256"] != study.board_hash(groups):
        raise ValueError("The qualified board changed")
    return panel, groups


def legacy(run, name):
    panel, all_groups = validated_board(run, name)
    groups = short_groups(all_groups)
    arms = ("legacy", "cold", "rolling")
    path = run / f"{name}-legacy-input.jsonl"
    if path.exists():
        raise FileExistsError(path)
    for turn in range(len(arms)):
        result = []
        for arm in arms[turn:] + arms[:turn]:
            if arm == "legacy":
                row = legacy_trial(panel, groups, run)
            else:
                row, _ = study.run_trial(panel, groups, run, arm, predict=False)
            study.work.write_trial(path, {"round": turn + 1, **row})
            result.append(row["positions"])
        if len(set(result)) != 1:
            raise ValueError("The archived Python input used a different number of positions")


def independent_memory(run, name, arm):
    panel, groups = validated_board(run, name)
    path = run / f"memory-{name}-{arm}.json"
    if path.exists():
        raise FileExistsError(path)
    row, _ = study.run_trial(panel, groups[:8], run, arm, predict=True, memory=True)
    row["pid"] = psutil.Process().pid
    row["memory"].append(study.bench.memory_read(psutil.Process()))
    study.history.save_json(path, row)


def counter_order(run, name):
    panel, all_groups = validated_board(run, name)
    groups = short_groups(all_groups, 32768)
    arms = tuple(reversed(study.MODES[:3]))
    path = run / f"{name}-reverse-trials.jsonl"
    if path.exists():
        raise FileExistsError(path)
    for turn in range(len(arms)):
        for arm in arms[turn:] + arms[:turn]:
            row, _ = study.run_trial(panel, groups, run, arm, predict=True)
            study.work.write_trial(path, {"round": turn + 1, **row})


def paired(path, arms, *, positions=None, count=None, order=None):
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    by_arm = {arm: [] for arm in arms}
    orders = {row["order_sha256"] for row in rows}
    samples = {row["targets"] for row in rows}
    if len(rows) != len(arms) ** 2 or len(orders) != 1 or len(samples) != 1:
        raise ValueError("Incomplete timing or mismatched target order")
    if (order is not None and orders != {order}) or (count is not None and samples != {count}):
        raise ValueError("The timing board differs from its frozen source")
    for turn in range(len(arms)):
        block = rows[turn * len(arms):(turn + 1) * len(arms)]
        for arm, row in zip(arms[turn:] + arms[:turn], block, strict=True):
            if row["arm"] != arm or row["round"] != turn + 1:
                raise ValueError("The declared arm order changed")
            if positions is not None and row["positions"] != positions[arm]:
                raise ValueError("Actual width differs from the semantic gate")
            if "affinity" in row and (row["affinity"] != [0] or row["threads"] != 1):
                raise ValueError("A timed row changed CPU placement")
            by_arm[arm].append(row)
    summary = {}
    for arm, entries in by_arm.items():
        reference = entries[0]
        if any(entry["positions"] != reference["positions"] for entry in entries):
            raise ValueError("The actual input width varies by repeat")
        ratios = [row["wall_ns"] / base["wall_ns"] for row, base in zip(entries, by_arm["cold"], strict=True)]
        summary[arm] = dict(positions=reference["positions"], targets=reference["targets"],
                            nll_mean=reference.get("nll_mean"), stats=reference.get("stats"),
                            wall_us=median(r["wall_ns"] / r["targets"] / 1000 for r in entries),
                            wall_targets_s=median(r["targets"] * 1e9 / r["wall_ns"] for r in entries),
                            input_us=median(r["phase_total_ns"]["input"] / r["targets"] / 1000 for r in entries),
                            input_p50_us=median(r["latency_ns"]["input"]["p50"] / 1000 for r in entries),
                            wall_ratio_to_cold_by_round=ratios,
                            wall_ratio_to_cold=median(ratios), faster_than_cold=sum(r < 1 for r in ratios))
        if "first_output_ns" in reference and reference["first_output_ns"] is not None:
            summary[arm].update(
                cpu_us=median(r["cpu_ns"] / r["targets"] / 1000 for r in entries),
                setup_ms=median(r["setup_wall_ns"] / 1e6 for r in entries),
                first_output_ms=median(r["first_output_ns"] / 1e6 for r in entries),
                request_us={q: median(r["latency_ns"]["request"][q] / 1000 for r in entries)
                            for q in ("p50", "p95", "p99")},
                model_us=median(r["phase_total_ns"]["model"] / r["targets"] / 1000 for r in entries),
                request_mean_us_by_round=[r["phase_total_ns"]["request"] / r["targets"] / 1000 for r in entries])
    for control in arms:
        if control not in ("cold", "rolling"):
            continue
        baseline = by_arm["raw"] if "raw" in by_arm else by_arm["legacy"]
        ratios = [r["wall_ns"] / b["wall_ns"] for r, b in zip(by_arm[control], baseline, strict=True)]
        summary[control]["wall_ratio_to_baseline_by_round"] = ratios
        summary[control]["wall_ratio_to_baseline"] = median(ratios)
    return summary


def forward_order_prefix(run, dataset, count):
    prefix = {}
    for arm in study.MODES[:3]:
        means = []
        for turn in (1, 2, 3):
            with np.load(run / f"latency-{dataset}-{arm}-{turn}.npz", allow_pickle=False) as source:
                values = source["phases_ns"][:count]
            if values.shape != (count, 3):
                raise ValueError("Missing chronological request latency prefix")
            means.append(int(values.sum()) / count / 1000)
        prefix[arm] = means
    return prefix


def report(run):
    gate = study.history.read_json(run / "gate.json")
    output = {"gate": gate, "boards": {}}
    pids = set()
    for dataset in study.work.DATASETS:
        frozen = gate["panels"][dataset]
        options = dict(positions=frozen["positions"], count=frozen["targets"], order=frozen["order_sha256"])
        memory = {}
        for arm in study.MODES[:3]:
            row = study.history.read_json(run / f"memory-{dataset}-{arm}.json")
            pids.add(row["pid"])
            memory[arm] = dict(table_bytes=row["table_bytes"], extra_table_bytes=row["extra_table_bytes"],
                               state_bytes=row["state_bytes"], tensor_buffer_bytes=row["tensor_buffer_bytes"],
                               sampled_peak_rss=max(s["rss"] for s in row["memory"]),
                               lifetime_peak_wset=row["memory"][-1]["lifetime_peak_wset"])
        output["boards"][dataset] = dict(full=paired(run / f"{dataset}-full-trials.jsonl", study.MODES[:3], **options),
                                         input=paired(run / f"{dataset}-input-trials.jsonl", study.MODES, **options),
                                         legacy=paired(run / f"{dataset}-legacy-input.jsonl", ("legacy", "cold", "rolling"), count=8192),
                                         reverse=paired(run / f"{dataset}-reverse-trials.jsonl",
                                                        tuple(reversed(study.MODES[:3])), count=32768),
                                         forward_prefix_request_mean_us_by_round=forward_order_prefix(run, dataset, 32768),
                                         memory=memory)
    if len(pids) != 6:
        raise ValueError("The six arms did not use independent process working sets")
    study.history.save_json(run / "report.json", output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("legacy", "memory", "reverse", "report"))
    parser.add_argument("--dataset", choices=study.work.DATASETS)
    parser.add_argument("--arm", choices=study.MODES[:3])
    parser.add_argument("--run", type=Path, default=study.RUN)
    args = parser.parse_args()
    study.history.configure_cpu()
    if args.phase == "report":
        report(args.run)
    elif args.phase == "legacy" and args.dataset:
        legacy(args.run, args.dataset)
    elif args.phase == "memory" and args.dataset and args.arm:
        independent_memory(args.run, args.dataset, args.arm)
    elif args.phase == "reverse" and args.dataset:
        counter_order(args.run, args.dataset)
    else:
        parser.error("The selected phase needs a dataset and memory also needs an arm")


if __name__ == "__main__":
    main()
