"""Read the CPU cost receipts with paired walls, exact denominators and stage costs."""

import argparse
import math
from pathlib import Path
from statistics import median

import irregular_domain_study as study
from irregular_domain_cost_inputs import ARMS, MODES, RUN


STARTUP = ("checkpoint_startup", "vocabulary_startup", "cache_startup")


def per_target(value, row):
    return value / row["targets"] / 1000


def deduct_startup(row):
    return row["wall_ns"] - sum(row["phases_ns"].get(name, 0) for name in STARTUP)


def model_ns(row):
    return sum(row["phases_ns"][name] for name in ("forward", "score", "update"))


def compare(left, right):
    pairs = list(zip(left, right, strict=True))
    if any((a["round"], a["targets"], a["order_sha256"]) != (b["round"], b["targets"], b["order_sha256"])
           for a, b in pairs):
        raise ValueError("a CPU cost pair did not use the same original target order")
    wall = [a["wall_ns"] / b["wall_ns"] for a, b in pairs]
    cpu = [a["cpu_ns"] / b["cpu_ns"] for a, b in pairs]
    return dict(wall_ratios=wall, wall_ratio=median(wall), rounds_faster=sum(value < 1 for value in wall),
                cpu_ratio=median(cpu), steady_wall_ratio=median(deduct_startup(a)/deduct_startup(b) for a, b in pairs),
                wall_difference_us=median(per_target(a["wall_ns"]-b["wall_ns"], a) for a, b in pairs),
                model_difference_us=median(per_target(model_ns(a)-model_ns(b), a) for a, b in pairs),
                read_difference_us=median(per_target(a["phases_ns"]["read"]-b["phases_ns"]["read"], a) for a, b in pairs))


def timing(rows, actual_primary=True):
    row = rows[0]
    stages = {name: median(per_target(x["phases_ns"][name], x) for x in rows) for name in row["phases_ns"]}
    expected = {(x["targets"], x["positions"], x["active"]) for x in rows}
    if len(expected) != 1:
        raise ValueError("actual position count changed in repeat timings")
    stats = dict(targets=row["targets"], positions=row["positions"], active=row["active"],
                 padding=row["positions"]-row["active"], nominal_bf16_bytes=row["positions"]*384,
                 wall_us=median(per_target(x["wall_ns"], x) for x in rows),
                 cpu_us=median(per_target(x["cpu_ns"], x) for x in rows),
                 model_us=median(per_target(model_ns(x), x) for x in rows),
                 targets_per_second=median(x["targets"]*1e9/x["wall_ns"] for x in rows),
                 phases_us=stages)
    if actual_primary:
        stats.update(cache_live_bytes=row["cache_live_bytes"],
                     first_output_ms=median(x["first_prediction_ns"]/1e6 for x in rows),
                     p50_request_us=median(x["request_p50_ns"]/1000 for x in rows),
                     p95_request_us=median(x["request_p95_ns"]/1000 for x in rows))
    return stats


def primary(run, task, width, gate):
    rows = study.read_lines(run / f"{task}-b{width}.jsonl")
    modes = MODES if width == 8 else ("cold", "packed")
    turns = 4 if width == 8 else 2
    declared = []
    for turn in range(turns):
        index = turn % len(modes)
        for j, mode in enumerate(modes[index:] + modes[:index]):
            for arm in ARMS if (turn+j) % 2 == 0 else ARMS[::-1]:
                declared.append((turn+1, mode, arm))
    if [(x["round"], x["mode"], x["arm"]) for x in rows] != declared:
        raise ValueError("a primary pair changed declared round order")
    role = "fit" if task == "update" else "development"
    for row in rows:
        validated = gate["roles"][role][row["arm"]]["expected"][str(width)]
        change = row["batches"] if task == "update" else 0
        if (row["positions"], row["targets"], row["order_sha256"], row["final_optimizer_step"]-row["initial_optimizer_step"]) != (
                validated["paid"], validated["targets"], validated["order_sha256"], change):
            raise ValueError("timed board, optimizer steps or paid positions changed")
    scores = {}
    by_mode = {}
    for mode in modes:
        reference, reduced = ([row for row in rows if row["mode"] == mode and row["arm"] == arm] for arm in ARMS)
        by_mode[mode] = (reference, reduced)
        scores[mode] = dict(raw=timing(reference), bpe=timing(reduced), paired=compare(reduced, reference))
    if "read-cache" in by_mode:
        scores["skip_online_read"] = {arm: compare(by_mode["read-cache"][i], by_mode["cold"][i])
                                      for i, arm in enumerate(ARMS)}
    if width == 8:
        builds = [sum(gate["roles"][role][arm]["build_stages_ns"].values())
                  + gate["roles"][role][arm]["serialization_ns"]["packed"] for arm in ARMS]
        reduced_per_run = median(r["wall_ns"] - b["wall_ns"] for r, b in zip(*by_mode["packed"], strict=True))
        difference = builds[1] - builds[0]
        scores["packed_amortization"] = dict(build_raw_ns=builds[0], build_bpe_ns=builds[1],
                                             warm_wall_saved_per_pass_ns=reduced_per_run,
                                             extra_build_seconds=difference/1e9,
                                             passes_to_recover=(max(0, math.ceil(difference/reduced_per_run))
                                                                  if reduced_per_run > 0 else None))
    return scores


def targeted(run, task):
    rows = study.read_lines(run / f"targeted-{task}.jsonl")
    modes = ("raw", "cold", "targeted")
    order = [(turn+1, mode) for turn in range(3) for mode in modes[turn:] + modes[:turn]]
    if [(x["round"], x["variant"]) for x in rows] != order:
        raise ValueError("same-code targeted timing changed balanced order")
    selected = {mode: [row for row in rows if row["variant"] == mode] for mode in modes}
    actual = selected["targeted"]
    reference = selected["cold"]
    if len({(r["weights_sha256"], r["sum_NLL"], r["actual_updates"]) for r in actual + reference}) != 1:
        raise ValueError("the shortened lookup produced different real model results")
    return dict(arms={name: timing(part, actual_primary=False) for name, part in selected.items()},
                versus_cold_bpe=compare(actual, reference), versus_raw=compare(actual, selected["raw"]))


def isolated(run):
    rows = study.read_lines(run / "isolated-read.jsonl")
    if len(rows) != 8 or len({(row["round"], row["arm"]) for row in rows}) != 8:
        raise ValueError("incomplete paired read profile")
    isolated = {}
    for arm in ARMS:
        subset = [row for row in rows if row["arm"] == arm]
        first = subset[0]
        isolated[arm] = dict(original_values=first["inverse_integers"], actual_source_atoms=first["source_atoms"],
                             shared_taps=first["taps"], targets=first["targets"],
                             us_by_stage={name: median(per_target(row["phase_ns"][name], row) for row in subset)
                                          for name in first["phase_ns"]},
                             p50_us=median(row["p50_read_ns"] for row in subset)/1000,
                             p95_us=median(row["p95_read_ns"] for row in subset)/1000)
    return isolated


def memory(run):
    output, pids = {}, set()
    for arm in ARMS:
        output[arm] = {}
        for mode in MODES:
            row = study.read(run / f"memory-forward-{arm}-{mode}.json")
            if not row["rss_samples"] or row["pid"] in pids:
                raise ValueError("memory probes need independent processes and actual readings")
            pids.add(row["pid"])
            output[arm][mode] = dict(process_sampled_rss=max(row["rss_samples"]), sample_count=len(row["rss_samples"]),
                                     cache_live_bytes=row["cache_live_bytes"], paid=row["positions"])
    return output


def repeated(run):
    raws = [study.read(run / f"reuse-first-{arm}.json") for arm in ARMS]
    if any(tuple(row["initial_order"]) != order for row, order in zip(raws, (ARMS, ARMS[::-1]), strict=True)):
        raise ValueError("in-memory reuse diagnostic did not alternate initial arm order")
    sizes = {row["targets_per_pass"] for row in raws}
    if sizes != {768} or any(raws[0]["arms"][arm]["positions_per_pass"] != raws[1]["arms"][arm]["positions_per_pass"]
                           for arm in ARMS):
        raise ValueError("replayed in-memory board changed paid positions or target count")
    sequence = {}
    for count in (1, 8, 32, 64, 128):
        values = [item["passes"][str(count)] for item in raws]
        ratios = [row[ARMS[1]]["total_ns"]/row[ARMS[0]]["total_ns"] for row in values]
        runtimes = {arm: median(row[arm]["total_ns"] for row in values)/1e9 for arm in ARMS}
        sequence[str(count)] = dict(total_wall_ratios=ratios, median_ratio=median(ratios), cumulative_wall_s=runtimes)
    return dict(targets_per_pass=768, paired=sequence,
                first_both_faster=next((int(level) for level, values in sequence.items()
                                        if max(values["total_wall_ratios"]) < 1), None))


def report(run):
    gate = study.read(run / "gate.json")
    panels = {"forward_b8": primary(run, "forward", 8, gate), "update_b8": primary(run, "update", 8, gate),
              "forward_b1": primary(run, "forward", 1, gate)}
    output = dict(panels=panels, isolated=isolated(run), memory=memory(run), repeated_in_memory=repeated(run),
                  targeted={task: targeted(run, task) for task in ("forward", "update")})
    study.save(run / "report.json", output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=RUN)
    args = parser.parse_args()
    report(args.run)
