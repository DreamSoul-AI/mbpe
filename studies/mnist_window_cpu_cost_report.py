"""Read the recorded CPU trials and compare matched repetitions."""

import argparse
from itertools import permutations
from pathlib import Path
from statistics import median

import numpy as np

import mnist_window_cpu_cost as bench
from mnist_window_cpu_cost_profile import read_lines


def spread(values):
    center = median(values)
    return {"median":center,"mad":median(abs(x-center) for x in values),"min":min(values),"max":max(values)}


def main_times(run):
    protocol = bench.history.read_json(run/"protocol.json")
    records = read_lines(run/"main-trials.jsonl")
    cells = {(row["round"],row["mode"],row["arm"]):row for row in records}
    round_ids = list(range(1,protocol["rounds"]+1))
    required = {(r,m,a) for r in round_ids for m in bench.MODES for a in bench.ARMS}
    if set(cells)!=required or len(cells)!=len(records):
        raise ValueError("Missing or duplicate primary timing trial")
    report = {}
    for the_mode in bench.MODES:
        report[the_mode] = {}
        sequences = [tuple(row["arm"] for row in records if row["round"]==r and row["mode"]==the_mode)
                     for r in round_ids]
        if set(sequences)!=set(permutations(bench.ARMS)):
            raise ValueError("A timing mode did not use all six arm orders")
        for name in bench.ARMS:
            rows = [cells[r,the_mode,name] for r in round_ids]
            raws = [cells[r,the_mode,"raw"] for r in round_ids]
            paid = protocol["positions"][name]["actual_padded"]
            if any(row["actual_padded_positions"]!=paid or row["targets"]!=110592
                   or row["batches"]!=13824 or row["updates"]!=(13824 if the_mode.endswith("update") else 0)
                   for row in rows):
                raise ValueError("A timing trace has the wrong denominator")
            by_target = lambda row,key: row[key]/row["targets"]/1000
            item = {"wall_us_per_target":spread([by_target(row,"wall_ns") for row in rows]),
                    "cpu_us_per_target":spread([by_target(row,"cpu_ns") for row in rows]),
                    "wall_ms_per_batch":spread([row["wall_ns"]/row["batches"]/1e6 for row in rows]),
                    "wall_batches_per_second":spread([row["batches"]*1e9/row["wall_ns"] for row in rows]),
                    "wall_ratio_vs_raw":spread([row["wall_ns"]/raw["wall_ns"] for row,raw in zip(rows,raws,strict=True)]),
                    "cpu_ratio_vs_raw":spread([row["cpu_ns"]/raw["cpu_ns"] for row,raw in zip(rows,raws,strict=True)]),
                    "window_gather_us_per_target":spread([row["phases_ns"]["window_gather"]/row["targets"]/1000 for row in rows]),
                    "encode_pack_us_per_target":spread([row["phases_ns"]["encode_pack"]/row["targets"]/1000 for row in rows]),
                    "hot_reset_ms":spread([row["hot_reset_ns"]/1e6 for row in rows]),
                    "targets":rows[0]["targets"],"positions":paid}
            report[the_mode][name] = item
    for name in bench.ARMS:
        for operation in ("forward","update"):
            for r in round_ids:
                pair = [cells[r,f"{mode}_{operation}",name] for mode in ("prepared","live")]
                np.testing.assert_allclose(pair[0]["mean_nll"],pair[1]["mean_nll"],rtol=0,atol=1e-7)
    return report


def cache_times(run):
    gate = bench.history.read_json(run/"cache-contract.json")
    if not gate["ran"]:
        return gate
    records = read_lines(run/"cache-trials.jsonl")
    cells = {(row["round"],row["arm"],row["mode"],row["cached_taps"]):row for row in records}
    if len(cells)!=36 or len(records)!=36:
        raise ValueError("The cache control requires all 36 paired trials")
    output = {}
    for name,details in gate["details"].items():
        build = details["construct_ns"]/1e9
        output[name] = {"build_seconds":build,"cache_bytes":details["bytes"],"timing":{}}
        for mode in ("prepared_forward","prepared_update"):
            pairs = [(cells[r,name,mode,False],cells[r,name,mode,True]) for r in (1,2,3)]
            for a,b in pairs:
                if a["actual_padded_positions"]!=b["actual_padded_positions"] or a["targets"]!=55296:
                    raise ValueError("Caching changed the actual input shape")
                np.testing.assert_allclose(a["mean_nll"],b["mean_nll"],rtol=0,atol=1e-6)
            ratios = [b["wall_ns"]/a["wall_ns"] for a,b in pairs]
            saved = median([(a["wall_ns"]-b["wall_ns"])/1e9 for a,b in pairs])
            output[name]["timing"][mode] = {
                "cache_over_natural_wall_ratio":spread(ratios),
                "cache_over_natural_cpu_ratio":spread([b["cpu_ns"]/a["cpu_ns"] for a,b in pairs]),
                "natural_seconds":median(a["wall_ns"]/1e9 for a,_ in pairs),
                "cached_seconds":median(b["wall_ns"]/1e9 for _,b in pairs),
                "natural_wall_ms_per_batch":spread([a["wall_ns"]/a["batches"]/1e6 for a,_ in pairs]),
                "cached_wall_ms_per_batch":spread([b["wall_ns"]/b["batches"]/1e6 for _,b in pairs]),
                "cached_over_cached_raw_wall_ratio":spread([
                    b["wall_ns"]/cells[r,"raw",mode,True]["wall_ns"] for r,(_,b) in enumerate(pairs,1)
                ]),
                "one_pass_with_build_wall_ratio":spread([(b["wall_ns"]+details["construct_ns"])/a["wall_ns"]
                                                         for a,b in pairs]),
                "paired_seconds_saved_one_reuse": saved,
                "break_even_repetitions_if_faster":build/saved if saved>0 else None}
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,default=bench.RUN)
    args = parser.parse_args()
    bench.history.configure_cpu()
    main = main_times(args.run)
    cache = cache_times(args.run)
    memory = {arm:bench.history.read_json(args.run/f"memory-{arm}.json") for arm in bench.ARMS}
    profiles = bench.history.read_json(args.run/"profile.json")
    phase_us = {}
    for arm, operations in profiles["profiles"].items():
        phase_us[arm] = {}
        for mode in ("forward","update"):
            phase = operations[mode]["instrumented"]
            phase_us[arm][mode] = {
                name: elapsed / phase["targets"] / 1000
                for name, elapsed in {
                    **phase["phases_ns"], "unattributed":phase["unattributed_ns"],
                }.items()
            }
    bench.history.save_json(args.run/"report.json",{"main":main,"cache":cache,"fresh_process_memory":memory,
                            "profile_us_per_target":phase_us,"profile_route_gate":profiles["gate"],
                            "profile_run_cache":profiles["run_cache"]})


if __name__=="__main__":
    main()
