"""Isolate native readout cost and summarize paired first-use timing traces."""

import argparse
from itertools import permutations
import json
from pathlib import Path
from statistics import median
import time

import numpy as np

import mnist_window_cold_path as experiment


cold,bench = experiment.cold,experiment.bench
history = bench.history


def distribution(values):
    center = median(values)
    return {"median":center,"mad":median(abs(value-center) for value in values),
            "min":min(values),"max":max(values)}


def read_trials(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def summarize(run,panel):
    contract = history.read_json(run/f"{panel}-contract.json")
    rows = read_trials(run/f"{panel}-trials.jsonl")
    repetitions = 3 if panel=="half" else 6
    labels = {(row["round"],row["mode"],row["arm"]):row for row in rows}
    if len(rows)!=repetitions*6 or len(labels)!=len(rows):
        raise ValueError(f"Missing or duplicate timing trial on {panel}")
    target_count = contract["targets"]
    result = {}
    for mode in experiment.MODES:
        mode_orders = {
            tuple(row["arm"] for row in rows if row["mode"]==mode and row["round"]==number)
            for number in range(1,repetitions+1)
        }
        if panel!="half" and mode_orders!=set(permutations(experiment.ARMS)):
            raise ValueError("A full or content-distinct panel requires all six arm sequences")
        per_arm = {arm:[labels[number,mode,arm] for number in range(1,repetitions+1)]
                   for arm in experiment.ARMS}
        result[mode] = {}
        for arm, records in per_arm.items():
            for row in records:
                if (row["targets"]!=target_count or row["batches"]*bench.BATCH!=target_count
                        or row["updates"]!=(row["batches"] if mode=="update" else 0)):
                    raise ValueError("The matched target and actual update denominators changed")
            if any(row["positions"]!=records[0]["positions"] for row in records):
                raise ValueError("The actual padded width changed between measured repetitions")
            raw = per_arm["raw"]
            old = per_arm["bpe"]
            ratio = [a["wall_ns"]/b["wall_ns"] for a,b in zip(records,raw,strict=True)]
            column = {
                "actual_padded_positions":records[0]["positions"],
                "active_positions":records[0]["active_positions"],
                "wall_us_per_target":distribution([row["wall_ns"]/target_count/1000 for row in records]),
                "cpu_us_per_target":distribution([row["cpu_ns"]/target_count/1000 for row in records]),
                "setup_seconds":distribution([row["setup_wall_ns"]/1e9 for row in records]),
                "batches_per_second":distribution([row["batches"]*1e9/row["wall_ns"] for row in records]),
                "wall_ratio_vs_raw":distribution(ratio),
                "wall_ratio_vs_raw_after_first_round":distribution(ratio[1:]),
                "wall_ratio_vs_raw_without_setup":distribution([
                    (a["wall_ns"]-a["setup_wall_ns"])/(b["wall_ns"]-b["setup_wall_ns"])
                    for a,b in zip(records,raw,strict=True)
                ]),
                "cpu_ratio_vs_raw":distribution([a["cpu_ns"]/b["cpu_ns"] for a,b in zip(records,raw,strict=True)]),
                "wall_ratio_vs_bpe":distribution([a["wall_ns"]/b["wall_ns"] for a,b in zip(records,old,strict=True)]),
                "rounds_faster_than_raw":sum(a["wall_ns"]<b["wall_ns"] for a,b in zip(records,raw,strict=True)),
                "peak_explicit_block_array_bytes":records[0]["peak_explicit_block_array_bytes"],
                "phases_us_per_target":{key:distribution([a["phases"][key]/target_count/1000 for a in records])
                                        for key in records[0]["phases"]},
                "setup_ms":{key:distribution([a["setup"][key]/1e6 for a in records]) for key in records[0]["setup"]},
            }
            result[mode][arm] = column
        for new,old in zip(per_arm["native"],per_arm["bpe"],strict=True):
            if (new["positions"]!=old["positions"] or new["active_positions"]!=old["active_positions"]
                    or abs(new["mean_nll"]-old["mean_nll"])>1e-7):
                raise ValueError("Native and original BPE arms broke the scientific contract")
    return {"contract":contract,"modes":result}


def native_phase(run):
    images,original,_anchors,_elapsed = experiment.context(run)
    n = len(original["rows"])//2
    dictionary = bench.study.get_codec(bench.ARCHIVE,"mnist")
    kernel = cold.Kernel.create(run/cold.LIBRARY,dictionary)
    cells = []
    for round_idx in range(6):
        for emit in ((False,True) if round_idx%2==0 else (True,False)):
            elapsed, paid = 0,0
            for start in range(0,n,bench.CHUNK):
                stop = min(start+bench.CHUNK,n)
                part = bench.fields(original,start,stop)
                seen = bench.base.visible(images,part["rows"],part["cuts"])
                t0 = time.perf_counter_ns()
                ids,lengths,taps = kernel.block(seen,part["cuts"],emit_taps=emit)
                elapsed += time.perf_counter_ns()-t0
                if (taps is not None) != emit:
                    raise ValueError("The isolated timing must toggle only reading the integer taps")
                paid += int(lengths.reshape(-1,bench.BATCH).max(1).sum()*bench.BATCH)
                del ids,lengths,taps
            cells.append({"round":round_idx+1,"emit_taps":emit,"elapsed_ns":elapsed,
                          "actual_padded_positions":paid,"targets":n})
    if {item["actual_padded_positions"] for item in cells}!={6_842_240}:
        raise ValueError("Native phase control changed the cost panel")
    coordinate = {row["emit_taps"]:[] for row in cells}
    for row in cells:
        coordinate[row["emit_taps"]].append(row["elapsed_ns"]/n/1000)
    history.save_json(run/"native-phase.json",{
        "records":cells,
        "encode_us_per_target":distribution(coordinate[False]),
        "encode_and_read_us_per_target":distribution(coordinate[True]),
        "paired_read_increment_us_per_target":distribution([a-b for a,b in zip(
            coordinate[True],coordinate[False],strict=True)]),
    })


def report(run):
    panels = {name:summarize(run,name) for name in ("full","unique","half")}
    memories = {arm:history.read_json(run/f"memory-{arm}.json") for arm in experiment.ARMS}
    old_half = history.read_json(bench.RUN/"report.json")["cache"]
    warm = {
        name:{mode:old_half[original]["timing"][f"prepared_{mode}"]["cached_wall_ms_per_batch"]["median"]
              for mode in experiment.MODES}
        for name,original in (("raw","raw"),("bpe","mnist"))
    }
    gate = history.read_json(run/"gate.json")
    history.save_json(run/"report.json",{
        "panels":panels,"memory":memories,"native_phase":history.read_json(run/"native-phase.json"),
        "previous_warm_half_median_ms_per_batch_separate_run":warm,
        "gate":gate,
        "main_update_rule_pass":panels["full"]["modes"]["update"]["native"]["rounds_faster_than_raw"]>=5
        and panels["full"]["modes"]["update"]["native"]["wall_ratio_vs_raw"]["median"]<1.,
    })


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("profile","report"))
    parser.add_argument("--run",type=Path,default=cold.RUN)
    args = parser.parse_args()
    history.configure_cpu()
    {"profile":native_phase,"report":report}[args.phase](args.run)
