"""Read back paired RGB costs and isolate the color and spatial read stages."""

import argparse
from itertools import permutations
from pathlib import Path
import time

import numpy as np

import cifar10_rgb_cold_path as experiment
import cifar10_window_edge as old_edges
from mnist_window_cold_report import distribution,read_trials


rgb,history,checked = experiment.rgb,experiment.history,experiment.checked
bench,codecs = experiment.bench,experiment.codecs
ARMS,MODES,SEEDS = experiment.ARMS,experiment.MODES,experiment.SEEDS
BATCH,CHUNK = experiment.BATCH,experiment.CHUNK


def summarize(run,panel):
    book = history.read_json(run/f"{panel}-contract.json")
    rows = read_trials(run/f"{panel}-trials.jsonl")
    cells = {(r["seed"],r["round"],r["mode"],r["arm"]):r for r in rows}
    expect = sum(len(experiment.schedule(panel,seed))*6 for seed in SEEDS)
    if len(cells)!=expect or len(rows)!=expect:
        raise ValueError(f"The recorded {panel} trial grid is incomplete")
    result = {}
    for seed in SEEDS:
        orders = experiment.schedule(panel,seed)
        repetitions = range(1,len(orders)+1)
        result[seed] = {}
        for mode in MODES:
            traces = [tuple(r["arm"] for r in rows if (r["seed"],r["round"],r["mode"])==(seed,i,mode))
                      for i in repetitions]
            if sorted(traces)!=sorted(orders):
                raise ValueError("Timing arrays do not have the registered balanced arm orders")
            per_arm = {arm:[cells[seed,i,mode,arm] for i in repetitions] for arm in ARMS}
            result[seed][mode] = {}
            for name,records in per_arm.items():
                raw,legacy = per_arm["raw"],per_arm["bpe"]
                count = book["targets"]
                paired = list(zip(records,raw,strict=True))
                if any(r["targets"]!=count or r["batches"]*BATCH!=count or
                       r["updates"]!=(r["batches"] if mode=="update" else 0) for r in records):
                    raise ValueError("Score rows have mismatched active target counts or batches")
                ratios = [a["wall_ns"]/b["wall_ns"] for a,b in paired]
                result[seed][mode][name] = {
                    "positions":records[0]["positions"],"active":records[0]["active_positions"],
                    "wall_us_per_target":distribution([r["wall_ns"]/count/1000 for r in records]),
                    "cpu_us_per_target":distribution([r["cpu_ns"]/count/1000 for r in records]),
                    "batches_per_second_including_setup":distribution([
                        r["batches"]*1e9/r["wall_ns"] for r in records]),
                    "wall_ratio_vs_raw":distribution(ratios),
                    "wall_ratio_vs_raw_after_first_round":distribution(ratios[1:]),
                    "cpu_ratio_vs_raw":distribution([a["cpu_ns"]/b["cpu_ns"] for a,b in paired]),
                    "wall_ratio_vs_raw_without_setup":distribution([
                        (a["wall_ns"]-a["setup_wall_ns"])/(b["wall_ns"]-b["setup_wall_ns"]) for a,b in paired]),
                    "wall_ratio_vs_old_bpe":distribution([
                        a["wall_ns"]/b["wall_ns"] for a,b in zip(records,legacy,strict=True)]),
                    "wall_ratio_vs_old_bpe_without_setup":distribution([
                        (a["wall_ns"]-a["setup_wall_ns"])/(b["wall_ns"]-b["setup_wall_ns"])
                        for a,b in zip(records,legacy,strict=True)]),
                    "rounds_faster_than_raw":sum(ratio<1 for ratio in ratios),
                    "setup_ms":distribution([r["setup_wall_ns"]/1e6 for r in records]),
                    "phases_us_per_target":{key:distribution([r["phases"][key]/count/1000 for r in records])
                                            for key in records[0]["phases"]},
                }
            for old,new in zip(per_arm["bpe"],per_arm["native"],strict=True):
                if any(old[key]!=new[key] for key in ("positions","active_positions","mean_nll")):
                    raise ValueError("Observed old and native RGB representation costs are not label matched")
    return {"contract":book,"seeds":result}


def spatial_masks(images,meta):
    cuts,rows = meta["cuts"],meta["rows"]
    cross,above,sibling = old_edges.neighbors(cuts)
    public = next(history.layout()).numpy()[cuts,rgb.routing.ABOVE]
    within = cuts-public==6
    starts = cuts-rgb.WINDOW
    local = images[rows,starts+above].astype(np.int16)
    peer = images[rows,starts+sibling].astype(np.int16)
    strong = cross & (np.abs(local-peer)>=33)
    green = codecs.geometry()[1]
    colored = cross & (green[cuts,above]>=0)
    np.testing.assert_array_equal(cross | within,np.ones(len(cuts),dtype=bool))
    return {"across_green":colored,"across_without_green":cross & ~colored,
            "across_strong":strong,"across_below_strong":cross & ~strong,"within":within}


def codec_pass(images,meta,kernel,indices,mode):
    duration,active = 0,0
    for i in range(0,len(indices),CHUNK):
        slab = indices[i:i+CHUNK]
        cuts = meta["cuts"][slab]
        seen = codecs.windows(images,meta["rows"][slab],cuts)
        start = time.perf_counter_ns()
        if mode=="color":
            centered = kernel.center(seen,cuts)
            duration += time.perf_counter_ns()-start
            del centered
        else:
            ids,lengths,taps = kernel.block(seen,cuts,emit_taps=mode=="full")
            duration += time.perf_counter_ns()-start
            if (taps is not None)!=(mode=="full"):
                raise ValueError("The diagnostic must toggle only output of the selected reads")
            active += int(lengths.sum())
            del ids,lengths,taps
    return {"targets":len(indices),"wall_ns":duration,"positions_active":active}


def full_inverse(images,meta,kernel,dictionary,indices):
    """Measure the common full recovery separately from the reads consumed by the model."""
    geometry = codecs.geometry()
    duration = 0
    for i in range(0,len(indices),CHUNK):
        slab = indices[i:i+CHUNK]
        cuts = meta["cuts"][slab]
        seen = codecs.windows(images,meta["rows"][slab],cuts)
        ids,lengths,_ = kernel.block(seen,cuts,emit_taps=False)
        start = time.perf_counter_ns()
        older = [row[:int(length)-rgb.OLD] for row,length in zip(ids,lengths,strict=True)]
        decoded = codecs.restore(codecs.expand_all(older,dictionary.words,rgb.OLD),cuts,*geometry)
        recent = np.take_along_axis(ids,lengths[:,None]-rgb.OLD+np.arange(rgb.OLD),axis=1)
        joined = np.concatenate((decoded,recent.astype(np.uint8)),axis=1)
        duration += time.perf_counter_ns()-start
        np.testing.assert_array_equal(joined,seen)
    return duration/len(indices)/1000


def profile(run):
    images,meta,_,shapes,_,_ = experiment.verified_context(run,"dense",SEEDS[:1])
    dictionary = checked.registered_dictionary()
    kernel = rgb.RGBKernel.create(run/rgb.LIBRARY,dictionary)
    half = np.arange(len(meta["rows"])//2)
    stages = list(permutations(("color","encode","full")))
    first = []
    for i,order in enumerate(stages,1):
        for mode in order:
            first.append({"round":i,"mode":mode,**codec_pass(images,meta,kernel,half,mode)})
    times = {mode:[r["wall_ns"]/r["targets"]/1000 for r in first if r["mode"]==mode]
             for mode in ("color","encode","full")}
    receipts = {mode:distribution(values) for mode,values in times.items()}
    receipts["selected_read_increment"] = distribution([
        full-encode for full,encode in zip(times["full"],times["encode"],strict=True)])
    if len({r["positions_active"] for r in first if r["mode"]!="color"})!=1:
        raise ValueError("Readout toggle altered the RGB stream length")

    raw_paid,diff_paid = (np.repeat(shapes[arm][:,1],BATCH) for arm in ("raw","diff"))
    strata = {}
    for name,mask in spatial_masks(images,meta).items():
        indices = np.flatnonzero(mask)
        pairs = []
        for i in range(3):
            modes = ("encode","full") if i%2==0 else ("full","encode")
            record = {m:codec_pass(images,meta,kernel,indices,m) for m in modes}
            if record["full"]["positions_active"]!=record["encode"]["positions_active"]:
                raise ValueError("RGB route read added model positions in a spatial stratum")
            pairs.append(record)
        strata[name] = {
            "targets":len(indices),"raw_paid_in_original_batches":int(raw_paid[mask].sum()),
            "diff_paid_in_original_batches":int(diff_paid[mask].sum()),"paired_phase_traces":pairs,
            "read_increment_us_per_target":distribution([
                (x["full"]["wall_ns"]-x["encode"]["wall_ns"])/len(indices)/1000 for x in pairs]),
        }
    inverse = [full_inverse(images,meta,kernel,dictionary,half) for _ in range(3)]
    history.save_json(run/"profile.json",{
        "half_records":first,"half_us_per_target":receipts,"strata":strata,
        "common_full_inverse_us_per_window":distribution(inverse),"common_full_inverse_trials":inverse,
    })


def report(run):
    panels = {panel:summarize(run,panel) for panel in ("sparse","dense")}
    required = [panels[panel]["seeds"][seed]["update"]["native"]
                for panel,seed in (("sparse",SEEDS[0]),("sparse",SEEDS[1]),("dense",SEEDS[0]))]
    passed = all(e["rounds_faster_than_raw"]>=5 and e["wall_ratio_vs_raw"]["median"]<1 for e in required)
    memory = {arm:history.read_json(run/f"memory-{arm}.json") for arm in ARMS}
    history.save_json(run/"report.json",{
        "panels":panels,"main_update_rule_pass":passed,"memory":memory,
        "gate":history.read_json(run/"gate.json"),"profile":history.read_json(run/"profile.json"),
    })


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("profile","report"))
    parser.add_argument("--run",type=Path,default=rgb.RUN)
    args = parser.parse_args()
    history.configure_cpu()
    {"profile":profile,"report":report}[args.stage](args.run)
