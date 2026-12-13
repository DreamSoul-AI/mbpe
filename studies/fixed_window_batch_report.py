"""Read exact B8 archives and measured B1/B32 target throughput and latency."""

import argparse
from pathlib import Path

import fixed_window_batch_study as work
from mnist_window_cold_report import distribution,read_trials


history = work.history
WIDTHS = (1,8,32)
REPEATS = {1:2,8:6,32:4}


def phase_parts(row):
    if "phases_ns" in row:
        clocks = row["phases_ns"]
        return clocks["window_and_encode"],clocks["tensor_and_model"]
    clocks = row["phases"]
    encoding = "encode_and_route" if "encode_and_route" in clocks else "encode_and_external_route"
    return clocks["observed_window"]+clocks[encoding],clocks["batch_and_model"]


def measured_rows(run,name,width,b8):
    if width==8:
        return b8[name]["rows"]
    return read_trials(run/f"{name}-b{width}-trials.jsonl")


def summarize(rows,gate,width):
    expected = REPEATS[width]
    cells = {(r["round"],r["mode"],r["arm"]):r for r in rows}
    if len(rows)!=expected*4 or len(cells)!=len(rows):
        raise ValueError("A timing panel did not produce its declared paired grid")
    samples = gate["targets"]
    book = {}
    for mode in work.MODES:
        rows_by_arm = {arm:[cells[r,mode,arm] for r in range(1,expected+1)] for arm in work.ARMS}
        schedules = [tuple(x["arm"] for x in rows if x["round"]==r and x["mode"]==mode)
                     for r in range(1,expected+1)]
        if any(schedules.count(arm_order)!=expected//2 for arm_order in
               (work.ARMS,tuple(reversed(work.ARMS)))):
            raise ValueError("The elapsed trial log does not have balanced arm order")
        by = {}
        for arm,subset in rows_by_arm.items():
            numbers = gate["shape"][str(width)][arm]
            for row in subset:
                if (row["targets"]!=samples or row["batches"]!=samples//width or
                        row["updates"]!=(samples//width if mode=="update" else 0) or
                        row["positions"]!=numbers["paid"] or row["active_positions"]!=numbers["active"]):
                    raise ValueError("The actual target, optimizer batch or padding differed from the gate")
            values = lambda key: [r[key] for r in subset]
            by[arm] = {
                "targets":samples,"actual_batches":samples//width,
                "actual_updates":samples//width if mode=="update" else 0,
                "actual_paid_positions":numbers["paid"],"active_positions":numbers["active"],
                "input_padding_positions":numbers["paid"]-numbers["active"],
                "nominal_192_bf16_input_bytes":numbers["paid"]*384,
                "paid_positions_per_original_target":numbers["paid"]/samples,
                "wall_us_per_original_target":distribution([v/samples/1000 for v in values("wall_ns")]),
                "cpu_us_per_original_target":distribution([v/samples/1000 for v in values("cpu_ns")]),
                "original_targets_per_wall_second":distribution([samples*1e9/v for v in values("wall_ns")]),
                "original_targets_per_process_cpu_second":distribution([samples*1e9/v for v in values("cpu_ns")]),
                "amortized_wall_ms_per_batch":distribution([r["wall_ns"]/r["batches"]/1e6 for r in subset]),
                "trial_setup_ms":distribution([v/1e6 for v in values("setup_wall_ns")]),
                "window_and_encode_us_per_target":distribution([
                    phase_parts(r)[0]/samples/1000 for r in subset]),
                "tensor_and_model_us_per_target":distribution([
                    phase_parts(r)[1]/samples/1000 for r in subset]),
            }
            if width!=8:
                by[arm]["first_batch_ready_ms_after_starting_trial"] = distribution([
                    v/1e6 for v in values("first_batch_ready_ns")])
            if width==1:
                by[arm]["request_latency_ms"] = {
                    p:distribution([r["request_latency_ns"][p]/1e6 for r in subset])
                    for p in ("p50","p95","p99")
                }
        pairs = list(zip(rows_by_arm["native"],rows_by_arm["raw"],strict=True))
        wall = [a["wall_ns"]/b["wall_ns"] for a,b in pairs]
        by["paired"] = {
            "wall_native_over_raw":distribution(wall),
            "cpu_native_over_raw":distribution([a["cpu_ns"]/b["cpu_ns"] for a,b in pairs]),
            "wall_native_over_raw_excluding_setup":distribution([
                (a["wall_ns"]-a["setup_wall_ns"])/(b["wall_ns"]-b["setup_wall_ns"]) for a,b in pairs]),
            "wall_native_over_raw_after_first_round":distribution(wall[1:]),
            "rounds_faster":sum(x<1 for x in wall),"rounds":len(wall),
            "positions_saved_fraction":1-by["native"]["actual_paid_positions"]/by["raw"]["actual_paid_positions"],
            "window_encode_native_minus_raw_us_per_target":distribution([
                (phase_parts(a)[0]-phase_parts(b)[0])/samples/1000 for a,b in pairs]),
            "tensor_model_native_minus_raw_us_per_target":distribution([
                (phase_parts(a)[1]-phase_parts(b)[1])/samples/1000 for a,b in pairs]),
        }
        book[mode] = by
    return book


def short_stream(run):
    rows = read_trials(run/"supplement-trials.jsonl")
    cells = {(r["dataset"],r["round"],r["chunk"],r["arm"]):r for r in rows}
    if len(cells)!=16 or len(rows)!=16:
        raise ValueError("B1 chunk-size supplemental comparison is incomplete")
    result = {}
    for name in work.DATASETS:
        result[name] = {}
        for chunk in (1,work.CHUNK):
            pairs = [(cells[name,r,chunk,"native"],cells[name,r,chunk,"raw"]) for r in (1,2)]
            for pair in pairs:
                for row in pair:
                    if row["targets"]!=8192 or row["batches"]!=8192 or row["updates"]!=0:
                        raise ValueError("Chunk sensitivity changed the B1 model workload")
            result[name][chunk] = {
                "wall_ratio_native_over_raw":distribution([a["wall_ns"]/b["wall_ns"] for a,b in pairs]),
                "cpu_ratio_native_over_raw":distribution([a["cpu_ns"]/b["cpu_ns"] for a,b in pairs]),
                "raw_wall_us_per_target":distribution([b["wall_ns"]/8192/1000 for _,b in pairs]),
                "native_wall_us_per_target":distribution([a["wall_ns"]/8192/1000 for a,_ in pairs]),
                "first_batch_ms":{arm:distribution([
                    cells[name,r,chunk,arm]["first_batch_ready_ns"]/1e6 for r in (1,2)])
                    for arm in work.ARMS},
            }
    return result


def memory(run):
    result,used = {},set()
    for name,old in (("cifar",work.rgb_run),("mnist",work.mono_run)):
        result[name]={}
        manifest = history.read_json(old/"artifact-sha256.json")
        for width in WIDTHS:
            result[name][width]={}
            for arm in work.ARMS:
                expected_samples = 66 if name=="cifar" else 56
                if width==8:
                    path = old/f"memory-{arm}.json"
                    work.bench.trusted(path,manifest)
                else:
                    path = run/f"memory-{name}-{arm}-b{width}.json"
                row = history.read_json(path)
                meter = row["memory"]
                if len(meter["samples"])!=expected_samples:
                    raise ValueError("Working-set sampling changed from the fixed 1,024-target cadence")
                if width!=8:
                    used.add(meter["pid"])
                result[name][width][arm] = {
                    "source":path.as_posix(),"targets":row["targets"],"positions":row["positions"],
                    "process_peak_working_set_bytes":meter["after"]["lifetime_peak_wset"],
                    "process_sampled_peak_rss_bytes":max(p["rss"] for p in meter["samples"]),
                    "sample_count":len(meter["samples"]),
                }
    if len(used)!=8:
        raise ValueError("All current memory measurements must come from different processes")
    return result


def report(run):
    gate = history.read_json(run/"gate.json")
    reference = history.read_json(run/"b8-reference.json")
    boards = {name:{w:summarize(measured_rows(run,name,w,reference),gate["panels"][name],w)
                    for w in WIDTHS} for name in work.DATASETS}
    final = {"boards":boards,"working_set":memory(run),"b1_input_chunk_sensitivity":short_stream(run),
             "retained_b8_source":{n:{k:v for k,v in a.items() if k!="rows"} for n,a in reference.items()},
             "gate":gate}
    history.save_json(run/"report.json",final)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,default=work.RUN)
    args = parser.parse_args()
    history.configure_cpu()
    report(args.run)
