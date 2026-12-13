"""Compare successive first-use inputs with the same frozen autoregressive model contract."""

import argparse
from contextlib import nullcontext
from hashlib import sha256
from itertools import permutations
import json
from pathlib import Path
import time

import numpy as np
import psutil
import torch

import mnist_window_cold_codec as cold


bench = cold.bench
base, codecs, history, window = bench.base, bench.codecs, bench.history, bench.window
ARMS = ("raw","bpe","native")
MODES = ("forward","update")
EXPECTED_PAID = {"raw":21_233_664,"bpe":13_626_816,"native":13_626_816}


def context(run):
    t0 = time.perf_counter_ns()
    gate = history.read_json(run/"gate.json")
    for path,key in (
        (run/cold.LIBRARY,"library_sha256"),
        (Path(cold.__file__),"codec_code_sha256"),
        (Path(cold.__file__).with_name("mnist_window_cold_kernel.c"),"kernel_source_sha256"),
    ):
        if history.digest_file(path) != gate[key]:
            raise ValueError(f"Source differs from the passed gate: {path}")
    if (gate["logits_max_abs_difference"] > 1e-5 or gate["targets"] != 110592
            or gate["future_flips"] != gate["targets"] or gate["update_check"]["batches"] != 64):
        raise ValueError("The registered gate is incomplete")
    images = bench.load_images()
    file = bench.study.PRIOR/f"{bench.study.TILE}-dev-raw.npz"
    with np.load(file,allow_pickle=False) as pack:
        data = {key:pack[key] for key in ("rows","cuts","labels")}
    if sha256(b"".join(value.tobytes() for value in data.values())).hexdigest() != gate["metadata_sha256"]:
        raise ValueError("Actual target data differs from the validated comparison")
    anchors = {}
    for name in ("raw","mnist"):
        path = bench.study.folder(bench.ARCHIVE,bench.SEED,name)
        folder = bench.ARCHIVE if name=="mnist" else bench.study.PRIOR
        manifest = history.read_json(folder/"artifact-sha256.json")
        check,score = path/f"step-{bench.STEP}.pt",path/f"eval-{bench.STEP}.npz"
        bench.trusted(check,manifest)
        bench.trusted(score,manifest)
        with np.load(score,allow_pickle=False) as archive:
            anchors[name] = {"file":check,"full":archive["full"]}
    return images,data,anchors,time.perf_counter_ns()-t0


def build(run, name, path, update):
    mark = time.perf_counter_ns()
    dictionary = bench.study.get_codec(bench.ARCHIVE,"raw" if name=="raw" else "mnist")
    after_dictionary = time.perf_counter_ns()
    if name == "native":
        kernel = cold.Kernel.create(run/cold.LIBRARY,dictionary)
        model = cold.ColdReadout(dictionary)
        geometry = None
    else:
        kernel = None
        model = base.GrayReadout("raw" if name=="raw" else "diff",bench.study.TILE,dictionary,bench.SEED)
        geometry = base.tiled(bench.study.TILE)[-1] if name=="bpe" else None
    after_route = time.perf_counter_ns()
    model.load_state_dict(torch.load(path,weights_only=True))
    model.train(update)
    optimizer = torch.optim.AdamW(model.parameters(),lr=.001) if update else None
    after_model = time.perf_counter_ns()
    return dictionary,geometry,kernel,model,optimizer,{
        "dictionary":after_dictionary-mark,
        "public_route_and_model":after_route-after_dictionary,
        "weights_and_optimizer":after_model-after_route,
    }


def selected_data(data, indices):
    return {key:value[indices] for key,value in data.items()}


def trial(run, name, mode, images, data, anchor, indices, *, measure_memory=False):
    proc = psutil.Process()
    observations = [bench.memory_read(proc)] if measure_memory else []
    updates = mode=="update"
    t0,c0 = time.perf_counter_ns(),time.process_time_ns()
    start_utc = bench.now()
    dictionary,geometry,kernel,model,optimizer,setup = build(run,name,anchor["file"],updates)
    t1,c1 = time.perf_counter_ns(),time.process_time_ns()
    initialized = bench.memory_read(proc) if measure_memory else None
    if initialized is not None:
        observations.append(initialized)
    paid = active = biggest_block = 0
    loss = 0.
    phases = dict.fromkeys(("observed_window","encode_and_route","batch_and_model"),0)
    n = len(data["rows"])
    if n % bench.BATCH:
        raise ValueError("The actual data must comprise complete B8 groups")
    with (nullcontext() if updates else torch.no_grad()):
        for start in range(0,n,bench.CHUNK):
            stop = min(start+bench.CHUNK,n)
            tick = time.perf_counter_ns()
            value = bench.fields(data,start,stop)
            seen = base.visible(images,value["rows"],value["cuts"])
            mid = time.perf_counter_ns()
            if kernel is None:
                ids,lengths = bench.encode_and_pack(seen,value["cuts"],
                                                    {"name":name,"dictionary":dictionary},geometry)
                taps = None
            else:
                ids,lengths,taps = kernel.block(seen,value["cuts"])
            built = time.perf_counter_ns()
            phases["observed_window"] += mid-tick
            phases["encode_and_route"] += built-mid
            value.update(ids=ids,lengths=lengths)
            biggest_block = max(biggest_block,seen.nbytes+lengths.nbytes
                                +(ids.base.nbytes if isinstance(ids.base,np.ndarray) else ids.nbytes)
                                +(0 if taps is None else taps.nbytes))
            if measure_memory:
                observations.append(bench.memory_read(proc))
            active += int(lengths.sum())
            for offset in range(0,stop-start,bench.BATCH):
                tensor,_,cuts,labels = window.tensor_batch(value,offset)
                if taps is not None:
                    model.block_taps = torch.from_numpy(taps[offset:offset+bench.BATCH]).long()
                loss += bench.step_for(model,tensor,cuts,labels,optimizer)
                paid += tensor.numel()
            if taps is not None:
                model.block_taps = None
            phases["batch_and_model"] += time.perf_counter_ns()-built
            if measure_memory:
                observations.append(bench.memory_read(proc))
            del value,seen,ids,lengths,taps
    elapsed,cpu_elapsed = time.perf_counter_ns()-t0,time.process_time_ns()-c0
    end_utc = bench.now()
    mean = loss*bench.BATCH/n
    if not updates:
        np.testing.assert_allclose(mean,anchor["full"][indices].mean(dtype=np.float64),rtol=0,atol=1e-6)
    if n==110592 and paid!=EXPECTED_PAID[name]:
        raise ValueError("Experiment did not charge the actual batch width")
    output = {
        "arm":name,"mode":mode,"targets":n,"batches":n//bench.BATCH,"updates":n//bench.BATCH if updates else 0,
        "positions":paid,"active_positions":active,"mean_nll":mean,
        "wall_ns":elapsed,"cpu_ns":cpu_elapsed,"setup_wall_ns":t1-t0,"setup_cpu_ns":c1-c0,
        "setup":setup,"phases":phases,"peak_explicit_block_array_bytes":biggest_block,
        "public_cut_bytes":n*8,"target_label_bytes":n*8,"extra_model_input_positions":0,
        "taps_transient_per_target_bytes":0 if kernel is None else cold.TAPS*2,
        "taps_transient_int64_batch_bytes":0 if kernel is None else cold.TAPS*bench.BATCH*8,
        "shared_buffers_bytes":sum(value.numel()*value.element_size() for value in model.buffers()),
        "shared_native_tables":None if kernel is None else kernel.shared_bytes,
        "start_utc":start_utc,"end_utc":end_utc,
    }
    if measure_memory:
        output.update(memory={"pid":proc.pid,"init":initialized,"after":bench.memory_read(proc),
                              "samples":observations,"peak_sampled_rss":max(item["rss"] for item in observations),
                              "uss_after":proc.memory_full_info().uss})
    return output


def no_repeated_content(images,data):
    windows,old_values,keep = set(),set(),[]
    geometry = base.tiled(bench.study.TILE)[-1]
    for start in range(0,len(data["rows"]),bench.CHUNK):
        sl = slice(start,start+bench.CHUNK)
        rows,cuts = data["rows"][sl],data["cuts"][sl]
        seen = base.visible(images,rows,cuts)
        old = codecs.transform(seen[:,:cold.OLD],cuts,*geometry)
        for i,(window_bytes,old_bytes) in enumerate(zip(seen,old,strict=True)):
            raw_key,old_key = window_bytes.tobytes(),old_bytes.tobytes()
            if raw_key in windows or old_key in old_values:
                continue
            keep.append(start+i)
            windows.add(raw_key)
            old_values.add(old_key)
    kept = len(keep)-len(keep)%bench.BATCH
    if kept==0:
        raise ValueError("No unique observed content in the development board")
    return np.asarray(keep[:kept],dtype=np.int64)


def record(path,row):
    with path.open("a",encoding="utf-8") as stream:
        stream.write(json.dumps(row)+"\n")
    history.event("mnist_cold.trial",arm=row["arm"],mode=row["mode"],round=row.get("round"),
                  wall=row["wall_ns"]/1e9,targets=row["targets"],positions=row["positions"])


def collect(run, panel):
    images,original,anchors,load_ns = context(run)
    if panel=="unique":
        indices = no_repeated_content(images,original)
    else:
        count = len(original["rows"]) if panel=="full" else len(original["rows"])//2
        indices = np.arange(count)
    if panel=="unique":
        np.save(run/"unique-indices.npy",indices,allow_pickle=False)
    data = selected_data(original,indices)
    history.save_json(run/f"{panel}-contract.json",{
        "context_load_and_verification_ns":load_ns,"targets":len(indices),
        "indices_sha256":sha256(indices.tobytes()).hexdigest(),"batch_size":bench.BATCH,
        "chunk":bench.CHUNK,"threads":torch.get_num_threads(),"affinity":psutil.Process().cpu_affinity(),
        "within_panel_unique_observed_content":panel=="unique",
    })
    pairs = list(permutations(ARMS)) if panel!="half" else [ARMS[i:]+ARMS[:i] for i in range(3)]
    path = run/f"{panel}-trials.jsonl"
    for cycle in range(len(pairs)):
        for mode in MODES[cycle%2:]+MODES[:cycle%2]:
            order = pairs[(cycle+MODES.index(mode))%len(pairs)]
            matched = {}
            for name in order:
                anchor = anchors["raw" if name=="raw" else "mnist"]
                value = trial(run,name,mode,images,data,anchor,indices)
                record(path,{"round":cycle+1,**value})
                matched[name] = value
            np.testing.assert_allclose(matched["native"]["mean_nll"],matched["bpe"]["mean_nll"],rtol=0,atol=1e-7)
            for metric in ("positions","active_positions"):
                if matched["native"][metric]!=matched["bpe"][metric]:
                    raise ValueError("Cold code changed the actual encoded positions")


def memory(run,name):
    images,original,anchors,load_ns = context(run)
    indices = np.flatnonzero(original["rows"]%4==0)
    result = trial(run,name,"update",images,selected_data(original,indices),
                   anchors["raw" if name=="raw" else "mnist"],indices,measure_memory=True)
    history.save_json(run/f"memory-{name}.json",{"context_load_ns":load_ns,**result})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("full","unique","half","memory"))
    parser.add_argument("--run",type=Path,default=cold.RUN)
    parser.add_argument("--arm",choices=ARMS)
    args = parser.parse_args()
    history.configure_cpu()
    if args.stage=="memory":
        if args.arm is None:
            parser.error("memory requires --arm")
        memory(args.run,args.arm)
    else:
        if (args.run/f"{args.stage}-trials.jsonl").exists():
            parser.error("use a clean output location for another independent comparison")
        collect(args.run,args.stage)


if __name__ == "__main__":
    main()
