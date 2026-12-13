"""Measure RGB first-use cost at matched original-byte targets."""

import argparse
from contextlib import nullcontext
from itertools import permutations
import json
from pathlib import Path
import time

import numpy as np
import psutil
import torch

import cifar10_rgb_cold_check as checked


rgb,bench = checked.rgb,checked.bench
history,study,codecs = rgb.history,rgb.original,rgb.codecs
SEEDS,BATCH,CHUNK = checked.SEEDS,checked.BATCH,checked.CHUNK
ARMS = ("raw","bpe","native")
MODES = ("forward","update")


def prepare_trial(run,arm,seed,checkpoint,update):
    start = time.perf_counter_ns()
    dictionary = None if arm=="raw" else checked.registered_dictionary()
    loaded = time.perf_counter_ns()
    if arm=="native":
        kernel = rgb.RGBKernel.create(run/rgb.LIBRARY,dictionary)
        model = rgb.RGBReadout(dictionary,seed)
        geometry = None
    else:
        kernel = None
        geometry = codecs.geometry() if arm=="bpe" else None
        model = study.routing.new_model("raw" if arm=="raw" else "diff",seed,dictionary,geometry)
    routed = time.perf_counter_ns()
    model.load_state_dict(torch.load(checkpoint,weights_only=True))
    model.train(update)
    optimizer = torch.optim.AdamW(model.parameters(),lr=.001) if update else None
    ready = time.perf_counter_ns()
    parts = {"dictionary":loaded-start,"public_route_and_model":routed-loaded,
             "weights_and_optimizer":ready-routed}
    return dictionary,kernel,geometry,model,optimizer,parts


def trial(run,arm,seed,mode,images,metadata,checkpoint,reference,expected,*,memory=False):
    proc = psutil.Process()
    samples = [bench.memory_read(proc)] if memory else []
    update = mode=="update"
    utc = bench.now()
    t0,c0 = time.perf_counter_ns(),time.process_time_ns()
    dictionary,kernel,geometry,model,optimizer,setup = prepare_trial(run,arm,seed,checkpoint,update)
    t1,c1 = time.perf_counter_ns(),time.process_time_ns()
    if memory:
        samples.append(bench.memory_read(proc))
    n = len(metadata["rows"])
    if n%BATCH:
        raise ValueError("The called RGB batch schedule is incomplete")
    timings = dict.fromkeys(("observed_window","encode_and_external_route","batch_and_model"),0)
    loss,paid,active,max_block = 0.,0,0,0
    with (nullcontext() if update else torch.no_grad()):
        for i in range(0,n,CHUNK):
            stop = min(i+CHUNK,n)
            start = time.perf_counter_ns()
            batch = bench.fields(metadata,i,stop)
            seen = codecs.windows(images,batch["rows"],batch["cuts"])
            before_encode = time.perf_counter_ns()
            if kernel is None:
                ids,lengths = bench.encode_and_pack(seen,batch["cuts"],
                                                    {"name":arm,"dictionary":dictionary},geometry)
                taps = None
            else:
                ids,lengths,taps = kernel.block(seen,batch["cuts"])
            after_encode = time.perf_counter_ns()
            timings["observed_window"] += before_encode-start
            timings["encode_and_external_route"] += after_encode-before_encode
            ids_bytes = ids.base.nbytes if isinstance(ids.base,np.ndarray) else ids.nbytes
            max_block = max(max_block,seen.nbytes+ids_bytes+lengths.nbytes+(taps.nbytes if taps is not None else 0))
            batch.update(ids=ids,lengths=lengths)
            if memory:
                samples.append(bench.memory_read(proc))
            active += int(lengths.sum())
            for offset in range(0,stop-i,BATCH):
                values,_,cuts,labels = study.tensor_batch(batch,offset)
                if taps is not None:
                    model.block_taps = torch.from_numpy(taps[offset:offset+BATCH]).long()
                loss += bench.step_for(model,values,cuts,labels,optimizer)
                paid += values.numel()
            if taps is not None:
                model.block_taps = None
            timings["batch_and_model"] += time.perf_counter_ns()-after_encode
            if memory:
                samples.append(bench.memory_read(proc))
            del batch,seen,ids,lengths,taps
    wall,cpu = time.perf_counter_ns()-t0,time.process_time_ns()-c0
    end = bench.now()
    if expected is not None and paid!=expected:
        raise ValueError(f"Observed RGB width differs from frozen B8 width: {paid} != {expected}")
    mean = loss*BATCH/n
    if not update:
        np.testing.assert_allclose(mean,reference.mean(dtype=np.float64),atol=1e-6,rtol=0)
    result = {
        "arm":arm,"seed":seed,"mode":mode,"targets":n,"batches":n//BATCH,
        "updates":n//BATCH if update else 0,"positions":paid,"active_positions":active,"mean_nll":mean,
        "wall_ns":wall,"cpu_ns":cpu,"setup_wall_ns":t1-t0,"setup_cpu_ns":c1-c0,
        "setup":setup,"phases":timings,"public_cut_bytes":8*n,"target_label_bytes":8*n,
        "extra_model_positions":0,"taps_transient_bytes_per_target":rgb.TAPS*2 if kernel is not None else 0,
        "color_scratch_bytes_per_native_call":rgb.WINDOW if kernel is not None else 0,
        "peak_explicit_block_array_bytes":max_block,
        "registered_buffer_bytes":sum(x.numel()*x.element_size() for x in model.buffers()),
        "native_shared_tables":None if kernel is None else kernel.shared_bytes,
        "start_utc":utc,"end_utc":end,
    }
    if memory:
        result["memory"] = {"pid":proc.pid,"samples":samples,"after":bench.memory_read(proc),
                            "peak_sampled_rss":max(x["rss"] for x in samples),
                            "uss_after":proc.memory_full_info().uss}
    return result


def verified_context(run,panel,seeds):
    started = time.perf_counter_ns()
    gate = history.read_json(run/"gate.json")
    source = checked.source_files(run)
    if source!=gate["sources"]:
        raise ValueError("The tested shared core, adapter or DLL changed after the semantic gate")
    images,meta,anchors,shapes,states,_ = checked.load_panel(panel,seeds)
    receipt = gate["panels"][panel]
    count = len(meta["rows"])
    if (checked.metadata_hash(meta)!=receipt["metadata_sha256"] or
            receipt["future_and_before_window_checks"]!=count or not receipt["logits_max_abs_diff"] or
            any(x>checked.ATOL for x in receipt["logits_max_abs_diff"].values())):
        raise ValueError("The actual RGB causal/model gate is incomplete")
    return images,meta,anchors,shapes,states,time.perf_counter_ns()-started


def schedule(panel,seed):
    if panel=="dense" and seed==SEEDS[-1]:
        return [ARMS[i:]+ARMS[:i] for i in range(3)]
    return list(permutations(ARMS))


def collect(run,panel):
    seeds = SEEDS
    images,meta,refs,shapes,states,setup = verified_context(run,panel,seeds)
    history.save_json(run/f"{panel}-contract.json",{
        "targets":len(meta["rows"]),"images":len(np.unique(meta["rows"])),"seeds":seeds,
        "threads":torch.get_num_threads(),"affinity":psutil.Process().cpu_affinity(),
        "batch":BATCH,"chunk":CHUNK,"context_setup_ns":setup,"metadata_sha256":checked.metadata_hash(meta),
    })
    path = run/f"{panel}-trials.jsonl"
    if path.exists():
        raise FileExistsError(path)
    expected = {name:int(shape.prod(axis=1).sum()) for name,shape in shapes.items()}
    for seed in seeds:
        orders = schedule(panel,seed)
        for cycle in range(len(orders)):
            for mode in MODES[cycle%2:]+MODES[:cycle%2]:
                paired = {}
                for arm in orders[(cycle+MODES.index(mode))%len(orders)]:
                    target = "raw" if arm=="raw" else "diff"
                    result = trial(run,arm,seed,mode,images,meta,states[seed,target],refs[seed,target],expected[target])
                    paired[arm] = result
                    row = {"round":cycle+1,**result}
                    with path.open("a",encoding="utf-8") as stream:
                        stream.write(json.dumps(row)+"\n")
                    history.event("rgb_cold.trial",panel=panel,seed=seed,arm=arm,mode=mode,
                                  round=cycle+1,wall=result["wall_ns"]/1e9,actual=result["positions"])
                for key in ("positions","active_positions","mean_nll"):
                    if paired["bpe"][key]!=paired["native"][key]:
                        raise ValueError(f"Equivalent RGB cold paths diverged on {key}")


def memory(run,arm):
    seed = SEEDS[0]
    images,meta,refs,shapes,states,setup = verified_context(run,"dense",(seed,))
    first = 32*CHUNK
    panel = bench.fields(meta,0,first)
    target = "raw" if arm=="raw" else "diff"
    expected = int(shapes[target][:first//BATCH].prod(axis=1).sum())
    value = trial(run,arm,seed,"update",images,panel,states[seed,target],refs[seed,target][:first],
                  expected,memory=True)
    history.save_json(run/f"memory-{arm}.json",{"context_setup_ns":setup,**value})


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("sparse","dense","memory"))
    parser.add_argument("--run",type=Path,default=rgb.RUN)
    parser.add_argument("--arm",choices=ARMS)
    config = parser.parse_args()
    history.configure_cpu()
    if config.stage=="memory":
        if config.arm is None:
            parser.error("memory requires --arm")
        memory(config.run,config.arm)
    else:
        collect(config.run,config.stage)
