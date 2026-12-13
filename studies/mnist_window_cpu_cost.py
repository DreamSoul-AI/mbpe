"""Benchmark actual CPU batches for three frozen 192-byte MNIST arms."""

import argparse
from contextlib import nullcontext
from datetime import datetime, timezone
from itertools import permutations
import json
from pathlib import Path
import platform
import struct
import time

import numpy as np
import psutil
import torch
from torch.nn.functional import nll_loss

import mnist_window_vocab_attribution as study


RUN = Path("tmp/2026-11-30-mnist-cpu-cost")
ARCHIVE = study.RUN
ARMS = ("raw", "cifar", "mnist")
MODES = ("prepared_forward", "live_forward", "prepared_update", "live_update")
CHUNK, WARM_BATCHES = 1024, 32
SEED, STEP, BATCH = 291171, 4000, study.BATCH
history, codecs, base, window = study.history, study.codecs, study.base, study.window


def now():
    return datetime.now(timezone.utc).isoformat()


def load_images():
    roles = history.read_json(study.PRIOR/"source-roles.json")
    path = base.SOURCE
    if history.digest_file(path) != roles["source_sha256"]:
        raise ValueError("The locked training IDX changed")
    with path.open("rb") as handle:
        header = struct.unpack(">4I", handle.read(16))
    if header != (2051, 60000, 28, 28):
        raise ValueError("Unexpected registered image geometry")
    idx = np.memmap(path, mode="r", dtype=np.uint8, offset=16, shape=(60000, base.PIXELS))
    order = base.tiled(study.TILE)[0]
    return np.asarray(idx[roles["source_indices"]["dev"]])[:, order]


def trusted(path, hashes):
    if history.digest_file(path) != hashes[path.as_posix()]:
        raise ValueError(f"A frozen benchmark input changed: {path}")


def load_arm(arm):
    seconds = {}
    start = time.perf_counter_ns()
    p = study.stat_group(ARCHIVE, "dev", arm)
    seconds["prepared_packet_load"] = (time.perf_counter_ns()-start)/1e9
    start = time.perf_counter_ns()
    dictionary = study.get_codec(ARCHIVE, arm)
    seconds["shared_codec_load"] = (time.perf_counter_ns()-start)/1e9
    start = time.perf_counter_ns()
    model = base.GrayReadout("raw" if arm=="raw" else "diff",study.TILE,dictionary,SEED)
    seconds["model_construct"] = (time.perf_counter_ns()-start)/1e9
    folder = study.folder(ARCHIVE,SEED,arm)
    file = folder/f"step-{STEP}.pt"
    scorefile = folder/f"eval-{STEP}.npz"
    hash_dir = ARCHIVE if arm=="mnist" else study.PRIOR
    hashes = history.read_json(hash_dir/"artifact-sha256.json")
    trusted(file, hashes)
    trusted(scorefile, hashes)
    start = time.perf_counter_ns()
    state = torch.load(file,weights_only=True)
    model.load_state_dict(state)
    seconds["checkpoint_load_restore"] = (time.perf_counter_ns()-start)/1e9
    nll = history.read_pack(scorefile)
    np.testing.assert_array_equal(nll["shape_full"][:,1], p["lengths"].reshape(-1,BATCH).max(1))
    np.testing.assert_array_equal(nll["shape_full"][:,0], BATCH)
    return {"name":arm, "packet":p, "dictionary":dictionary, "model":model, "state":state,
            "anchor":nll["full"], "checkpoint_path":file.as_posix(),
            "checkpoint_bytes":file.stat().st_size,"initialization":seconds}


def subset(arm, divisor):
    p = arm["packet"]
    keep = np.flatnonzero(p["rows"]%divisor==0)
    return {**arm, "packet":{key:value[keep] for key,value in p.items()}, "anchor":arm["anchor"][keep]}


def fields(p, start, stop):
    return {name:p[name][start:stop] for name in ("rows","cuts","labels")}


def encode_and_pack(observed, cuts, arm, geometry):
    if arm["name"] == "raw":
        return observed.astype(np.uint16), np.full(len(observed), codecs.WINDOW, dtype=np.int64)
    older = codecs.transform(observed[:, :codecs.OLD],cuts,*geometry)
    dictionary = arm["dictionary"]
    vocab = codecs.vq.bpe_encode(dictionary.tokenizer,dictionary.remap,older)
    with_tail = [np.concatenate((left,right)).astype(np.uint16) for left,right in
                 zip(vocab,observed[:,codecs.OLD:],strict=True)]
    return codecs.pack(with_tail)


def live_chunk(images, arm, start, stop, geometry, timings):
    p = arm["packet"]
    tick = time.perf_counter_ns()
    batch = fields(p,start,stop)
    observed = base.visible(images,batch["rows"],batch["cuts"])
    after_gather = time.perf_counter_ns()
    batch["ids"],batch["lengths"] = encode_and_pack(observed,batch["cuts"],arm,geometry)
    after_codec = time.perf_counter_ns()
    timings["window_gather"] += after_gather-tick
    timings["encode_pack"] += after_codec-after_gather
    return batch


def preparation_proof(images, arms, geometry):
    proof = {}
    for arm, case in arms.items():
        p = case["packet"]
        tick = time.perf_counter_ns()
        for begin in range(0,len(p["rows"]),CHUNK):
            stop = min(begin+CHUNK,len(p["rows"]))
            timings = {"window_gather":0,"encode_pack":0}
            live = live_chunk(images,case,begin,stop,geometry,timings)
            np.testing.assert_array_equal(images[live["rows"],live["cuts"]],live["labels"])
            np.testing.assert_array_equal(live["lengths"], p["lengths"][begin:stop])
            np.testing.assert_array_equal(live["ids"],p["ids"][begin:stop,:live["ids"].shape[1]])
        proof[arm] = {"targets":len(p["rows"]),"seconds":(time.perf_counter_ns()-tick)/1e9}
    for name in ("rows","cuts","pixels","labels"):
        for arm in ARMS[1:]:
            np.testing.assert_array_equal(arms["raw"]["packet"][name],arms[arm]["packet"][name])
    return proof


def step_for(model, ids, cuts, labels, optimizer):
    if optimizer is not None:
        optimizer.zero_grad(set_to_none=True)
    loss = nll_loss(model(ids,cuts),labels)
    if optimizer is not None:
        loss.backward()
        optimizer.step()
    return float(loss.detach())


def warm(arm, update, cache=None):
    model,p = arm["model"],arm["packet"]
    model.load_state_dict(arm["state"])
    model.train(update)
    optimizer = torch.optim.AdamW(model.parameters(),lr=.001) if update else None
    with (nullcontext() if update else torch.no_grad()):
        for i in range(WARM_BATCHES):
            offset = i*BATCH
            ids,_,cuts,labels = window.tensor_batch(p,offset)
            if cache is not None:
                model.batch_taps = torch.from_numpy(cache[offset:offset+BATCH]).long()
            step_for(model,ids,cuts,labels,optimizer)


def memory_read(proc):
    info = proc.memory_info()
    return {"rss": int(info.rss), "lifetime_peak_wset": int(getattr(info,"peak_wset",info.rss))}


def run_trial(arm, mode, images, geometry, cache=None, sample_memory=False):
    model, p = arm["model"], arm["packet"]
    update, live = mode.endswith("update"), mode.startswith("live")
    if live and cache is not None:
        raise ValueError("The cache control expects an already prepared input")
    n = len(p["rows"])
    if n%BATCH or CHUNK%BATCH:
        raise ValueError("An actual aligned batch cannot be shortened")
    warm(arm,update,cache)
    init = time.perf_counter_ns()
    model.load_state_dict(arm["state"])
    optimizer = torch.optim.AdamW(model.parameters(),lr=.001) if update else None
    model.train(update)
    reset_ns = time.perf_counter_ns()-init
    paid, loss, count = 0,0.,0
    proc = psutil.Process()
    observations = [memory_read(proc)] if sample_memory else []
    phases = {"window_gather":0,"encode_pack":0}
    begin = now()
    cpu, wall = time.process_time_ns(),time.perf_counter_ns()
    with (nullcontext() if update else torch.no_grad()):
        for start in range(0,n,CHUNK):
            stop = min(start+CHUNK,n)
            if live:
                current = live_chunk(images,arm,start,stop,geometry,phases)
            else:
                current = {key:value[start:stop] for key,value in p.items()}
            if sample_memory:
                observations.append(memory_read(proc))
            for offset in range(0,stop-start,BATCH):
                ids,_,cuts,labels = window.tensor_batch(current,offset)
                if cache is not None:
                    first = start+offset
                    model.batch_taps = torch.from_numpy(cache[first:first+BATCH]).long()
                loss += step_for(model,ids,cuts,labels,optimizer)
                paid += ids.numel()
                count += len(labels)
            if sample_memory:
                observations.append(memory_read(proc))
    wall_ns, cpu_ns = time.perf_counter_ns()-wall,time.process_time_ns()-cpu
    end = now()
    expected = int(p["lengths"].reshape(-1,BATCH).max(1).sum()*BATCH)
    if count!=n or paid!=expected or not np.isfinite(loss):
        raise ValueError("Actual measured inputs or losses failed their accounting")
    mean = loss*BATCH/n
    if not update:
        np.testing.assert_allclose(mean,arm["anchor"].mean(dtype=np.float64),rtol=0,atol=1e-6)
    return {"arm":arm["name"],"mode":mode,"wall_ns":wall_ns,"cpu_ns":cpu_ns,"hot_reset_ns":reset_ns,
            "targets":count,"updates":count//BATCH if update else 0,"batches":count//BATCH,
            "actual_padded_positions":paid,"active_positions":int(p["lengths"].sum()),
            "mean_nll":mean,"phases_ns":phases,"start_utc":begin,"end_utc":end,
            "memory_samples":observations}


def record(path,row):
    with path.open("a",encoding="utf-8") as handle:
        handle.write(json.dumps(row,ensure_ascii=False)+"\n")
    history.event("mnist_cpu.trial",arm=row["arm"],mode=row["mode"],round=row.get("round"),
                  wall_seconds=row["wall_ns"]/1e9,targets=row["targets"],paid=row["actual_padded_positions"])


def run_main(run):
    started = time.perf_counter()
    images = load_images()
    image_load = time.perf_counter()-started
    geometry = base.tiled(study.TILE)[-1]
    arms = {name:load_arm(name) for name in ARMS}
    proof = preparation_proof(images,arms,geometry)
    proc = psutil.Process()
    counts = {}
    for name, arm in arms.items():
        p = arm["packet"]
        table = arm["dictionary"]
        path = base.VOCAB if name=="cifar" else ARCHIVE/"mnist-bpe.json"
        actual = codecs.position_account(p["ids"],p["lengths"],"raw" if name=="raw" else "diff")
        counts[name] = {**actual,"int64_token_bytes":actual["actual_padded"]*8,
                        "fp32_one_embedding_per_position":actual["actual_padded"]*16*4,
                        "public_cut_int64_bytes":len(p["rows"])*8,
                        "shared_tokenizer_bytes":path.stat().st_size if table is not None else 0,
                        "checkpoint_bytes":arm["checkpoint_bytes"],
                        "prepared_packet_arrays_bytes":sum(value.nbytes for value in p.values()),
                        "initialization_seconds":arm["initialization"]}
    history.save_json(run/"protocol.json",{"python":platform.python_version(),"torch":torch.__version__,
          "numpy":np.__version__,"psutil":psutil.__version__,"os":platform.platform(),
          "affinity":proc.cpu_affinity(),"nice":str(proc.nice()),"torch_threads":torch.get_num_threads(),
          "source_dev_load_and_hash_seconds":image_load,"rounds":6,"chunk":CHUNK,"batch":BATCH,
          "seed":SEED,"checkpoint_step":STEP,"warm_batches":WARM_BATCHES,"actual_inputs_checked":proof,
          "positions":counts})
    orders = list(permutations(ARMS))
    for round_idx in range(6):
        position = round_idx%len(MODES)
        sequence = MODES[position:]+MODES[:position]
        pair = {}
        for mode in sequence:
            for name in orders[(round_idx+MODES.index(mode))%len(orders)]:
                row = run_trial(arms[name],mode,images,geometry)
                pair[name,mode] = row["mean_nll"]
                record(run/"main-trials.jsonl",{"round":round_idx+1,**row})
        for name in ARMS:
            for op in ("forward","update"):
                np.testing.assert_allclose(pair[name,f"prepared_{op}"],pair[name,f"live_{op}"],rtol=0,atol=1e-7)


def run_memory(run, name):
    proc = psutil.Process()
    first = memory_read(proc)
    images = load_images()
    arm = subset(load_arm(name),4)
    built = memory_read(proc)
    uss_before = getattr(proc.memory_full_info(),"uss",None)
    model = arm["model"]
    parameters = {key:value.numel()*value.element_size() for key,value in model.named_parameters()}
    buffers = {key:value.numel()*value.element_size() for key,value in model.named_buffers()}
    chosen = run_trial(arm,"live_update",images,base.tiled(study.TILE)[-1],sample_memory=True)
    measured = chosen["memory_samples"]
    end = memory_read(proc)
    uss_after = getattr(proc.memory_full_info(),"uss",None)
    history.save_json(run/f"memory-{name}.json",{"mode":"fresh process / every encoded chunk","arm":name,
                      "pid":proc.pid,"affinity":proc.cpu_affinity(),"torch_threads":torch.get_num_threads(),
                      "first_after_import":first,"init_after_dev_and_checkpoint":built,"after":end,
                      "uss_after_init":uss_before,"uss_after_trial":uss_after,
                      "parameter_bytes":parameters,"buffer_bytes":buffers,
                      "peak_sampled_rss":max(m["rss"] for m in measured),"sampled":len(measured),
                      "trial":chosen})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("main","memory"))
    parser.add_argument("--arm",choices=ARMS)
    parser.add_argument("--run",type=Path,default=RUN)
    args = parser.parse_args()
    history.configure_cpu()
    if args.stage == "main":
        run_main(args.run)
    else:
        if args.arm is None:
            parser.error("memory requires --arm")
        run_memory(args.run,args.arm)


if __name__=="__main__":
    main()
