"""Compare raw and frozen native BPE at matched target order and batch width."""

import argparse
from contextlib import nullcontext
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np
import psutil
import torch

import cifar10_rgb_cold_path as rgb_study
import mnist_window_cold_path as mnist_study


RUN = Path("tmp/2026-11-30-fixed-window-batch")
bench,history = mnist_study.bench,mnist_study.bench.history
rgb_run,mono_run = rgb_study.rgb.RUN,mnist_study.cold.RUN
DATASETS = ("cifar","mnist")
ARMS = ("raw","native")
MODES = ("forward","update")
SEED = 291171
CHUNK = bench.CHUNK
TARGETS = {"cifar":134400,"mnist":110592}
INDEX_KEYS = ("rows","cuts","labels")


@dataclass(frozen=True)
class Panel:
    name: str
    images: np.ndarray
    metadata: dict
    checkpoints: dict
    anchors: dict
    edge: dict

    def observed(self,subset):
        take = rgb_study.codecs.windows if self.name=="cifar" else bench.base.visible
        return take(self.images,subset["rows"],subset["cuts"])

    def setup(self,arm,update):
        if self.name=="cifar":
            _,kernel,_,model,optimizer,times = rgb_study.prepare_trial(
                rgb_run,arm,SEED,self.checkpoints[arm],update)
        else:
            _,_,kernel,model,optimizer,times = mnist_study.build(
                mono_run,arm,self.checkpoints[arm],update)
        return kernel,model,optimizer,times


def metadata_hash(data):
    return sha256(b"".join(data[k].tobytes() for k in INDEX_KEYS)).hexdigest()


def load(name):
    if name=="cifar":
        images,metadata,refs,_,states,elapsed = rgb_study.verified_context(rgb_run,"dense",(SEED,))
        checkpoints = {arm:states[SEED,"raw" if arm=="raw" else "diff"] for arm in ARMS}
        anchors = {arm:refs[SEED,"raw" if arm=="raw" else "diff"] for arm in ARMS}
        contract = history.read_json(rgb_run/"dense-contract.json")
        if metadata_hash(metadata)!=contract["metadata_sha256"] or contract["batch"]!=8:
            raise ValueError("CIFAR board differs from archived B8 target order")
        prior = rgb_run/"dense-trials.jsonl"
    else:
        images,metadata,refs,elapsed = mnist_study.context(mono_run)
        checkpoints = {arm:refs["raw" if arm=="raw" else "mnist"]["file"] for arm in ARMS}
        anchors = {arm:refs["raw" if arm=="raw" else "mnist"]["full"] for arm in ARMS}
        contract = history.read_json(mono_run/"full-contract.json")
        indices = np.arange(len(metadata["rows"]))
        if (sha256(indices.tobytes()).hexdigest()!=contract["indices_sha256"]
                or contract["batch_size"]!=8):
            raise ValueError("MNIST board differs from archived B8 target order")
        prior = mono_run/"full-trials.jsonl"
    count = TARGETS[name]
    if len(metadata["rows"])!=count or contract["targets"]!=count or contract["chunk"]!=CHUNK:
        raise ValueError("B8 archive uses a different target or front-end chunk")
    if contract["affinity"]!=[0] or (contract.get("threads",1)!=1):
        raise ValueError("B8 archive did not run with the fixed single-thread contract")
    manifest = history.read_json(prior.parent/"artifact-sha256.json")
    bench.trusted(prior,manifest)
    edge = {"prior":prior.as_posix(),"prior_sha256":manifest[prior.as_posix()],
            "metadata_sha256":metadata_hash(metadata),"context_load_ns":elapsed}
    return Panel(name,images,metadata,checkpoints,anchors,edge)


def encode(panel,subset,kernel):
    observed = panel.observed(subset)
    if kernel is None:
        ids = observed.astype(np.uint16)
        lengths = np.full(len(ids),192,dtype=np.int64)
        taps = None
    else:
        ids,lengths,taps = kernel.block(observed,subset["cuts"])
    subset.update(ids=ids,lengths=lengths)
    return taps


def model_batch(model,subset,taps,offset,width):
    ids,_,cuts,labels = bench.window.tensor_batch(subset,offset,count=width)
    if taps is not None:
        model.block_taps = torch.from_numpy(taps[offset:offset+width]).long()
    return ids,cuts,labels


def choose_data(panel,stage):
    n = len(panel.metadata["rows"])
    if stage=="memory":
        probe = np.arange(32768) if panel.name=="cifar" else np.flatnonzero(panel.metadata["rows"]%4==0)
    elif stage=="supplement":
        probe = np.arange(8192)
    else:
        probe = np.arange(n)
    return {k:panel.metadata[k][probe] for k in INDEX_KEYS},probe


def kernel_contract(panel,receipt):
    if receipt["panels"][panel.name]["metadata_sha256"]!=panel.edge["metadata_sha256"]:
        raise ValueError("The exact board of the qualification gate changed")
    if receipt["panels"][panel.name]["prior_sha256"]!=panel.edge["prior_sha256"]:
        raise ValueError("The archived paired B8 evidence changed")


def run_trial(panel,arm,mode,width,chunk,data,indices,*,memory=False,latency_path=None):
    n = len(indices)
    if n%width or chunk%width:
        raise ValueError("A matched target order must form complete batches and aligned blocks")
    update = mode=="update"
    proc = psutil.Process()
    affinity,threads = proc.cpu_affinity(),torch.get_num_threads()
    if affinity!=[0] or threads!=1:
        raise ValueError("Current timing is not on the same single logical CPU as the archived B8")
    observations = [bench.memory_read(proc)] if memory else []
    service = np.empty(n,dtype=np.int64) if width==1 and chunk==1 and not memory else None
    utc = bench.now()
    start,started_cpu = time.perf_counter_ns(),time.process_time_ns()
    kernel,model,opt,parts = panel.setup(arm,update)
    block_start,loop_cpu = time.perf_counter_ns(),time.process_time_ns()
    if memory:
        observations.append(bench.memory_read(proc))
    paid,active,loss,peak_arrays = 0,0,0.,0
    first_ready = None
    phases = dict.fromkeys(("window_and_encode","tensor_and_model"),0)
    with (nullcontext() if update else torch.no_grad()):
        for i in range(0,n,chunk):
            stop = min(i+chunk,n)
            begin = time.perf_counter_ns()
            subset = bench.fields(data,i,stop)
            taps = encode(panel,subset,kernel)
            encoded = time.perf_counter_ns()
            phases["window_and_encode"] += encoded-begin
            ids,lengths = subset["ids"],subset["lengths"]
            base_ids = ids.base if isinstance(ids.base,np.ndarray) else ids
            peak_arrays = max(peak_arrays,(stop-i)*192+base_ids.nbytes+lengths.nbytes
                              +(0 if taps is None else taps.nbytes))
            if memory and i%CHUNK==0:
                observations.append(bench.memory_read(proc))
            active += int(lengths.sum())
            for offset in range(0,stop-i,width):
                values,cuts,labels = model_batch(model,subset,taps,offset,width)
                loss += bench.step_for(model,values,cuts,labels,opt)
                paid += values.numel()
                if first_ready is None:
                    first_ready = time.perf_counter_ns()-start
            if taps is not None:
                model.block_taps = None
            finish = time.perf_counter_ns()
            phases["tensor_and_model"] += finish-encoded
            if service is not None:
                service[i] = finish-begin
            if memory and stop%CHUNK==0:
                observations.append(bench.memory_read(proc))
            del subset,ids,lengths,base_ids,taps
    wall = time.perf_counter_ns()-start
    cpu = time.process_time_ns()-started_cpu
    end = bench.now()
    mean = loss*width/n
    if not update:
        np.testing.assert_allclose(mean,panel.anchors[arm][indices].mean(dtype=np.float64),atol=1e-6,rtol=0)
    row = {
        "dataset":panel.name,"arm":arm,"mode":mode,"batch_size":width,"chunk":chunk,
        "affinity":affinity,"torch_threads":threads,"nice":str(proc.nice()),
        "targets":n,"batches":n//width,"updates":n//width if update else 0,
        "wall_ns":wall,"cpu_ns":cpu,"setup_wall_ns":block_start-start,"setup_cpu_ns":loop_cpu-started_cpu,
        "start_utc":utc,"end_utc":end,"phases_ns":phases,"setup_ns":parts,
        "positions":paid,"active_positions":active,"nll_mean":mean,
        "explicit_block_bytes":peak_arrays,"public_cut_bytes":n*8,"target_label_bytes":n*8,
        "first_batch_ready_ns":first_ready,
    }
    if service is not None:
        row["request_latency_ns"] = {
            k:float(v) for k,v in zip(("p50","p95","p99"),np.quantile(service,(.5,.95,.99)),strict=True)
        }
        if latency_path is not None:
            np.savez_compressed(latency_path,service_ns=service)
            row["latency_array"] = latency_path.as_posix()
    if memory:
        row["memory"] = {"pid":proc.pid,"samples":observations,"after":bench.memory_read(proc),
                         "sampled_peak":max(p["rss"] for p in observations),
                         "uss_after":proc.memory_full_info().uss}
    return row


def write_trial(path,row):
    with path.open("a",encoding="utf-8") as stream:
        stream.write(json.dumps(row)+"\n")
    history.event("batch_cold.trial",**{key:row.get(key) for key in
                   ("dataset","arm","mode","batch_size","chunk","round","targets","wall_ns","positions")})


def collect(run,name,width):
    panel = load(name)
    receipt = history.read_json(run/"gate.json")
    kernel_contract(panel,receipt)
    data,indices = choose_data(panel,"full")
    path = run/f"{name}-b{width}-trials.jsonl"
    if path.exists():
        raise FileExistsError(path)
    repeats,chunk = (2,1) if width==1 else (4,CHUNK)
    expected = receipt["panels"][name]["shape"][str(width)]
    for i in range(repeats):
        for mode in MODES[i%2:]+MODES[:i%2]:
            order = ARMS if (i+MODES.index(mode))%2==0 else tuple(reversed(ARMS))
            for arm in order:
                latency = run/f"latency-{name}-{arm}-{mode}-r{i+1}.npz" if width==1 else None
                row = run_trial(panel,arm,mode,width,chunk,data,indices,latency_path=latency)
                if row["positions"]!=expected[arm]["paid"] or row["active_positions"]!=expected[arm]["active"]:
                    raise ValueError("Actual batch padding differs from the frozen schedule")
                write_trial(path,{"round":i+1,**row})


def supplement(run):
    for name in DATASETS:
        panel = load(name)
        kernel_contract(panel,history.read_json(run/"gate.json"))
        data,indices = choose_data(panel,"supplement")
        for i in range(2):
            for chunk in ((1,CHUNK) if i==0 else (CHUNK,1)):
                for arm in (ARMS if (i+(chunk==CHUNK))%2==0 else tuple(reversed(ARMS))):
                    path = run/f"latency-supplement-{name}-{arm}-r{i+1}.npz" if chunk==1 else None
                    row = run_trial(panel,arm,"forward",1,chunk,data,indices,latency_path=path)
                    write_trial(run/"supplement-trials.jsonl",{"round":i+1,**row})


def memory(run,name,arm,width):
    panel = load(name)
    kernel_contract(panel,history.read_json(run/"gate.json"))
    data,indices = choose_data(panel,"memory")
    row = run_trial(panel,arm,"update",width,1 if width==1 else CHUNK,data,indices,memory=True)
    history.save_json(run/f"memory-{name}-{arm}-b{width}.json",row)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("timing","supplement","memory"))
    parser.add_argument("--dataset",choices=DATASETS)
    parser.add_argument("--run",type=Path,default=RUN)
    parser.add_argument("--batch",type=int,choices=(1,32))
    parser.add_argument("--arm",choices=ARMS)
    args = parser.parse_args()
    history.configure_cpu()
    if args.stage=="supplement":
        supplement(args.run)
    elif args.dataset is None or args.batch is None:
        parser.error("--dataset and --batch are required for the measured arms")
    elif args.stage=="timing":
        collect(args.run,args.dataset,args.batch)
    elif args.arm is None:
        parser.error("--arm is required when measuring a fresh memory process")
    else:
        memory(args.run,args.dataset,args.arm,args.batch)
