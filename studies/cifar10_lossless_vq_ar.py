"""Run a matched CPU AR comparison only after the lossless VQ position gate passes."""

import argparse
from pathlib import Path
import time

import numpy as np
import psutil
import torch
from torch import nn
from torch.nn import functional as F

from cifar10_ar_nll_eval import paired_intervals
from cifar10_lossless_vq_bpe import BATCH, BOS, PAD, BYTE_CLASSES, event
from rgb_capacity_study import digest_file, read_json, resource_receipt, save_json


SEEDS = (291149, 291150)
STEPS = (0, 250, 500, 750, 1000)
WIDTH = 64


class PixelGru(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(PAD+1, WIDTH, padding_idx=PAD)
        self.gru = nn.GRU(WIDTH, WIDTH, batch_first=True)
        self.head = nn.Linear(WIDTH, BYTE_CLASSES)

    def forward(self, ids, lengths):
        states, _ = self.gru(self.embedding(ids))
        return self.head(states[torch.arange(len(ids)), lengths-1])


def protocol(run):
    settings = read_json(run/"protocol.json")
    candidate = settings["ar_choice"]
    if candidate not in {"vq-bpe","vq-zero"}:
        raise ValueError("Position gate did not approve a lossless VQ arm")
    ratios = settings["padding_ratios_to_raw"][candidate]
    if ratios["dev"]>.95 or ratios["offset"]>=1:
        raise ValueError("Candidate is outside the precommitted position gate")
    return settings,candidate


def verify(run, filename, settings):
    path = run/filename
    if digest_file(path)!=settings["sha256"][filename]:
        raise ValueError(f"Frozen input differs: {filename}")
    return path


def prepare(run):
    settings,candidate = protocol(run)
    for name in ("raw",candidate):
        for panel in ("fit","dev","offset"):
            verify(run,f"{name}-{panel}.npz",settings)
    verify(run,"schedule.npz",settings)
    frozen = {}
    for seed in SEEDS:
        torch.manual_seed(seed)
        name = f"pixel-initial-{seed}.pt"
        weights = run/name
        if weights.exists():
            raise FileExistsError(weights)
        torch.save(PixelGru().state_dict(),weights)
        frozen[name] = digest_file(weights)
    save_json(run/"ar-protocol.json",{"chosen":candidate,"initial":frozen,"source_sha256":digest_file(run/"protocol.json"),
                                    "steps":STEPS,"batch_size":BATCH,"width":WIDTH,"uses_external_position_slots":False})
    event("vq_pixel_ar.prepared",chosen=candidate)


def batches(run, arm, panel, settings):
    with np.load(verify(run,f"{arm}-{panel}.npz",settings),allow_pickle=False) as saved:
        ids = torch.from_numpy(saved["ids"].astype(np.int64))
        lengths = torch.from_numpy(saved["lengths"].astype(np.int64))
    with np.load(verify(run,"schedule.npz",settings),allow_pickle=False) as frozen:
        meta = {key:frozen[f"{panel}_{key}"] for key in ("rows","cuts","labels")}
    rows = torch.arange(len(ids))
    valid = torch.arange(ids.shape[1])[None,:] < lengths[:,None]
    if (len(ids)%BATCH or not (ids[:,0]==BOS).all() or not (ids[~valid]==PAD).all()
            or not (ids[rows,lengths-1]<PAD).all() or not (ids[valid]<PAD).all()):
        raise ValueError("False BOS/PAD accounting or unknown content token")
    labels = torch.from_numpy(meta["labels"].astype(np.int64))
    result = []
    for begin in range(0,len(ids),BATCH):
        end = begin+BATCH
        batch_len = lengths[begin:end]
        width = int(batch_len.max())
        result.append((ids[begin:end,:width].contiguous(),batch_len,labels[begin:end]))
    if sum(x[0].numel() for x in result)!=settings["arms"][arm][panel]["actual_padded"]:
        raise ValueError("Actual AR tensor width differs from frozen position accounting")
    return result,meta


@torch.inference_mode()
def score(model, data, meta, file):
    started = time.perf_counter()
    model.eval()
    logits = np.concatenate([model(ids,lengths).numpy() for ids,lengths,_ in data])
    if not np.isfinite(logits).all():
        raise ValueError("Non-finite prediction")
    shapes = np.array([ids.shape for ids,_,_ in data])
    np.savez(file,logits=logits,batch_shapes=shapes,**meta)
    event("vq_pixel_ar.scored",model=file.parent.name,file=file.name,seconds=time.perf_counter()-started,
          targets=len(logits),padded=int(np.prod(shapes,axis=1).sum()))


def fit(run, seed, arm, settings):
    start = time.perf_counter()
    ar = read_json(run/"ar-protocol.json")
    name = f"pixel-initial-{seed}.pt"
    if digest_file(run/"protocol.json")!=ar["source_sha256"] or digest_file(run/name)!=ar["initial"][name]:
        raise ValueError("The launch protocol or common initialization changed")
    model = PixelGru()
    model.load_state_dict(torch.load(run/name,map_location="cpu",weights_only=True))
    optimizer = torch.optim.Adam(model.parameters(),lr=.001)
    train,_ = batches(run,arm,"fit",settings)
    dev,meta = batches(run,arm,"dev",settings)
    if len(train)!=STEPS[-1] or optimizer.state:
        raise ValueError("The matched training budget or cold optimizer changed")
    out = run/f"{seed}-{arm}"
    out.mkdir()
    prior = 0
    saved = []
    event("vq_pixel_ar.fit_started",seed=seed,arm=arm,cpu=psutil.Process().cpu_affinity())
    for step in STEPS:
        model.train()
        started = time.perf_counter()
        losses,padded,effective = [],0,0
        for ids,lengths,labels in train[prior:step]:
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(ids,lengths),labels)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
            padded += ids.numel()
            effective += int(lengths.sum())
        if step>prior:
            seconds = time.perf_counter()-started
            block = {"from_step":prior,"step":step,"updates":step-prior,"update_seconds":seconds,
                     "updates_per_second":(step-prior)/seconds,"training_nll":float(np.mean(losses)),
                     "effective":effective,"padded":padded,"padded_activation_bytes":padded*384}
            saved.append(block)
            event("vq_pixel_ar.updates",seed=seed,arm=arm,**block)
        torch.save(model.state_dict(),out/f"checkpoint-{step}.pt")
        score(model,dev,meta,out/f"dev-{step}.npz")
        prior=step
    result={"seed":seed,"arm":arm,"parameters":sum(p.numel() for p in model.parameters()),
            "updates":saved,"elapsed_seconds":time.perf_counter()-start,"resources":resource_receipt()}
    save_json(out/"result.json",result)
    event("vq_pixel_ar.fit_complete",seed=seed,arm=arm,seconds=time.perf_counter()-start)


def offset_score(run, seed, arm, settings):
    out=run/f"{seed}-{arm}"
    model=PixelGru()
    model.load_state_dict(torch.load(out/f"checkpoint-{STEPS[-1]}.pt",map_location="cpu",weights_only=True))
    data,meta=batches(run,arm,"offset",settings)
    score(model,data,meta,out/f"offset-{STEPS[-1]}.npz")


def nll(logits, labels):
    logits = logits.astype(np.float64)
    m = logits.max(axis=1)
    return m+np.log(np.exp(logits-m[:,None]).sum(axis=1))-logits[np.arange(len(labels)),labels]


def compare(run, seed, arm, panel, step, schedule):
    rows,cuts,labels=(schedule[f"{panel}_{name}"] for name in ("rows","cuts","labels"))
    outcomes=[]
    for branch in ("raw",arm):
        with np.load(run/f"{seed}-{branch}"/f"{panel}-{step}.npz",allow_pickle=False) as f:
            if not all(np.array_equal(a,f[key]) for a,key in ((rows,"rows"),(cuts,"cuts"),(labels,"labels"))):
                raise ValueError("Paired original target differs from frozen image and cut")
            outcomes.append((nll(f["logits"],labels),int(np.prod(f["batch_shapes"],axis=1).sum())))
    (a,pos_a),(b,pos_b)=outcomes
    by_image=np.bincount(rows,weights=b-a,minlength=len(schedule["classes"]))/np.bincount(rows,minlength=len(schedule["classes"]))
    marginal=np.bincount(schedule["fit_labels"][:step*BATCH],minlength=BYTE_CLASSES)+1
    return {"step":step,"targets":len(rows),"raw_nll":float(a.mean()),"vq_nll":float(b.mean()),"raw_padded":pos_a,"vq_padded":pos_b,
            "paired":paired_intervals(by_image,schedule["classes"]),"marginal_nll":float(-np.log(marginal[labels]/marginal.sum()).mean()),
            "offsets_nll_delta":[float((b-a)[cuts%12==i].mean()) for i in range(12)]}


def report(run, seed, arm, settings):
    with np.load(verify(run,"schedule.npz",settings),allow_pickle=False) as data:
        schedule=dict(data)
    dev=[compare(run,seed,arm,"dev",step,schedule) for step in STEPS]
    offset=compare(run,seed,arm,"offset",STEPS[-1],schedule)
    training={branch:read_json(run/f"{seed}-{branch}"/"result.json") for branch in ("raw",arm)}
    save_json(run/f"ar-report-{seed}.json",{"seed":seed,"candidate":arm,"dev":dev,"offset":offset,"training":training})
    event("vq_pixel_ar.reported",seed=seed,final=dev[-1],offset=offset)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("prepare","fit","offset","report"))
    p.add_argument("--run",type=Path,required=True)
    p.add_argument("--seed",type=int,choices=SEEDS,default=SEEDS[0])
    p.add_argument("--arm",choices=("raw","candidate"))
    args=p.parse_args()
    worker=psutil.Process()
    worker.nice(psutil.IDLE_PRIORITY_CLASS)
    eligible=[cpu for cpu in worker.cpu_affinity() if cpu<4] or worker.cpu_affinity()
    worker.cpu_affinity([eligible[0]])
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if psutil.virtual_memory().available<4*1024**3:
        raise RuntimeError("At least 4 GiB of available memory is required")
    settings,candidate=protocol(args.run)
    if args.stage=="prepare":
        prepare(args.run)
    elif args.stage=="report":
        report(args.run,args.seed,candidate,settings)
    else:
        if args.arm is None:
            p.error("fit and offset require --arm")
        arm=candidate if args.arm=="candidate" else "raw"
        if args.stage=="fit":
            fit(args.run,args.seed,arm,settings)
        else:
            offset_score(args.run,args.seed,arm,settings)
