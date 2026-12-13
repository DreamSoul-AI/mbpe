"""Verify source identity, packed batch widths, fixed-parameter NLL and mean gradients."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import nll_loss

import fixed_window_batch_study as work


history,bench = work.history,work.bench
ATOL, GRAD_ATOL = 1e-5,2e-5
WIDTHS = (1,8,32)


def archived_pairs(panel):
    path = Path(panel.edge["prior"])
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    picked = [r for r in records if r["arm"] in work.ARMS and
              (panel.name=="mnist" or r["seed"]==work.SEED)]
    keys = {(r["round"],r["arm"],r["mode"]) for r in picked}
    if len(picked)!=24 or len(keys)!=24:
        raise ValueError("B8 has to supply the original six paired trials per mode")
    for row in picked:
        count = len(panel.metadata["rows"])
        if row["targets"]!=count or row["batches"]!=count//8:
            raise ValueError("B8 contains a different actual target or batch count")
    return picked


def original_stream(panel,arm):
    if panel.name=="cifar":
        account = history.read_json(work.rgb_study.rgb.PRIOR/"dense-account-050.json")["arm"]
        entry = account["raw" if arm=="raw" else "diff"]
        return entry["width_max"],entry["tensor_ids_sha256"],None
    trainer = work.mnist_study.bench.study
    packet = trainer.stat_group(work.mnist_study.bench.ARCHIVE,"dev","raw" if arm=="raw" else "mnist")
    return packet["ids"].shape[1],sha256(packet["ids"].tobytes()).hexdigest(),packet["lengths"]


def parity_block(panel,kernel,data,base,taps):
    pick = np.unique(np.asarray((0,min(7,len(taps)-1),min(31,len(taps)-1),len(taps)-1)))
    cuts = data["cuts"][pick]
    subset = {key:data[key][pick] for key in work.INDEX_KEYS}
    seen = panel.observed(subset)
    for lane,i in enumerate(pick):
        ids,lengths,small_taps = kernel.block(seen[lane:lane+1],cuts[lane:lane+1])
        n = int(lengths[0])
        if n!=base["lengths"][i]:
            raise ValueError("Changing the encoder block affected the true token width")
        np.testing.assert_array_equal(ids[0],base["ids"][i,:n])
        np.testing.assert_array_equal(small_taps[0],taps[i])
    whole,extent,bulk_taps = kernel.block(seen,cuts)
    for i,n in enumerate(extent):
        np.testing.assert_array_equal(whole[i,:n],base["ids"][pick[i],:n])
        np.testing.assert_array_equal(bulk_taps[i],taps[pick[i]])
    return len(pick)


@torch.no_grad()
def forward_gate(panel,arm,kernel,model):
    n = len(panel.anchors[arm])
    rich_width,expected_stream,archive_lengths = original_stream(panel,arm)
    output = {width:np.empty(n,dtype=np.float32) for width in (1,32)}
    widths = {width:[] for width in WIDTHS}
    hasher = sha256()
    lengths_seen = []
    isolated = 0
    for start in range(0,n,work.CHUNK):
        stop = min(start+work.CHUNK,n)
        data = bench.fields(panel.metadata,start,stop)
        taps = work.encode(panel,data,kernel)
        lengths = data["lengths"]
        lengths_seen.append(lengths)
        if archive_lengths is not None:
            np.testing.assert_array_equal(lengths,archive_lengths[start:stop])
        if taps is not None:
            isolated += parity_block(panel,kernel,data,data,taps)
        expanded_width = np.full((stop-start,rich_width),bench.codecs.PAD,dtype=np.uint16)
        expanded_width[:,:data["ids"].shape[1]] = data["ids"]
        hasher.update(expanded_width)
        for width in WIDTHS:
            widths[width].append(lengths.reshape(-1,width).max(axis=1))
        for width in output:
            for i in range(0,stop-start,width):
                ids,cuts,labels = work.model_batch(model,data,taps,i,width)
                output[width][start+i:start+i+width] = nll_loss(model(ids,cuts),labels,reduction="none").numpy()
        if stop%(32*work.CHUNK)==0 or stop==n:
            history.event("batch_cold.gate_progress",dataset=panel.name,arm=arm,targets=stop)
    if hasher.hexdigest()!=expected_stream:
        raise ValueError("The causal token stream differs from its frozen unsliced matrix")
    for values in output.values():
        np.testing.assert_allclose(values,panel.anchors[arm],atol=ATOL,rtol=0)
    np.testing.assert_allclose(output[1],output[32],atol=ATOL,rtol=0)
    widths = {width:np.concatenate(w) for width,w in widths.items()}
    actual = np.concatenate(lengths_seen)
    shapes = {width:{"paid":int(w.sum()*width),"active":int(actual.sum()),
                     "min":int(w.min()),"max":int(w.max()),"batches":len(w)}
              for width,w in widths.items()}
    proof = {
        "targets":n,"id_sha256":expected_stream,"isolated_b1_targets_checked":isolated,
        "b1_archive_max_abs":float(np.max(np.abs(output[1]-panel.anchors[arm]))),
        "b32_archive_max_abs":float(np.max(np.abs(output[32]-panel.anchors[arm]))),
        "b1_b32_nll_max_abs":float(np.max(np.abs(output[1]-output[32]))),
    }
    return proof,shapes,output,widths


def gradient_gate(panel,arm,model,kernel):
    model.train()
    maximum,nll_maximum = 0.,0.
    n = len(panel.anchors[arm])
    starts = (0,(n//64)*32,n-32)
    params = tuple(model.parameters())
    for start in starts:
        batch = bench.fields(panel.metadata,start,start+32)
        taps = work.encode(panel,batch,kernel)
        ids,cuts,labels = work.model_batch(model,batch,taps,0,32)
        scores = model(ids,cuts)
        joint = nll_loss(scores,labels)
        gradients = torch.autograd.grad(joint,params)
        sums = [torch.zeros_like(p,dtype=torch.float64) for p in params]
        losses = []
        for i in range(32):
            values,times,y = work.model_batch(model,batch,taps,i,1)
            value = nll_loss(model(values,times),y)
            losses.append(float(value.detach()))
            for acc,grad in zip(sums,torch.autograd.grad(value,params),strict=True):
                acc.add_(grad)
        for actual,acc in zip(gradients,sums,strict=True):
            expected = (acc/32).to(actual.dtype)
            torch.testing.assert_close(actual,expected,rtol=0,atol=GRAD_ATOL)
            maximum = max(maximum,float((actual-expected).abs().max()))
        nll_maximum = max(nll_maximum,abs(float(joint.detach())-sum(losses)/32))
    return {"independent_groups":len(starts),"examples_per_group":32,"max_gradient_abs":maximum,
            "max_mean_nll_abs":nll_maximum,"atol":GRAD_ATOL}


def check(run):
    summary,reference = {},{}
    for name in work.DATASETS:
        panel = work.load(name)
        reference[name] = {**panel.edge,"rows":archived_pairs(panel)}
        shapes = {str(w):{} for w in WIDTHS}
        results,gradient = {},{}
        evidence = {}
        for arm in work.ARMS:
            kernel,model,_,_ = panel.setup(arm,False)
            proof,account,nll,widths = forward_gate(panel,arm,kernel,model)
            results[arm] = proof
            gradient[arm] = gradient_gate(panel,arm,model,kernel)
            for w in WIDTHS:
                shapes[str(w)][arm] = account[w]
                evidence[f"{arm}_width_b{w}"] = widths[w]
            for w,values in nll.items():
                evidence[f"{arm}_nll_b{w}"] = values
            for row in reference[name]["rows"]:
                if row["arm"]==arm and row["positions"]!=account[8]["paid"]:
                    raise ValueError("B8 has a different real paid position count")
        np.savez_compressed(run/f"{name}-gate-arrays.npz",**evidence)
        summary[name] = {**panel.edge,"targets":len(panel.anchors["raw"]),"nll":results,
                         "gradient":gradient,"shape":shapes}
    history.save_json(run/"b8-reference.json",reference)
    history.save_json(run/"gate.json",{"panels":summary,"absolute_nll_tolerance":ATOL})
    history.event("batch_cold.gate_pass",panels=summary)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,default=work.RUN)
    args = parser.parse_args()
    history.configure_cpu()
    check(args.run)
