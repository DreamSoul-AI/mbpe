"""Evaluate locked developmental images and a matched no-new-rule control."""

import argparse
from hashlib import sha256
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn.functional import nll_loss

import cifar10_window_loss_study as study


rules,window,codecs,history = study.rules,study.window,study.codecs,study.history
SEEDS,ARMS = study.SEEDS,study.ARMS
GROUP,LOWER,BUDGET = 50,384,18*60


def fit_common(run,seed,base,geometry):
    study.event("window_loss.common_started",seed=seed)
    data = rules.fit_data(seed)
    model = study.base_model(geometry,base).train()
    model.load_state_dict(study.weights(seed))
    optimizer = torch.optim.AdamW(model.parameters(),lr=.0003)
    paid = 0
    for step in range(study.CHECKS[-1]):
        ids,_,cuts,labels = window.tensor_batch(data,step*study.BATCH)
        optimizer.zero_grad(set_to_none=True)
        loss = nll_loss(model(ids,cuts),labels)
        if not torch.isfinite(loss):
            raise ValueError("Matched common control produced a nonfinite loss")
        loss.backward()
        optimizer.step()
        paid += ids.numel()
    torch.save(model.state_dict(),run/f"common-adapted-{seed}.pt")
    study.event("window_loss.common_complete",seed=seed,updates=study.CHECKS[-1],positions=paid)
    return model.eval()


def image_order(run,identity):
    allowed = set(study.read_json(run/"roles.json")["evaluation_rows"])
    ordered = []
    for label in range(10):
        group = [i for i in allowed if identity[i]["label"]==label]
        ordered.append(sorted(group,key=lambda i:identity[i]["sha256"]))
    return np.stack(ordered).ravel(order="F")


def make_base(images,owners,base,geometry):
    rows = np.repeat(owners,codecs.GRID-LOWER)
    cuts = np.tile(np.arange(LOWER,codecs.GRID,dtype=np.int64),len(owners))
    source = codecs.windows(images,rows,cuts)
    encoded = codecs.encode(source,cuts,"diff",base,geometry)
    ids,lengths = codecs.pack(encoded)
    return {"rows":rows,"cuts":cuts,"labels":images[rows,cuts],"ids":ids,"lengths":lengths},source


def verify_recut(recut,pair,source,base,geometry):
    corpus = rules.vocabulary(pair,base).words
    ids,lengths = recut["ids"],recut["lengths"]
    transformed = codecs.transform(source[:,:codecs.OLD],recut["cuts"],*geometry)
    older = [tokens[:int(stop)-codecs.OLD] for tokens,stop in zip(ids,lengths,strict=True)]
    np.testing.assert_array_equal(codecs.expand_all(older,corpus,codecs.OLD),transformed)
    right = lengths[:,None]-codecs.OLD+np.arange(codecs.OLD)[None,:]
    np.testing.assert_array_equal(np.take_along_axis(ids,right,axis=1),source[:,codecs.OLD:])


def account(data):
    return {**codecs.position_account(data["ids"],data["lengths"],"diff"),
            "token_matrix_sha256":sha256(memoryview(data["ids"]).cast("B")).hexdigest()}


def run_group(run,owners,images,base,geometry,models,selection):
    prefix,visible = make_base(images,owners,base,geometry)
    data = {"common":prefix}
    for arm in ARMS:
        rule = study.chosen_pair(run,arm)
        data[arm] = rules.actual_append(prefix,rule)
        verify_recut(data[arm],rule,visible,base,geometry)
    tally = {arm:account(value) for arm,value in data.items()}
    saved = {key:prefix[key] for key in ("rows","cuts","labels")}
    flags = study.effect_sets(prefix,images,data["frequency"],data["loss"])
    saved.update({f"subset-{key}":mask for key,mask in flags.items()})
    for (arm,seed,step),model in models.items():
        name = f"{arm}-{seed}-{step}"
        if arm=="loss" and selection["same_rule"]:
            saved[name] = saved[f"frequency-{seed}-{step}"]
            continue
        started = time.perf_counter()
        nll,shape = study.odds(data[arm],model)
        if int(shape.prod(1).sum())!=tally[arm]["actual_padded"]:
            raise ValueError("Dense batches differ from the recorded paid positions")
        saved[name] = nll
        study.event("window_loss.dense_inference",arm=arm,seed=seed,step=step,
                    seconds=time.perf_counter()-started,targets=len(nll))
    return saved,tally


def reports(run,end,identity):
    groups = [history.read_pack(path) for path in sorted(run.glob("dense-group-*.npz"))]
    row = np.concatenate([x["rows"] for x in groups])
    cuts = np.concatenate([x["cuts"] for x in groups])
    if len(np.unique(row))!=end:
        raise ValueError("Dense summary omitted or repeated an original image")
    flags = {key:np.concatenate([x[f"subset-{key}"] for x in groups])
             for key in ("all","cross","strong","changed_union","changed_strong","unchanged")}
    classes = np.array([i["label"] for i in identity])
    merged = {}
    for arm in ("common",*ARMS):
        for step in (0,study.CHECKS[-1]):
            for seed in SEEDS:
                merged[arm,seed,step] = np.concatenate([x[f"{arm}-{seed}-{step}"] for x in groups])
    output = {}
    for step in (0,study.CHECKS[-1]):
        per_seed = {seed: {key:study.comparison(merged["loss",seed,step],merged["frequency",seed,step],
                                               row,mask,classes) for key,mask in flags.items()} for seed in SEEDS}
        average = {arm:np.mean([merged[arm,seed,step].astype(np.float64) for seed in SEEDS],axis=0)
                   for arm in ("common",*ARMS)}
        average_delta = {key:study.comparison(average["loss"],average["frequency"],row,mask,classes)
                         for key,mask in flags.items()}
        common_delta = {arm:{key:study.comparison(average[arm],average["common"],row,mask,classes)
                             for key,mask in flags.items()} for arm in ARMS}
        output[step] = {"seeds":per_seed,"mean":average_delta,"versus_common_same_step":common_delta}
    manifests = [study.read_json(path) for path in sorted(run.glob("dense-account-*.json"))]
    accounts = {arm:sum(x["arms"][arm]["actual_padded"] for x in manifests) for arm in ("common",*ARMS)}
    study.save_json(run/f"dense-report-{end:03}.json",{"images":end,"targets":len(cuts),"compare":output,
                                                     "actual_padded":accounts})


def dense(run):
    selection = study.read_json(run/"selection.json")
    identity = study.read_json(history.frozen(codecs.SOURCE,"dev-identities.json"))
    order = image_order(run,identity)
    np.save(run/"dense-evaluation-order.npy",order)
    images = rules.dev_images()
    base,geometry = codecs.fixed_codec("diff"),codecs.geometry()
    models = {}
    for seed in SEEDS:
        original = study.base_model(geometry,base)
        original.load_state_dict(study.weights(seed))
        models["common",seed,0] = original
        models["common",seed,study.CHECKS[-1]] = fit_common(run,seed,base,geometry)
    for arm in ARMS:
        for seed in SEEDS:
            for step in (0,study.CHECKS[-1]):
                models[arm,seed,step] = study.make_matched(run,arm,seed,step,base,geometry)
    study.event("window_loss.dense_started",budget=BUDGET,eligible=len(order),
                order_sha256=history.digest_file(run/"dense-evaluation-order.npy"))
    limit = time.perf_counter()+BUDGET
    previous, endpoint = 0.,0
    for first in range(0,len(order),GROUP):
        if first and time.perf_counter()+1.08*previous>limit:
            break
        begun = time.perf_counter()
        owners = order[first:first+GROUP]
        if [sum(identity[i]["label"]==c for i in owners) for c in range(10)]!=[GROUP//10]*10:
            raise ValueError("Dense role is not balanced by class")
        study.event("window_loss.dense_group_started",begin=first,images=len(owners))
        data,ledger = run_group(run,owners,images,base,geometry,models,selection)
        endpoint = first+len(owners)
        path = run/f"dense-group-{endpoint:03}.npz"
        np.savez_compressed(path,**data)
        study.save_json(run/f"dense-account-{endpoint:03}.json",{"score_sha256":history.digest_file(path),"arms":ledger})
        reports(run,endpoint,identity)
        previous = time.perf_counter()-begun
        study.event("window_loss.dense_group_complete",images=endpoint,seconds=previous)
    study.event("window_loss.dense_complete",images=endpoint)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,required=True)
    args = parser.parse_args()
    history.configure_cpu()
    dense(args.run)
