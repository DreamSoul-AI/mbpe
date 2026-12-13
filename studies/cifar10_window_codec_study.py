"""Run the matched 192-byte CIFAR-10 window comparison using actual token tensors."""

import argparse
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn.functional import nll_loss

import cifar10_real_byte_history as history
import cifar10_real_byte_history_context as context
import cifar10_window_codecs as codecs
import cifar10_window_codec_route as routing


BATCH, GRID = history.BATCH, history.GRID
ARMS, SEEDS = codecs.ARMS, history.SEEDS
STEPS = 4000
MODES = ("full","near96","drop_above")
event, read_json, save_json = history.event, history.read_json, history.save_json


def config_for(arm):
    codec = None if arm=="raw" else codecs.fixed_codec(arm)
    geometry = codecs.geometry() if arm=="diff" else None
    return codec,geometry


def panel(role):
    directory = codecs.SOURCE
    name = "dev-schedule.npz" if role=="dev" else role.replace("fit-","train-")+".npz"
    role_name = "dev" if role=="dev" else "fit"
    meta = history.read_pack(history.frozen(directory,name))
    images = np.load(history.frozen(directory,role_name+"-bytes.npy"),mmap_mode="r",allow_pickle=False)
    rows, cuts = (meta[key] for key in ("rows","cuts"))
    labels = images[rows,cuts]
    if role=="dev":
        np.testing.assert_array_equal(labels,meta["labels"])
    return images,rows,cuts,labels


def make_pack(run,role,arm,data,codec,geometry):
    images,rows,cuts,labels = data
    values = codecs.windows(images,rows,cuts)
    streams = codecs.encode(values,cuts,arm,codec,geometry)
    codecs.verify_streams(streams,values,cuts,arm,codec)
    ids,lengths = codecs.pack(streams)
    path = run/f"{role}-{arm}.npz"
    if path.exists():
        raise FileExistsError(path)
    np.savez_compressed(path,ids=ids,lengths=lengths,rows=rows,cuts=cuts,labels=labels)
    account = codecs.position_account(ids,lengths,arm)
    event("window_codec.packed",role=role,arm=arm,padded=account["actual_padded"],samples=len(labels))
    return account,history.digest_file(path)


def prepare(run):
    event("window_codec.prepare_started")
    run.mkdir(parents=True,exist_ok=True)
    if (run/"protocol.json").exists():
        raise FileExistsError(run/"protocol.json")
    roles = ("dev",*(f"fit-{seed}" for seed in SEEDS))
    sources = {role:panel(role) for role in roles}
    accounts,hashes = {},{}
    for arm in ARMS:
        codec,geometry = config_for(arm)
        for role,data in sources.items():
            name = f"{role}-{arm}"
            accounts[name],hashes[name+".npz"] = make_pack(run,role,arm,data,codec,geometry)
    sources = {"real_history_protocol":history.digest_file(codecs.SOURCE/"protocol.json"),
               "fixed_difference_vocab":history.digest_file(codecs.previous.PREDICTOR_RUN/"predictor-bpe.json"),
               "fixed_vq_codebook":history.digest_file(codecs.tail.SOURCE/"codebook.npy"),
               "fixed_residual_vocab":history.digest_file(codecs.tail.SOURCE/"residual-bpe.json")}
    scripts = [Path(__file__),Path(codecs.__file__),Path(routing.__file__)]
    save_json(run/"protocol.json",{"sha256":hashes,"accounts":accounts,"seeds":SEEDS,"updates":STEPS,"batch":BATCH,
              "sources":sources,"input_code":{path.name:history.digest_file(path) for path in scripts}})
    event("window_codec.prepare_complete", roles=len(roles),arms=len(ARMS))


def data_for(run,role,arm,verified=True):
    name = f"{role}-{arm}.npz"
    path = run/name
    if verified and history.digest_file(path)!=read_json(run/"protocol.json")["sha256"][name]:
        raise ValueError(f"Frozen input packet changed: {name}")
    return history.read_pack(path)


def tensor_batch(data, start, count=BATCH):
    sl = slice(start,start+count)
    lengths = torch.from_numpy(data["lengths"][sl])
    ids = torch.from_numpy(data["ids"][sl,:int(lengths.max())].astype(np.int64))
    cuts = torch.from_numpy(data["cuts"][sl].astype(np.int64))
    labels = torch.from_numpy(data["labels"][sl].astype(np.int64))
    return ids,lengths,cuts,labels


def recent(ids,lengths):
    index = lengths[:,None]-codecs.OLD+torch.arange(codecs.OLD)[None,:]
    tail = ids.gather(1,index)
    if (tail>255).any():
        raise ValueError("Recent window must come exclusively from the attended original-byte tail")
    return tail


@torch.no_grad()
def check(run):
    event("window_codec.contract_started")
    images,rows,cuts,_ = panel("dev")
    picked = np.concatenate([np.flatnonzero(cuts%12==offset)[:16] for offset in range(12)])
    original = images[rows[picked]]
    selected_cuts = cuts[picked]
    pos = np.arange(GRID)[None,:]
    outside = (pos<selected_cuts[:,None]-codecs.WINDOW)|(pos>=selected_cuts[:,None])
    altered = original ^ np.where(outside,255,0).astype(np.uint8)
    chosen = history.read_pack(codecs.SOURCE/f"spatial-{SEEDS[0]}.npz")
    summary = {}
    for arm in ARMS:
        codec,geometry = config_for(arm)
        model = routing.new_model(arm,SEEDS[0],codec,geometry).eval()
        data = data_for(run,"dev",arm)
        for name,expected in (("rows",rows),("cuts",cuts)):
            np.testing.assert_array_equal(data[name],expected)
        proof = []
        count = 0
        for start in range(0,len(cuts),BATCH):
            ids,_,cut,_ = tensor_batch(data,start)
            support = model.core.taps[cut].numpy()
            data_rows = data["rows"][start:start+BATCH]
            expected = images[data_rows[:,None],support.clip(0,GRID-1)].astype(np.int64)
            expected[(support<cut.numpy()[:,None]-codecs.WINDOW)|(support>=cut.numpy()[:,None])] = history.MASK
            np.testing.assert_array_equal(model.tap_values(ids,cut).numpy(),expected)
            old = (cut.numpy()-support[:,routing.ABOVE])==186
            count += int(old.sum())
            if start<256:
                proof.append(model(ids,cut).numpy())
        windows = codecs.windows(altered,np.arange(len(altered)),selected_cuts)
        trial = codecs.encode(windows,selected_cuts,arm,codec,geometry)
        for i,j in enumerate(picked):
            np.testing.assert_array_equal(trial[i],data["ids"][j,:data["lengths"][j]])
        if arm=="raw":
            model.core.load_state_dict(torch.load(codecs.SOURCE/f"fit-{SEEDS[0]}/checkpoint-4000.pt",weights_only=True))
            first = []
            for start in range(0,256,BATCH):
                ids,_,cut,labels = tensor_batch(data,start)
                first.append(nll_loss(model(ids,cut),labels,reduction="none").numpy())
            np.testing.assert_allclose(np.concatenate(first),chosen["recent192"][:256],rtol=0,atol=2e-6)
        probs = np.concatenate(proof)
        if not np.isfinite(probs).all() or not np.allclose(np.exp(probs).sum(1),1,rtol=0,atol=1e-6):
            raise ValueError("Nonfinite or unnormalized raw-byte predictions")
        summary[arm] = {"targets":len(cuts),"above_186_exact":count,
                        "outside_window_mutation_matches":len(picked),"probability_checks":len(probs)}
    save_json(run/"contract.json",summary)
    event("window_codec.contract_complete",check=summary)


def fit(run,arm,seed):
    if set(read_json(run/"contract.json"))!=set(ARMS):
        raise ValueError("All encoded input contracts must pass before fitting")
    codec,geometry = config_for(arm)
    model = routing.new_model(arm,seed,codec,geometry)
    output = run/f"{arm}-{seed}"
    output.mkdir()
    torch.save(model.state_dict(),output/"initial.pt")
    optimizer = torch.optim.AdamW(model.parameters(),lr=.001)
    data = data_for(run,f"fit-{seed}",arm)
    positions = 0
    losses = 0.
    started = time.perf_counter()
    event("window_codec.fit_started",arm=arm,seed=seed)
    for step in range(1,STEPS+1):
        ids,_,cuts,labels = tensor_batch(data,(step-1)*BATCH)
        optimizer.zero_grad(set_to_none=True)
        loss = nll_loss(model(ids,cuts),labels)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Training loss stopped at {step}")
        loss.backward()
        optimizer.step()
        positions += ids.numel()
        losses += float(loss.detach())
        if step%500==0:
            event("window_codec.fit_chunk",arm=arm,seed=seed,step=step,positions=positions,
                  seconds=time.perf_counter()-started,nll=losses/500)
            started,positions,losses = time.perf_counter(),0,0.
    torch.save(model.state_dict(),output/"checkpoint.pt")
    event("window_codec.fit_complete",arm=arm,seed=seed)


@torch.no_grad()
def evaluate(data,model,modes=MODES):
    value = {mode:[] for mode in modes}
    actual = {mode:[] for mode in modes}
    for start in range(0,len(data["labels"]),BATCH):
        ids,lengths,cuts,labels = tensor_batch(data,start)
        for mode in modes:
            actual_ids = recent(ids,lengths) if mode=="near96" else ids
            width = codecs.OLD if mode=="near96" else codecs.WINDOW
            logits = model(actual_ids,cuts,width,drop_above=(mode=="drop_above"))
            value[mode].append(nll_loss(logits,labels,reduction="none").numpy())
            actual[mode].append(actual_ids.shape)
    return {**{mode:np.concatenate(arrays) for mode,arrays in value.items()},
            **{"shape_"+mode:np.array(shapes) for mode,shapes in actual.items()}}


def trained(run,arm,seed):
    codec,geometry = config_for(arm)
    model = routing.new_model(arm,seed,codec,geometry).eval()
    model.load_state_dict(torch.load(run/f"{arm}-{seed}/checkpoint.pt",weights_only=True))
    return model


def score(run,arm,seed):
    event("window_codec.score_started",arm=arm,seed=seed)
    data = data_for(run,"dev",arm)
    model = trained(run,arm,seed)
    evaluated = evaluate(data,model)
    np.savez_compressed(run/f"scores-{arm}-{seed}.npz",**evaluated,
                        **{k:data[k] for k in ("rows","cuts","labels")})
    event("window_codec.score_complete",arm=arm,seed=seed)


def subset_delta(left,right,rows,select,classes):
    targets = rows[select]
    counts = np.bincount(targets,minlength=len(classes))
    keep = counts>0
    paired = left[select].astype(np.float64)-right[select]
    delta = np.bincount(targets,weights=paired,minlength=len(classes))[keep]/counts[keep]
    return context.gain(np.zeros((len(delta),1)),delta[:,None],classes[keep])


def summarize(source_data, classes, config):
    raw = source_data["raw"]
    rows = raw["rows"]
    cuts = raw["cuts"]
    taps = next(history.layout()).numpy()
    cross = (cuts-taps[cuts,routing.ABOVE])==186
    scope = {"all":np.ones(len(rows),dtype=bool),"cross":cross,"other":~cross}
    result = {}
    for arm,scores in source_data.items():
        for key in ("rows","cuts","labels"):
            np.testing.assert_array_equal(scores[key],raw[key])
        physical = int(scores["shape_full"].prod(1).sum())
        if config is not None and physical!=config["accounts"][f"dev-{arm}"]["actual_padded"]:
            raise ValueError("Actual inference batches disagree with frozen token accounting")
        arm_report = {"padded":physical,"scopes":{}}
        for name,selected in scope.items():
            full,near = scores["full"],scores["near96"]
            stats = {"targets":int(selected.sum()),"nll":float(full[selected].mean(dtype=np.float64)),
                     "near96_nll":float(near[selected].mean(dtype=np.float64)),
                     "delta_vs_raw":subset_delta(full,raw["full"],rows,selected,classes),
                     "history_gain":subset_delta(near,full,rows,selected,classes),
                     "history_gain_vs_raw":subset_delta(near-full,raw["near96"]-raw["full"],rows,selected,classes)}
            if "drop_above" in scores:
                stats["drop_above_delta"] = subset_delta(scores["drop_above"],full,rows,selected,classes)
            arm_report["scopes"][name] = stats
        arm_report["accepted"] = (physical<int(raw["shape_full"].prod(1).sum()) and
                                  arm_report["scopes"]["cross"]["delta_vs_raw"]["one_sided_upper_95"]<=.01)
        result[arm] = arm_report
    return result


def report(run,seed):
    inputs = {arm:history.read_pack(run/f"scores-{arm}-{seed}.npz") for arm in ARMS}
    identity = read_json(history.frozen(codecs.SOURCE,"dev-identities.json"))
    classes = np.array([item["label"] for item in identity])
    initial = torch.load(run/f"raw-{seed}/initial.pt",weights_only=True)
    for arm in ARMS[1:]:
        weights = torch.load(run/f"{arm}-{seed}/initial.pt",weights_only=True)
        if weights.keys()!=initial.keys() or any(not torch.equal(initial[key],weights[key]) for key in initial):
            raise ValueError(f"Initial trainable weights differ: {arm}")
    result = summarize(inputs,classes,read_json(run/"protocol.json"))
    save_json(run/f"report-{seed}.json",result)
    event("window_codec.reported",seed=seed,cross={arm:r["scopes"]["cross"]["nll"] for arm,r in result.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("prepare","check","fit","score","report"))
    parser.add_argument("--run",type=Path,required=True)
    parser.add_argument("--arm",choices=ARMS,default="raw")
    parser.add_argument("--seed",type=int,choices=SEEDS,default=SEEDS[0])
    args = parser.parse_args()
    history.configure_cpu()
    run = args.run
    if args.action=="prepare":
        prepare(run)
    elif args.action=="check":
        check(run)
    elif args.action=="fit":
        fit(run,args.arm,args.seed)
    elif args.action=="score":
        score(run,args.arm,args.seed)
    else:
        report(run,args.seed)


if __name__=="__main__":
    main()
