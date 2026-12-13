"""Re-use trained weights on the other already registered cuts of the same images."""

import argparse
from pathlib import Path

import numpy as np
import psutil
import torch

import fixed_position_long_input as packet
import fixed_position_long_model as model
import fixed_position_long_score as scoring


data = packet.data
EXPECTED = {"cifar":126000,"mnist":101376}


def full_dev(name,source):
    if name=="cifar":
        parent = data.RGB_ROOT
        receipts = data.files.read(parent/"dense-account-050.json")
        archive = data.check_path(parent/"dense-group-050.npz",receipts["score_sha256"])
        base = data.fields(archive,data.KEYS)
        items = data.files.read(source/name/"identities.json")["dev"]
        rows = [owner["cache_row"] for owner in items]
        if sorted(receipts["owners"])!=rows or not np.array_equal(np.unique(base["rows"]),rows):
            raise ValueError("The only admitted RGB dense panel is the same registered 50-image roster")
        base["rows"] = np.searchsorted(rows,base["rows"])
        return base
    old = data.files.read(data.mnist.RUN/"protocol.json")["files"]
    meta = data.fields(data.check_path(data.mnist.RUN/"4-dev-raw.npz",old["4-dev-raw.npz"]),data.KEYS)
    meta.update(data.fields(data.check_path(data.mnist.RUN/"dev-flags-4.npz",old["dev-flags-4.npz"]),("cross","strong")))
    return meta


def remaining(name,source,images,main):
    base = full_dev(name,source)
    width = images.shape[1]
    targets = base["rows"]*width+base["cuts"]
    primary = main["rows"]*width+main["cuts"]
    if len(np.unique(targets))!=len(targets) or np.any(~np.isin(primary,targets)):
        raise ValueError("Dense and primary target identities do not match")
    rest = ~np.isin(targets,primary)
    selected = {key:values[rest] for key,values in base.items()}
    if name=="cifar":
        selected["cross"],selected["strong"] = data.rgb_rules.edge_flags(images,selected["rows"],selected["cuts"])
    data.check_metadata(selected,images,EXPECTED[name],unique=True)
    if len(np.unique(selected["rows"]))!=len(images):
        raise ValueError("Dense validation lost a registered source image")
    return selected


def materialize(ctx,images,meta,path):
    n = len(meta["rows"])
    extension = np.empty(n,dtype=np.int64)
    new = np.empty((n,len(packet.VERTICAL)),dtype=bool)
    trace = {}
    for arm in packet.ARMS:
        trace[f"{arm}-ids"] = np.empty((n,packet.WINDOW),dtype=np.uint16)
        trace[f"{arm}-taps"] = np.empty_like(new,dtype=np.uint16)
        trace[f"{arm}-length"] = np.empty(n,dtype=np.int64)
    widths = ctx.widths()
    for begin in range(0,n,packet.CHUNK):
        sl = slice(begin,begin+packet.CHUNK)
        rows,cuts = (meta[key][sl] for key in ("rows","cuts"))
        packs,ext,native = packet.pack_block(ctx,images,rows,cuts)
        taps,lengths,added = packet.verify_packet(ctx,images,rows,cuts,packs,ext,native,widths)
        packet.prove_hidden(ctx,images,rows,cuts,packs,ext)
        extension[sl],new[sl] = ext,added
        for arm in packet.ARMS:
            trace[f"{arm}-ids"][sl] = packs[arm]
            trace[f"{arm}-taps"][sl] = taps[arm]
            trace[f"{arm}-length"][sl] = lengths[arm]
    with path.open("xb") as file:
        np.savez_compressed(file,**meta,**trace,extension=extension,new=new)
    return dict(targets=n,images=int(len(np.unique(meta["rows"]))), new_upper=int(new[:,packet.VERTICAL].any(axis=1).sum()),
                cross=int(meta["cross"].sum()),strong=int(meta["strong"].sum()),paid=packet.PAID*n,
                natural={arm:int(trace[f"{arm}-length"].reshape(-1,packet.BATCH).max(1).sum()*packet.BATCH)
                         +(packet.PAID-packet.WINDOW)*n for arm in packet.ARMS},
                mean_added=float(extension.mean()),total_added=int(extension.sum()),sha256=data.digest(path))


def prepare(run):
    output = run/"dense-remainder"
    output.mkdir()
    start = data.files.utc()
    source, gate = model.lookup(run)
    protocol = data.files.read(source/"protocol.json")
    outcomes = {}
    for name in data.DATASETS:
        images,_ = packet.frozen_inputs(name,"dev",source,protocol)
        main = model.read_panel(run,name,"dev")
        meta = remaining(name,source,images,main)
        outcomes[name] = materialize(packet.context(name),images,meta,output/f"{name}.npz")
        print(name,outcomes[name],flush=True)
    data.files.save(output/"frozen.json",dict(start_utc=start,end_utc=data.files.utc(),results=outcomes,
                    primary_gate_sha256=data.digest(run/"gate.json")))


def score_dataset(run,name,source,location,receipt):
    entry = receipt["results"][name]
    archive = data.check_path(location/f"{name}.npz",entry["sha256"])
    with np.load(archive,allow_pickle=False) as bundle:
        panel = {key:bundle[key] for key in bundle.files}
    raw_labels = data.files.read(source/name/"identities.json")["dev"]
    clazz = np.array([item.get("label",0) for item in raw_labels])
    scopes = dict(all=np.ones(len(panel["rows"]),dtype=bool),new_upper=panel["new"][:,packet.VERTICAL].any(axis=1),
                  cross=panel["cross"],strong=panel["strong"])
    scores, seeds = {},{}
    for seed in data.SEEDS:
        out = {}
        for arm in packet.ARMS:
            original = run/f"{name}-{seed}-{arm}"
            fit = data.files.read(original/"fit.json")
            if fit["gate_sha256"]!=receipt["primary_gate_sha256"]:
                raise ValueError("The dense panel must use only the primary frozen training fits")
            state = data.check_path(original/"trained.pt",fit["checkpoint_sha256"])
            head = model.new_model(source,name,seed,arm).eval()
            head.load_state_dict(torch.load(state,weights_only=True))
            variants = ((arm,arm,None),*scoring.ABLATED) if arm=="long" else ((arm,arm,None),)
            for label,payload,mask in variants:
                values,paid = scoring.scores(head,panel,payload,mask)
                if paid!=entry["paid"]:
                    raise ValueError("Dense score changed the actual fixed-width tensor")
                out[label] = values
                print(name,seed,label,len(values),flush=True)
        data.write_arrays(location/f"{name}-{seed}-scores.npz",**{key:panel[key] for key in data.KEYS},**out)
        scores[seed] = out
        seeds[str(seed)] = scoring.summarize_pairs(out,scopes,panel["rows"],clazz,seed)
    mixed = {key:np.stack([values[key] for values in scores.values()]).mean(axis=0,dtype=np.float64)
             for key in scores[data.SEEDS[0]]}
    return dict(seed_mean=scoring.summarize_pairs(mixed,scopes,panel["rows"],clazz,781453),by_seed=seeds)


def evaluate(run):
    out = run/"dense-remainder"
    receipt = data.files.read(out/"frozen.json")
    data.check_path(run/"gate.json",receipt["primary_gate_sha256"])
    source,_ = model.lookup(run)
    started = data.files.utc()
    value = {name:score_dataset(run,name,source,out,receipt) for name in data.DATASETS}
    data.files.save(out/"report.json",dict(start_utc=started,end_utc=data.files.utc(),results=value))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("prepare","score"))
    parser.add_argument("--run",type=Path,default=packet.RUN)
    args = parser.parse_args()
    packet.HISTORY.configure_cpu()
    torch.use_deterministic_algorithms(True)
    if psutil.virtual_memory().available < 4*1024**3:
        raise RuntimeError("Dense scoring needs 4 GiB of free memory")
    if args.phase=="prepare":
        prepare(args.run)
    else:
        evaluate(args.run)
