"""Measure original-byte NLL and ablate the added observed history."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import nll_loss

import fixed_position_long_model as model
import fixed_position_long_input as packet
import fixed_window_wall_score as previous


data = packet.data
ABLATED = (
    ("new-upper-masked","long","new-upper"),
    ("extension-removed","short",None),
    ("immediate-above-masked","long","immediate-above"),
)
PAIRS = {
    "long-short": ("short","long"),
    "long-raw": ("raw","long"),
    "short-raw": ("raw","short"),
    "added-upper-occlusion": ("long","new-upper-masked"),
    "entire-extension-occlusion": ("long","extension-removed"),
    "immediate-above-occlusion": ("long","immediate-above-masked"),
}


@torch.no_grad()
def scores(head, panel, arm, mask):
    batches = []
    paid = 0
    for i in range(0,len(panel["rows"]),packet.BATCH):
        ids,cuts,taps,labels,count = model.tensors(panel,arm,i,i+packet.BATCH,ablation=mask)
        output = head(ids,cuts,taps)
        value = nll_loss(output,labels,reduction="none")
        if not torch.isfinite(value).all():
            raise ValueError("Nonfinite probability of the same original target")
        batches.append(value.numpy())
        paid += count
    return np.concatenate(batches),paid


def cases(run):
    source,gate = model.lookup(run)
    for name in data.DATASETS:
        panel = model.read_panel(run,name,"dev")
        for seed in data.SEEDS:
            for arm in packet.ARMS:
                path = run/f"{name}-{seed}-{arm}"
                fit = data.files.read(path/"fit.json")
                if fit["gate_sha256"] != data.digest(run/"gate.json"):
                    raise ValueError("A fit used a different position gate")
                checkpoint = data.check_path(path/"trained.pt",fit["checkpoint_sha256"])
                head = model.new_model(source,name,seed,arm).eval()
                head.load_state_dict(torch.load(checkpoint,weights_only=True))
                result,counts = {},{}
                variants = ((arm,arm,None),*ABLATED) if arm=="long" else ((arm,arm,None),)
                for label,payload,mask in variants:
                    value,places = scores(head,panel,payload,mask)
                    result[label],counts[label] = value,places
                expected = gate["cases"][f"{name}-dev"]["costs"][arm]["physical"]
                if set(counts.values())!={expected}:
                    raise ValueError("The same-position ablation changed the actual tensor shape")
                data.write_arrays(path/"scores.npz",**{key:panel[key] for key in data.KEYS},**result)
                data.files.save(path/"score.json",dict(checkpoint_sha256=fit["checkpoint_sha256"],positions=counts,
                                targets=len(panel["rows"]),scores_sha256=data.digest(path/"scores.npz"),at_utc=data.files.utc()))
                print(path.name,"scored",len(result),"conditions",flush=True)


def get_scores(run, name, panel, seed):
    out = {}
    for arm in packet.ARMS:
        path = run/f"{name}-{seed}-{arm}"
        proof = data.files.read(path/"score.json")
        scored = data.check_path(path/"scores.npz",proof["scores_sha256"])
        with np.load(scored,allow_pickle=False) as archive:
            for key in data.KEYS:
                np.testing.assert_array_equal(archive[key],panel[key])
            for key in archive.files:
                if key not in data.KEYS:
                    out[key] = archive[key]
    return out


def summarize_pairs(values, scopes, rows, groups, seed):
    out = {}
    for key,(a,b) in PAIRS.items():
        out[key] = {}
        for i,(label,keep) in enumerate(scopes.items()):
            result = previous.stats(values[a][keep],values[b][keep],rows[keep],groups,seed+i)
            result["reference_nll"] = result.pop("raw")
            result["variant_nll"] = result.pop("native")
            out[key][label] = result
    return out


def report(run):
    source,gate = model.lookup(run)
    out = {}
    for name in data.DATASETS:
        panel = model.read_panel(run,name,"dev")
        identities = data.files.read(source/name/"identities.json")["dev"]
        groups = np.array([identity.get("label",0) for identity in identities],dtype=np.int64)
        scopes = dict(all=np.ones(len(panel["rows"]),dtype=bool),
                      new_upper=panel["new"][:,packet.VERTICAL].any(axis=1),
                      cross=panel["cross"],strong=panel["strong"])
        values = {seed:get_scores(run,name,panel,seed) for seed in data.SEEDS}
        merged = {key:np.stack([variant[key] for variant in values.values()]).mean(axis=0,dtype=np.float64)
                  for key in values[data.SEEDS[0]]}
        paired = {str(seed):summarize_pairs(scored,scopes,panel["rows"],groups,seed) for seed,scored in values.items()}
        means = summarize_pairs(merged,scopes,panel["rows"],groups,781449)
        admitted = all(result["long-short"]["all"]["delta"]<0 for result in paired.values())
        admitted &= means["long-short"]["all"]["paired_image_ci95"][1]<0
        out[name] = dict(seed_mean=means,by_seed=paired,primary_more_history=admitted,
                         input_account=gate["cases"][f"{name}-dev"])
    data.files.save(run/"report.json",out)
    print({name:value["primary_more_history"] for name,value in out.items()},flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("score","report"))
    parser.add_argument("--run",type=Path,default=packet.RUN)
    args = parser.parse_args()
    packet.HISTORY.configure_cpu()
    torch.use_deterministic_algorithms(True)
    if args.phase=="score":
        cases(args.run)
    else:
        report(args.run)
