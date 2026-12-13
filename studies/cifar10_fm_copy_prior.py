"""Separate copying from conditional byte prediction on frozen dev noise."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import psutil
import torch

import cifar10_bpe_discrete_fm as pilot
from cifar10_discrete_fm_budget import overlay
import cifar10_generation_controls as roles
from cifar10_fm_block_restore import corrupt
from cifar10_fm_cost_ledger import FROZEN, read, sha


PREVIOUS = Path("tmp/2026-12-04-cifar-block-restore/verified")
ARCHIVE = Path("tmp/2026-12-02-cifar-fm-escape-cuda/verified")
SIZE = 3072
T = .5
BOOT = 291203406
METHODS = ("static","copy_prior","neighbor_prior","initial","trained","trained_other_neighbors")


def split_nll(logits, truth, observed):
    """Calculate the identity likelihood and conditional likelihood on 255 alternatives."""
    logits = np.asarray(logits,dtype=np.float64)
    slots = np.arange(len(truth))
    seen = logits[slots,observed].copy()
    selected = logits[slots,truth].copy()
    equal = truth==observed
    logits = logits.copy()
    logits[slots,observed] = -np.inf
    shift = logits.max(axis=1)
    other = shift+np.log(np.exp(logits-shift[:,None]).sum(axis=1))
    total = np.logaddexp(seen,other)
    binary = total-np.where(equal,seen,other)
    conditional = other[~equal]-selected[~equal]
    full = total-selected
    np.testing.assert_allclose(full.sum(),binary.sum()+conditional.sum(),rtol=1e-12,atol=1e-9)
    return np.array([full.sum(),binary.sum(),conditional.sum(),np.where(equal,0,full).sum()])


def priors(fit):
    counts = np.full((3,256),.5)
    joint = np.full((3,256,256),.5/256)
    pixels = fit.reshape(-1,3)
    for ch in range(3):
        np.add.at(counts[ch],pixels[:,ch],1)
        np.add.at(joint[ch],(pixels[:,ch],pixels[:,(ch+1)%3]),1)
    pi = counts/counts.sum(axis=1,keepdims=True)
    joint /= joint.sum(axis=(1,2),keepdims=True)
    np.testing.assert_allclose(joint.sum(axis=-1),pi,rtol=0,atol=1e-14)
    return pi,joint


def baselines(observed, pi, joint, joint_keep):
    channel = np.tile(np.arange(3),SIZE//3)
    centers = np.arange(SIZE)
    static = pi[channel]
    uniform = 1/256
    copy = static*((1-T)*uniform)
    copy[centers,observed] += T*static[centers,observed]
    side = np.roll(observed.reshape(-1,3),-1,axis=1).ravel()
    local = joint[channel,:,side]
    one = T-joint_keep
    neither = 1-2*T+joint_keep
    neighbor = neither*uniform**2*static + one*uniform*local
    neighbor[centers,observed] += (one*uniform*static[centers,observed]+
                                  joint_keep*local[centers,observed])
    return [np.log(p) for p in (static,copy,neighbor)]


def logits(model, states):
    x = torch.as_tensor(states,dtype=torch.long)
    t = torch.full((len(states),),T)
    return model(x,t,torch.ones_like(x,dtype=torch.bool)).transpose(1,2).numpy()


def other_neighbors(model, center, donor):
    result = np.empty((*center.shape,256),dtype=np.float32)
    for index in range(5):
        mixed = donor.copy()
        mixed[:,index::5] = center[:,index::5]
        result[:,index::5] = logits(model,mixed)[:,index::5]
    return result


def summarize(values, nequal):
    selected = values.sum(axis=1)
    neq = nequal.sum(axis=0)
    weights = np.stack([np.full_like(neq,16*SIZE)]*2+[neq]*2,axis=-1)
    per_graph = selected/weights[None]
    micro = (selected.sum(axis=1)/weights.sum(axis=0)).tolist()
    boot = (np.random.Generator(np.random.PCG64(BOOT)).integers(0,2,size=(4000,10,2))+
            2*np.arange(10)[None,:,None]).reshape(4000,20)
    contrasts = ((1,0),(2,1),(4,3),(4,1),(4,2),(5,4))
    comparisons = {}
    for left,right in contrasts:
        diff = per_graph[left]-per_graph[right]
        interval = np.quantile(diff[boot].mean(axis=1),[.025,.975],axis=0).T
        comparisons[f"{METHODS[left]}_minus_{METHODS[right]}"] = {
            "mean":diff.mean(axis=0).tolist(),"ci95":interval.tolist()}
    surpass = comparisons["trained_minus_copy_prior"]["ci95"][2][1]<-.01
    disruption = comparisons["trained_other_neighbors_minus_trained"]["ci95"][2][0]>.01
    return {"by_image":per_graph.tolist(),"micro":micro,"comparisons":comparisons,
            "better_than_static_copy_nonmatch":surpass,"uses_neighbor_nonmatch":disruption,
            "spatial_learning_supported":surpass and disruption}


@torch.inference_mode()
def run(out):
    previous = read(PREVIOUS/"protocol.json")
    fit,dev,identity = roles.image_roles(load_diagnostic=True)
    frozen = read(FROZEN)
    assert all(identity[k]==frozen["roles"][k] for k in ("fit","seen_diagnostic"))
    assert identity["seen_diagnostic"]==previous["identities"]["dev"]
    assert set(identity["fit"])==set(previous["identities"]["train"]+previous["identities"]["donor"])
    templates = [np.asarray(rows) for rows in previous["template_widths"]]
    assert len(templates)==20 and all(w.sum()==SIZE and (w>0).all() for w in templates)
    old_report = read(PREVIOUS/"report.json")
    assert sha(PREVIOUS/"corruption.npz")==old_report["corruption_sha256"]
    assert sha(PREVIOUS/"protocol.json")==old_report["protocol_sha256"]
    with np.load(PREVIOUS/"corruption.npz",allow_pickle=False) as stored:
        keep_archive = np.unpackbits(stored["eval_keep"][0,1],axis=-1)
        hit_archive = stored["eval_collision"][0,160:320].reshape(16,20)
    p = ARCHIVE/"raw.pt"
    prior_report = read(ARCHIVE/"report.json")
    trained_row = prior_report["train"]["raw"]
    assert sha(p)==trained_row["model_sha256"] and trained_row["updates"]==212
    archived = read(ARCHIVE/"protocol.json")
    assert archived["fit"]==identity["fit"] and archived["model_classes"]==256 and not archived["reference_loaded"]
    torch.manual_seed(archived["train_seed"])
    initial = pilot.Endpoint(256).eval()
    assert overlay(initial)==trained_row["initial"]
    model = pilot.Endpoint(256).eval()
    model.load_state_dict(torch.load(p,map_location="cpu",weights_only=True),strict=True)
    pi,joint = priors(fit)
    joint_keep = T*T+T*(1-T)*np.mean([np.sum(w*(w-1)) for w in templates])/(SIZE*(SIZE-1))
    write = roles.source.write_result
    write(out/"protocol.json",{"time":T,"methods":METHODS,"boot_seed":BOOT,"fit":identity["fit"],
          "dev":identity["seen_diagnostic"],"donors":"fit[(17*dev_index+repeat)%80]; separate fixed PCG64 noise",
          "protocol_parent_sha256":sha(PREVIOUS/"protocol.json"),"checkpoint_sha256":sha(p),"checkpoint_updates":212,
          "metrics":["full_nll_sum","equality_binary_nll_sum","nonmatch_conditional_nll_sum","nonmatch_full_nll_sum"],
          "joint_keep":float(joint_keep),"repeats":16,"target_or_branch_marker_model_input":False,
          "reference_loaded":False,"training_updated":False,"device":"cpu","torch_version":torch.__version__,
          "implementation_sha256":sha(Path(__file__)),"endpoint_sha256":sha(Path(pilot.__file__))})
    values = np.empty((len(METHODS),16,20,4))
    nequal = np.empty((16,20),dtype=np.int16)
    equality = np.empty_like(nequal)
    kept = np.empty_like(nequal)
    collision = np.empty_like(nequal)
    saved = {}
    started = perf_counter()
    for repeat in range(16):
        for begin in range(0,20,2):
            index = 160+repeat*10+begin//2
            pair = previous["eval_pairs"][index]
            assert pair==[begin,begin+1] and previous["eval_time"][index]==T
            target = dev[pair]
            corruption,keep,_,hits = corrupt(target,templates,T,previous["eval_seed"][index])
            original = corruption[0]
            selection = slice(begin,begin+2)
            np.testing.assert_array_equal(keep[0],keep_archive[repeat,selection])
            np.testing.assert_array_equal(hits[0],hit_archive[repeat,selection])
            donor_indices = [(17*i+repeat)%80 for i in pair]
            donor,_,_,_ = corrupt(fit[donor_indices],templates,T,291203500+index)
            neural = [logits(initial,original),logits(model,original),other_neighbors(model,original,donor[0])]
            for slot,i in enumerate(pair):
                truth,obs = target[slot],original[slot]
                baselines_at_byte = baselines(obs,pi,joint,joint_keep)
                rows = baselines_at_byte+[layer[slot] for layer in neural]
                values[:,repeat,i] = np.stack([split_nll(row,truth,obs) for row in rows])
                nequal[repeat,i] = np.count_nonzero(truth!=obs)
                equality[repeat,i] = SIZE-nequal[repeat,i]
                kept[repeat,i] = keep[0,slot].sum()
                collision[repeat,i] = hits[0,slot]
                assert equality[repeat,i]==kept[repeat,i]+collision[repeat,i]
                if repeat==0 and i==0:
                    saved = {"spot_logits":np.stack(rows),"spot_truth":truth,"spot_observed":obs,
                             "spot_donor_observed":donor[0,slot]}
    np.savez_compressed(out/"readout.npz",sums=values,nequal=nequal,equality=equality,kept=kept,
                        collisions=collision,pi=pi,joint=joint,**saved)
    result = summarize(values,nequal)
    write(out/"report.json",{**result,"protocol_sha256":sha(out/"protocol.json"),
                            "readout_sha256":sha(out/"readout.npz"),"measured_s":perf_counter()-started,
                            "total_bytes":int(kept.size*SIZE),"actual_kept":int(kept.sum()),
                            "equal_to_observed":int(equality.sum()),"accidental_equal":int(collision.sum())})
    print({"spatial":result["spatial_learning_supported"],"micro":result["micro"],
           "critical":{k:v for k,v in result["comparisons"].items() if k in (
               "trained_minus_copy_prior","trained_other_neighbors_minus_trained")}},flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--cpu",type=int,required=True)
    args = parser.parse_args()
    psutil.Process().cpu_affinity([args.cpu])
    roles.source.history.configure_cpu()
    run(args.out)
