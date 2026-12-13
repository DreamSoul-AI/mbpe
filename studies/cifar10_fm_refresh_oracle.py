"""Diagnose how terminal refresh breaks canonical BPE with frozen endpoint scores."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import psutil
import torch

from cifar10_fm_canonical_endpoint import canonical, diagnose, merge_ranks
from cifar10_fm_cost_ledger import read, sha
from cifar10_fm_endpoint24 import load_fixed, save_json, save_object
from cifar10_fm_endpoint_conditional import FIT80, TARGET, pilot, prepare, suffix, table

ANCHOR = Path("tmp/2026-12-04-cifar-canonical-endpoint/run")
PARENT_WEIGHTS = Path("tmp/2026-12-04-cifar-endpoint24/run/manifest.json")
TIMES = (("terminal",15/16),("earlier",.75))
ARMS = ("full","oracle","same_count")
MODES = ("free","exact")
MASK_SEED = 291203419
BOOT = 291203420


def masks_from_noise(clean, seed, time, classes):
    target=torch.as_tensor(clean.copy(),dtype=torch.long)[None,:]
    rng=torch.Generator(device="cpu").manual_seed(seed)
    noise=torch.randint(classes,target.shape,generator=rng)
    attempted=torch.rand(target.shape,generator=rng)>=time
    new=torch.where(attempted,noise,target)
    direct=pilot.transition(target,torch.full((1,),time),classes,torch.Generator(device="cpu").manual_seed(seed))
    torch.testing.assert_close(new,direct,rtol=0,atol=0)
    collision=attempted & (noise==target)
    changed=attempted & (noise!=target)
    torch.testing.assert_close(changed,new!=target,rtol=0,atol=0)
    return tuple(value[0].numpy() for value in (new,attempted,collision,changed))


def same_count_mask(n, m, index, draw):
    rng=np.random.default_rng(np.random.SeedSequence([MASK_SEED,index,draw]))
    result=np.zeros(n,dtype=bool)
    result[rng.permutation(n)[:m]]=True
    return result


def all_probable(logits, uniforms):
    result=np.empty(len(logits),dtype=np.int64)
    for i,row in enumerate(logits):
        scores=row.astype(np.float64)
        cdf=np.exp(scores-scores.max()).cumsum()
        result[i]=np.searchsorted(cdf,uniforms[i]*cdf[-1],side="right")
    return result


def exact_masked(state, selected, lp, group, word_width, lens, uniforms):
    """Condition only the selected categorical slots on the remaining pixel byte budget."""
    m=int(selected.sum())
    budget=TARGET-int(word_width[state[~selected]].sum())
    if not m:
        if budget:
            raise ValueError("Fixed slots don't reach 3072 bytes")
        return state.copy(),0.
    extra=budget-m
    post=suffix(group[selected],lens-1,extra)
    logz=float(post[0,extra])
    outcome=state.copy()
    for i,slot in enumerate(np.flatnonzero(selected)):
        rest=extra-(word_width-1)
        after=np.where(rest>=0,post[i+1,rest.clip(min=0)],-np.inf)
        score=lp[slot]+after
        cdf=np.exp(score-score.max()).cumsum()
        token=np.searchsorted(cdf,uniforms[slot]*cdf[-1],side="right")
        outcome[slot]=token
        extra-=int(word_width[token]-1)
    assert extra==0 and word_width[outcome].sum()==TARGET
    return outcome,logz


def assess(result,clean,attempted,collision,changed,loaded,ranks,widths):
    row=diagnose(result,loaded,ranks,widths)
    raw_valid=(row["byte_count"]==TARGET)
    if raw_valid:
        rgb=pilot.pixels(pilot.pixel_rows(loaded[1],result))
        scanned=pilot.baseline.roles.vq.scan(rgb.transpose(2,0,1)[None])[0]
        assert hashlib.sha256(scanned.tobytes()).hexdigest()==row["decoded_sha256"]
    correct=result==clean
    return {**row,"rgb_valid":raw_valid,
            "unattempted_count":int((~attempted).sum()),"unattempted_changed":int(((~attempted)&~correct).sum()),
            "random_collision_count":int(collision.sum()),"random_collision_changed":int((collision&~correct).sum()),
            "actually_changed_count":int(changed.sum()),"actually_changed_restored":int((changed&correct).sum())}


def joint_fixture(loaded):
    """Two valid Rust paths with noncanonical same-budget product mixture."""
    words=loaded[1]
    left=bytes.fromhex("2021")
    right=b'"'
    def is_canonical(pair):
        return [words[i] for i in canonical(b"".join(pair),loaded)]==list(pair)
    assert not is_canonical((left,right))
    other_right=next(bytes([b]) for b in range(256) if bytes([b])!=right and is_canonical((left,bytes([b]))))
    other_left=next(w for w in words if len(w)==2 and w!=left and is_canonical((w,right)))
    joint=((left,other_right),(other_left,right))
    outcomes=[{"words":[w1.hex(),w2.hex()],"bytes":3,"canonical":is_canonical((w1,w2))}
              for w1 in (left,other_left) for w2 in (other_right,right)]
    return {"joint":[[w.hex() for w in pair] for pair in joint],"joint_canonical_probability":1.,
            "product_canonical_probability":sum(x["canonical"] for x in outcomes)/4,
            "product_outcomes":outcomes,"word_count":2,"byte_count":3}


def freeze(out):
    pm=read(ANCHOR/"manifest.json")
    prior=read(ANCHOR/"report.json")
    assert not pm["formal_manifest_loaded"] and not pm["reference_loaded"]
    assert sha(ANCHOR/"manifest.json")==prior["manifest_sha256"] and pm["time"]==15/16
    rows={}
    by_index={r["identity"]["index"]:r["packet_sha256"] for r in prior["cases"]}
    for key,item in pm["rows"].items():
        path=ANCHOR/"packets"/f"{key}.npz"
        assert sha(path)==by_index[item["index"]] and len(item["paired_draws"])==4
        rows[key]={**item,"packet_sha256":sha(path)}
    save_json(out/"manifest.json",{"rows":rows,"times":dict(TIMES),"arms":ARMS,"modes":MODES,
              "source_manifest_sha256":sha(ANCHOR/"manifest.json"),"source_report_sha256":sha(ANCHOR/"report.json"),
              "checkpoint":pm["checkpoint"],"checkpoint_seed":pm["checkpoint_seed"],
              "vocabulary_sha256":pm["vocabulary_sha256"],"mask_seed":MASK_SEED,"reference_loaded":False,
              "source_sha256":sha(Path(__file__))})
    print("frozen",len(rows),sha(out/"manifest.json"),flush=True)


def operate(state,attempted,collision,changed,clean,logits,item,loaded,ranks,widths):
    lp,group,lens,_=prepare(logits,widths,len(state))
    saved={"state":state,"attempted":attempted,"collision":collision,"actually_changed":changed}
    for arm in ARMS:
        for mode in MODES:
            saved[f"{mode}_{arm}"]=[]
        saved[f"mask_{arm}"]=[]
    metrics={mode:{arm:[] for arm in ARMS} for mode in MODES}
    for draw,seed in enumerate(item["paired_draws"]):
        uniforms=np.random.default_rng(seed).random(len(state))
        proposed=all_probable(logits,uniforms)
        masks=(np.ones(len(state),dtype=bool),changed,same_count_mask(len(state),int(changed.sum()),item["index"],draw))
        for arm,mask in zip(ARMS,masks,strict=True):
            saved[f"mask_{arm}"].append(mask)
            result=np.where(mask,proposed,state)
            metrics["free"][arm].append(assess(result,clean,attempted,collision,changed,loaded,ranks,widths))
            saved[f"free_{arm}"].append(result)
            try:
                exact,logz=exact_masked(state,mask,lp,group,widths,lens,uniforms)
            except ValueError as why:
                metrics["exact"][arm].append({"failure":str(why),"rgb_valid":False})
                saved[f"exact_{arm}"].append(np.full_like(state,-1))
                continue
            assessed=assess(exact,clean,attempted,collision,changed,loaded,ranks,widths)
            assert assessed["rgb_valid"]
            metrics["exact"][arm].append({**assessed,"restricted_log_length_event":logz})
            saved[f"exact_{arm}"].append(exact)
    return metrics,{k:np.asarray(v) for k,v in saved.items()}


def summarize(rows):
    idx=np.random.default_rng(BOOT).integers(len(rows),size=(8000,len(rows)))
    results={}
    for label,_ in TIMES:
        results[label]={}
        for mode in MODES:
            section={}
            for arm in ARMS:
                per_image=[[s for s in x[label][mode][arm] if "failure" not in s] for x in rows]
                valid=[v for g in per_image for v in g]
                gap=[np.mean([q["rust_word_gap"] for q in g]) if g else None for g in per_image]
                def fraction(top,bottom):
                    size=sum(q[bottom] for q in valid)
                    return sum(q[top] for q in valid)/size if size else None
                section[arm]={"scheduled":len(rows)*4,"scored":len(valid),"mean_gap":float(np.mean([g for g in gap if g is not None])) if valid else None,
                    "canonical":sum(q["is_canonical"] for q in valid),"rgb_valid":sum(q["rgb_valid"] for q in valid),
                    "unattempted_damage_rate":fraction("unattempted_changed","unattempted_count"),
                    "collision_damage_rate":fraction("random_collision_changed","random_collision_count"),
                    "actual_restoration_rate":fraction("actually_changed_restored","actually_changed_count")}
            for compare in ("full","same_count"):
                diffs=[]
                for row in rows:
                    lhs=row[label][mode]["oracle"]
                    rhs=row[label][mode][compare]
                    pair=[a["rust_word_gap"]-b["rust_word_gap"] for a,b in zip(lhs,rhs,strict=True) if "failure" not in a and "failure" not in b]
                    if pair:
                        diffs.append(np.mean(pair))
                section[f"oracle_minus_{compare}"]={"valid_identities":len(diffs),
                      "gap_mean":float(np.mean(diffs)) if diffs else None,
                      "id_bootstrap95":np.quantile(np.asarray(diffs)[idx].mean(1),[.025,.975]).tolist()
                                       if len(diffs)==len(rows) else None}
            results[label][mode]=section
    gate=results["terminal"]["exact"]
    comparison=gate["oracle_minus_same_count"]["id_bootstrap95"]
    results["observable_followup_admitted"]=(gate["oracle"]["canonical"]>=gate["oracle"]["scheduled"]/2
                                              and gate["oracle"]["rgb_valid"]==gate["oracle"]["scheduled"]
                                              and comparison is not None and comparison[1]<0)
    return results


@torch.inference_mode()
def run(out):
    manifest=read(out/"manifest.json")
    assert manifest["source_sha256"]==sha(Path(__file__)) and not manifest["reference_loaded"]
    assert manifest["source_manifest_sha256"]==sha(ANCHOR/"manifest.json")
    assert manifest["source_report_sha256"]==sha(ANCHOR/"report.json")
    base=read(PARENT_WEIGHTS)
    model=load_fixed(manifest["checkpoint"],base,manifest["checkpoint_seed"])
    v=FIT80/"fit80-bpe.json"
    assert sha(v)==manifest["vocabulary_sha256"]
    loaded=table(v)
    words=loaded[1]
    widths=np.asarray(list(map(len,words)))
    ranks=merge_ranks(loaded)
    toy=joint_fixture(loaded)
    save_json(out/"joint-counterexample.json",toy)
    rows=[]
    started=perf_counter()
    for key,item in manifest["rows"].items():
        source=ANCHOR/"packets"/f"{key}.npz"
        assert sha(source)==item["packet_sha256"]
        with np.load(source,allow_pickle=False) as p:
            clean,raw,late,logits,old_free,old_exact=[p[k] for k in
                 ("clean_ids","clean_bytes","training_state","training_logits","training_free","training_exact")]
        assert len(clean)==item["word_count"]
        np.testing.assert_array_equal(pilot.pixel_rows(words,clean),raw)
        assert diagnose(clean,loaded,ranks,widths)["is_canonical"]
        all_metrics={"identity":item}
        arrays={"clean":clean}
        for label,time in TIMES:
            state,attempted,collision,changed=masks_from_noise(clean,item["training_noise_seed"],time,len(words))
            if label=="terminal":
                np.testing.assert_array_equal(state,late)
                scores=logits
            else:
                x=torch.as_tensor(state)[None,:]
                scores=model(x,torch.full((1,),time),torch.ones_like(x,dtype=torch.bool))[0].T.contiguous().numpy()
                arrays["earlier_logits"]=scores
            result,packet=operate(state,attempted,collision,changed,clean,scores,item,loaded,ranks,widths)
            if label=="terminal":
                np.testing.assert_array_equal(packet["free_full"],old_free)
                np.testing.assert_array_equal(packet["exact_full"],old_exact)
            all_metrics[label]=result
            all_metrics[label+"_counts"]={"attempted":int(attempted.sum()),"collisions":int(collision.sum()),
                                        "actually_changed":int(changed.sum()),"n":len(clean)}
            arrays.update({f"{label}_{k}":a for k,a in packet.items()})
        packet=out/"packets"/f"{key}.npz"
        save_object(packet,all_metrics,**arrays)
        rows.append({**all_metrics,"packet_sha256":sha(packet)})
        print(key,all_metrics["terminal_counts"],all_metrics["earlier_counts"],flush=True)
    summary=summarize(rows)
    save_json(out/"report.json",{"manifest_sha256":sha(out/"manifest.json"),"results":summary,"cases":rows,
                                "seconds":perf_counter()-started,"peak_wset_bytes":psutil.Process().memory_info().peak_wset})
    print(summary,flush=True)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--cpu",type=int,required=True)
    p.add_argument("--phase",choices=("freeze","run"),required=True)
    args=p.parse_args()
    psutil.Process().cpu_affinity([args.cpu])
    pilot.baseline.roles.source.history.configure_cpu()
    if args.phase=="freeze":
        freeze(args.out)
    else:
        (args.out/"packets").mkdir()
        run(args.out)
