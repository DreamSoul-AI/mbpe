"""Distinguish terminal model probability from the 3,072-byte projection."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import psutil
from scipy.special import logsumexp
import torch

import cifar10_bpe80_rank5_rgb8 as panel
import cifar10_fm_endpoint_conditional as conditional
from cifar10_discrete_fm_smoke import ASSET, ViTForImageClassification, ViTImageProcessor, features
from cifar10_fm_cost_ledger import read, sha
from cifar10_fm_length_template import PLAN, save
from cifar10_fm_sample_shards import generate, pilot


OLD = Path("tmp/2026-12-07-cifar-bpe-rank5-rgb8/run")
SECTION = "### 秩 5 平色末尾的合法采样归因"
TARGET, ABNORMAL = 3072,32
RAW_LOW, LOCK_HIGH = .01,.99
LONG_ID = 643
STEP_FIELDS = ("remaining_bytes","remaining_slots","legal_classes","picked_raw_probability",
               "picked_reach_probability","picked_exact_probability","raw_643","reach_643","exact_643")


def repetitions(values,token):
    breakpoints = np.flatnonzero(values != token)
    return int(len(values)-1-breakpoints[-1]) if breakpoints.size else len(values)


def tail(words,ids):
    rgb = np.frombuffer(b"".join(words[i] for i in ids),dtype=np.uint8)
    if rgb.size!=TARGET:
        return None
    scan = rgb.reshape(-1,3)
    different = np.flatnonzero(np.any(scan!=scan[-1],axis=1))
    return int(len(scan)-1-different[-1]) if different.size else len(scan)


def trajectory(ids,logp,group,lens,inv,widths,reach,dp,long_id,target):
    position = np.arange(len(ids))
    slots = np.arange(len(ids)-1,-1,-1)
    remaining = target-np.r_[0,np.cumsum(widths[ids])[:-1]]
    after = remaining[:,None]-lens
    possible = (after>=0)&reach[slots[:,None],after.clip(min=0)]
    log_reach = logsumexp(np.where(possible,group,-np.inf),axis=1)
    extra = after-slots[:,None]*lens[0]
    valid_extra = (extra>=0)&(extra<dp.shape[1])
    future = np.where(valid_extra,dp[position[:,None]+1,extra.clip(0,dp.shape[1]-1)],-np.inf)
    log_exact = logsumexp(group+future,axis=1)
    k = inv[ids]
    long_group=inv[long_id]
    assert int(widths[ids].sum())==target and np.all(possible[position,k])
    exact_path = logp[position,ids]+future[position,k]-log_exact
    np.testing.assert_allclose(exact_path.sum(),logp[position,ids].sum()-dp[0,target-len(ids)*lens[0]],atol=2e-7,rtol=0)
    return np.column_stack((remaining,slots+1,possible@np.bincount(inv,minlength=len(lens)),
        np.exp(logp[position,ids]),np.exp(logp[position,ids]-log_reach),np.exp(exact_path),
        np.exp(logp[:,long_id]),np.exp(np.where(possible[:,long_group],logp[:,long_id]-log_reach,-np.inf)),
        np.exp(logp[:,long_id]+future[:,long_group]-log_exact)))


def toy():
    official=conditional.self_check()
    logits=np.broadcast_to(np.log([.999,.001]),(4,2))
    widths=np.asarray([1,24])
    target=27
    reach=np.zeros((5,28),dtype=bool)
    reach[0,0]=True
    for n in range(1,5):
        for w in widths:
            reach[n,w:] |= reach[n-1,:-w]
    p,g,l,idx=conditional.prepare(logits,widths,4)
    dp=conditional.suffix(g,l-1,23)
    info=trajectory(np.array([0,0,0,1]),p,g,l,idx,widths,reach,dp,1,target)
    np.testing.assert_allclose(info[0,6:],[.001,.001,.25],atol=1e-15,rtol=0)
    np.testing.assert_allclose(info[-1,6:],[.001,1.,1.],atol=1e-15,rtol=0)
    return {"official":official,"rare_long_first":info[0,6:].tolist(),"same_path_forced_long_last":info[-1,6:].tolist(),
            "same_path_last_legal_classes":int(info[-1,2])}


def summarize(words,ids,path):
    is_long = ids==LONG_ID
    forced = is_long&(path[:,6]<RAW_LOW)&(path[:,7]>=LOCK_HIGH)
    exact_forced = is_long&(path[:,6]<RAW_LOW)&(path[:,8]>=LOCK_HIGH)
    n = repetitions(ids,LONG_ID)
    values = {"length":tail(words,ids),"long_words":int(is_long.sum()),"trailing_long_words":n,
              "long_raw_low_reach_near_one":int(forced.sum()),"long_raw_low_exact_near_one":int(exact_forced.sum()),
              "long_reach_unique":int((is_long&(path[:,2]==1)).sum()),"mean_raw_long_probability":float(path[:,6].mean())}
    values["abnormal"]=values["length"]>=ABNORMAL
    if n:
        block=path[-n:]
        values.update(tail_median_raw_long_probability=float(np.median(block[:,6])),
                      tail_min_reach_long_probability=float(block[:,7].min()),tail_min_exact_long_probability=float(block[:,8].min()),
                      tail_unique=int(np.count_nonzero(block[:,2]==1)),tail_start_remaining_bytes=int(block[0,0]),
                      tail_start_slots=int(block[0,1]))
    return values


def replay(model,words,widths,reach,key,old,logfile,path,target):
    start=perf_counter()
    original = conditional.Capture(model)
    status,old_ids,free,rgb = generate(original,words,reach,[key])[0]
    assert original.calls==16 and status["failure"] is None
    with np.load(old,allow_pickle=False) as archived:
        for name,new in (("ids",old_ids),("free",free),("rgb",rgb)):
            np.testing.assert_array_equal(archived[name],new)
        group_saved = archived["length_prob"]
        widths_saved = archived["span"]
    logits=original.last
    np.save(logfile,logits,allow_pickle=False)
    p,g,l,inv=conditional.prepare(logits,widths,len(old_ids))
    np.testing.assert_array_equal(l,widths_saved)
    np.testing.assert_allclose(np.exp(g),group_saved,atol=1e-12,rtol=0)
    extra=target-len(old_ids)*int(l[0])
    dp_start=perf_counter()
    dp=conditional.suffix(g,l-l[0],extra)
    dp_seconds=perf_counter()-dp_start
    ids=conditional.exact_sample(p,widths-l[0],dp,extra,key["constraint_seed"])
    rgb_exact=conditional.decode(words,ids)
    native=trajectory(old_ids,p,g,l,inv,widths,reach,dp,LONG_ID,target)
    exact=trajectory(ids,p,g,l,inv,widths,reach,dp,LONG_ID,target)
    np.savez_compressed(path,native_ids=old_ids,exact_ids=ids,free=free,native_rgb=rgb,exact_rgb=rgb_exact,
                        native_steps=native,exact_steps=exact,step_fields=STEP_FIELDS,span=l)
    return {**key,"condition_log_probability":float(dp[0,extra]),"dp_seconds":dp_seconds,"dp_bytes":dp.nbytes,
            "native":summarize(words,old_ids,native),"exact":summarize(words,ids,exact),
            "free":{"bytes":int(widths[free].sum()),"valid":int(widths[free].sum())==target,"length":tail(words,free),
                    "long_words":int((free==LONG_ID).sum())},
            "different_rgb_fraction":float(np.mean(rgb_exact!=rgb)),"elapsed_s":perf_counter()-start,
            "old_sha256":sha(old),"logits_sha256":sha(logfile),"path_sha256":sha(path)},rgb_exact


def summary(records):
    result={}
    for name,rows in records.items():
        group={}
        for mode in ("native","exact"):
            data=[r[mode] for r in rows]
            group[mode]={"legal":len(data),"abnormal":sum(r["abnormal"] for r in data),
                "maximum_tail":max(r["length"] for r in data),"long_words":sum(r["long_words"] for r in data),
                "long_reach_unique":sum(r["long_reach_unique"] for r in data),
                "long_raw_low_reach_near_one":sum(r["long_raw_low_reach_near_one"] for r in data),
                "long_raw_low_exact_near_one":sum(r["long_raw_low_exact_near_one"] for r in data)}
        group["free"]={"legal":sum(r["free"]["valid"] for r in rows),"long_words":sum(r["free"]["long_words"] for r in rows)}
        group["condition_log_probability_min_max"]=[min(r["condition_log_probability"] for r in rows),max(r["condition_log_probability"] for r in rows)]
        result[name] = group
    return result


def quality(out,old_feats,endpoints,reference,classes):
    reader = panel.ViTForImageClassification.from_pretrained(str(panel.ASSET),local_files_only=True).eval()
    processor = panel.ViTImageProcessor.from_pretrained(str(panel.ASSET),local_files_only=True)
    alt={s:{a:features(np.stack(endpoints[f"{s}_{a}"]),reader,processor) for a in panel.LABELS} for s in panel.SEEDS}
    native={s:{a:old_feats[f"seed{s}_{a}"] for a in panel.LABELS} for s in panel.SEEDS}
    score,boot={},{}
    for k,v in (("native_rank5_minus_dense",native),("exact_rank5_minus_dense",alt)):
        score[k],boot[k]=panel.paired_scores(v,reference,classes,"dense","rank5")
    for a in panel.LABELS:
        cross={s:{"native":native[s][a],"exact":alt[s][a]} for s in panel.SEEDS}
        score[f"{a}_exact_minus_native"],boot[f"{a}_exact_minus_native"]=panel.paired_scores(cross,reference,classes,"native","exact")
    diff=boot["exact_rank5_minus_dense"]-boot["native_rank5_minus_dense"]
    np.testing.assert_allclose(diff,boot["rank5_exact_minus_native"]-boot["dense_exact_minus_native"],atol=1e-12,rtol=0)
    point=score["exact_rank5_minus_dense"]["fixed_seed_mean_delta"]-score["native_rank5_minus_dense"]["fixed_seed_mean_delta"]
    score["interaction"]={"difference_in_differences":point,"basic95":(2*point-np.quantile(diff.mean(0),[.975,.025])).tolist()}
    np.savez_compressed(out/"exact-features.npz",reference=reference,**{f"seed{s}_{a}":v for s,d in alt.items() for a,v in d.items()})
    np.savez_compressed(out/"bootstrap.npz",**boot)
    return score


def run(out):
    began=perf_counter()
    plan=out/"frozen-plan.md"
    plan.write_text(SECTION+PLAN.read_text(encoding="utf-8").split(SECTION,1)[1].split("\n### ",1)[0],encoding="utf-8")
    original,keys,reference,words,states=panel.inputs()
    source,old_report=read(OLD/"protocol.json"),read(OLD/"report.json")
    assert not source["formal_data_read"] and old_report["complete"] and old_report["archive_equivalence_samples"]==4
    assert keys==source["keys"] and original["reference"]==source["reference"]
    assert source["states"]=={str(k):v[1] for k,v in states.items()}
    assert sha(OLD/"features.npz")==old_report["features_sha256"]
    widths=np.asarray(list(map(len,words)))
    assert np.array_equal(np.flatnonzero(widths==widths.max()),[LONG_ID]) and widths[LONG_ID]==24
    reach=pilot.reachability(widths,max(r["bpe_length"] for r in keys))
    synthetic=toy()
    save(out/"protocol.json",{"source":sha(Path(__file__)),"frozen_plan":sha(plan),"prior_protocol":sha(OLD/"protocol.json"),
         "prior_report":sha(OLD/"report.json"),"conditional_implementation":sha(Path(conditional.__file__)),
         "keys":keys,"states":source["states"],"long_id":LONG_ID,"tail_threshold_pixels":ABNORMAL,
         "raw_low":RAW_LOW,"near_one":LOCK_HIGH,"formal_data_read":False})
    for name in ("logits","paths"):
        (out/name).mkdir()
    records,images={},{}
    for seed in panel.SEEDS:
        models=panel.make_models(states[seed][0],seed)
        for arm in panel.LABELS:
            cell=f"{seed}_{arm}"
            rows,rgbs=[],[]
            for i,key in enumerate(keys):
                ident=f"seed{seed}-{arm}-{i:02}"
                old=OLD/"samples"/f"{ident}.npz"
                assert sha(old)==old_report["records"][str(seed)][arm][i]["sha256"]
                step,rgb=replay(models[arm],words,widths,reach,key,old,out/"logits"/f"{ident}.npy",out/"paths"/f"{ident}.npz",TARGET)
                rows.append(step)
                rgbs.append(rgb)
            records[cell],images[cell]=rows,rgbs
            save(out/f"cell-{cell}.json",rows)
            print("Replayed",cell,len(rows),flush=True)
    with np.load(OLD/"features.npz",allow_pickle=False) as original_features:
        assert np.array_equal(original_features["reference"],reference)
        scores=quality(out,original_features,images,reference,np.asarray(original["reference"]["classes"]))
    aggregates=summary(records)
    cases={str(s):records[f"{s}_rank5"][10] for s in panel.SEEDS}
    save(out/"report.json",{"toy":synthetic,"cells":aggregates,"observed_example_10":cases,"quality":scores,
        "complete":True,"seconds":perf_counter()-began,"formal_data_read":False})
    print("Tail comparison",aggregates,flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",type=Path,required=True)
    args=cli.parse_args()
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    args.out.mkdir(parents=True,exist_ok=False)
    run(args.out)
