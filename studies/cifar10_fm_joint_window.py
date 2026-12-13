"""Enumerate small BPE refresh windows under the same frozen native token logits."""

import argparse
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np
import psutil

from cifar10_fm_canonical_endpoint import canonical
from cifar10_fm_cost_ledger import read, sha
from cifar10_fm_endpoint24 import save_json, save_object
from cifar10_fm_endpoint_conditional import FIT80, TARGET, pilot, prepare, table

REFRESH=Path("tmp/2026-12-04-cifar-refresh-oracle/run")
CANON=Path("tmp/2026-12-04-cifar-canonical-endpoint/run")
K=8
CHUNK=128
TIMES={"earlier":.75,"terminal":15/16}


def window_start(changed,attempted,length,reserved,group):
    for i in range(1,len(changed)-length):
        sl=slice(i,i+length)
        if reserved[sl].any() or attempted[i-1] or attempted[i+length]:
            continue
        if group=="disturbed" and changed[sl].all():
            return i
        if group=="ordinary" and not attempted[sl].any():
            return i
    return None


def freeze(out):
    prev=read(REFRESH/"manifest.json"); report=read(REFRESH/"report.json")
    before=read(CANON/"manifest.json")
    assert sha(REFRESH/"manifest.json")==report["manifest_sha256"]
    assert sha(CANON/"manifest.json")==prev["source_manifest_sha256"]
    assert not prev["reference_loaded"] and not before["reference_loaded"]
    vocab=FIT80/"fit80-bpe.json"
    assert sha(vocab)==before["vocabulary_sha256"]
    by_index={x["identity"]["index"]:x["packet_sha256"] for x in report["cases"]}
    rows=[]; bindings={}
    for identity,item in prev["rows"].items():
        path=REFRESH/"packets"/f"{identity}.npz"
        assert sha(path)==by_index[item["index"]]
        assert sha(CANON/"packets"/f"{identity}.npz")==item["packet_sha256"]
        bindings[identity]={"refresh_sha256":sha(path),"prior_sha256":item["packet_sha256"]}
        with np.load(path,allow_pickle=False) as a:
            for time,group,sizes in (("earlier","disturbed",(4,3,2)),("earlier","ordinary",(4,3,2)),("terminal","disturbed",(2,))):
                changed,attempted=(a[f"{time}_{k}"] for k in ("actually_changed","attempted"))
                reserved=np.zeros(len(changed),dtype=bool)
                for width in sizes:
                    i=window_start(changed,attempted,width,reserved,group)
                    if i is not None:
                        reserved[i:i+width]=True
                    rows.append({"key":f"{identity}-{time}-{group}-{width}","identity":identity,"time":time,
                                 "group":group,"length":width,"start":i,"context":"clean"})
    add=[r for r in rows if r["context"]=="clean" and r["time"]=="earlier" and
         r["group"]=="disturbed" and r["length"]==2 and r["start"] is not None][:4]
    rows.extend([{**r,"context":"noisy","key":r["key"]+"-noisy"} for r in add])
    save_json(out/"manifest.json",{"top_k":K,"batch_rust":CHUNK,"rows":rows,"bindings":bindings,
         "refresh_manifest_sha256":sha(REFRESH/"manifest.json"),"prior_manifest_sha256":sha(CANON/"manifest.json"),
         "vocabulary_sha256":sha(vocab),"checkpoint":before["checkpoint"],"reference_loaded":False,
         "formal_manifest_loaded":False,"source_sha256":sha(Path(__file__))})
    print("frozen",len(rows),"missing",sum(r["start"] is None for r in rows),
          sha(out/"manifest.json"),flush=True)


def rust_window(loaded,center,offset,paths):
    """One actual Rust re-encode of the full byte context for every candidate."""
    tokenizer,words,order,_=loaded
    n=len(center)
    m=paths.shape[1]
    remap=np.argsort(order)
    widths=np.asarray(list(map(len,words)))
    packed=["".join(chr(256+b) for b in word) for word in words]
    prefix="".join(packed[i] for i in center[:offset])
    suffix="".join(packed[i] for i in center[offset+m:])
    pre_native=order[center[:offset]].tolist()
    post_native=order[center[offset+m:]].tolist()
    whole=np.zeros(len(paths),dtype=bool)
    local=np.zeros(len(paths),dtype=bool)
    lengths=np.empty(len(paths),dtype=np.int32)
    witness=None
    guard_lo=max(0,offset-1)
    guard_hi=min(n,offset+m+1)
    guard_at=int(widths[center[:guard_lo]].sum())
    for start in range(0,len(paths),CHUNK):
        block=paths[start:start+CHUNK]
        texts=[prefix+"".join(packed[i] for i in path)+suffix for path in block]
        recode=tokenizer.encode_batch(texts,add_special_tokens=False)
        for ix,(entry,path) in enumerate(zip(recode,block,strict=True),start):
            ids=entry.ids
            lengths[ix]=len(ids)
            exact=(len(ids)==n and ids[:offset]==pre_native and ids[offset:offset+m]==order[path].tolist()
                   and ids[offset+m:]==post_native)
            whole[ix]=exact
            if exact:
                local[ix]=True
                continue
            converted=remap[ids]
            expected=np.r_[center[guard_lo:offset],path,center[offset+m:guard_hi]]
            starts=np.r_[0,np.cumsum(widths[converted])]
            j=int(np.searchsorted(starts,guard_at))
            local[ix]=j<len(starts) and starts[j]==guard_at and np.array_equal(converted[j:j+len(expected)],expected)
            if witness is None and not local[ix]:
                witness={"row":ix,"byte_position":guard_at,"candidate_window":path.tolist(),
                         "expected_window_with_guards":expected.tolist(),"full_rust_token_count":len(ids),
                         "rust_tokens_at_boundary":converted[max(0,j-1):j+len(expected)+1].tolist(),
                         "rust_offsets_at_boundary":starts[max(0,j-1):j+len(expected)+2].tolist()}
    return whole,local,lengths,witness


def full_length_mass(logp,widths,budget):
    extra=budget-len(logp)
    lens=np.unique(widths)
    z=np.full(extra+1,-np.inf); z[0]=0
    for row in logp:
        next_z=np.full_like(z,-np.inf)
        for width in lens:
            d=width-1
            if d<=extra:
                mass=np.logaddexp.reduce(row[widths==width])
                target=next_z[d:]
                np.logaddexp(target,z[:extra+1-d]+mass,out=target)
        z=next_z
    return float(z[-1])


def stats(paths,lp,widths,target,accepted,lcanon,local):
    """Evaluate the product on one support, with three nested conditional laws."""
    m=len(target)
    weight=lp[np.arange(m)[None,:],paths].sum(axis=1)
    within=widths[paths].sum(axis=1)==int(widths[target].sum())
    target_hits=(paths==target).all(axis=1)
    target_lp=float(lp[np.arange(m),target].sum())
    hits=(paths==target).mean(axis=1)
    canonical_length=within & accepted
    ok=(np.ones(len(paths),dtype=bool),within,canonical_length)
    acts={}
    for name,mask in zip(("independent","same_length","length_and_rust"),ok,strict=True):
        if not mask.any():
            acts[name]={"path_count":0,"log_natural_mass":None,"target_recovery":None,
                        "same_length_and_rust_probability":None,"rust_probability":None,"mean_token_recovery":None}
            continue
        total=float(np.logaddexp.reduce(weight[mask]))
        p=np.exp(weight[mask]-total)
        np.testing.assert_allclose(p.sum(),1.,rtol=0,atol=1e-12)
        acts[name]={"path_count":int(mask.sum()),"log_natural_mass":total,
                    "target_recovery":float(p[target_hits[mask]].sum()),
                    "same_length_and_rust_probability":float(p[canonical_length[mask]].sum()),
                    "rust_probability":float(p[accepted[mask]].sum()),
                    "same_length_and_local_rust_probability":float(p[(within & local)[mask]].sum()),
                    "mean_token_recovery":float(p@hits[mask])}
    lmass, cmass=acts["same_length"]["log_natural_mass"],acts["length_and_rust"]["log_natural_mass"]
    full=full_length_mass(lp,widths,int(widths[target].sum()))
    assert np.isfinite(full) and full+1e-10>=target_lp
    mass=acts["independent"]["log_natural_mass"]
    return {"supports":acts,"target_in_support":bool(target_hits.any()),"target_log_natural_probability":target_lp,
            "full_vocab_length_log_mass":full,"target_logprob_given_length_full_vocab":target_lp-full,
            "retained_length_fraction":float(np.exp(lmass-mass)) if lmass is not None else 0.,
            "retained_rust_fraction_within_length":(float(np.exp(cmass-lmass)) if cmass is not None else 0.) if lmass is not None else None,
            "path_count_canonical_without_length":int(accepted.sum()),"min_rust_tokens":int(lcanon.min()),
            "max_rust_tokens":int(lcanon.max())},within,weight


def toy_control(loaded):
    # Real earlier product-law counterexample, full Rust checked with both guards.
    words=loaded[1]
    labels=[words.index(bytes.fromhex(h)) for h in ("0b","2021","00","0505","22")]
    guard,a,b,c,d=labels
    target=np.asarray([a,b])
    candidates=np.asarray(list(product((a,c),(b,d))))
    context=np.array([guard,a,b,guard])
    whole,local,count,witness=rust_window(loaded,context,1,candidates)
    lp=np.full((2,len(words)),-np.inf)
    lp[0,[a,c]]=np.log(.5); lp[1,[b,d]]=np.log(.5)
    width=np.asarray(list(map(len,words)))
    result,within,_=stats(candidates,lp,width,target,whole,count,local)
    assert within.all() and whole.tolist()==[True,False,True,True]
    np.testing.assert_allclose(result["supports"]["independent"]["target_recovery"],.25,rtol=0,atol=1e-15)
    np.testing.assert_allclose(result["supports"]["length_and_rust"]["target_recovery"],1/3,rtol=0,atol=1e-15)
    return {"words":[[words[i].hex() for i in row] for row in candidates],"all_paths_same_bytes":True,
            "whole_rust":whole.tolist(),"comparison":result,"witness":witness}


def analyze(rows):
    groups={}
    for time,group,length,context in sorted({(r["time"],r["group"],r["length"],r["context"]) for r in rows}):
        key=f"{time}-{group}-{length}-{context}"
        plan=[r for r in rows if (r["time"],r["group"],r["length"],r["context"])==(time,group,length,context)]
        have=[r for r in plan if r["start"] is not None]
        groups[key]=summary(have,len(plan))
    primary=[r for r in rows if r["time"]=="earlier" and r["group"]=="disturbed" and r["context"]=="clean"]
    have=[r for r in primary if r["start"] is not None]
    main=summary(have,len(primary))
    admit=(main["rust_feasible"]/main["intended"]>=.75 and
           main["median_rust_mass_after_length"] is not None and main["median_rust_mass_after_length"]>=.5 and
           main["absolute_target_recovery_gain"]>=.01)
    return {"groups":groups,"main":main,"joint_candidate_admitted":admit}


def summary(rows,target_number):
    if not rows:
        return {"intended":target_number,"analyzed":0}
    def amt(r,name):
        return r["supports"][name]["target_recovery"]
    retain=[r["retained_rust_fraction_within_length"] for r in rows if r["retained_rust_fraction_within_length"] is not None]
    return {"intended":target_number,"analyzed":len(rows),"target_in_support":sum(r["target_in_support"] for r in rows),
            "length_feasible":sum(r["supports"]["same_length"]["path_count"]>0 for r in rows),
            "rust_feasible":sum(r["supports"]["length_and_rust"]["path_count"]>0 for r in rows),
            "locally_rust_feasible":sum(r["supports"]["same_length"]["same_length_and_local_rust_probability"] not in (None,0)
              for r in rows if r["supports"]["same_length"]["path_count"]>0),
            "global_byte_budget_matches_local_target":sum(r["global_byte_budget_matches_local_target"] for r in rows),
            "median_rust_mass_after_length":float(np.median(retain)) if retain else None,
            "rust_fraction_among_length_range":[min(retain),max(retain)] if retain else None,
            "mean_independent_joint_success":float(np.mean([r["supports"]["independent"]["same_length_and_rust_probability"] for r in rows])),
            "mean_supported_length_target_recovery":float(np.mean([amt(r,"same_length") or 0. for r in rows])),
            "mean_supported_rust_target_recovery":float(np.mean([amt(r,"length_and_rust") or 0. for r in rows])),
            "absolute_target_recovery_gain":float(np.mean([(amt(r,"length_and_rust") or 0.)-(amt(r,"same_length") or 0.) for r in rows])),
            "full_vocab_conditioned_target_logp_range":[min(r["target_logprob_given_length_full_vocab"] for r in rows),
                                                        max(r["target_logprob_given_length_full_vocab"] for r in rows)]}


def run(out):
    manifest=read(out/"manifest.json")
    assert sha(Path(__file__))==manifest["source_sha256"]
    assert sha(REFRESH/"manifest.json")==manifest["refresh_manifest_sha256"]
    assert sha(CANON/"manifest.json")==manifest["prior_manifest_sha256"]
    vocab=FIT80/"fit80-bpe.json"
    assert sha(vocab)==manifest["vocabulary_sha256"]
    loaded=table(vocab); words=loaded[1]; width=np.asarray(list(map(len,words)))
    save_json(out/"toy.json",toy_control(loaded))
    rows=[]
    started=perf_counter()
    for identity,anchors in manifest["bindings"].items():
        path=REFRESH/"packets"/f"{identity}.npz"
        other=CANON/"packets"/f"{identity}.npz"
        assert sha(path)==anchors["refresh_sha256"] and sha(other)==anchors["prior_sha256"]
        with np.load(path,allow_pickle=False) as f, np.load(other,allow_pickle=False) as p:
            clean=f["clean"]
            raw=pilot.pixel_rows(words,clean)
            np.testing.assert_array_equal(canonical(raw.tobytes(),loaded),clean)
            time_logits={"earlier":f["earlier_logits"],"terminal":p["training_logits"]}
            noisy=f["earlier_state"]
            for row in (r for r in manifest["rows"] if r["identity"]==identity):
                if row["start"] is None:
                    rows.append({**row,"reason":"no_predeclared_window"})
                    continue
                tick=perf_counter()
                i,m=row["start"],row["length"]
                t=row["time"]
                logits=time_logits[t][i:i+m]
                context=clean if row["context"]=="clean" else noisy
                target=clean[i:i+m]
                logp,*_=prepare(logits,width,m)
                supports=[np.lexsort((np.arange(len(x)),-x))[:K] for x in logits]
                paths=np.array(list(product(*supports)),dtype=np.int64)
                whole,local,counts,witness=rust_window(loaded,context,i,paths)
                result,within,weight=stats(paths,logp,width,target,whole,counts,local)
                outside=int(width[context[:i]].sum()+width[context[i+m:]].sum())
                clean_match=outside+int(width[target].sum())==TARGET
                if row["context"]=="clean":
                    assert clean_match
                    if result["target_in_support"]:
                        assert whole[(paths==target).all(1)].all()
                info={**row,**result,"context_matches_target_bytes":outside+int(width[target].sum()),
                      "global_byte_budget_matches_local_target":clean_match,
                      "fixed_outside_bytes":outside,"word_count":len(context),
                      "window_target_bytes":int(width[target].sum()),
                      "witness":witness,"runtime_s":perf_counter()-tick}
                save_object(out/"windows"/f"{row['key']}.npz",info,context=context,target=target,logits=logits,paths=paths,
                            log_native_product=weight,same_length=within,full_rust=whole,local_rust=local,recode_token_count=counts)
                rows.append(info)
                print(row["key"],result["target_in_support"],result["supports"]["length_and_rust"]["path_count"],flush=True)
    summary=analyze(rows)
    save_json(out/"report.json",{**summary,"manifest_sha256":sha(out/"manifest.json"),
             "seconds":perf_counter()-started,"peak_wset_bytes":psutil.Process().memory_info().peak_wset,
             "results":rows})
    print(summary["main"],summary["joint_candidate_admitted"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--phase",choices=("freeze","run"),required=True)
    p.add_argument("--cpu",type=int,required=True)
    args=p.parse_args()
    psutil.Process().cpu_affinity([args.cpu])
    pilot.baseline.roles.source.history.configure_cpu()
    if args.phase=="freeze":
        freeze(args.out)
    else:
        (args.out/"windows").mkdir()
        run(args.out)
