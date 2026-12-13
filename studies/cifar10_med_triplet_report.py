"""Reconcile CPU observations; gates apply to matrix work and explicit live tensor peaks."""
from collections import Counter
import numpy as np

from cifar10_med_triplet import (ARMS, SOURCE, base, guard, read, save, rows, sha,
                                 old, old_index, write_rows)
from cifar10_med_triplet_budget import LOCK


def total(records,key):
    return sum(int(r[key]) for r in records)


def controller(out):
    idx=old_index()
    counts=rows(old(SOURCE/"controller.csv",idx))
    legacy={(q["arm"],int(q["i"]),int(q["k"])):q for q in counts}
    keys=("provisional","scan_copy","filled_copy","shape_tests","exps","removed",
          "noise_checks","noise_draws","noise_write","final_checks","final_write","across",
          "placed_h","placed_v","mask1","mask3","mask5","mask7")
    actions=[]
    for x in rows(out/"request_steps.csv"):
        arm=x["arm"]
        i,k=int(x["i"]),int(x["k"])
        if arm=="trip":
            # Tensor grouping is later than provisional sampling, earlier than choosing actions.
            # MED and trip have the same count of input literals and output actions.
            counters=dict(provisional=(16-k)*192,scan_copy=3072,filled_copy=0,shape_tests=0,
                          exps=192*256,removed=0,noise_checks=(15-k)*192,
                          noise_draws=(15-k)*192,noise_write=(16-k)*192,final_checks=192,
                          final_write=192,across=0,placed_h=0,placed_v=0,mask1=192,
                          mask3=0,mask5=0,mask7=0)
            assert all(counters[t]==int(legacy["med",i,k][t]) for t in keys)
        else:
            counters={t:int(legacy[arm,i,k][t]) for t in keys}
        assert counters["exps"]==int(x["legal"])
        assert counters["removed"]==int(x["removed"])
        assert counters["provisional"]==int(x["noise_used"])
        assert counters["final_checks"]==int(x["taken"])
        actions.append(dict(arm=arm,i=i,k=k,**counters))
    write_rows(out/"controller_steps.csv",actions)
    result={}
    tables=read(old(SOURCE/"tables.json",idx))
    for a in ARMS:
        subset=[q for q in actions if q["arm"]==a]
        temp=tables["med" if a=="trip" else a].copy()
        temp["parameter_bytes"]=read(out/"ops"/f"0.{a}.json")["weights"]
        temp["full_model_params"]=temp["parameter_bytes"]//4
        temp["embedding_params"]=(1281 if a=="med_hv" else 257)*24
        temp["head_params"]={"trip":768,"med":256,"med_hv":1280}[a]*25
        temp["trunk_params"]=temp["full_model_params"]-temp["embedding_params"]-temp["head_params"]
        profile=[s for s in rows(out/"request_steps.csv") if s["arm"]==a]
        assert len(subset)==len(profile)==192
        sums={k:total(subset,k) for k in keys}
        assert sums["final_write"]==12*3072
        result[a]=dict(model_and_tables=temp,counts=sums,random_pairs=192,
                       generated_uniforms=total(profile,"noise_u")+total(profile,"draw_u"),
                       used_input=total(profile,"noise_used"),used_choice=total(profile,"taken"),
                       unused_choice=total(profile,"draw_unused"),projected=total(profile,"projected"),
                       normalization_distributions=total(profile,"taken"),
                       wire_dictionary=4232 if a=="med_hv" else 0,
                       prior_storage=(SOURCE/("med_hv.prior" if a=="med_hv" else "med.prior")).stat().st_size)
    assert len(set(d["model_and_tables"]["trunk_params"] for d in result.values()))==1
    save(out/"controller.json",result)
    return result


def matrix_table(out):
    train=rows(out/"backward.csv")
    requests=rows(out/"requests.csv")
    matrix=[]
    peak_breakdown=[]
    for role in ("fit","dev","request"):
        for a in ARMS:
            selected=[q for q in train if q["arm"]==a and q["role"]==role]
            generation=role=="request"
            if generation:
                selected=[q for q in requests if q["arm"]==a]
            assert len(selected)=={"fit":40,"dev":10,"request":96}[role]
            width={"trip":768,"med":256,"med_hv":1280}[a]
            fee=Counter()
            for q in selected:
                piece=base.work(int(q["L"]),width)
                factor=2 if generation else 6
                assert int(q["work"])==piece["total"]*factor and int(q["head"])==piece["head"]*factor
                assert int(q["paid"])==2*int(q["L"])
                fee.update({k:v*factor for k,v in piece.items()})
            peak=max(selected,key=lambda q:int(q["peak"]))
            if generation:
                path=out if a=="trip" else SOURCE
                data=read(path/"draw"/f"{peak['b']}.{a}.json")["calls"][int(peak["k"])]
                endpoint=[q for q in rows(out/"request_steps.csv") if q["arm"]==a]
                targets=total(endpoint,"taken")
                valid=total(endpoint,"legal")
                normalized=valid
                queries=total(endpoint,"query")
                worst=f"{peak['b']}/{peak['k']}"
            else:
                data=read(out/"ops"/f"{peak['step']}.{a}.json")
                targets=total(selected,"labels")
                normalized=total(selected,"normalized")
                valid=total(selected,"legal")
                queries=total(selected,"queries")
                worst=peak["step"]
            high=max(data["peaks"].values(),key=lambda v:v["bytes"])
            assert high["bytes"]==int(peak["peak"])==sum(v["size"] for v in high["tensors"])
            for obj in high["tensors"]:
                peak_breakdown.append(dict(role=role,arm=a,step=worst,op=high["op"],**obj))
            lengths=[int(d["L"]) for d in selected]
            matrix.append(dict(role=role,arm=a,pairs=len(selected),min_padded=min(lengths),
                max_padded=max(lengths),paid=total(selected,"paid"),pad=total(selected,"pad"),
                projected=total(selected,"paid")*width,spatial_or_word_queries=queries,
                classifications=targets,softmax_entries=normalized,legal_entries=valid,
                output_classes=256 if a=="trip" else width,heads=3 if a=="trip" else 1,
                **fee,linear=fee["qkv"]+fee["project"]+fee["expand"]+fee["contract"],
                attention=fee["qk"]+fee["av"],peak=high["bytes"],peak_at=worst,peak_op=high["op"],
                rss_sample=max(int(x["rss"]) for x in selected),
                min_free=min(int(x["free"]) for x in selected)))
    write_rows(out/"bills.csv",matrix)
    write_rows(out/"live_peak.csv",peak_breakdown)
    return matrix


def marginal_savings(out,matrix):
    results=[]
    breakdown=[]
    for task in ("fit","dev","request"):
        group={r["arm"]:r for r in matrix if r["role"]==task}
        candidate=group["trip"]
        for a in ("med","med_hv"):
            old_item=group[a]
            d={k:old_item[k]-candidate[k] for k in ("attention","linear","head","total")}
            assert d["total"]==d["attention"]+d["linear"]+d["head"]
            if a=="med":
                assert d["head"]==0 and old_item["attention"]==9*candidate["attention"]
                assert old_item["linear"]==3*candidate["linear"]
                assert old_item["classifications"]==candidate["classifications"]
                assert old_item["projected"]==candidate["projected"]
            results.append(dict(role=task,against=a,work_saved=d["total"]/old_item["total"],
                                peak_saved=1-candidate["peak"]/old_item["peak"],
                                target=0.05,pass_matrix=candidate["total"]*100<=95*old_item["total"],
                                pass_peak=candidate["peak"]<=old_item["peak"],saved_head=d["head"],
                                saved_linear=d["linear"],saved_attention=d["attention"],
                                attention_share_of_saving=d["attention"]/d["total"]))
        # A frame share includes the PAD of the paired image. Testing per pair is descriptive.
        rows0=rows(out/("requests.csv" if task=="request" else "backward.csv"))
        def index(arm):
            return {(q["b"],q["k"]) if task=="request" else ("-",q["step"]):q
                for q in rows0 if q["arm"]==arm and (task=="request" or q["role"]==task)}
        trip=index("trip")
        for arm in ("med","med_hv"):
            base_rows=index(arm)
            assert trip.keys()==base_rows.keys()
            for (b,k),obs in trip.items():
                ref=base_rows[b,k]
                breakdown.append(dict(role=task,against=arm,b=b,k_or_step=k,
                    baseline=int(ref["work"]),candidate=int(obs["work"]),
                    saving=1-int(obs["work"])/int(ref["work"]),base_peak=int(ref["peak"]),
                    peak=int(obs["peak"]),peak_drop=1-int(obs["peak"])/int(ref["peak"])))
    write_rows(out/"paired_savings.csv",breakdown)
    write_rows(out/"gate.csv",results)
    return all(e["pass_matrix"] and e["pass_peak"] for e in results)


def memory(out):
    legacy=old_index()
    result=[]
    for arm in ARMS:
        filename=f"isolated-{arm}.json"
        receipt=read(out/filename if arm=="trip" else old(SOURCE/filename,legacy))
        assert receipt["files_read"]==0 and receipt["outputs_identical"] and receipt["verified_after"]
        assert len(receipt["watchdog"])==16 and all(v["storage_expired"] for v in receipt["watchdog"])
        assert receipt["keys"]==base.public(SOURCE)["roster"][:2]
        result.append(dict(arm=arm,b=0,before=receipt["baseline"]["rss"],
                      ready_rss=receipt["ready"]["rss"],ready_peak=receipt["ready"]["high_water"],
                      stop_peak=receipt["end"]["high_water"],increase=receipt["high_increase"],
                      stop_rss=receipt["end"]["rss"],retired=16,opens=0))
    write_rows(out/"isolated.csv",result)


def wires(out):
    result=[]
    frames=rows(out/"frames.csv")
    draws=rows(out/"request_images.csv")
    for arm in ARMS:
        side=4232 if arm=="med_hv" else 0
        for group in ("fit","dev","draw"):
            d=[q for q in draws if q["arm"]==arm] if group=="draw" else [
                q for q in frames if q["arm"]==arm and q["role"]==group]
            n=len(d)
            assert n=={"fit":80,"dev":20,"draw":12}[group]
            sizes=total(d,"frame_bytes" if group=="draw" else "bytes")
            symbols=total(d,"first_stop" if group=="draw" else "symbols")
            result.append(dict(role=group,arm=arm,images=n,action_count=symbols,headers=n*14,
                   bytes=sizes,side=side,total_shared=sizes+side,per_image_shared=(sizes+side)/n,
                   per_image_exclusive=sizes/n+side,per_image_payload=sizes/n-14,
                   end_padding_bits=(sizes-n*14)*8-symbols*(11 if arm=="med_hv" else 8)))
    write_rows(out/"wire_bills.csv",result)


def run(out):
    guard()
    assert sha(out.parent/"supplement.md")==LOCK
    for tag in ("prepare","net","draw","budget","stress"):
        assert read(out/(tag+"-receipt.json"))["exit"]==0
    assert len(rows(out/"request_images.csv"))==36 and len(rows(out/"frames.csv"))==300
    assert len(rows(out/"plans.csv"))==300 and len(read(out/"partial_band.json")["rejected"])==80
    assert len(read(out/"verified"/"refusals.json"))==17
    controller(out)
    memory(out)
    wires(out)
    bills=matrix_table(out)
    passed=marginal_savings(out,bills)
    evidence=dict(propose_as_comparison=passed,scheduled=12,failed=0,source_images=100,
             diagnostic_only=True,applied_updates=0,generated_quality=None,
             columns=["fit","dev","request"],gate=sha(out/"gate.csv"),
             pricing=sha(out/"bills.csv"),exposure=sha(out/"exposure.csv"),formal=False)
    save(out/"decision.json",evidence)
    print("Gate",passed,"matrix and explicit storage, no quality decision")
