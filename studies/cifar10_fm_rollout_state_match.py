"""Match visible state statistics and test a fixed-statistics content intervention."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path

import numpy as np
import psutil
import torch

import cifar10_fm_canonical_endpoint as old
from cifar10_fm_cost_ledger import read, sha
from cifar10_fm_endpoint24 import load_fixed, save_json
from cifar10_fm_rollout_state_shift import (
    METRICS, ROOT, SIZE, STEPS, WINDOW, active_state, coordinate_stats, length, log_mass, packed, snapshot,
)


SEED = 291208739
FIELD_NAMES = (
    "bytes", "one", "multi", "long", "repeat", "longest_run", "window_mean_width_sd",
    "negative_log_legal_mass", *METRICS,
)


def interval(values):
    x = np.asarray(values,dtype=np.float64)
    if x.ndim != 1 or len(x) == 0:
        return {"n":len(x),"mean":None,"image_bootstrap95":None}
    rng = np.random.default_rng(SEED)
    picks = rng.integers(0,len(x),(1999,len(x)))
    return {"n":len(x),"mean":float(x.mean()),"image_bootstrap95":np.quantile(x[picks].mean(1),[.025,.975]).tolist()}


def nearly_equal_geometry(a,b,widths):
    aw,bw = widths[a],widths[b]
    return (
        abs(aw.mean() - bw.mean()) <= .03
        and abs((aw > 1).mean() - (bw > 1).mean()) <= .025
        and abs((a[1:] == a[:-1]).mean() - (b[1:] == b[:-1]).mean()) <= .02
    )


def by_window(a,b,widths,rollout_conf,training_conf):
    assert a.shape == b.shape and rollout_conf.shape == training_conf.shape == (len(a),len(METRICS))
    records=[]
    for i in range(0,len(a)-WINDOW+1,WINDOW):
        loc=slice(i,i+WINDOW)
        hit=nearly_equal_geometry(a[loc],b[loc],widths)
        row={"start":i,"matched":bool(hit),
             "average_input_width_difference":float(widths[a[loc]].mean()-widths[b[loc]].mean()),
             "differences":dict(zip(METRICS,(rollout_conf[loc]-training_conf[loc]).mean(0).tolist(),strict=True))}
        records.append(row)
    return records


def overlap(a,b,widths):
    size = (len(a)//WINDOW)*WINDOW
    a_windows = a[:size].reshape(-1,WINDOW)
    b_windows = b[:size].reshape(-1,WINDOW)
    rms = float(np.sqrt(np.mean((widths[a_windows].mean(1)-widths[b_windows].mean(1))**2)))
    return {"matched":bool(nearly_equal_geometry(a,b,widths) and rms<=.06), "rms":rms,
            "matched_windows":sum(bool(nearly_equal_geometry(x,y,widths)) for x,y in zip(a_windows,b_windows,strict=True)),
            "windows":len(a_windows)}


def transplant(anchor, actual, widths):
    """Change the same positions; same-width candidates never create or remove a repeated edge."""
    rotated = np.roll(actual,-(len(actual)//2))
    idx = np.arange(2,len(anchor)-1,2)   # Interior, with odd neighbors never changed.
    a,b,c = anchor[idx],actual[idx],rotated[idx]
    keep=(a != b)&(a != c)&(b != c)&(widths[a] == widths[b])&(widths[a] == widths[c])
    for neighbor in (anchor[idx-1],anchor[idx+1]):
        keep &= (a != neighbor)&(b != neighbor)&(c != neighbor)
    chosen=idx[keep]
    aligned,shifted=anchor.copy(),anchor.copy()
    aligned[chosen],shifted[chosen]=actual[chosen],rotated[chosen]
    for x in (aligned,shifted):
        np.testing.assert_array_equal(widths[x],widths[anchor])
        np.testing.assert_array_equal(x[1:] == x[:-1],anchor[1:] == anchor[:-1])
        assert coordinate_stats(x,widths) == coordinate_stats(anchor,widths)
        np.testing.assert_array_equal(np.flatnonzero(x != anchor),chosen)
    return chosen,aligned,shifted


def conditional_next(grouped,support,state,widths,mask):
    fixed=int(widths[state[~mask]].sum())
    mass=log_mass(grouped[mask],support,SIZE-fixed)
    return {"fixed_bytes":fixed,"refreshed":int(mask.sum()),"negative_log_mass":None if mass is None else -mass}


def summarize(r, labels):
    rows=[]
    for step in STEPS:
        pairs=r[step]
        assert [p["label"] for p in pairs] == labels
        yes=[p for p in pairs if p["joint_match"]]
        matched_finite=[p for p in yes if p["diff"]["negative_log_legal_mass"] is not None]
        windows=[p for p in pairs if sum(w["matched"] for w in p["windows"]) >= 4]
        def window_difference(p,k):
            return float(np.mean([w["differences"][k] for w in p["windows"] if w["matched"]]))
        report={"step":step,"pairs":len(pairs),
                "natural_visible_matches":len(yes),"images_with_4_matched_windows":len(windows),
                "matched_windows":sum(sum(w["matched"] for w in p["windows"]) for p in pairs),
                "all_complete_windows":sum(len(p["windows"]) for p in pairs),
                "pair_delta":{k:interval([p["diff"][k] for p in pairs if p["diff"][k] is not None]) for k in FIELD_NAMES},
                "natural_matched_log_mass":interval([p["diff"]["negative_log_legal_mass"] for p in matched_finite]),
                "window_delta":{k:interval([window_difference(p,k) for p in windows]) for k in METRICS},
                "real_mask_zero_support_self":sum(p["same_mask_next_self"]["negative_log_mass"] is None for p in pairs),
                "real_mask_zero_support_train":sum(p["same_mask_next_train"]["negative_log_mass"] is None for p in pairs)}
        for arm in ("self","train"):
            valid=[p[f"same_mask_next_{arm}"]["negative_log_mass"] for p in pairs
                   if p[f"same_mask_next_{arm}"]["negative_log_mass"] is not None]
            report[f"real_mask_finite_{arm}"] = interval(valid)
        rows.append(report)
    return rows


def role_summary(noised):
    return [{"role":role,"step":step,"n":len(cases),
             "means":{k:float(np.mean([x[k] for x in cases if x[k] is not None])) for k in FIELD_NAMES},
             "length_support":sum(x["negative_log_legal_mass"] is not None for x in cases)}
            for role in ("fit","dev") for step in STEPS
            for cases in [[r for r in noised if r["role"]==role and r["step"]==step]]]


@torch.inference_mode()
def run(out):
    plan=read(out/"manifest.json")
    assert not plan["formal_reference_read"] and all(sha(Path(p))==h for p,h in plan["sources"].items())
    old_panel=plan["old_rows"]
    _,words,_,_=length.table(length.FIT80/"fit80-bpe.json")
    widths=np.array(list(map(len,words)),dtype=np.int64)
    noised=read(out/"training-noise.json")
    train={(r["index"],r["step"]):r for r in noised if r["role"]=="dev"}
    actual=read(out/"records.json")
    assert actual["attempted"]==len(old_panel)==len(actual["endpoints"])
    rollout={(r["label"],r["step"]):r for r in actual["self"]}
    by_phase={s:[] for s in STEPS}
    model=load_fixed(plan["checkpoint"],read(old.ANCHOR),old.SEED)
    controls=[]
    for endpoint,(label,case) in zip(actual["endpoints"],old_panel.items(),strict=True):
        assert not endpoint["failure"] and endpoint["identity"]["identity"] == label
        path=Path(endpoint["artifact"])
        assert sha(path) == endpoint["sha256"]
        with np.load(path,allow_pickle=False) as arrays:
            assert len(arrays["self_states"])==len(arrays["refresh_masks"])==16
            for phase,step in enumerate(STEPS):
                a,b=arrays["self_states"][step],arrays["training_states"][phase]
                h0,h1=rollout[label,step],train[case["index"],step]
                mask=arrays["refresh_masks"][step]
                support=arrays["width_lens"]
                windows=by_window(a,b,widths,arrays["self_confidence"][phase],arrays["training_confidence"][phase])
                rms=float(np.sqrt(np.mean([w["average_input_width_difference"]**2 for w in windows])))
                self_next=conditional_next(arrays["self_width_logprobs"][phase],support,a,widths,mask)
                assert h0["next_negative_log_legal_mass"]==self_next["negative_log_mass"]
                train_next=conditional_next(arrays["training_width_logprobs"][phase],support,b,widths,mask)
                if step == 15:
                    assert h1["negative_log_legal_mass"]==train_next["negative_log_mass"]
                by_phase[step].append({"label":label,"tokens":len(a),"joint_match":bool(nearly_equal_geometry(a,b,widths) and rms<=.06),
                    "window_mean_width_rms":rms,"windows":windows,
                    "diff":{k:None if h0[k] is None or h1[k] is None else h0[k]-h1[k] for k in FIELD_NAMES},
                    "same_mask_next_self":self_next,"same_mask_next_train":train_next})
            anchor, observed=arrays["self_states"][15],arrays["training_states"][-1]
        chosen,x,y=transplant(anchor,observed,widths)
        t=torch.tensor([15/16])
        row={"label":label,"changed":len(chosen),"eligible_total":len(anchor),"indices":chosen.tolist(),
             "base":rollout[label,15]["negative_log_legal_mass"]}
        for name,state in (("aligned",x),("shifted",y)):
            xt=torch.as_tensor(state,dtype=torch.long)[None,:]
            scores=model(xt,t,torch.ones_like(xt,dtype=torch.bool))[0].T.numpy()
            metrics=snapshot(state,scores,widths)
            row[name]=metrics["negative_log_legal_mass"]
            row[name+"_expected_width"]=metrics["expected_output_width"]
            row[name+"_ids_sha256"]=sha256(state.tobytes()).hexdigest()
        controls.append(row)
    pairs=summarize(by_phase,list(old_panel))
    final=pairs[-1]
    full=final["natural_matched_log_mass"]["image_bootstrap95"]
    local=final["window_delta"]["expected_output_width"]["image_bootstrap95"]
    nominate=(final["natural_matched_log_mass"]["n"]>=6 and final["images_with_4_matched_windows"]>=6
        and full is not None and local is not None and -5<=full[0]<=full[1]<=5 and -.02<=local[0]<=local[1]<=.02)
    report={"phase_summary":pairs,"noised_role_summary":role_summary(noised),"pairs":by_phase,
            "fixed_geometry":controls,"aligned_minus_shifted_log_mass":interval([
                r["aligned"]-r["shifted"] for r in controls if r["aligned"] is not None and r["shifted"] is not None]),
            "nominate_distribution_correction":bool(nominate),"formal_reference_read":False}
    save_json(out/"comparisons.json",report)
    for phase in pairs:
        print(phase["step"],phase["pair_delta"]["bytes"],phase["pair_delta"]["negative_log_legal_mass"],
              phase["natural_visible_matches"],phase["images_with_4_matched_windows"],
              phase["real_mask_zero_support_self"],phase["real_mask_zero_support_train"],flush=True)
    print("fixed geometry",report["aligned_minus_shifted_log_mass"],"nominate",nominate,flush=True)


def calibration(out):
    protocol = ROOT/"geometry-control-protocol.md"
    plan = read(out/"manifest.json")
    assert all(sha(Path(p))==h for p,h in plan["sources"].items())
    _,words,streams,_ = packed.packed_streams()
    widths = np.array(list(map(len,words)),dtype=np.int64)
    objects = read(out/"records.json")["endpoints"]
    trials = []
    for x in objects:
        label = x["identity"]["identity"]
        path = Path(x["artifact"])
        assert sha(path)==x["sha256"]
        index = plan["old_rows"][label]["index"]
        clean = streams["dev","bpe"][index]
        with np.load(path,allow_pickle=False) as data:
            expected = data["training_states"]
        for phase,step in enumerate(STEPS):
            a = expected[phase]
            positive = overlap(a,a,widths)
            assert positive["matched"] and positive["rms"]==0 and positive["matched_windows"]==positive["windows"]
            for rep in range(4):
                seed = (1 << 62) | int.from_bytes(sha256(
                    f"mbpe-rollout-geometric-overlap-v1/{label}/{rep}".encode()).digest()[:8],"little") % (1 << 62)
                b,_ = active_state(clean,step/16,seed)
                trials.append({"label":label,"step":step,"repeat":rep,"seed":seed,**overlap(a,b[0].numpy(),widths)})
    aggregate = {}
    for step in STEPS:
        cells = []
        for rep in range(4):
            rows = [r for r in trials if r["step"]==step and r["repeat"]==rep]
            assert len(rows)==len(objects)
            cells.append({"whole_matches":sum(r["matched"] for r in rows),
                          "images_with_4_windows":sum(r["matched_windows"]>=4 for r in rows),
                          "matched_windows":sum(r["matched_windows"] for r in rows),
                          "window_count":sum(r["windows"] for r in rows)})
        aggregate[step] = cells
    save_json(out/"geometry-control.json", {"binding":sha(protocol),"summary":aggregate,"trials":trials})
    print(aggregate,flush=True)


if __name__ == "__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--geometry-control",action="store_true")
    a=p.parse_args()
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    torch.set_num_threads(1)
    if a.geometry_control:
        calibration(a.out)
    else:
        run(a.out)
