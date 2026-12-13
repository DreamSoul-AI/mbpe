"""Verify the paired early-length outputs and read frozen developer RGB8 features."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import psutil
import torch

from cifar10_fm_cost_ledger import FROZEN, read, sha
from cifar10_fm_early_length_tilt import ARMS, SEEDS, STEPS, digest, source
from cifar10_fm_endpoint_conditional import TARGET


DRAW_SEED = 291208831
DRAWS = 1999
FLAT_TAIL = 64


def measure(values, rng):
    x = np.asarray(values)
    draws = x[rng.integers(len(x),size=(DRAWS,len(x)))].mean(1)
    return float(x.mean()), draws


def result(point, draws):
    return {"delta":float(point),"basic95":(2*point-np.quantile(draws,[.975,.025])).tolist()}


def compare_pair(item, cell, verify):
    baseline_states, baseline_masks, baseline_rng = None, None, None
    for arm,d in cell.items():
        assert d["identity"]==item["identity"] and d["training_seed"]==item["training_seed"]
        assert d["arm"]==arm and d["exact_bytes"]==TARGET and sha(Path(d["path"]))==d["sha256"]
        assert [row["step"] for row in d["steps"]]==list(range(16))
        with np.load(d["path"],allow_pickle=False) as z:
            rgb,states,masks = z["rgb"],z["states"],z["refresh"]
            assert rgb.shape == (32,32,3) and rgb.dtype==np.uint8 and digest(rgb)==d["rgb_sha256"]
            assert z["width_table"][z["exact_ids"]].sum()==TARGET
            assert z["width_table"][z["free_ids"]].sum()==d["free_bytes"]
            assert states.shape==masks.shape==(16,item["bpe_length"]) and masks[-1].all()
            rng = [r["rng_sha256"] for r in d["steps"]]
            if arm == "zero":
                baseline_states,baseline_masks,baseline_rng = states,masks,rng
                assert d["zero_anchor_checked"]
            else:
                np.testing.assert_array_equal(states[:STEPS[0]+1],baseline_states[:STEPS[0]+1])
                np.testing.assert_array_equal(masks,baseline_masks)
                assert rng==baseline_rng
                verify.append({"identity":item["identity"],"arm":arm,
                               "preterminal_slots_changed":int((states[-1]!=baseline_states[-1]).sum()),
                               "state_change_after_steps":[int((states[s+1]!=baseline_states[s+1]).sum()) for s in STEPS]})
            yield arm,rgb.copy()


@torch.inference_mode()
def run(out):
    from transformers import ViTForImageClassification, ViTImageProcessor
    from cifar10_discrete_fm_smoke import ASSET, features, mmd
    from cifar10_fm_blind_decision import frequencies, kernel, sampled_effect
    from cifar10_fm_reference_coverage import OUT as COVER

    plan = read(out/"manifest.json")
    summary = read(out/"samples.json")
    assert not plan["formal_reference_read"] and all(sha(Path(p))==h for p,h in plan["bindings"].items())
    assert summary["expected_requests"] == len(plan["rows"])*len(ARMS)
    assert len(summary["rows"]) == len(plan["rows"])
    complete = {arm:sum(x[arm]["failure"] is None for x in summary["rows"]) for arm in ARMS}
    if any(n!=len(plan["rows"]) for n in complete.values()):
        source.save_json(out/"report.json",{"valid":False,"attempted_per_arm":len(plan["rows"]),
                                           "success":complete,"nominate":False,"formal_reference_read":False})
        return
    with np.load(COVER/"run-r01"/"pixels.npz",allow_pickle=False) as z:
        reference,classes = z["reference"],z["labels"]
    assert [digest(rgb) for rgb in reference] == read(FROZEN)["roles"]["seen_diagnostic"]
    np.testing.assert_array_equal(np.bincount(classes,minlength=10),[2]*10)
    extractor = ViTForImageClassification.from_pretrained(str(ASSET),local_files_only=True).eval()
    processor = ViTImageProcessor.from_pretrained(str(ASSET),local_files_only=True)
    ref = features(reference,extractor,processor)
    with np.load(COVER/"run-r01"/"features.npz",allow_pickle=False) as z:
        np.testing.assert_array_equal(ref,z["reference"])
    pictures = {seed:{arm:[] for arm in ARMS} for seed in SEEDS}
    verify = []
    for item,cell in zip(plan["rows"],summary["rows"],strict=True):
        for arm,rgb in compare_pair(item,cell,verify):
            pictures[item["training_seed"]][arm].append(rgb)
    rng = np.random.default_rng(DRAW_SEED)
    rweights = frequencies(rng,classes,DRAWS)
    seed_result, pressure_draws, embeddings = {}, {}, {}
    for seed in SEEDS:
        selected = [x for x in summary["rows"] if x["zero"]["training_seed"]==seed]
        variants = {arm:[x[arm] for x in selected] for arm in ARMS}
        n = len(selected)
        assert n==6
        weights = frequencies(rng,np.zeros(n,dtype=np.int8),DRAWS)
        actual, samples, rows = {}, {}, {}
        for arm in ARMS:
            rows[arm] = variants[arm]
            f = features(np.stack(pictures[seed][arm]),extractor,processor)
            embeddings[f"{seed}_{arm}"] = f
            actual[arm] = float(mmd(f,ref))
            samples[arm] = sampled_effect(kernel(f,f),kernel(f,ref),weights,rweights)
        pressure = {arm:np.array([r["neglog_legal"] for r in rr]) for arm,rr in rows.items()}
        pt,d = measure(pressure["toward"]-pressure["zero"], rng)
        pressure_draws[seed]=(pt,d)
        contrasts = {
            "toward_minus_zero_pressure":result(pt,d),
            "toward_minus_away_pressure":result(*measure(pressure["toward"]-pressure["away"],rng)),
            "toward_minus_zero_quality":result(actual["toward"]-actual["zero"],samples["toward"]-samples["zero"]),
        }
        phase = {}
        for arm,rr in rows.items():
            phases = [[r["steps"][s] for r in rr] for s in STEPS]
            phase[arm] = [{"step":step,"unreachable":sum(p["unreachable_exact_in_range"] for p in pay),
                 "capped":sum(p["capped"] for p in pay),"n":len(pay),
                 "lambda":float(np.mean([p["lambda"] for p in pay])),
                 "intended_gap_reduction_bytes":float(np.mean([abs(p["original_mean"]-TARGET)-abs(p["solved_mean"]-TARGET) for p in pay])),
                 "actual_bytes":float(np.mean([p["bytes_after"] for p in pay]))}
                for step,pay in zip(STEPS,phases,strict=True)]
        seed_result[str(seed)] = {
            "count":n,"pressure":{k:float(v.mean()) for k,v in pressure.items()},
            "contrasts":contrasts,"quality":actual,
            "tail_over_threshold":{k:sum(r["exact_tail"]>=FLAT_TAIL for r in v) for k,v in rows.items()},
            "max_tail":{k:max(r["exact_tail"] for r in v) for k,v in rows.items()},
            "free_mae_bytes":{k:float(np.mean([abs(r["free_bytes"]-TARGET) for r in v])) for k,v in rows.items()},
            "free_exact":{k:sum(r["free_bytes"]==TARGET for r in v) for k,v in rows.items()},
            "mean_preterminal_bytes":{k:float(np.mean([r["steps"][15]["bytes_before"] for r in v])) for k,v in rows.items()},
            "mean_instrumented_seconds":{k:float(np.mean([r["seconds"] for r in v])) for k,v in rows.items()},
            "mean_exact_seconds":{k:float(np.mean([r["exact_s"] for r in v])) for k,v in rows.items()},
            "mean_tilt_components_seconds":{k:{
                name:float(np.mean([sum(r["steps"][s][name] for s in STEPS) for r in v]))
                for name in ("group_s","solve_s","apply_s")} for k,v in rows.items()},
            "phase":phase,
        }
    combined=result(np.mean([pressure_draws[s][0] for s in SEEDS]),
                    np.mean([pressure_draws[s][1] for s in SEEDS],axis=0))
    pressure_gate=bool(combined["basic95"][1]<0 and all(
        r["contrasts"]["toward_minus_zero_pressure"]["delta"]<=-5
        and r["contrasts"]["toward_minus_away_pressure"]["delta"]<0 for r in seed_result.values()))
    quality_gate=bool(all(r["contrasts"]["toward_minus_zero_quality"]["delta"]<=.25
        and r["tail_over_threshold"]["toward"]<=r["tail_over_threshold"]["zero"] for r in seed_result.values()))
    with (out/"features.npz").open("xb") as dst:
        np.savez_compressed(dst,reference=ref,classes=classes,**embeddings)
    report = {"valid":True,"success":complete,"by_seed":seed_result,"combined_pressure":combined,
              "pressure_gate":pressure_gate,"quality_gate":quality_gate,"nominate":pressure_gate and quality_gate,
              "verify_pairs":verify,"formal_reference_read":False,"development_reference_count":len(reference)}
    source.save_json(out/"report.json",report)
    for seed,s in seed_result.items():
        print(seed,s["pressure"],s["contrasts"],s["quality"],s["tail_over_threshold"],flush=True)
    print("Combined",combined,"decision",report["nominate"],flush=True)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    a = p.parse_args()
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    torch.set_num_threads(1)
    run(a.out)
