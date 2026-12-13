"""Frozen CPU decision rule for the first CIFAR-10 BPE-80 blind comparison."""

import argparse
from pathlib import Path

import numpy as np
import psutil

from cifar10_discrete_fm_smoke import mmd, roles
from cifar10_fm_cost_ledger import FROZEN, read, sha


SEEDS = (291203, 291204, 291205)
ARMS = ("raw", "bpe80")
DRAWS = 999
BOOT_SEED = 291203038
SIZE = 1000
WIDTH = 192
SLOTS = set((seed, arm) for seed in SEEDS for arm in ARMS)
PROTOCOL = {
    "budget_power": 38,
    "training_seeds": SEEDS,
    "samples_per_arm_seed": SIZE,
    "shared_reference_per_class": 100,
    "feature": "frozen DeiT-Tiny last-layer 192-dimensional CLS from final RGB8",
    "statistic": "mean over fixed seeds of unbiased cubic MMD2(bpe80,ref)-MMD2(raw,ref)",
    "kernel": "(1+x dot y/192)^3",
    "primary_comparisons": 1,
    "interval": "95% basic conditional on checkpoints, linear quantiles; fixed seed set",
    "bootstrap": {"draws": DRAWS, "seed": BOOT_SEED, "generator": "PCG64", "paired_flow_identities": True,
                  "shared_reference": True, "reference_strata": "class"},
    "material_margin": None,
    "material_margin_precision_is_not_practical_significance": True,
    "missing_or_failed_required_output": "invalid, retain all fixed denominators and suppress scores",
    "free_proposal_failure": "separate diagnostic, successful constrained output remains eligible",
    "threshold_boundary": "strict",
}


def classify(effects, interval, margin):
    effects = np.asarray(effects, dtype=np.float64)
    lo, hi = interval
    if (not np.isfinite(margin) or margin <= 0 or effects.shape != (len(SEEDS),)
            or not np.isfinite(effects).all() or not np.isfinite([lo,hi]).all() or lo > hi):
        raise ValueError("Invalid margin, seed differences or interval")
    if hi < -margin and (effects < 0).all():
        return "material_improvement"
    if lo > margin and (effects > 0).all():
        return "material_worsening"
    if effects.min() < -margin and effects.max() > margin:
        return "seed_conflict"
    if lo > -margin and hi < margin and (np.abs(effects) < margin).all():
        return "materially_similar"
    return "inconclusive"


def kernel(x, y):
    return (1+x@y.T/x.shape[1])**3


def sampled_effect(gram_diff, cross_diff, weights, reference_weights):
    """Exclude each resampled slot's diagonal, including when original IDs repeat."""
    n = gram_diff.shape[0]
    ref_n = cross_diff.shape[1]
    within = ((weights@gram_diff*weights).sum(axis=1)-weights@gram_diff.diagonal())/(n*(n-1))
    cross = (weights@cross_diff*reference_weights).sum(axis=1)/(n*ref_n)
    return within-2*cross


def frequencies(rng, strata, draws):
    counts = np.zeros((draws,len(strata)),dtype=np.float64)
    for label in np.unique(strata):
        indices = np.flatnonzero(strata==label)
        samples = rng.choice(indices,size=(draws,len(indices)),replace=True)
        np.add.at(counts, (np.arange(draws)[:,None],samples),1)
    return counts


def statistics(arms, reference, classes, *, draws=DRAWS, random_seed=BOOT_SEED):
    rng = np.random.Generator(np.random.PCG64(random_seed))
    effects, arm_scores, bootstrap = [], {}, np.zeros(draws)
    ref_weights = frequencies(rng,classes,draws)
    for seed in SEEDS:
        raw,bpe = (arms[seed, arm] for arm in ARMS)
        scores = [mmd(arm,reference) for arm in (raw,bpe)]
        arm_scores[str(seed)] = dict(zip(ARMS,scores,strict=True))
        effects.append(scores[1]-scores[0])
        weights = frequencies(rng,np.zeros(len(raw),dtype=np.uint8),draws)
        within = kernel(bpe,bpe)-kernel(raw,raw)
        cross = kernel(bpe,reference)-kernel(raw,reference)
        for start in range(0,draws,32):
            part = slice(start,start+32)
            bootstrap[part] += sampled_effect(within,cross,weights[part],ref_weights[part])/len(SEEDS)
    mean = float(np.mean(effects))
    bottom, top = np.quantile(bootstrap,[.025,.975],method="linear")
    return {"arm_scores": arm_scores, "seed_differences": effects,"mean":mean,
            "conditional_interval":[2*mean-float(top),2*mean-float(bottom)],
            "leave_one_seed_out": {str(seed): float(np.mean(effects[:i]+effects[i+1:]))
                                   for i,seed in enumerate(SEEDS)}}


def score(slots, reference_ids, expected_reference_ids, reference, classes, *,
          reference_signed, calibrated_margin, size=SIZE, draws=DRAWS):
    """Evaluate feature rows after their signed reference and checkpoint bindings are verified upstream."""
    if not reference_signed or calibrated_margin is None:
        return {"decision":"launch_blocked","reference_signed":bool(reference_signed),
                "material_margin_available":calibrated_margin is not None}
    if isinstance(calibrated_margin, (bool,np.bool_)) or not np.isfinite(calibrated_margin) or calibrated_margin<=0:
        raise ValueError("Material margin must be finite and positive")
    if (len(reference_ids)!=size or list(reference_ids)!=list(expected_reference_ids)
            or len(set(reference_ids))!=size or reference.shape!=(size,WIDTH) or not np.isfinite(reference).all()
            or classes.shape!=(size,) or not np.array_equal(np.unique(classes),np.arange(10))
            or not np.all(np.unique(classes,return_counts=True)[1]==size//10)):
        return {"decision":"invalid","reason":"reference_identity_class_or_feature_mismatch","expected":size}
    if set(slots)!=SLOTS:
        return {"decision":"invalid","reason":"missing_or_unexpected_checkpoint_slot",
                "expected":len(SLOTS),"missing":sorted(SLOTS-set(slots)),"unexpected":sorted(set(slots)-SLOTS)}
    arms, invalid = {}, []
    for seed,arm in sorted(SLOTS):
        ids, failures, values = slots[seed,arm]
        if (not np.array_equal(ids,np.arange(size)) or len(failures)!=size
                or values.shape!=(size,WIDTH) or not np.isfinite(values).all()
                or any(failure is not None for failure in failures)):
            invalid.append({"seed":seed,"arm":arm,"expected":size,"recorded":len(ids),
                            "missing_identities":sorted(set(range(size))-set(ids)),
                            "failed":[{"identity":int(i),"reason":str(reason)}
                                      for i,reason in zip(ids,failures) if reason is not None]})
        else:
            arms[seed,arm] = values
    if invalid:
        return {"decision":"invalid","reason":"incomplete_or_failed_endpoint","slots":invalid}
    result = statistics(arms,reference,classes,draws=draws)
    return {**result,"decision":classify(result["seed_differences"],result["conditional_interval"],calibrated_margin)}


def self_check(out):
    rng = np.random.default_rng(28)
    size = 20
    ids = np.arange(size)
    classes = np.repeat(np.arange(10),2)
    reference_ids = [f"synthetic-{i}" for i in ids]
    reference = rng.normal(0,.08,(size,WIDTH))
    near = rng.normal(0,.08,(size,WIDTH))
    far = rng.normal(2,.08,(size,WIDTH))
    inputs = {"zero": [(near,near)]*3, "improvement": [(far,near)]*3,
              "worsening": [(near,far)]*3, "conflict": [(near,far),(far,near),(near,far)]}
    margin = .1  # Fixture only, unrelated to the frozen material margin.
    results = {}
    for name, pairs in inputs.items():
        slots = {(seed,arm):(ids,[None]*size,values) for seed,pair in zip(SEEDS,pairs,strict=True)
                 for arm,values in zip(ARMS,pair,strict=True)}
        results[name] = score(slots,reference_ids,reference_ids,reference,classes,
                              reference_signed=True,calibrated_margin=margin,size=size)
    assert [v["decision"] for v in results.values()] == [
        "materially_similar","material_improvement","material_worsening","seed_conflict"]
    assert results["zero"]["mean"] == 0 and results["zero"]["conditional_interval"] == [0,0]
    for name in ("missing","failure","duplicate","wrong_reference","unsigned","unlocked_margin"):
        data, expected, signed, delta = dict(slots), reference_ids, True, margin
        key = (SEEDS[0],"raw")
        if name=="missing":
            data[key] = (ids[:-1],[None]*(size-1),near[:-1])
        elif name=="failure":
            data[key] = (ids,[None]*(size-1)+["pixel_decode"],near)
        elif name=="duplicate":
            data[key] = (np.zeros_like(ids),[None]*size,near)
        elif name=="wrong_reference":
            expected = reference_ids[::-1]
        elif name=="unsigned":
            signed = False
        else:
            delta = None
        results[name] = score(data,reference_ids,expected,reference,classes,
                              reference_signed=signed,calibrated_margin=delta,size=size)
        assert results[name]["decision"] == ("launch_blocked" if name in ("unsigned","unlocked_margin") else "invalid")
        assert "arm_scores" not in results[name]
    assert classify([-.1,-.1,-.1],[-.2,-.1],margin)=="inconclusive"
    assert classify([.1,.1,.1],[.1,.2],margin)=="inconclusive"
    assert classify([0,0,0],[-.1,.1],margin)=="inconclusive"
    gen_draw = np.r_[0,0,ids[2:]]
    ref_draw = np.r_[0,0,ids[2:]]
    gen_counts = np.bincount(gen_draw,minlength=size)[None]
    ref_counts = np.bincount(ref_draw,minlength=size)[None]
    repeated = sampled_effect(kernel(far,far)-kernel(near,near),
                              kernel(far,reference)-kernel(near,reference),gen_counts,ref_counts)
    direct = mmd(far[gen_draw],reference[ref_draw])-mmd(near[gen_draw],reference[ref_draw])
    np.testing.assert_allclose(repeated,[direct],atol=1e-12,rtol=0)
    frozen = read(FROZEN)
    roles.source.write_result(out/"protocol.json",{**PROTOCOL,"feature_asset_sha256":frozen["feature_assets"],
                              "frozen_protocol_sha256":sha(FROZEN),"implementation_sha256":sha(Path(__file__))})
    roles.source.write_result(out/"fixtures.json",{"synthetic_only":True,"fixture_size":size,
                              "fixture_margin":margin,"zero_score_inputs_read":True,"results":results,
                              "duplicate_draw_oracle_abs_error":float(abs(repeated[0]-direct))})
    print({name:v["decision"] for name,v in results.items()},flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture-out",type=Path,required=True)
    parser.add_argument("--cpu",type=int,required=True)
    args = parser.parse_args()
    psutil.Process().cpu_affinity([args.cpu])
    roles.source.history.configure_cpu()
    self_check(args.fixture_out)
