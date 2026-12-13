"""Reconcile unbiased DeiT MMD² and its terms on archived development features."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import psutil

from cifar10_fm_blind_decision import BOOT_SEED, DRAWS, SEEDS, frequencies, kernel
from cifar10_fm_cost_ledger import read, sha
from cifar10_fm_length_template import PLAN, save


ROOT = Path("tmp")
BUDGET = ROOT / "2026-12-04-cifar-dev-budget24/run"
LOW_BUDGET = ROOT / "2026-12-04-cifar-dev-mmd/run"
NEAR = ROOT / "2026-12-04-cifar-fit-neighbor/run/distance.npz"
SECTION = "### 两档 MMD² 收窄的核项分解"
CELLS = ("raw38", "bpe80-38", "raw40", "bpe80-40")
CONTRASTS = {"gap38":(-1, 1, 0, 0), "gap40":(0, 0, -1, 1),
             "raw_response":(-1, 0, 1, 0), "bpe80_response":(0, -1, 0, 1), "gap_change":(1, -1, -1, 1)}
TERMS = ("within", "cross_signed", "total")


def load_archive(path, bound, keys):
    with np.load(path, allow_pickle=False) as data:
        meta = json.loads(data["meta"].item())
        assert meta["manifest_sha256"] == bound
        if "cells" in meta:
            assert tuple(meta["cells"]) == CELLS
        arrays = {key:data[key] for key in keys}
    assert all(sha256(v.tobytes()).hexdigest() == meta["array_sha256"][k] for k,v in arrays.items())
    return arrays


def load_budget():
    manifest, report = [read(BUDGET/k) for k in ("manifest.json", "report.json")]
    bound = sha(BUDGET/"manifest.json")
    assert report["state"] == "complete" and report["manifest_sha256"] == bound
    assert not manifest["formal_reference_or_output_read"] and not report["formal_reference_or_output_read"]
    feature_file, draw_file = (BUDGET/k for k in ("features.npz", "draws.npz"))
    assert sha(feature_file) == report["features_sha256"] and sha(draw_file) == report["draws_sha256"]
    gen = manifest["pairs"]
    ids = manifest["old_identities"] + [p["identity"] for p in gen]
    assert len(set(ids)) == 24 and {p["training_seed"] for p in gen} == {SEEDS[0]}
    assert tuple(manifest["cells"]) == CELLS
    assert all(d["valid"] == 12 and d["failed"] == 0 for panel in report["denominators"].values() for d in panel.values())
    values = load_archive(feature_file, bound, ("combined", "old_panel", "new_panel", "reference"))
    panel, ref = values["combined"], values["reference"]
    assert panel.shape == (4, 24, 192) and ref.shape == (20, 192)
    assert np.array_equal(panel[:, :12], values["old_panel"]) and np.array_equal(panel[:, 12:], values["new_panel"])
    assert np.isfinite(panel).all() and np.isfinite(ref).all()
    keys = tuple(f"{p}_{k}" for p in ("pooled", "old", "new") for k in CONTRASTS)
    saved_draws = load_archive(draw_file, bound, (*keys, "stratified_gap", "new_minus_old"))
    return manifest, report, panel, ref, ids, saved_draws


def term_matrices(panel, reference):
    return np.stack([kernel(x, x) for x in panel]), np.stack([kernel(x, reference) for x in panel])


def within_mean(grams, weights, distinct_originals=False):
    # Repeated original identities still occupy different draw slots in the archived decision rule.
    removed = weights**2 if distinct_originals else weights
    eligible = weights.sum(axis=1)**2 - removed.sum(axis=1)
    assert np.all(eligible > 0)
    pairs = np.einsum("bi,aij,bj->ba", weights, grams, weights, optimize=True)
    diagonal = removed @ np.diagonal(grams, axis1=1, axis2=2).T
    return (pairs - diagonal) / eligible[:, None]


def components(matrices, weights, reference_weights, distinct_originals=False):
    gg, gr = matrices
    within = within_mean(gg, weights, distinct_originals)
    cross = -2*np.einsum("bi,aij,bj->ba", weights, gr, reference_weights, optimize=True)
    cross /= (weights.sum(axis=1)*reference_weights.sum(axis=1))[:, None]
    return np.stack((within, cross, within+cross), axis=-1)


def point(matrices):
    gg, gr = matrices
    return components(matrices, np.ones((1, gg.shape[1])), np.ones((1, gr.shape[2])))[0]


def contrasts(values):
    return {k:np.einsum("a,...at->...t", s, values) for k,s in CONTRASTS.items()}


def basic(draws, estimate, tails=(.025,.975)):
    return (2*np.asarray(estimate)-np.quantile(draws, tails, axis=0)[::-1]).tolist()


def summary(value, draws):
    cov = np.cov(draws[:, :2], rowvar=False, ddof=1)
    np.testing.assert_allclose(cov.sum(), draws[:, 2].var(ddof=1), atol=1e-12)
    return {"point":dict(zip(TERMS,value.tolist(),strict=True)),
            "basic95":dict(zip(TERMS,np.asarray(basic(draws,value)).T.tolist(),strict=True)),
            "within_cross_covariance_matrix":cov.tolist(), "total_variance":float(cov.sum())}


def weight_pair(classes, n):
    rng = np.random.Generator(np.random.PCG64(BOOT_SEED))
    wr = frequencies(rng, classes, DRAWS)
    return frequencies(rng, np.zeros(n, dtype=np.uint8), DRAWS), wr


def fixed_reference_splits(classes):
    pairs = np.stack([np.flatnonzero(classes == c) for c in np.unique(classes)])
    assert pairs.shape == (10, 2)
    bits = (np.arange(1024)[:, None] >> np.arange(10)) & 1
    return pairs[np.arange(10)[None, :], bits]


def dominance(pooled, draw, old_new, reference_splits, identity_deletions, sensitivities):
    decisions = {}
    for j, label in enumerate(TERMS[:2]):
        v = [pooled[j], pooled[j]-pooled[1-j]]
        d = np.column_stack((draw[:, j], draw[:, j]-draw[:, 1-j]))
        limit = np.asarray(basic(d, v, (.00625,.99375)))
        ordered = lambda arr: np.all(arr[..., 2]>0) and np.all(arr[..., j] > np.maximum(0, arr[..., 1-j]))
        decisions[label] = {"joint_basic95":limit.T.tolist(),"interval_pass":bool((limit[0]>0).all()),
                            "cohorts_pass":bool(ordered(old_new)),"reference_splits_pass":bool(ordered(reference_splits)),
                            "identity_deletions_pass":bool(ordered(identity_deletions)),
                            "direction_under_sensitivities":{k:bool(ordered(r.mean(axis=0))) for k,r in sensitivities.items()}}
    return decisions


def synthetic():
    a = np.zeros(192)
    a[0] = np.sqrt(192)
    b = np.roll(a, 1)
    balanced = np.stack([a, a, -a, -a])
    orthogonal = np.stack([b, b, -b, -b])
    copied = np.repeat(a[None], 4, axis=0)
    panel = np.stack((balanced, copied, orthogonal))
    rows = point(term_matrices(panel, balanced))
    np.testing.assert_allclose(rows[1]-rows[0], [16/3, 0, 16/3], atol=1e-14)
    np.testing.assert_allclose(rows[2]-rows[0], [0, 6, 6], atol=1e-14)
    shared_reference = [np.diff(point(term_matrices(panel[:2], ref)), axis=0)[0] for ref in (copied,-copied)]
    np.testing.assert_allclose(shared_reference, [[16/3,-8,-8/3],[16/3,8,40/3]], atol=1e-14)
    contrast_zero = contrasts(rows[[0,1,0,1]])["gap_change"]
    np.testing.assert_array_equal(contrast_zero, 0.)
    repeated = np.array([0,0,2,3])
    weighted = components(term_matrices(panel, balanced), np.array([[2,0,1,1]]), np.ones((1,4)))[0]
    np.testing.assert_allclose(weighted, point(term_matrices(panel[:,repeated], balanced)), atol=1e-14)
    direct_r = within_mean(kernel(balanced, balanced)[None], np.ones((1,4)))[0,0]
    # A shared reference term cancels even when its two reference boards have different within terms.
    r_copied = within_mean(kernel(copied, copied)[None], np.ones((1,4)))[0,0]
    with_matching_ref = point(term_matrices(panel[:2], balanced))[:,2]+direct_r
    with_copied_ref = point(term_matrices(panel[:2], copied))[:,2]+r_copied
    np.testing.assert_allclose(np.diff(with_copied_ref)-np.diff(with_matching_ref), [-8.], atol=1e-14)
    return {"copy_minus_balanced":(rows[1]-rows[0]).tolist(), "orthogonal_minus_matching":(rows[2]-rows[0]).tolist(),
            "shared_reference_swap":[p.tolist() for p in shared_reference], "reference_within_terms":[direct_r,r_copied],
            "same_budget_duplicate_zero":contrast_zero.tolist(), "duplicate_draw_slot_check":True}


def lower_seed_panel(ref, ref_view, old_panel, old_ids, budget_manifest):
    manifest, old_report = [read(LOW_BUDGET/k) for k in ("manifest.json", "report.json")]
    bound = sha(LOW_BUDGET/"manifest.json")
    assert old_report["manifest_sha256"] == bound and not manifest["formal_reference_or_output_read"]
    assert not old_report["formal_reference_or_output_read"]
    assert manifest["reference"] == budget_manifest["reference"] and sha(NEAR) == manifest["files"][str(NEAR)]
    with np.load(NEAR, allow_pickle=False) as data:
        x, reference, indices = (data[k] for k in ("gen_feat", "dev_feat", "paired_indices"))
        meta = json.loads(data["meta"].item())
    assert np.array_equal(ref, reference) and meta["development_roles"] == ref_view["hashes"]
    assert x.shape == (72,192) and np.isfinite(x).all()
    pair_rows = manifest["pairs"]
    np.testing.assert_array_equal(indices, [r["indices"] for r in pair_rows])
    rng = np.random.Generator(np.random.PCG64(BOOT_SEED))
    wr = frequencies(rng, np.asarray(ref_view["classes"]), DRAWS)
    totals, saved, results = [], {}, {}
    for seed, expected in zip(SEEDS,old_report["primary"]["seed_differences"],strict=True):
        ids = [row["identity"] for row in pair_rows if row["seed"] == seed]
        assert len(set(ids)) == 12
        panel = x[indices[[r["seed"] == seed for r in pair_rows]]].transpose(1,0,2)
        if seed == SEEDS[0]:
            assert ids == old_ids and np.array_equal(panel,old_panel[:2])
        grams = term_matrices(panel, ref)
        weights = frequencies(rng,np.zeros(12,dtype=np.uint8),DRAWS)
        values = np.diff(point(grams),axis=0)[0]
        draws = np.diff(components(grams,weights,wr),axis=1)[:,0]
        np.testing.assert_allclose(values[2], expected, atol=1e-12, rtol=0)
        results[str(seed)] = {"identities":ids, **summary(values,draws)}
        totals.append(values)
        saved[f"seed_{seed}_draws"] = draws
    mean = np.mean(totals,axis=0)
    draws = np.mean(list(saved.values()),axis=0)
    np.testing.assert_allclose(basic(draws[:,2],mean[2]),old_report["primary"]["conditional_interval"],atol=1e-12,rtol=0)
    return {"by_seed":results,"fixed_three_seed_mean":summary(mean,draws)}, saved


def run(out):
    began = perf_counter()
    frozen = out/"frozen-plan.md"
    plan = PLAN.read_text(encoding="utf-8").split(SECTION,1)[1].split("\n### ",1)[0]
    frozen.write_text(SECTION+plan,encoding="utf-8")
    manifest, original, panel, ref, ids, archived = load_budget()
    ref_view = manifest["reference"]
    classes = np.asarray(ref_view["classes"])
    np.testing.assert_array_equal(np.unique(classes,return_counts=True),[np.arange(10),np.full(10,2)])
    rr = within_mean(kernel(ref,ref)[None],np.ones((1,len(ref))))[0,0]
    summaries, output = {}, {}
    for name,current in (("pooled",panel),("old",panel[:,:12]),("new",panel[:,12:])):
        grams = term_matrices(current,ref)
        cell_points = point(grams)
        wg, wr = weight_pair(classes,current.shape[1])
        draw = contrasts(components(grams,wg,wr))
        cp = contrasts(cell_points)
        for k,row in draw.items():
            np.testing.assert_allclose(row[:,2],archived[f"{name}_{k}"],atol=1e-12,rtol=0)
        summaries[name] = {"contrasts":{k:summary(cp[k],d) for k,d in draw.items()},"cells":{
            label:{**dict(zip(TERMS[:2],p[:2].tolist(),strict=True)),"reference_within":float(rr),"mmd2":float(p[2]+rr)}
            for label,p in zip(CELLS,cell_points,strict=True)}}
        output.update({f"{name}_{k}":d for k,d in draw.items()})
        output.update({f"{name}_generation_weights":wg,f"{name}_reference_weights":wr})
    before = [row["mmd2"] for row in summaries["pooled"]["cells"].values()]
    np.testing.assert_allclose(before,[original["pooled_point"]["mmd2"][k] for k in CELLS],atol=1e-12,rtol=0)
    wg, wr = weight_pair(classes,24)
    rng = np.random.Generator(np.random.PCG64(BOOT_SEED))
    strat_r = frequencies(rng,classes,DRAWS)
    strat_g = frequencies(rng,np.repeat([0,1],12),DRAWS)
    grams = term_matrices(panel,ref)
    gap = lambda values: contrasts(values)["gap_change"]
    sens = {"old_new_stratified":gap(components(grams,strat_g,strat_r)),
            "fixed_reference":gap(components(grams,wg,np.ones_like(wr))),
            "fixed_generated":gap(components(grams,np.ones_like(wg),wr)),
            "distinct_originals":gap(components(grams,wg,wr,distinct_originals=True))}
    np.testing.assert_allclose(sens["old_new_stratified"][:,2],archived["stratified_gap"],atol=1e-12,rtol=0)
    subgroup_draws = [gap(components(term_matrices(a,ref),w,strat_r)) for a,w in
                      ((panel[:,:12],strat_g[:,:12]),(panel[:,12:],strat_g[:,12:]))]
    output["stratified_new_minus_old"] = subgroup_draws[1]-subgroup_draws[0]
    np.testing.assert_allclose(output["stratified_new_minus_old"][:,2],archived["new_minus_old"],atol=1e-12,rtol=0)
    output.update({f"sensitivity_{k}":v for k,v in sens.items()})
    fixed_indices = fixed_reference_splits(classes)
    fixed_weights = np.zeros((len(fixed_indices),20))
    np.put_along_axis(fixed_weights,fixed_indices,1.,axis=1)
    splits = gap(components(grams,np.ones((len(fixed_indices),24)),fixed_weights))
    deletions = gap(components(grams,1-np.eye(24),np.ones((24,20))))
    pooled = gap(point(grams))
    np.testing.assert_allclose(splits[:,0],pooled[0],atol=1e-12,rtol=0)
    np.testing.assert_allclose((splits+splits[::-1])/2,np.broadcast_to(pooled,splits.shape),atol=1e-12,rtol=0)
    old_new = np.asarray([[summaries[k]["contrasts"]["gap_change"]["point"][t] for t in TERMS] for k in ("old","new")])
    low, low_draws = lower_seed_panel(ref,ref_view,panel[:,:12],ids[:12],manifest)
    output.update(low_draws)
    np.savez_compressed(out/"joint-draws.npz",**output,reference_half_indices=fixed_indices,reference_half_gaps=splits,leave_one_gaps=deletions)
    report = {"panels":summaries,"sensitivity":{k:summary(pooled,d) for k,d in sens.items()},
              "fixed_reference_halves":{"first":splits[0].tolist(),"second":splits[-1].tolist(),
                    "range":[splits.min(axis=0).tolist(),splits.max(axis=0).tolist()]},
              "leave_one_range":[deletions.min(axis=0).tolist(),deletions.max(axis=0).tolist()],
              "dominance":dominance(pooled,output["pooled_gap_change"],old_new,splits,deletions,sens),
              "lower_budget_fixed_seeds":low,"controls":synthetic(),"formal_data_read":False,
              "run_seconds":perf_counter()-began}
    save(out/"report.json",report)
    save(out/"protocol.json",{"source":sha(Path(__file__)),"plan":sha(frozen),"cells":CELLS,"term_order":TERMS,
         "draws":DRAWS,"seed":BOOT_SEED,"generated_identities":ids,"reference":ref_view,"denominators":original["denominators"],
         "assets":{str(p):sha(p) for p in (BUDGET/"features.npz",BUDGET/"draws.npz",BUDGET/"report.json",BUDGET/"manifest.json",
                                          LOW_BUDGET/"manifest.json",LOW_BUDGET/"report.json",NEAR)},
         "formal_data_read":False})
    print("MMD² delta of deltas", report["panels"]["pooled"]["contrasts"]["gap_change"]["point"],flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",type=Path,required=True)
    args = cli.parse_args()
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    args.out.mkdir(parents=True,exist_ok=False)
    run(args.out)
