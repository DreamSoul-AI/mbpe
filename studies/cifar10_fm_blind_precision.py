"""Measure which replication units limit the CIFAR-10 development comparison."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import psutil

from cifar10_fm_blind_decision import BOOT_SEED, DRAWS, SEEDS, frequencies, kernel, sampled_effect

ROOT = Path("tmp/2026-12-08-cifar-blind-precision")
ARCHIVED = Path("tmp/2026-12-04-cifar-dev-mmd/run")
FEATURES = Path("tmp/2026-12-04-cifar-fit-neighbor/run/distance.npz")
COHORTS = ("existing_bpe", "new_pairs")
DESIGNS = ((3, 12, 20), (3, 24, 20), (6, 12, 20), (3, 12, 40), (3, 1000, 1000),
           (6, 1000, 1000), (5, 600, 1000), (6, 500, 1000))


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_panel():
    source = ARCHIVED / "manifest.json"
    manifest = read(source)
    report = read(ARCHIVED / "report.json")
    assert digest(source) == report["manifest_sha256"]
    assert all(digest(Path(name)) == sha for name, sha in manifest["files"].items())
    assert not manifest["formal_reference_or_output_read"] and manifest["formal_delta"] is None
    assert not report["formal_reference_or_output_read"] and report["formal_delta"] is None
    assert report["generated_attempted"] == report["generated_valid"] == 72
    assert not report["final_failures"]
    assert tuple(manifest["seeds"]) == SEEDS and tuple(manifest["arms"]) == ("raw", "bpe80")
    rows = manifest["pairs"]
    assert len({row["identity"] for row in rows}) == len({row["flow_seed"] for row in rows}) == 36
    indices = np.asarray([row["indices"] for row in rows])
    np.testing.assert_array_equal(np.sort(indices.flatten()), np.arange(72))
    with np.load(FEATURES, allow_pickle=False) as stored:
        generated, reference = stored["gen_feat"], stored["dev_feat"]
        np.testing.assert_array_equal(stored["paired_indices"], indices)
        assert json.loads(stored["meta"].item())["development_roles"] == manifest["reference"]["hashes"]
    assert generated.shape == (72, 192) and reference.shape == (20, 192)
    assert np.isfinite(reference).all() and np.isfinite(generated).all()
    classes = np.asarray(manifest["reference"]["classes"])
    np.testing.assert_array_equal(classes, np.repeat(np.arange(10), 2))
    matrices = []
    membership = []
    for s in SEEDS:
        chosen = [row for row in rows if row["seed"] == s]
        assert len(chosen) == 12
        assert all(len({r["checkpoints"][i] for r in chosen}) == 1 for i in range(2))
        a, b = generated[np.asarray([row["indices"] for row in chosen]).T]
        matrices.append((kernel(b, b) - kernel(a, a), kernel(b, reference) - kernel(a, reference)))
        member = np.asarray([COHORTS.index(row["cohort"]) for row in chosen])
        assert np.bincount(member).tolist() == [6, 6]
        membership.append(member)
    return matrices, np.array(membership), classes, report, manifest


def evaluate(within, cross, ix, jx):
    terms = within[np.ix_(ix, ix)]
    return (terms.sum() - terms.trace()) / (len(ix) * (len(ix) - 1)) - 2 * cross[np.ix_(ix, jx)].mean()


def summarize_panel(matrices, membership, classes):
    gen = np.arange(matrices[0][0].shape[0])
    ref = np.arange(len(classes))
    first = ref[::2]
    bits = (np.arange(2**len(first))[:, None] >> np.arange(len(first))) & 1
    points, jackknife, half_references, cohort_results, half_splits, class_diff = [], [], [], [], [], []
    for s, (within, cross) in enumerate(matrices):
        points.append(evaluate(within, cross, gen, ref))
        jackknife.append([evaluate(within, cross, gen[gen != i], ref) for i in gen])
        cohort_results.append([evaluate(within, cross, gen[membership[s] == c], ref) for c in (0, 1)])
        half_splits.append([[evaluate(within, cross, gen[membership[s] == c], ref[q::2])
                             for q in (0, 1)] for c in (0, 1)])
        # Difference of complementary references, sharing the same generated rows.
        values = -2 * cross.mean(axis=0)
        half_references.append(values[first + bits].mean(axis=1) - values[first + 1 - bits].mean(axis=1))
        class_diff.append((values[first] - values[first + 1]) / len(first))
    points, jackknife = np.asarray(points), np.asarray(jackknife)
    gen_variance = (len(gen) - 1) * jackknife.var(axis=1)
    half_references = np.asarray(half_references)
    class_diff = np.asarray(class_diff)
    ref_covariance = class_diff @ class_diff.T / 4
    np.testing.assert_allclose(ref_covariance, half_references @ half_references.T / (4 * bits.shape[0]),
                               rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(half_references, -half_references[:, ::-1], atol=1e-12)
    return points, jackknife, gen_variance, ref_covariance, np.array(cohort_results), half_references, np.array(half_splits)


def bootstrap(matrices, classes, archived):
    rng = np.random.default_rng(BOOT_SEED)
    ref = frequencies(rng, classes, DRAWS)
    draws, mixed = [], []
    for within, cross in matrices:
        gen = frequencies(rng, np.zeros(len(within), dtype=np.uint8), DRAWS)
        g, r = np.ones_like(gen), np.ones_like(ref)
        values = np.array([sampled_effect(within, cross, a, b) for a, b in ((gen, ref), (gen, r), (g, ref), (g, r))])
        draws.append(values[:3])
        mixed.append(values[0] - values[1] - values[2] + values[3])
    draws, mixed = np.array(draws), np.array(mixed)
    with np.load(ARCHIVED / "draws.npz", allow_pickle=False) as z:
        np.testing.assert_allclose(draws.mean(axis=0), z["bootstrap"], rtol=0, atol=1e-12)
        assert digest(ARCHIVED / "draws.npz") == archived["draws_sha256"]
    return draws, mixed


def scenario(draws, sizes, seed_variance, generation_variance, reference_variance, interaction_variance):
    s, n, m = sizes
    components = np.array([
        seed_variance / s,
        generation_variance * 12 / (s * n),
        reference_variance * 20 / m,
        interaction_variance * 12 * 20 / (s * n * m),
    ])
    modeled = draws @ np.sqrt(components)
    sd = float(np.sqrt(components.sum()))
    mc = float(modeled.std(ddof=1))
    assert abs(mc - sd) < .012 * sd
    bounds = np.quantile(modeled, [.025,.975])
    return {"seeds":s,"generation_per_arm_seed":n,"shared_reference":m,"total_pairs":s*n,
            "sd":sd,"normal95_halfwidth":1.959963984540054*sd,"simulation_sd":mc,
            "simulation_error_quantiles":bounds.tolist(),
            "variance_by_component":dict(zip(("seed","identity","reference","interaction"),components.tolist(),strict=True))}


def controls():
    gen = np.arange(4)
    ref = np.arange(20)
    matrices = [(np.zeros((len(gen),len(gen))), np.zeros((len(gen),len(ref))))] * 3
    membership = np.array([[0,0,1,1]]*3)
    for result in summarize_panel(matrices,membership,np.repeat(np.arange(10),2)):
        assert not result.any()
    draws = np.random.default_rng(291203082).standard_normal((100000,4))
    # Same new generation count in both designs. With no seed component they tie.
    zero = [scenario(draws,sizes,0.,1.,.2,.01)["sd"] for sizes in ((3,24,20),(6,12,20))]
    assert zero[0] == zero[1]
    extra = [scenario(draws,sizes,1.,1.,.2,.01)["sd"] for sizes in ((3,24,20),(6,12,20))]
    assert extra[1] < extra[0]
    common = [scenario(draws,sizes,0.,0.,.2,0.)["sd"] for sizes in ((3,12,20),(6,12,20))]
    assert common[0] == common[1]
    return draws


def run(out):
    protocol = ROOT / "protocol.md"
    history = out / "history.json"
    gate = read(history)
    assert gate["formal_reference_signed"] == 0 and gate["historical_payloads_opened"] == 0
    draws = controls()
    matrices, membership, classes, report, manifest = load_panel()
    points, jackknife, gen_var, ref_cov, cohorts, ref_split, split_cells = summarize_panel(matrices,membership,classes)
    np.testing.assert_allclose(points, report["primary"]["seed_differences"], rtol=0, atol=1e-12)
    np.testing.assert_allclose(ref_split.mean(axis=0)[0], report["reference_splits"][0]["mean"] -
                              report["reference_splits"][1]["mean"], atol=1e-12)
    np.testing.assert_allclose(cohorts.mean(axis=0),[report["cohorts"][c]["mean"] for c in COHORTS],atol=1e-12)
    boot, mixed = bootstrap(matrices, classes, report)
    interaction_var = mixed.var(axis=1, ddof=1)
    projector = np.eye(len(SEEDS)) - 1/len(SEEDS)
    seed_noise_gen = float(np.trace(projector @ np.diag(gen_var)) / (len(SEEDS)-1))
    seed_noise_ref = float(np.trace(projector @ ref_cov) / (len(SEEDS)-1))
    seed_var_raw = float(points.var(ddof=1))
    corrected = seed_var_raw - seed_noise_gen - seed_noise_ref
    half_covariance = float(np.cov(cohorts.T,ddof=1)[0,1])
    gen_var_mean = float(gen_var.mean())
    ref_var = float(ref_cov.mean())
    mixed_var_mean = float(interaction_var.mean())
    projections = {label:[scenario(draws, sizes, variance, gen_var_mean,ref_var,mixed_var_mean) for sizes in DESIGNS]
                   for label, variance in (("no_seed_variation",0.),("noise_corrected",max(0.,corrected)),
                                           ("observed_between_seed",seed_var_raw))}
    with (out / "measurements.npz").open("xb") as f:
        np.savez_compressed(f, point_by_seed=points,jackknife=jackknife,ref_splits=ref_split,cohort_points=cohorts,
                            cohort_reference_matrix=split_cells,boot=boot,interaction=mixed)
    assets = (protocol, history, Path(__file__), ARCHIVED/"manifest.json",ARCHIVED/"report.json",
              ARCHIVED/"draws.npz", FEATURES)
    result = {"evidence_sha256":{str(p):digest(p) for p in assets},
              "seed_ids":list(SEEDS),"pairs_per_seed":12,"shared_reference":20,"arms":manifest["arms"],
              "points":points.tolist(),"point":float(points.mean()), "gen_jackknife_variance_by_seed":gen_var.tolist(),
              "reference_covariance":ref_cov.tolist(),"interference_variance_by_seed":interaction_var.tolist(),
              "fixed_seed_sd":{"identity":float(np.sqrt(gen_var_mean/len(SEEDS))),"reference":float(np.sqrt(ref_var)),
                               "bootstrap_generation":float(boot[:,1,:].mean(axis=0).std(ddof=1)),
                               "bootstrap_reference":float(boot[:,2,:].mean(axis=0).std(ddof=1))},
              "training_seed":{"sample_variance":seed_var_raw,"subtract_identity":seed_noise_gen,
                   "subtract_reference":seed_noise_ref,"raw_corrected_variance":corrected,
                   "half_panel_cross_covariance":half_covariance,
                   "half_panel_cross_covariance_minus_reference":half_covariance-seed_noise_ref,
                   "leave_one_seed":[float(np.delete(points,i).mean()) for i in range(len(SEEDS))],
                   "min_exact_one_sided_sign_p":2**(-len(SEEDS))},
              "cohort_scores":dict(zip(COHORTS,cohorts.T.tolist(),strict=True)),
              "seed_cohort_reference_cells":split_cells.tolist(),
              "reference_split_difference_q95":np.quantile(ref_split.mean(axis=0),[.025,.975]).tolist(),
              "projections":projections,"synthetic_controls":"passed",
              "draws_sha256":digest(out/"measurements.npz"),"formal_reference_read":False,
              "formal_delta":None,"scope":"conditional planning sensitivity based on three observed development seeds"}
    with (out / "precision.json").open("x",encoding="utf-8") as f:
        json.dump(result,f,indent=2)
    print("Reproduced three real seed effects, partitioned uncertainty, and checked fixed design simulations.",flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    args = parser.parse_args()
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    run(args.out)
