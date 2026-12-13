"""Reference-free endpoint protocol U statistics at the identity-cluster level."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import psutil

from cifar10_fm_blind_decision import PROTOCOL, SEEDS, kernel, mmd, roles
from cifar10_fm_cost_ledger import read, sha

SOURCE = Path("tmp/2026-12-04-cifar-endpoint-rgb")
DRAWS = 8000
SIZES = (2,4,8,16,32,64)
RNG_SEED = 291203414
TIE_ATOL = 1e-12


def block_mean(g,n,m):
    return g.reshape(n,m,n,m).mean(axis=(1,3))


def grams(features):
    # One vector per identity is the mean of its per-stream kernel feature maps.
    left, right = features.transpose(1,0,2,3)
    n,m,d = left.shape
    a,b = left.reshape(-1,d),right.reshape(-1,d)
    aa, bb, ab = (block_mean(matrix,n,m) for matrix in (kernel(a,a),kernel(b,b),kernel(a,b)))
    return (aa-ab)+(bb-ab.T), aa, bb


def offdiag(gram):
    n = len(gram)
    if n < 2:
        raise ValueError("Need independent identities for off-diagonal U")
    return float((gram.sum()-gram.trace())/(n*(n-1)))


def correction(g):
    """V minus U for one arm's within-distribution term on these sampling units."""
    return float((g.diagonal().mean()-g.mean())/(len(g)-1))


def describe(h,aa,bb,labels):
    blocks = [np.flatnonzero(labels == s) for s in np.unique(labels)]
    per_seed = {}
    for label, block in zip(np.unique(labels),blocks,strict=True):
        ix = np.ix_(block,block)
        g = h[ix]
        value = float(g.mean())
        np.testing.assert_array_less(-1e-10, value)
        value = max(value,0.)
        delta = float(np.sqrt(value))
        per_seed[str(label)] = {"n":len(block),"sf_u_mmd2":offdiag(g),"finite_v_mmd2":value,
             "finite_delta_mmd":delta,"absolute_signed_u_correction_exact_minus_reach":abs(correction(bb[ix])-correction(aa[ix])),
             "probe_norm_square_max":float(max(aa[ix].diagonal().max(),bb[ix].diagonal().max()))}
    u = [part["sf_u_mmd2"] for part in per_seed.values()]
    v = [part["finite_v_mmd2"] for part in per_seed.values()]
    d = [part["finite_delta_mmd"] for part in per_seed.values()]
    # Different estimand: squared distance between equal-weight seed mixtures.
    mix_u = np.mean([offdiag(h[np.ix_(a,b)]) if i==j else h[np.ix_(a,b)].mean()
                     for i,a in enumerate(blocks) for j,b in enumerate(blocks)])
    return {"per_seed":per_seed,"seedwise_mean_u_mmd2":float(np.mean(u)),
            "empirical_mean_delta_mmd_ceiling":float(np.mean(d)),
            "empirical_root_mean_delta_squared":float(np.sqrt(np.mean(v))),
            "equal_seed_mixture_u_mmd2":float(mix_u),
            "equal_seed_mixture_v_mmd2":max(0.,float(np.mean([h[np.ix_(a,b)].mean() for a in blocks for b in blocks]))),
            "leave_one_seed_out":{key:float(np.mean([s["sf_u_mmd2"] for k,s in per_seed.items() if k!=key]))
                                  for key in per_seed if len(per_seed)>1}}


def synthetic_controls():
    phase = np.array([[-1,1],[1,-1],[-1,1]],dtype=np.float64)*np.sqrt(192)
    gallery = np.zeros((3,2,2,192))
    gallery[:,0,:,0] = phase
    gallery[:,1,:,0] = -phase
    h,aa,bb = grams(gallery)
    assert np.allclose(h,0,atol=1e-12)
    a,b = gallery[0]
    matched = float((np.diag(kernel(a,a))+np.diag(kernel(b,b))-2*np.diag(kernel(a,b))).mean())
    assert matched > 10
    # A signed-U counterexample using one deliberately artificial reference.
    q = np.zeros((2,192))
    p = np.zeros((2,192))
    r = np.zeros((3,192))
    q[:,0] = [-4,4]
    psq,qsq = [float(kernel(x,x).mean()+kernel(r,r).mean()-2*kernel(x,r).mean()) for x in (p,q)]
    delta2 = float(kernel(p,p).mean()+kernel(q,q).mean()-2*kernel(p,q).mean())
    sqrt = lambda value: float(np.sqrt(max(value,0)))
    np.testing.assert_allclose(sqrt(qsq)-sqrt(psq),sqrt(delta2),atol=1e-14,rtol=0)
    signed = mmd(q,r)-mmd(p,r)
    bias = correction(kernel(q,q))-correction(kernel(p,p))
    assert signed < 0
    np.testing.assert_allclose(signed, qsq-psq-bias, atol=1e-14)
    return {"same_marginal_cluster_u":offdiag(h),"same_marginal_paired_sq_distance":matched,
            "synthetic_only_v_mmd2_difference":qsq-psq,"synthetic_only_signed_u_mmd2_difference":signed,
            "synthetic_only_u_v_correction":bias}


def noise_control(features, labels):
    """Independent disjoint splits per identity, separately for each frozen protocol."""
    n,_,m,d = features.shape
    count = 2048
    rng = np.random.default_rng(RNG_SEED+1)
    blocks = [np.argwhere(labels==seed).ravel() for seed in np.unique(labels)]
    totals = {}
    for arm in range(2):
        signs = np.full((count,n,m),-2./m,dtype=np.float64)
        for b in range(count):
            for i in range(n):
                choose = rng.permutation(m)[:m//2]
                signs[b,i,choose] = 2./m
        x = features[:,arm].reshape(-1,d)
        gram = kernel(x,x).reshape(n,m,n,m)
        values = np.zeros(count)
        for idx in blocks:
            pairs = [(int(i),int(j)) for i in idx for j in idx if i<j]
            values += np.mean([np.einsum("ka,ab,kb->k",signs[:,i],gram[i,:,j,:],signs[:,j])
                               for i,j in pairs],axis=0)/len(blocks)
        totals[("reach","exact")[arm]] = values
    return totals


def projected_power(h,labels):
    """Finite-prototype scenario, not a confidence interval or formal power claim."""
    rng = np.random.default_rng(RNG_SEED)
    scenarios = []
    for seed in np.unique(labels):
        idx = np.flatnonzero(labels==seed)
        g = h[np.ix_(idx,idx)]
        barycenter = np.full_like(g,1./len(g))
        identity = np.eye(len(g))
        c = identity-barycenter
        shrunken = identity-.5*barycenter
        scenarios.append((c@g@c.T,g,shrunken@g@shrunken.T))
    projections = []
    for n in SIZES:
        output = np.zeros((3,DRAWS))
        for group in scenarios:
            k = len(group[0])
            for i,g in enumerate(group):
                w = rng.multinomial(n,np.full(k,1./k),size=DRAWS)
                draws = ((w@g*w).sum(1)-w@g.diagonal())/(n*(n-1))
                output[i] += draws/len(scenarios)
        null, observed, half = output
        critical = np.quantile(null,.95,method="higher")
        boundary = critical + TIE_ATOL
        projections.append({"independent_ids_per_seed":n,"total":n*len(scenarios),
              "one_sided_null_95":float(critical),"null_exceedance":float(np.mean(null>boundary)),
              "observed_signal_power":float(np.mean(observed>boundary)),"half_signal_power":float(np.mean(half>boundary)),
              "half_signal_central90":np.quantile(half,[.05,.95]).tolist()})
    first = next((x["independent_ids_per_seed"] for x in projections
                  if x["independent_ids_per_seed"]>=4 and x["half_signal_power"]>=.8),None)
    return {"rows":projections,"first_passing_ids_per_seed":first,
            "prototype_count_per_seed":[len(g[0]) for g in scenarios],
            "draws_per_design":DRAWS,"strict_tail_tie_tolerance":TIE_ATOL}


def source(panel):
    d = SOURCE/panel
    inputs, protocol = read(d/"report.json"), read(d/"protocol.json")
    assert sha(d/"protocol.json") == inputs["protocol_sha256"] and not protocol["formal_reference_loaded"]
    assert sha(d/"features.npz") == inputs["feature_sha256"]
    assert PROTOCOL["kernel"] == "(1+x dot y/192)^3"
    assert protocol["method_order"] == ["reach","exact"]
    with np.load(d/"features.npz",allow_pickle=False) as gallery:
        assert set(gallery.files) == set(protocol["rows"])
        rows = {k:gallery[k] for k in gallery.files}
    for k,z in rows.items():
        i = protocol["rows"][k]
        assert z.shape == (2,len(i["seeds"]),192) and np.isfinite(z).all()
    return rows,protocol,inputs


def run(out):
    write = roles.source.write_result
    start = perf_counter()
    synth = synthetic_controls()
    main, prot, main_log = source("main")
    history, hist_prot, hist_log = source("historical")
    assert prot["deit_assets"] == hist_prot["deit_assets"]
    bpe = [k for k in main if prot["rows"][k]["arm"]=="bpe80"]
    raw = [k for k in main if prot["rows"][k]["arm"]=="raw"]
    x = np.stack([main[k] for k in bpe])
    y = np.stack([main[k] for k in raw])
    seeds = np.asarray([prot["rows"][k]["seed"] for k in bpe])
    raw_seeds = np.asarray([prot["rows"][k]["seed"] for k in raw])
    assert tuple(np.unique(seeds)) == SEEDS and x.shape == (6,2,16,192) and y.shape == (6,2,4,192)
    np.testing.assert_array_equal(y[:,0],y[:,1])
    sampled = [s for k in bpe+raw for s in prot["rows"][k]["seeds"]]
    assert len(set(sampled)) == len(sampled)
    h,aa,bb = grams(x)
    raw_h,ra,rb = grams(y)
    np.testing.assert_allclose(raw_h,0.,rtol=0,atol=1e-12)
    stats = describe(h,aa,bb,seeds)
    stats["by_identity_prior_within_u_mean"] = float(np.mean([main_log["rows"][k]["deit"]["paired_u"] for k in bpe]))
    stats["prior_relative_within_identity_effect"] = main_log["summary"]["mean"]
    controls = noise_control(x,seeds)
    main_power = projected_power(h,seeds)
    archived, matrices = {}, {"main_h":h,"main_aa":aa,"main_bb":bb,"main_labels":seeds,"raw_h":raw_h}
    for budget in (38,40):
        ids = [k for k in history if hist_prot["rows"][k]["power"]==budget]
        ids.sort(key=lambda k:hist_prot["rows"][k]["id"])
        assert [hist_prot["rows"][k]["id"] for k in ids] == [8,9,10,11]
        value = np.stack([history[k] for k in ids])
        assert value.shape == (4,2,16,192)
        g,a,b = grams(value)
        label = np.full(len(ids),hist_prot["rows"][ids[0]]["seed"])
        results = describe(g,a,b,label)
        results["leave_one_identity_out"] = [offdiag(np.delete(np.delete(g,i,axis=0),i,axis=1)) for i in range(len(ids))]
        results["power"] = projected_power(g,label)
        archived[str(budget)] = results
        matrices[f"hist{budget}_h"] = g
    assert all(hist_prot["rows"][f"historic-38-{i}"]["seeds"] == hist_prot["rows"][f"historic-40-{i}"]["seeds"] for i in (8,9,10,11))
    paired_h = matrices["hist40_h"]-matrices["hist38_h"]
    archived["paired_power40_minus_38_u"] = offdiag(paired_h)
    leave = [offdiag(np.delete(np.delete(paired_h,i,axis=0),i,axis=1)) for i in range(4)]
    archived["paired_difference_leave_one_identity_out"] = leave
    archived["paired_difference_delete_one_se"] = float(np.sqrt(.75*np.square(leave-np.mean(leave)).sum()))
    np.savez(out/"identity-grams.npz",**matrices, **{f"null_{k}":v for k,v in controls.items()})
    write(out/"report.json",{"kernel":PROTOCOL["kernel"],"formal_reference_loaded":False,
          "material_margin_available":False,"main_ids":bpe,"raw_ids":raw,"main":stats,
          "historical":archived,"synthetic":synth,"raw_zero":describe(raw_h,ra,rb,raw_seeds),
          "noise":{k:{"mean":float(v.mean()),"central95":np.quantile(v,[.025,.975]).tolist(),
               "upper95":float(np.quantile(v,.95))} for k,v in controls.items()},
          "main_power":main_power,"seconds":perf_counter()-start,
          "sources":{"main":main_log["feature_sha256"],"historical":hist_log["feature_sha256"]},
          "identity_grams_sha256":sha(out/"identity-grams.npz"),
          "implementation_sha256":sha(Path(__file__))})
    print("main",stats, flush=True)
    print("sample planning",main_power,flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--cpu",type=int,required=True)
    args = p.parse_args()
    psutil.Process().cpu_affinity([args.cpu])
    roles.source.history.configure_cpu()
    run(args.out)
