"""Fit width-only priors and sample a fixed total with suffix probability mass."""

import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np
import psutil
import torch

from cifar10_bpe_fit_exposure import table
from cifar10_fm_cost_ledger import read, sha
from cifar10_fm_length_template import ARCHIVE, PLAN, VOCAB, WidthSupport, decode, group_arrays, pilot, sample, save


PRIOR = Path("tmp/2026-12-04-cifar-length-template/run")
ARMS = ("markov", "iid")
TARGET, CONCENTRATION, DRAWS, BOOTSTRAP = 3072, .5, 1024, 3999
DRAW_SEED, BOOT_SEED, MODEL_SEED = 291207101, 291207102, 291207103


class Suffix:
    """First-passage mass of a positive-width chain hitting an exact byte budget."""

    def __init__(self, widths, p, target):
        supplied = np.asarray(widths)
        if supplied.ndim!=1 or supplied.dtype.kind not in "iu" or type(target) is not int:
            raise ValueError("Widths and the target must be integers")
        self.widths = supplied.astype(np.int64)
        self.p, self.target, self.k = np.asarray(p,dtype=np.float64), int(target), len(self.widths)
        if (self.k == 0 or self.target < 1 or self.widths.min() < 1 or self.widths.max()>255
                or np.any(np.diff(self.widths)<=0) or self.p.shape!=(self.k+1,self.k)
                or not np.isfinite(self.p).all() or self.p.min()<0
                or not np.allclose(self.p.sum(1),1.,rtol=0,atol=1e-12)):
            raise ValueError("Invalid width-chain probabilities")
        self.mass = np.zeros((self.target+1,self.k+1),dtype=np.float64)
        self.cdf = np.zeros((self.target+1,self.k+1,self.k),dtype=np.float64)
        self.mass[0] = 1.
        for remaining in range(1,self.target+1):
            cols = np.flatnonzero(self.widths <= remaining)
            next_remaining = remaining-self.widths[cols]
            weights = np.zeros_like(self.p)
            weights[:,cols] = self.p[:,cols]*self.mass[next_remaining,cols]
            total = weights.sum(1)
            self.mass[remaining] = total
            present = total>0
            if present.any():
                for row in np.flatnonzero(present):
                    cdf = np.cumsum(weights[row])/total[row]
                    cdf[np.flatnonzero(weights[row])[-1]:] = 1.
                    self.cdf[remaining,row] = cdf

    def draw(self, n, seed):
        if n <= 0 or self.mass[self.target,self.k] == 0:
            raise ValueError("No positive mass for the requested total")
        rng = np.random.default_rng(seed)
        prev = np.full(n,self.k,dtype=np.int32)
        rest = np.full(n,self.target,dtype=np.int32)
        packed = np.zeros((n,self.target),dtype=np.int32)
        count = np.zeros(n,dtype=np.int32)
        for pos in range(self.target):
            active = np.flatnonzero(rest>0)
            if not len(active):
                break
            current, left = prev[active], rest[active]
            uniforms = rng.random(len(active))
            current_cdf = self.cdf[left,current]
            pick = np.count_nonzero(uniforms[:,None]>=current_cdf,axis=1)
            if (pick>=self.k).any():
                raise ArithmeticError("Conditional CDF terminus is below unity")
            next_rest = left-self.widths[pick]
            if np.any(next_rest<0) or np.any(self.p[current,pick]*self.mass[next_rest,pick] <= 0):
                raise ArithmeticError("Sampler selected a zero-mass width")
            packed[active,pos] = self.widths[pick]
            rest[active] = next_rest
            prev[active] = pick
            count[active] += 1
        assert not rest.any() and np.all(packed.sum(1)==self.target)
        return [row[:n].astype(np.uint8) for row,n in zip(packed,count,strict=True)]

    def log_probability(self, path):
        path = np.asarray(path)
        if (path.ndim!=1 or path.dtype.kind not in "iu" or not len(path) or path.sum()!=self.target
                or not np.isin(path,self.widths).all() or not self.mass[self.target,self.k]):
            return -np.inf
        pick = self.widths.searchsorted(path)
        prev = np.r_[self.k,pick[:-1]]
        parts = self.p[prev,pick]
        if not parts.all():
            return -np.inf
        return float(np.log(parts).sum()-np.log(self.mass[self.target,self.k]))

    def fixed_risk(self, single, fixed):
        restricted = np.zeros((2,self.target+1,self.k+1),dtype=np.float64)
        restricted[:,0] = 1.
        fixed_mass = np.zeros_like(self.mass)
        for remaining in range(1,self.target+1):
            cols = np.flatnonzero(self.widths<=remaining)
            left = remaining-self.widths[cols]
            p = self.p[:,cols]
            fixed_mass[remaining] = p@(fixed_mass[left,cols]+fixed[cols]*self.mass[left,cols])
            for cap in (0,1):
                allowed = cols[single[cols]<=cap]
                rem = remaining-self.widths[allowed]
                restricted[cap,remaining] = self.p[:,allowed]@restricted[cap-single[allowed],rem,allowed]
        natural = self.mass[self.target,self.k]
        none, one = (restricted[:,self.target,self.k]/natural).tolist()
        assert 0<=none<=one<=1.+1e-12
        return {"hit_mass":float(natural),"expected_fixed_bytes":float(fixed_mass[self.target,self.k]/natural),
                "p_no_singleton":none,"p_at_most_one_singleton":one,"excluded_mass_with_cap_one":1-one}


def check_small():
    widths = np.array([1,2])
    p = np.array([[.25,.75],[.60,.40],[.40,.60]])
    suffix = Suffix(widths,p,4)
    brute = {(1,1,1,1):.4*.25**3,(1,1,2):.4*.25*.75,(1,2,1):.4*.75*.60,
             (2,1,1):.6*.60*.25,(2,2):.6*.40}
    assert abs(sum(brute.values())-suffix.mass[4,2])<1e-13
    for path,value in brute.items():
        assert abs(float(np.exp(suffix.log_probability(path)))-value/sum(brute.values()))<1e-13
        start, rest, accumulated = 2,4,1.
        for width in path:
            col = width-1
            cdf = suffix.cdf[rest,start]
            accumulated *= cdf[col]-(0. if not col else cdf[col-1])
            start,rest = col,rest-width
        assert abs(accumulated-value/sum(brute.values()))<1e-13
    risk = suffix.fixed_risk(np.array([0,1]),np.array([0,2]))
    assert abs(risk["p_at_most_one_singleton"]-
               sum(value for row,value in brute.items() if row.count(2)<=1)/sum(brute.values()))<1e-13
    assert set(tuple(v) for v in suffix.draw(200,7))==set(brute)
    impossible = Suffix([2,4],np.broadcast_to([.5,.5],(3,2)),3)
    assert impossible.mass[3,2]==0 and impossible.log_probability([2,2])==-np.inf
    try:
        impossible.draw(1,9)
    except ValueError:
        pass
    else:
        raise AssertionError("Zero-mass condition was accepted")
    return {"paths":len(brute),"mass":sum(brute.values()),"zero_mass_rejected":True}


def estimate(bank, widths):
    k = len(widths)
    first = np.zeros(k,dtype=np.int64)
    transitions = np.zeros((k,k),dtype=np.int64)
    for row in bank:
        ids = np.searchsorted(widths,row)
        np.testing.assert_array_equal(widths[ids],row)
        first[ids[0]] += 1
        np.add.at(transitions,(ids[:-1],ids[1:]),1)
    start = (first+CONCENTRATION)/(first.sum()+CONCENTRATION*k)
    smooth = transitions+CONCENTRATION
    conditional = smooth/smooth.sum(1,keepdims=True)
    marginal = smooth.sum(0)-CONCENTRATION*(k-1)
    iid = np.broadcast_to(marginal/marginal.sum(),(k,k))
    return first,transitions,{"markov":np.vstack([conditional,start]),"iid":np.vstack([iid,start])}


def forced_offsets(book, widths):
    result = []
    for w in widths:
        words = [word for word in book[1] if len(word)==w]
        rows = np.asarray([list(word) for word in words])
        forced = np.flatnonzero(np.all(rows==rows[0],axis=0))
        result.append({"width":int(w),"classes":len(words),"fixed_offsets":forced.tolist()})
    return result


def assess(templates, bank, ownership, widths, single, fixed):
    n = np.asarray(list(map(len,templates)))
    signatures = [row.tobytes() for row in templates]
    fit_set = {row.tobytes() for row in bank}
    counts = Counter(signatures)
    word_fixed = {int(w):int(b) for w,b in zip(widths,fixed,strict=True)}
    fixed_bytes = np.asarray([sum(word_fixed[w] for w in row.tolist()) for row in templates])
    singleton_widths = widths[single.astype(bool)]
    singleton_count = np.asarray([np.isin(row,singleton_widths).sum() for row in templates])
    q = np.quantile(n,[.05,.5,.95],method="inverted_cdf").tolist()
    return {"samples":len(n),"unique":len(counts),"novel":sum(key not in fit_set for key in signatures),
            "repeated":len(n)-len(counts),"slots_mean":float(n.mean()),"slots_sd":float(n.std()),
            "slots_q05_q50_q95":q,"slots_min_max":[int(n.min()),int(n.max())],
            "with_singleton":int(np.count_nonzero(singleton_count)),
            "with_multiple_singleton":int(np.count_nonzero(singleton_count>1)),
            "sample_fixed_bytes_mean":float(fixed_bytes.mean()),"sample_fixed_bytes_max":int(fixed_bytes.max()),
            "exact_development_draw_hits":sum(key in ownership for key in counts)}


def run(out):
    toy = check_small()
    previous = read(PRIOR/"protocol.json")
    old_source = read(ARCHIVE/"protocol.json")
    assert sha(PRIOR/"bank.npz")==previous["bank_sha256"] and sha(VOCAB)==previous["vocab_sha256"]
    assert sha(PRIOR/"test-weights.pt")==previous["weights_sha256"]
    assert sha(ARCHIVE/"trajectory.npz")==previous["trajectory_sha256"]
    assert not previous["formal_or_sealed_read"] and previous["fit"]==old_source["fit"]
    assert previous["expected_dev"]==old_source["dev"] and len(set(old_source["fit"]+old_source["dev"]))==100
    with np.load(PRIOR/"bank.npz",allow_pickle=False) as data:
        bank = np.split(data["widths"],np.cumsum(data["lengths"])[:-1])
    assert len(bank)==80 and all(row.sum()==TARGET for row in bank)
    book = table(VOCAB)
    word_widths = np.asarray(list(map(len,book[1])))
    widths = np.unique(word_widths)
    assert widths.tolist()==[1,2,3,4,6,8,12,24]
    offsets = forced_offsets(book,widths)
    singleton = np.asarray([e["classes"]==1 for e in offsets],dtype=np.int64)
    fixed = np.asarray([len(e["fixed_offsets"]) for e in offsets],dtype=np.int64)
    first,transition,ps = estimate(bank,widths)
    frozen = out/"frozen-plan.md"
    frozen.write_bytes(PLAN.read_bytes())
    save(out/"protocol.json",{"source_sha256":sha(Path(__file__)),"frozen_plan_sha256":sha(frozen),
        "bank_sha256":previous["bank_sha256"],"vocab_sha256":sha(VOCAB),"trajectory_sha256":previous["trajectory_sha256"],
        "weights_sha256":previous["weights_sha256"],"training_role_hashes":old_source["fit"],"dev_role_hashes":old_source["dev"],
        "widths":widths.tolist(),"first_counts":first.tolist(),"transition_counts":transition.tolist(),"additive":CONCENTRATION,
        "transitions_with_start_last":{a:p.tolist() for a,p in ps.items()},"draft_seed":DRAW_SEED,"draws_each":DRAWS,
        "model_stages_seed":MODEL_SEED,"target_bytes":TARGET,"iterations":pilot.STEPS,
        "output_slot_count_conditioned":False,"formal_or_sealed_read":False})
    blocks, models, artifacts = {},{},[]
    support = WidthSupport(word_widths)
    model = pilot.Endpoint(len(word_widths)).eval()
    model.load_state_dict(torch.load(PRIOR/"test-weights.pt",map_location="cpu",weights_only=True))
    draws = {}
    for arm,p in ps.items():
        start = perf_counter()
        models[arm] = Suffix(widths,p,TARGET)
        built = perf_counter()-start
        start = perf_counter()
        draws[arm] = models[arm].draw(DRAWS,DRAW_SEED)
        took = perf_counter()-start
        counts = np.asarray(list(map(len,draws[arm])),dtype=np.uint16)
        np.savez_compressed(out/f"{arm}-templates.npz",widths=np.concatenate(draws[arm]),counts=counts)
        blocks[arm] = {"build_s":built,"draw_s":took,"risk":models[arm].fixed_risk(singleton,fixed)}
        for i,geometry in enumerate(draws[arm][:3]):
            states,steps,elapsed = sample(model,support,geometry,MODEL_SEED+i)
            assert states.shape==(17,len(geometry)) and np.all(word_widths[states]==geometry[None,:])
            rgb = decode(book,states[-1])
            path = out/f"{arm}-cpu-{i}.npz"
            np.savez_compressed(path,template=geometry,states=states,rgb=rgb)
            artifacts.append({"arm":arm,"index":i,"path":path.name,"sha256":sha(path),
                "model_s":elapsed,"steps":steps,"free_rgb8":int(rgb.size),"token_count":len(geometry)})
    save(out/"engineering.json",{"samples":artifacts,"probability_controls":toy,"optimizer_updates":0})

    with np.load(ARCHIVE/"trajectory.npz",allow_pickle=False) as source:
        np.testing.assert_array_equal(word_widths,source["bpe512_widths"])
        dev = [word_widths[row].astype(np.uint8) for row in group_arrays(source,"dev","clean")]
    assert len(dev)==20 and all(row.sum()==TARGET for row in dev)
    dev_n = np.asarray(list(map(len,dev)))
    dev_cap = np.asarray([np.isin(row,widths[singleton.astype(bool)]).sum()<=1 for row in dev])
    ownership = {row.tobytes() for row in dev}
    effects = {}
    for arm,suffix in models.items():
        measured = assess(draws[arm],bank,ownership,widths,singleton,fixed)
        lo,_,hi = measured["slots_q05_q50_q95"]
        matching = (dev_n>=lo)&(dev_n<=hi)
        scores = np.asarray([-suffix.log_probability(row)/(np.log(2)*TARGET) for row in dev])
        assert np.all(np.isfinite(scores))
        effects[arm] = scores
        blocks[arm].update({"draws":measured,"dev_positive_support":int(np.isfinite(scores).sum()),
            "dev_slots_central90_hit":int(matching.sum()),"dev_slots_outbound":[int(np.sum(dev_n<lo)),int(np.sum(dev_n>hi))],
            "dev_bits_mean":float(scores.mean()),"dev_bits":scores.tolist(),
            "dev_positive_support_under_cap_one":int(dev_cap.sum())})
    diff = effects["markov"]-effects["iid"]
    rng = np.random.default_rng(BOOT_SEED)
    keys = (rng.integers(0,2,size=(BOOTSTRAP,10,2))+2*np.arange(10)[None,:,None]).reshape(BOOTSTRAP,20)
    interval = np.quantile(diff[keys].mean(1),[.025,.975]).tolist()
    chosen = blocks["markov"]
    gates = {"held_out_bits":interval[1]<0,"novel":chosen["draws"]["novel"]/DRAWS>=.99,
             "slots":chosen["dev_slots_central90_hit"]>=14,"singleton_tail":chosen["risk"]["excluded_mass_with_cap_one"]<=.05}
    save(out/"report.json",{"arms":blocks,"conditional_bits_markov_minus_iid":float(diff.mean()),
        "paired_ci95":interval,"draw_seed":DRAW_SEED,"boot_seed":BOOT_SEED,"bootstrap_draws":BOOTSTRAP,
        "dev_token_counts":dev_n.tolist(),"fixed_content_by_width":offsets,"decision_gates":gates,
        "engineering_rgb8":len(artifacts),"promotion":all(gates.values())})
    print("Width prior",gates,"bits/byte",float(diff.mean()),interval,flush=True)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",required=True,type=Path)
    args = cli.parse_args()
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    args.out.mkdir(parents=True,exist_ok=False)
    run(args.out)
