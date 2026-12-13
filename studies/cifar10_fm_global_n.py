"""Separate whole-image token count from local width transitions."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import psutil
import torch

from cifar10_bpe_fit_exposure import table
from cifar10_fm_cost_ledger import read, sha
from cifar10_fm_length_template import ARCHIVE, PLAN, VOCAB, WidthSupport, decode, group_arrays, pilot, sample, save
from cifar10_fm_width_markov import PRIOR, assess


OLD = Path("tmp/2026-12-07-cifar-width-markov/run")
TARGET, DRAWS, BOOTSTRAP = 3072, 1024, 3999
COUNT_SEED, WIDTH_SEED, BOOT_SEED, RGB_SEED = 291207201, 291207202, 291207203, 291207204


def advance(destination, previous, logp, shifts, single, one_more=None):
    destination.fill(-np.inf)
    for j,shift in enumerate(shifts):
        tail = one_more if single[j] else previous
        if tail is None:
            continue
        count = min(len(tail),len(destination)-int(shift))
        if count>0:
            block = destination[shift:shift+count]
            np.logaddexp(block,tail[:count,j,None]+logp[:,j],out=block)


class JointSuffix:
    """Log mass of exactly n tokens and B-n additional bytes."""

    def __init__(self, widths, p, target, single):
        self.widths = np.asarray(widths,dtype=np.int64)
        self.k, self.target = len(self.widths),target
        self.shifts = self.widths-1
        self.logp = np.full_like(p,-np.inf,dtype=np.float64)
        np.log(p,out=self.logp,where=p>0)
        if (target<1 or len(self.widths)<1 or np.any(self.widths<1)
                or np.any(np.diff(self.widths)<=0) or p.shape!=(self.k+1,self.k)
                or np.any(p<0) or not np.allclose(p.sum(1),1.,rtol=0,atol=1e-12)
                or single.shape!=(self.k,) or single.dtype!=bool):
            raise ValueError("Invalid fixed-count width chain")
        n = np.arange(target+1)
        self.rows = np.minimum(target-n,self.shifts.max()*n)+1
        self.offsets = np.r_[0,np.cumsum(self.rows)]
        self._data = np.empty((self.offsets[-1], self.k+1),dtype=np.float64)
        self._data[0] = 0.
        self.z = np.full(target+1,-np.inf)
        self.cap = np.full((2,target+1),-np.inf)
        cap0,cap1 = np.zeros((1,self.k+1)),np.zeros((1,self.k+1))
        none = np.zeros(self.k,dtype=bool)
        for n in range(1,target+1):
            past = self._data[self.offsets[n-1]:self.offsets[n]]
            current = self._data[self.offsets[n]:self.offsets[n+1]]
            advance(current,past,self.logp,self.shifts,none)
            next0,next1 = np.empty_like(current),np.empty_like(current)
            advance(next0,cap0,self.logp,self.shifts,single)
            advance(next1,cap1,self.logp,self.shifts,single,one_more=cap0)
            extra = target-n
            if extra<len(current):
                self.z[n] = current[extra,self.k]
                self.cap[:,n] = (next0[extra,self.k],next1[extra,self.k])
            cap0,cap1 = next0,next1
        assert np.all(self.cap[0]<=self.cap[1]+1e-9) and np.all(self.cap[1]<=self.z+1e-9)

    def weights(self, n, extra, previous):
        if (np.any(n<1) or np.any(n>self.target) or np.any(extra<0)
                or np.any(extra>=self.rows[n]) or np.any(previous<0) or np.any(previous>self.k)):
            raise ValueError("Invalid remaining word/byte state")
        after = extra[:,None]-self.shifts
        limit = self.rows[n-1,None]
        valid = (after>=0)&(after<limit)
        indices = self.offsets[n-1,None]+np.clip(after,0,limit-1)
        result = self._data[indices,np.arange(self.k)]+self.logp[previous]
        result[~valid] = -np.inf
        return result

    def draw(self, counts, seed):
        counts = np.asarray(counts)
        if (counts.ndim!=1 or counts.dtype.kind not in "iu" or not len(counts) or
                counts.min()<1 or counts.max()>self.target or not np.isfinite(self.z[counts]).all()):
            raise ValueError("Requested word count has zero exact-length mass")
        n = counts.copy()
        extra = self.target-n
        previous = np.full(len(n),self.k,dtype=np.int64)
        rng = np.random.default_rng(seed)
        result = np.empty((len(n),int(counts.max())),dtype=np.uint8)
        for tick in range(result.shape[1]):
            use = np.flatnonzero(n>0)
            logweights = self.weights(n[use],extra[use],previous[use])
            peak = logweights.max(1)
            if not np.isfinite(peak).all():
                raise ValueError("Suffix state has zero mass")
            mass = np.exp(logweights-peak[:,None])
            cdf = mass.cumsum(1)
            cdf /= cdf[:,-1:]
            pick = np.count_nonzero(rng.random(len(use))[:,None]>=cdf,axis=1)
            if (pick>=self.k).any() or not np.all(mass[np.arange(len(use)),pick]>0):
                raise ArithmeticError("Sampled an invalid width")
            result[use,tick] = self.widths[pick]
            extra[use] -= self.shifts[pick]
            previous[use] = pick
            n[use] -= 1
        assert not n.any() and not extra.any()
        return [row[:length].copy() for row,length in zip(result,counts,strict=True)]

    def local_log_probability(self, row):
        row = np.asarray(row)
        n = len(row)
        if row.ndim!=1 or row.sum()!=self.target or not np.isin(row,self.widths).all():
            return -np.inf
        ids = self.widths.searchsorted(row)
        return float(self.logp[np.r_[self.k,ids[:-1]],ids].sum()-self.z[n])


def check_small():
    widths,p = np.array([1,2]),np.array([[.25,.75],[.60,.40],[.40,.60]])
    s = JointSuffix(widths,p,4,np.array([False,True]))
    weights = {(1,1,1,1):.4*.25**3,(1,1,2):.4*.25*.75,(1,2,1):.4*.75*.60,
               (2,1,1):.6*.60*.25,(2,2):.6*.40}
    totals = {n:sum(m for path,m in weights.items() if len(path)==n) for n in (2,3,4)}
    for path,m in weights.items():
        n = len(path)
        np.testing.assert_allclose(np.exp(s.z[n]),totals[n],rtol=0,atol=1e-14)
        np.testing.assert_allclose(np.exp(s.local_log_probability(path)),m/totals[n],rtol=0,atol=1e-14)
        r,previous,density = 4,s.k,1.
        for i,width in enumerate(path):
            left = n-i
            terms = s.weights(np.array([left]),np.array([r-left]),np.array([previous]))[0]
            density *= np.exp(terms[width-1]-np.logaddexp.reduce(terms))
            previous,r = width-1,r-width
        np.testing.assert_allclose(density,m/totals[n],rtol=0,atol=1e-14)
    assert s.cap[1,2]==-np.inf and np.exp(s.cap[1,3])==np.exp(s.z[3])
    assert set(tuple(row) for row in s.draw(np.repeat([2,3,4],100),3))==set(weights)
    try:
        s.draw([1],7)
    except ValueError:
        pass
    else:
        raise AssertionError("Impossible count accepted")
    impossible = JointSuffix(np.array([2,4]),p,3,np.array([False,True]))
    assert not np.isfinite(impossible.z).any()
    return {"legal_sequences":len(weights),"zero_count_and_zero_total_refused":True,"cap_checked":True}


def count_prior(fit, z):
    grid = np.arange(len(z))
    lo,hi = np.quantile(fit,[.25,.75])
    bandwidth = max(1.,.9*min(float(fit.std(ddof=1)),float((hi-lo)/1.34))*len(fit)**(-.2))
    kernels = -.5*((grid[None,:]-fit[:,None])/bandwidth)**2
    kernels[:,~np.isfinite(z)] = -np.inf
    kernels -= np.logaddexp.reduce(kernels,axis=1)[:,None]
    logmix = np.logaddexp.reduce(kernels,axis=0)-np.log(len(fit))
    assert abs(np.logaddexp.reduce(logmix))<1e-12
    return logmix, bandwidth


def count_metrics(logp, candidates):
    p = np.exp(logp)
    assert abs(p.sum()-1.)<1e-10
    cdf = p.cumsum()
    interval = cdf.searchsorted([.05,.95])
    center = float(p@np.arange(len(p)))
    spread = float(np.sqrt(p@(np.arange(len(p))-center)**2))
    return {"interval90":interval.tolist(),"center":center,"sd":spread,"matches":int(
        ((candidates>=interval[0])&(candidates<=interval[1])).sum()),"support":int(np.isfinite(logp).sum())}


def run(out):
    toy = check_small()
    old_protocol, old_result = read(OLD/"protocol.json"),read(OLD/"report.json")
    prior = read(PRIOR/"protocol.json")
    assert old_protocol["bank_sha256"]==prior["bank_sha256"]==sha(PRIOR/"bank.npz")
    assert old_protocol["vocab_sha256"]==sha(VOCAB) and old_protocol["weights_sha256"]==sha(PRIOR/"test-weights.pt")
    assert old_protocol["trajectory_sha256"]==sha(ARCHIVE/"trajectory.npz") and not old_protocol["formal_or_sealed_read"]
    assert prior["fit"]==old_protocol["training_role_hashes"] and prior["expected_dev"]==old_protocol["dev_role_hashes"]
    assert len(set(prior["fit"]+prior["expected_dev"]))==100
    with np.load(PRIOR/"bank.npz",allow_pickle=False) as data:
        fit_n = data["lengths"]
        bank = np.split(data["widths"],np.cumsum(fit_n)[:-1])
    assert len(fit_n)==len(prior["fit"])==80
    widths = np.asarray(old_protocol["widths"])
    p = np.asarray(old_protocol["transitions_with_start_last"]["markov"])
    book = table(VOCAB)
    word_width = np.asarray(list(map(len,book[1])))
    np.testing.assert_array_equal(widths,np.unique(word_width))
    fixed = np.asarray([len(row["fixed_offsets"]) for row in old_result["fixed_content_by_width"]])
    single = np.asarray([np.count_nonzero(word_width==w)==1 for w in widths])
    assert fixed[single].tolist()==[24] and not fixed[~single].any()
    suffix_start = perf_counter()
    s = JointSuffix(widths,p,TARGET,single)
    logq,h = count_prior(fit_n,s.z)
    root_mass = np.logaddexp.reduce(s.z)
    old = old_result["arms"]["markov"]
    assert abs(np.exp(root_mass)-old["risk"]["hit_mass"])<1e-10
    table_s = perf_counter()-suffix_start
    c = np.cumsum(np.exp(logq))
    c[np.flatnonzero(np.isfinite(logq))[-1]:] = 1.
    actual_n = np.searchsorted(c,np.random.default_rng(COUNT_SEED).random(DRAWS),side="right")
    cap0,cap1 = np.full_like(logq,-np.inf),np.full_like(logq,-np.inf)
    feasible = np.isfinite(s.z)
    cap0[feasible] = logq[feasible]+s.cap[0,feasible]-s.z[feasible]
    cap1[feasible] = logq[feasible]+s.cap[1,feasible]-s.z[feasible]
    cap_z = float(np.logaddexp.reduce(cap1))
    excluded_n = np.flatnonzero(feasible&~np.isfinite(cap1))
    frozen = out/"frozen-plan.md"
    frozen.write_bytes(PLAN.read_bytes())
    protocol = {"source_sha256":sha(Path(__file__)),"plan_sha256":sha(frozen),"bank_sha256":sha(PRIOR/"bank.npz"),
        "baseline_protocol_sha256":sha(OLD/"protocol.json"),"baseline_report_sha256":sha(OLD/"report.json"),
        "trajectory_sha256":old_protocol["trajectory_sha256"],"vocab_sha256":sha(VOCAB),
        "fit_count_sha256":sha(PRIOR/"protocol.json"),"fit_num":len(fit_n),"smoothing_h":h,
        "target_bytes":TARGET,"count_seed":COUNT_SEED,"width_seed":WIDTH_SEED,"rgb_seed":RGB_SEED,"draws":DRAWS,
        "boot_seed":BOOT_SEED,"formal_or_sealed_read":False}
    save(out/"protocol.json",protocol)
    draw_start = perf_counter()
    paths = s.draw(actual_n,WIDTH_SEED)
    sample_s = perf_counter()-draw_start
    assert all(len(row)==n and row.sum()==TARGET for row,n in zip(paths,actual_n,strict=True))
    np.savez_compressed(out/"templates.npz",widths=np.concatenate(paths),counts=actual_n)
    np.savez_compressed(out/"count-mass.npz",unrestricted_log_joint=s.z,global_count_log=logq,
                        local_cap0_log=s.cap[0],local_cap1_log=s.cap[1],joint_cap1_count_log=cap1)
    support = WidthSupport(word_width)
    model = pilot.Endpoint(len(word_width)).eval()
    model.load_state_dict(torch.load(PRIOR/"test-weights.pt",map_location="cpu",weights_only=True))
    order = np.argsort(actual_n,kind="stable")
    outputs = []
    for i,id_n in enumerate(order[[0,DRAWS//2,-1]]):
        geometry = paths[id_n]
        states,steps,elapsed = sample(model,support,geometry,RGB_SEED+i)
        assert states.shape==(17,len(geometry)) and np.all(word_width[states]==geometry[None,:])
        rgb = decode(book,states[-1])
        path = out/f"rgb-{i}.npz"
        np.savez_compressed(path,template=geometry,states=states,rgb=rgb)
        outputs.append({"draw_index":int(id_n),"slots":len(geometry),"sha256":sha(path),"path":path.name,
                        "steps":steps,"seconds":elapsed,"bytes":int(rgb.size)})
    save(out/"engineering.json",{"samples":outputs,"probability_controls":toy,"updates":0})

    with np.load(ARCHIVE/"trajectory.npz",allow_pickle=False) as data:
        dev = [word_width[row].astype(np.uint8) for row in group_arrays(data,"dev","clean")]
    dev_n = np.asarray(list(map(len,dev)))
    assert len(dev)==20 and all(row.sum()==TARGET for row in dev)
    original_count = s.z-root_mass
    dev_local = -np.asarray([s.local_log_probability(q) for q in dev])/(np.log(2)*TARGET)
    proposed = dev_local-logq[dev_n]/(np.log(2)*TARGET)
    baseline = dev_local-original_count[dev_n]/(np.log(2)*TARGET)
    np.testing.assert_allclose(baseline,old["dev_bits"],atol=1e-12,rtol=0)
    difference = proposed-baseline
    np.testing.assert_allclose(difference,(original_count[dev_n]-logq[dev_n])/(np.log(2)*TARGET),atol=1e-12,rtol=0)
    eligible = np.asarray([int(np.isin(row,widths[single]).sum())<=1 for row in dev])
    keys = (np.random.default_rng(BOOT_SEED).integers(0,2,size=(BOOTSTRAP,10,2))+
            2*np.arange(10)[None,:,None]).reshape(BOOTSTRAP,20)
    interval=np.quantile(difference[keys].mean(1),[.025,.975]).tolist()
    measured = assess(paths,bank,{row.tobytes() for row in dev},widths,single,fixed)
    lo,_,hi=measured["slots_q05_q50_q95"]
    sample_hits=int(((dev_n>=lo)&(dev_n<=hi)).sum())
    exact = count_metrics(logq,dev_n)
    risk = float(-np.expm1(cap_z))
    gates={"held_out_bits":interval[1]<0,"novel":measured["novel"]/DRAWS>=.99,
           "slots":sample_hits>=14,"singleton_tail":risk<=.05}
    save(out/"report.json",{"protocol_sha256":sha(out/"protocol.json"),"table_bytes":s._data.nbytes,
        "table_s":table_s,"draw_s":sample_s,"global_count_scale":h,"development":len(dev),
        "natural":{
            "exact_baseline":count_metrics(original_count,dev_n),"exact_global_n":exact,"global_draws":measured,
            "baseline_bits":float(baseline.mean()),"global_bits":float(proposed.mean()),"difference":float(difference.mean()),
            "paired_ci95":interval,"actual_coverage":sample_hits,
            "p_zero_singleton":float(np.exp(np.logaddexp.reduce(cap0))),"p_multiple_singletons":risk,
            "dev_bits_by_image":proposed.tolist(),"actual_dev_counts":dev_n.tolist()},
        "cap_sensitivity":{"retained_mass":float(np.exp(cap_z)),
            "exact_counts":count_metrics(cap1-cap_z,dev_n),"removed_feasible_n_count":len(excluded_n),
            "removed_feasible_n":excluded_n.tolist(),
            "lost_n_log10_mass":float(np.logaddexp.reduce(logq[excluded_n])/np.log(10)) if len(excluded_n) else None,
            "dev_geometry_support":int(eligible.sum()),
            "eligible_dev_bits":(proposed[eligible]+cap_z/(np.log(2)*TARGET)).tolist()},
        "decision_gates":gates,"promotion":all(gates.values()),"engineering_rgb8":len(outputs)})
    print("Global N",gates,"coverage",sample_hits,"singleton risk",risk,"bits",float(difference.mean()),interval,flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",type=Path,required=True)
    args=cli.parse_args()
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    args.out.mkdir(parents=True,exist_ok=False)
    run(args.out)
