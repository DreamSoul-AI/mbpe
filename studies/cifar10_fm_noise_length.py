"""Replay the normal flow corruption and measure reversible RGB scan drift."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import psutil
import torch

import cifar10_bpe_discrete_fm as pilot
import cifar10_discrete_fm_budget as flow
from cifar10_bpe_fit_exposure import encode, table
from cifar10_fm_cost_ledger import read, sha
from cifar10_lossless_vq_bpe import scan


ROOT = Path("tmp")
FULL = ROOT/"2026-12-02-cifar-bpe-fit80/verified"
PRIOR = ROOT/"2026-12-04-cifar-spatial512/run"
PREFIX = ROOT/"2026-12-02-cifar-bpe80-prefix/run/prefix-512.json"
GALLERY = ROOT/"2026-12-04-cifar-codec-drift"
PLAN = Path("docs/计划 Plan/研究专题 Research Topics/CIFAR-10 生成 Scaling Law.md")
ARMS = ("raw", "bpe512", "bpe80")
TIMES = (0., .25, .5, .75, 1.)
REPEATS, SEED, DRAW_SEED, DRAWS = 24, 291203600, 291203609, 3999
N, PRIMARY = 3072, 2
METRICS = (
    "end_delta", "abs_end_delta", "expanded_bytes", "exact_3072", "under_3072", "over_3072",
    "mean_abs_start_byte", "p95_abs_start_byte", "max_abs_start_byte", "start_mse",
    "retained_same_byte", "retained_same_pixel", "retained_outside", "retained_same_row",
    "replaced", "replacement_same_id", "replacement_same_width", "actual_width_change",
    "active_slots", "batch_paid_slots", "expected_end_delta", "expected_end_var",
    "expected_conditional_end_delta", "expected_conditional_end_var", "expected_start_mse",
    "delta_at_clean_quarter", "delta_at_clean_midpoint", "delta_at_clean_threequarters",
)
MID = {name:i for i,name in enumerate(METRICS)}


def write(path, obj):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(obj, stream, indent=2, allow_nan=False)


def digest(array):
    return sha256(array.tobytes()).hexdigest()


def build_inputs():
    fit, _, roles = flow.roles.image_roles(load_diagnostic=False)
    lock = read(PRIOR/"fit-lock.json")
    full = FULL/"fit80-bpe.json"
    assert roles["fit"] == lock["fit"] == read(FULL/"report.json")["fit_identity"]
    assert roles["seen_diagnostic"] == lock["expected_development"]
    assert sha(full) == read(FULL/"report.json")["fit80_sha256"]
    assert sha(PREFIX) == lock["baseline_sha256"]
    assert len(set(roles["fit"] + roles["seen_diagnostic"])) == 100
    gallery = read(GALLERY/"audit/independent.json")
    assert not gallery["formal_reference_images_read"] and not gallery["sealed_images_read"]
    assert roles["seen_diagnostic"] == gallery["independent_hwc_sha256"] == read(GALLERY/"run/manifest.json")["ref_keys"]
    panel_path = GALLERY/"run/panel.npz"
    assert sha(panel_path) == gallery["panel_sha256"]
    with np.load(panel_path, allow_pickle=False) as panel:
        dev, labels = panel["truth"], panel["labels"]
    assert [digest(rgb) for rgb in dev] == roles["seen_diagnostic"]
    assert labels.tolist() == np.repeat(np.arange(10), 2).tolist()
    assert all(digest(pilot.pixels(row)) == key for row,key in zip(fit,roles["fit"],strict=True))
    data = {"fit":fit, "dev":scan(dev.transpose(0,3,1,2))}
    books = {"bpe512":table(PREFIX), "bpe80":table(full)}
    streams = {role:{"raw":list(rows), **{arm:encode(book,rows) for arm,book in books.items()}}
               for role,rows in data.items()}
    vocab_width = {"raw":np.ones(256,dtype=int),
                   **{arm:np.asarray(list(map(len,book[1]))) for arm,book in books.items()}}
    assert [len(vocab_width[arm]) for arm in ARMS] == [256,768,1280]
    sources = [PREFIX,full,PRIOR/"fit-lock.json",panel_path,Path(pilot.__file__),Path(flow.__file__),Path(__file__),PLAN]
    return streams, vocab_width, roles, {str(path):sha(path) for path in sources}


def draw(clean, time, classes, rng):
    shadow = torch.Generator().set_state(rng.get_state())
    changed = pilot.transition(clean,time,classes,rng)
    noise = torch.randint(classes,clean.shape,generator=shadow)
    keep = torch.rand(clean.shape,generator=shadow) < time[:,None]
    assert torch.equal(changed, torch.where(keep,clean,noise))
    assert torch.equal(rng.get_state(),shadow.get_state())
    return changed.numpy(), keep.numpy()


def make_batch(rows, group):
    clean = torch.full((2,max(len(rows[i]) for i in group)),-100,dtype=torch.long)
    for slot,index in enumerate(group):
        clean[slot,:len(rows[index])] = torch.as_tensor(rows[index],dtype=torch.long)
    return clean


def moments(clean, q, mu, sigma2, replaced):
    gap = mu-clean
    mean = q*gap
    var = q*sigma2+q*(1-q)*gap**2
    prefixes = np.r_[0.,np.cumsum(mean)[:-1]]
    prefix_var = np.r_[0.,np.cumsum(var)[:-1]]
    return (float(mean.sum()),float(var.sum()),float(gap[replaced].sum()),
            float(replaced.sum()*sigma2),float((prefix_var+prefixes**2).mean()))


def metric(clean, changed, keep, widths, t, paid, pixel, *, matched=False):
    src, dst = widths[clean], widths[changed]
    assert int(src.sum()) == N and np.array_equal(clean[keep],changed[keep])
    delta = np.r_[0,np.cumsum(dst-src)]
    disp = delta[:-1]
    end = int(delta[-1])
    retained = np.repeat(keep, src)
    positions = np.flatnonzero(retained)
    landed = positions+np.repeat(disp,src)[retained]
    in_view = (landed>=0)&(landed<N)
    same = landed == positions
    same_pixel = np.zeros(len(landed),dtype=bool)
    same_row = np.zeros(len(landed),dtype=bool)
    same_pixel[in_view] = pixel[positions[in_view]] == pixel[landed[in_view]]
    same_row[in_view] = pixel[positions[in_view]]//32 == pixel[landed[in_view]]//32
    anchors = [bool(len(landed)) and float(x.mean()) for x in (same,same_pixel,~in_view,same_row)]
    if not len(landed):
        anchors = [np.nan]*4
    replaced = ~keep
    cuts = np.searchsorted(np.cumsum(src),[768,1536,2304],side="right")
    absolute = np.abs(disp)
    positional = (int(replaced.sum()),int((replaced&(clean==changed)).sum()),
                  int((replaced&(src==dst)).sum()),int((src!=dst).sum()),len(clean),paid)
    theory = (0.,)*5 if matched else moments(src,1-t,widths.mean(),widths.var(),replaced)
    output = [end,abs(end),N+end,end==0,end<0,end>0,absolute.mean(),np.quantile(absolute,.95),
              absolute.max(),np.mean(disp**2),*anchors,*positional,
              *theory,*disp[cuts]]
    assert len(output) == len(METRICS)
    return output


def width_matching(clean, changed, keep, widths, groups, rng):
    result = changed.copy()
    replace_again = (~keep)&(widths[clean]!=widths[changed])
    for width in np.unique(widths[clean[replace_again]]):
        positions = np.flatnonzero(replace_again & (widths[clean]==width))
        allowed = groups[int(width)]
        result[positions] = allowed[rng.integers(len(allowed),size=len(positions))]
    assert np.array_equal(widths[clean],widths[result])
    return result


def observe(rows, widths, role_num, arm_num, pixel, actual=False):
    groups = {int(w):np.flatnonzero(widths==w) for w in np.unique(widths)}
    repeats = 1 if actual else REPEATS
    times = (None,) if actual else TIMES
    records = np.empty((len(times),repeats,len(rows),len(METRICS)),dtype=np.float64)
    oracle = None if actual else np.empty((repeats,len(rows),len(METRICS)),dtype=np.float64)
    trace = [None]*len(rows)
    fit_group = [next_group for _,next_group in zip(range(len(rows)//2),flow.groups(len(rows)))] if actual else np.arange(len(rows)).reshape(-1,2)
    if actual:
        torch_rng = torch.Generator().manual_seed(flow.SEED+1)
    hist = np.zeros((len(times),widths.max()+1,widths.max()+1),dtype=np.int64)
    for batch,group in enumerate(fit_group):
        clean = make_batch(rows,group)
        paid = clean.numel()
        for repeat in range(repeats):
            seed = SEED + role_num*100000 + batch*REPEATS + repeat
            for it,t in enumerate(times):
                if actual:
                    time = torch.rand(2,generator=torch_rng)
                    rng = torch_rng
                else:
                    time = torch.full((2,),t)
                    rng = torch.Generator().manual_seed(seed)
                changed, keep = draw(clean,time,len(widths),rng)
                for slot,index in enumerate(group):
                    ids = rows[index]
                    noisy = changed[slot,:len(ids)]
                    marks = keep[slot,:len(ids)]
                    moment = float(time[slot])
                    records[it,repeat,index] = metric(ids,noisy,marks,widths,moment,paid,pixel)
                    np.add.at(hist[it],(widths[ids[~marks]],widths[noisy[~marks]]),1)
                    if not actual and it == PRIMARY:
                        rand = np.random.default_rng(np.random.SeedSequence([seed,arm_num,slot,5]))
                        matched = width_matching(ids,noisy,marks,widths,groups,rand)
                        oracle[repeat,index] = metric(ids,matched,marks,widths,moment,paid,pixel,matched=True)
                        if repeat == 0:
                            trace[index] = (ids,noisy,marks,matched,moment)
                    elif actual:
                        trace[index] = (ids,noisy,marks, np.empty(0,dtype=np.uint16),moment)
    assert all(x is not None for x in trace)
    return records,oracle,hist,trace,fit_group


def probability_log_at(clean, widths, t, target=N):
    """Move the requested coefficient to the center before taking a DFT."""
    support, count = np.unique(widths,return_counts=True)
    clean_width, multiplicity = np.unique(clean,return_counts=True)
    low, high = len(clean)*support[[0,-1]]
    if t == 1. or low == high:
        return (0. if clean.sum()==target else -np.inf), 0.
    if not low <= target <= high:
        return -np.inf, -np.inf
    prob = (1-t)*count[None,:]/len(widths)+t*(clean_width[:,None]==support[None,:])
    log_prob = np.log(prob)
    if target in (low,high):
        result = float(multiplicity@log_prob[:,0 if target==low else -1])
        return result,result

    def normalized(theta):
        log_weights = log_prob+theta*support
        shift = log_weights.max(1)
        weights = np.exp(log_weights-shift[:,None])
        normalizers = weights.sum(1)
        return weights/normalizers[:,None],shift+np.log(normalizers)

    left,right = -32.,32.
    for _ in range(54):
        theta = (left+right)/2
        tilted, log_norm = normalized(theta)
        total_mean = float(multiplicity@(tilted@support))
        if total_mean < target:
            left = theta
        else:
            right = theta
    assert abs(total_mean-target)<1e-6
    points = 1 << int(high).bit_length()
    product = np.ones(points//2+1,dtype=np.complex128)
    for pmf,m in zip(tilted,multiplicity,strict=True):
        polynomial = np.zeros(int(support[-1])+1)
        polynomial[support] = pmf
        product *= np.fft.rfft(polynomial,points)**int(m)
    distribution = np.fft.irfft(product,points)
    mass = float(distribution[target])
    assert 1e-10 < mass <= 1.+1e-12 and abs(distribution.sum()-1)<1e-10
    bound = float(multiplicity@log_norm-theta*target)
    return bound+float(np.log(min(mass,1.))),bound


def self_check():
    q = .5
    widths = np.array([1,2],dtype=int)
    clean = np.array([1,2],dtype=int)
    uniform = np.array([.5,.5])
    first = (1-q)*np.array([1.,0.])+q*uniform
    second = (1-q)*np.array([0.,1.])+q*uniform
    exact = np.convolve(first,second)
    for target, mass in enumerate(exact,2):
        assert abs(np.exp(probability_log_at(clean,widths,1-q,target)[0])-mass)<1e-12
    n = 500
    remote_tail = probability_log_at(np.ones(n,dtype=int),widths,0.,n+5)[0]
    import math
    assert abs(remote_tail-(math.log(math.comb(n,5))-n*math.log(2)))<1e-10


def mean(values):
    finite = np.isfinite(values)
    counts = finite.sum(axis=0)
    return np.divide(np.nansum(values,axis=0),counts,out=np.full(values.shape[1:],np.nan),where=counts!=0)


def paired_summary(records, classes):
    rng = np.random.default_rng(DRAW_SEED)
    inds = np.concatenate([rng.choice(x,(DRAWS,len(x))) for c in np.unique(classes)
                           for x in [np.flatnonzero(classes==c)]],axis=1)
    by_image = mean(records)
    centers = mean(by_image)
    answer = {}
    for i,key in enumerate(METRICS):
        column = by_image[:,i]
        if np.isfinite(column).all():
            ci = np.quantile(column[inds].mean(1),[.025,.975]).tolist()
        else:
            ci = None
        answer[key] = {"mean":float(centers[i]) if np.isfinite(centers[i]) else None,"ci95":ci}
    return answer


def trace_arrays(prefix, trace, store):
    for name,index in (("clean",0),("noisy",1),("keep",2),("oracle",3)):
        dtype = bool if name=="keep" else "<u2"
        store[f"{prefix}_{name}"] = np.concatenate([row[index] for row in trace]).astype(dtype)
    store[f"{prefix}_lengths"] = np.asarray([len(row[0]) for row in trace],dtype="<u2")
    store[f"{prefix}_time"] = np.asarray([row[-1] for row in trace],dtype=np.float32)


def tail_stats(values):
    highest = float(values.max())
    return {"mean_log10":(highest+float(np.log(np.exp(values-highest).mean())))/float(np.log(10)),
            "max_log10":highest/float(np.log(10)),"min_log10":float(values.min())/float(np.log(10))}


def tails_from(archive, out):
    self_check()
    original = read(archive/"report.json")
    trace = archive/"trajectory.npz"
    assert original["protocol_sha256"]==sha(archive/"protocol.json") and original["trajectory_sha256"]==sha(trace)
    panels = {}
    with np.load(trace,allow_pickle=False) as data:
        for role in ("fit","dev"):
            for arm in ARMS:
                widths = data[f"{arm}_widths"]
                lengths = data[f"{role}_{arm}_lengths"]
                ids = np.split(data[f"{role}_{arm}_clean"],np.cumsum(lengths)[:-1])
                assert np.all(data[f"{role}_{arm}_time"]==.5)
                result = np.asarray([probability_log_at(widths[row],widths,.5) for row in ids])
                assert np.all(np.isfinite(result)) and np.all(result[:,0]<=result[:,1]+1e-10)
                panels[f"{role}_{arm}"] = {"result":tail_stats(result[:,0]),"upper":tail_stats(result[:,1]),
                    "per_image_log10":(result[:,0]/np.log(10)).tolist(),
                    "per_image_upper_log10":(result[:,1]/np.log(10)).tolist()}
    write(out/"report.json",{"archive_sha256":sha(trace),"source_sha256":sha(Path(__file__)),
                              "boundary_probability":panels,"source_images_read":False})
    print("Stable log10 mean boundary probability",{key:row["result"]["mean_log10"] for key,row in panels.items()},flush=True)


def run(out):
    self_check()
    streams,widths,roles,assets = build_inputs()
    pixels = scan(np.repeat(np.arange(1024).reshape(1,1,32,32),3,axis=1))[0]
    snap = out/"frozen-plan.md"
    snap.write_bytes(PLAN.read_bytes())
    protocol = {"fit":roles["fit"],"dev":roles["seen_diagnostic"],"assets":assets,"plan_sha256":sha(snap),
        "times":TIMES,"repeats":REPEATS,"seed":SEED,"bootstrap_seed":DRAW_SEED,"bootstrap_draws":DRAWS,
        "metrics":METRICS,"classes":{a:len(widths[a]) for a in ARMS},"actual_training_cpu_seed":flow.SEED+1,
        "formal_or_sealed_read":False,"gpu":False,"updates":0}
    write(out/"protocol.json",protocol)
    compact, trajectory, report = {}, {}, {}
    for role_num,(role,panel) in enumerate(streams.items()):
        classes = np.repeat(np.arange(10),len(panel["raw"])//10)
        output, fixed, conditional = {}, {}, {}
        for arm_num,arm in enumerate(ARMS):
            rows, variants = panel[arm], widths[arm]
            trajectory[f"{arm}_widths"] = variants
            d,o,h,trace,_ = observe(rows,variants,role_num,arm_num,pixels)
            compact[f"{role}_{arm}_draws"] = d
            compact[f"{role}_{arm}_oracle"] = o
            compact[f"{role}_{arm}_width_transition"] = h
            trace_arrays(f"{role}_{arm}",trace,trajectory)
            exact = np.asarray([probability_log_at(variants[row],variants,.5)[0] for row in rows])
            compact[f"{role}_{arm}_exact_eos_log10"] = exact/np.log(10)
            assert np.all(o[...,MID["end_delta"]]==0) and np.all(o[...,MID["mean_abs_start_byte"]]==0)
            np.testing.assert_array_equal(o[...,MID["replaced"]],d[PRIMARY,...,MID["replaced"]])
            assert np.all(o[...,MID["retained_same_byte"]]==1.)
            if arm == "raw":
                assert np.all(d[...,MID["end_delta"]]==0.) and np.all(d[...,MID["mean_abs_start_byte"]]==0.)
                np.testing.assert_array_equal(o,d[PRIMARY])
            fixed[arm] = d
            unconditional = d[PRIMARY,...,MID["end_delta"]]
            realized_var = unconditional.var(axis=0,ddof=1).mean()
            row_var = d[PRIMARY,0,:,MID["expected_end_var"]]
            cond_residual = (unconditional-d[PRIMARY,...,MID["expected_conditional_end_delta"]])
            conditional[arm] = {"exact_3072_log10":tail_stats(exact),
                "within_image_end_variance":float(realized_var),"expected_end_variance":float(row_var.mean()),
                "empirical_conditional_mean_residual":float(cond_residual.mean()),
                "variance_of_residual":float(np.mean(cond_residual**2)),
                "expected_conditional_variance":float(d[PRIMARY,...,MID["expected_conditional_end_var"]].mean())}
            output[arm] = {"by_time":{str(t):paired_summary(d[it],classes) for it,t in enumerate(TIMES)},
                           "oracle_05":paired_summary(o,classes),"width_mean":float(variants.mean()),
                           "width_variance":float(variants.var()),"exact_and_conditional_05":conditional[arm]}
            if role == "fit":
                real,_,real_hist,real_trace,groups = observe(rows,variants,role_num,arm_num,pixels,actual=True)
                compact[f"actual_{arm}_draws"] = real
                compact[f"actual_{arm}_hist"] = real_hist
                trajectory["actual_batches"] = np.asarray(groups)
                trace_arrays(f"actual_{arm}",real_trace,trajectory)
                output[arm]["actual_schedule"] = paired_summary(real[0],classes)
        for arm in ("bpe512","bpe80"):
            output[arm]["paired_05_minus_raw"] = paired_summary(fixed[arm][PRIMARY]-fixed["raw"][PRIMARY],classes)
        report[role] = output
    main = report["dev"]
    gate = {a:main[a]["by_time"]["0.5"]["exact_3072"]["ci95"][1]<.5 and
               main[a]["by_time"]["0.5"]["mean_abs_start_byte"]["ci95"][0]>3
            for a in ("bpe512","bpe80")}
    np.savez_compressed(out/"metrics.npz",**compact)
    np.savez_compressed(out/"trajectory.npz",**trajectory)
    write(out/"report.json",{"panels":report,"gate":gate,"protocol_sha256":sha(out/"protocol.json"),
                              "metrics_sha256":sha(out/"metrics.npz"),"trajectory_sha256":sha(out/"trajectory.npz")})
    print("Drift gates",gate, "development 0.5 EOS",
          {a:main[a]["by_time"]["0.5"]["exact_3072"] for a in ARMS},flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",type=Path,required=True)
    cli.add_argument("--tails-from",type=Path)
    args = cli.parse_args()
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    args.out.mkdir(parents=True,exist_ok=False)
    if args.tails_from is None:
        run(args.out)
    else:
        tails_from(args.tails_from,args.out)
