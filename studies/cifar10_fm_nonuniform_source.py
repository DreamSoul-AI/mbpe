"""Compare three full-support source laws under the same discrete BPE-80 flow."""

from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import psutil
import torch
from torch.nn import functional as F

import cifar10_fm_byte_weight as prior
import cifar10_fm_sample_shards as shards


ROOT = Path("tmp/2026-12-10-cifar-bpe-nonuniform")
SEEDS = (291203, 291204)
ARMS = ("uniform", "width", "empirical")
SIZE = 1280
flow, read, save, sha = prior.flow, prior.read, prior.save, prior.sha
CPU = torch.device("cpu")
JITTER_OFFSET = 173120000


def fields(words, fit):
    widths = np.asarray(list(map(len, words)))
    counts = np.bincount(np.concatenate(fit), minlength=SIZE)
    order = np.lexsort((np.arange(SIZE), widths))
    weights = counts + .5
    probability = weights / weights.sum()
    start, where = 0, 0.
    cdf = {key: np.empty(SIZE) for key in ARMS[1:]}
    for n in np.unique(widths):
        ids = order[widths[order] == n]
        w = weights[ids]
        size = len(ids)
        stop = start + size
        boundary = where + w.sum() / weights.sum() if stop < SIZE else 1.
        cdf["empirical"][start:stop] = where + (boundary - where) * np.cumsum(w) / w.sum()
        cdf["width"][start:stop] = where + (boundary - where) * np.arange(1, size + 1) / size
        for row in cdf.values():
            row[stop-1] = boundary
        start, where = stop, boundary
    q = {"uniform": np.ones(SIZE) / SIZE, **{k: np.empty(SIZE) for k in cdf}}
    for key, values in cdf.items():
        q[key][order] = np.diff(np.r_[0., values])
    assert all((v > 0).all() and np.isclose(v.sum(), 1.) for v in q.values())
    np.testing.assert_allclose(q["empirical"], probability, atol=2e-16, rtol=0)
    return widths, counts, order, cdf, q


class Source:
    def __init__(self, arm, order, cdf, widths, rare):
        self.arm = arm
        self.order, self.widths, self.rare = map(torch.from_numpy, (order, widths, rare))
        self.cdf = torch.from_numpy(cdf[arm]) if arm != "uniform" else None
        self.trace, self.initial = [], []
        self.initial_clock = None
        self.seconds = 0.

    def sample(self, raw, seed):
        start = perf_counter()
        if self.cdf is None:
            result = raw
        else:
            rng = torch.Generator(device=CPU).manual_seed(seed + JITTER_OFFSET)
            jitter = torch.rand(raw.shape, dtype=torch.float64, generator=rng)
            u = ((raw + jitter) / SIZE).clamp(max=np.nextafter(1., 0.))
            result = self.order[torch.searchsorted(self.cdf, u)]
        self.seconds += perf_counter() - start
        return result

    def transition(self, clean, time, classes, rng):
        assert classes == SIZE and clean.device == CPU
        raw = torch.randint(classes, clean.shape, generator=rng, device=CPU)
        keep = torch.rand(clean.shape, generator=rng, device=CPU) < time[:, None]
        noise = self.sample(raw, rng.initial_seed())
        active = clean != -100
        replace = active & ~keep
        self.trace.append({"seed": rng.initial_seed(), "time": time.tolist(), "active": int(active.sum()),
                           "replace": int(replace.sum()), "rare_replace": int(self.rare[noise[replace]].sum()),
                           "actual_mismatches": int(((noise != clean) & replace).sum()),
                           "keep_sha": prior.width.digest(keep), "noise_width_sha": prior.width.digest(self.widths[noise]),
                           "noise_sha": prior.width.digest(noise), "raw_sha": prior.width.digest(raw)})
        return torch.where(keep, clean, noise)

    def randint(self, high, size, *, generator, device):
        assert high == SIZE and torch.device(device) == CPU and len(size) == 1
        assert not self.initial, "The generation wrapper must receive one initial source call per identity"
        raw = torch.randint(high, size, generator=generator, device=device)
        result = self.sample(raw, generator.initial_seed())
        self.initial.append(result)
        self.initial_clock = prior.width.digest(generator.get_state())
        return result

    def __getattr__(self, name):
        return getattr(torch, name)


def control_tests(width, counts, order, cdf, q, rare):
    width_law = {arm: np.bincount(width, weights=values) for arm, values in q.items()}
    np.testing.assert_allclose(width_law["width"], width_law["empirical"], atol=1e-14, rtol=0)
    rare_mass = {arm: float(v[rare].sum()) for arm, v in q.items()}
    tv = float(np.abs(width_law["uniform"] - width_law["empirical"]).sum() / 2)
    drop = rare_mass["width"] - rare_mass["empirical"]
    raw = torch.randint(SIZE, (200_000,), generator=torch.Generator().manual_seed(291210903))
    trials = {arm: Source(arm, order, cdf, width, rare).sample(raw, 291210904).numpy() for arm in ARMS}
    np.testing.assert_array_equal(width[trials["width"]], width[trials["empirical"]])
    tests = {arm: float(rare[ids].mean()) for arm, ids in trials.items()}
    assert all(abs(tests[arm] - rare_mass[arm]) <= .005 for arm in ARMS)
    target = torch.arange(24).reshape(2, 12)
    for t in (0., .5, 1.):
        original = torch.Generator().manual_seed(291210905)
        clocks = [torch.Generator().manual_seed(291210905) for _ in ARMS]
        time = torch.full((2,), t)
        results = [Source(arm, order, cdf, width, rare).transition(target, time, SIZE, rng)
                   for arm, rng in zip(ARMS, clocks, strict=True)]
        assert torch.equal(results[0], flow.pilot.transition(target, time, SIZE, original))
        assert all(torch.equal(original.get_state(), g.get_state()) for g in clocks)
        assert np.array_equal(width[results[1]], width[results[2]])
        if t == 1:
            assert all(torch.equal(target, v) for v in results)
    for arm in ARMS:
        source = q[arm]
        for y in (0, 257, 703):
            delta = np.eye(1, SIZE, y).ravel()
            for i in range(16):
                t, next_t = i/16, (i+1)/16
                a = 1 / (16-i)
                before = (1-t)*source+t*delta
                after = (1-next_t)*source+next_t*delta
                np.testing.assert_allclose((1-a)*before+a*delta, after, atol=1e-15, rtol=0)
    return {"rare_mass": rare_mass, "sample_rare_mass": tests, "width_tv": tv,
            "rare_types": int(rare.sum()), "rare_drop_at_same_width": drop,
            "passes": drop >= .10 and tv >= .03,
            "empirical_width_control_token_tv": float(np.abs(q["empirical"] - q["width"]).sum()/2),
            "token_tv_by_width": {int(n): float(np.abs(q["empirical"][width==n]-q["width"][width==n]).sum()/2) for n in np.unique(width)}, "width_mass": {s: p.tolist() for s,p in width_law.items()},
            "mean_width": {k:float(p @ width) for k,p in q.items()}, "fit_tokens": int(counts.sum())}


class AfterInitialForward(Exception):
    pass


@torch.inference_mode()
def initial_forward(model, words, identity, source):
    def first(x, time, active):
        assert len(source.initial) == 1 and time.tolist() == [0.] and active.all()
        assert torch.equal(x[0], source.initial[0])
        scores = model(x, time, active)
        assert scores.shape == (1, SIZE, identity["bpe_length"]) and torch.isfinite(scores).all()
        raise AfterInitialForward

    def endpoint(*unused):
        raise AssertionError("The initial-forward probe entered the endpoint")

    try:
        with patch.object(shards, "torch", source):
            shards.generate(first, words, None, [identity], endpoint=endpoint)
    except AfterInitialForward:
        pass
    else:
        raise AssertionError("No initial model forward captured")
    initial = source.initial[0]
    return {**identity, "initial_bytes": int(source.widths[initial].sum()), "source_seconds": source.seconds,
           "initial_rare": int(source.rare[initial].sum()), "clock_sha256": source.initial_clock,
           "initial_sha256": prior.width.digest(initial),
           "width_sha256": prior.width.digest(source.widths[initial])}, initial.numpy()


@torch.inference_mode()
def probe(words, fit, schedule, identities, frozen, source_args):
    started = perf_counter()
    records, arrays = {}, {}
    dictionary = sha(prior.panels.CODEC / "fit80-bpe.json")
    for k, seed in enumerate(SEEDS):
        old, digest = prior.checkpoint(seed, frozen, dictionary)
        model = flow.pilot.Endpoint(SIZE)
        model.load_state_dict(old["model"], strict=True)
        fit_calls, gen_calls = [], {}
        for b,pair in enumerate(schedule[:2]):
            y = torch.full((2, max(len(fit[i]) for i in pair)), -100, dtype=torch.long)
            for j,i in enumerate(pair):
                y[j,:len(fit[i])] = torch.from_numpy(fit[i].astype(np.int64))
            for p,t in enumerate((2/16,8/16,15/16)):
                arms = {}
                time = torch.full((2,), t)
                active = y != -100
                for arm in ARMS:
                    src = Source(arm, *source_args)
                    rng = torch.Generator().manual_seed(291211000+4000*k+10*p+b)
                    with patch.object(flow.pilot, "transition", src.transition):
                        x = flow.pilot.transition(y, time, SIZE, rng)
                    model_out = model(x,time,active)
                    loss = F.cross_entropy(model_out,y)
                    assert model_out.shape==(2,SIZE,y.shape[-1]) and torch.isfinite(loss)
                    arms[arm] = {**src.trace[0], "shape":list(model_out.shape), "source_seconds":src.seconds,
                                 "noise_clock_sha":prior.width.digest(rng.get_state()),"loss_smoke":loss.item()}
                for key in ("noise_clock_sha","raw_sha","keep_sha","time","replace","active"):
                    assert len({str(row[key]) for row in arms.values()})==1
                assert arms["width"]["noise_width_sha"]==arms["empirical"]["noise_width_sha"]
                fit_calls.append({"pair":pair.tolist(),"arms":arms})
        for arm in ARMS:
            gen_calls[arm] = []
            for i, identity in enumerate(identities):
                row, ids = initial_forward(model.eval(),words,identity,Source(arm,*source_args))
                arrays[f"{seed}_{arm}_{i:02d}"]=ids
                gen_calls[arm].append(row)
        for a,b,c in zip(*(gen_calls[arm] for arm in ARMS),strict=True):
            assert a["clock_sha256"]==b["clock_sha256"]==c["clock_sha256"]
            assert b["width_sha256"]==c["width_sha256"]
        records[seed] = {"checkpoint_sha":digest,"train_input_forwards_without_update":fit_calls,
                         "generation_t0_forwards_without_endpoint":gen_calls}
    return records,arrays,perf_counter()-started


def run(out):
    meta, words, streams, schedule = prior.width.packed_streams()
    fit = streams["fit","bpe"]
    receipt = prior.panels.SAMPLE_MANIFEST
    manifest = read(receipt)
    assert not manifest["reference_or_formal_outputs_loaded"] and manifest["steps"]==16 and manifest["batch"]==1
    assert manifest["reference"]["hashes"]==meta["dev_identities"]
    keys = [{key: r[key] for key in ("identity","flow_seed","constraint_seed","bpe_length")} for r in manifest["pairs"]]
    assert len(keys)==len({row["identity"] for row in keys})==12
    assert all(row["identity"].startswith("mbpe-") and "-dev-v1-" in row["identity"] for row in keys)
    assert all(row["bpe_length"] in set(map(len,fit)) for row in keys)
    width, counts, order, cdf, q = fields(words,fit)
    rare = (width>1)&(counts<=32)
    facts = control_tests(width,counts,order,cdf,q,rare)
    paths = [Path(__file__), ROOT/"protocol.md", prior.width.LEDGER, prior.panels.CODEC/"report.json", receipt,
             Path(prior.__file__), Path(flow.__file__), Path(shards.__file__)]
    paths.extend(p / name for p in prior.CHECKPOINTS.values() for name in ("bpe80-38.pt","protocol.json","report.json"))
    out.mkdir(parents=True,exist_ok=False)
    np.savez_compressed(out/"source.npz",width=width, counts=counts, order=order,rare=rare,
                        **{f"cdf_{k}":v for k,v in cdf.items()}, **{f"q_{k}":v for k,v in q.items()})
    save(out/"lock.json",{"facts":facts,"fit":meta["fit_identities"],"dev":meta["dev_identities"],"identity":keys,
         "sources":{str(p):sha(p) for p in paths},"law_sha256":sha(out/"source.npz"),"formal_data_read":False})
    cases,arrays,seconds = probe(words,fit,schedule,keys,meta["fit_identities"],(order,cdf,width,rare))
    np.savez_compressed(out/"initial-tokens.npz",**arrays)
    save(out/"report.json",{"lock_sha":sha(out/"lock.json"),"initial_tokens_sha":sha(out/"initial-tokens.npz"),
         "data":cases,"facts":facts,"formal_data_read":False,"new_training_updates":0,
         "full_generated_rgb8":0,"seconds":seconds})
    print("Source gate",facts["passes"],facts["rare_mass"],facts["mean_width"],flush=True)


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("--out",type=Path,required=True)
    args=cli.parse_args()
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    torch.set_num_threads(1)
    assert psutil.virtual_memory().available>=4*2**30
    run(args.out)
