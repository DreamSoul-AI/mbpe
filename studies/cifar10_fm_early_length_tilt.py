"""Soft expected-length control on actual early refreshes of a frozen BPE-80 flow."""
from argparse import ArgumentParser
from hashlib import sha256
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np
import psutil
import torch
from torch import nn

import cifar10_fm_endpoint24 as source
import cifar10_fm_endpoint_conditional as exact
from cifar10_bpe80_rank5_tail import tail
from cifar10_fm_cost_ledger import read, sha
from cifar10_fm_sample_shards import generate


ROOT = Path("tmp/2026-12-08-cifar-early-length-tilt")
OLD = Path("tmp/2026-12-04-cifar-endpoint24/run")
SEEDS = (291203,291204)
ARMS = {"zero":0,"toward":1,"away":-1}
STEPS = (2,5,8)
FRACTION = .25
CAP = .35
ITERATIONS = 38


def digest(a):
    return sha256(a.tobytes()).hexdigest()


def mass_expectation(logp, widths, coefficient, fixed):
    tilted = logp + coefficient*(widths-widths[0])
    tilted -= np.logaddexp.reduce(tilted,axis=1,keepdims=True)
    return float(fixed + (np.exp(tilted)@widths).sum())


def solve(logp, widths, fixed, direction):
    if direction not in ARMS.values() or logp.ndim != 2 or logp.shape[1] != len(widths):
        raise ValueError("Invalid tilt configuration")
    available = np.isfinite(logp)
    if len(widths) == 0 or not available.any(1).all() or np.isnan(logp).any() or np.isposinf(logp).any():
        raise ValueError("The refresh distributions do not have valid support")
    if (widths[1:] <= widths[:-1]).any() or (widths < 1).any():
        raise ValueError("Width support must be positive and sorted")
    lo = fixed+int(np.where(available,widths,widths[-1]).min(1).sum())
    hi = fixed+int(np.where(available,widths,widths[0]).max(1).sum())
    baseline = mass_expectation(logp,widths,0,fixed)
    requested = baseline + direction*FRACTION*(exact.TARGET-baseline)
    expected_floor = mass_expectation(logp,widths,-CAP,fixed)
    expected_ceil = mass_expectation(logp,widths,CAP,fixed)
    clipped = float(np.clip(requested,expected_floor,expected_ceil))
    coefficient = 0.
    if direction and hi > lo and abs(clipped-baseline) > 1e-12:
        left,right = -CAP,CAP
        for _ in range(ITERATIONS):
            middle = (left+right)/2
            if mass_expectation(logp,widths,middle,fixed) < clipped:
                left = middle
            else:
                right = middle
        coefficient = (left+right)/2
    achieved = mass_expectation(logp,widths,coefficient,fixed)
    assert abs(achieved-clipped) <= 2e-6
    assert abs(coefficient) <= CAP and (achieved-baseline)*(requested-baseline) >= -1e-10
    if direction == 1:
        assert abs(achieved-exact.TARGET) <= abs(baseline-exact.TARGET)+2e-6
    return {"lambda":coefficient,"fixed_bytes":fixed,"physical_min":lo,"physical_max":hi,
            "unreachable_exact_in_range":not lo<=exact.TARGET<=hi,"original_mean":baseline,
            "requested_mean":requested,"bounded_mean":clipped,"solved_mean":achieved,
            "capped":abs(clipped-requested)>1e-9,"lowest_finite_expectation":expected_floor,
            "highest_finite_expectation":expected_ceil}


def preflight():
    widths = np.array([1,2,4])
    logits = np.log(np.array([[.45,.3,.25],[.2,.2,.6],[.7,.1,.2]]))
    fixed = 3067
    p = np.exp(logits)
    candidates = list(product(range(3),repeat=3))
    draws = {}
    for key, direction in ARMS.items():
        proof = solve(logits,widths,fixed,direction)
        weights = np.array([np.prod(p[np.arange(3),c])*np.exp(proof["lambda"]*widths[list(c)].sum())
                            for c in candidates])
        lengths = np.array([fixed+widths[list(c)].sum() for c in candidates])
        direct = np.average(lengths,weights=weights)
        assert abs(direct-proof["solved_mean"]) < 1e-10
        draws[key] = proof
    assert draws["toward"]["lambda"] < 0 < draws["away"]["lambda"]
    forced = solve(np.array([[0.,-np.inf,-np.inf],[-np.inf,0.,-np.inf]]),widths,3000,1)
    empty = solve(np.empty((0,3)),widths,3100,1)
    high = solve(logits,widths,4000,1)
    assert forced["lambda"] == empty["lambda"] == 0
    assert high["unreachable_exact_in_range"] and high["capped"] and high["lambda"] < 0
    return {"toy_enumerated":draws,"empty":empty,"constant":forced,"unreachable":high}


class RefreshProbe(nn.Module):
    """Mirror the real request RNG, altering only the live scores seen by that request."""
    def __init__(self, model, widths, item, direction):
        super().__init__()
        self.model = model
        self.widths = widths
        self.support = np.unique(widths)
        self.direction = direction
        self.states, self.masks, self.progress = [], [], []
        self.groups = {}
        self.rng = torch.Generator().manual_seed(item["flow_seed"])
        self.expected = torch.randint(len(widths),(item["bpe_length"],),generator=self.rng)

    def forward(self, state, time, active):
        step = len(self.states)
        assert state.shape == (1,len(self.expected)) and active.all() and float(time[0]) == step/16
        torch.testing.assert_close(state[0],self.expected,atol=0,rtol=0)
        ids = state[0].numpy().copy()
        start = perf_counter()
        scores = self.model(state,time,active)
        model_s = perf_counter()-start
        vocab_scores = scores[0].T
        refresh = torch.rand(len(ids),generator=self.rng) < 1/(16-step)
        active_mask = refresh.numpy().copy()
        start = perf_counter()
        picked = vocab_scores[refresh]
        prior_bytes = int(self.widths[ids].sum())
        row = {"step":step,"bytes_before":prior_bytes,"refreshed":int(refresh.sum()),"model_s":model_s}
        if step in STEPS:
            group_start = perf_counter()
            if len(picked):
                _,grouped,support,_ = exact.prepare(picked.numpy(),self.widths,len(picked))
                np.testing.assert_array_equal(support,self.support)
            else:
                grouped = np.empty((0,len(self.support)))
            group_s = perf_counter()-group_start
            fixed = int(self.widths[ids[~active_mask]].sum())
            solve_start = perf_counter()
            proof = solve(grouped,self.support,fixed,self.direction)
            solve_s = perf_counter()-solve_start
            apply_start = perf_counter()
            if proof["lambda"]:
                bias = torch.as_tensor(proof["lambda"]*self.widths,dtype=picked.dtype)
                picked += bias
                vocab_scores[refresh] = picked
            apply_s = perf_counter()-apply_start
            row.update(proof,group_s=group_s,solve_s=solve_s,apply_s=apply_s)
            self.groups[step] = grouped
        if len(picked):
            self.expected[refresh] = torch.multinomial(picked.softmax(1),1,generator=self.rng).ravel()
        row.update(mirror_s=perf_counter()-start, bytes_after=int(self.widths[self.expected.numpy()].sum()),
                   rng_sha256=digest(self.rng.get_state().numpy()), mask_sha256=digest(active_mask))
        self.progress.append(row)
        self.states.append(ids)
        self.masks.append(active_mask)
        return scores


def finish(words, widths):
    def endpoint(logits, free, item, _timings):
        t0 = perf_counter()
        logp, grouped, support, _ = exact.prepare(logits,widths,len(free))
        left = exact.TARGET-len(free)*int(support[0])
        dp = exact.suffix(grouped,support-support[0],left)
        ids = exact.exact_sample(logp,widths-support[0],dp,left,item["constraint_seed"])
        rgb = exact.decode(words,ids)
        return {"logits":logits.copy(),"terminal_group":grouped,"ids":ids,"free":free,"rgb":rgb,
                "log_mass":float(dp[0,left]),"exact_s":perf_counter()-t0}
    return endpoint


def inputs(out):
    old_manifest = read(OLD/"manifest.json")
    assert not old_manifest["official_manifest_accessed"] and not old_manifest["reference_loaded"]
    words, _, vocab_sha, prior_lengths_sha = source.vocab_and_lengths()
    assert old_manifest["vocabulary_sha256"] == vocab_sha
    assert old_manifest["fitting_lengths_sha256"] == prior_lengths_sha
    old_shards = {seed:read(OLD/f"shard-{seed}.json") for seed in SEEDS}
    chosen = {k:v for k,v in old_manifest["rows"].items() if v["training_seed"] in SEEDS}
    for seed in SEEDS:
        assert sorted(v["slot"] for v in chosen.values() if v["training_seed"]==seed) == list(range(6))
    files = {str(p):sha(p) for p in (Path(__file__),ROOT/"protocol.md",OLD/"manifest.json",
             exact.FIT80/"fit80-bpe.json",Path(generate.__code__.co_filename),Path(exact.suffix.__code__.co_filename))}
    rows = []
    for label, r in chosen.items():
        receipt = old_shards[r["training_seed"]]["records"][label]
        original = OLD/"objects"/f"{label}.npz"
        assert receipt["status"] in ("complete","reused") and receipt["sha256"] == sha(original)
        assert old_shards[r["training_seed"]]["manifest_sha256"] == sha(OLD/"manifest.json")
        rows.append({"identity":label,"bpe_length":r["bpe_length"],"flow_seed":r["flow_seed"],
                     "constraint_seed":r["endpoint_seeds"][0],"training_seed":r["training_seed"],
                     "retain_logits":r["slot"]==0,"old_sha256":receipt["sha256"],"old_path":str(original)})
    plan = {"rows":rows,"model":{str(seed):old_manifest["checkpoints"][str(seed)] for seed in SEEDS},
            "bindings":files,"steps":list(STEPS),"arms":ARMS,"fraction":FRACTION,"lambda_cap":CAP,
            "formal_reference_read":False}
    source.save_json(out/"manifest.json",plan)
    return words, old_manifest, plan


def zero_replay(item, result, states):
    old = Path(item["old_path"])
    assert sha(old) == item["old_sha256"]
    with np.load(old,allow_pickle=False) as z:
        for a,b in ((result["logits"],z["logits"]),(states[0],z["initial"]),(states[15],z["before_end"]),
                    (result["ids"],z["ids"][1,0]),(result["rgb"],z["rgb"][1,0])):
            np.testing.assert_array_equal(a,b)


@torch.inference_mode()
def run(out):
    out.mkdir(parents=True,exist_ok=False)
    (out/"objects").mkdir()
    source.save_json(out/"preflight.json",preflight())
    words, previous, plan = inputs(out)
    widths = np.array(list(map(len,words)),dtype=np.int64)
    endpoint = finish(words,widths)
    models = {seed:source.load_fixed(plan["model"][str(seed)],previous,seed) for seed in SEEDS}
    receipt = []
    for item in plan["rows"]:
        rows = {}
        zero = None
        for arm,direction in ARMS.items():
            start = perf_counter()
            row = {"identity":item["identity"],"training_seed":item["training_seed"],"arm":arm,"failure":None}
            try:
                probe = RefreshProbe(models[item["training_seed"]],widths,item,direction)
                result, = generate(probe,words,None,[item],endpoint=endpoint,device="cpu")
                assert isinstance(result,dict)
                elapsed = perf_counter()-start
                np.testing.assert_array_equal(result["free"],probe.expected.numpy())
                assert len(probe.states)==16 and len(probe.groups)==len(STEPS) and probe.masks[-1].all()
                stochastic = (probe.states[0].tobytes(), [r["rng_sha256"] for r in probe.progress],np.stack(probe.masks))
                if arm == "zero":
                    zero_replay(item,result,probe.states)
                    zero = stochastic
                else:
                    assert zero is not None and stochastic[:2] == zero[:2]
                    np.testing.assert_array_equal(stochastic[2],zero[2])
                if arm == "zero":
                    assert all(p["lambda"] == 0 for p in probe.progress if p["step"] in STEPS)
                ids,rgb = result["ids"],result["rgb"]
                assert rgb.dtype==np.uint8 and rgb.shape==(32,32,3)
                y,x,c = np.indices((32,32,3))
                addr = 12*(16*(y//2)+x//2)+6*(y%2)+3*(x%2)+c
                raw = np.frombuffer(b"".join(words[i] for i in ids),dtype=np.uint8)
                assert raw.size==exact.TARGET
                np.testing.assert_array_equal(raw[addr],rgb)
                path = out/"objects"/f"{item['identity']}-{arm}.npz"
                payload = {"states":np.stack(probe.states),"refresh":np.stack(probe.masks),
                           "final_group":result["terminal_group"],"group_widths":probe.support,
                           "free_ids":result["free"],"exact_ids":ids,"rgb":rgb,"width_table":widths,
                           **{f"group_{p:02d}":g for p,g in probe.groups.items()}}
                if item["retain_logits"]:
                    payload["terminal_logits"] = result["logits"]
                with path.open("xb") as dst:
                    np.savez_compressed(dst,**payload)
                row.update(path=str(path),sha256=sha(path),rgb_sha256=digest(rgb),
                           terminal_logits_sha256=digest(result["logits"]),neglog_legal=-result["log_mass"],
                           free_bytes=int(widths[result["free"]].sum()),exact_bytes=int(raw.size),
                           exact_tail=tail(words,ids),steps=probe.progress,seconds=elapsed,exact_s=result["exact_s"],
                           zero_anchor_checked=arm=="zero")
            except (ValueError,RuntimeError,AssertionError) as exc:
                row.update(failure=f"{type(exc).__name__}: {exc}",seconds=perf_counter()-start)
            rows[arm] = row
            print(item["identity"],arm,row["failure"],row.get("neglog_legal"),flush=True)
        source.save_json(out/f"{item['identity']}.json",rows)
        receipt.append(rows)
    source.save_json(out/"samples.json",{"rows":receipt,"expected_requests":len(plan["rows"])*len(ARMS)})


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    a = p.parse_args()
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    torch.set_num_threads(1)
    run(a.out)
