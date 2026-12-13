"""Audit the terminal byte-length condition on fixed discrete-flow logits."""

import argparse
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np
import psutil
import torch
from torch import nn

from cifar10_fm_bpe80_shard_check import FIT80, IDS, SEEDS, context, table
from cifar10_fm_sample_shards import generate, load, pilot, read, sha

ARCHIVE = Path("tmp/2026-12-03-cifar-bpe80-shard-ready/run")
OFFSETS = (0, 1, 3, 5)
TARGET = pilot.SIZE


def prepare(logits, widths, active):
    if logits.ndim != 2 or logits.shape[1] != len(widths) or not 0 < active <= len(logits):
        raise ValueError("Invalid active endpoint shape")
    if widths.ndim != 1 or not np.issubdtype(widths.dtype, np.integer) or (widths < 1).any():
        raise ValueError("Word widths must be positive integers")
    logp = np.array(logits[:active], dtype=np.float64)
    if np.isnan(logp).any() or np.isposinf(logp).any() or not np.isfinite(logp).any(axis=1).all():
        raise ValueError("An active row has invalid or empty mass")
    logp -= np.logaddexp.reduce(logp, axis=1, keepdims=True)
    lens, index = np.unique(widths, return_inverse=True)
    grouped = np.column_stack([np.logaddexp.reduce(logp[:, index == i], axis=1)
                               for i in range(len(lens))])
    return logp, grouped, lens, index


def suffix(grouped, extra_width, extra_target):
    """Log mass at [position, excess bytes beyond one minimum per remaining slot]."""
    n = len(grouped)
    if not 0 <= extra_target <= n * int(extra_width[-1]):
        raise ValueError("Requested length has zero mass")
    dp = np.full((n + 1, extra_target + 1), -np.inf)
    dp[-1, 0] = 0
    for i in range(n - 1, -1, -1):
        for w, logp in zip(extra_width, grouped[i], strict=True):
            if w <= extra_target and np.isfinite(logp):
                target = dp[i, w:]
                np.logaddexp(target, logp + dp[i + 1, :extra_target + 1 - w], out=target)
    if not np.isfinite(dp[0, extra_target]):
        raise ValueError("Requested length has zero mass")
    return dp


def exact_sample(logp, extra_word, dp, extra_total, seed):
    rng = np.random.default_rng(seed)
    ids = np.empty(len(logp), dtype=np.int64)
    for i, row in enumerate(logp):
        left = extra_total - extra_word
        reaches = dp[i + 1, left.clip(min=0)]
        weight = row + np.where(left >= 0, reaches, -np.inf)
        cdf = np.exp(weight - weight.max()).cumsum()
        k = np.searchsorted(cdf, rng.random() * cdf[-1], side="right")
        ids[i] = k
        extra_total -= int(extra_word[k])
    assert extra_total == 0
    return ids


def path_stats(ids, logp, grouped, lens, inv, reach, dp, target):
    """Evaluate both normalized laws at one actual path, including local total variation."""
    n = len(ids)
    base = inv[ids]
    width = lens[base]
    remaining = int(target)
    terms = np.empty((n, 4), dtype=np.float64)
    for i, k in enumerate(ids):
        rest = n - i - 1
        next_bytes = remaining - lens
        next_extra = next_bytes - rest*lens[0]
        old_possible = (next_bytes >= 0) & reach[rest, next_bytes.clip(min=0)]
        after = np.where(next_extra >= 0, dp[i + 1, next_extra.clip(min=0)], -np.inf)
        exact_groups = grouped[i] + after
        old_groups = np.where(old_possible, grouped[i], -np.inf)
        exact_norm = np.logaddexp.reduce(exact_groups)
        old_norm = np.logaddexp.reduce(old_groups)
        slot_exact = logp[i, k] + after[base[i]] - exact_norm
        slot_old = logp[i, k] - old_norm
        tv = .5*np.abs(np.exp(exact_groups-exact_norm) - np.exp(old_groups-old_norm)).sum()
        terms[i] = (logp[i, k], slot_exact, slot_old, tv)
        remaining -= int(width[i])
    assert remaining == 0 and np.isfinite(terms).all()
    logz = dp[0, target-n*lens[0]]
    np.testing.assert_allclose(terms[:,1].sum(), terms[:,0].sum()-logz, rtol=0, atol=1e-7)
    groups = np.array_split(np.arange(n), 4)
    result = {"unconditioned_nll": float(-terms[:,0].sum()),
              "exact_nll": float(-terms[:,1].sum()), "reach_nll": float(-terms[:,2].sum()),
              "tv_mean": float(terms[:,3].mean()),
              "tv_quarters": [float(terms[g,3].mean()) for g in groups],
              "mean_span_quarters": [float(width[g].mean()) for g in groups],
              "cumulative_bytes_quarters": [int(width[:g[-1]+1].sum()) for g in groups]}
    return result, terms


def self_check():
    widths = np.array([1,2,2])
    active = np.log([[.5,.2,.3],[.9,.04,.06]])
    scores = np.vstack((active, np.full(3, np.nan)))
    p, group, lens, inv = prepare(scores, widths, 2)
    np.testing.assert_allclose(p, prepare(active,widths,2)[0], atol=0, rtol=0)
    dp = suffix(group, lens-1, 1)
    paths = [seq for seq in product(range(3), repeat=2) if sum(widths[i] for i in seq)==3]
    unconstrained = np.array([np.exp(sum(p[i,k] for i,k in enumerate(s))) for s in paths])
    boot = []
    for seq in paths:
        first, second = seq
        after = dp[1, 2-widths[first]]
        first_mass = np.exp(p[0,first]+after-dp[0,1])
        final_len = group[1, inv[second]]
        boot.append(first_mass*np.exp(p[1,second]-final_len))
    np.testing.assert_allclose(boot, unconstrained/unconstrained.sum(), atol=1e-15, rtol=0)
    np.testing.assert_allclose(sum(boot), 1., atol=1e-15, rtol=0)
    np.testing.assert_allclose([sum(boot[:2]), np.exp(p[0,0])], [.1, .5], atol=1e-15, rtol=0)
    for values, total in ((np.full_like(group, -np.inf),1),(group,3)):
        try:
            suffix(values,lens-1,total)
        except ValueError:
            continue
        raise AssertionError("An impossible condition was accepted")
    return {"fixed_length_probability": float(np.exp(dp[0,1])),
            "exact_first_width_one": float(sum(boot[:2])), "reach_first_width_one": .5,
            "padding_rows_ignored": True, "zero_mass_rejected": True}


class Capture(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model
        self.last = None
        self.calls = 0

    def forward(self, state, time, active):
        logits = self.model(state, time, active)
        self.calls += 1
        if self.calls == pilot.STEPS:
            assert torch.all(time == (pilot.STEPS - 1)/pilot.STEPS)
            assert len(state) == 1 and active.all()
            self.last = logits[0].T.contiguous().cpu().numpy().copy()
        return logits


def decode(words, ids):
    raw = pilot.pixel_rows(words, ids)
    rgb = pilot.pixels(raw)
    np.testing.assert_array_equal(pilot.baseline.roles.vq.scan(rgb.transpose(2,0,1)[None])[0], raw)
    return rgb


def compare_sample(directory, model, words, reach, identity, archived):
    meta, old_ids, old_free, old_rgb = load(archived, identity)
    assert meta["failure"] is None
    captured = Capture(model)
    timings = {}
    row = generate(captured, words, reach, [identity], timings=timings)[0]
    assert row[0] == {"failure":None,"free_bytes":meta["free_bytes"]}
    for a, b in zip(row[1:], (old_ids,old_free,old_rgb), strict=True):
        np.testing.assert_array_equal(a,b)
    scores = captured.last
    n = len(old_ids)
    assert captured.calls == 16 and scores.shape == (n,len(words))
    path = directory/"logits.npy"
    np.save(path,scores,allow_pickle=False)
    widths = np.asarray(list(map(len,words)))
    t0 = perf_counter()
    logp, group, lens, inv = prepare(scores,widths,n)
    build = perf_counter()
    extra = TARGET - n*int(lens[0])
    dp = suffix(group, lens-lens[0], extra)
    build_seconds = perf_counter()-build
    np.testing.assert_allclose(np.exp(group).sum(1), 1., rtol=0, atol=1e-12)
    control = reach is None
    if control:
        assert n == TARGET and np.all(widths == 1)
        np.testing.assert_allclose(dp[0,0], 0., rtol=0, atol=2e-10)
        reach = np.zeros((n+1,n+1), dtype=bool)
        np.fill_diagonal(reach, True)
    trials = []
    for offset in (0,) if control else OFFSETS:
        seed = identity["constraint_seed"] + offset
        tick = perf_counter()
        old = pilot.feasible_sample(scores,widths,reach,seed)
        reach_seconds = perf_counter()-tick
        tick = perf_counter()
        exact = exact_sample(logp,widths-lens[0],dp,extra,seed)
        exact_seconds = perf_counter()-tick
        old_rgb_trial, new_rgb = decode(words,old), decode(words,exact)
        before, old_stats = path_stats(old,logp,group,lens,inv,reach,dp,TARGET)
        after, exact_stats = path_stats(exact,logp,group,lens,inv,reach,dp,TARGET)
        if control:
            np.testing.assert_array_equal(old,exact)
            np.testing.assert_allclose(old_stats[:,3],0.,atol=1e-13,rtol=0)
        if offset == 0:
            if not control:
                np.testing.assert_array_equal(old,old_ids)
            np.savez_compressed(directory/"paired.npz", original_ids=old_ids, free=old_free,
                reach_ids=old, exact_ids=exact, reach_rgb=old_rgb_trial, exact_rgb=new_rgb, original_rgb=old_rgb,
                reach_step_statistics=old_stats, exact_step_statistics=exact_stats)
        trials.append({"offset": offset,"seed":seed,"reach":before,"exact":after,
                       "reach_draw_s":reach_seconds,"exact_draw_s":exact_seconds,
                       "different_token_fraction":float((old != exact).mean()),
                       "different_rgb_byte_fraction":float((old_rgb_trial != new_rgb).mean()),
                       "rgb_byte_mae":float(np.abs(old_rgb_trial.astype(np.int16)-new_rgb).mean()),
                       "conditioned_byte_count":TARGET})
    return {"identity":identity,"archive_sha256":sha(archived),"logits_sha256":sha(path),
            "paired_sha256":sha(directory/"paired.npz"),"shape":list(scores.shape),
            "free_bytes":meta["free_bytes"],"flow_s":timings["flow_s"],
            "posterior_setup_s":build-t0,"dp_s":build_seconds,
            "condition_log_probability":float(dp[0,extra]),
            "distinct_widths":lens.tolist(),"dp_shape":list(dp.shape),"dp_bytes":dp.nbytes,
            "logits_bytes":scores.nbytes,"logp_bytes":logp.nbytes,"grouped_bytes":group.nbytes,
            "extra_target":int(extra),"identity_replayed_exactly":True,"trials":trials}


def run(out):
    write = pilot.baseline.roles.source.write_result
    write(out/"self-check.json",self_check())
    lock_path = ARCHIVE/"manifest.json"
    locked = read(lock_path)
    assert locked["batch"] == 1 and locked["steps"] == pilot.STEPS == 16 and locked["smoke_ids"] == list(IDS)
    digest = sha(lock_path)
    vocab = FIT80/"fit80-bpe.json"
    assert sha(vocab) == locked["vocab_sha256"]
    _, words, _, _ = table(vocab)
    widths = np.asarray(list(map(len,words)))
    archived_slots = locked["slots"]
    assert {(s["seed"],s["arm"]) for s in archived_slots} == {(seed,arm) for seed in SEEDS for arm in ("raw","bpe80")}
    locked["identities_by_seed"] = {k: [rows[i] for i in IDS] for k,rows in locked["identities_by_seed"].items()}
    rows = {}
    for slot in archived_slots:
        name = f"{slot['seed']}-{slot['arm']}"
        weight = Path(slot["path"])
        assert sha(weight) == slot["sha256"] and sha(weight.parent/"protocol.json") == slot["protocol_sha256"]
        identities, model, selected, reach = context(slot,locked,digest,words)
        for i in IDS:
            key = f"{name}-{i}"
            directory = out/key
            directory.mkdir()
            rows[key] = compare_sample(directory,model,selected,reach,identities[i],ARCHIVE/name/f"{i}.npz")
            write(directory/"receipt.json",rows[key])
            print(key, rows[key]["condition_log_probability"],rows[key]["trials"][0]["reach"]["tv_quarters"],flush=True)
    bpe = [row for row in rows.values() if row["identity"]["arm"] == "bpe80"]
    raw = [row for row in rows.values() if row["identity"]["arm"] == "raw"]
    hits = sum(row["trials"][0]["reach"]["tv_quarters"][-1] > .02 for row in bpe)
    process = psutil.Process().memory_info()
    assert sha(lock_path) == digest and len(bpe) == len(raw) == 6
    note = "compared only existing engineering ids; no source pixels or reference accessed"
    write(out/"report.json",{"archive_manifest_sha256":digest,"vocab_sha256":sha(vocab),
         "implementation_sha256":sha(Path(__file__)),"torch_version":torch.__version__,
         "bpe_identities":len(bpe),"raw_identities":len(raw),"terminal_draws_per_bpe":len(OFFSETS),
         "bpe_tail_tv_gate_hits":hits,"recommend_predeclared_sensitivity":hits >= 4,
         "process_peak_working_set_bytes":process.peak_wset,"note":note,"results":rows})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--cpu", type=int, required=True)
    p.add_argument("--self-check", action="store_true")
    args = p.parse_args()
    psutil.Process().cpu_affinity([args.cpu])
    pilot.baseline.roles.source.history.configure_cpu()
    if args.self_check:
        print(self_check())
    else:
        run(args.out)
