"""Compare the actual noising and rollout states of a frozen dense BPE-80 flow."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np
import psutil
import torch
from torch import nn

import cifar10_fm_backbone_width as packed
import cifar10_fm_canonical_endpoint as old
import cifar10_fm_endpoint_conditional as length
from cifar10_fm_cost_ledger import read, sha
from cifar10_fm_endpoint24 import load_fixed, save_json
from cifar10_fm_sample_shards import generate


ROOT = Path("tmp/2026-12-08-cifar-rollout-state-shift")
OLD = Path("tmp/2026-12-04-cifar-canonical-endpoint/run")
STEPS = (2, 8, 15)
WINDOW = 128
SIZE = length.TARGET


def run_identity(label, row):
    return dict(identity=label, bpe_length=row["word_count"], flow_seed=row["flow_seed"],
                constraint_seed=row["paired_draws"][0])


def training_seed(role, index, old_rows):
    if role == "dev" and index in old_rows:
        return old_rows[index]["training_noise_seed"]
    digest = sha256(f"mbpe-rollout-state-shift-v1/{role}/{index}".encode()).digest()
    return (1 << 48) | int.from_bytes(digest[:6], "little")


def active_state(clean, t, seed):
    target = torch.from_numpy(clean.astype(np.int64))[None,:]
    rng = torch.Generator().manual_seed(seed)
    state = length.pilot.transition(target, torch.tensor([t]), 1280, rng)
    return state, torch.ones_like(state, dtype=torch.bool)


def coordinate_stats(ids, widths):
    w = widths[ids]
    if len(w) < 2:
        raise ValueError("The comparison requires at least two active positions")
    equal = ids[1:] == ids[:-1]
    edges = np.r_[0,np.flatnonzero(~equal)+1,len(ids)]
    complete = w[:(len(w)//WINDOW)*WINDOW].reshape(-1,WINDOW).mean(1)
    counts = np.bincount(w, minlength=int(widths.max())+1)
    return {"n": len(w), "bytes": int(w.sum()), "one": float((w == 1).mean()),
            "multi": float((w > 1).mean()), "long": float((w >= 4).mean()),
            "repeat": float(equal.mean()), "longest_run": int(np.diff(edges).max()),
            "window_mean_width_sd": float(complete.std()), "histogram": counts.tolist()}


def grouped_features(logits, widths):
    logp, grouped, support, _ = length.prepare(logits, widths, len(logits))
    p = np.exp(logp)
    group_p = np.exp(grouped)
    metrics = np.stack((group_p@support, np.exp(logp.max(1)), -(p*logp).sum(1),
                        group_p[:,support > 1].sum(1)), 1)
    return grouped, support, metrics


def log_mass(grouped, widths, wanted):
    if not len(grouped):
        return 0. if wanted == 0 else None
    minimum = len(grouped)*int(widths[0])
    maximum = len(grouped)*int(widths[-1])
    if not minimum <= wanted <= maximum:
        return None
    extra, position = widths-widths[0], wanted-minimum
    try:
        return float(length.suffix(grouped, extra, position)[0,position])
    except ValueError as exc:
        if str(exc) != "Requested length has zero mass":
            raise
        return None


METRICS = ("expected_output_width", "max_probability", "entropy", "output_multi_mass")


def snapshot(ids, logits, widths, refresh=None, include_arrays=False):
    geometry = coordinate_stats(ids, widths)
    grouped, support, confidence = grouped_features(logits, widths)
    row = {**geometry, **dict(zip(METRICS, confidence.mean(0).tolist(), strict=True)),
           "negative_log_legal_mass": None}
    mass = log_mass(grouped, support, SIZE)
    if mass is not None:
        row["negative_log_legal_mass"] = -mass
    if refresh is not None:
        refreshed = int(refresh.sum())
        fixed = int(widths[ids[~refresh]].sum())
        next_mass = log_mass(grouped[refresh], support, SIZE-fixed)
        row.update(refresh=refreshed, fixed_bytes=fixed, next_negative_log_legal_mass=None if next_mass is None else -next_mass)
    if include_arrays:
        return row, grouped, support, confidence
    return row


class Capture(nn.Module):
    """Observe normal rollout; independently advance a mirror RNG for the real masks."""
    def __init__(self, model, item):
        super().__init__()
        self.model = model
        self.rng = torch.Generator().manual_seed(item["flow_seed"])
        n = item["bpe_length"]
        self.expected = torch.randint(1280, (n,), generator=self.rng)
        self.states, self.masks, self.logits = [], [], {}

    def forward(self, state, time, active):
        step = len(self.states)
        assert state.shape[0] == 1 and active.all()
        torch.testing.assert_close(state[0], self.expected, atol=0, rtol=0)
        assert float(time[0]) == step/16
        self.states.append(state[0].numpy().copy())
        logits = self.model(state, time, active)
        live = logits[0].transpose(0,1)
        refresh = torch.rand(len(self.expected), generator=self.rng) < 1/(16-step)
        self.masks.append(refresh.numpy())
        if step in STEPS:
            self.logits[step] = live.contiguous().numpy().copy()
        if refresh.any():
            self.expected[refresh] = torch.multinomial(live[refresh].softmax(1),1,generator=self.rng).ravel()
        return logits


def binding(out):
    previous = read(OLD/"manifest.json")
    prev_report = read(OLD/"report.json")
    anchor = read(old.ANCHOR)
    data, words, streams, _ = packed.packed_streams()
    assert len(words) == 1280 and not previous["reference_loaded"] and not anchor["official_manifest_accessed"]
    assert previous["checkpoint"] == anchor["checkpoints"][str(old.SEED)]
    assert sha(old.ANCHOR) == previous["checkpoint_ancestor_manifest_sha256"]
    assert sha(length.FIT80/"fit80-bpe.json") == previous["vocabulary_sha256"]
    assert len(previous["rows"]) == len(prev_report["cases"]) == 8
    assert tuple(r["index"] for r in previous["rows"].values()) == old.INDICES
    old_rows = {}
    for (label,r), receipt in zip(previous["rows"].items(),prev_report["cases"],strict=True):
        assert r == receipt["identity"] and len(streams["dev","bpe"][r["index"]]) == r["word_count"]
        assert data["dev_identities"][r["index"]] == r["sha256"]
        checkpoint = OLD/"packets"/f"{label}.npz"
        assert sha(checkpoint) == receipt["packet_sha256"]
        old_rows[r["index"]] = r
    sources = (Path(__file__), ROOT/"protocol.md", OLD/"manifest.json", OLD/"report.json",
               old.ANCHOR, packed.LEDGER, length.FIT80/"fit80-bpe.json", Path(previous["checkpoint"]["path"]),
               Path(generate.__code__.co_filename), Path(length.pilot.transition.__code__.co_filename))
    save_json(out/"manifest.json", {"sources": {str(p):sha(p) for p in sources}, "old_rows": previous["rows"],
              "checkpoint": previous["checkpoint"], "phases": list(STEPS), "window": WINDOW,
              "fit": data["fit_identities"], "dev": data["dev_identities"], "formal_reference_read": False})
    return previous, anchor, streams, words, old_rows


def verify_old_and_decode(label, old_capture, self_capture, result, words, widths, case):
    status, native, free, rgb = result
    assert not status["failure"] and len(self_capture.states) == len(self_capture.masks) == 16
    np.testing.assert_array_equal(free, self_capture.expected.numpy())
    np.testing.assert_array_equal(old_capture["self_initial"], self_capture.states[0])
    np.testing.assert_array_equal(old_capture["self_preterminal"], self_capture.states[-1])
    np.testing.assert_array_equal(old_capture["self_logits"], self_capture.logits[15])
    np.testing.assert_array_equal(old_capture["self_reach"][0], native)
    logp, grouped, lens, _ = length.prepare(self_capture.logits[15],widths,len(native))
    target = SIZE-len(native)*lens[0]
    dp = length.suffix(grouped,lens-lens[0],target)
    exact = length.exact_sample(logp,widths-lens[0],dp,target,case["paired_draws"][0])
    np.testing.assert_array_equal(old_capture["self_exact"][0], exact)
    exact_rgb = length.decode(words,exact)
    y,x,c = np.indices((32,32,3))
    address = 12*(16*(y//2)+x//2) + 6*(y%2) + 3*(x%2) + c
    for ids,pixels in ((native,rgb),(exact,exact_rgb)):
        payload = b"".join(words[int(i)] for i in ids)
        assert len(payload) == SIZE and pixels.dtype == np.uint8 and pixels.shape == (32,32,3), label
        np.testing.assert_array_equal(np.frombuffer(payload,dtype=np.uint8)[address],pixels)
    return native,exact,free,rgb,exact_rgb


def save_arrays(path, **arrays):
    with path.open("xb") as f:
        np.savez_compressed(f, **arrays)


@torch.inference_mode()
def capture(out):
    out.mkdir(parents=True, exist_ok=False)
    (out/"objects").mkdir()
    old_panel, anchor, streams, words, old_rows = binding(out)
    model = load_fixed(old_panel["checkpoint"],anchor,old.SEED)
    widths = np.array(list(map(len,words)),dtype=np.int64)
    cases = {r["index"]:(label,r) for label,r in old_panel["rows"].items()}
    train_rows = []
    match = {}
    for role in ("fit","dev"):
        for i,clean in enumerate(streams[role,"bpe"]):
            seed = training_seed(role,i,old_rows)
            matched = role == "dev" and i in cases
            states, grouped, metrics = [], [], []
            expected_objects = {}
            if matched:
                label,case = cases[i]
                with np.load(OLD/"packets"/f"{label}.npz",allow_pickle=False) as original:
                    expected_objects = {k:original[k] for k in ("training_state","training_logits","clean_ids")}
                np.testing.assert_array_equal(expected_objects["clean_ids"],clean)
            for step in STEPS:
                t = step/16
                state, active = active_state(clean,t,seed)
                logits = model(state,torch.tensor([t]),active)[0].T.contiguous().numpy()
                ids = state[0].numpy()
                if matched and step == 15:
                    np.testing.assert_array_equal(ids,expected_objects["training_state"])
                    np.testing.assert_array_equal(logits,expected_objects["training_logits"])
                row,g,support,prediction = snapshot(ids,logits,widths,include_arrays=True)
                row.update(role=role,index=i,step=step,seed=seed,observed_equals_clean=int((ids == clean).sum()))
                train_rows.append(row)
                if matched:
                    states.append(ids.copy())
                    grouped.append(g)
                    metrics.append(prediction)
            if matched:
                match[i] = (states,grouped,metrics)
        print("training-noise", role, len(streams[role,"bpe"]), flush=True)
    save_json(out/"training-noise.json",train_rows)
    reach = length.pilot.reachability(widths,max(row["word_count"] for row in old_panel["rows"].values()))
    rows = []
    endpoint = []
    for label,case in old_panel["rows"].items():
        started = perf_counter()
        identity = run_identity(label,case)
        observed = Capture(model,identity)
        sample_row = generate(observed,words,reach,[identity],device="cpu")[0]
        with np.load(OLD/"packets"/f"{label}.npz",allow_pickle=False) as original:
            native,exact,free,rgb,exact_rgb = verify_old_and_decode(label,original,observed,sample_row,words,widths,case)
        self_mass, self_conf = [], []
        for step in STEPS:
            row,g,support,confidence = snapshot(observed.states[step],observed.logits[step],widths,observed.masks[step],True)
            if step == 15:
                assert row["refresh"] == row["n"] and row["next_negative_log_legal_mass"] == row["negative_log_legal_mass"]
            rows.append({**row,"label":label,"index":case["index"],"step":step})
            self_mass.append(g)
            self_conf.append(confidence)
        t_states,t_mass,t_conf = match[case["index"]]
        dst = out/"objects"/f"{label}.npz"
        save_arrays(dst, self_states=np.stack(observed.states), refresh_masks=np.stack(observed.masks),
                    training_states=np.stack(t_states), width_lens=support,
                    self_width_logprobs=np.stack(self_mass), training_width_logprobs=np.stack(t_mass),
                    self_confidence=np.stack(self_conf), training_confidence=np.stack(t_conf),
                    native_ids=native,exact_ids=exact,free_ids=free,native_rgb=rgb,exact_rgb=exact_rgb)
        endpoint.append({"identity": identity, "failure": None, "free_bytes": int(widths[free].sum()),
                         "artifact":str(dst), "sha256":sha(dst), "seconds":perf_counter()-started})
        print(label, endpoint[-1]["seconds"], flush=True)
    save_json(out/"records.json", {"self":rows, "endpoints":endpoint, "attempted":len(old_panel["rows"]),
                                  "formal_reference_read":False})


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    args = p.parse_args()
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    torch.set_num_threads(1)
    capture(args.out)
