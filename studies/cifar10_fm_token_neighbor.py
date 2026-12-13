"""Replay a fitted noisy-neighbor prior against frozen BPE flow logits."""

import argparse
from hashlib import sha256
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
import psutil

from cifar10_bpe_fit_exposure import encode, table
from cifar10_fm_canonical_endpoint import canonical
from cifar10_fm_cost_ledger import FROZEN, read, sha
from cifar10_fm_endpoint24 import save_json, save_object
from cifar10_fm_endpoint_conditional import FIT80, TARGET, pilot
from cifar10_fm_joint_window import CANON, REFRESH, TIMES


ROOT = Path("tmp")
JOINT = ROOT / "2026-12-04-cifar-joint-window/run/manifest.json"
ANCHOR = ROOT / "2026-12-04-cifar-endpoint24/run/manifest.json"
VOCAB = FIT80 / "fit80-bpe.json"
STREAMS = FIT80 / "streams.npz"
METHODS = ("raw", "unigram", "visible", "shuffle", "left", "right", "clean_oracle")
V = 1280
K = 8
ALPHA = 32
STRENGTH = 0.5


def packet(root, name):
    return root / "packets" / f"{name}.npz"


def freeze(out):
    anchor, previous, joint = map(read, (ANCHOR, REFRESH / "manifest.json", JOINT))
    before = read(CANON / "manifest.json")
    source_report = read(REFRESH / "report.json")
    fit_report = read(FIT80 / "report.json")
    roles = read(FROZEN)["roles"]
    assert fit_report["fit_identity"] == roles["fit"]
    assert sha(STREAMS) == fit_report["streams_sha256"] == anchor["fitting_lengths_sha256"]
    assert sha(VOCAB) == anchor["vocabulary_sha256"] == before["vocabulary_sha256"]
    assert sha(REFRESH / "manifest.json") == source_report["manifest_sha256"] == joint["refresh_manifest_sha256"]
    assert sha(CANON / "manifest.json") == previous["source_manifest_sha256"] == joint["prior_manifest_sha256"]
    assert before["checkpoint"] == joint["checkpoint"]
    assert all(not m["reference_loaded"] for m in (anchor, previous, before, joint))
    assert not set(roles["fit"]) & set(roles["seen_diagnostic"])
    previous_sha = {r["identity"]["index"]: r["packet_sha256"] for r in source_report["cases"]}
    rows = {name: {**item, "refresh_sha256": previous_sha[item["index"]]}
            for name, item in sorted(previous["rows"].items())}
    assert len(roles["fit"]) == 80 and len(rows) == len({r["sha256"] for r in rows.values()}) == 8
    for name, item in rows.items():
        assert item["role"] == "seen_diagnostic"
        assert item["sha256"] == roles["seen_diagnostic"][item["index"]]
        assert sha(packet(REFRESH, name)) == item["refresh_sha256"]
        assert sha(packet(CANON, name)) == item["packet_sha256"]
    windows = [r for r in joint["rows"] if r["group"] == "disturbed" and r["context"] == "clean"]
    assert len(windows) == 32 and all(r["start"] is not None for r in windows)
    save_json(out / "manifest.json", {
        "sha256": {str(p): sha(p) for p in (ANCHOR, REFRESH / "manifest.json", REFRESH / "report.json",
                                            JOINT, CANON / "manifest.json", FROZEN, VOCAB, STREAMS)},
        "source_sha256": sha(Path(__file__)), "checkpoint": before["checkpoint"], "rows": rows,
        "windows": windows, "times": TIMES, "methods": METHODS, "vocab_size": V, "top_k": K,
        "unigram_pseudocount": 0.5, "backoff": ALPHA, "strength": STRENGTH,
        "replacement": "uniform over 1280, including accidental copies",
        "direction": "smooth each clean conditional row; use its fitted marginal under uniform replacement",
        "both": "normalized geometric mean",
        "shuffle": "next sorted development identity cyclically at same token index; recipient boundary mask",
        "primary": "earlier changed target, equal weight per development image",
        "bootstrap": {"unit": "image", "seed": 4241280, "repeats": 8000, "interval": [0.025, 0.975]},
        "gates": {"changed_gain": 0.01, "changed_ci_low": 0., "shuffle_ci_low": 0.,
                  "clean_ci_low": -0.01, "all_nll_ci_high": 0.01},
        "formal_reference_or_manifest_loaded": False})
    print("Frozen", len(rows), len(windows), sha(out / "manifest.json"), flush=True)


def fit_counts(out):
    fit, _, roles = pilot.baseline.roles.image_roles(load_diagnostic=False)
    assert roles["fit"] == read(FROZEN)["roles"]["fit"]
    loaded = table(VOCAB)
    assert len(loaded[1]) == V
    rows = encode(loaded, fit)
    lengths = np.asarray([len(row) for row in rows])
    with np.load(STREAMS, allow_pickle=False) as archive:
        np.testing.assert_array_equal(np.concatenate(rows), archive["fit80_ids"])
        np.testing.assert_array_equal(lengths, archive["fit80_lengths"])
    count = np.bincount(np.concatenate(rows), minlength=V)
    left = np.zeros((V, V), dtype=np.int64)
    for row in rows:
        np.add.at(left, (row[:-1], row[1:]), 1)
    assert left.sum() == count.sum() - 80
    save_object(out / "fit-counts.npz", {"images": len(rows), "streams_sha256": sha(STREAMS)},
                unigram=count, left=left, right=left.T, lengths=lengths)
    return loaded, count, left


def conditional(counts, unigram, time):
    """P(clean center | observed neighbor), with a uniform replacement channel."""
    mass = counts.sum(axis=1)
    clean_neighbor = (mass + ALPHA * unigram) / (mass.sum() + ALPHA)
    clean_center = (counts + ALPHA * unigram) / (mass[:, None] + ALPHA)
    marginal = clean_neighbor @ clean_center
    retained = time * clean_neighbor / (time * clean_neighbor + (1 - time) / len(unigram))
    noisy_center = retained[:, None] * clean_center + (1 - retained[:, None]) * marginal
    noisy_center[mass == 0] = unigram
    np.testing.assert_allclose(noisy_center.sum(axis=1), 1., rtol=0., atol=1e-12)
    return np.log(np.vstack((noisy_center, unigram)))


def flanks(recipient_size, donor):
    indices = np.arange(recipient_size)
    neighbors = []
    for shift in (-1, 1):
        at = indices + shift
        valid = (at >= 0) & (at < recipient_size) & (at < len(donor))
        values = np.full(recipient_size, -1)
        values[valid] = donor[at[valid]]
        neighbors.append(values)
    return tuple(neighbors)


def lift(left, right, flank):
    log_prior = 0.5 * (left[flank[0]] + right[flank[1]])
    return log_prior - np.logaddexp.reduce(log_prior, axis=1)[:, None]


def logits_without_labels(raw, state, donor, unigram, left, right):
    own = flanks(len(state), state)
    shuffled = flanks(len(state), donor)
    yield raw
    yield raw + STRENGTH * np.log(unigram)
    yield raw + STRENGTH * lift(left, right, own)
    yield raw + STRENGTH * lift(left, right, shuffled)
    yield raw + STRENGTH * left[own[0]]
    yield raw + STRENGTH * right[own[1]]


def measure(logits, target):
    value = logits[np.arange(len(target)), target]
    stronger = logits > value[:, None]
    ties = (logits == value[:, None]) & (np.arange(V) < target[:, None])
    ranks = 1 + (stronger | ties).sum(axis=1)
    shifted = logits - logits.max(axis=1, keepdims=True)
    nll = np.log(np.exp(shifted).sum(axis=1)) - shifted[np.arange(len(target)), target]
    assert np.isfinite(nll).all()
    return ranks, nll


def summary(hits, nll, selected):
    assert selected.any()
    return {"n": int(selected.sum()), "top8": hits[:, selected].mean(axis=1).tolist(),
            "nll": nll[:, selected].mean(axis=1).tolist()}


def score_case(name, donor, time, panel, loaded, unigram, biases, windows, out):
    left, right, clean_left, clean_right = biases
    with np.load(packet(REFRESH, name), allow_pickle=False) as a, \
         np.load(packet(CANON, name), allow_pickle=False) as b:
        y = a["clean"]
        observed = a[f"{time}_state"]
        attempted = a[f"{time}_attempted"]
        changed = a[f"{time}_actually_changed"]
        collision = a[f"{time}_collision"]
        np.testing.assert_array_equal(y, b["clean_ids"])
        np.testing.assert_array_equal(changed, observed != y)
        np.testing.assert_array_equal(collision, attempted & (observed == y))
        np.testing.assert_array_equal(attempted, changed | collision)
        payload = b"".join(loaded[1][i] for i in y)
        assert len(payload) == TARGET
        pixels = pilot.pixels(np.frombuffer(payload, dtype=np.uint8))
        assert sha256(pixels.tobytes()).hexdigest() == panel["sha256"]
        assert b["clean_bytes"].tobytes() == payload
        np.testing.assert_array_equal(canonical(payload, loaded), y)
        if time == "terminal":
            np.testing.assert_array_equal(observed, b["training_state"])
            raw = b["training_logits"]
        else:
            raw = a["earlier_logits"]
    assert raw.shape == (len(y), V) and attempted.dtype == np.bool_
    assert np.isfinite(raw).all() and observed.min() >= 0 and observed.max() < V
    common = np.all(np.asarray(flanks(len(y), observed) + flanks(len(y), donor)) >= 0, axis=0)
    scores = [measure(z, y) for z in logits_without_labels(raw, observed, donor, unigram, left, right)]
    oracle_logits = raw + STRENGTH * lift(clean_left, clean_right, flanks(len(y), y))
    scores.append(measure(oracle_logits, y))
    ranks, nll = (np.stack(items) for items in zip(*scores, strict=True))
    hits = ranks <= K
    stats = {key: summary(hits, nll, mask) for key, mask in {
        "all": np.ones(len(y), dtype=bool), "changed": changed, "untouched": ~attempted,
        "changed_common": changed & common}.items()}
    window_rows = []
    for row in windows:
        sl = slice(row["start"], row["start"] + row["length"])
        assert changed[sl].all() and hits[:, sl].shape[1] == row["length"]
        window_rows.append({**row, "whole": hits[:, sl].all(axis=1).tolist(),
                            "any": hits[:, sl].any(axis=1).tolist(), "partial": hits[:, sl].mean(axis=1).tolist()})
    result = {"role": panel["role"], "identity": name, "time": time, "strata": stats,
              "collisions": int(collision.sum()), "windows": window_rows,
              "source_sha256": [panel["refresh_sha256"], panel["packet_sha256"]]}
    path = out / "results" / f"{name}-{time}.npz"
    save_object(path, result, target=y, observed=observed, attempted=attempted, collision=collision,
                changed=changed, common=common, ranks=ranks, nll=nll)
    return {**result, "packet_sha256": sha(path)}, (y[changed], hits[:, changed])


def paired(cases, bootstrap, stratum, metric, a, b):
    first, second = (METHODS.index(key) for key in (a, b))
    delta = np.asarray([x["strata"][stratum][metric][first] - x["strata"][stratum][metric][second] for x in cases])
    return {"delta": float(delta.mean()), "ci": np.quantile(delta[bootstrap].mean(axis=1), [0.025, 0.975]).tolist(),
            "by_image": delta.tolist()}


def summarize(cases, arrays, counts):
    boot = np.random.default_rng(4241280).integers(0, len(cases), (8000, len(cases)))
    strata = {s: {m: np.mean([x["strata"][s][m] for x in cases], axis=0).tolist() for m in ("top8", "nll")}
              for s in cases[0]["strata"]}
    comparisons = {}
    specs = (("changed", "top8", "raw"), ("changed", "top8", "unigram"), ("changed_common", "top8", "shuffle"),
             ("untouched", "top8", "raw"), ("all", "nll", "raw"),
             ("changed", "nll", "unigram"), ("changed_common", "nll", "shuffle"))
    for stratum, metric, vs in specs:
        comparisons[f"{stratum}_{metric}_visible_minus_{vs}"] = paired(cases, boot, stratum, metric, "visible", vs)
    y = np.concatenate([target for target, _ in arrays])
    hit = np.concatenate([h for _, h in arrays], axis=1)
    gains = hit[2] & ~hit[1]
    losses = hit[1] & ~hit[2]
    gain_counts = np.bincount(y[gains], minlength=V)
    groups = {"0_to_10": counts[y] <= 10, "11_to_100": (counts[y] > 10) & (counts[y] <= 100),
              "above_100": counts[y] > 100}
    frequency = {name: {"n": int(mask.sum()), "gains": int((gains & mask).sum()),
                        "losses": int((losses & mask).sum())} for name, mask in groups.items()}
    windows = [w for case in cases for w in case["windows"]]
    return {"image_mean": strata, "paired": comparisons, "windows": {"n": len(windows),
            **{k: np.mean([w[k] for w in windows], axis=0).tolist() for k in ("whole", "any", "partial")}},
            "position_counts": {s: sum(x["strata"][s]["n"] for x in cases) for s in strata},
            "collisions": sum(x["collisions"] for x in cases), "frequency": frequency,
            "gain_types": int(np.count_nonzero(gain_counts)), "top5_gain_types": int(np.sort(gain_counts)[-5:].sum()),
            "gains": int(gains.sum()), "losses": int(losses.sum())}


def run(out):
    start, cpu = perf_counter(), process_time()
    manifest = read(out / "manifest.json")
    assert sha(Path(__file__)) == manifest["source_sha256"]
    for path, expected in manifest["sha256"].items():
        assert sha(Path(path)) == expected
    (out / "results").mkdir()
    loaded, counts, left = fit_counts(out)
    unigram = (counts + 0.5) / (counts.sum() + 0.5 * V)
    clean_biases = conditional(left, unigram, 1.), conditional(left.T, unigram, 1.)
    names = sorted(manifest["rows"])
    all_cases, panels = [], {}
    for label, time in TIMES.items():
        biases = conditional(left, unigram, time), conditional(left.T, unigram, time), *clean_biases
        states = {}
        for name in names:
            with np.load(packet(REFRESH, name), allow_pickle=False) as archive:
                states[name] = archive[f"{label}_state"]
        cases, arrays = [], []
        for i, name in enumerate(names):
            panel = manifest["rows"][name]
            assert sha(packet(REFRESH, name)) == panel["refresh_sha256"]
            assert sha(packet(CANON, name)) == panel["packet_sha256"]
            donor = names[(i + 1) % len(names)]
            windows = [r for r in manifest["windows"] if r["identity"] == name and r["time"] == label]
            row, scores = score_case(name, states[donor], label, panel, loaded, unigram, biases, windows, out)
            cases.append({**row, "donor": donor})
            arrays.append(scores)
            print(label, name, row["strata"]["changed"]["top8"], flush=True)
        all_cases.extend(cases)
        panels[label] = summarize(cases, arrays, counts)
    p = panels["earlier"]["paired"]
    g = manifest["gates"]
    gates = {}
    for b in ("raw", "unigram"):
        item = p[f"changed_top8_visible_minus_{b}"]
        gates[f"gain_over_{b}"] = item["delta"] >= g["changed_gain"] and item["ci"][0] > g["changed_ci_low"]
    gates["gain_over_shuffle"] = p["changed_common_top8_visible_minus_shuffle"]["ci"][0] > g["shuffle_ci_low"]
    gates["untouched"] = p["untouched_top8_visible_minus_raw"]["ci"][0] >= g["clean_ci_low"]
    gates["nll"] = p["all_nll_visible_minus_raw"]["ci"][1] <= g["all_nll_ci_high"]
    save_json(out / "report.json", {"manifest_sha256": sha(out / "manifest.json"), "methods": METHODS, "times": panels,
              "cases": all_cases, "gates": gates, "nominate_training": all(gates.values()),
              "fitting_tokens": int(counts.sum()), "fitting_pairs_per_direction": int(left.sum()),
              "fit_counts_sha256": sha(out / "fit-counts.npz"), "wall_seconds": perf_counter() - start,
              "cpu_seconds": process_time() - cpu, "peak_wset_bytes": psutil.Process().memory_info().peak_wset})
    print(gates, sha(out / "report.json"), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--phase", required=True, choices=("freeze", "run"))
    args = parser.parse_args()
    {"freeze": freeze, "run": run}[args.phase](args.out)
