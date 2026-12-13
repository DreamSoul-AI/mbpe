"""Matched-noise prediction and actual RGB8 endpoints for the coordinate study."""
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from cifar10_fm_cost_ledger import read, sha
from cifar10_fm_length_template import save
from cifar10_fm_noisy_coordinates import ARMS, DRAW_SEED, contract, dev_batches, inputs, load_model, prior


def grouped_loss(logits, y, widths):
    logp = logits.log_softmax(dim=0)
    ce = -logp.gather(0, y[None, :])[0]
    target_width = widths[y]
    width_ce = torch.empty_like(ce)
    for width in torch.unique(target_width):
        pos = target_width == width
        width_ce[pos] = -logp[widths == width][:, pos].logsumexp(dim=0)
    return ce, width_ce, target_width


def mean_ratio(a):
    return a[..., 0].sum(axis=-1) / a[..., 1].sum(axis=-1)


def delta(a, b, picks):
    point = float(mean_ratio(a) - mean_ratio(b))
    draws = mean_ratio(a[picks]) - mean_ratio(b[picks])
    return {"delta": point, "basic95": (2*point - np.quantile(draws, [.975,.025])).tolist()}


@torch.inference_mode()
def evaluate(out):
    plan = contract(out)
    _, _, widths, streams, _ = inputs()
    models = {arm: load_model(out, plan, widths, arm) for arm in ARMS}
    metrics = ("all", "single", "multi", "byte_weighted", "multi_length", "multi_content")
    panels = {arm: np.zeros((len(prior.PHASES), len(plan["dev"]), len(metrics), 2)) for arm in ARMS}
    for phase, start, t, (state,target,lengths) in dev_batches(streams["dev","bpe"]):
        active = target != -100
        for arm, model in models.items():
            logits = model(state, t, active)
            for j,n in enumerate(lengths):
                ce, length_ce, w = grouped_loss(logits[j, :, :n], target[j, :n], model.widths)
                mult = w > 1
                assert torch.isfinite(ce).all() and (ce - length_ce >= -1e-5).all()
                panels[arm][phase, start+j] = [
                    [ce.sum(), n], [ce[~mult].sum(), (~mult).sum()], [ce[mult].sum(), mult.sum()],
                    [(ce*w).sum(), w.sum()], [length_ce[mult].sum(), mult.sum()],
                    [(ce-length_ce)[mult].sum(), mult.sum()],
                ]
    rng = np.random.default_rng(DRAW_SEED)
    picks = rng.integers(0, len(plan["dev"]), (1999, len(plan["dev"])))
    rows = []
    for phase,t in enumerate(prior.PHASES):
        cells = {}
        for k,metric in enumerate(metrics):
            values = {arm: panels[arm][phase, :, k] for arm in ARMS}
            assert all(x[:, 1].sum() > 0 for x in values.values())
            assert all(np.array_equal(x[:, 1], values["ordinal"][:, 1]) for x in values.values())
            cells[metric] = {"scores": {arm: float(mean_ratio(x)) for arm,x in values.items()},
                             "denominator": int(values["ordinal"][:,1].sum()),
                             "contrasts": {f"visible_minus_{arm}": delta(values["visible"], values[arm], picks)
                                           for arm in ("ordinal", "rotated")}}
        rows.append({"t": t, "metrics": cells})
    gate = (
        all(x["basic95"][1] <= -.05 for x in rows[-1]["metrics"]["multi"]["contrasts"].values())
        and all(r["metrics"]["all"]["contrasts"]["visible_minus_ordinal"]["basic95"][1] <= .05 for r in rows)
    )
    with (out/"prediction-panel.npz").open("xb") as f:
        np.savez_compressed(f, metric_names=metrics, picks=picks, **panels)
    save(out/"prediction.json", {"by_phase": rows, "prediction_gate": gate, "images": len(plan["dev"]),
                                 "draw_seed": DRAW_SEED, "formal_reference_read": False})
    print("Prediction gate:", gate, "late multi:", rows[-1]["metrics"]["multi"], flush=True)


@torch.inference_mode()
def sample(out):
    from cifar10_fm_reference_growth import bpe_paths

    plan = contract(out)
    _, words, widths, _, _ = inputs()
    reach = prior.flow.pilot.reachability(widths, max(r["bpe_length"] for r in plan["identities"]))
    report = {}
    for arm in ARMS:
        model = load_model(out, plan, widths, arm)
        folder = out/f"{arm}-objects"
        folder.mkdir()
        rows = []
        for identity in plan["identities"]:
            start = perf_counter()
            row = {**identity, "failure": None}
            try:
                arrays, facts = bpe_paths(model, words, widths, reach, identity)
                for rgb_key, ids_key in (("bpe_rgb", "bpe_ids"), ("exact_rgb","exact_ids")):
                    decoded = prior.flow.pilot.pixel_rows(words, arrays[ids_key])
                    np.testing.assert_array_equal(prior.flow.pilot.pixels(decoded), arrays[rgb_key])
                    row[rgb_key+"_sha256"] = sha256(arrays[rgb_key].tobytes()).hexdigest()
                path = folder/f"{identity['identity']}.npz"
                with path.open("xb") as f:
                    np.savez_compressed(f, **arrays)
                row.update(facts, path=str(path), sha256=sha(path))
            except (AssertionError, ValueError, RuntimeError) as exc:
                row["failure"] = f"{type(exc).__name__}: {exc}"
            row["seconds"] = perf_counter() - start
            rows.append(row)
            print(arm, identity["identity"], row["failure"], row["seconds"], flush=True)
        report[arm] = {"rows": rows, "attempts": len(rows), "successes": sum(r["failure"] is None for r in rows)}
        save(out/f"samples-{arm}.json", report[arm])
    save(out/"samples.json", report)


@torch.inference_mode()
def score(out):
    from transformers import ViTForImageClassification, ViTImageProcessor
    from cifar10_discrete_fm_smoke import ASSET, features, mmd
    from cifar10_fm_blind_decision import frequencies, kernel, sampled_effect
    from cifar10_fm_reference_coverage import OUT as COVER

    plan = contract(out)
    samples = read(out/"samples.json")
    n = len(plan["identities"])
    if not all(x["attempts"] == x["successes"] == n for x in samples.values()):
        save(out/"quality.json", {"valid": False, "nominate": False, "counts": {k: v["successes"] for k,v in samples.items()}})
        return
    with np.load(COVER/"run-r01/pixels.npz", allow_pickle=False) as data:
        ref, labels = data["reference"], data["labels"]
    assert [sha256(r.tobytes()).hexdigest() for r in ref] == plan["dev"]
    assert np.bincount(labels, minlength=10).tolist() == [2]*10
    proc = ViTImageProcessor.from_pretrained(str(ASSET), local_files_only=True)
    net = ViTForImageClassification.from_pretrained(str(ASSET), local_files_only=True).eval()
    reference = features(ref, net, proc)
    with np.load(COVER/"run-r01/features.npz", allow_pickle=False) as data:
        np.testing.assert_array_equal(reference, data["reference"])
    rng = np.random.default_rng(DRAW_SEED)
    rweights = frequencies(rng, labels, 1999)
    gweights = frequencies(rng, np.zeros(n, dtype=np.uint8), 1999)
    all_features = {}
    results = {}
    for protocol, key in (("native","bpe_rgb"), ("exact","exact_rgb")):
        group = {}
        for arm in ARMS:
            images = []
            for row,idn in zip(samples[arm]["rows"], plan["identities"], strict=True):
                assert all(row[k] == v for k,v in idn.items())
                assert sha(Path(row["path"])) == row["sha256"]
                with np.load(row["path"], allow_pickle=False) as data:
                    rgb = data[key]
                assert rgb.shape == (32,32,3) and rgb.dtype == np.uint8
                assert sha256(rgb.tobytes()).hexdigest() == row[key+"_sha256"]
                images.append(rgb)
            group[arm] = features(np.stack(images), net, proc)
            all_features[f"{protocol}_{arm}"] = group[arm]
        points = {arm: float(mmd(x, reference)) for arm,x in group.items()}
        draws = {arm: sampled_effect(kernel(x,x), kernel(x,reference), gweights,rweights) for arm,x in group.items()}
        contrasts = {}
        for arm in ("ordinal", "rotated"):
            point = points["visible"] - points[arm]
            contrasts[f"visible_minus_{arm}"] = {"delta": point, "basic95": (
                2*point - np.quantile(draws["visible"]-draws[arm], [.975,.025])).tolist()}
        results[protocol] = {"points": points, "contrasts": contrasts}
    with (out/"features.npz").open("xb") as f:
        np.savez_compressed(f, reference=reference, classes=labels, **all_features)
    burden = {}
    for arm,d in samples.items():
        rows = d["rows"]
        burden[arm] = {
            "mean_negative_log_exact_mass": float(np.mean([-r["log_exact_length_mass"] for r in rows])),
            "free_mae_bytes": float(np.mean([abs(r["free_length"]-3072) for r in rows])),
            "free_exact": sum(r["free_length"] == 3072 for r in rows),
            "valid": d["successes"],
            "attempts": d["attempts"],
        }
    end_gate = all(burden["visible"][k] < burden[arm][k] for k in (
        "mean_negative_log_exact_mass", "free_mae_bytes") for arm in ("ordinal","rotated"))
    quality_gate = all(v["delta"] <= 0 for v in results["exact"]["contrasts"].values())
    decision = bool(read(out/"prediction.json")["prediction_gate"] and end_gate and quality_gate)
    save(out/"quality.json", {"valid": True, "protocols": results, "burden": burden,
                              "burden_gate": end_gate, "quality_gate": quality_gate, "nominate": decision,
                              "training_seeds": 1, "images_per_arm": n, "reference": len(ref),
                              "formal_reference_read": False})
    print("Endpoint burden:", burden, "quality:", results, "nominate:", decision, flush=True)
