"""Exchange complementary Fourier phase bands on the frozen RGB8 panel."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import psutil
import torch

import cifar10_fm_vae_fourier_factor as factor


ROOT = Path("tmp/2026-12-08-cifar-vae-phase-band")
PREVIOUS = factor.ROOT / "run-r01"
core = factor.core
prior = factor.prior
MODES = ("base_phase", "low", "high", "full", "wrong_low", "wrong_high", "wrong_full")
MAIN = MODES[:4]
HIGH = prior.MASK_HIGH
LOW = ~HIGH.copy()
LOW[0, 0] = False


def band_errors(rgb, amp, donor, mask):
    actual = factor.spectrum(rgb)[mask]
    intended = amp[mask] * factor.phase_factor(donor[mask])
    energy = np.square(amp[mask])
    if energy.sum() <= 0:
        raise ValueError("Phase band has no target energy")
    return {
        "phase_error": factor.phase_error(intended, actual),
        "missing_source_energy": float(energy[np.abs(donor[mask]) <= factor.ZERO].sum() / energy.sum()),
        "energy_relative_error": float(np.square(np.abs(actual)).sum() / energy.sum() - 1),
    }


def exchange(amp, source, donor, mask, dc, rms):
    selected = np.where(mask[..., None], donor, source)
    rgb, metrics = factor.pair_transform(amp, selected, dc, rms)
    bands = {name: band_errors(rgb, amp, selected, band) for name, band in (("low", LOW), ("high", HIGH))}
    metrics["bands"] = bands
    metrics["matched"] &= all(
        d["phase_error"] <= .005 and d["missing_source_energy"] <= .001
        and abs(d["energy_relative_error"]) <= .02 for d in bands.values()
    )
    return rgb, metrics


def check_masks():
    assert not np.any(LOW & HIGH)
    assert np.count_nonzero(LOW | HIGH) == 32**2 - 1
    for mask in (LOW, HIGH):
        np.testing.assert_array_equal(mask, mask[np.ix_(factor.NEG, factor.NEG)])
    assert HIGH[8, 0] and HIGH[0, 24] and HIGH[16, 16]
    y, x = np.indices((32, 32))
    low = 18 * np.cos(2 * np.pi * x / 16)
    high = 12 * (-1.0)**(x + y)
    a = factor.spectrum(np.repeat((128 + low + high)[..., None], 3, axis=2))
    b = factor.spectrum(np.repeat((128 + np.roll(low, 4, axis=1) - high)[..., None], 3, axis=2))
    for mask, opposite in ((LOW, HIGH), (HIGH, LOW)):
        target = np.where(mask[..., None], b, a)
        np.testing.assert_array_equal(target[opposite], a[opposite])
        assert np.max(np.abs(target[mask] - a[mask])) > 100
        inverse = np.fft.ifft2(target, axes=(0, 1))
        np.testing.assert_allclose(inverse.imag, 0, atol=1e-12)
        np.testing.assert_allclose(np.abs(factor.spectrum(inverse.real)), np.abs(a), atol=1e-10)
    return {"low_bins": int(LOW.sum()), "high_bins": int(HIGH.sum()), "orthogonal_fixture_passed": True}


def prepare(out):
    out.mkdir(parents=True, exist_ok=False)
    fixture = check_masks()
    source = PREVIOUS / "factor-rgb8.npz"
    contract = PREVIOUS / "pixel-contract.json"
    old = core.read(contract)
    assert not old["formal_data_read"] and core.sha(source) == old["factor_rgb8_sha256"]
    table = core.cover.FIT80 / "fit80-bpe.json"
    link_paths = (source, contract, table, Path(__file__), ROOT / "protocol.md")
    data, cases = {}, {}
    identities = old["identities"]
    assert len(set(identities)) == 12
    with np.load(source, allow_pickle=False) as archived:
        originals = {p: core.cover.rgb8(archived[f"{p}_base"], 12) for p in prior.BUDGETS}
        tokens = prior.verify_archived_bpe(originals, identities, core.bpe.table(table))
        for power in prior.BUDGETS:
            vae = core.cover.rgb8(archived[f"{power}_CC"], 12)
            donors = [factor.spectrum(image) for image in vae]
            images = {m: [] for m in MODES}
            rows = []
            for i, (identity, base, reconstructed) in enumerate(zip(identities, originals[power], vae, strict=True)):
                a, c = factor.spectrum(base), donors[i]
                amp = factor.normed_original_amp(a, c)
                dc, rms = prior.eucl_moments(reconstructed)
                wrong_i = (i + 5) % len(identities)
                configurations = ((a, LOW | HIGH), (c, LOW), (c, HIGH), (c, LOW | HIGH),
                                  (donors[wrong_i], LOW), (donors[wrong_i], HIGH), (donors[wrong_i], LOW | HIGH))
                row = {"identity": identity, "wrong_identity": identities[wrong_i], "cells": {},
                       "low_power_share": float(np.square(amp[LOW]).sum() / np.square(amp).sum())}
                for mode, (phase, mask) in zip(MODES, configurations, strict=True):
                    image, metrics = exchange(amp, a, phase, mask, dc, rms)
                    images[mode].append(image)
                    row["cells"][mode] = metrics
                for mode, previous in (("base_phase", "AA"), ("full", "AC")):
                    np.testing.assert_array_equal(images[mode][-1], archived[f"{power}_{previous}"][i])
                rows.append(row)
            cases[power] = rows
            data.update({f"{power}_{mode}": np.stack(rows) for mode, rows in images.items()})
            print(power, {m: sum(row["cells"][m]["matched"] for row in rows) for m in MODES}, flush=True)
    output = out / "phase-rgb8.npz"
    np.savez_compressed(output, **data)
    core.save(out / "pixel-contract.json", {
        "cases": cases, "sources": {str(f): core.sha(f) for f in link_paths}, "fixture": fixture,
        "identity": identities, "reference_ids": old["reference_ids"], "original_bpe_tokens": tokens,
        "rgb_sha256": core.sha(output), "formal_data_read": False, "scored_during_prepare": False,
    })


CONTRASTS = {
    "low": {"low": 1, "base_phase": -1},
    "high": {"high": 1, "base_phase": -1},
    "full": {"full": 1, "base_phase": -1},
    "interaction": {"full": 1, "low": -1, "high": -1, "base_phase": 1},
    "low_vs_two_thirds": {"low": 1, "base_phase": -1 / 3, "full": -2 / 3},
    "high_plus_full_third": {"high": 1, "full": 1 / 3, "base_phase": -4 / 3},
    "high_minus_full_third": {"high": 1, "full": -1 / 3, "base_phase": -2 / 3},
    "interaction_plus_full_third": {"full": 4 / 3, "low": -1, "high": -1, "base_phase": 2 / 3},
    "interaction_minus_full_third": {"full": 2 / 3, "low": -1, "high": -1, "base_phase": 4 / 3},
}
WRONG = {f"wrong_{k}_minus_matched": {f"wrong_{k}": 1, k: -1} for k in ("low", "high", "full")}


def linear(scores, weights):
    return tuple(sum(weight * scores[k][i] for k, weight in weights.items()) for i in (0, 1))


def evaluate_table(table, contrasts):
    summary = prior.prior.summarize
    return {k: summary(*linear(table, weights)) for k, weights in contrasts.items()}


def qualified(effects, wrong_low):
    def below(name):
        return effects[name]["conditional_95_basic"][1] < 0

    def above(name):
        return effects[name]["conditional_95_basic"][0] > 0

    dominant = below("full") and below("low_vs_two_thirds") and (
        wrong_low is not None and wrong_low["conditional_95_basic"][0] > 0
    )
    small = all(below(f"{name}_plus_full_third") and above(f"{name}_minus_full_third")
                for name in ("high", "interaction"))
    return {"dominant_low_band": dominant, "low_band_sufficient": dominant and small,
            "bounds_high_and_interaction": small}


def score_panel(values, reference, labels, cases, identities):
    full = factor.stats_by_mode(values, reference, labels, np.arange(12), MODES)
    summary = prior.prior.summarize
    ids_by_mode = {m: [i for i, row in enumerate(cases) if row["cells"][m]["matched"]] for m in MODES}
    common = sorted(set.intersection(*(set(ids_by_mode[m]) for m in MAIN)))
    result = {"matched": {k: [identities[i] for i in v] for k, v in ids_by_mode.items()},
              "common": [identities[i] for i in common],
              "all_scores": {k: summary(*v) for k, v in full.items()},
              "all_effects": evaluate_table(full, CONTRASTS | WRONG), "wrong_pairs": {}, "qualified": None}
    for key, weights in WRONG.items():
        pair = sorted(set.intersection(*(set(ids_by_mode[m]) for m in weights)))
        if len(pair) >= 10:
            table = factor.stats_by_mode(values, reference, labels, pair, tuple(weights))
            effect = evaluate_table(table, {key: weights})[key]
        else:
            effect = None
        result["wrong_pairs"][key] = {"ids": [identities[i] for i in pair], "effect": effect}
    if len(common) >= 10:
        table = factor.stats_by_mode(values, reference, labels, common, MAIN)
        result["matched_effects"] = evaluate_table(table, CONTRASTS)
        result["qualified"] = qualified(result["matched_effects"], result["wrong_pairs"]["wrong_low_minus_matched"]["effect"])
        np.testing.assert_allclose(linear(table, CONTRASTS["full"])[1],
            sum(linear(table, CONTRASTS[key])[1] for key in ("low", "high", "interaction")), atol=1e-10)
    return result


def evaluate(out):
    contract = out / "pixel-contract.json"
    packed = out / "phase-rgb8.npz"
    lock = core.read(contract)
    assert not lock["formal_data_read"] and not lock["scored_during_prepare"]
    assert all(core.sha(Path(f)) == digest for f, digest in lock["sources"].items())
    assert core.sha(packed) == lock["rgb_sha256"]
    path = core.cover.GALLERY / "panel.npz"
    proof = core.read(core.cover.GALLERY / "report.json")
    assert not proof["formal_reference_or_output_read"] and core.sha(path) == proof["panel_sha256"]
    with np.load(path, allow_pickle=False) as inputs:
        refs, labels = inputs["truth"], inputs["labels"]
    assert [core.cover.array_hash(x) for x in refs] == lock["reference_ids"]
    assert prior.prior.check_lossless(refs, core.bpe.table(core.cover.FIT80 / "fit80-bpe.json")) == 20
    proc = core.ViTImageProcessor.from_pretrained(str(core.cover.ASSET), local_files_only=True)
    model = core.ViTForImageClassification.from_pretrained(str(core.cover.ASSET), local_files_only=True).eval()

    def features(images):
        return core.cover.features(images, model, proc)

    reference = features(refs)
    saved, cases = {"reference": reference, "labels": labels}, {}
    with np.load(packed, allow_pickle=False) as images, np.load(PREVIOUS / "features.npz", allow_pickle=False) as legacy:
        np.testing.assert_array_equal(reference, legacy["reference"])
        for power in prior.BUDGETS:
            values = {m: features(images[f"{power}_{m}"]) for m in MODES}
            for mode, past in (("base_phase", "AA"), ("full", "AC")):
                np.testing.assert_array_equal(values[mode], legacy[f"{power}_{past}"])
            cases[power] = score_panel(values, reference, labels, lock["cases"][str(power)], lock["identity"])
            saved.update({f"{power}_{mode}": value for mode, value in values.items()})
            print(power, {m: round(c["estimate"], 5) for m, c in cases[power]["all_scores"].items()},
                  cases[power]["qualified"], flush=True)
    np.savez_compressed(out / "features.npz", **saved)
    core.save(out / "report.json", {"cases": cases, "features_sha256": core.sha(out / "features.npz"),
              "pixel_contract_sha256": core.sha(contract), "reference": 20, "images_per_mode": 12,
              "formal_data_read": False})


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--phase", choices=("prepare", "evaluate"), required=True)
    args = cli.parse_args()
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    torch.set_num_threads(1)
    (prepare if args.phase == "prepare" else evaluate)(args.out)
