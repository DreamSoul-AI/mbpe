"""Apply one low-pass transform symmetrically before frozen DeiT scoring."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import psutil
import torch

import cifar10_fm_three_budget_codec as core
import cifar10_fm_vae_phase_oracle as phase
from cifar10_fm_codec_spectrum_color import summarize


ROOT = Path("tmp/2026-12-08-cifar-common-lowpass")
PAST = core.ROOT / "run-r01"
ARMS = ("raw", "exact", "pixel", "vae", "vq")
VIEWS = ("original", "lowpass")
LENGTH = 32
FREQUENCIES = np.fft.fftfreq(LENGTH) * LENGTH
RADIUS_SQUARED = FREQUENCIES[:, None] ** 2 + FREQUENCIES[None, :] ** 2
HIGH = RADIUS_SQUARED >= 64


def filter_kernel():
    aperture = RADIUS_SQUARED < 16
    impulse = np.fft.ifft2(aperture)
    kernel = np.square(np.abs(impulse))
    kernel /= kernel.sum()
    transfer = np.fft.fft2(kernel)
    assert np.all(kernel >= 0)
    np.testing.assert_allclose(transfer[0, 0], 1, atol=1e-14, rtol=0)
    np.testing.assert_allclose(transfer[HIGH], 0, atol=1e-14, rtol=0)
    np.testing.assert_array_equal(HIGH, phase.MASK_HIGH)
    return kernel, transfer


def high_energy(values):
    amplitudes = np.fft.fft2(values, axes=(1, 2))[:, HIGH, :]
    return np.square(np.abs(amplitudes)).sum(axis=(1, 2)) / LENGTH**2


def lowpass(images, transfer):
    core.cover.rgb8(images, len(images))
    spectrum = np.fft.fft2(images, axes=(1, 2)) * transfer[..., None]
    result = np.fft.ifft2(spectrum, axes=(1, 2))
    np.testing.assert_allclose(result.imag, 0, atol=1e-10, rtol=0)
    real = result.real
    raw_clips = ((real < -1e-9) | (real > 255 + 1e-9)).sum(axis=(1, 2, 3))
    rounded = np.floor(real + .5 + 1e-10)
    clipped = np.clip(rounded, 0, 255).astype(np.uint8)
    checks = []
    for i, (before, after, energy_in, energy_out, energy_float) in enumerate(zip(
            images, clipped, high_energy(images), high_energy(clipped), high_energy(real), strict=True)):
        dc = np.abs(after.mean(axis=(0, 1)) - before.mean(axis=(0, 1))).max()
        cap = .01 * energy_in if energy_in > 0 else before.size * .25
        checks.append({
            "input_sha256": core.cover.array_hash(before), "output_sha256": core.cover.array_hash(after),
            "input_high_energy": float(energy_in), "output_high_energy": float(energy_out),
            "floating_high_energy": float(energy_float), "dropped_high_energy_fraction":
                float(1 - energy_out / energy_in) if energy_in > 0 else None,
            "out_of_range_float_channels": int(raw_clips[i]), "rounding_dc_shift": float(dc),
            "floating_range": [float(real[i].min()), float(real[i].max())],
            "output_range": [int(after.min()), int(after.max())],
            "matched": bool(raw_clips[i] == 0 and energy_float <= 1e-16 and energy_out <= cap and dc <= .5),
        })
    return clipped, checks


def image_controls(generated, reference, transfer):
    y, x = np.indices((LENGTH, LENGTH))
    high_signal = 16 * (-1) ** (x + y)
    low_signal = np.rint(16 * np.cos(2 * np.pi * x / LENGTH)).astype(np.int16)
    saved, validation = {}, {}
    for name, rgb in (("generation", generated), ("reference", reference)):
        safe = (64 + rgb.astype(np.int16) // 2).astype(np.uint8)
        high_added = (safe.astype(np.int16) + high_signal[..., None]).astype(np.uint8)
        low_added = (safe.astype(np.int16) + low_signal[..., None]).astype(np.uint8)
        a, _ = lowpass(safe, transfer)
        h, _ = lowpass(high_added, transfer)
        l, _ = lowpass(low_added, transfer)
        np.testing.assert_array_equal(a, h)
        assert np.all(np.any(a != l, axis=(1, 2, 3)))
        assert np.all(np.any(safe != high_added, axis=(1, 2, 3)))
        for key, value in (("safe", safe), ("high_added", high_added), ("low_added", low_added),
                           ("lowpass_safe", a), ("lowpass_high_added", h), ("lowpass_low_added", l)):
            saved[f"{name}_{key}"] = value
        validation[name] = {"images": len(rgb), "same_high_edit_removed": True, "same_low_edit_retained": True}
    return saved, validation


def prepare(out):
    out.mkdir(parents=True, exist_ok=False)
    references, _, labels, generated, _, _ = core.load_sources(out)
    source = out / "manifest.json"
    manifest = core.read(source)
    assert not manifest["formal_data_read"]
    kernel, transfer = filter_kernel()
    loaded = core.bpe.table(core.cover.FIT80 / "fit80-bpe.json")
    exact = {p: generated[p, "exact"] for p in core.BUDGETS}
    archived_tokens = phase.verify_archived_bpe(exact, manifest["identities"], loaded)
    assert phase.prior.check_lossless(references["truth"], loaded) == len(labels)
    assert sum(phase.prior.check_lossless(g, loaded) for g in exact.values()) == 36
    original = {"reference": references["truth"]}
    original.update({f"{p}_{a}": generated[p, a] for p in core.BUDGETS for a in ARMS})
    arrays = {f"original_{name}": value for name, value in original.items()}
    records = {}
    for name, images in original.items():
        arrays[f"lowpass_{name}"], records[name] = lowpass(images, transfer)
    control_arrays, validation = image_controls(original["38_exact"], original["reference"], transfer)
    np.savez_compressed(out / "controls-rgb8.npz", **control_arrays)
    np.savez_compressed(out / "common-rgb8.npz", **arrays)
    np.save(out / "kernel.npy", kernel, allow_pickle=False)
    lock_paths = (Path(__file__), ROOT / "protocol.md", source, out / "controls-rgb8.npz", out / "kernel.npy")
    core.save(out / "pixel-contract.json", {
        "source_sha256": {str(path): core.sha(path) for path in lock_paths},
        "pixel_sha256": core.sha(out / "common-rgb8.npz"), "original_bpe_tokens": archived_tokens,
        "cases": records, "identities": manifest["identities"], "reference_ids": manifest["reference_ids"],
        "label": labels.tolist(), "controls": validation, "formal_data_read": False, "scored_during_prepare": False,
    })
    print({name: (sum(c["matched"] for c in checks), len(checks)) for name, checks in records.items()}, flush=True)


def draw_weights(labels):
    rng = np.random.default_rng(core.BOOT_SEED)
    gen = core.frequencies(rng, np.zeros(12, dtype=np.uint8), core.DRAWS)
    row = core.frequencies(rng, labels, core.DRAWS)
    classes = np.random.default_rng(core.BOOT_SEED + 1).integers(0, 10, (core.DRAWS, 10))
    by_class = np.eye(10, dtype=int)[classes].sum(axis=1)[:, labels]
    assert np.all(by_class.sum(axis=1) == len(labels))
    return gen, {"image": row, "class": by_class}


def point_draw(probe, gen, refs):
    point = probe.evaluate(unbiased=True)[0, 0]
    return point, {key: probe.evaluate(gen, w, unbiased=True)[:, 0] for key, w in refs.items()}


def compare(a, b):
    return a[0] - b[0], {k: a[1][k] - b[1][k] for k in a[1]}


def brief(bundle):
    return {kind: summarize(bundle[0], draws) for kind, draws in bundle[1].items()}


def estimate_ranges(groups):
    return {name: {"min": float(values.min()), "max": float(values.max()), "values": values.tolist()}
            for name, values in groups.items()}


def read_image_controls(out, features, gen, refs):
    with np.load(out / "controls-rgb8.npz", allow_pickle=False) as arrays:
        keys = ("safe", "high_added", "low_added", "lowpass_safe", "lowpass_high_added", "lowpass_low_added")
        result = {}
        for key in keys:
            g = features(arrays[f"generation_{key}"])
            r = features(arrays[f"reference_{key}"])
            result[key] = point_draw(core.Decomposition(g, r, r), gen, refs)
    high_raw = compare(result["high_added"], result["safe"])
    high_filtered = compare(result["lowpass_high_added"], result["lowpass_safe"])
    low_filtered = compare(result["lowpass_low_added"], result["lowpass_safe"])
    assert high_filtered[0] == 0 and all(np.all(v == 0) for v in high_filtered[1].values())
    return {"common_high_edit_original": brief(high_raw), "common_high_edit_lowpass": brief(high_filtered),
            "common_low_edit_lowpass": brief(low_filtered)}


def score_budget(data, reference, labels, gen, refs, eligible):
    probes = {(view, a): core.Decomposition(data[view, a], reference[view], reference[view])
              for view in VIEWS for a in ARMS}
    bags = {key: point_draw(probe, gen, refs) for key, probe in probes.items()}
    deleted = {key: {kind: matrix[:, 0] for kind, matrix in
               core.deletion(probe, len(labels), labels, unbiased=True).items()} for key, probe in probes.items()}
    report = {"scores": {view: {a: brief(bags[view, a]) for a in ARMS} for view in VIEWS},
              "vs_bpe": {}, "controls": {"same_sample_label_exchange": {}, "arm_swap": {}}}
    for view in VIEWS:
        duplicated = np.stack([data[view, "exact"], data[view, "exact"].copy()])
        rng = np.random.default_rng(core.BOOT_SEED + 2)
        swap = rng.integers(0, 2, 12)
        moved = np.asarray([duplicated[swap, np.arange(12)], duplicated[1 - swap, np.arange(12)]])
        a, b = (point_draw(core.Decomposition(s, reference[view], reference[view]), gen, refs) for s in moved)
        z = compare(a, b)
        assert z[0] == 0 and all(np.all(v == 0) for v in z[1].values())
        report["controls"]["same_sample_label_exchange"][view] = brief(z)
    report["controls"]["same_sample_label_interaction"] = 0
    for arm in (x for x in ARMS if x != "exact"):
        original, lowpass = (compare(bags[view, arm], bags[view, "exact"]) for view in VIEWS)
        interaction = compare(lowpass, original)
        swapped = compare(compare(bags["lowpass", "exact"], bags["lowpass", arm]),
                          compare(bags["original", "exact"], bags["original", arm]))
        assert swapped[0] == -interaction[0] and all(np.array_equal(swapped[1][k], -v)
                                                      for k, v in interaction[1].items())
        report["controls"]["arm_swap"][arm] = True
        contrasts = {view: {kind: deleted[view, arm][kind] - x for kind, x in deleted[view, "exact"].items()}
                     for view in VIEWS}
        contrasts["interaction"] = {kind: x - contrasts["original"][kind] for kind, x in contrasts["lowpass"].items()}
        filt, inter = brief(lowpass), brief(interaction)
        retained = eligible and all(v["conditional_95_basic"][1] < 0 for v in filt.values())
        directions = [int(v["conditional_95_basic"][0] > 0) - int(v["conditional_95_basic"][1] < 0)
                      for v in inter.values()]
        report["vs_bpe"][arm] = {"original": brief(original), "lowpass": filt, "interaction": inter,
            "deletions": {key: estimate_ranges(group) for key, group in contrasts.items()},
            "advantage_retained": bool(retained),
            "interaction_sign": directions[0] if eligible and directions[0] == directions[1] else 0}
    return report


def evaluate(out):
    lock = core.read(out / "pixel-contract.json")
    assert not lock["formal_data_read"] and not lock["scored_during_prepare"]
    assert all(core.sha(Path(p)) == h for p, h in lock["source_sha256"].items())
    manifest = core.read(out / "manifest.json")
    assert all(core.sha(Path(p)) == h for p, h in manifest["sources"].items())
    path = out / "common-rgb8.npz"
    assert core.sha(path) == lock["pixel_sha256"]
    previous = core.read(PAST / "report.json")
    assert not previous["formal_data_read"] and core.sha(PAST / "features.npz") == previous["features_sha256"]
    proc = core.ViTImageProcessor.from_pretrained(str(core.cover.ASSET), local_files_only=True)
    model = core.ViTForImageClassification.from_pretrained(str(core.cover.ASSET), local_files_only=True).eval()
    labels = np.asarray(lock["label"], dtype=np.uint8)
    gen, ref = draw_weights(labels)
    cases, features = {}, {"labels": labels}
    with np.load(path, allow_pickle=False) as rgb, np.load(PAST / "features.npz", allow_pickle=False) as baseline:
        refs = {v: core.cover.features(rgb[f"{v}_reference"], model, proc) for v in VIEWS}
        np.testing.assert_array_equal(refs["original"], baseline["reference"])
        features.update({f"{v}_reference": refs[v] for v in VIEWS})
        for power in core.BUDGETS:
            data = {(v, a): core.cover.features(rgb[f"{v}_{power}_{a}"], model, proc) for v in VIEWS for a in ARMS}
            for a in ARMS:
                np.testing.assert_array_equal(data["original", a], baseline[f"{power}_{a}"])
            passed = {name: sum(row["matched"] for row in lock["cases"][name]) for name in
                      ("reference", *(f"{power}_{a}" for a in ARMS))}
            eligible = passed["reference"] == 20 and all(passed[f"{power}_{a}"] == 12 for a in ARMS)
            row = score_budget(data, refs, labels, gen, ref, eligible)
            for a in ARMS:
                prior = previous["primary"]["paired_u"]["scores"][f"{power}_{a}"]["total"]["estimate"]
                np.testing.assert_allclose(row["scores"]["original"][a]["image"]["estimate"], prior, atol=1e-12, rtol=0)
            cases[power] = {**row, "guard": {"eligible": eligible, "matched": passed}}
            print(power, {a: [round(row["vs_bpe"][a][n]["image"]["estimate"], 5)
                              for n in ("original", "lowpass", "interaction")] for a in ("vae", "vq")}, flush=True)
            features.update({f"{v}_{power}_{a}": x for (v, a), x in data.items()})
    np.savez_compressed(out / "features.npz", **features)
    controls = read_image_controls(out, lambda rgb: core.cover.features(rgb, model, proc), gen, ref)
    core.save(out / "report.json", {"cases": cases, "features_sha256": core.sha(out / "features.npz"),
              "pixel_contract_sha256": core.sha(out / "pixel-contract.json"), "formal_data_read": False,
              "paired_repetitions": core.DRAWS, "primary_reference_n": 20, "generated_n_each": 12,
              "pixel_controls": controls})


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--phase", choices=("prepare", "evaluate"), required=True)
    cli.add_argument("--out", type=Path, required=True)
    options = cli.parse_args()
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    torch.set_num_threads(1)
    (prepare if options.phase == "prepare" else evaluate)(options.out)
