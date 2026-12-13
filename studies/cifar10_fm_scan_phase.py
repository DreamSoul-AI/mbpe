"""Measure 2x2 phase locking on the archived CIFAR-10 RGB8 budget panel."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import psutil

from cifar10_fm_frequency_bands import CELLS, PLAN, assets, decompose, digest, save, sha


PRIOR = Path("tmp/2026-12-07-cifar-band-budget/run")
LABELS = (*CELLS, "reference")
SEED, DRAWS = 291208022, 3999
SECTION = "### 2×2 扫描相位与高频偏离"


def signs(size):
    parity = (-1.) ** np.arange(size)
    y = np.broadcast_to(parity[:, None], (size, size))
    return np.stack((y, y.T, y * y.T))


def projection(image):
    size = image.shape[-2]
    return np.einsum("...yxc,kyx->...kc", image, signs(size)) / size**2


def power(coeff):
    return (coeff**2).sum(axis=(-2, -1)) / 3


def cross_power(coeff, weights):
    weighted = np.einsum("...n,nkc->...kc", weights, coeff)
    repeats = (weights**2).sum(axis=-1)
    return (power(weighted) - (weights**2) @ power(coeff)) / (weights.sum(axis=-1)**2 - repeats)


def gradient_stats(high, wrap):
    powers, coeffs = [], []
    for axis in (-3, -2):
        grad2 = (np.roll(high, -1, axis=axis) - high)**2
        if not wrap:
            grad2 = grad2[..., :30, :, :] if axis == -3 else grad2[..., :, :30, :]
        size_y, size_x = grad2.shape[-3:-1]
        phase = grad2.reshape(-1, size_y // 2, 2, size_x // 2, 2, 3).mean(axis=(1, 3))
        coeffs.append(np.einsum("...yxc,kyx->...kc", phase, signs(2)) / 4)
        powers.append(phase.mean(axis=(1, 2, 3)))
    return np.stack(powers, axis=1), np.stack(coeffs, axis=1)


def measure(high):
    coeff = projection(high)
    local = high.reshape(-1, 4, 8, 4, 8, 3).transpose(0, 1, 3, 2, 4, 5)
    local_coeff = projection(local)
    np.testing.assert_allclose(local_coeff.mean(axis=(1, 2)), coeff, atol=1e-15)
    global_power = power(coeff)
    local_power = power(local_coeff).mean(axis=(1, 2))
    total = (high**2).mean(axis=(1, 2, 3))
    common = (coeff.mean(axis=-1)**2).sum(axis=-1)
    assert np.all(common <= global_power + 1e-15)
    assert np.all(global_power <= local_power + 1e-15) and np.all(local_power <= total + 1e-15)
    fft = np.fft.fft2(high, axes=(1, 2)) / (32**2)
    np.testing.assert_allclose(fft[:, (16, 0, 16), (0, 16, 16), :], coeff, atol=1e-15)
    return {"E":total, "G":global_power, "L":local_power, "G_common":common,
            "G_color":global_power-common, "coeff":coeff,
            "central_G":power(projection(high[:, 2:-2, 2:-2])),
            "gradient":gradient_stats(high, True), "gradient_no_wrap":gradient_stats(high, False)}


def controls(high, x):
    coeff = projection(high)
    moved = np.stack([np.roll(high, (dy, dx), axis=(1, 2)) for dy, dx in ((0, 0), (0, 1), (1, 0), (1, 1))])
    np.testing.assert_allclose(projection(moved).mean(axis=0), 0, atol=1e-15)
    freq = lambda a: np.abs(np.fft.fft2(a, axes=(-3, -2))) / 1024
    amplitude_error = max(float(np.max(np.abs(freq(row) - freq(high)))) for row in moved)
    assert amplitude_error < 1e-15
    _, transposed = decompose(x.transpose(0, 2, 1, 3))
    np.testing.assert_allclose(projection(transposed), coeff[:, [1, 0, 2]], atol=1e-15)
    base = signs(32)[2, :, :, None] * np.array([1., -1., 0.]) / 8
    same = np.repeat(base[None], 4, axis=0)
    mixed = np.stack([np.roll(base, shift, axis=(0, 1)) for shift in ((0, 0), (0, 1), (1, 0), (1, 1))])
    np.testing.assert_array_equal(freq(same), freq(mixed))
    positive, negative = map(projection, (same, mixed))
    c_pos, c_neg = [float(cross_power(a, np.ones(4))) for a in (positive, negative)]
    positive_power = float(power(positive).mean())
    assert np.isclose(c_pos, positive_power) and np.isclose(c_neg, -positive_power/3)
    return {"real_roll_fft_max_error":amplitude_error, "real_roll_balanced_coeff_max_error":float(np.max(np.abs(projection(moved).mean(axis=0)))),
            "transpose_max_error":float(np.max(np.abs(projection(transposed)-coeff[:, [1, 0, 2]]))),
            "checker_equal_spectrum_power":positive_power, "checker_C_aligned":c_pos, "checker_C_balanced":c_neg}


def summarize(measured, weights):
    normalized = weights / weights.sum(axis=-1, keepdims=True)
    core = {k:normalized @ measured[k] for k in ("E", "G", "L", "G_common", "G_color", "central_G")}
    core["C"] = cross_power(measured["coeff"], weights)
    core["local_only"] = core["L"] - core["G"]
    core["remainder"] = core["E"] - core["L"]
    for name in ("gradient", "gradient_no_wrap"):
        totals, coeff = measured[name]
        avg = np.einsum("...n,ndkc->...dkc", normalized, coeff)
        core[name+"_fraction"] = np.sqrt((avg**2).sum(axis=(2, 3))/3) / (normalized @ totals)
    return core


def bootstrap(rng, count, cohorts):
    draw = np.concatenate([rng.integers(lo, hi, size=(DRAWS, hi-lo)) for lo, hi in cohorts], axis=1)
    return np.stack([np.bincount(row, minlength=count) for row in draw])


def interval(draws):
    return np.quantile(draws, (.025, .975), axis=0).tolist()


def share(point, draws, k, scale):
    denominator = interval(draws[scale])
    if denominator[0] <= 0 <= denominator[1] or point[scale] == 0:
        return None
    return {"point":float(point[k]/point[scale]), "ci95":interval(draws[k]/draws[scale])}


def contrast(a, b, wa, wb):
    solo_a, solo_b = [summarize(v, np.ones((1, len(v["E"])))) for v in (a, b)]
    ba, bb = summarize(a, wa), summarize(b, wb)
    point = {k:(solo_a[k]-solo_b[k])[0] for k in solo_a}
    draws = {k:ba[k]-bb[k] for k in ba}
    return {"statistics":{k:{"point":point[k].tolist(), "ci95":interval(draws[k])} for k in draws},
            "share_of_E":{k:share(point, draws, k, "E") for k in ("G", "L", "C", "G_color")}}


def phase_null(measures, rng):
    flips = signs(2).reshape(3, 4).T
    generated_phase = rng.integers(4, size=(DRAWS, 24))
    reference_phase = rng.integers(4, size=(DRAWS, 20))
    draws, points = [], []
    for i, m in enumerate(measures):
        phase = generated_phase if i < 4 else reference_phase
        coeff = m["coeff"]
        g, n = m["G"].mean(), len(coeff)
        summed = np.einsum("bnk,nkc->bkc", flips[phase], coeff)
        draws.append((power(summed) - n*g)/(n*(n-1)*g))
        points.append(float(cross_power(coeff, np.ones(n))/g))
    family_max = np.max(draws, axis=0)
    return {label:{"C_over_G":point,"null95_upper":float(np.quantile(draw,.95)),
                   "p_upper_family":float((1+np.count_nonzero(family_max >= point))/(DRAWS+1))}
            for label, point, draw in zip(LABELS, points, draws, strict=True)}


def load_panel():
    panel, ref, _, _, ids, _, _ = assets()
    prior = json.loads((PRIOR/"protocol.json").read_text(encoding="utf-8"))
    assert ids == prior["identities"] and prior["cells"] == list(CELLS)
    assert [[digest(img) for img in arm] for arm in panel] == prior["generated_sha256"]
    assert [digest(img) for img in ref] == prior["reference_sha256"]
    return panel, ref, prior


def run(out):
    started = perf_counter()
    plan = PLAN.read_text(encoding="utf-8").split(SECTION, 1)[1].split("\n### ", 1)[0]
    frozen = out/"frozen-plan.md"
    frozen.write_text(SECTION+plan, encoding="utf-8")
    panel, ref, prior = load_panel()
    inputs = [arm.astype(np.float64)/255 for arm in (*panel, ref)]
    high = [decompose(x)[1] for x in inputs]
    measured = [measure(h) for h in high]
    rng = np.random.default_rng(SEED)
    wg = bootstrap(rng, 24, ((0, 12), (12, 24)))
    wr = bootstrap(rng, 20, ((0, 20),))
    absolute = {}
    for label, m, w in zip(LABELS, measured, (*[wg]*4, wr), strict=True):
        base = summarize(m, np.ones((1,w.shape[1])))
        boot = summarize(m, w)
        absolute[label] = {k:{"point":v[0].tolist(),"ci95":interval(boot[k])} for k, v in base.items()}
        absolute[label]["G_per_mode"] = (m["coeff"]**2).mean(axis=(0,2)).tolist()
    excess = {label:contrast(m, measured[-1], wg, wr) for label,m in zip(CELLS, measured[:4], strict=True)}
    gaps = {str(budget):contrast(measured[j], measured[j+1], wg, wg) for j,budget in ((0,38),(2,40))}
    cohorts = {}
    for cohort, sl in (("old", slice(0,12)), ("new", slice(12,24))):
        cohorts[cohort] = {str(b):{k:float((measured[j][k][sl]-measured[j+1][k][sl]).mean()) for k in ("E","G","L","G_color")}
                           for j,b in ((0,38),(2,40))}
    fixture = controls(np.concatenate(high), np.concatenate(inputs))
    null = phase_null(measured, rng)
    main_score = json.loads((PRIOR/"report.json").read_text(encoding="utf-8"))["original_RGB8_DeiT_cubic_MMD2"]
    archive = {}
    for label, m in zip(LABELS, measured, strict=True):
        for k, values in m.items():
            if isinstance(values, tuple):
                archive[f"{label}_{k}_power"], archive[f"{label}_{k}_coeff"] = values
            else:
                archive[f"{label}_{k}"] = values
    np.savez_compressed(out/"per-image.npz",generated_weights=wg,reference_weights=wr,**archive)
    protocol = {k:prior[k] for k in ("cells", "training_seed", "identities", "generated_sha256", "reference_sha256")}
    protocol.update(source=sha(Path(__file__)), asset_reader=prior["source"], prior_sha256=sha(PRIOR/"protocol.json"),
                    frozen_plan=sha(frozen), seed=SEED, draws=DRAWS, formal_data_read=False)
    save(out/"protocol.json", protocol)
    save(out/"report.json", {"absolute":absolute, "excess_vs_reference":excess, "raw_minus_bpe":gaps,
         "cohorts":cohorts, "controls":fixture, "phase_randomization":null,
         "original_deit_cubic":main_score,"run_seconds":perf_counter()-started,"formal_data_read":False})
    print("End of fixed-phase analysis", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    args.out.mkdir(parents=True, exist_ok=False)
    run(args.out)
