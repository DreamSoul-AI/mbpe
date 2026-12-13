"""Test same-length spelling scores with the two frozen dense BPE-80 endpoints."""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np
import psutil
import torch

import cifar10_fm_byte_weight as inputs


ROOT = Path("tmp/2026-12-10-cifar-bpe-spelling")
GRID = (.25, .5, 1., 2.)
MODES = ("native", "frequency", "shuffle", "spelling")
GROUPS = ("multi", "low_fit_count", "high_fit_count", "collision_bag", "against_frequency")
SHUFFLE_SEED, BOOT_SEED = 291210409, 291210410
read, save, sha = inputs.read, inputs.save, inputs.sha


def tables(words, train):
    length = np.asarray(list(map(len, words)))
    counts = np.bincount(np.concatenate(train), minlength=len(words))
    assert len(counts) == len(words) == 1280
    matrix = np.stack([np.bincount(list(w), minlength=256) / len(w) for w in words], axis=1)
    np.testing.assert_allclose(matrix.sum(0), 1., atol=1e-15, rtol=0)
    bins = np.floor(np.log2(1 + counts)).astype(np.int64)
    perm, bags, rng = np.arange(len(words)), defaultdict(list), np.random.default_rng(SHUFFLE_SEED)
    for size in np.unique(length):
        for f in np.unique(bins[length == size]):
            ids = np.flatnonzero((length == size) & (bins == f))
            if size > 1 and len(ids) > 1:
                ids = rng.permutation(ids)
                perm[ids] = np.roll(ids, 1)
    for i, word in enumerate(words):
        if length[i] > 1:
            bags[bytes(sorted(word))].append(i)
    collisions = [group for group in bags.values() if len(group) > 1]
    collision = np.zeros(len(words), dtype=bool)
    for group in collisions:
        collision[group] = True
        assert np.array_equal(matrix[:, group], np.repeat(matrix[:, group[:1]], len(group), axis=1))
    assert np.array_equal(length[perm], length) and np.array_equal(bins[perm], bins)
    assert np.array_equal(np.sort(perm), np.arange(len(words)))
    changed_bag = np.any(matrix != matrix[:, perm], axis=0)
    return {"width": length, "counts": counts, "matrix": matrix, "perm": perm, "bins": bins,
            "collision": collision, "changed_bag": changed_bag}, collisions


def partition(code):
    codes = {}
    for n in np.unique(code["width"]):
        if n == 1:
            continue
        ids = np.flatnonzero(code["width"] == n)
        codes[int(n)] = {"id": torch.from_numpy(ids), "basis": torch.from_numpy(code["matrix"][:, ids].copy()),
                        "order": torch.from_numpy(np.searchsorted(ids, code["perm"][ids])),
                        "prior": torch.from_numpy(np.log(code["counts"][ids] + .5)),
                        "count": torch.from_numpy(code["counts"][ids]),
                        "collision": torch.from_numpy(code["collision"][ids])}
    return codes


def group_for(z, group):
    native = z[:, group["id"]]
    spelling = z[:, :256].log_softmax(1) @ group["basis"]
    return native, group["prior"][None, :], spelling[:, group["order"]], spelling


def content(z, local):
    return z.logsumexp(1) - z.gather(1, local[:, None])[:, 0]


def preserve_mass(native, tilted):
    before = native.logsumexp(1)
    adjusted = tilted + (before - tilted.logsumexp(1))[:, None]
    err = float((adjusted.logsumexp(1) - before).abs().max())
    assert err < 1e-11
    return adjusted, err


def full_position_check(z, choices, alpha, beta):
    before = z.logsumexp(1)
    variants = [z.clone() for _ in range(3)]
    worst = 0.
    for group in choices.values():
        native, freq, shuffle, spell = group_for(z, group)
        for array, perturb in zip(variants, (beta * freq, alpha * shuffle, alpha * spell), strict=True):
            new, err = preserve_mass(native, native + perturb)
            array[:, group["id"]] = new
            worst = max(err, worst)
    for result in variants:
        assert torch.equal(result[:, :256], z[:, :256])
        worst = max(worst, float((result.logsumexp(1) - before).abs().max()))
    assert worst < 1e-11
    return worst


def read_inputs():
    manifest, words, data, _ = inputs.width.packed_streams()
    fit, dev = data["fit", "bpe"], data["dev", "bpe"]
    codec, collisions = tables(words, fit)
    receipt = sha(inputs.panels.CODEC / "fit80-bpe.json")
    return manifest, words, fit, dev, codec, collisions, receipt


def model_at(seed, manifest, receipt):
    old, digest = inputs.checkpoint(seed, manifest["fit_identities"], receipt)
    model = inputs.flow.pilot.Endpoint(1280)
    model.load_state_dict(old["model"], strict=True)
    return model.eval(), digest


@torch.inference_mode()
def train_coefficients(out):
    start = perf_counter()
    meta, words, rows, _, code, collisions, receipt = read_inputs()
    choices = partition(code)
    widths = torch.from_numpy(code["width"])
    per_stage, ckpts = {}, {}
    for seed in inputs.CHECKPOINTS:
        model, ckpts[seed] = model_at(seed, meta, receipt)
        per_stage[seed] = []
        for phase in range(len(inputs.PHASES)):
            sums = np.zeros((2, len(GRID)), dtype=np.float64)
            total_native, byte_count = 0., 0
            for _, x, time, target, active in inputs.panels.noisy_pairs(rows, 0, phase):
                logits, y = model(x, time, active).transpose(1, 2)[active], target[active]
                for n, group in choices.items():
                    selected = widths[y] == n
                    if not selected.any():
                        continue
                    native, freq, _, spell = group_for(logits[selected].double(), group)
                    ids = torch.searchsorted(group["id"], y[selected])
                    total_native += float(content(native, ids).sum())
                    byte_count += n * len(ids)
                    for i, perturb in enumerate((freq, spell)):
                        for j, alpha in enumerate(GRID):
                            sums[i, j] += float(content(native + alpha * perturb, ids).sum())
            per_stage[seed].append({"content": (sums / byte_count).tolist(), "native": total_native / byte_count,
                                    "byte_denominator": byte_count})
    pooled = np.mean([stage["content"] for values in per_stage.values() for stage in values], axis=0)
    beta, alpha = [GRID[i] for i in pooled.argmin(1)]
    sources = [Path(__file__), ROOT / "protocol.md", inputs.width.LEDGER, inputs.panels.PREVIOUS / "protocol.json",
               inputs.panels.CODEC / "report.json", inputs.panels.CODEC / "fit80-bpe.json", Path(inputs.__file__)]
    sources.extend(path / name for path in inputs.CHECKPOINTS.values()
                   for name in ("bpe80-38.pt", "protocol.json", "report.json"))
    out.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(out / "fitted-words.npz", **code)
    save(out / "fit-lock.json", {"sources": {str(p): sha(p) for p in sources}, "checkpoint_sha": ckpts,
         "fit": meta["fit_identities"], "dev": meta["dev_identities"], "dictionary_sha": receipt,
         "fit_only": True, "dev_scores_read": False, "formal_data_read": False,
         "code_sha": sha(out / "fitted-words.npz"), "fit_scores": per_stage, "pooled_grid": pooled.tolist(),
         "grid": GRID, "alpha": alpha, "beta": beta, "collision_groups": collisions,
         "collision_words": [[words[i].hex() for i in group] for group in collisions],
         "permutation_token_changes": int((code["perm"] != np.arange(1280)).sum()),
         "permutation_bag_changes": int(code["changed_bag"].sum()), "seconds": perf_counter() - start})
    print("Frozen spelling", alpha, "frequency", beta, "same-bag groups", len(collisions), flush=True)


def summarize(data, denom):
    draw = np.random.default_rng(BOOT_SEED).integers(len(denom), size=(1999, len(denom)))
    report = {}
    for i, case in enumerate(GROUPS):
        report[case] = {}
        for j, unit in enumerate(("per_token", "per_byte")):
            count = denom[:, i, j]
            if not count.sum():
                report[case][unit] = None
                continue
            totals = data[:, i, :]
            points = totals.sum(0) / count.sum()
            d = count[draw].sum(1)
            contrast = totals[:, 3:4] - totals[:, :3]
            samples = contrast[draw][d > 0].sum(1) / d[d > 0, None]
            report[case][unit] = {"n": int(count.sum()), "scores": dict(zip(MODES, points.tolist(), strict=True)),
                "spelling_minus": {name: {"estimate": float(points[3] - points[k]),
                    "ci95": np.quantile(samples[:, k], [.025, .975]).tolist()} for k, name in enumerate(MODES[:3])},
                "empty_draws": int((d == 0).sum())}
    return report


@torch.inference_mode()
def evaluate(out):
    start = perf_counter()
    lock = read(out / "fit-lock.json")
    assert lock["fit_only"] and not lock["dev_scores_read"] and not lock["formal_data_read"]
    assert all(sha(Path(k)) == v for k, v in lock["sources"].items())
    assert sha(out / "fitted-words.npz") == lock["code_sha"]
    meta, _, _, rows, code, collisions, receipt = read_inputs()
    assert meta["fit_identities"] == lock["fit"] and meta["dev_identities"] == lock["dev"]
    assert receipt == lock["dictionary_sha"] and collisions == lock["collision_groups"]
    with np.load(out / "fitted-words.npz", allow_pickle=False) as packet:
        for key, value in code.items():
            np.testing.assert_array_equal(value, packet[key])
    widths = torch.from_numpy(code["width"])
    choices = partition(code)
    alpha, beta = lock["alpha"], lock["beta"]
    stats, payload, checks = {}, {}, {}
    first_pair = collisions[0] if collisions else []
    for seed in inputs.CHECKPOINTS:
        model, digest = model_at(seed, meta, receipt)
        assert digest == lock["checkpoint_sha"][str(seed)]
        stats[seed], checks[seed] = [], []
        for phase in range(len(inputs.PHASES)):
            sums = np.zeros((20, len(GROUPS), 4), dtype=np.float64)
            den = np.zeros((20, len(GROUPS), 2), dtype=np.int64)
            err = collision_err = 0.
            for batch, x, t, y, active in inputs.panels.noisy_pairs(rows, 1, phase):
                logits = model(x, t, active).transpose(1, 2)
                if batch == 0:
                    err = full_position_check(logits[active][:64].double(), choices, alpha, beta)
                    if first_pair:
                        support = choices[int(widths[first_pair[0]])]
                        n, _, _, spelling = group_for(logits[active][:64].double(), support)
                        p, q = torch.searchsorted(support["id"], torch.as_tensor(first_pair[:2])).tolist()
                        adjusted, _ = preserve_mass(n, n + alpha * spelling)
                        collision_err = float(((n[:, p] - n[:, q]) - (adjusted[:, p] - adjusted[:, q])).abs().max())
                        assert collision_err < 1e-11
                for local in range(2):
                    image = 2 * batch + local
                    z, target = logits[local, active[local]], y[local, active[local]]
                    for length, group in choices.items():
                        valid = widths[target] == length
                        if not valid.any():
                            continue
                        ids = torch.searchsorted(group["id"], target[valid])
                        n, freq, shuffle, spelling = group_for(z[valid].double(), group)
                        arms = [n]
                        for perturb in (beta * freq, alpha * shuffle, alpha * spelling):
                            projected, delta = preserve_mass(n, n + perturb)
                            err = max(err, delta)
                            arms.append(projected)
                        values = torch.stack([content(v, ids) for v in arms], dim=1)
                        k = group["count"]
                        prim = spelling.gather(1, ids[:, None])[:, 0]
                        conflict = (k[ids] < k.double().quantile(.5)) & (prim > spelling.quantile(.5, dim=1))
                        groups = (torch.ones_like(ids, dtype=torch.bool), k[ids] <= 32, k[ids] > 32,
                                  group["collision"][ids], conflict)
                        for j, selected in enumerate(groups):
                            count = int(selected.sum())
                            sums[image, j] += values[selected].sum(0).numpy()
                            den[image, j] += [count, count * length]
            stats[seed].append(summarize(sums, den))
            payload[f"sums_{seed}_{phase}"], payload[f"den_{seed}_{phase}"] = sums, den
            checks[seed].append({"phase": inputs.PHASES[phase], "max_log_mass_delta": err,
                                 "same_bag_log_odds_delta": collision_err})
            print(seed, inputs.PHASES[phase], stats[seed][-1]["multi"]["per_byte"]["spelling_minus"], flush=True)
    final = [rows[-1]["multi"]["per_byte"]["spelling_minus"] for rows in stats.values()]
    gate = all(v["estimate"] <= -.001 and v["ci95"][1] < 0 for row in final for v in row.values())
    np.savez_compressed(out / "per-image.npz", **payload)
    save(out / "report.json", {"lock_sha": sha(out / "fit-lock.json"), "formal_data_read": False,
         "per_image_sha": sha(out / "per-image.npz"), "scores": stats, "invariants": checks,
         "decode_gate_passes": gate, "seconds": perf_counter() - start})
    print("Decode gate", gate, flush=True)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--phase", choices=("fit", "evaluate"), required=True)
    args = cli.parse_args()
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    torch.set_num_threads(1)
    assert psutil.virtual_memory().available >= 4 * 2**30
    {"fit": train_coefficients, "evaluate": evaluate}[args.phase](args.out)
