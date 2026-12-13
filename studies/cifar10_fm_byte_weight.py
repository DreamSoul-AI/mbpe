"""Compare token and expanded-byte weights at the frozen BPE-80 flow checkpoints."""

from argparse import ArgumentParser
from copy import deepcopy
from pathlib import Path
from time import perf_counter

import numpy as np
import psutil
import torch
from torch.nn import functional as F

import cifar10_bpe80_lowrank_head as panels
import cifar10_fm_backbone_width as width
from cifar10_fm_compute import convolution_terms
from cifar10_fm_cost_ledger import FROZEN, read, sha
from cifar10_fm_length_template import save


ROOT = Path("tmp/2026-12-10-cifar-bpe-byte-weight")
CHECKPOINTS = {291203: panels.CHECKPOINT, 291204: Path("tmp/2026-12-02-cifar-bpe80-blind-seeds/291204/verified")}
MODES = ("word", "byte_divisor", "byte_weight")
GROUPS = ("all", "single", "multi", "two", "three_plus")
TERMS = ("length", "content", "total")
PHASES = (2/16, 8/16, 15/16)
BOOT_SEED, DRAWS = 291210289, 1999
NCLASS = 1280
flow = width.flow


def checkpoint(seed, identities, dictionary):
    root = CHECKPOINTS[seed]
    path = root / "bpe80-38.pt"
    info, report = (read(root / key) for key in ("protocol.json", "report.json"))
    assert sha(path) == report["checkpoint_sha256"] and report["steps"] == 243
    pack = torch.load(path, map_location="cpu", weights_only=True)
    assert all(info[k] == v for k, v in pack["binding"].items())
    assert info["power"] == pack["power"] == 38 and info["training_seed"] == seed
    assert info["vocabulary_sha256"] == dictionary and info["frozen_protocol_sha256"] == sha(FROZEN)
    assert info["fit_sha256"] == identities and info["classes"] == NCLASS and not info["reference_loaded"]
    old = pack["state"]
    assert len(old["trace"]) == 243
    assert all(int(row["step"]) == 243 for row in old["optimizer"]["state"].values())
    return old, sha(path)


def masks(spans):
    return (torch.ones_like(spans, dtype=torch.bool), spans == 1, spans > 1, spans == 2, spans >= 3)


def objectives(z, y, widths):
    active = y != -100
    sizes = widths[y.masked_fill(~active, 0)] * active
    count, size = int(active.sum()), int(sizes.sum())
    assert size == 6144 and (y[active] < NCLASS).all()
    values = F.cross_entropy(z, y, reduction="none")
    norm = sizes * (count / size)
    torch.testing.assert_close(norm.sum(), torch.tensor(float(count)), atol=.001, rtol=0)
    assert (values[~active] == 0).all() and (norm[~active] == 0).all()
    return (F.cross_entropy(z, y), values.sum() / size, (values * norm).sum() / count), sizes


def terms(z, y, widths):
    z = z.double()
    truth = z.gather(1, y[:, None])[:, 0]
    total = z.logsumexp(1)
    spans = widths[y]
    within = torch.empty_like(total)
    for length in spans.unique():
        rows = spans == length
        within[rows] = z[rows][:, widths == length].logsumexp(1)
    result = torch.stack((total - within, within - truth, total - truth), dim=1)
    torch.testing.assert_close(result[:, 0] + result[:, 1], result[:, 2], atol=1e-11, rtol=0)
    return result


def fit_batch(rows, pair, phase, batch):
    time = torch.full((2,), PHASES[phase])
    return width.train_input(rows, pair, NCLASS, time, 291210250 + 1000 * phase + batch)[:2] + (time,)


def instantiate(old):
    model = flow.pilot.Endpoint(NCLASS)
    model.load_state_dict(old["model"], strict=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
    optimizer.load_state_dict(deepcopy(old["optimizer"]))
    return model, optimizer


def one_step(old, widths, x, y, time):
    models, audit = {}, {}
    reference_logits = None
    for index, mode in enumerate(MODES):
        model, optimizer = instantiate(old)
        shapes = []
        layers = (model.input, model.body, model.head)
        hooks = [layer.register_forward_hook(lambda _, ins, out: shapes.append((list(ins[0].shape), list(out.shape))))
                 for layer in layers]
        z = model(x, time, y != -100)
        for hook in hooks:
            hook.remove()
        actual = convolution_terms(shapes, [tuple(layer.weight.shape) for layer in layers])
        costs = {k: sum(v.values()) for k, v in actual.items()}
        assert costs == flow.cost(model, x.numel())
        if reference_logits is None:
            reference_logits = z.detach().clone()
        else:
            assert torch.equal(reference_logits, z.detach())
        losses, sizes = objectives(z, y, widths)
        params = tuple(model.parameters())
        grad_z, *grad_params = torch.autograd.grad(losses[index], (z, *params))
        active = y != -100
        row_grad = grad_z.square().sum(1)
        assert (row_grad[~active] == 0).all()
        flat = torch.cat([g.flatten() for g in grad_params]).double()
        row_sizes = sizes[active]
        if index == 0:
            g0, p0 = grad_z, flat
        else:
            factor = int(active.sum()) / int(sizes.sum())
            expected = g0 * (factor if mode == "byte_divisor" else (factor * sizes)[:, None, :])
            torch.testing.assert_close(grad_z, expected, atol=2e-9, rtol=2e-6)
            if mode == "byte_divisor":
                torch.testing.assert_close(flat, p0 * factor, atol=1e-6, rtol=5e-5)
        group_grad = {name: float(row_grad[active][mask].sum()) for name, mask in zip(GROUPS, masks(row_sizes), strict=True)}
        if mode != "byte_divisor":
            for parameter, gradient in zip(params, grad_params, strict=True):
                parameter.grad = gradient
            optimizer.step()
            models[mode] = model.eval()
        audit[mode] = {"loss": float(losses[index].detach()), "logit_gradient_sq": group_grad,
                       "model_grad_l2": float(flat.norm()), "cosine": float(F.cosine_similarity(flat, p0, dim=0)),
                       "work": sum(costs.values()), "actual_shapes": shapes, "pad_gradient_sq": 0,
                       "performed_optimizer_step": mode != "byte_divisor"}
    counts = {label: [int(mask.sum()), int(row_sizes[mask].sum())]
              for label, mask in zip(GROUPS, masks(row_sizes), strict=True)}
    return models, audit, counts


@torch.inference_mode()
def evaluate(model, rows, widths, phase):
    values, counts = [], []
    for _, x, time, y, active in panels.noisy_pairs(rows, 1, phase):
        z = model(x, time, active)
        for j in range(2):
            target = y[j, active[j]]
            spans = widths[target]
            table = terms(z[j, :, active[j]].T, target, widths)
            strata = masks(spans)
            values.append(np.stack([torch.stack((table[m].sum(0), (table[m] * spans[m, None]).sum(0))).numpy()
                                    for m in strata]))
            counts.append([[int(m.sum()), int(spans[m].sum())] for m in strata])
    return np.stack(values), np.asarray(counts)


def paired(first, second, counts):
    diff = second - first
    indexes = np.random.default_rng(BOOT_SEED).integers(len(counts), size=(DRAWS, len(counts)))
    result = {}
    for j, group in enumerate(GROUPS):
        result[group] = {}
        for name, numerator, denominator in (("per_token", 0, 0), ("per_byte", 0, 1), ("span_weighted", 1, 1)):
            a, d = diff[:, j, numerator], counts[:, j, denominator]
            before, after = first[:, j, numerator], second[:, j, numerator]
            real = d.sum()
            boot_d = d[indexes].sum(1)
            draws = a[indexes][boot_d > 0].sum(1) / boot_d[boot_d > 0, None]
            result[group][name] = {"count": int(real), "before": (before.sum(0) / real).tolist(),
                "after": (after.sum(0) / real).tolist(), "delta": (a.sum(0) / real).tolist(),
                "ci95": np.quantile(draws, [.025, .975], axis=0).T.tolist(),
                "empty_draws": int((boot_d == 0).sum())}
    return result


def run(out):
    out.mkdir(parents=True, exist_ok=False)
    started = perf_counter()
    manifest, words, data, schedule = width.packed_streams()
    widths = torch.tensor(list(map(len, words)))
    dictionary = sha(panels.CODEC / "fit80-bpe.json")
    fit, dev = data["fit", "bpe"], data["dev", "bpe"]
    bound = [Path(__file__), ROOT / "protocol.md", width.LEDGER, panels.PREVIOUS / "protocol.json",
             panels.CODEC / "report.json", panels.CODEC / "fit80-bpe.json"]
    for path in CHECKPOINTS.values():
        bound.extend(path / k for k in ("protocol.json", "report.json", "bpe80-38.pt"))
    save(out / "lock.json", {"files": {str(p): sha(p) for p in bound}, "fit": manifest["fit_identities"],
         "dev": manifest["dev_identities"], "batches": schedule[:2].tolist(), "phases": PHASES,
         "fit_and_dev_rgb8_verified": 100, "formal_data_read": False})
    audit, scores, payload = {}, {}, {}
    for seed in CHECKPOINTS:
        old, digest = checkpoint(seed, manifest["fit_identities"], dictionary)
        audit[seed], scores[seed] = [], []
        for phase in range(3):
            snapshots = []
            for batch, pair in enumerate(schedule[:2]):
                x, y, time = fit_batch(fit, pair, phase, batch)
                models, grad, count = one_step(old, widths, x, y, time)
                audit[seed].append({"phase": PHASES[phase], "pair": pair.tolist(), "losses": grad, "counts": count,
                                   "checkpoint_sha256": digest, "state": width.digest(x), "target": width.digest(y)})
                a, denom = evaluate(models["word"], dev, widths, phase)
                b, verify = evaluate(models["byte_weight"], dev, widths, phase)
                np.testing.assert_array_equal(denom, verify)
                snapshots.append((a, b))
            word, byte = np.mean(snapshots, axis=0)
            scores[seed].append(paired(word, byte, denom))
            payload[f"components_{seed}_{phase}"] = np.stack((word, byte))
            payload[f"counts_{seed}_{phase}"] = denom
            print(seed, PHASES[phase], "dev multi", scores[seed][-1]["multi"]["per_byte"]["delta"], flush=True)
    gate_rows = {}
    for seed, stages in scores.items():
        late = stages[-1]
        multi = late["multi"]["per_byte"]
        gate_rows[seed] = {"multi_content": multi["delta"][1], "multi_content_upper": multi["ci95"][1][1],
            "overall": late["all"]["per_byte"]["delta"][2],
            "single_upper": [s["single"]["per_byte"]["ci95"][2][1] for s in stages]}
    passed = all(row["multi_content"] <= -.0005 and row["multi_content_upper"] < 0 and row["overall"] <= 0
                 and max(row["single_upper"]) <= .001 for row in gate_rows.values())
    np.savez_compressed(out / "per-image.npz", **payload)
    save(out / "report.json", {"formal_data_read": False, "lock_sha256": sha(out / "lock.json"),
         "gradients": audit, "scores": scores, "short_train_gate": {"passes": passed, "rows": gate_rows},
         "per_image_sha256": sha(out / "per-image.npz"), "seconds": perf_counter() - started})
    print("Gate", passed, gate_rows, flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    torch.set_num_threads(1)
    assert psutil.virtual_memory().available >= 4 * 2**30
    run(args.out)
