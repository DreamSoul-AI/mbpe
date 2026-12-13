"""Train a matched BPE flow readout on adjacent or same-image distant noisy words."""

import argparse
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np
import psutil
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.flop_counter import FlopCounterMode

from cifar10_bpe_discrete_fm import BATCH, EMBED, WIDTH, Endpoint, baseline, transition
from cifar10_bpe_fit_exposure import encode, table
from cifar10_fm_compute import CompleteBudget
from cifar10_fm_cost_ledger import FROZEN, batches, cost, read, sha
from cifar10_fm_endpoint24 import save_json, save_object
from cifar10_fm_refresh_oracle import masks_from_noise
from cifar10_fm_token_neighbor import ROOT, STREAMS, V, VOCAB, measure


PRIOR = ROOT / "2026-12-04-cifar-token-neighbor/verified"
ARMS = ("local", "distant")
TIMES = (0.75, 15 / 16)
SHIFT = 127
DRAWS = 4
SEED = 291203
TARGET = 2**36
PAD = V


def digest(array):
    return sha256(array.tobytes()).hexdigest()


def routes(active):
    """Both arms have identical valid context positions and directional slots."""
    length = active.sum(dim=1, keepdim=True)
    position = torch.arange(active.shape[1], device=active.device)[None, :]
    far = (position + SHIFT) % length
    allowed = (position > 0) & (position + 1 < length) & (far > 0) & (far + 1 < length)
    center = (position.expand_as(active), far)
    left_right = torch.stack([torch.stack((i - 1, i + 1), dim=1) for i in center])
    # Invalid lookups use index zero as a sentinel and are masked before embedding.
    return left_right.masked_fill(~allowed[None, :, None], 0), allowed


class NeighborEndpoint(Endpoint):
    def __init__(self):
        super().__init__(V)
        self.neighbors = nn.Conv1d(2 * EMBED, WIDTH, 1, bias=False)
        nn.init.zeros_(self.neighbors.weight)

    def forward(self, state, time, active, indices, allowed):
        context = state.gather(1, indices.flatten(1)).reshape_as(indices)
        context = context.masked_fill(~allowed[:, None], PAD)
        embeds = self.embedding(context).permute(0, 1, 3, 2).flatten(1, 2)
        residual = self.neighbors(embeds)
        return self.head(self.hidden(state, time, active) + residual)


def prepare_streams():
    roles = read(FROZEN)["roles"]
    fit, development, checked = baseline.roles.image_roles()
    assert all(roles[k] == checked[k] for k in ("fit", "seen_diagnostic"))
    assert len(set(roles["fit"] + roles["seen_diagnostic"])) == 100
    codec = table(VOCAB)
    fit_rows, dev_rows = encode(codec, fit), encode(codec, development)
    with np.load(STREAMS, allow_pickle=False) as f:
        np.testing.assert_array_equal(np.concatenate(fit_rows), f["fit80_ids"])
        np.testing.assert_array_equal([len(x) for x in fit_rows], f["fit80_lengths"])
    return roles, fit_rows, dev_rows


def padded(rows):
    width = max(map(len, rows))
    target = torch.full((len(rows), width), -100, dtype=torch.long)
    for image, row in enumerate(rows):
        target[image, :len(row)] = torch.as_tensor(row.copy(), dtype=torch.long)
    return target, target != -100


def update_work(width):
    _, layers = cost("bpe", width)
    route_forward = 2 * BATCH * width * WIDTH * (2 * EMBED)
    layers["neighbors"] = {k: route_forward for k in ("forward", "input_grad", "weight_grad")}
    return {k: sum(parts.values()) for k, parts in layers.items()}


def frozen_windows(changed, allowed, time):
    usable = changed & allowed
    windows = []
    for width in ((2, 3, 4) if time == TIMES[0] else (2,)):
        for start in range(0, len(usable) - width + 1, width):
            if usable[start:start + width].all():
                windows.append([start, width])
    return windows


def noise_seed(time_index, draw, image):
    return 1803000000 + 10000 * time_index + 100 * draw + image


def freeze(out):
    approved = read(PRIOR / "manifest.json")
    assert not approved["formal_reference_or_manifest_loaded"]
    assert sha(VOCAB) == approved["sha256"][str(VOCAB)]
    assert sha(STREAMS) == approved["sha256"][str(STREAMS)]
    checkpoint = approved["checkpoint"]
    expect = Path(checkpoint["path"]).parent / "protocol.json"
    assert sha(expect) == checkpoint["protocol_sha256"]
    assert sha(Path(checkpoint["path"])) == checkpoint["sha256"]
    roles, fit, dev = prepare_streams()
    assert read(expect)["fit_sha256"] == roles["fit"]
    ledger, plan = CompleteBudget(TARGET), []
    time_rng = torch.Generator().manual_seed(SEED + 310000)
    for i, pair in enumerate(batches(SEED, len(fit))):
        width = max(len(fit[k]) for k in pair)
        cost_parts = update_work(width)
        work = sum(cost_parts.values())
        if not ledger.fits_closer(work):
            next_flop = work
            break
        ledger.commit(work)
        plan.append({"pair": pair, "width": width, "flop": cost_parts,
                     "time": torch.rand(BATCH, generator=time_rng).tolist(), "noise_seed": SEED + 420000 + i})
    ledger.check()
    panel = []
    for time_index, time in enumerate(TIMES):
        for draw in range(DRAWS):
            for image, y in enumerate(dev):
                seed = noise_seed(time_index, draw, image)
                seen, attempted, collision, changed = masks_from_noise(y, seed, time, V)
                _, permitted = routes(torch.ones((1, len(y)), dtype=torch.bool))
                panel.append({"time": time, "draw": draw, "image": image, "seed": seed, "width": len(y),
                              "seen_sha256": digest(seen), "attempted_sha256": digest(attempted),
                              "changed_sha256": digest(changed), "collisions": int(collision.sum()),
                              "windows": frozen_windows(changed, permitted[0].numpy(), time)})
    retained_old = [{"image": approved["rows"][r["identity"]]["index"],
                     "seed": approved["rows"][r["identity"]]["training_noise_seed"], **r}
                    for r in approved["windows"] if r["time"] == "earlier"]
    save_json(out / "manifest.json", {"prior_sha256": sha(PRIOR / "manifest.json"), "checkpoint": checkpoint,
              "source_sha256": sha(Path(__file__)), "vocab_sha256": sha(VOCAB), "roles_sha256": sha(FROZEN),
              "fit": roles["fit"], "dev": roles["seen_diagnostic"], "arms": ARMS, "shift": SHIFT,
              "order_seed": SEED, "train": plan, "conv_target": TARGET, "planned_flop": ledger.total,
              "next_update_flop": next_flop, "lr": .001, "dev_panel": panel, "old_windows": retained_old,
              "full_gate": {"top8_gain": .005, "top8_ci_lower": 0., "argmax_gain": 0., "nll_ci_upper": .01},
              "bootstrap": {"seed": 9128024, "repeats": 8000}, "formal_reference_loaded": False})
    print("frozen", len(plan), ledger.total, len(panel), sha(out / "manifest.json"), flush=True)


def make_model(manifest, device):
    torch.manual_seed(SEED)
    model = NeighborEndpoint()
    path = Path(manifest["checkpoint"]["path"])
    assert sha(path) == manifest["checkpoint"]["sha256"]
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    binding = checkpoint["binding"]
    assert checkpoint["power"] == 38 and binding["arm"] == "bpe80"
    assert binding["training_seed"] == SEED and binding["fit_sha256"] == manifest["fit"]
    assert binding["vocabulary_sha256"] == manifest["vocab_sha256"]
    assert binding["frozen_protocol_sha256"] == manifest["roles_sha256"]
    result = model.load_state_dict(checkpoint["state"]["model"], strict=False)
    assert result.missing_keys == ["neighbors.weight"] and not result.unexpected_keys
    return model.to(device)


def input_batches(fit, plan):
    for batch in plan:
        y, active = padded([fit[i] for i in batch["pair"]])
        time = torch.tensor(batch["time"])
        rng = torch.Generator().manual_seed(batch["noise_seed"])
        seen = transition(y, time, V, rng).masked_fill(~active, PAD)
        assert y.shape == (BATCH, batch["width"])
        yield seen, time, active, y


def model_score(model, observed, time, active, indices, allowed, y):
    # The forward signature carries neither the supervised value nor replacement metadata.
    logits = model(observed, time, active, indices, allowed)
    return F.cross_entropy(logits, y), logits


def arrange_training(model, fit, plan, axis, device, out):
    optim = torch.optim.AdamW(model.parameters(), lr=.001)
    ledger, audit = [], {}
    started = perf_counter()
    for step, data in enumerate(input_batches(fit, plan)):
        seen, time, active, y = [a.to(device) for a in data]
        indices, allowed = routes(active)
        optim.zero_grad(set_to_none=True)
        if step == 0:
            with FlopCounterMode(display=False) as counter:
                loss, initial = model_score(model, seen, time, active, indices[axis], allowed, y)
                loss.backward()
            expected = sum(plan[0]["flop"].values())
            assert counter.get_total_flops() == expected, (counter.get_total_flops(), expected)
            assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
            assert model.neighbors.weight.grad.abs().sum() > 0
            assert model.embedding.weight.grad[PAD].abs().sum() == 0
            alternative = model(seen, time, active, indices[1 - axis], allowed)
            torch.testing.assert_close(alternative, initial, atol=0., rtol=0.)
            modified = torch.where(active, seen, torch.zeros_like(seen))
            torch.testing.assert_close(model(modified, time, active, indices[axis], allowed), initial, atol=0., rtol=0.)
            probe = out / f"probe-{ARMS[axis]}.npz"
            save_object(probe, {"axis": axis}, observed=data[0].numpy(), time=data[1].numpy(),
                        active=data[2].numpy(), target=data[3].numpy(),
                        indices=indices.cpu().numpy(), allowed=allowed.cpu().numpy())
            audit = {"profiled_flop": expected, "probe_sha256": sha(probe),
                     "identical_initial_and_pad_invariant": True}
        else:
            loss, _ = model_score(model, seen, time, active, indices[axis], allowed, y)
            loss.backward()
        optim.step()
        ledger.append({"loss": float(loss.detach()), "seen_sha256": digest(data[0].numpy()),
                       "target_sha256": digest(data[3].numpy()), "times_sha256": digest(data[1].numpy()),
                       "active": int(data[2].sum()), "context_tokens": int(allowed.sum()) * 2,
                       "index_storage_bytes": indices[axis].numel() * indices.element_size(),
                       "conv_flop": sum(plan[step]["flop"].values())})
    assert np.isfinite([r["loss"] for r in ledger]).all()
    saved = out / f"{ARMS[axis]}.pt"
    torch.save({k: v.cpu() for k, v in model.state_dict().items()}, saved)
    audit.update({"path": str(saved), "sha256": sha(saved), "train_wall_s": perf_counter() - started,
                  "ledger": ledger, "parameters": sum(p.numel() for p in model.parameters())})
    return audit


@torch.inference_mode()
def evaluate(models, dev, manifest, out, device):
    rows, objects = [], out / "scores"
    objects.mkdir()
    for item in manifest["dev_panel"] + [
        {"image": r["image"], "time": TIMES[0], "seed": r["seed"], "draw": -1, "windows": []}
        for r in manifest["old_windows"] if r["length"] == 2
    ]:
        image, time, draw = (item[key] for key in ("image", "time", "draw"))
        target = dev[image]
        seen, attempted, collision, changed = masks_from_noise(target, item["seed"], time, V)
        active = torch.ones((1, len(target)), dtype=torch.bool, device=device)
        indices, allowed = routes(active)
        observed = torch.from_numpy(seen).to(device)[None]
        tick = torch.tensor([time], device=device)
        if draw >= 0:
            assert all(digest(a) == item[k + "_sha256"] for k, a in
                       (("seen", seen), ("attempted", attempted), ("changed", changed)))
            windows = item["windows"]
            assert windows == frozen_windows(changed, allowed[0].cpu().numpy(), time)
        else:
            windows = [[r["start"], r["length"]] for r in manifest["old_windows"] if r["image"] == image]
        ranks, nll = [], []
        for model in models:
            for route in range(2):
                logits = model(observed, tick, active, indices[route], allowed)[0].T.cpu().numpy()
                rank, token_nll = measure(logits, target)
                ranks.append(rank)
                nll.append(token_nll)
        ranks, nll = np.stack(ranks), np.stack(nll)
        meta = {"image": image, "time": time, "draw": draw, "windows": windows, "role": "seen_diagnostic",
                "seed": item["seed"], "active": len(target), "changed": int(changed.sum())}
        obj = objects / f"{image:02d}-{time}-{draw}.npz"
        save_object(obj, meta, target=target, observed=seen, changed=changed, attempted=attempted,
                    collision=collision, allowed=allowed[0].cpu().numpy(), rank=ranks, nll=nll.astype(np.float64))
        rows.append({**meta, "path": str(obj), "sha256": sha(obj)})
    return rows


def compare(values, seed):
    a, b = values[:, 0], values[:, 3]
    delta = a - b
    assert np.isfinite(delta).all()
    bootstrap = np.random.default_rng(seed).integers(0, len(a), (8000, len(a)))
    return {"means_lr_train_lr_readout": values.mean(axis=0).tolist(), "delta": float(delta.mean()),
            "ci95": np.quantile(delta[bootstrap].mean(axis=1), [0.025, 0.975]).tolist(),
            "by_image": delta.tolist()}


def summaries(records, fit, manifest):
    token_count = np.bincount(np.concatenate(fit), minlength=V)
    # Every accumulator stores count, whole top-8, whole argmax, and mean target probability or NLL.
    groups = {}
    for row in records:
        time, image, draw = (row[k] for k in ("time", "image", "draw"))
        with np.load(row["path"], allow_pickle=False) as a:
            target, changed, attempted, rank, nll = [a[k] for k in ("target", "changed", "attempted", "rank", "nll")]
        if draw >= 0:
            masks = {"all": np.ones(len(target), dtype=bool), "changed": changed,
                     "untouched": ~attempted, "frequent": changed & (token_count[target] > 100),
                     "rare": changed & (token_count[target] <= 100)}
            for label, mask in masks.items():
                acc = groups.setdefault((time, label), np.zeros((20, 4, 4)))
                acc[image, :, 0] += mask.sum()
                acc[image, :, 1] += (rank[:, mask] <= 8).sum(axis=1)
                acc[image, :, 2] += (rank[:, mask] == 1).sum(axis=1)
                acc[image, :, 3] += nll[:, mask].sum(axis=1)
        for start, width in row["windows"]:
            sl = slice(start, start + width)
            assert len(target[sl]) == width and changed[sl].all()
            label = f"{'old' if draw < 0 else 'width'}-{width}"
            acc = groups.setdefault((time, label), np.zeros((20, 4, 4)))
            acc[image, :, 0] += 1
            acc[image, :, 1] += (rank[:, sl] <= 8).all(axis=1)
            acc[image, :, 2] += (rank[:, sl] == 1).all(axis=1)
            acc[image, :, 3] += np.exp(-nll[:, sl].sum(axis=1))
    metrics = {}
    for (time, label), stats in groups.items():
        included = stats[:, 0, 0] > 0
        values = stats[included, :, 1:] / stats[included, :, :1]
        if len(values):
            metrics[f"{time}/{label}"] = {"positions_or_windows": int(stats[:, 0, 0].sum()),
                "images": np.flatnonzero(included).tolist(), "raw_sums": stats.tolist(), **{
                    name: compare(values[:, :, i], manifest["bootstrap"]["seed"])
                    for i, name in enumerate(("top8", "argmax", "target_probability" if "-" in label else "nll"))}}
    return metrics


def run(out, frozen, mode, device):
    manifest = read(frozen / "manifest.json")
    assert sha(Path(__file__)) == manifest["source_sha256"] and not manifest["formal_reference_loaded"]
    assert sha(FROZEN) == manifest["roles_sha256"] and sha(VOCAB) == manifest["vocab_sha256"]
    roles, fit, dev = prepare_streams()
    assert roles["fit"] == manifest["fit"] and roles["seen_diagnostic"] == manifest["dev"]
    plan = manifest["train"] if mode == "full" else manifest["train"][:4]
    if device.type == "cuda":
        torch.cuda.init()
        torch.cuda.reset_peak_memory_stats(device)
    models = [make_model(manifest, device) for _ in ARMS]
    for p, q in zip(models[0].parameters(), models[1].parameters(), strict=True):
        torch.testing.assert_close(p, q, rtol=0., atol=0.)
    work = [arrange_training(model, fit, plan, axis, device, out) for axis, model in enumerate(models)]
    for a, b in zip(*(w["ledger"] for w in work), strict=True):
        assert {k: a[k] for k in a if k != "loss"} == {k: b[k] for k in b if k != "loss"}
    assert work[0]["sha256"] != work[1]["sha256"]
    total = sum(r["conv_flop"] for r in work[0]["ledger"])
    report = {"device": str(device), "mode": mode, "arms": ARMS, "updates_per_arm": len(plan),
              "conv_flop_each": total, "training": work, "torch_version": torch.__version__,
              "manifest_sha256": sha(frozen / "manifest.json"), "cpu_priority": psutil.Process().nice(),
              "allocated_cuda_peak": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None}
    if mode == "full":
        assert total == manifest["planned_flop"]
        records = evaluate(models, dev, manifest, out, device)
        metrics = summaries(records, fit, manifest)
        primary, whole = metrics["0.75/width-2"], metrics["0.75/all"]["nll"]
        g = manifest["full_gate"]
        gates = {"window_gain": primary["top8"]["delta"] >= g["top8_gain"]
                 and primary["top8"]["ci95"][0] > g["top8_ci_lower"],
                 "window_argmax": primary["argmax"]["delta"] > g["argmax_gain"],
                 "nll": whole["ci95"][1] <= g["nll_ci_upper"]}
        report.update({"evaluation_order": ("local/local", "local/distant", "distant/local", "distant/distant"),
                       "metrics": metrics, "records": records, "gates": gates, "nominate": all(gates.values())})
        print("primary windows and NLL", primary["top8"], primary["argmax"], whole, gates, flush=True)
    save_json(out / "report.json", report)
    print(mode, str(device), len(plan), total, sha(out / "report.json"), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("freeze", "smoke", "full"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--frozen", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda:0"), default="cpu")
    parser.add_argument("--cpu", type=int, default=26)
    args = parser.parse_args()
    assert args.phase == "full" or args.device == "cpu"
    process = psutil.Process()
    process.cpu_affinity([args.cpu])
    process.nice(psutil.IDLE_PRIORITY_CLASS)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if args.phase == "freeze":
        freeze(args.out)
    else:
        run(args.out, args.frozen, args.phase, torch.device(args.device))
