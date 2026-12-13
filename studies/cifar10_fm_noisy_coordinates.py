"""Same-budget study of spatial inputs computed from the observed BPE flow state."""
from argparse import ArgumentParser
from contextlib import nullcontext
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np
import psutil
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.flop_counter import FlopCounterMode

import cifar10_fm_backbone_width as prior
from cifar10_fm_compute import CompleteBudget, convolution_terms
from cifar10_fm_cost_ledger import read, sha
from cifar10_fm_length_template import save


ROOT = Path("tmp/2026-12-08-cifar-noisy-coordinates")
ARMS = ("ordinal", "visible", "rotated")
LAYERS = ("input", "body", "head")
DRAW_SEED = 291208721
CLASSES = 1280


def coordinates(state, active, widths, arm):
    """Inclusive domain of observed tokens, exclusive start coordinate."""
    index = torch.arange(state.size(1), device=state.device)[None, :]
    n = active.sum(dim=1, keepdim=True).clamp_min(1)
    if arm == "ordinal":
        return (index / n).masked_fill(~active, 0)
    if arm not in ("visible", "rotated"):
        raise ValueError(f"Unknown coordinate arm {arm}")
    observed = widths[state.masked_fill(~active, 0)].masked_fill(~active, 0)
    if arm == "rotated":
        observed = observed.gather(1, (index + n // 2) % n).masked_fill(~active, 0)
    start = observed.cumsum(dim=1) - observed
    return (start / observed.sum(dim=1, keepdim=True).clamp_min(1)).masked_fill(~active, 0)


class SpatialEndpoint(prior.flow.pilot.Endpoint):
    def __init__(self, widths, arm):
        super().__init__(CLASSES)
        self.input = nn.Conv1d(14, 24, 3, padding=1)
        self.arm = arm
        self.register_buffer("widths", torch.as_tensor(widths, dtype=torch.long))

    def hidden(self, state, time, active):
        mask = active[:, None, :]
        word = self.embedding(state.masked_fill(~active, self.embedding.padding_idx)).transpose(1, 2)
        when = time[:, None, None].expand(-1, 1, state.size(1))
        where = coordinates(state, active, self.widths, self.arm)[:, None, :]
        first = F.silu(self.input(torch.cat((word, when, where), dim=1) * mask)) * mask
        return first + F.silu(self.body(first)) * mask


def init(widths, arm):
    torch.manual_seed(prior.SEED)
    return SpatialEndpoint(widths, arm)


def state_digest(model):
    return sha256(b"".join(t.detach().contiguous().numpy().tobytes() for t in model.state_dict().values())).hexdigest()


def projected_cost(model, paid):
    return 6 * paid * sum(getattr(model, key).weight.numel() for key in LAYERS)


def inputs():
    data, words, streams, schedule = prior.packed_streams()
    return data, words, np.array(list(map(len, words)), dtype=np.int64), streams, schedule


def dev_batches(rows):
    for phase, time in enumerate(prior.PHASES):
        for pair_id, start in enumerate(range(0, len(rows), 2)):
            t = torch.full((2,), time)
            seed = prior.NOISE + 100000 + 1000 * phase + pair_id
            yield phase, start, t, prior.train_input(rows, [start, start + 1], CLASSES, t, seed)


def preflight(out):
    data, words, widths, streams, schedule = inputs()
    models = {arm: init(widths, arm) for arm in ARMS}
    shared_init = {state_digest(model) for model in models.values()}
    assert len(shared_init) == 1
    table = models["visible"].widths
    toy = torch.tensor([[257, 1, 0, 888888], [1, -100, -100, -100]])
    mask = torch.tensor([[True, True, True, False], [True, False, False, False]])
    for arm, model in models.items():
        changed = toy.masked_fill(~mask, 123456)
        torch.testing.assert_close(coordinates(toy, mask, table, arm), coordinates(changed, mask, table, arm), atol=0, rtol=0)
        t = torch.tensor([0.25, 0.75])
        torch.testing.assert_close(model(toy, t, mask), model(changed, t, mask), atol=0, rtol=0)
        expected = torch.tensor([[0., 1/3, 2/3, 0.], [0., 0., 0., 0.]])
        torch.testing.assert_close(coordinates(toy.masked_fill(toy == 257, 7), mask, table, arm), expected)
    assert not torch.equal(coordinates(toy, mask, table, "visible"), coordinates(toy, mask, table, "rotated"))

    fit = streams["fit", "bpe"]
    budget = CompleteBudget(prior.TARGET)
    first_excluded = None
    for a, b in schedule:
        work = projected_cost(models["ordinal"], 2 * max(len(fit[a]), len(fit[b])))
        if not budget.fits_closer(work):
            first_excluded = work
            break
        budget.commit(work)
    budget.check()
    assert first_excluded is not None
    original = prior.check_study(prior.ROOT/"run-r01")
    assert original["fit"] == data["fit_identities"] and original["dev"] == data["dev_identities"]
    assert all(r["identity"].startswith("mbpe-width36-dev-v1-") for r in original["identities"])

    geometry = []
    for phase, start, t, (state, target, sizes) in dev_batches(streams["dev", "bpe"]):
        active = target != -100
        clean_geometry = coordinates(target, active, table, "visible") * 3072
        by_arm = {arm: (coordinates(state, active, table, arm) * 3072 - clean_geometry).abs() for arm in ARMS}
        for j, length in enumerate(sizes):
            visible_width = table[state[j, :length]]
            same = state[j, :length] == target[j, :length]
            geometry.append({"phase": phase, "t": float(t[j]), "image": start+j, "tokens": length,
                             "observed_bytes": int(visible_width.sum()), "same_id": int(same.sum()),
                             "absolute_error_sum": {arm: float(x[j, :length].sum()) for arm, x in by_arm.items()},
                             "same_id_error_sum": {arm: float(x[j, :length][same].sum()) for arm, x in by_arm.items()}})

    fixed = (ROOT/"protocol.md", Path(__file__), prior.LEDGER, prior.prior.CODEC/"report.json",
             prior.prior.CODEC/"fit80-bpe.json", prior.ROOT/"run-r01"/"preflight.json")
    plan = {"fit": data["fit_identities"], "dev": data["dev_identities"], "initial": shared_init.pop(),
            "target": prior.TARGET, "steps": budget.steps, "work": budget.total,
            "first_excluded": first_excluded, "identities": original["identities"],
            "bindings": {str(p): sha(p) for p in fixed}, "formal_reference_read": False,
            "roundtrip_fit": len(fit), "roundtrip_dev": len(streams["dev", "bpe"]),
            "pad_poison_invariant": True, "all_single_matches": True}
    save(out/"preflight.json", plan)
    save(out/"geometry.json", geometry)
    print("Preflight", budget.steps, budget.total, flush=True)


def contract(out):
    plan = read(out/"preflight.json")
    if plan["formal_reference_read"] or not all(sha(Path(p)) == h for p,h in plan["bindings"].items()):
        raise ValueError("Frozen study inputs changed")
    return plan


def batch_trace(model, fit, schedule, plan, train):
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001) if train else None
    rng = torch.Generator().manual_seed(prior.SEED+1)
    shapes = {}
    hooks = [
        getattr(model, key).register_forward_hook(
            lambda module, ins, result, name=key: shapes.update({name: [list(ins[0].shape), list(result.shape)]}))
        for key in LAYERS
    ]
    kernels = [tuple(getattr(model, key).weight.shape) for key in LAYERS]
    trace = []
    ledger = CompleteBudget(prior.TARGET)
    assert state_digest(model) == plan["initial"]
    for i, pair in enumerate(schedule[:plan["steps"] if train else 1], 1):
        t = torch.rand(2, generator=rng)
        state, target, lengths = prior.train_input(fit, pair, CLASSES, t, prior.NOISE+i)
        if optimizer:
            optimizer.zero_grad(set_to_none=True)
        with (FlopCounterMode(display=False) if i == 1 else nullcontext()) as profiler:
            logits = model(state, t, target != -100)
            loss = F.cross_entropy(logits, target)
            assert torch.isfinite(loss) and logits.shape == (2, CLASSES, max(lengths))
            loss.backward()
        terms = convolution_terms([shapes[k] for k in LAYERS], kernels)
        work = sum(sum(t.values()) for t in terms.values())
        assert work == projected_cost(model, target.numel())
        if i == 1:
            measured = sum(v for k,v in profiler.get_flop_counts()["Global"].items() if "convolution" in str(k))
            assert measured == work
            assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
            assert torch.count_nonzero(model.embedding.weight.grad[model.embedding.padding_idx]) == 0
        ledger.commit(work)
        if optimizer:
            optimizer.step()
        trace.append({"step": i, "fit_indices": pair.tolist(), "time": t.tolist(), "noise_seed": prior.NOISE+i,
                      "noisy_sha256": prior.digest(state), "target_sha256": prior.digest(target), "lengths": lengths,
                      "active": sum(lengths), "paid": target.numel(), "shapes": dict(shapes),
                      "terms": terms, "work": work, "cumulative": ledger.total, "ce": float(loss.detach())})
    for hook in hooks:
        hook.remove()
    if train:
        ledger.check()
        assert ledger.total == plan["work"] and ledger.steps == plan["steps"]
    return trace, measured, optimizer, rng


def fit_models(out, train):
    plan = contract(out)
    _, _, widths, streams, schedule = inputs()
    results = {}
    previous = None
    for arm in ARMS:
        start = perf_counter()
        model = init(widths, arm)
        trace, measured, optimizer, rng = batch_trace(model, streams["fit", "bpe"], schedule, plan, train)
        common = [{k: v for k,v in row.items() if k != "ce"} for row in trace]
        if previous is not None:
            assert previous == common
        previous = common
        results[arm] = {"first_profile_flop": measured, "first_shapes": trace[0]["shapes"],
                        "steps": len(trace), "work": trace[-1]["cumulative"], "last_ce": trace[-1]["ce"],
                        "paid": sum(t["paid"] for t in trace), "active": sum(t["active"] for t in trace),
                        "seconds": perf_counter()-start}
        if train:
            path = out/f"{arm}.pt"
            if path.exists():
                raise ValueError(f"Checkpoint already exists: {path}")
            torch.save({"arm": arm, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                        "time_rng": rng.get_state(), "contract": sha(out/"preflight.json"),
                        "initial": plan["initial"], "steps": len(trace), "work": trace[-1]["cumulative"]}, path)
            save(out/f"{arm}-trace.json", trace)
            results[arm].update(checkpoint_sha256=sha(path), trace_sha256=sha(out/f"{arm}-trace.json"))
        print(arm, results[arm], flush=True)
    save(out/("training.json" if train else "entrypoint.json"), results)


def load_model(out, plan, widths, arm):
    path = out/f"{arm}.pt"
    assert sha(path) == read(out/"training.json")[arm]["checkpoint_sha256"]
    frame = torch.load(path, map_location="cpu", weights_only=True)
    assert frame["arm"] == arm and frame["contract"] == sha(out/"preflight.json")
    assert frame["steps"] == plan["steps"] and frame["work"] == plan["work"] and frame["initial"] == plan["initial"]
    np.testing.assert_array_equal(frame["model"]["widths"].numpy(), widths)
    model = init(widths, arm)
    model.load_state_dict(frame["model"])
    return model.eval()


def main():
    ap = ArgumentParser()
    ap.add_argument("stage", choices=("preflight", "entrypoint", "train", "predict", "sample", "score"))
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    torch.set_num_threads(1)
    if args.stage == "preflight":
        args.out.mkdir(parents=True, exist_ok=False)
        preflight(args.out)
    elif args.stage in ("entrypoint", "train"):
        fit_models(args.out, train=args.stage == "train")
    else:
        from cifar10_fm_noisy_coordinates_eval import evaluate, sample, score
        {"predict": evaluate, "sample": sample, "score": score}[args.stage](args.out)


if __name__ == "__main__":
    main()
