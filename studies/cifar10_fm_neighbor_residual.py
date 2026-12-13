"""Train only the conditional byte distribution under one frozen copy posterior."""

import argparse
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np
import psutil
import torch
from torch import nn
from torch.nn import functional as F

from cifar10_fm_block_restore import corrupt
from cifar10_fm_copy_gate import BLOCK, PRIOR, SIZE, TIMES, arrange, cost, generate, inputs, pilot, roles
from cifar10_fm_cost_ledger import read, sha

ARMS = ("direct", "residual")
SEEDS = (291203, 291204)
BOOT = 291203408


class Neighbor(nn.Module):
    """Analytical copy posterior and per-class masses under uniform-K noise."""

    def __init__(self, pi, joint, templates):
        super().__init__()
        self.register_buffer("pi", torch.as_tensor(pi, dtype=torch.float32))
        self.register_buffer("joint", torch.as_tensor(joint.transpose(0, 2, 1), dtype=torch.float32))
        slots = torch.arange(SIZE)
        self.register_buffer("channel", slots % 3)
        self.register_buffer("side_index", slots - slots % 3 + (slots + 1) % 3)
        self.pair_fraction = float(np.mean([np.sum(w * (w-1)) for w in templates]) / (SIZE * (SIZE-1)))

    def forward(self, seen, time, side=None):
        if side is None:
            side = seen[:, self.side_index]
        q11 = time.square() + time * (1-time) * self.pair_fraction
        q10 = time - q11
        q00 = 1 - 2*time + q11
        base = self.pi[self.channel]
        local = self.joint[self.channel, side]
        mass = (q00[:, None, None] * (1/256**2)) * base + (q10[:, None, None] / 256) * local
        index = seen.unsqueeze(-1)
        copying = mass.gather(-1, index) + (q10[:, None, None] / 256) * base.expand_as(local).gather(-1, index)
        copying = copying + q11[:, None, None] * local.gather(-1, index)
        # Positive smoothing makes every alternate mass finite for t < 1.
        mass = mass.log().transpose(1, 2)
        index = seen[:, None]
        copy_mass = copying.squeeze(-1).log()
        other_mass = torch.logsumexp(mass.scatter(1, index, -torch.inf), dim=1)
        normalizer = torch.logaddexp(copy_mass, other_mass)
        return mass, copy_mass - normalizer, other_mass - normalizer


def conditional(z, seen):
    return F.log_softmax(z.scatter(1, seen[:, None], -torch.inf), dim=1)


def readout(z, seen, prior, scale):
    bias, copy, other = prior
    alt = conditional(z + scale * bias, seen)
    logp = (alt + other[:, None]).scatter(1, seen[:, None], copy[:, None])
    return logp, alt


class EndpointReadout(nn.Module):
    def __init__(self, endpoint, neighbor):
        super().__init__()
        self.endpoint = endpoint
        self.neighbor = neighbor

    def forward(self, state, time, active):
        return readout(self.endpoint(state, time, active), state, self.neighbor(state, time), 1)[0]


def check_cpu(pi, joint, templates, seen, expected):
    from cifar10_fm_copy_prior import baselines

    model = Neighbor(pi, joint, templates).double()
    state = torch.from_numpy(seen[None].astype(np.int64))
    t = torch.full((1,), .5, dtype=torch.float64)
    z = torch.zeros((1, 256, SIZE), dtype=torch.float64, requires_grad=True)
    prior = model(state, t)
    logp, _ = readout(z, state, prior, 1)
    legacy = baselines(seen, pi, joint, .25 + .25 * model.pair_fraction)[2]
    np.testing.assert_allclose(legacy, expected, rtol=1e-12, atol=1e-12)
    legacy = torch.from_numpy(legacy.T.copy())[None]
    torch.testing.assert_close(logp, F.log_softmax(legacy, dim=1), atol=1e-6, rtol=0)
    torch.testing.assert_close(logp.exp().sum(1), torch.ones_like(logp[:, 0]), atol=1e-12, rtol=0)
    target = (state + 9) % 256
    target[:, ::2] = state[:, ::2]
    loss = F.nll_loss(logp, target)
    grad, = torch.autograd.grad(loss, z)
    idx = (0, int(target[0, 1]), 1)
    delta = torch.zeros_like(z)
    delta[idx] = 1e-4
    def f(x):
        return F.nll_loss(readout(x, state, prior, 1)[0], target)
    numeric = float((f(delta)-f(-delta)) / (2e-4))
    assert abs(numeric - grad[idx].item()) < 1e-10
    assert torch.count_nonzero(grad[..., ::2]) == 0
    assert torch.count_nonzero(grad.gather(1, state[:, None])) == 0
    sampler = EndpointReadout(make_model(SEEDS[0], "cpu"), Neighbor(pi, joint, templates)).eval()
    with torch.inference_mode():
        row = generate(sampler, [bytes([i]) for i in range(256)], None,
                       [{"identity": 0, "flow_seed": SEEDS[0], "constraint_seed": 0}])[0]
    assert row[0]["failure"] is None and row[3].shape == (32, 32, 3) and row[3].dtype == np.uint8
    return {"gradient_error": abs(numeric-grad[idx].item()), "sampling_steps": pilot.STEPS,
            "prior_max_logp_error": float((logp.detach()-F.log_softmax(legacy, dim=1)).abs().max())}


def make_model(seed, device):
    torch.manual_seed(seed)
    model = pilot.Endpoint(256).to(device)
    with torch.no_grad():
        model.head.weight.zero_()
        model.head.bias.zero_()
    return model


def model_sha(model):
    return sha256(b"".join(p.detach().cpu().numpy().tobytes() for p in model.parameters())).hexdigest()


def train(model, neighbor, scale, batches):
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
    losses = []
    started = perf_counter()
    for x, y, t in zip(*batches, strict=True):
        optimizer.zero_grad(set_to_none=True)
        z = model(x, t, torch.ones_like(x, dtype=torch.bool))
        logp, _ = readout(z, x, neighbor(x, t), scale)
        loss = F.nll_loss(logp, y)
        loss.backward()
        optimizer.step()
        losses.append(loss.detach())
    result = torch.stack(losses).cpu().tolist()
    assert np.isfinite(result).all()
    return result, perf_counter() - started


def sums(z, x, y, prior, scale):
    logp, alt = readout(z, x, prior, scale)
    i = y[:, None]
    full = -logp.gather(1, i).squeeze(1)
    equal = x == y
    unequal = torch.where(equal, 0., -alt.gather(1, i).squeeze(1))
    binary = -torch.where(equal, prior[1], prior[2])
    torch.testing.assert_close(full, unequal + binary, rtol=2e-5, atol=2e-6)
    return torch.stack([a.double().sum(1) for a in (full, unequal, binary)], dim=-1)


def swapped_logits(model, x, t, donor, neighbor):
    output = torch.empty((len(x), 256, SIZE), device=x.device)
    for k in range(5):
        j = neighbor.side_index[k::5]
        mixed = x.clone()
        mixed[:, j] = donor[:, j]
        output[:, :, k::5] = model(mixed, t, torch.ones_like(x, dtype=torch.bool))[:, :, k::5]
    return output


@torch.inference_mode()
def evaluate(models, neighbor, batches, donors):
    names = ("prior", "direct", "residual")
    natural = {n: [] for n in names}
    counter = {n: [] for n in ("prior_swapped", "direct_input", "residual_input", "residual_both")}
    for i, (x, y, t) in enumerate(zip(*batches, strict=True)):
        prior = neighbor(x, t)
        zero = torch.zeros_like(prior[0])
        natural["prior"].append(sums(zero, x, y, prior, 1))
        for scale, (name, model) in enumerate(zip(ARMS, models, strict=True)):
            z = model(x, t, torch.ones_like(x, dtype=torch.bool))
            natural[name].append(sums(z, x, y, prior, scale))
        if 160 <= i < 320:
            donor = donors[i-160]
            alt_prior = (neighbor(x, t, donor[:, neighbor.side_index])[0], *prior[1:])
            direct, residual = [swapped_logits(model, x, t, donor, neighbor) for model in models]
            counter["prior_swapped"].append(sums(zero, x, y, alt_prior, 1))
            counter["direct_input"].append(sums(direct, x, y, prior, 0))
            counter["residual_input"].append(sums(residual, x, y, prior, 1))
            counter["residual_both"].append(sums(residual, x, y, alt_prior, 1))
    return (np.stack([torch.stack(v).cpu().numpy().reshape(3,16,20,3) for v in natural.values()]),
            np.stack([torch.stack(v).cpu().numpy().reshape(16,20,3) for v in counter.values()]))


def summarize(natural, intervention, nonmatch):
    n = np.full((3,20), 16*SIZE)
    denom = np.stack((n, nonmatch.sum(1), n), axis=-1)
    image = natural.sum(2) / denom
    shifted = intervention.sum(1) / denom[1]
    boot = (np.random.default_rng(BOOT).integers(0, 2, size=(4000,10,2)) +
            2*np.arange(10)[None,:,None]).reshape(4000,20)

    def compare(diff):
        ci = np.quantile(diff[boot].mean(1), [.025,.975], axis=0).T
        return {"mean": diff.mean(0).tolist(), "ci95": ci.tolist()}

    against_prior = compare(image[2,1]-image[0,1])
    against_direct = compare(image[2,1]-image[1,1])
    eligible = all(row["ci95"][1][1] < -.01 and row["ci95"][0][1] <= .01
                   for row in (against_prior, against_direct))
    return {"natural_micro": (natural.sum((2,3))/denom.sum(1)).tolist(),
            "residual_minus_prior": against_prior, "residual_minus_direct": against_direct,
            "direct_swap_minus_natural": compare(shifted[1]-image[1,1]),
            "residual_input_swap_minus_natural": compare(shifted[2]-image[2,1]),
            "prior_swap_minus_natural": compare(shifted[0]-image[0,1]),
            "residual_gain_disruption": compare((shifted[3]-shifted[0])-(image[2,1]-image[0,1])),
            "second_seed_admitted": eligible}


def tensors(states, targets, times, device):
    return (torch.as_tensor(states, dtype=torch.long, device=device),
            torch.as_tensor(targets, dtype=torch.long, device=device),
            torch.as_tensor(times, dtype=torch.float32, device=device)[:,None].expand(-1,2))


def run(out, device, updates, seed):
    frozen, old, prior_info = read(BLOCK/"protocol.json"), read(BLOCK/"report.json"), read(PRIOR/"report.json")
    prior_protocol = read(PRIOR/"protocol.json")
    parent_sha = sha(BLOCK/"protocol.json")
    assert parent_sha == old["protocol_sha256"] == prior_protocol["protocol_parent_sha256"]
    assert sha(PRIOR/"protocol.json") == prior_info["protocol_sha256"]
    assert sha(PRIOR/"readout.npz") == prior_info["readout_sha256"]
    fit, dev, templates, identity, _ = inputs()
    assert identity == frozen["identities"]
    assert [w.tolist() for w in templates] == frozen["template_widths"]
    assert not frozen["reference_loaded"] and not prior_protocol["reference_loaded"]
    train_pairs, train_t, train_seeds = [frozen[k][:updates] for k in ("training_pairs","training_time","training_seed")]
    eval_pairs, eval_t, eval_seeds = [frozen[k] for k in ("eval_pairs","eval_time","eval_seed")]
    train_x, train_keep, _, train_collide = arrange(fit, templates, train_pairs, train_t, train_seeds)
    eval_x, eval_keep, _, eval_collide = arrange(dev, templates, eval_pairs, eval_t, eval_seeds)
    assert sha(BLOCK/"corruption.npz") == old["corruption_sha256"]
    with np.load(BLOCK/"corruption.npz", allow_pickle=False) as archived:
        for a, b in ((np.packbits(train_keep[0], axis=-1), archived["train_keep"][0,:updates]),
                     (np.packbits(eval_keep[0], axis=-1).reshape(3,16,20,-1), archived["eval_keep"][0]),
                     (train_collide[0], archived["train_collision"][0,:updates]),
                     (eval_collide[0], archived["eval_collision"][0])):
            np.testing.assert_array_equal(a, b)
    truth = dev[eval_pairs]
    nonmatch = (eval_x[0] != truth).sum(-1).reshape(3,16,20)
    with np.load(PRIOR/"readout.npz", allow_pickle=False) as archive:
        np.testing.assert_array_equal(nonmatch[1], archive["nequal"])
        np.testing.assert_array_equal(eval_x[0,160,0], archive["spot_observed"])
        pi, joint = archive["pi"], archive["joint"]
        smoke = check_cpu(pi, joint, templates, archive["spot_observed"], archive["spot_logits"][2])
        reference = archive["sums"][2,:,:,:3][:,:,[0,2,1]]
    donor_np = [
        corrupt(fit[[(17*j+(i-160)//10)%len(fit) for j in eval_pairs[i]]], templates, .5, 291203900+i)[0][0]
        for i in range(160,320)
    ]
    donor = torch.as_tensor(np.stack(donor_np), dtype=torch.long, device=device)
    neighbor = Neighbor(pi, joint, templates).to(device)
    train_in = tensors(train_x[0], fit[train_pairs], train_t, device)
    eval_in = tensors(eval_x[0], truth, eval_t, device)
    budget = cost("raw", SIZE)[1]
    conv = sum(sum(v.values()) for v in budget.values())*updates
    write = roles.source.write_result
    write(out/"protocol.json", {"device": str(device), "updates": updates, "seed": seed,
          "data_roles": identity, "assignment_source": parent_sha, "reference_loaded": False,
          "noise_and_roles_archived_equal": True, "implementation_sha256": sha(Path(__file__)),
          "prior_readout_sha256": prior_info["readout_sha256"], "torch_version": torch.__version__,
          "main_metric_order": ["full_nll","conditional_nll","copy_binary_nll"],
          "natural_order": ["prior",*ARMS], "counter_order": ["prior_swapped","direct_input","residual_input","residual_both"],
          "shared_lookup": {"table_bytes": sum(x.numel()*x.element_size() for x in (neighbor.pi,neighbor.joint)),
          "logical_joint_row_bytes_per_update": 2*SIZE*256*4, "rows_per_arm": updates*2*SIZE,
          "additional_ops": "shared gather, analytical masses, logs, reduction, masked conditional softmax; both arms multiply and add a bias plane"},
          "conv_flop_per_arm": conv, "self_checks": smoke})
    models = [make_model(seed, device) for _ in ARMS]
    initial = [model_sha(m) for m in models]
    assert initial[0] == initial[1]
    trained = [train(m, neighbor, i, train_in) for i, m in enumerate(models)]
    final = [model_sha(m) for m in models]
    assert all(h != initial[0] for h in final)
    natural, intervention = evaluate(models, neighbor, eval_in, donor)
    np.testing.assert_allclose(natural[0,1], reference, atol=.008, rtol=1e-6)
    np.testing.assert_allclose(natural[...,2], np.broadcast_to(natural[:1,...,2], natural[...,2].shape), rtol=0, atol=0)
    np.savez(out/"scores.npz", natural=natural, intervention=intervention, nonmatch=nonmatch,
             donor_sha=sha256(np.stack(donor_np).tobytes()).hexdigest(), prior_reference=reference)
    result = summarize(natural, intervention, nonmatch)
    write(out/"report.json", {**result, "initial_sha256": initial, "final_sha256": final,
          "train_loss": [l for l,s in trained], "train_wall_s_including_prior": [s for l,s in trained],
          "protocol_sha256": sha(out/"protocol.json"), "scores_sha256": sha(out/"scores.npz")})
    print(result, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", choices=("cpu","cuda:0"), required=True)
    p.add_argument("--updates", type=int, required=True)
    p.add_argument("--seed", type=int, choices=SEEDS, default=SEEDS[0])
    p.add_argument("--cpu", type=int, required=True)
    args = p.parse_args()
    assert args.updates in ((4,60) if args.device == "cpu" else (106,))
    psutil.Process().cpu_affinity([args.cpu])
    roles.source.history.configure_cpu()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    run(args.out, torch.device(args.device), args.updates, args.seed)
