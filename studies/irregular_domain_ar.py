"""Matched small CPU AR heads over three real packet representations of the same causal prefix."""

import argparse
from hashlib import sha256
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import irregular_domain_ar_data as data
import irregular_domain_codec as codec
import irregular_domain_study as study


WINDOW = 256
ESCAPE_EVENT = 2 * WINDOW + 1
EVENTS = ESCAPE_EVENT + 1
HIDDEN = 48
STEPS = 4000
CHECKPOINTS = (0, 400, 1200, 2400, STEPS)
SEEDS = (781371, 781373)
LR = .0018


class Panel:
    def __init__(self, run, role, arm):
        self.rows, self.atoms, self.kinds, self.offsets = data.read_role(run, role, arm)
        self.targets = np.asarray([row["target"] for row in self.rows], dtype=np.int64)
        self.order = np.lexsort(([row["cut"] for row in self.rows], [row["parent"] for row in self.rows],
                                [row["family"] for row in self.rows]))
        if len(self.rows) % study.BATCH or np.any((self.targets < codec.MIN_VALUE) | (self.targets > codec.MAX_VALUE)):
            raise ValueError("scoring requires signed original integers and complete B8 batches")

    def batch(self, indices):
        lengths = self.offsets[indices + 1] - self.offsets[indices]
        atoms = np.full((len(indices), int(lengths.max())), codec.PAD, dtype=np.int64)
        kinds = np.full(atoms.shape, data.PAD, dtype=np.uint8)
        for row, index in enumerate(indices):
            first, stop = self.offsets[index:index + 2]
            atoms[row, :lengths[row]] = self.atoms[first:stop]
            kinds[row, :lengths[row]] = self.kinds[first:stop]
        labels = torch.from_numpy(self.targets[indices])
        return torch.from_numpy(atoms), torch.from_numpy(kinds), labels


class Readout(nn.Module):
    def __init__(self):
        super().__init__()
        self.fields = nn.Embedding(len(data.TYPES), HIDDEN)
        self.symbols = nn.Embedding(codec.BASE + codec.BUDGET, HIDDEN)
        self.number = nn.Linear(7, HIDDEN, bias=False)
        self.query = nn.Linear(data.ADAPTER * HIDDEN, HIDDEN)
        self.key = nn.Linear(HIDDEN, HIDDEN, bias=False)
        self.combine = nn.Linear(2 * HIDDEN, HIDDEN)
        self.predictor = nn.Linear(HIDDEN, EVENTS)
        self.register_buffer("shifts", torch.arange(0, 32, 8, dtype=torch.int64), persistent=False)

    def forward(self, atoms, kinds):
        valid = kinds != data.PAD
        lengths = valid.sum(1)
        safe = torch.where(valid, atoms, 0)
        absolute = safe.abs()
        digit = ((absolute.unsqueeze(-1) >> self.shifts) & 255).float() / 255
        progress = torch.arange(atoms.shape[1], dtype=torch.float32)[None, :] / lengths[:, None]
        magnitude = torch.sign(safe).float() * torch.log1p(absolute.float()) / 23
        numeric = torch.cat((digit, torch.sign(safe).float().unsqueeze(-1), magnitude.unsqueeze(-1),
                             progress.clamp(max=1).unsqueeze(-1)), dim=-1)
        is_word = kinds == data.WORD
        symbol_ids = torch.where(is_word, atoms, 0)
        embedded = F.gelu(self.fields(kinds.long()) + self.number(numeric)
                          + self.symbols(symbol_ids) * is_word.unsqueeze(-1))
        end = lengths[:, None] - data.ADAPTER + torch.arange(data.ADAPTER)[None, :]
        rows = torch.arange(len(atoms))[:, None]
        adapter = embedded[rows, end]
        query = F.gelu(self.query(adapter.flatten(1)))
        keys = self.key(embedded)
        weight = torch.bmm(keys, query.unsqueeze(-1)).squeeze(-1) / HIDDEN**.5
        weight = weight.masked_fill(~valid, -torch.inf).softmax(-1)
        memory = torch.bmm(weight.unsqueeze(1), embedded).squeeze(1)
        logits = self.predictor(F.gelu(self.combine(torch.cat((query, memory), dim=-1))))
        tap_indices = end[:, 2:]
        tap_fields = kinds[rows, tap_indices]
        tap_values = atoms[rows, tap_indices]
        wanted = tap_fields == data.TAP
        center = tap_values.gather(1, wanted.long().argmax(1, keepdim=True)).squeeze(1)
        return logits, torch.where(wanted.any(1), center, 0)


def exact_integer_nll(logits, center, labels):
    offsets = torch.arange(-WINDOW, WINDOW + 1, dtype=torch.int64)
    candidates = center[:, None] + offsets[None, :]
    valid = (candidates >= codec.MIN_VALUE) & (candidates <= codec.MAX_VALUE)
    distribution = torch.cat((logits[:, :ESCAPE_EVENT].masked_fill(~valid, -torch.inf), logits[:, -1:]), dim=1)
    actual_delta = labels - center
    outside = actual_delta.abs() > WINDOW
    events = torch.where(outside, ESCAPE_EVENT, actual_delta + WINDOW)
    head_nll = F.cross_entropy(distribution, events, reduction="none")
    other_integers = 2**32 - valid.sum(1)
    nll = head_nll.double() + outside * other_integers.double().log()
    return nll, outside


def model_hash(model):
    checksum = sha256()
    for name, value in model.state_dict().items():
        checksum.update(name.encode("utf-8"))
        checksum.update(np.asarray(value.detach().cpu()).tobytes())
    return checksum.hexdigest()


def training_order(size, seed):
    rng = np.random.default_rng(seed + 11)
    tours = (STEPS * study.BATCH + size - 1) // size
    flat = np.concatenate([rng.permutation(size) for _ in range(tours)])
    return flat[:STEPS * study.BATCH].reshape(STEPS, study.BATCH).astype(np.int32)


def anchor_gate(run):
    seals = [study.read(run / f"seal-{role}.json") for role in data.ROLES]
    for i, seal in enumerate(seals):
        for prior in seals[:i]:
            if set(seal["identities"]) & set(prior["identities"]):
                raise ValueError("synthetic mother samples crossed roles")
    if tuple(seal["count"] for seal in seals) != (4608, 1536, 6144) or set(seals[0]["families"]) != set(data.FIT_FAMILIES):
        raise ValueError("the registered target counts or the head's fitting families changed")
    parent_files = [study.digest(run / f"seal-{role}.json") for role in data.ROLES]
    gate = study.read(run / "model-gate.json")
    if gate["role_seals"] != parent_files:
        raise ValueError("the accepted target and input roles changed after the model gate")
    return gate


def gate(run):
    begin = study.utc()
    role_seals = [study.read(run / f"seal-{role}.json") for role in data.ROLES]
    again = set()
    for item in role_seals:
        ids = set(item["identities"])
        if ids & again:
            raise ValueError("overlapping source identities")
        again.update(ids)
    edge = torch.tensor([codec.MIN_VALUE, codec.MIN_VALUE, 0, codec.MAX_VALUE, codec.MAX_VALUE], dtype=torch.int64)
    labels = torch.tensor([codec.MIN_VALUE, codec.MAX_VALUE, 256, codec.MAX_VALUE, codec.MIN_VALUE], dtype=torch.int64)
    flat = torch.zeros((len(edge), EVENTS), dtype=torch.double, requires_grad=True)
    nll, outside = exact_integer_nll(flat, edge, labels)
    counts = np.array([257, 257, 513, 257, 257])
    expected = np.log(counts + 1) + np.asarray(outside) * np.log(2**32 - counts)
    np.testing.assert_allclose(nll.detach().numpy(), expected, atol=1e-12, rtol=0)
    nll.mean().backward()
    if not torch.isfinite(flat.grad).all():
        raise ValueError("original integer endpoint support did not yield finite gradients")
    torch.manual_seed(SEEDS[0])
    model = Readout()
    model.eval()
    results = {}
    example_boundary = None
    with torch.no_grad():
        for arm in data.ARMS:
            samples = Panel(run, "calibration", arm)
            chosen = samples.order[np.linspace(0, len(samples.rows) - 1, 8).astype(int)]
            atoms, kinds, labels = samples.batch(chosen)
            first, center = model(atoms, kinds)
            right_padded = F.pad(atoms, (0, 13), value=codec.PAD)
            padded_kinds = F.pad(kinds, (0, 13), value=data.PAD)
            replay, replay_center = model(right_padded, padded_kinds)
            torch.testing.assert_close(first, replay, atol=1e-6, rtol=1e-6)
            torch.testing.assert_close(center, replay_center, atol=0, rtol=0)
            lengths = (kinds != data.PAD).sum(1)
            slots = lengths[:, None] - data.ADAPTER + torch.arange(data.ADAPTER)[None, :]
            exposed = atoms[torch.arange(len(atoms))[:, None], slots], kinds[torch.arange(len(atoms))[:, None], slots]
            boundary = tuple(tensor.numpy().tolist() for tensor in (*exposed, labels, center))
            if example_boundary is None:
                example_boundary = boundary
            if boundary != example_boundary:
                raise ValueError("paired arms disagree on query slots, targets or shared read values")
            score, _ = exact_integer_nll(first, center, labels)
            results[arm] = dict(atol=1e-6, max_padded_logit_delta=float((first - replay).abs().max()),
                                example_atoms=atoms.numel(), exact_signed_integer_NLL=score.tolist())
    study.save(run / "model-gate.json", dict(role_seals=[study.digest(run / f"seal-{role}.json") for role in data.ROLES],
                                             examples=results, endpoint_nll=nll.tolist(), shape=HIDDEN,
                                             parameter_count=sum(p.numel() for p in model.parameters()),
                                             initial_state_sha256=model_hash(model), start_utc=begin, end_utc=study.utc()))


def evaluate(model, panel, full=False):
    model.eval()
    losses, outside, centers, logits, widths = [], [], [], [], []
    active = 0
    with torch.no_grad():
        for indices in panel.order.reshape(-1, study.BATCH):
            atoms, kinds, labels = panel.batch(indices)
            output, center = model(atoms, kinds)
            nll, tail = exact_integer_nll(output.double(), center, labels)
            if not torch.isfinite(nll).all():
                raise ValueError("a frozen target scored nonfinite NLL")
            losses.append(nll.numpy())
            outside.append(tail.numpy())
            widths.append(atoms.shape[1])
            active += int((kinds != data.PAD).sum())
            if full:
                centers.append(center.numpy())
                logits.append(output.numpy())
    individual = np.concatenate(losses)
    paid = study.BATCH * sum(widths)
    summary = dict(mean_NLL=float(individual.mean()), original_integer_targets=individual.size,
                   outside_targets=int(np.concatenate(outside).sum()), active_positions=active,
                   actual_positions=paid, padding_positions=paid - active,
                   nominal_bf16_bytes=paid * 384, packet_id_bytes=paid * 8, field_bytes=paid, mask_bytes=paid)
    if not full:
        return summary, None
    return summary, dict(order=panel.order, targets=panel.targets[panel.order], nll=individual,
                         escaped=np.concatenate(outside), centers=np.concatenate(centers), logits=np.concatenate(logits),
                         batch_widths=np.asarray(widths, dtype=np.int32),
                         actual_lengths=np.diff(panel.offsets)[panel.order].astype(np.int32))


def label_for(arm, seed):
    return f"{arm}-{seed}"


def train(run, arm, seed):
    started, cpu_start = study.utc(), time.process_time()
    anchor_gate(run)
    fit, calibration = Panel(run, "fit", arm), Panel(run, "calibration", arm)
    torch.manual_seed(seed)
    model = Readout()
    initialization = model_hash(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
    order = training_order(len(fit.rows), seed)
    receipt = label_for(arm, seed)
    owner = run / f"train-{receipt}.json"
    if owner.exists() or (run / f"weights-{receipt}.pt").exists():
        raise FileExistsError(owner)
    curve = {"0": evaluate(model, calibration)[0]}
    active = paid = 0
    interval_loss = 0.
    interval_targets = 0
    model.train()
    for step, indices in enumerate(order, 1):
        atoms, kinds, labels = fit.batch(indices)
        logits, center = model(atoms, kinds)
        nll, _ = exact_integer_nll(logits, center, labels)
        loss = nll.mean()
        if not torch.isfinite(loss):
            raise ValueError(f"nonfinite training NLL in {arm} at update {step}")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        paid += atoms.numel()
        active += int((kinds != data.PAD).sum())
        interval_loss += float(nll.detach().sum())
        interval_targets += len(indices)
        if step in CHECKPOINTS:
            scored, _ = evaluate(model, calibration)
            scored.update(fit_interval_NLL=interval_loss / interval_targets, cumulative_fit_positions=paid)
            curve[str(step)] = scored
            interval_loss = 0.
            interval_targets = 0
            model.train()
            print(arm, seed, step, scored["mean_NLL"], paid, flush=True)
    weights = run / f"weights-{receipt}.pt"
    torch.save(model.state_dict(), weights)
    study.save(owner, dict(arm=arm, seed=seed, updates=STEPS, batch=study.BATCH, lr=LR, fit_targets=order.size,
                           active_positions=active, actual_positions=paid, padding_positions=paid-active,
                           realized_targets_history_sha256=sha256(order.tobytes()).hexdigest(),
                           initial_weight_sha256=initialization, weights_sha256=study.digest(weights),
                           calibration=curve, start_utc=started, end_utc=study.utc(), cpu_seconds=time.process_time()-cpu_start))


def trained(run):
    for seed in SEEDS:
        receipts = [study.read(run / f"train-{label_for(arm, seed)}.json") for arm in data.ARMS]
        for field in ("seed", "updates", "batch", "fit_targets", "realized_targets_history_sha256", "initial_weight_sha256"):
            if len({row[field] for row in receipts}) != 1:
                raise ValueError(f"trained arms were not matched on {field}")


def score(run, arm, seed):
    anchor_gate(run)
    trained(run)
    started = study.utc()
    label = label_for(arm, seed)
    receipt = study.read(run / f"train-{label}.json")
    package = study.checked(run / f"weights-{label}.pt", receipt["weights_sha256"])
    model = Readout()
    model.load_state_dict(torch.load(package, map_location="cpu", weights_only=True))
    development = Panel(run, "development", arm)
    stats, arrays = evaluate(model, development, full=True)
    path = run / f"scores-{label}.npz"
    if path.exists():
        raise FileExistsError(path)
    np.savez_compressed(path, **arrays)
    study.save(run / f"score-{label}.json", dict(arm=arm, seed=seed, scope="synthetic development",
                                                scores_sha256=study.digest(path), start_utc=started,
                                                end_utc=study.utc(), **stats))
    print(arm, seed, stats, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("gate", "train", "score"))
    parser.add_argument("--run", default=data.RUN, type=Path)
    parser.add_argument("--arm", choices=data.ARMS)
    parser.add_argument("--seed", choices=SEEDS, type=int)
    args = parser.parse_args()
    data.pin()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if args.phase == "gate":
        gate(args.run)
    elif args.arm is None or args.seed is None:
        parser.error("train and score require a registered arm and seed")
    elif args.phase == "train":
        train(args.run, args.arm, args.seed)
    else:
        score(args.run, args.arm, args.seed)
