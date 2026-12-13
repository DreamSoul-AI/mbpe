"""Test a fixed 16-label projection block on the frozen 512-rule schedule."""

import argparse
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import psutil
import torch
from torch.nn import functional as F
from torch.utils.flop_counter import FlopCounterMode

from cifar10_bpe80_prefix_cost import bill
from cifar10_factor512_preplan_gpu import PROBES, RUN
from cifar10_factor512_preplan import (
    GPU, PRIOR, flow, mechanism, pilot, planned_loss, prepare, read, sha, table, target_batch,
)


BLOCK = 16
IGNORE = -100


@dataclass(frozen=True)
class Blocks:
    pair: tuple
    group: torch.Tensor
    row: torch.Tensor
    label: torch.Tensor


def pack(batch_plan):
    plan = batch_plan.groups
    rows, labels, groups = [], [], []
    for group, (ordered, members) in enumerate(zip(
        plan.order.split(plan.counts), plan.grouped_labels, strict=True
    )):
        if len(ordered):
            extra = -len(ordered) % BLOCK
            rows.append(F.pad(ordered, (0, extra), value=len(plan.order)))
            labels.append(F.pad(members, (0, extra), value=IGNORE))
            groups.extend([group] * ((len(ordered) + extra) // BLOCK))
    if not groups:
        raise ValueError("No active labels to pack")
    return Blocks(batch_plan.pair, plan.order.new_tensor(groups), torch.cat(rows).reshape(-1, BLOCK),
                  torch.cat(labels))


def block_loss(head, hidden, pair, plan, blocks):
    if (tuple(pair) != plan.pair or plan.pair != blocks.pair
            or (hidden.shape[0], hidden.shape[2]) != plan.shape
            or hidden.device != blocks.row.device):
        raise ValueError("Batch identity, shape or device differs from block plan")
    state = hidden.transpose(1, 2)[plan.image, plan.column]
    padded_state = F.pad(state, (0, 0, 0, 1))
    scores = torch.bmm(padded_state[blocks.row], head.weight[blocks.group].transpose(1, 2))
    scores = scores + head.bias[blocks.group, None, :]
    scores = scores.masked_fill(~head.valid[blocks.group, None, :], -torch.inf)
    members = F.cross_entropy(scores.flatten(0, 1), blocks.label, ignore_index=IGNORE)
    return F.cross_entropy(head.groups(state), plan.groups.group) + members


def batch_cost(counts, paid, width):
    active = int(counts.sum())
    groups, members = len(counts), mechanism.MEMBERS
    occupied = int(np.count_nonzero(counts))
    blocks = int(((counts + BLOCK - 1) // BLOCK).sum())
    packed = blocks * BLOCK
    weights = 4 * blocks * members * (width + 1)
    mask = blocks * members
    hidden = 4 * packed * width
    logits = 4 * packed * members
    root = 4 * active * groups
    dense_logits = 4 * paid * 768
    index_bytes = 8 * (blocks + 2 * packed + 3 * active)
    return dict(active=active, paid=paid, occupied=occupied, blocks=blocks, packed=packed,
                weight_bias_bytes=weights, repeated_weight_bias_bytes=(
                    4 * (blocks - occupied) * members * (width + 1)),
                block_mask_bytes=mask, packed_hidden_bytes=hidden, member_logit_bytes=logits,
                root_logit_bytes=root, index_bytes=index_bytes,
                block_principal_bytes=weights+mask+hidden+logits, dense_logit_bytes=dense_logits,
                dense_flop=6*paid*width*768, grouped_flop=6*active*width*(groups+members),
                block_flop=6*width*(active*groups+packed*members))


def checked_batch(model, head, target, pair, mapping, batch, cost):
    plan = prepare(head, pair, target, mapping)
    blocks = pack(plan)
    keep = blocks.label != IGNORE
    ordered = blocks.row.flatten()[keep]
    torch.testing.assert_close(ordered, plan.groups.order, atol=0, rtol=0)
    torch.testing.assert_close(
        blocks.group.repeat_interleave(BLOCK)[keep] * mechanism.MEMBERS + blocks.label[keep],
        mapping[target[plan.image, plan.column]][ordered], atol=0, rtol=0,
    )
    assert len(blocks.group) == cost["blocks"]
    assert torch.equal(blocks.row.flatten()[~keep], torch.full_like(blocks.label[~keep], len(ordered)))
    rng = torch.Generator().manual_seed(flow.SEED+1+batch)
    time = torch.rand(2, generator=rng)
    active = target != IGNORE
    noisy = pilot.transition(target, time, 768, rng)
    hidden = model.hidden(noisy, time, active)
    parameters = (hidden, *model.embedding.parameters(), *model.input.parameters(),
                  *model.body.parameters(), *head.parameters())
    reference = planned_loss(head, hidden, pair, plan)
    expected = torch.autograd.grad(reference, parameters, retain_graph=True)
    with torch.autograd.profiler.profile(record_shapes=True) as profile:
        with torch.autograd.profiler.record_function("block_forward"):
            loss = block_loss(head, hidden, pair, plan, blocks)
        actual = torch.autograd.grad(loss, parameters)
    torch.testing.assert_close(loss, reference, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)
    ops = Counter(event.name for event in profile.function_events)
    forward = next(event for event in profile.function_events if event.name == "block_forward")
    forward_bmm = sum(event.name == "aten::bmm" and event.cpu_parent is forward
                      for event in profile.function_events)
    assert forward_bmm == 1 and ops["aten::bmm"] == 3 and ops["aten::cross_entropy_loss"] == 2
    head_input = hidden.detach().requires_grad_()
    with FlopCounterMode(display=False) as counter:
        head_loss = block_loss(head, head_input, pair, plan, blocks)
        torch.autograd.grad(head_loss, (head_input, *head.parameters()))
    assert counter.get_total_flops() == cost["block_flop"]
    assert torch.count_nonzero(actual[0].transpose(1, 2)[~active]) == 0
    empty = torch.as_tensor(plan.groups.counts) == 0
    gradients = dict(zip(head.parameters(), actual[-4:], strict=True))
    assert torch.count_nonzero(gradients[head.weight][empty]) == 0
    assert torch.count_nonzero(gradients[head.bias][empty]) == 0
    with torch.no_grad():
        altered = hidden.masked_fill(~active[:, None], float("nan"))
        torch.testing.assert_close(block_loss(head, altered, pair, plan, blocks), loss, atol=0, rtol=0)
        wrong_blocks = pack(prepare(head, pair[::-1], target.flip(0), mapping))
        for wrong, wrong_hidden, route in ((pair[::-1], hidden, blocks),
                                           (pair, hidden[:, :, :-1], blocks),
                                           (pair, hidden, wrong_blocks)):
            try:
                block_loss(head, wrong_hidden, wrong, plan, route)
            except ValueError:
                pass
            else:
                raise AssertionError("Invalid pair or width accepted")
        try:
            pack(prepare(head, pair, torch.full_like(target, IGNORE), mapping))
        except ValueError:
            pass
        else:
            raise AssertionError("All-PAD targets accepted")
    names = ("aten::bmm", "aten::addmm", "aten::mm", "aten::cross_entropy_loss", "aten::index",
             "aten::_index_put_impl_", "aten::masked_fill", "aten::nonzero", "aten::sort", "aten::bincount")
    return {"batch": batch, "pair": pair, "loss": float(loss.detach()),
            "loss_abs_delta": float((loss-reference).abs().detach()),
            "max_gradient_abs_delta": max(float((a-b).abs().max()) for a,b in zip(actual, expected)),
            "gradient_tensors": len(actual), "shape_counted_flop": counter.get_total_flops(),
            "forward_bmm": forward_bmm,
            "available_pad": target.numel()-len(ordered), "empty_groups": int(empty.sum()),
            "tail_labels": plan.groups.counts[-1], "ops": {name: ops[name] for name in names}}


def run(out):
    old = read(RUN/"run"/"report.json")
    prior = read(PRIOR/"report.json")
    protocol = read(GPU/"verified"/"protocol.json")
    schedule = read(GPU/"verified"/"report.json")["plans"]["factor"]
    asset, vocab = GPU/"verified"/"models.pt", PRIOR/"prefix-512.json"
    assert old["fit"] == prior["fit"] == protocol["fit"]
    assert sha(asset) == old["model_sha256"] and sha(vocab) == old["vocabulary_sha256"]
    assert sha(PRIOR/"streams.npz") == prior["streams_sha256"]
    words = table(vocab)[1]
    assert len(words) == 768 and [word.hex() for word in words] == protocol["words_hex"]
    slots, _ = mechanism.single_width_layout(np.asarray(list(map(len, words))))
    valid = slots >= 0
    mapping = torch.empty(768, dtype=torch.long)
    mapping[slots[valid]] = torch.where(valid.flatten())[0]
    assert torch.equal(slots.flatten()[mapping], torch.arange(768))
    checkpoint = torch.load(asset, weights_only=True, map_location="cpu")
    model = pilot.Endpoint(768).eval()
    model.load_state_dict(checkpoint["factor"])
    head = mechanism.Factored(pilot.WIDTH, len(slots), valid).eval()
    head.load_state_dict(checkpoint["head"])
    with np.load(PRIOR/"streams.npz", allow_pickle=False) as payload:
        rows = np.split(payload["ids_512"], np.cumsum(payload["lengths_512"])[:-1])
    per_image = np.stack([np.bincount(mapping.numpy()[row]//mechanism.MEMBERS,
                                    minlength=len(slots)) for row in rows])
    costs = []
    for item in schedule:
        counts = per_image[item["pair"]].sum(axis=0)
        cost = batch_cost(counts, item["width"]*2, pilot.WIDTH)
        assert cost["active"] == item["active"]
        assert item["width"] == max(len(rows[i]) for i in item["pair"])
        layers = bill(model, item["width"])
        assert layers.pop("head") == cost["dense_flop"]
        costs.append({"pair": item["pair"], **cost, "trunk_flop": sum(layers.values())})
    assert len(rows) == 80 and len(costs) == 478
    checks = [checked_batch(model, head, target_batch(rows, schedule[i]["pair"]),
                           schedule[i]["pair"], mapping, i, costs[i]) for i in PROBES]
    assert sum(c["available_pad"] for c in checks) > 0
    assert sum(c["empty_groups"] for c in checks) > 0
    assert checks[1]["tail_labels"] > 0
    totals = {key: sum(c[key] for c in costs) for key in costs[0] if key != "pair"}
    assert totals["occupied"] == old["retained_member_launches"]
    assert totals["active"] == old["head_active_positions"]
    reduction = 1-totals["block_flop"]/totals["dense_flop"]
    extra = totals["packed"]/totals["active"]-1
    pass_gate = reduction >= .63 and extra <= .15 and all(
        row["block_principal_bytes"] < row["dense_logit_bytes"] for row in costs
    )
    peaks = {key: max(row[key] for row in costs) for key in (
        "block_principal_bytes", "dense_logit_bytes", "index_bytes", "root_logit_bytes",
        "weight_bias_bytes", "packed", "blocks",
    )}
    result = {"checks": checks, "totals": totals, "batch_tensor_maximums": peaks, "costs": costs,
              "steps": len(costs), "block_width": BLOCK, "model_sha256": sha(asset),
              "vocabulary_sha256": sha(vocab), "archived_stream_sha256": prior["streams_sha256"],
              "padded_member_fraction_over_active": extra, "head_flop_reduction": reduction,
              "member_projection_calls": len(costs), "ce_calls_with_root": 2*len(costs),
              "cpu_admit_device_probe": pass_gate, "optimizer_updates": 0, "device": "cpu",
              "reference_loaded": False, "torch_version": torch.__version__}
    flow.roles.source.write_result(out/"report.json", result)
    print({"passed": pass_gate, "extra": extra, "head_reduction": reduction, "peaks": peaks}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--cpu", type=int, required=True)
    args = parser.parse_args()
    psutil.Process().cpu_affinity([args.cpu])
    flow.roles.source.history.configure_cpu()
    run(args.run)
