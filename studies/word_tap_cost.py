"""Measure equal-width CPU input construction, forward, and updates for the in-word read."""

import argparse
from pathlib import Path
from statistics import median
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np
import psutil
import torch
from torch.nn import functional as F

import generic_window_data as generic
import raw_bpe_factor_data as direct
import raw_bpe_factor_eval as archive
import span_hint_fit as prior
import word_tap_eval as panel
import word_tap_head as model
import word_tap_inputs as inputs


DATA, ARMS = inputs.DATA, inputs.ARMS


@torch.no_grad()
def observed_operator(heads, packet, side):
    attention = F.scaled_dot_product_attention
    widths = (packet["ids"] != direct.PAD).sum(1).reshape(-1, direct.BATCH).max(1)
    results = {}
    for width in np.unique(widths):
        start = int(np.flatnonzero(widths == width)[0]) * direct.BATCH
        ids, cut, _, paid = model.base.batch(packet["ids"], packet["cuts"], packet["labels"], start)
        captured, to_layer = {}, {}
        for arm, head in heads.items():
            def record(query, keys, values, *, attn_mask):
                captured[arm] = (query, keys, values, attn_mask)
                return attention(query, keys, values, attn_mask=attn_mask)

            def observe(_module, args):
                to_layer[arm] = args[0].clone()

            handle = head.key_norm.register_forward_pre_hook(observe)
            try:
                with patch.object(F, "scaled_dot_product_attention", side_effect=record):
                    head(ids, cut)
            finally:
                handle.remove()
        query, keys, values, mask = captured["direct"]
        rows = np.arange(direct.BATCH)
        for arm in ARMS:
            q, k, v, visible = captured[arm]
            torch.testing.assert_close(query, q, rtol=0, atol=0)
            torch.testing.assert_close(mask, visible, rtol=0, atol=0)
            assert k.shape == keys.shape and v.shape == values.shape and mask.dtype == torch.bool
            slot = side[f"{arm}_owner"][start:start + direct.BATCH]
            literal = side[arm][start:start + direct.BATCH]
            selected = slot >= 0
            unmarked = np.ones(ids.shape, dtype=bool)
            unmarked[rows[selected], slot[selected]] = False
            for reference, changed in ((to_layer["direct"], to_layer[arm]), (keys.transpose(1, 2), k.transpose(1, 2)),
                                       (values.transpose(1, 2), v.transpose(1, 2))):
                torch.testing.assert_close(reference[unmarked], changed[unmarked], rtol=0, atol=0)
            take = (rows[selected], slot[selected])
            torch.testing.assert_close(to_layer[arm][take] - to_layer["direct"][take],
                                       heads[arm].token.weight[literal[selected].astype(np.int64)], rtol=0, atol=2e-6)
        assert paid == ids.numel() + cut.numel()
        results[int(width)] = dict(key_shape=list(keys.shape), value_shape=list(values.shape), query_shape=list(query.shape),
                                   mask=list(mask.shape), mask_dtype=str(mask.dtype), paid=paid,
                                   old_word_embedding_bytes=ids.numel()*model.base.WIDTH*keys.element_size(),
                                   maximum_literal_embedding_bytes=direct.BATCH*model.base.WIDTH*keys.element_size())
    return results


def balanced(order, loops):
    for repeat in range(loops):
        roll = repeat % len(order)
        current = order[roll:] + order[:roll]
        yield current if (repeat // len(order)) % 2 == 0 else current[::-1]


def chosen_groups(packet, count):
    offsets = np.linspace(0, len(packet["rows"]) // direct.BATCH - 1, num=count, dtype=int) * direct.BATCH
    return (offsets[:, None] + np.arange(direct.BATCH)).flatten()


@torch.no_grad()
def forward_time(heads, ctx, images, packet):
    selected = chosen_groups(packet, 96)
    frozen = {key: packet[key][selected] for key in ("ids", "rows", "cuts", "labels")}
    stages = ("warm_model", "construct_and_model")
    order = tuple(heads)
    b = direct.BATCH
    counts = len(selected) // b
    data = [model.base.batch(frozen["ids"], frozen["cuts"], frozen["labels"], j*b) for j in range(counts)]

    def cold(j):
        sl = slice(j*b, (j+1)*b)
        rows, cuts = frozen["rows"][sl], frozen["cuts"][sl]
        encoded, _ = direct.pack(ctx.dictionary, direct.CODECS.windows(images, rows, cuts))
        return model.base.batch(encoded, cuts, frozen["labels"][sl], 0)

    for j, expected in enumerate(data):
        actual = cold(j)
        for a, e in zip(actual[:3], expected[:3], strict=True):
            torch.testing.assert_close(a, e, rtol=0, atol=0)
        assert actual[3] == expected[3]
    for head in heads.values():
        for ids, cut, _, _ in data:
            head(ids, cut)
    elapsed = {stage: {arm: [] for arm in order} for stage in stages}
    for cycle in balanced(order, 16):
        for stage in stages:
            for arm in cycle:
                started = perf_counter_ns()
                for j, prepared in enumerate(data):
                    ids, cut, _, _ = prepared if stage == "warm_model" else cold(j)
                    heads[arm](ids, cut)
                elapsed[stage][arm].append(perf_counter_ns() - started)
    return {stage: metrics(times, counts, sum(item[3] for item in data)) for stage, times in elapsed.items()}


def metrics(times, batches, actual):
    return dict(known_wall_ns=times, batches_per_timing=batches, original_targets_per_timing=batches*direct.BATCH,
                physical_positions_per_timing=actual, median_ns_per_batch={arm: median(v)/batches for arm, v in times.items()},
                paired_ratios={arm: [a/d for a, d in zip(v, times["direct"], strict=True)] for arm, v in times.items()})


def update_time(heads, initial, train):
    chosen = chosen_groups(train, 96)
    target = {key: train[key][chosen] for key in ("ids", "cuts", "labels")}
    count = len(chosen)//direct.BATCH
    data = [model.base.batch(target["ids"], target["cuts"], target["labels"], j*direct.BATCH) for j in range(count)]

    def update(head, batch_list):
        head.train()
        head.load_state_dict(initial)
        optimizer = torch.optim.AdamW(head.parameters(), lr=.001)
        start = perf_counter_ns()
        for ids, cut, y, _ in batch_list:
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(head(ids, cut), y)
            loss.backward()
            optimizer.step()
        finish = perf_counter_ns()
        assert torch.isfinite(loss) and {int(x["step"]) for x in optimizer.state.values()} == {len(batch_list)}
        return finish - start

    for head in heads.values():
        update(head, data[:16])
    order = tuple(heads)
    times = {arm: [] for arm in order}
    for cycle in balanced(order, 16):
        for arm in cycle:
            times[arm].append(update(heads[arm], data))
    return metrics(times, count, sum(item[3] for item in data))


def measure(run, name):
    registry, old, legacy, manifests = inputs.frozen(run)
    ctx = direct.context(direct.RUN, name, old)
    seed = DATA.SEEDS[0]
    packet, side = panel.archived_packet(name, registry, old, manifests, dense=False)
    train = direct.case(direct.RUN, name, f"train-{seed}", old)
    ancestor, protocol, _ = generic.source(legacy)
    images, targets = generic.prior.frozen_inputs(name, "dev", ancestor, protocol)
    for key in targets:
        np.testing.assert_array_equal(packet[key], targets[key])
    loc = archive.training.target(direct.RUN, name, seed)
    finished = torch.load(archive.owned(loc / "model.pt", manifests[direct.RUN]), weights_only=True)
    initial = torch.load(prior.initial(direct.RUN, manifests[direct.RUN], name, seed), weights_only=True)
    heads = {"direct": model.base.initialized(ctx, seed), "above": model.make(ctx, "above", seed),
             "foil": model.make(ctx, "foil", seed), "off": model.make(ctx, "above", seed, inject=False)}
    for current in heads.values():
        current.load_state_dict(finished)
        current.eval()
    operator = observed_operator(heads, packet, side)
    durations = forward_time(heads, ctx, images, packet)
    durations["prepared_update"] = update_time(heads, initial, train)
    buffers = {key: getattr(heads["above"], key).nelement() * getattr(heads["above"], key).element_size()
               for key in ("read_address", "expansion")}
    DATA.files.save(run / f"{name}-cost.json", dict(cpu=psutil.Process().cpu_affinity(), stages=durations,
                    setup_model_bytes=buffers, real_operator=operator, setup_excluded_from_timing=True,
                    device="cpu", physical_working_set_at_finish=psutil.Process().memory_info().rss))
    print(name, {stage: item["median_ns_per_batch"] for stage, item in durations.items()}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=DATA.DATASETS)
    parser.add_argument("--run", type=Path, default=inputs.RUN)
    parser.add_argument("--cpu", type=int)
    args = parser.parse_args()
    if args.cpu is not None:
        psutil.Process().cpu_affinity([args.cpu])
    generic.prior.HISTORY.configure_cpu()
    torch.use_deterministic_algorithms(True)
    measure(args.run, args.dataset)
