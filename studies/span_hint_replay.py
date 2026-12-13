"""Check geometry with archived direct-BPE weights and account for the existing attention axis."""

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
import generic_window_eval as evaluation
import raw_bpe_factor_data as direct
import raw_bpe_factor_eval as archive
import span_hint_data as inputs
import span_hint_eval as outcomes
import span_hint_fit as fitting


DATA, ARMS = inputs.DATA, inputs.ARMS


@torch.no_grad()
def operator_account(heads, packet, marks):
    batch = inputs.BATCH
    widths = evaluation.widths(packet["ids"])
    originals = F.scaled_dot_product_attention
    shapes = {}
    for width in np.unique(widths):
        start = int(np.flatnonzero(widths == width)[0]) * batch
        ids, cuts, _, paid = fitting.base.batch(packet["ids"], packet["cuts"], packet["labels"], start)
        observed = {}
        for arm, head in heads.items():
            def capture(query, keys, values, *, attn_mask):
                observed[arm] = query, keys, values, attn_mask
                return originals(query, keys, values, attn_mask=attn_mask)

            with patch.object(F, "scaled_dot_product_attention", side_effect=capture):
                head(ids, cuts)
        open_slots = ids != inputs.PAD
        assert paid == batch * (int(width) + 1)
        query, keys, values, old_mask = observed["direct"]
        torch.testing.assert_close(old_mask[:, 0, 0], open_slots, rtol=0, atol=0)
        mask_bytes = {}
        for arm in ARMS:
            new_query, new_keys, new_values, mask = observed[arm]
            for old, new in zip((query, keys, values), (new_query, new_keys, new_values), strict=True):
                torch.testing.assert_close(old, new, rtol=0, atol=0)
            expected = torch.zeros_like(ids, dtype=keys.dtype).masked_fill(~open_slots, -torch.inf)
            row = np.arange(batch)
            ordinal = marks[arm][start:start + batch]
            eligible = ordinal >= 0
            expected[row[eligible], ordinal[eligible]] = fitting.GAIN
            torch.testing.assert_close(mask[:, 0, 0], expected, rtol=0, atol=0)
            mask_bytes[arm] = mask.numel() * mask.element_size()
        shapes[int(width)] = dict(query=list(query.shape), keys_values=list(keys.shape),
                                  mask=list(old_mask.shape), base_bool_bytes=old_mask.numel() * old_mask.element_size(),
                                  bias_fp32_bytes=mask_bytes["above"], paid=paid)
        assert mask_bytes["above"] == mask_bytes["foil"]
    return dict(widths=shapes, coordinate_table_bytes=heads["above"].hint_address.numel() *
                heads["above"].hint_address.element_size(),
                work="one lookup per target, endpoint-minus-width and comparisons per key, bool mark, FP32 mask; same Q/K/V extents")


@torch.no_grad()
def timed_forward(heads, packet):
    total = len(packet["rows"]) // inputs.BATCH
    starts = np.linspace(0, total - 1, num=96, dtype=int) * inputs.BATCH
    batches = [fitting.base.batch(packet["ids"], packet["cuts"], packet["labels"], int(start))[:2] for start in starts]
    order = tuple(heads)
    times = {arm: [] for arm in order}
    for head in heads.values():
        for ids, cuts in batches:
            head(ids, cuts)
    for repeat in range(16):
        offset = repeat % len(order)
        period = order[offset:] + order[:offset]
        if (repeat // len(order)) % 2:
            period = period[::-1]
        for arm in period:
            started = perf_counter_ns()
            for ids, cuts in batches:
                heads[arm](ids, cuts)
            times[arm].append(perf_counter_ns() - started)
    return dict(batches=len(batches), original_targets=len(batches) * inputs.BATCH, wall_ns=times,
                median_ns_per_batch={arm: median(spans) / len(batches) for arm, spans in times.items()},
                scope="warm forward only, prepared tensors, same actual B8 batches")


def replay(run, name):
    registry, source, old_gate, _, previous, manifest = inputs.checked(run)
    ctx = direct.context(source, name, old_gate)
    packet, marks = inputs.read_case(run, name, "dev", registry, source, old_gate)
    classes = evaluation.images_by_class(previous, name)
    output = run / "geometry-replay" / name
    output.mkdir(parents=True, exist_ok=True)
    paired = {}
    for seed in DATA.SEEDS:
        reference = source / "four-cells" / f"{name}-{seed}.npz"
        current = outcomes.archived_scores(reference, manifest, packet)
        loc = archive.training.target(source, name, seed)
        receipt = DATA.files.read(archive.owned(loc / "fit.json", manifest))
        weights = archive.owned(loc / "model.pt", manifest)
        DATA.check_path(weights, receipt["model_sha256"])
        state = torch.load(weights, weights_only=True)
        heads = {"direct": fitting.base.initialized(ctx, seed).eval(),
                 **{arm: fitting.make(ctx, arm, seed).eval() for arm in ARMS},
                 "zero_bias": fitting.make(ctx, "above", seed, gain=0.).eval()}
        for arm, head in heads.items():
            head.load_state_dict(state)
            current[arm + "_replay"], paid = evaluation.score(head, packet, packet["ids"])
            assert paid == registry["boards"][f"{name}-dev"]["positions"]["paid"]
        np.testing.assert_allclose(current["direct_replay"], current["direct"], rtol=0, atol=2e-5)
        np.testing.assert_allclose(current["zero_bias_replay"], current["direct_replay"], rtol=0, atol=2e-5)
        same_word_or_absent = marks["above"] == marks["foil"]
        np.testing.assert_array_equal(current["above_replay"][same_word_or_absent], current["foil_replay"][same_word_or_absent])
        if seed == DATA.SEEDS[0]:
            account = operator_account({arm: heads[arm] for arm in ("direct", *ARMS)}, packet, marks)
            costs = timed_forward(heads, packet)
        paired[seed] = current
        DATA.write_arrays(output / f"{seed}.npz", **{key: packet[key] for key in generic.META}, **current)
    comparisons = {"above-foil": ("foil_replay", "above_replay"),
                   "above-no-hint": ("zero_bias_replay", "above_replay"),
                   "foil-no-hint": ("zero_bias_replay", "foil_replay")}
    masks = outcomes.scopes(packet, marks)
    by_seed = {str(seed): outcomes.estimates(values, comparisons, packet, classes, masks, seed) for seed, values in paired.items()}
    pooled = outcomes.estimates(evaluation.merged(paired), comparisons, packet, classes, masks, 88317)
    DATA.files.save(output / "report.json", dict(by_seed=by_seed, seed_mean=pooled, attention=account, timing=costs, at_utc=DATA.files.utc()))
    print(name, {key: value["delta"] for key, value in pooled["cross"].items()}, costs["median_ns_per_batch"], flush=True)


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
    replay(args.run, args.dataset)
