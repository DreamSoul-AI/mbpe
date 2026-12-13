"""Replay uniform raw byte edits through a bounded local Rust BPE repair."""

import argparse
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np
import psutil

from cifar10_fm_input_only import ARCHIVE, BYTE_HEAD, PLAN, SIZE, TRUNK, VOCAB, Reader, raw_hash, read, read_rows, save, sha
from cifar10_fm_split_merge import EDIT, RATIO, SEED, SPLIT, State, raw, tree_for, verify_rgb


OLD = Path("tmp/2026-12-07-cifar-split-merge/run")
STEPS = 16


def schedule(index):
    rng = np.random.default_rng(SEED+index)
    shape = (STEPS, SIZE)
    anchor = rng.integers(SIZE, size=shape)
    kind = rng.integers(3, size=shape)
    rng.integers(RATIO, size=shape)  # Preserve the frozen order of all four draws.
    value = rng.integers(256, size=shape)
    return [list(zip(a[k == EDIT].tolist(), v[k == EDIT].tolist(), strict=True))
            for a, k, v in zip(anchor, kind, value, strict=True)]


def encode(reader, blob):
    shifted = np.frombuffer(blob, dtype=np.uint8).astype("<u2")
    shifted += 256
    result = reader.native.encode(shifted.tobytes().decode("utf-16-le"), add_special_tokens=False)
    return reader.inverse_order[result.ids].tolist()


def start_at(state, index):
    while state.slots[index] < 0:
        index -= 1
    return index


def repair(reader, state, pixels, at, value, anchor):
    tree = state.tree
    root = state.slots[anchor]
    width = tree.widths[root]
    end = anchor+width
    lo = start_at(state, anchor-1) if anchor else anchor
    hi = end+tree.widths[state.slots[end]] if end < SIZE else end
    assert hi-lo <= 3*max(tree.widths)
    node = anchor
    splits = 0
    while state.slots[at] < 0 or state.slots[at] >= 256:
        assert state.move(SPLIT, node) is not None
        boundary = node+tree.widths[state.slots[node]]
        if at >= boundary:
            node = boundary
        splits += 1
    peak = state.length
    assert state.move(EDIT, at, value) == (EDIT, at, pixels[at])
    pixels[at] = value
    chunk = pixels[lo:hi]
    words = encode(reader, chunk)
    assert raw(tree, words) == chunk
    count_before = sum(t >= 0 for t in state.slots[lo:hi])
    replacement = State(tree, words).slots
    state.slots[lo:hi] = replacement
    state.length += len(words)-count_before
    return lo, hi, splits, max(peak, state.length)


def reverse_probe(reader, before, before_pixels, after, pixels, at, lo, hi, trace):
    restored = State(before.tree, after.tokens())
    restored_pixels = pixels.copy()
    back_lo, back_hi, *_ = repair(reader, restored, restored_pixels, at, before_pixels[at], start_at(restored, at))
    assert restored_pixels == before_pixels
    np.testing.assert_array_equal(verify_rgb(reader, before.tree, restored), np.frombuffer(before_pixels, dtype=np.uint8))
    same = restored.slots == before.slots
    if not same and "reverse_before" not in trace:
        for name, state in (("before", before), ("after", after), ("restored", restored)):
            trace[f"reverse_{name}"] = np.array(state.slots, dtype=np.int16)
        changed = [i for i, (a, b) in enumerate(zip(before.slots, restored.slots, strict=True)) if a != b]
        return same, {"byte": at, "old_value": before_pixels[at], "new_value": pixels[at],
                      "forward_window": [lo, hi], "forced_reverse_window": [back_lo, back_hi],
                      "changed_token_starts_after_restore": changed,
                      "old_region": before.slots[min(lo,back_lo):max(hi,back_hi)],
                      "restored_region": restored.slots[min(lo,back_lo):max(hi,back_hi)],
                      "forward_probability": 1/(3*SIZE*256), "reverse_probability": 0.}
    return same, None


def run_image(reader, tree, tokens, index, arm, trace, old_states):
    state = State(tree, tokens)
    initial = raw(tree, tokens)
    pixels, control = bytearray(initial), bytearray(initial)
    widths = reader.widths[tokens]
    merged, motif = np.repeat(widths > 1, widths), np.repeat(widths == 24, widths)
    redrawn, rounds = np.zeros(SIZE, dtype=bool), []
    stats = Counter()
    coverage, witness = Counter(), None
    peak = state.length
    clocked = 0.
    for sweep, updates in enumerate([[]]+schedule(index)):
        probed = False
        peak_step = state.length
        elapsed_before_probe = 0.
        start = perf_counter()
        for at, val in updates:
            redrawn[at] = True
            control[at] = val
            if val == pixels[at]:
                continue
            anchor = start_at(state, at)
            do_probe = not probed and tree.widths[state.slots[anchor]] > 1
            if do_probe:
                before_clock = perf_counter()
                before = State(tree, state.tokens())
                before_pixels = pixels.copy()
                elapsed_before_probe += perf_counter()-before_clock
            lo, hi, splits, high = repair(reader, state, pixels, at, val, anchor)
            stats[hi-lo] += 1
            coverage["splits"] += splits
            peak_step = max(peak_step, high)
            if do_probe:
                before_clock = perf_counter()
                assert state.slots[:lo] == before.slots[:lo] and state.slots[hi:] == before.slots[hi:]
                same, first = reverse_probe(reader, before, before_pixels, state, pixels, at, lo, hi, trace)
                elapsed_before_probe += perf_counter()-before_clock
                coverage["reverse_trials"] += 1
                coverage["reverse_recovered"] += int(same)
                probed = True
                if first is not None:
                    witness = first | {"role": arm, "row": index, "sweep": sweep}
        clocked += perf_counter()-start-elapsed_before_probe
        peak = max(peak, peak_step)
        assert pixels == control
        rgb = verify_rgb(reader, tree, state)
        assert rgb.tobytes() == pixels
        canonical, _ = reader.parse(rgb[None])
        if arm == "dev" and sweep in (0, 1, 4, 16):
            np.testing.assert_array_equal(rgb, old_states[f"full_bytes_{index}_{sweep}"])
        trace[f"{arm}_{index}_{sweep}_local"] = np.asarray(state.slots, dtype=np.int16)
        trace[f"{arm}_{index}_{sweep}_canonical"] = np.asarray(State(tree, canonical[0][0]).slots, dtype=np.int16)
        trace[f"{arm}_{index}_{sweep}_raw"] = rgb
        rounds.append({"words": state.length, "peak_step": peak_step, "peak_cumulative": peak,
                       "full_recut_words": len(canonical[0][0]), "canonical": np.array_equal(state.tokens(), canonical[0][0]),
                       "redrawn": int(redrawn.sum()), "initial_merged": int(merged.sum()),
                       "merged_redrawn": int(redrawn[merged].sum()), "initial_24_bytes": int(motif.sum()),
                       "redrawn_24_bytes": int(redrawn[motif].sum())})
    return {"rounds": rounds, "repair_window_histogram": dict(stats), "counts": dict(coverage),
            "cpu_edit_loop_s": clocked}, witness


def full_recut_clock(reader, tree, tokens, index, expected, role):
    pixels = bytearray(raw(tree, tokens))
    total, time_sum = 0, 0.
    counts = []
    for s, updates in enumerate(schedule(index), 1):
        for at, value in updates:
            if pixels[at] == value:
                continue
            pixels[at] = value
            start = perf_counter()
            recut = encode(reader, pixels)
            time_sum += perf_counter()-start
            total += 1
        np.testing.assert_array_equal(np.frombuffer(pixels, dtype=np.uint8), expected[f"{role}_{index}_{s}_raw"])
        np.testing.assert_array_equal(State(tree, recut).slots, expected[f"{role}_{index}_{s}_canonical"])
        counts.append(len(recut))
    return {"recuts": total, "input_bytes_traversed": total*SIZE, "encode_s": time_sum, "words_after_each_sweep": counts}


def cost(panel, field):
    rows = np.array([[item[field] for item in image["rounds"]] for image in panel]).T
    paid = rows.reshape(STEPS+1, -1, 2).max(-1)*2
    raw_b2 = 2*SIZE*(TRUNK+BYTE_HEAD)
    conv = TRUNK*paid+2*SIZE*BYTE_HEAD
    return {"mean_effective_per_image": rows.mean(1).tolist(), "mean_paid_b2": paid.mean(1).tolist(),
            "mean_conv_b2": conv.mean(1).tolist(), "maximum_conv_saved_each_step": (1-conv.mean(1)/raw_b2).tolist(),
            "maximum_conv_saved_16_noisy_steps": float(1-conv[1:].mean()/raw_b2),
            "raw_conv_b2": raw_b2, "output_conv_floor_b2": 2*SIZE*BYTE_HEAD}


def run(out):
    archive = ARCHIVE/"trajectory.npz"
    prior = read(OLD/"protocol.json")
    assert prior["archive"] == sha(archive) and prior["vocab"] == sha(VOCAB)
    assert not prior["formal_or_sealed_read"] and len(set(prior["dev"])) == 20
    reader = Reader()
    tree = tree_for(reader)
    with np.load(archive, allow_pickle=False) as source:
        dev = [row.tolist() for row in read_rows(source, "dev", "bpe512", "clean")]
        fit = [row.tolist() for row in read_rows(source, "fit", "bpe512", "clean")]
    assert [raw_hash(verify_rgb(reader, tree, State(tree, row))) for row in dev] == prior["dev"]
    marked, = [row for row in fit if any(tree.widths[t] == 24 for t in row)]
    assert raw_hash(verify_rgb(reader, tree, State(tree, marked))) == prior["fit_positive"]
    frozen = out/"frozen-plan.md"
    frozen.write_bytes(PLAN.read_bytes())
    save(out/"protocol.json", {"dev": prior["dev"], "fit_positive": prior["fit_positive"], "seed": SEED, "steps": STEPS,
        "proposals_per_step": SIZE, "source": sha(Path(__file__)), "frozen_plan": sha(frozen), "vocab": sha(VOCAB),
        "archive": sha(archive), "prior_protocol": sha(OLD/"protocol.json"), "prior_states": sha(OLD/"states.npz"),
        "prior_report": sha(OLD/"report.json"), "formal_or_sealed_read": False})
    panel, trace, witness = [], {}, None
    with np.load(OLD/"states.npz", allow_pickle=False) as old_states:
        for i, row in enumerate(dev):
            image, evidence = run_image(reader, tree, row, i, "dev", trace, old_states)
            panel.append(image)
            witness = witness or evidence
        positive, evidence = run_image(reader, tree, marked, 0, "fit", trace, old_states)
        witness = witness or evidence
    local, full = cost(panel, "words"), cost(panel, "full_recut_words")
    old = read(OLD/"report.json")
    assert [item["rounds"][-1]["redrawn"] for item in panel] == [x["16"]["redrawn"] for x in old["per_image"]["full_bytes"]]
    assert [item["rounds"][-1]["merged_redrawn"] for item in panel] == [x["16"]["merged_redrawn"] for x in old["per_image"]["full_bytes"]]
    global_cost = {role: full_recut_clock(reader, tree, row, 0, trace, role) for role, row in (("dev", dev[0]), ("fit", marked))}
    gates = {"counted_conv": local["maximum_conv_saved_16_noisy_steps"] >= .05, "same_repair_reverse_not_falsified": witness is None}
    np.savez_compressed(out/"states.npz", **trace)
    save(out/"report.json", {"dev": panel, "fit_positive": positive, "reverse_witness": witness,
        "local_cost": local, "full_recut_cost": full, "full_recut_every_edit": global_cost,
        "prior_random_split_merge": old["summary"]["local"]["16"], "gates": gates, "promotion": all(gates.values()),
        "training_updates": 0, "formal_or_sealed_read": False})
    print("selected leaf CPU gates", gates, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    args.out.mkdir(parents=True, exist_ok=False)
    run(args.out)
