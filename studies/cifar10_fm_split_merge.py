"""Test variable-token local split, merge, and byte edits on a fixed RGB8 canvas."""

import argparse
from collections import Counter
from fractions import Fraction
from itertools import product
from pathlib import Path
from random import Random
from time import perf_counter

import numpy as np
import psutil

from cifar10_fm_input_only import ARCHIVE, PLAN, SIZE, VOCAB, Reader, raw_hash, read, read_rows, save, sha
from rust_bpe_bytes import decode_rows


SPLIT, MERGE, EDIT = range(3)
RATIO, SEED = 8, 291207947
SWEEPS = (0, 1, 4, 16)


class Tree:
    def __init__(self, words, merges, base):
        self.words = words
        self.widths = list(map(len, words))
        self.children, self.parents = {}, {}
        self.base = base
        lookup = {word: i for i, word in enumerate(words)}
        seen = set(range(base))
        assert words[:base] == [bytes([i]) for i in range(base)]
        for left, right in merges:
            pair = lookup[left], lookup[right]
            parent = lookup[left+right]
            assert set(pair) <= seen and parent not in seen and pair not in self.parents
            self.children[parent] = pair
            self.parents[pair] = parent
            seen.add(parent)
        assert len(seen) == len(lookup) == len(words)
        for i, word in enumerate(words):
            assert bytes(self.leaves(i)) == word

    def leaves(self, i):
        if i < self.base:
            yield i
        else:
            for child in self.children[i]:
                yield from self.leaves(child)


class State:
    def __init__(self, tree, tokens):
        self.tree = tree
        self.length = len(tokens)
        self.slots = []
        for token in map(int, tokens):
            self.slots.extend([token] + [-1]*(tree.widths[token]-1))

    def tokens(self):
        out = [i for i in self.slots if i >= 0]
        assert len(out) == self.length
        return out

    def move(self, kind, at, value=0):
        token = self.slots[at]
        if token < 0:
            return None
        if kind == EDIT:
            if token >= self.tree.base:
                return None
            self.slots[at] = value
            return EDIT, at, token
        if kind == SPLIT:
            children = self.tree.children.get(token)
            if children is None:
                return None
            left, right = children
            self.slots[at] = left
            self.slots[at+self.tree.widths[left]] = right
            self.length += 1
            return MERGE, at, 0
        right_at = at+self.tree.widths[token]
        if right_at == len(self.slots):
            return None
        parent = self.tree.parents.get((token, self.slots[right_at]))
        if parent is None:
            return None
        self.slots[at], self.slots[right_at] = parent, -1
        self.length -= 1
        return SPLIT, at, 0


def tree_for(reader):
    pairs = read(VOCAB)["model"]["merges"]
    merges = [(bytes(ord(c)-256 for c in a), bytes(ord(c)-256 for c in b)) for a, b in pairs]
    return Tree(reader.words, merges, 256)


def toy():
    tree = Tree([b"\0", b"\1", b"\0\0", b"\0\0\0"], [(b"\0", b"\0"), (b"\0\0", b"\0")], 2)
    states = {t for n in (1, 2, 3) for t in product(range(4), repeat=n) if sum(tree.widths[i] for i in t) == 3}
    kernel = {}
    for t in states:
        row = Counter()
        for at, kind in product(range(3), (SPLIT, MERGE, EDIT)):
            choices = (0, 1) if kind == EDIT else (0,)
            denom = 9 * (RATIO if kind == SPLIT else len(choices))
            for value in choices:
                x = State(tree, t)
                if x.move(kind, at, value) is not None and tuple(x.tokens()) != t:
                    row[tuple(x.tokens())] += Fraction(1, denom)
        row[t] = 1-sum(row.values())
        assert row[t] > 0 and sum(row.values()) == 1 and set(row) <= states
        kernel[t] = row
    for t, row in kernel.items():
        for u, p in row.items():
            assert p*Fraction(1, RATIO**len(t)) == kernel[u][t]*Fraction(1, RATIO**len(u))
    found = {min(states)}
    for _ in states:
        found.update(set().union(*(kernel[x] for x in found)))
    assert found == states
    return {"states": len(states), "reachable": len(found), "detailed_balance": True, "all_self_loop": True}


class DirectSource:
    def __init__(self, tree, size):
        self.groups = {w: [i for i, width in enumerate(tree.widths) if width == w] for w in sorted(set(tree.widths))}
        self.size = size
        self.unit = {w: RATIO**(w-1) for w in self.groups}
        self.mass = [1]+[0]*size
        for s in range(1, size+1):
            self.mass[s] = sum(len(ids)*self.unit[w]*self.mass[s-w] for w, ids in self.groups.items() if w <= s)

    def draw(self, rng):
        tokens, remaining = [], self.size
        while remaining:
            rank = rng.randrange(self.mass[remaining])
            for w, ids in self.groups.items():
                if w > remaining:
                    break
                unit = self.unit[w]*self.mass[remaining-w]
                block = len(ids)*unit
                if rank < block:
                    tokens.append(ids[rank//unit])
                    remaining -= w
                    break
                rank -= block
            else:
                raise AssertionError("No byte-conserving choice")
        return tokens


def raw(tree, tokens):
    return b"".join(tree.words[i] for i in tokens)


def verify_rgb(reader, tree, state):
    tokens = state.tokens()
    native = reader.remap[tokens]
    rgb = decode_rows(reader.native, [native], SIZE, 256)[0]
    assert rgb.astype(np.uint8).tobytes() == raw(tree, tokens) and len(state.slots) == SIZE
    return rgb.astype(np.uint8)


class Route:
    def __init__(self, tree, tokens):
        self.state = State(tree, tokens)
        self.tree = tree
        self.actions, self.inverse = [], []
        self.peak = self.state.length

    def add(self, kind, at, value=0):
        action = (kind, at, value)
        inverse = self.state.move(*action)
        assert inverse is not None
        self.actions.append(action)
        self.inverse.append(inverse)
        self.peak = max(self.peak, self.state.length)

    def expose(self, start, end):
        touched = end
        at = start
        while at < end:
            token = self.state.slots[at]
            assert token >= 0
            width = self.tree.widths[token]
            if width == 1:
                at += 1
            else:
                touched = max(touched, at+width)
                self.add(SPLIT, at)
        return touched-start

    def write(self, start, word):
        for at, value in enumerate(word, start):
            if self.state.slots[at] != value:
                self.add(EDIT, at, value)

    def build(self, start, target):
        pair = self.tree.children.get(target)
        if pair is not None:
            left, right = pair
            self.build(start, left)
            self.build(start+self.tree.widths[left], right)
            self.add(MERGE, start)
        assert self.state.slots[start] == target

    def reverse(self):
        for action in reversed(self.inverse):
            assert self.state.move(*action) is not None

    def stats(self, window):
        counts = Counter(action[0] for action in self.actions)
        return {"proposals_on_route": len(self.actions), "splits": counts[SPLIT], "merges": counts[MERGE],
                "edits": counts[EDIT], "peak_words": self.peak, "max_byte_window": window}


def guided(reader, tree, first, target, full):
    route = Route(tree, first)
    start, max_window = 0, 0
    if full:
        max_window = route.expose(0, SIZE)
        assert route.state.length == SIZE
        route.write(0, raw(tree, target))
    for token in target:
        width = tree.widths[token]
        if not full:
            max_window = max(max_window, route.expose(start, start+width))
            route.write(start, tree.words[token])
        route.build(start, token)
        start += width
    assert start == SIZE and route.state.tokens() == target
    verify_rgb(reader, tree, route.state)
    route.reverse()
    assert route.state.tokens() == first
    verify_rgb(reader, tree, route.state)
    return route.stats(max_window), route.actions, list(reversed(route.inverse))


def width24(reader, tree, tokens):
    route = Route(tree, tokens)
    token = next(i for i in tokens if tree.widths[i] == 24)
    at = route.state.slots.index(token)
    baseline = verify_rgb(reader, tree, route.state)
    n_before = route.state.length
    window = route.expose(at, at+24)
    np.testing.assert_array_equal(verify_rgb(reader, tree, route.state), baseline)
    assert route.state.tokens().count(token) == tokens.count(token)-1 and route.state.length == n_before+23
    position = at+11
    route.add(EDIT, position, route.state.slots[position]^1)
    diff = np.flatnonzero(verify_rgb(reader, tree, route.state) != baseline)
    assert diff.tolist() == [position]
    route.reverse()
    assert route.state.tokens() == tokens
    np.testing.assert_array_equal(verify_rgb(reader, tree, route.state), baseline)
    return route.stats(window) | {"window_start": at, "edited_byte": position, "start_words": n_before,
        "initial_24_words": tokens.count(token), "after_exposure_24_words": tokens.count(token)-1}, route.actions, list(reversed(route.inverse))


def stochastic(reader, tree, starts, arm, trace):
    out = []
    elapsed = 0.
    for i, tokens in enumerate(starts):
        old = State(tree, tokens)
        widths = np.asarray([tree.widths[t] for t in tokens])
        used_to_be_merged = np.repeat(widths > 1, widths)
        used_to_be_24 = np.repeat(widths == 24, widths)
        image = np.frombuffer(raw(tree, tokens), dtype=np.uint8)
        state = State(tree, image if arm == "full_bytes" else tokens)
        rng = np.random.default_rng(SEED+i)
        shape = (max(SWEEPS), SIZE)
        anchors = rng.integers(SIZE, size=shape).tolist()
        kinds = rng.integers(3, size=shape).tolist()
        accepted_split = (rng.integers(RATIO, size=shape) == 0).tolist()
        values = rng.integers(tree.base, size=shape).tolist()
        counts, peak, observed, sum_lengths = Counter(), state.length, [False]*SIZE, 0
        snapshots = {}
        for sweep in range(max(SWEEPS)+1):
            if sweep:
                clock = perf_counter()
                k = sweep-1
                for at, kind, take, value in zip(anchors[k], kinds[k], accepted_split[k], values[k], strict=True):
                    if (arm != "full_bytes" or kind == EDIT) and (kind != SPLIT or take):
                        outcome = state.move(kind, at, value)
                        if outcome is not None:
                            counts[kind] += 1
                            if kind == EDIT:
                                observed[at] = True
                            peak = max(peak, state.length)
                    sum_lengths += state.length
                elapsed += perf_counter()-clock
            if sweep in SWEEPS:
                bytes_now = verify_rgb(reader, tree, state)
                current = state.tokens()
                coverage = np.asarray(observed)
                snapshots[str(sweep)] = {"words": state.length, "peak_words": peak,
                    "mean_words": state.length if sweep == 0 else sum_lengths/(sweep*SIZE),
                    "redrawn": int(coverage.sum()), "initial_merged_bytes": int(used_to_be_merged.sum()),
                    "merged_redrawn": int(coverage[used_to_be_merged].sum()),
                    "initial_24_bytes": int(used_to_be_24.sum()), "initial_24_redrawn": int(coverage[used_to_be_24].sum()),
                    "different_bytes": int(np.count_nonzero(image != bytes_now)),
                    "initial_starts_retained": int(np.count_nonzero((np.array(old.slots) >= 0) & (np.array(state.slots) >= 0))),
                    "split": counts[SPLIT], "merge": counts[MERGE], "edit": counts[EDIT],
                    "width24": sum(tree.widths[t] == 24 for t in current)}
                trace[f"{arm}_{i}_{sweep}"] = np.asarray(state.slots, dtype=np.int16)
        out.append(snapshots)
    return out, elapsed


def average(rows, sweep):
    snap = [r[str(sweep)] for r in rows]
    overview = {key: float(np.mean([r[key] for r in snap])) for key in snap[0]}
    overview["merged_redrawn_fraction"] = sum(r["merged_redrawn"] for r in snap)/sum(r["initial_merged_bytes"] for r in snap)
    return overview


def run(out):
    prior = read(ARCHIVE/"protocol.json")
    archive = ARCHIVE/"trajectory.npz"
    assert prior["assets"][str(VOCAB)] == sha(VOCAB) and sha(archive) == read(ARCHIVE/"report.json")["trajectory_sha256"]
    assert not prior["formal_or_sealed_read"] and len(set(prior["fit"]+prior["dev"])) == 100
    reader = Reader()
    tree = tree_for(reader)
    toy_result = toy()
    with np.load(archive, allow_pickle=False) as data:
        dev = [row.tolist() for row in read_rows(data, "dev", "bpe512", "clean")]
        fit = [row.tolist() for row in read_rows(data, "fit", "bpe512", "clean")]
    assert [raw_hash(verify_rgb(reader, tree, State(tree, row))) for row in dev] == prior["dev"]
    marked = [(i, row) for i, row in enumerate(fit) if any(tree.widths[t] == 24 for t in row)]
    assert len(marked) == 1
    fit_index, fit_row = marked[0]
    assert raw_hash(verify_rgb(reader, tree, State(tree, fit_row))) == prior["fit"][fit_index]
    frozen = out/"frozen-plan.md"
    frozen.write_bytes(PLAN.read_bytes())
    save(out/"protocol.json", {"dev": prior["dev"], "fit_positive": prior["fit"][fit_index], "seed": SEED,
        "ratio": RATIO, "sweeps": SWEEPS, "archive": sha(archive), "vocab": sha(VOCAB),
        "script": sha(Path(__file__)), "frozen_plan": sha(frozen), "formal_or_sealed_read": False})
    guided_runs, actions = [], {}
    for first in (0, 2, 4, 6):
        pair = {}
        for name, full in (("local", False), ("full_bytes", True)):
            result, forward, backward = guided(reader, tree, dev[first], dev[first+1], full)
            pair[name] = result
            actions[f"guided_{first}_{name}"] = [forward, backward]
        assert pair["local"]["max_byte_window"] <= 2*max(tree.widths)-1
        guided_runs.append({"from": first, "to": first+1, "initial_n": len(dev[first]), "final_n": len(dev[first+1]), **pair})
    positive, forward, backward = width24(reader, tree, fit_row)
    actions["width24"] = [forward, backward]
    clock = perf_counter()
    source = DirectSource(tree, SIZE)
    dp_s = perf_counter()-clock
    rng = Random(SEED+1)
    clock = perf_counter()
    noise = [source.draw(rng) for _ in dev]
    draw_s = perf_counter()-clock
    measurements, timing, traces = {}, {}, {}
    for name, starts in (("local", dev), ("full_bytes", dev), ("source_local", noise), ("fit_positive", [fit_row])):
        measurements[name], timing[name] = stochastic(reader, tree, starts, name, traces)
    summary = {name: {str(k): average(rows, k) for k in SWEEPS} for name, rows in measurements.items()}
    last = summary["local"]["16"]
    gates = {"all_coverage": last["redrawn"]/SIZE >= .95,
        "previously_merged_coverage": last["merged_redrawn_fraction"] >= .90, "peak_words": last["peak_words"]/SIZE < .975}
    np.savez_compressed(out/"states.npz", **traces)
    save(out/"actions.json", actions)
    save(out/"report.json", {"toy": toy_result, "trees": len(tree.children), "guided": guided_runs,
        "fit_positive_local_witness": positive, "source_dp_s": dp_s, "source_draw_s": draw_s,
        "source_dp_payload_bits": sum(n.bit_length() for n in source.mass),
        "summary": summary, "per_image": measurements, "cpu_proposal_s": timing,
        "gates": gates, "promotion": all(gates.values()), "training_updates": 0, "formal_or_sealed_read": False})
    print("variable-length split/merge CPU gates", gates, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    args.out.mkdir(parents=True, exist_ok=False)
    run(args.out)
