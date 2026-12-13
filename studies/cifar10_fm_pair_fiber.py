"""Corrupt adjacent BPE word pairs at fixed expanded length and word count."""

import argparse
from collections import Counter
from fractions import Fraction
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np
import psutil

from cifar10_fm_input_only import ARCHIVE, PLAN, SIZE, VOCAB, Reader, raw_hash, read, read_rows, save, sha
from rust_bpe_bytes import decode_rows


SWEEPS = (0, 1, 4, 16)
EDGE_SEED, SOURCE_SEED, PAIR_SEED = 291207831, 292207831, 293207831
ARMS = ("clean_pair", "noise_pair", "same_width", "iid_pair")


class PairBook:
    def __init__(self, widths):
        self.widths = widths
        sums = np.add.outer(widths, widths)
        self.pairs = [np.flatnonzero(sums == total) for total in range(int(sums.max())+1)]
        self.counts = np.asarray(list(map(len, self.pairs)))
        self.offsets = np.cumsum(self.counts)-self.counts
        self.ordered = np.concatenate(self.pairs)
        widths_present = np.unique(widths)
        self.ids_by_width = [np.flatnonzero(widths == width) for width in range(int(widths.max())+1)]
        self.width_counts = np.asarray(list(map(len, self.ids_by_width)))
        self.width_offsets = np.cumsum(self.width_counts)-self.width_counts
        self.ids = np.concatenate(self.ids_by_width)
        assert sum(self.counts) == len(widths)**2 and len(widths_present) > 1

    def draw_pairs(self, totals, rng):
        counts = self.counts[totals]
        if np.any(counts == 0):
            raise ValueError("Empty pair support")
        flat = self.ordered[self.offsets[totals]+rng.integers(counts)]
        return np.column_stack(np.divmod(flat, len(self.widths)))

    def step(self, state, rows, edges, rng, arm):
        indices = edges[:, None] + [0, 1]
        before = self.widths[state[rows[:, None], indices]]
        if arm == "iid_pair":
            replacement = rng.integers(len(self.widths), size=indices.shape)
        elif arm == "same_width":
            replacement = self.ids[self.width_offsets[before]+rng.integers(self.width_counts[before])]
        else:
            replacement = self.draw_pairs(before.sum(1), rng)
        after = self.widths[replacement]
        if arm != "iid_pair":
            np.testing.assert_array_equal(before.sum(1), after.sum(1))
        state[rows[:, None], indices] = replacement
        return before, after


def toy():
    answer = {}
    for widths, total in ((np.array([1, 1, 2, 3]), 5), (np.array([1, 1, 2, 4]), 6)):
        book = PairBook(widths)
        states = [x for x in product(range(len(widths)), repeat=3) if sum(widths[list(x)]) == total]
        rows = {}
        for state in states:
            matrix_row = Counter()
            for index in (0, 1):
                width = int(sum(widths[list(state[index:index+2])]))
                pairs = book.pairs[width]
                for flat in pairs:
                    tokens = tuple(divmod(int(flat), len(widths)))
                    target = state[:index]+tokens+state[index+2:]
                    matrix_row[target] += Fraction(1, 2*len(pairs))
            assert sum(matrix_row.values()) == 1 and matrix_row[state] > 0
            rows[state] = matrix_row
        remaining, components = set(states), []
        while remaining:
            found = {min(remaining)}
            frontier = set(found)
            while frontier:
                frontier = set().union(*(rows[x] for x in frontier))-found
                found.update(frontier)
            remaining.difference_update(found)
            components.append(len(found))
        assert all(rows[y][x] == value for x in states for y, value in rows[x].items())
        try:
            book.draw_pairs(np.array([1]), np.random.default_rng(0))
        except ValueError:
            pass
        else:
            raise AssertionError("Impossible pair accepted")
        answer[str(total)] = {"states": len(states), "components": sorted(components),
                              "uniform_detailed_balance": True, "self_loop_each_state": True}
    assert answer["5"]["components"] == [answer["5"]["states"]]
    assert answer["6"]["components"] == [1, 12]
    return answer


class UniformFiber:
    def __init__(self, book, allowed_n):
        self.book = book
        self.bins = np.unique(book.widths)
        self.mark = int(self.bins[-1])
        max_n, max_deficit = max(allowed_n), SIZE-min(allowed_n)
        shape = (max_n+1, max_deficit+1)
        self.mass = np.full(shape, -np.inf)
        self.mark_mass = np.full(shape, -np.inf)
        self.mass[0, 0] = 0.
        for width in self.bins:
            assert book.width_counts[width] > 0
        self.log_count = np.log(book.width_counts[self.bins])
        for n in range(1, max_n+1):
            for width, weight in zip(self.bins, self.log_count, strict=True):
                d = width-1
                self.mass[n, d:] = np.logaddexp(self.mass[n, d:], self.mass[n-1, :max_deficit+1-d]+weight)
                prior = self.mass if width == self.mark else self.mark_mass
                self.mark_mass[n, d:] = np.logaddexp(self.mark_mass[n, d:], prior[n-1, :max_deficit+1-d]+weight)

    def log_mark_probability(self, n):
        d = SIZE-n
        log_mark = self.mark_mass[n, d]
        return float(log_mark-self.mass[n, d]) if np.isfinite(log_mark) else None

    def sample(self, counts, rng):
        counts = np.asarray(counts)
        deficit = SIZE-counts.copy()
        if (np.any(counts < 1) or np.any(counts >= self.mass.shape[0]) or np.any(deficit < 0)
                or np.any(deficit >= self.mass.shape[1]) or not np.isfinite(self.mass[counts, deficit]).all()):
            raise ValueError("No supported fixed-width token state")
        state = np.zeros((len(counts), int(counts.max())), dtype=np.int64)
        for pos in range(state.shape[1]):
            rows = np.flatnonzero(pos < counts)
            remaining = deficit[rows, None]-(self.bins-1)
            prior = self.mass[(counts[rows]-pos-1)[:, None], remaining.clip(min=0)]
            logits = np.where(remaining >= 0, prior+self.log_count, -np.inf)
            draw = rng.random(len(rows))[:, None]
            weights = np.exp(logits-logits.max(1, keepdims=True))
            cdf = weights.cumsum(1)
            selected = np.count_nonzero(cdf <= draw*cdf[:, -1:], axis=1)
            widths = self.bins[selected]
            state[rows, pos] = self.book.ids[self.book.width_offsets[widths]+rng.integers(self.book.width_counts[widths])]
            deficit[rows] -= widths-1
        assert np.all(deficit == 0)
        return state


def decode_and_measure(state, start, counts, book, reader, arm):
    metrics = []
    for row, old, n in zip(state, start, counts, strict=True):
        row, old = row[:n], old[:n]
        decoded = np.frombuffer(b"".join(reader.words[i] for i in row), dtype=np.uint8)
        widths, before = book.widths[row], book.widths[old]
        np.testing.assert_array_equal(decode_rows(reader.native, [reader.remap[row]], len(decoded), 256)[0], decoded)
        offsets = np.r_[0, np.cumsum(widths)[:-1]]
        old_offsets = np.r_[0, np.cumsum(before)[:-1]]
        valid = len(decoded) == SIZE
        if arm != "iid_pair":
            assert valid
        canonical = False
        if valid:
            recoded, _ = reader.parse(decoded[None])
            canonical = np.array_equal(recoded[0][0], row)
        singleton = book.width_counts[widths] == 1
        metrics.append({"length": int(n), "bytes": len(decoded), "canonical": canonical,
            "same_token": float(np.mean(row == old)), "same_width": float(np.mean(widths == before)),
            "mean_absolute_start_shift": float(np.mean(np.abs(offsets-old_offsets))),
            "marked_words": int(np.count_nonzero(widths == book.widths.max())),
            "singleton_words": int(np.count_nonzero(singleton)), "singleton_bytes": int(widths[singleton].sum()),
            "width_histogram": np.bincount(widths, minlength=len(book.width_counts)).tolist()})
    return metrics


def outside_window(before, after, row, edge, n, reader):
    initial, changed = [[reader.words[i] for i in v[row, :n]] for v in (before, after)]
    start = len(b"".join(initial[:edge]))
    end = start+len(initial[edge])+len(initial[edge+1])
    x, y = b"".join(initial), b"".join(changed)
    np.testing.assert_array_equal(decode_rows(reader.native, [reader.remap[after[row, :n]]], SIZE, 256)[0],
                                  np.frombuffer(y, dtype=np.uint8))
    assert len(x) == len(y) == SIZE and x[:start] == y[:start] and x[end:] == y[end:]
    return [start, end, int(edge)]


def trajectory(arm, start, counts, book, reader, artifact):
    state = start.copy()
    edges = np.random.default_rng(EDGE_SEED)
    rng = np.random.default_rng(PAIR_SEED)
    out, windows = {}, []
    n_edges = counts-1
    changed_order = reallocated = proposals = 0
    step_s = 0.
    for sweep in range(max(SWEEPS)+1):
        if sweep:
            started = perf_counter()
            for tick in range(n_edges.max()):
                rows = np.flatnonzero(tick < n_edges)
                edge = edges.integers(n_edges[rows])
                prior = state.copy() if tick == 0 and arm == "clean_pair" else None
                before, after = book.step(state, rows, edge, rng, arm)
                if prior is not None:
                    windows.extend([sweep, int(i), *outside_window(prior, state, i, j, counts[i], reader)]
                                   for i, j in zip(rows, edge, strict=True))
                changed_order += int(np.count_nonzero(np.any(before != after, axis=1)))
                reallocated += int(np.count_nonzero(np.any(np.sort(before, axis=1) != np.sort(after, axis=1), axis=1)))
                proposals += len(rows)
            step_s += perf_counter()-started
        if sweep in SWEEPS:
            metrics = decode_and_measure(state, start, counts, book, reader, arm)
            artifact[f"{arm}_{sweep}"] = state.astype(np.uint16)
            out[str(sweep)] = {"images": metrics, "proposals": proposals, "width_order_changed": changed_order,
                               "width_multiset_changed": reallocated, "update_and_checks_s": step_s}
    return {"snapshots": out, "sampled_outside_byte_windows": windows}


def sector_witness(count, book, reader):
    deficit = SIZE-count
    excess = int(book.widths.max())-1
    plain = np.repeat([book.ids_by_width[2][0], book.ids_by_width[1][0]], [deficit, count-deficit])
    marked = np.repeat([book.ids_by_width[excess+1][0], book.ids_by_width[2][0], book.ids_by_width[1][0]],
                       [1, deficit-excess, count-1-(deficit-excess)])
    both = np.stack([plain, marked])
    evidence = decode_and_measure(both, both, np.array([count, count]), book, reader, "witness")
    marked_pair_sums = {}
    for total, flat in enumerate(book.pairs):
        if len(flat):
            widths = book.widths[np.column_stack(np.divmod(flat, len(book.widths)))]
            numbers = np.unique((widths == excess+1).sum(1))
            assert len(numbers) == 1, (total, numbers)
            marked_pair_sums[str(total)] = int(numbers[0])
    assert [e["marked_words"] for e in evidence] == [0, 1]
    return both, {"width": excess+1, "count": count, "expanded": SIZE, "sectors": evidence,
                  "marked_count_by_pair_sum": marked_pair_sums}


def run(out):
    archive = ARCHIVE/"trajectory.npz"
    previous = read(ARCHIVE/"protocol.json")
    assert sha(archive) == read(ARCHIVE/"report.json")["trajectory_sha256"]
    assert previous["assets"][str(VOCAB)] == sha(VOCAB) and not previous["formal_or_sealed_read"]
    reader = Reader()
    book = PairBook(reader.widths)
    toy_result = toy()
    with np.load(archive, allow_pickle=False) as data:
        fit = read_rows(data, "fit", "bpe512", "clean")
        dev = read_rows(data, "dev", "bpe512", "clean")
        pixels = np.asarray(read_rows(data, "dev", "raw", "clean"), dtype=np.uint8)
    assert len(set(previous["fit"]+previous["dev"])) == 100
    assert list(map(raw_hash, pixels)) == previous["dev"]
    recoded, _ = reader.parse(pixels)
    assert all(np.array_equal(row[0], target) for row, target in zip(recoded, dev, strict=True))
    fit_n, dev_n = np.asarray(list(map(len, fit))), np.asarray(list(map(len, dev)))
    pool = np.r_[fit_n, dev_n, 2800]
    counts = np.unique(pool)
    started = perf_counter()
    fiber = UniformFiber(book, counts)
    build_s = perf_counter()-started
    rng = np.random.default_rng(SOURCE_SEED)
    generated_n = rng.choice(fit_n, size=4)
    started = perf_counter()
    source, matching_noise = fiber.sample(generated_n, rng), fiber.sample(dev_n, rng)
    source_s = perf_counter()-started
    independent = decode_and_measure(source, source, generated_n, book, reader, "source")
    frozen = out/"frozen-plan.md"
    frozen.write_bytes(PLAN.read_bytes())
    save(out/"protocol.json", {"fit": previous["fit"], "dev": previous["dev"], "dev_n": dev_n.tolist(),
        "fit_n": fit_n.tolist(), "source_n": generated_n.tolist(), "seeds": [EDGE_SEED, SOURCE_SEED, PAIR_SEED],
        "sweeps": SWEEPS, "archive": sha(archive), "vocab": sha(VOCAB), "script": sha(Path(__file__)),
        "frozen_plan": sha(frozen), "formal_or_sealed_read": False})
    clean = np.zeros_like(matching_noise)
    for row, clean_ids in zip(clean, dev, strict=True):
        row[:len(clean_ids)] = clean_ids
    witness, sectors = sector_witness(2800, book, reader)
    artifact = {"witness": witness.astype(np.uint16), "fit_source": source.astype(np.uint16),
                "dev_clean": clean.astype(np.uint16)}
    runs = {}
    for arm in ARMS:
        runs[arm] = trajectory(arm, matching_noise if arm == "noise_pair" else clean, dev_n, book, reader, artifact)
    sectors["log_prior_mass_any_by_n"] = {str(n): fiber.log_mark_probability(n) for n in counts}
    sectors["fit_marked"] = [int(np.count_nonzero(book.widths[x] == fiber.mark)) for x in fit]
    sectors["dev_marked"] = [int(np.count_nonzero(book.widths[x] == fiber.mark)) for x in dev]
    final = [runs[a]["snapshots"][str(max(SWEEPS))]["images"] for a in ("clean_pair", "noise_pair")]
    hist = [[np.asarray(x["width_histogram"])/x["length"] for x in run] for run in final]
    tv = np.abs(np.subtract(*hist)).sum(axis=1)/2
    np.savez_compressed(out/"states.npz", **artifact)
    save(out/"report.json", {"toy": toy_result, "sectors": sectors, "width_counts": book.width_counts.tolist(),
        "runs": runs, "fit_independent_source": independent, "template_tv_at_last_sweep": tv.tolist(),
        "mean_template_tv_at_last_sweep": float(tv.mean()), "source_log_dp_s": build_s,
        "source_24_direct_samples_s": source_s, "source_dp_bytes": fiber.mass.nbytes+fiber.mark_mass.nbytes,
        "proof_disconnected": True, "promotion": False, "training_updates": 0, "formal_or_sealed_read": False})
    print("two-word kernel disconnected; 16-sweep template TV", tv.mean(), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    args.out.mkdir(parents=True, exist_ok=False)
    run(args.out)
