"""Measure exact endpoint suffix clipping on frozen CIFAR-10 development logits."""

import argparse
from itertools import product
from json import dumps
from pathlib import Path
from sys import getsizeof
from time import perf_counter

import numpy as np
import psutil
import torch

from cifar10_fm_endpoint24 import vocab_and_lengths
from cifar10_fm_endpoint_conditional import TARGET, decode, exact_sample, prepare, suffix
from cifar10_fm_sample_shards import read, sha


ARCHIVE = Path("tmp/2026-12-07-cifar-bpe80-dense-terminal/run-r02")
CELLS = ("291203_38", "291203_40", "291204_38", "291205_38")


class BandedSuffix:
    """One data buffer and integer bounds for rows of a suffix table."""

    def __init__(self, lower, upper):
        self.lower = lower.astype(np.int32)
        self.offset = np.concatenate(([0], np.cumsum(upper - lower + 1)))
        self.values = np.full(int(self.offset[-1]), -np.inf)
        self.transitions = 0

    def row(self, i):
        return self.values[self.offset[i]:self.offset[i + 1]]

    def __getitem__(self, state):
        i, remaining = state
        row = self.row(i)
        column = np.asarray(remaining) - self.lower[i]
        valid = (column >= 0) & (column < len(row))
        return np.where(valid, row[column.clip(0, len(row) - 1)], -np.inf)

    def transferred_bounds(self, i, width):
        """Intersection in excess coordinates of the current row."""
        lo = max(self.lower[i], self.lower[i + 1] + width)
        here_hi = self.lower[i] + self.offset[i + 1] - self.offset[i]
        next_hi = self.lower[i + 1] + self.offset[i + 2] - self.offset[i + 1]
        return lo, min(here_hi, next_hi + width)

    def payload_bytes(self):
        return self.values.nbytes + self.lower.nbytes + self.offset.nbytes

    def shallow_bytes(self):
        return getsizeof(self) + getsizeof(self.__dict__) + sum(
            getsizeof(x) for x in (self.values, self.lower, self.offset)
        )


def prefix_bounds(extra_width, finite):
    if not np.any(finite, axis=1).all():
        raise ValueError("Requested length has zero mass")
    low = np.where(finite, extra_width[None, :], extra_width[-1]).min(axis=1)
    high = np.where(finite, extra_width[None, :], extra_width[0]).max(axis=1)
    return np.r_[0, low.cumsum()], np.r_[0, high.cumsum()]


def banded_suffix(grouped, extra_width, extra_target):
    """Keep only states compatible with both finite support extrema."""
    finite = np.isfinite(grouped)
    prefix_low, prefix_high = prefix_bounds(extra_width, finite)
    lo = np.maximum(prefix_low[-1] - prefix_low, extra_target - prefix_high)
    hi = np.minimum(prefix_high[-1] - prefix_high, extra_target - prefix_low)
    if np.any(lo > hi):
        raise ValueError("Requested length has zero mass")
    dp = BandedSuffix(lo, hi)
    dp.row(len(grouped))[0] = 0.
    for i in range(len(grouped) - 1, -1, -1):
        here = dp.row(i)
        following = dp.row(i + 1)
        for w, value in zip(extra_width, grouped[i], strict=True):
            if not np.isfinite(value):
                continue
            start, stop = dp.transferred_bounds(i, w)
            if start < stop:
                target = here[start - lo[i]:stop - lo[i]]
                source = following[start - w - lo[i+1]:stop - w - lo[i+1]]
                np.logaddexp(target, value + source, out=target)
                dp.transitions += stop - start
    if not np.isfinite(dp[0, extra_target]):
        raise ValueError("Requested length has zero mass")
    return dp


def support_cells(extra_width, finite, extra_target):
    """Count exactly live states; bitsets never touch floating-point log masses."""
    if extra_target < 0:
        return 0
    n = len(finite)
    support = [tuple(map(int, extra_width[active])) for active in finite]
    prefix = [1]
    mask = (1 << (extra_target + 1)) - 1
    for spans in support:
        bits = 0
        for width in spans:
            bits |= prefix[-1] << width
        prefix.append(bits & mask)
    count = 0
    tail = 1
    for i in range(n, -1, -1):
        # Reverse prefix bit order within [0, E] to represent E - used.
        complement = int(f"{prefix[i]:0{extra_target + 1}b}"[::-1], 2)
        count += (tail & complement).bit_count()
        if i:
            bits = 0
            for width in support[i - 1]:
                bits |= tail << width
            tail = bits & mask
    return count


def verify_table(small, large):
    assert len(small.lower) == len(large)
    for i, row in enumerate(large):
        packed = small.row(i)
        low = small.lower[i]
        assert np.array_equal(packed, row[low:low + len(packed)]), i


def verify_path(ids, logp, extra_word, dense, packed, target):
    normalizers = []
    target_before = target
    for i, (row, token) in enumerate(zip(logp, ids, strict=True)):
        left = target - extra_word
        large = row + np.where(left >= 0, dense[i+1, left.clip(min=0)], -np.inf)
        small = row + packed[i+1, left]
        assert np.array_equal(small, large), i
        norm = np.logaddexp.reduce(small)
        normalizers.append(small[token] - norm)
        target -= int(extra_word[token])
    assert target == 0
    joint = float(np.sum(normalizers))
    from_condition = float(logp[np.arange(len(ids)), ids].sum() - dense[0, target_before])
    np.testing.assert_allclose(joint, from_condition, atol=1e-7, rtol=0)
    return joint, abs(joint - from_condition)


def toy():
    cases = (
        (np.array([1, 3, 3]), np.array([[2., 1., 0.], [1., 0., 2.], [0., 2., 1.]])),
        (
            np.array([1, 2, 4, 6]),
            np.array([[2., 0., -np.inf, 1.], [-np.inf, 0., 2., -np.inf], [1., -np.inf, 0., 2.]]),
        ),
    )
    tested = holes = accepted = rejected = 0
    for widths, logits in cases:
        n, classes = logits.shape
        logp, grouped, lens, _ = prepare(logits, widths, n)
        finite = np.isfinite(grouped)
        extra_width = lens - lens[0]
        extra_word = widths - lens[0]
        paths = np.array(list(product(range(classes), repeat=n)), dtype=np.int64)
        paths = paths[np.isfinite(logp[np.arange(n), paths]).all(axis=1)]
        for target in range(int(n * extra_width[-1]) + 1):
            tested += 1
            legal = paths[np.sum(extra_word[paths], axis=1) == target]
            if len(legal) == 0:
                for build in (suffix, banded_suffix):
                    try:
                        build(grouped, extra_width, target)
                    except ValueError:
                        continue
                    raise AssertionError("An empty endpoint law passed")
                assert support_cells(extra_width, finite, target) == 0
                p_min, p_max = prefix_bounds(extra_width, finite)
                holes += int(p_min[-1] <= target <= p_max[-1])
                rejected += 1
                continue
            accepted += 1
            dense = suffix(grouped, extra_width, target)
            small = banded_suffix(grouped, extra_width, target)
            verify_table(small, dense)
            expected = np.logaddexp.reduce(logp[np.arange(n), legal].sum(axis=1))
            np.testing.assert_allclose(small[0, target], expected, atol=1e-14, rtol=0)
            live = {tuple((i, int(extra_word[path[i:]].sum())))
                    for path in legal for i in range(n + 1)}
            assert len(live) == support_cells(extra_width, finite, target)
            draw = exact_sample(logp, extra_word, small, target, target + 291203)
            np.testing.assert_array_equal(draw, exact_sample(logp, extra_word, dense, target, target + 291203))
            verify_path(draw, logp, extra_word, dense, small, target)
    assert holes > 0
    return {"targets_tested": tested, "nonzero_targets": accepted, "zero_mass_rejected": rejected, "interior_holes": holes}


def run(out):
    archive = read(ARCHIVE / "protocol.json")
    source = read(ARCHIVE / "report.json")
    assert source["complete"] and not archive["formal_data_read"]
    trials = []
    words, _, vocab_hash, _ = vocab_and_lengths()
    assert archive["vocabulary_sha256"] == vocab_hash
    widths = np.array(list(map(len, words)))
    controls = toy()
    for cell in CELLS:
        rows = read(ARCHIVE / f"cell-{cell}.json")
        assert len(rows) == source["cells"][cell]["valid"]
        for index, row in enumerate(rows):
            assert row["failure"] is None
            path = ARCHIVE / "paths" / f"{cell}-{index:02d}.npz"
            assert sha(path) == row["output_sha256"]
            with np.load(path, allow_pickle=False) as saved:
                logits, prior_ids, prior_rgb = (saved[name] for name in ("logits", "exact_ids", "exact_rgb"))
            n = len(prior_ids)
            logp, grouped, lens, _ = prepare(logits, widths, n)
            extra_width = lens - lens[0]
            extra_word = widths - lens[0]
            target = TARGET - n * int(lens[0])
            # Both methods use the same prepared logits; alternate timing order.
            builds = (banded_suffix, suffix) if len(trials) % 2 else (suffix, banded_suffix)
            tables, seconds = {}, {}
            for builder in builds:
                started = perf_counter()
                tables[builder] = builder(grouped, extra_width, target)
                seconds[builder] = perf_counter() - started
            dense, small = tables[suffix], tables[banded_suffix]
            verify_table(small, dense)
            finite = np.isfinite(grouped)
            support = support_cells(extra_width, finite, target)
            assert 0 < support <= small.values.size <= dense.size
            assert dense[0, target] == small[0, target]
            np.testing.assert_allclose(dense[0, target], row["log_exact_length_mass"], atol=1e-12, rtol=0)
            seed = row["constraint_seed"]
            draws, draw_seconds = {}, {}
            for builder in builds:
                started = perf_counter()
                draws[builder] = exact_sample(logp, extra_word, tables[builder], target, seed)
                draw_seconds[builder] = perf_counter() - started
            ids = draws[banded_suffix]
            np.testing.assert_array_equal(ids, draws[suffix])
            np.testing.assert_array_equal(ids, prior_ids)
            np.testing.assert_array_equal(decode(words, ids), prior_rgb)
            joint, err = verify_path(ids, logp, extra_word, dense, small, target)
            dense_updates = int((finite * np.maximum(0, target + 1 - extra_width)[None, :]).sum())
            trials.append({
                "cell": cell, "identity": row["identity"], "archive_sha256": row["output_sha256"],
                "tokens": n, "target_excess": target, "log_z": float(dense[0, target]),
                "path_conditioned_log_probability": joint, "path_formula_abs_error": err,
                "dense": {"cells": dense.size, "stored_nbytes": dense.nbytes, "shallow_bytes": getsizeof(dense),
                          "updates": dense_updates, "build_s": seconds[suffix], "draw_s": draw_seconds[suffix]},
                "band": {"cells": small.values.size, "stored_nbytes": small.payload_bytes(),
                         "shallow_bytes": small.shallow_bytes(), "updates": int(small.transitions),
                         "build_s": seconds[banded_suffix], "draw_s": draw_seconds[banded_suffix]},
                "strict_live_cells": support,
            })
    assert len(trials) == 72
    cells = {}
    for cell in CELLS + ("all",):
        rows = [r for r in trials if r["cell"] == cell or cell == "all"]
        dense_cells = sum(r["dense"]["cells"] for r in rows)
        band_cells = sum(r["band"]["cells"] for r in rows)
        dense_bytes = sum(r["dense"]["stored_nbytes"] for r in rows)
        band_bytes = sum(r["band"]["stored_nbytes"] for r in rows)
        dense_updates = sum(r["dense"]["updates"] for r in rows)
        band_updates = sum(r["band"]["updates"] for r in rows)
        strict_live = sum(r["strict_live_cells"] for r in rows)
        cells[cell] = {
            "n": len(rows), "dense_cells": dense_cells, "band_cells": band_cells, "exact_live_cells": strict_live,
            "state_only_max_fraction_savable": 1 - strict_live / dense_cells,
            "stored_bytes_fraction_saved": 1 - band_bytes / dense_bytes,
            "shallow_bytes_fraction_saved": 1 - sum(r["band"]["shallow_bytes"] for r in rows)
            / sum(r["dense"]["shallow_bytes"] for r in rows),
            "fraction_updates_saved": 1 - band_updates / dense_updates,
            "median_dense_build_s": float(np.median([r["dense"]["build_s"] for r in rows])),
            "median_band_build_s": float(np.median([r["band"]["build_s"] for r in rows])),
            "median_dense_draw_s": float(np.median([r["dense"]["draw_s"] for r in rows])),
            "median_band_draw_s": float(np.median([r["band"]["draw_s"] for r in rows])),
            "fraction_bytes_saved_min_max": [fn(1 - r["band"]["stored_nbytes"] / r["dense"]["stored_nbytes"]
                for r in rows) for fn in (min, max)],
        }
    report = {
        "source_protocol_sha256": sha(ARCHIVE / "protocol.json"), "source_report_sha256": sha(ARCHIVE / "report.json"),
        "implementation_sha256": sha(Path(__file__)), "vocabulary_sha256": vocab_hash,
        "cpu": True, "torch_threads": torch.get_num_threads(), "formal_data_loaded": False,
        "scope": "suffix construction and exact sample only; shared preparation and output readback untimed",
        "controls": controls, "identical_ids_and_rgb": len(trials), "max_path_formula_abs_error":
        max(r["path_formula_abs_error"] for r in trials), "cells": cells, "trials": trials,
    }
    (out / "report.json").write_text(
        dumps({"pid": psutil.Process().pid, **report}, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    args.out.mkdir(parents=True, exist_ok=False)
    run(args.out)
