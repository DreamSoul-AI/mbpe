"""Rust-backed grouping for the existing terminal reachable-length sampler."""

import ctypes
from pathlib import Path
from time import perf_counter

import numpy as np


class ReachIndex:
    def __init__(self, library, widths, sizes, target):
        widths = np.asarray(widths)
        if widths.ndim != 1 or widths.dtype.kind not in "iu" or not widths.size:
            raise ValueError("Expected positive integral word widths")
        if widths.min() < 1 or widths.max() - widths.min() > 255:
            raise ValueError("Unsupported width span")
        sizes = tuple(sizes)
        if not sizes or min(sizes) < 1 or any(type(n) is not int for n in sizes):
            raise ValueError("Expected positive token counts")
        self.minimum = int(widths.min())
        self.target = target
        extra = [target - self.minimum * n for n in sizes]
        if min(extra) < 0:
            raise ValueError("Token counts exceed the byte budget")
        shifts = (widths - self.minimum).astype(np.uint8)
        deltas = np.unique(shifts)
        if len(deltas) > 8:
            raise ValueError("Index supports up to eight distinct widths")
        self.shifts = shifts
        self.masks = np.empty((max(sizes), max(extra) + 1), dtype=np.uint8)
        sets = 1 << len(deltas)
        offsets = np.empty(sets + 1, dtype=np.uintp)
        self.ids = np.empty(len(widths) * (sets // 2), dtype=np.intp)

        dll = ctypes.CDLL(str(Path(library).resolve()))
        build = dll.build_reach_index
        p, n = ctypes.c_void_p, ctypes.c_size_t
        build.argtypes = (p, n, p, n, n, n, p, p, p)
        build.restype = None
        build(
            shifts.ctypes.data, shifts.size, deltas.ctypes.data, deltas.size,
            *self.masks.shape, self.masks.ctypes.data, offsets.ctypes.data,
            self.ids.ctypes.data,
        )
        if offsets[-1] != self.ids.size:
            raise AssertionError("Incomplete token index")
        self.allowed = tuple(self.ids[a:b] for a, b in zip(offsets, offsets[1:]))
        self.allocation_bytes = self.shifts.nbytes + self.masks.nbytes + self.ids.nbytes

    def sample(self, logits, rng):
        """Use the endpoint's finite logits and per-identity NumPy generator."""
        size, classes = logits.shape
        extra = self.target - size * self.minimum
        if classes != len(self.shifts) or size > len(self.masks) or not 0 <= extra < self.masks.shape[1]:
            raise ValueError("Logits outside the indexed shape")
        output = np.empty(size, dtype=np.int64)
        shifts, masks, candidates = self.shifts, self.masks, self.allowed
        for i, scores in enumerate(logits):
            # The suffix row indexes the surplus over the minimum expansion.
            allowed = candidates[masks[size - i - 1, extra]]
            if not len(allowed):
                remaining = self.minimum * (size - i) + extra
                raise ValueError(f"No feasible token at {i}, {remaining} bytes left")
            weights = scores[allowed].astype(np.float64)
            weights = np.exp(weights - weights.max()).cumsum()
            token = allowed[weights.searchsorted(rng.random() * weights[-1], side="right")]
            output[i] = token
            extra -= int(shifts[token])
        if extra:
            raise ValueError(f"Nonempty endpoint byte budget {extra}")
        return output

    def endpoint(self, words, decode):
        widths = self.shifts.astype(np.int64) + self.minimum

        def project(scores, free, item, timings):
            now = perf_counter()
            failure = None
            ids = free
            try:
                ids = self.sample(scores, np.random.default_rng(item["constraint_seed"]))
            except ValueError:
                failure = "byte_constraint"
            if timings is not None:
                timings["constraint_s"] += perf_counter() - now
            now = perf_counter()
            rgb = np.empty((0,), dtype=np.uint8)
            if failure is None:
                try:
                    rgb = decode(words, ids)
                except (ValueError, AssertionError):
                    failure = "pixel_decode"
            if timings is not None:
                timings["decode_s"] += perf_counter() - now
            return {"failure": failure, "free_bytes": int(widths[free].sum())}, ids, free, rgb

        return project
