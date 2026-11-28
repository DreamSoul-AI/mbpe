"""Shared left-to-right BPE replacement and non-overlapping counts."""

from itertools import chain

import numpy as np


def merge(ids, pair, symbol):
    output = []
    left, right = pair
    index = 0
    while index < len(ids):
        if ids[index] == left and index + 1 < len(ids) and ids[index + 1] == right:
            output.append(symbol)
            index += 2
        else:
            output.append(ids[index])
            index += 1
    return output


def pair_counts(sequences, vocabulary):
    width = vocabulary + 1
    flat = np.fromiter(chain.from_iterable(chain(ids, (vocabulary,)) for ids in sequences),
                       dtype=np.int32)
    counts = np.bincount(flat[:-1] * width + flat[1:], minlength=width**2).reshape(width, width)
    starts = np.flatnonzero(np.r_[True, flat[1:] != flat[:-1], True])
    symbols = flat[starts[:-1]]
    overlaps = np.bincount(symbols, weights=(np.diff(starts) - 1) // 2, minlength=width)
    diagonal = np.arange(vocabulary)
    counts[diagonal, diagonal] -= overlaps[:vocabulary].astype(np.int64)
    return np.ascontiguousarray(counts[:vocabulary, :vocabulary])
