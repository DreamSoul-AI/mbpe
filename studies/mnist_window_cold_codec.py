"""CPU-only single-pass integer codec for the frozen MNIST experiment."""

from dataclasses import dataclass
from ctypes import CDLL, c_int, c_void_p
import json
from pathlib import Path

import numpy as np
import torch

import mnist_window_cpu_cost as bench


RUN = Path("tmp/2026-11-30-mnist-cold-path")
LIBRARY = "mnist_window_cold_kernel.dll"
OLD, WINDOW, TAPS, PIXELS = 96, 192, 23, 784
SYMBOLS, RULES, NO_RANK = 1280, 1024, 65535


def rule_inputs(dictionary):
    settings = json.loads(dictionary.tokenizer.to_str())
    model = settings["model"]
    if (any(settings[key] for key in ("normalizer", "pre_tokenizer", "post_processor", "added_tokens"))
            or model["type"] != "BPE" or any(model[key] for key in (
                "dropout", "unk_token", "continuing_subword_prefix", "end_of_word_suffix",
                "fuse_unk", "byte_fallback", "ignore_merges",
            ))):
        raise ValueError("Native path requires the frozen unadorned byte BPE model")
    vocab = model["vocab"]
    single = [chr(256+i) for i in range(256)]
    merged = sorted(set(vocab)-set(single), key=vocab.__getitem__)
    alphabet = single + merged
    if len(alphabet) != SYMBOLS or len(model["merges"]) != RULES:
        raise ValueError("Native symbol cardinality changed")
    index = {value:i for i,value in enumerate(alphabet)}
    ranks = np.full((SYMBOLS,SYMBOLS),NO_RANK,dtype=np.uint16)
    products = np.empty(RULES,dtype=np.uint16)
    for rank, (left,right) in enumerate(model["merges"]):
        pair = index[left],index[right]
        if ranks[pair] != NO_RANK:
            raise ValueError("A pair appears twice in the source ranks")
        ranks[pair] = rank
        products[rank] = index[left+right]
    token_ids = np.asarray([dictionary.remap[vocab[value]] for value in alphabet], dtype=np.uint16)
    widths = np.asarray([len(value) for value in alphabet],dtype=np.uint8)
    words = np.zeros((SYMBOLS,OLD),dtype=np.uint8)
    for i, token in enumerate(token_ids):
        content = dictionary.words[int(token)]
        if not 1 <= len(content) <= OLD or len(content) != len(alphabet[i]):
            raise ValueError("A selected token has an invalid old-byte expansion")
        words[i,:len(content)] = np.frombuffer(content,dtype=np.uint8)
    return ranks,products,token_ids,widths,words


def public_routes():
    layout = bench.base.tiled(bench.study.TILE)
    taps = layout[4]
    left, green = layout[-1]
    if taps.shape != (PIXELS,TAPS) or np.any(green[:PIXELS] >= 0):
        raise ValueError("The native readout expects fixed grayscale geometry")
    left = np.ascontiguousarray(left[:PIXELS])
    relative = taps - (np.arange(PIXELS)[:,None] - WINDOW)
    relative = np.where((relative>=0)&(relative<WINDOW),relative,-1).astype(np.int16)
    relative[:WINDOW] = -1
    selected = np.full((PIXELS,OLD),-1,dtype=np.int16)
    ranges = np.zeros((PIXELS,TAPS+1),dtype=np.int32)
    slots = []
    for cut in range(WINDOW,PIXELS):
        chains = []
        for point in relative[cut]:
            chain = []
            while 0 <= point < OLD:
                chain.append(int(point))
                previous = left[cut,point]
                if previous >= point:
                    raise ValueError("The public predictor depends on an unobserved coordinate")
                point = previous
            chains.append(chain)
        offsets = sorted({point for chain in chains for point in chain})
        selected[cut,:len(offsets)] = offsets
        local = {point:i for i,point in enumerate(offsets)}
        ranges[cut,0] = len(slots)
        for i, chain in enumerate(chains,1):
            slots.extend(local[point] for point in chain)
            ranges[cut,i] = len(slots)
    return left,selected,relative,ranges,np.asarray(slots,dtype=np.uint8)


@dataclass(frozen=True)
class Kernel:
    """The only retained inputs are the shared token tables and public coordinates."""

    library: CDLL
    rules: tuple
    routes: tuple

    @classmethod
    def create(cls, library, dictionary):
        dll = CDLL(str(Path(library).resolve(strict=True)))
        dll.mbpe_cold_block.argtypes = [c_int] + [c_void_p] * 15
        dll.mbpe_cold_block.restype = c_int
        return cls(dll,rule_inputs(dictionary),public_routes())

    @property
    def shared_bytes(self):
        return {
            "vocabulary_tables":sum(array.nbytes for array in self.rules),
            "public_geometry_tables":sum(array.nbytes for array in self.routes),
        }

    def block(self, seen, cuts, *, emit_taps=True):
        cuts = np.ascontiguousarray(cuts,dtype=np.int64)
        seen = np.ascontiguousarray(seen)
        n = len(cuts)
        if n == 0 or cuts.shape != (n,) or seen.shape != (n,WINDOW) or seen.dtype != np.uint8:
            raise ValueError("The native input must contain complete already observed windows")
        ids = np.empty((n,WINDOW),dtype=np.uint16)
        lengths = np.empty(n,dtype=np.int64)
        taps = np.empty((n,TAPS),dtype=np.uint16) if emit_taps else None
        left, *route_tables = self.routes
        args = (seen,cuts,left,*self.rules,*route_tables,ids,lengths,taps)
        row = self.library.mbpe_cold_block(n,*(a.ctypes.data if a is not None else None for a in args))
        if row:
            raise ValueError(f"Native prefix or word-span validation failed at block row {row-1}")
        return ids[:,:int(lengths.max())],lengths,taps


class ColdReadout(bench.base.GrayReadout):
    """Retain exactly the same model operations after the integer taps are supplied."""

    def __init__(self, dictionary):
        super().__init__("raw",bench.study.TILE,None,bench.SEED)
        self.arm = "diff"
        del self.word_values
        for token, word in dictionary.words.items():
            self.width[token] = len(word)
            self.representative[token] = (sum(word)+len(word)//2)//len(word)
        self.block_taps = None

    def tap_values(self, ids, cuts, window=WINDOW):
        if window != WINDOW or self.hide_cross_above or self.block_taps is None:
            raise ValueError("The native path supports only the fixed full observed window")
        if self.block_taps.shape != (len(ids),TAPS) or self.block_taps.dtype != torch.int64:
            raise ValueError("Missing actual per-batch integer read values")
        return self.block_taps
