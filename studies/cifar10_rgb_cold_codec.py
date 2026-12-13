"""Exact RGB extension of the fixed integer encoder and readout."""

from ctypes import CDLL, c_int, c_void_p
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

import cifar10_window_codec_study as original
import mnist_window_cold_codec as mono


RUN = Path("tmp/2026-11-30-cifar10-rgb-cold")
PRIOR = Path("tmp/2026-11-30-cifar10-window-codec")
LIBRARY = "cifar10_rgb_cold_kernel.dll"
OLD, WINDOW, TAPS = mono.OLD,mono.WINDOW,mono.TAPS
GRID = original.GRID
history,codecs,routing = original.history,original.codecs,original.routing


def public_routes():
    left,green = codecs.geometry()
    taps = history.ByteHistory().taps.numpy()
    relative = taps - (np.arange(GRID)[:,None]-WINDOW)
    relative[(relative<0)|(relative>=WINDOW)] = -1
    joint = np.concatenate((left[WINDOW:],green[WINDOW:],relative[WINDOW:]),axis=1).astype(np.int16)
    patterns,assignment = np.unique(joint,axis=0,return_inverse=True)
    upper = WINDOW+len(patterns)
    if upper>mono.PIXELS or np.any(patterns[:,OLD:2*OLD]>=OLD):
        raise ValueError("The RGB public templates exceed the shared kernel's fixed address space")
    style = np.full(GRID,-1,dtype=np.int16)
    style[WINDOW:] = assignment.ravel()+WINDOW
    tables = np.full((upper,2*OLD+TAPS),-1,dtype=np.int16)
    tables[WINDOW:] = patterns
    left,green,relative = (np.ascontiguousarray(t) for t in np.split(tables,(OLD,2*OLD),axis=1))
    selected = np.full((upper,OLD),-1,dtype=np.int16)
    ranges = np.zeros((upper,TAPS+1),dtype=np.int32)
    slots = []
    for key in range(WINDOW,upper):
        chains = []
        for point, prior in enumerate(left[key]):
            if prior>=point:
                raise ValueError("The public left predictor is not earlier than its residual")
            chains.append([point] if prior<0 else [point,*chains[prior]])
        terms = []
        for point in relative[key]:
            terms.append(
                chains[point]+(chains[green[key,point]] if green[key,point]>=0 else [])
                if 0<=point<OLD else []
            )
        offsets = sorted({position for term in terms for position in term})
        selected[key,:len(offsets)] = offsets
        mapping = {offset:i for i,offset in enumerate(offsets)}
        ranges[key,0] = len(slots)
        for tap,term in enumerate(terms,1):
            slots.extend(mapping[point] for point in term)
            ranges[key,tap] = len(slots)
    return style,green,left,selected,relative,ranges,np.asarray(slots,dtype=np.uint8)


def arrays(seen,cuts):
    seen = np.ascontiguousarray(seen)
    cuts = np.ascontiguousarray(cuts,dtype=np.int64)
    n = len(cuts)
    if n==0 or cuts.shape!=(n,) or seen.shape!=(n,WINDOW) or seen.dtype!=np.uint8:
        raise ValueError("Expected full observed RGB windows and their cutpoints")
    return seen,cuts


def pointer(array):
    return None if array is None else array.ctypes.data


@dataclass(frozen=True)
class RGBKernel:
    library: CDLL
    rules: tuple
    routes: tuple

    @classmethod
    def create(cls, library, dictionary):
        dll = CDLL(str(Path(library).resolve(strict=True)))
        dll.mbpe_rgb_cold_block.argtypes = [c_int]+[c_void_p]*17
        dll.mbpe_rgb_cold_block.restype = c_int
        dll.mbpe_rgb_center.argtypes = [c_int]+[c_void_p]*5
        dll.mbpe_rgb_center.restype = c_int
        return cls(dll,mono.rule_inputs(dictionary),public_routes())

    @property
    def shared_bytes(self):
        ranges = self.routes[5]
        return {"vocabulary_tables":sum(x.nbytes for x in self.rules),
                "public_geometry_tables":sum(x.nbytes for x in self.routes),
                "templates":len(ranges)-WINDOW}

    def block(self,seen,cuts,*,emit_taps=True):
        seen,cuts = arrays(seen,cuts)
        n = len(cuts)
        ids = np.empty((n,WINDOW),dtype=np.uint16)
        lengths = np.empty(n,dtype=np.int64)
        taps = np.empty((n,TAPS),dtype=np.uint16) if emit_taps else None
        style,green,left,*reads = self.routes
        args = (seen,cuts,style,green,left,*self.rules,*reads,ids,lengths,taps)
        error = self.library.mbpe_rgb_cold_block(n,*(pointer(x) for x in args))
        if error:
            raise ValueError(f"RGB kernel rejected block row {error-1}")
        return ids[:,:int(lengths.max())],lengths,taps

    def center(self,seen,cuts):
        seen,cuts = arrays(seen,cuts)
        centered = np.empty_like(seen)
        style,green,*_ = self.routes
        error = self.library.mbpe_rgb_center(len(cuts),*(pointer(x) for x in (seen,cuts,style,green,centered)))
        if error:
            raise ValueError(f"RGB prepass rejected block row {error-1}")
        return centered


class RGBReadout(routing.TokenReadout):
    """Use the original RGB prediction head with block-local exact input reads."""

    def __init__(self,dictionary,seed):
        torch.manual_seed(seed)
        super().__init__("raw",None,None)
        self.arm = "diff"
        del self.word_values
        for token, word in dictionary.words.items():
            self.width[token] = len(word)
            self.representative[token] = (sum(word)+len(word)//2)//len(word)
        self.block_taps = None

    def tap_values(self,ids,cuts,window=WINDOW):
        if (window!=WINDOW or self.block_taps is None
                or self.block_taps.shape!=(len(ids),TAPS) or self.block_taps.dtype!=torch.int64):
            raise ValueError("The RGB kernel requires exact reads aligned to the fixed full batch")
        return self.block_taps
