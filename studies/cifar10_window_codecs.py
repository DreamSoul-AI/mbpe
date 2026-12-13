"""Fixed, lossless CIFAR-10 codecs on an exactly observed 192-byte window."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

import cifar10_real_byte_history as history
import cifar10_vq_tail_long_history as previous


vq, tail = previous.vq, previous.tail
BLOCK, GRID, PAD = vq.BLOCK, vq.GRID, vq.PAD
WINDOW, OLD = 192, 96
ARMS = ("raw", "diff", "vq")
SOURCE = Path("tmp/2026-11-30-cifar10-real-history")
INDEX = np.arange(OLD)


@dataclass(frozen=True)
class Codec:
    tokenizer: object
    remap: np.ndarray
    words: dict[int, bytes]
    book: np.ndarray | None = None


def fixed_codec(arm):
    source = tail.source_settings()
    if arm == "diff":
        tokenizer, remap, words, *_ = previous.codec_tables("predictor", source)
        return Codec(tokenizer, remap, words)
    tokenizer, remap, words, book, _ = previous.codec_tables("vq", source)
    return Codec(tokenizer, remap, words, book)


def geometry():
    """Recover old-segment color and left dependencies using only public coordinates."""
    _, c, y, x = (value.numpy() for value in history.layout())
    coordinates = np.empty((3, 32, 32), dtype=np.int64)
    coordinates[c, y, x] = np.arange(GRID)
    starts = np.arange(WINDOW, GRID)[:, None]-WINDOW
    observed = starts+INDEX
    green = coordinates[1, y[observed], x[observed]]-starts
    subtract_green = (c[observed]!=1)&(green>=0)&(green<OLD)
    left = coordinates[c[observed], y[observed], (x[observed]-1).clip(0)]-starts
    safe_left = left.clip(0, OLD-1)
    compatible = np.take_along_axis(subtract_green, safe_left, axis=1)==subtract_green
    use_left = (x[observed]>0)&(left>=0)&(left<INDEX)&compatible
    public = np.full((GRID, OLD), -1, dtype=np.int16)
    greens = public.copy()
    public[WINDOW:] = np.where(use_left, left, -1)
    greens[WINDOW:] = np.where(subtract_green, green, -1)
    return public, greens


def transform(old, cuts, left, green):
    links, greens = left[cuts], green[cuts]
    base = old-np.where(greens>=0, np.take_along_axis(old, greens.clip(0), axis=1), 0).astype(np.uint8)
    return base-np.where(links>=0, np.take_along_axis(base, links.clip(0), axis=1), 0).astype(np.uint8)


def restore(transformed, cuts, left, green):
    links, greens = left[cuts], green[cuts]
    base = transformed.copy()
    for position in range(OLD):
        dependency = links[:, position]
        base[:, position] += np.where(dependency>=0, base[np.arange(len(base)),dependency.clip(0)],0).astype(np.uint8)
    return base+np.where(greens>=0,np.take_along_axis(base,greens.clip(0),axis=1),0).astype(np.uint8)


def regions(offset):
    """Partition old bytes by the actual image-block boundaries."""
    for lower in range(-offset,OLD,BLOCK):
        first, stop = max(lower,0), min(lower+BLOCK,OLD)
        yield first,stop,first-lower


def nearest_partial(values, centers):
    """Choose a fixed code using exactly the observed physical coordinates."""
    centers = centers.astype(np.int32)
    baseline = np.square(centers, dtype=np.int32).sum(1,dtype=np.int32)
    result = []
    for start in range(0,len(values),4096):
        part = values[start:start+4096].astype(np.int32)
        result.append(np.argmin(baseline[None,:]-2*(part@centers.T),axis=1))
    return np.concatenate(result)


def vq_streams(older, cuts, codec):
    streams = [None]*len(cuts)
    for offset in np.unique(cuts%BLOCK):
        indices = np.flatnonzero(cuts%BLOCK==offset)
        packages = []
        for first,stop,origin in regions(int(offset)):
            current = older[indices,first:stop]
            centers = codec.book[:,origin:origin+stop-first]
            selected = nearest_partial(current, centers)
            residuals = current-centers[selected]
            words = vq.bpe_encode(codec.tokenizer,codec.remap,residuals)
            decoded = expand_all(words,codec.words,stop-first)
            if not np.array_equal(decoded+centers[selected], current):
                raise ValueError("VQ residual stream lost an observed byte")
            packages.append([np.concatenate(([vq.CODE_FIRST+int(k)], ids)).astype(np.uint16)
                             for k, ids in zip(selected,words,strict=True)])
        for index,parts in zip(indices,zip(*packages,strict=True),strict=True):
            streams[index] = np.concatenate(parts)
    return streams


def expand_all(streams, words, width):
    values = b"".join(b"".join(words[int(token)] for token in ids) for ids in streams)
    if len(values)!=len(streams)*width:
        raise ValueError("Expanded token widths differ from the registered observation")
    return np.frombuffer(values,dtype=np.uint8).reshape(-1,width)


def windows(images, rows, cuts):
    if (cuts<WINDOW).any() or (cuts>=GRID).any() or rows.shape!=cuts.shape:
        raise ValueError("Each experiment target needs a full observed 192-byte window")
    return images[rows[:,None],cuts[:,None]-WINDOW+np.arange(WINDOW)]


def encode(values, cuts, arm, codec=None, dependencies=None):
    if values.shape!=(len(cuts),WINDOW) or values.dtype!=np.uint8:
        raise ValueError("The encoder accepts only the registered original-byte window")
    if arm=="raw":
        return values.astype(np.uint16)
    older, recent = values[:,:OLD], values[:,OLD:]
    if arm=="diff":
        left,green = dependencies
        transformed = transform(older,cuts,left,green)
        streams = vq.bpe_encode(codec.tokenizer,codec.remap,transformed)
        expanded = expand_all(streams,codec.words,OLD)
        if not np.array_equal(restore(expanded,cuts,left,green),older):
            raise ValueError("Color/left difference failed exact observed-window reconstruction")
    else:
        streams = vq_streams(older,cuts,codec)
    return [np.concatenate((old, raw)).astype(np.uint16) for old,raw in zip(streams,recent,strict=True)]


def verify_streams(streams, values, cuts, arm, codec=None):
    for ids, row, cut in zip(streams,values,cuts,strict=True):
        if not np.array_equal(ids[-OLD:],row[-OLD:]) or (ids[:-OLD]<256).any() and arm!="raw":
            raise ValueError("Encoded input changed the common tail or used an old raw-byte bypass")
        if arm!="vq":
            continue
        older = ids[:-OLD]
        indices = np.flatnonzero((older>=vq.CODE_FIRST)&(older<vq.RESIDUAL_FIRST))
        expected = list(regions(int(cut%BLOCK)))
        if len(indices)!=len(expected) or indices[0]!=0:
            raise ValueError("Wrong number or order of VQ code packets")
        for (first,stop,origin),a,b in zip(expected,indices,np.r_[indices[1:],len(older)],strict=True):
            residual = b"".join(codec.words[int(token)] for token in older[a+1:b])
            base = codec.book[int(older[a])-vq.CODE_FIRST,origin:origin+stop-first]
            if len(residual)!=stop-first or not np.array_equal(np.frombuffer(residual,np.uint8)+base,row[first:stop]):
                raise ValueError("Invalid complete or clipped VQ packet")


def pack(streams):
    lengths = np.array([len(row) for row in streams],dtype=np.int64)
    ids = np.full((len(lengths),int(lengths.max())),PAD,dtype=np.uint16)
    for i,row in enumerate(streams):
        ids[i,:len(row)] = row
    return ids,lengths


def position_account(ids, lengths, branch):
    width = lengths.reshape(-1,history.BATCH).max(1)
    pad = int(width.sum()*history.BATCH)
    active = int(lengths.sum())
    code = int(((ids>=vq.CODE_FIRST)&(ids<vq.RESIDUAL_FIRST)).sum()) if branch=="vq" else 0
    literal = int((ids<256).sum())
    residual = active-literal-code
    return {"samples":len(lengths),"batch_size":history.BATCH,"updates_or_batches":len(width),
            "active":active,"actual_padded":pad,"padding":pad-active,"raw_literals":literal,
            "vq_codes":code,"encoded_value_tokens":residual,
            "nominal_192_bf16_bytes":pad*384,"bos":0,"metadata_positions":0,
            "width_min":int(width.min()),"width_max":int(width.max())}
