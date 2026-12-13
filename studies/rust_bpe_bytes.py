"""Batch the native Tokenizers boundary for fixed BMP byte alphabets."""

import numpy as np
from tokenizers import decoders


def pack_text(rows, base_count):
    values = np.asarray(rows)
    if values.ndim!=2 or values.dtype.kind not in "ui":
        raise ValueError("BPE input must be a two-dimensional integer array")
    if values.min(initial=0)<0 or values.max(initial=0)>=base_count:
        raise ValueError("BPE input is outside the fixed alphabet")
    shifted = values.astype("<u2")
    shifted += 256
    return [row.tobytes().decode("utf-16-le") for row in shifted]


def prepare_ids(rows, vocab_size):
    prepared = []
    for row in rows:
        if isinstance(row,list) and row and all(type(token) is int for token in row):
            if min(row)<0 or max(row)>=vocab_size:
                raise ValueError("Invalid BPE token IDs")
            prepared.append(row)
            continue
        ids = np.asarray(row)
        if ids.ndim!=1 or ids.dtype.kind not in "ui" or ids.min(initial=0)<0 or ids.max(initial=0)>=vocab_size:
            raise ValueError("Invalid BPE token IDs")
        prepared.append(ids.tolist())
    return prepared


def native_text(tokenizer, rows):
    if tokenizer.decoder is None:
        tokenizer.decoder = decoders.Fuse()
    if not isinstance(tokenizer.decoder,decoders.Fuse):
        raise ValueError("Fixed alphabet decoding requires the Fuse decoder")
    return tokenizer.decode_batch(rows,skip_special_tokens=False)


def unpack_text(rows, width, base_count):
    if any(len(row)!=width for row in rows):
        raise ValueError("BPE expanded to an unexpected number of base values")
    raw = "".join(rows).encode("utf-16-le")
    units = np.frombuffer(raw,dtype="<u2")
    if units.size!=len(rows)*width or units.min(initial=256)<256 or units.max(initial=256)>=256+base_count:
        raise ValueError("BPE expanded outside the fixed alphabet")
    return (units-256).astype(np.uint8).reshape(len(rows),width)


def decode_rows(tokenizer, rows, width, base_count):
    return unpack_text(native_text(tokenizer,prepare_ids(rows,tokenizer.get_vocab_size())),width,base_count)
