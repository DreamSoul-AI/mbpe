"""Measure matched first-order probability and actual arithmetic-coded RGB8 bytes."""

import argparse
from bisect import bisect_right
from math import floor
from pathlib import Path
from struct import Struct
from time import perf_counter
import zlib

import numpy as np
import psutil
from tokenizers import Tokenizer, models

from cifar10_bpe_fit_exposure import table
from cifar10_fm_input_only import ARCHIVE, PLAN, SIZE, VOCAB, raw_hash, read, read_rows, save, sha
from rust_bpe_bytes import decode_rows, pack_text


FULL = Path("tmp/2026-12-02-cifar-bpe-fit80/verified/fit80-bpe.json")
BYTE_WORDS = [bytes([i]) for i in range(256)]
ALPHA, BOOTSTRAP_SEED = 32, 291207995
REUSE = (1, 20, 80, 1000)
ARMS = ("raw", "bpe512", "bpe80")
HALF, QUARTER, TOP = 1 << 63, 1 << 62, (1 << 64) - 1
FRAME = Struct("<II")
DICTIONARY = Struct("<4sH")
PAIR = Struct("<HH")
MODEL = Struct("<4sHHI")
RECORD = np.dtype([("h", "<u2"), ("s", "<u2"), ("n", "<u4")])


class BitWriter:
    def __init__(self):
        self.payload = bytearray()
        self.partial = self.count = 0

    def put(self, bit):
        self.partial = (self.partial << 1) | bit
        self.count += 1
        if self.count % 8 == 0:
            self.payload.append(self.partial)
            self.partial = 0

    def finish(self):
        last = self.count % 8
        if last:
            self.payload.append(self.partial << (8-last))
        return bytes(self.payload), self.count


class BitReader:
    def __init__(self, payload):
        self.payload = payload
        self.position = 0

    def get(self):
        index, offset = divmod(self.position, 8)
        self.position += 1
        return (self.payload[index] >> (7-offset)) & 1 if index < len(self.payload) else 0


class FirstOrder:
    def __init__(self, counts):
        self.counts = counts
        self.vocab = vocab = counts.shape[1]
        if counts.shape != (vocab+1,vocab) or not counts.any() or (counts < 0).any():
            raise ValueError("Invalid fitted count table")
        self.marginal = counts.sum(0)
        scale = int(self.marginal.sum())+vocab
        weights = counts*scale + ALPHA*(self.marginal+1)
        self.cdf = np.pad(np.cumsum(weights,axis=1),((0,0),(1,0)))
        assert self.cdf[:,-1].max() < QUARTER and (np.diff(self.cdf,axis=1) > 0).all()

    @classmethod
    def fit(cls, rows, vocab):
        counts = np.zeros((vocab+1,vocab),dtype=np.int64)
        for tokens in rows:
            np.add.at(counts,(np.r_[vocab,tokens[:-1]],tokens),1)
        return cls(counts)

    def packet(self):
        h,s = np.nonzero(self.counts)
        records = np.empty(len(h),dtype=RECORD)
        records["h"],records["s"],records["n"] = h,s,self.counts[h,s]
        return zlib.compress(MODEL.pack(b"MBPC",self.vocab,ALPHA,len(h))+records.tobytes(),9)

    @classmethod
    def load(cls, packet):
        blob = zlib.decompress(packet)
        sign,vocab,alpha,number = MODEL.unpack_from(blob)
        if sign != b"MBPC" or alpha != ALPHA or len(blob) != MODEL.size+number*RECORD.itemsize:
            raise ValueError("Bad model framing")
        entries = np.frombuffer(blob,dtype=RECORD,offset=MODEL.size)
        h,s = (entries[key].astype(np.int64) for key in ("h","s"))
        if np.any(h > vocab) or np.any(s >= vocab) or (np.diff(h*vocab+s)<=0).any() or not entries["n"].all():
            raise ValueError("Bad conditional count entries")
        counts = np.zeros((vocab+1,vocab),dtype=np.int64)
        counts[h,s] = entries["n"]
        return cls(counts)

    def score(self, tokens):
        context = np.r_[self.vocab,tokens[:-1]]
        cdf = self.cdf
        mass = cdf[context,tokens+1]-cdf[context,tokens]
        bits = np.log2(cdf[context,-1]/mass)
        bands = np.digitize(self.marginal[tokens],[1,10,100])
        return {"nll_bits":float(bits.sum()),"tokens":len(tokens),
                "band_tokens":np.bincount(bands,minlength=4).tolist(),
                "band_nll_bits":np.bincount(bands,weights=bits,minlength=4).tolist()}


def arithmetic_encode(tokens, model):
    writer = BitWriter()
    low, high, pending, context = 0, TOP, 0, model.vocab

    def emit(bit):
        nonlocal pending
        writer.put(bit)
        for _ in range(pending):
            writer.put(1-bit)
        pending = 0

    for symbol in map(int,tokens):
        row = model.cdf[context]
        width, total = high-low+1, int(row[-1])
        high = low+width*int(row[symbol+1])//total-1
        low += width*int(row[symbol])//total
        while True:
            if high < HALF:
                emit(0)
            elif low >= HALF:
                emit(1)
                low,high = low-HALF,high-HALF
            elif low >= QUARTER and high < 3*QUARTER:
                pending += 1
                low,high = low-QUARTER,high-QUARTER
            else:
                break
            low,high = 2*low,2*high+1
        context = symbol
    pending += 1
    emit(int(low >= QUARTER))
    return writer.finish()


def arithmetic_decode(payload, model, words, expected_width):
    reader = BitReader(payload)
    low, high, code, context = 0, TOP, 0, model.vocab
    for _ in range(64):
        code = 2*code+reader.get()
    result, pixels = [], bytearray()
    while len(pixels) < expected_width:
        row = model.cdf[context]
        width, total = high-low+1, int(row[-1])
        value = ((code-low+1)*total-1)//width
        symbol = bisect_right(row,value)-1
        if not 0 <= symbol < model.vocab:
            raise ValueError("Arithmetic position outside probability table")
        high = low+width*int(row[symbol+1])//total-1
        low += width*int(row[symbol])//total
        while True:
            if high < HALF:
                pass
            elif low >= HALF:
                low,high,code = low-HALF,high-HALF,code-HALF
            elif low >= QUARTER and high < 3*QUARTER:
                low,high,code = low-QUARTER,high-QUARTER,code-QUARTER
            else:
                break
            low,high,code = 2*low,2*high+1,2*code+reader.get()
        result.append(symbol)
        pixels.extend(words[symbol])
        context = symbol
    if len(pixels) != expected_width:
        raise ValueError("Arithmetic symbol crosses the final raw byte")
    return bytes(pixels), result


def frame_encode(tokens, model, pixels):
    payload, bits = arithmetic_encode(tokens,model)
    return FRAME.pack(len(payload),zlib.crc32(pixels))+payload,bits


def frame_decode(stream, model, words, width):
    offset = 0
    while offset < len(stream):
        if len(stream)-offset < FRAME.size:
            raise ValueError("Missing record header")
        length,crc = FRAME.unpack_from(stream,offset)
        begin = offset+FRAME.size
        offset = begin+length
        if not length or offset > len(stream):
            raise ValueError("Missing arithmetic payload")
        pixels,tokens = arithmetic_decode(stream[begin:offset],model,words,width)
        if zlib.crc32(pixels) != crc:
            raise ValueError("RGB8 checksum mismatch")
        yield pixels,tokens


def dictionary(merges, words):
    if not merges:
        return b""
    lookup = {word:i for i,word in enumerate(words)}
    raw = bytearray(DICTIONARY.pack(b"MBPD",len(merges)))
    for rank,(a,b) in enumerate(merges,256):
        left,right = (lookup[bytes(ord(c)-256 for c in part)] for part in (a,b))
        assert max(left,right)<rank and words[rank] == words[left]+words[right]
        raw.extend(PAIR.pack(left,right))
    return zlib.compress(raw,9)


def read_dictionary(payload):
    if not payload:
        return BYTE_WORDS.copy(),[]
    blob = zlib.decompress(payload)
    magic,n = DICTIONARY.unpack_from(blob)
    if magic != b"MBPD" or len(blob) != DICTIONARY.size+n*PAIR.size:
        raise ValueError("Bad merge dictionary")
    words,pairs = BYTE_WORDS.copy(),list(PAIR.iter_unpack(blob[DICTIONARY.size:]))
    for a,b in pairs:
        if max(a,b) >= len(words) or words[a]+words[b] in words:
            raise ValueError("Merge references a missing parent or creates a duplicate")
        words.append(words[a]+words[b])
    return words,pairs


def coded(loaded, pixels):
    if loaded is None:
        return [np.frombuffer(row,dtype=np.uint8).astype(np.int64) for row in pixels]
    native,words,order,_ = loaded
    text = pack_text(np.vstack([np.frombuffer(row,dtype=np.uint8) for row in pixels]),256)
    reverse = np.argsort(order)
    result = [reverse[x.ids] for x in native.encode_batch(text,add_special_tokens=False)]
    decoded = decode_rows(native,[order[row] for row in result],len(pixels[0]),256)
    assert all(row.tobytes() == blob for row,blob in zip(decoded,pixels,strict=True))
    assert len(words) == native.get_vocab_size()
    return result


def coverage_side(base, rows, results, words, pairs, pixels):
    for index,row in enumerate(rows):
        merged = np.flatnonzero(row >= 256)
        if len(merged):
            at = int(merged[0])
            a,b = pairs[row[at]-256]
            changed = np.r_[row[:at],[a,b],row[at+1:]]
            assert changed.tolist() != row.tolist()
            model = FirstOrder.load((base/"model.bin").read_bytes())
            frame,_ = frame_encode(changed,model,pixels[index])
            (base/"noncanonical-frame.bin").write_bytes(frame)
            out,tokens = next(frame_decode(frame,model,words,len(pixels[index])))
            assert out == pixels[index] and tokens == changed.tolist()
            return {"image_index":index,"canonical_word_count":len(row),"noncanonical_word_count":len(changed),
                    "canonical_frame_bytes":results[index]["frame_bytes"],"noncanonical_frame_bytes":len(frame),
                    "same_rgb8":True,"distinct_tokenizations":True}
    return None


def experiment(base, loaded, fit, dev):
    base.mkdir()
    width = len(dev[0])
    words = BYTE_WORDS if loaded is None else loaded[1]
    fit_rows,dev_rows = coded(loaded,fit),coded(loaded,dev)
    model = FirstOrder.fit(fit_rows,len(words))
    (base/"model.bin").write_bytes(model.packet())
    (base/"dictionary.bin").write_bytes(dictionary([] if loaded is None else loaded[3],words))
    path = base/"stream.ac"
    results = []
    with path.open("wb") as handle:
        for pixels,tokens in zip(dev,dev_rows,strict=True):
            record,nbits = frame_encode(tokens,model,pixels)
            handle.write(record)
            results.append(model.score(tokens) | {"arith_bits_before_byte_pad":nbits,
                           "payload_bytes":len(record)-FRAME.size,"frame_bytes":len(record)})
    resolved,pairs = read_dictionary((base/"dictionary.bin").read_bytes())
    recovered_model = FirstOrder.load((base/"model.bin").read_bytes())
    assert resolved==words and np.array_equal(recovered_model.cdf,model.cdf)
    stream = path.read_bytes()
    for original,ids,out in zip(dev,dev_rows,frame_decode(stream,recovered_model,resolved,width),strict=True):
        restored,got_ids = out
        assert restored == original and got_ids == ids.tolist()
    for bad in (stream[:-1],stream[:4]+bytes([stream[4]^1])+stream[5:]):
        try:
            list(frame_decode(bad,recovered_model,resolved,width))
        except ValueError:
            pass
        else:
            raise AssertionError("Damaged stream was accepted")
    extra = coverage_side(base,dev_rows,results,resolved,pairs,dev)
    return {"fit_symbols":sum(map(len,fit_rows)),"nonzero_counts":int(np.count_nonzero(model.counts)),
            "vocab":len(words),"words_mean":float(np.mean(list(map(len,dev_rows)))),"rows":results,
            "stream_bytes":len(stream),"dictionary_bytes":(base/"dictionary.bin").stat().st_size,
            "dictionary_unpacked_bytes":DICTIONARY.size+len(pairs)*PAIR.size if pairs else 0,
            "model_bytes":(base/"model.bin").stat().st_size,"noncanonical":extra}


def toy_load(pairs):
    vocab = {chr(256+i):i for i in range(256)}
    merges,words = [],BYTE_WORDS.copy()
    for a,b in pairs:
        left,right = chr(256+a),chr(256+b)
        vocab[left+right] = len(words)
        words.append(bytes([a,b]))
        merges.append((left,right))
    return Tokenizer(models.BPE(vocab,merges)),words,np.arange(len(words)),merges


def controls(base):
    base.mkdir()
    values = (11,29,37,51)
    pool = [bytes([200,x])*512 for x in values]
    raw = experiment(base/"raw",None,pool*8,pool)
    positive = experiment(base/"positive",toy_load([(200,x) for x in values]),pool*8,pool)
    negative = experiment(base/"negative",toy_load([(240,241)]),pool*8,pool)
    assert positive["stream_bytes"] < raw["stream_bytes"]
    assert negative["words_mean"] == raw["words_mean"]
    assert negative["stream_bytes"]+negative["dictionary_bytes"] > raw["stream_bytes"]
    return {"raw":raw,"positive":positive,"negative":negative}


def bootstrap(diff):
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    sample = rng.integers(len(diff),size=(3999,len(diff)))
    return np.quantile(diff[sample].mean(1),[.025,.975]).tolist()


def summaries(arms):
    out = {}
    raw = arms["raw"]
    score = lambda a,k: np.array([row[k] for row in a["rows"]])
    base_score,base_frames = score(raw,"nll_bits")/SIZE,score(raw,"frame_bytes")*8/SIZE
    for name,a in arms.items():
        nll,frame = score(a,"nll_bits")/SIZE,score(a,"frame_bytes")*8/SIZE
        gain = (base_frames.mean()-frame.mean())*SIZE/8
        extra = a["dictionary_bytes"] + a["model_bytes"] - raw["model_bytes"]
        differences = {"conditional_bpb":float(nll.mean()),"frame_bpb":float(frame.mean()),
            "payload_bpb":float(score(a,"payload_bytes").mean()*8/SIZE),
            "mean_bits_per_symbol":float(nll.sum()*SIZE/score(a,"tokens").sum()),
            "arith_bit_overhead_per_image":float((score(a,"arith_bits_before_byte_pad")-nll*SIZE).mean()),
            "byte_pad_bits_per_image":float((score(a,"payload_bytes")*8-score(a,"arith_bits_before_byte_pad")).mean()),
            "conditional_delta_interval":bootstrap(nll-base_score),"frame_delta_interval":bootstrap(frame-base_frames),
            "lower_frame_count":int(np.count_nonzero(frame < base_frames)),"nll_bpb_by_frequency":(score(a,"band_nll_bits").mean(0)/SIZE).tolist(),
            "tokens_by_frequency":score(a,"band_tokens").sum(0).tolist(),
            "conditional_delta_bpb":float((nll-base_score).mean()),"frame_delta_bpb":float((frame-base_frames).mean()),
            "break_even_dictionary_only_if_framed_gain_positive":max(1,floor(a["dictionary_bytes"]/gain)+1) if gain>0 else None,
            "break_even_all_shared_bytes_if_framed_gain_positive":max(1,floor(extra/gain)+1) if gain>0 else None}
        differences["reuse"] = {str(n):{"framed_plus_dictionary_bpb":float(frame.mean()+a["dictionary_bytes"]*8/(SIZE*n)),
            "framed_plus_dictionary_and_model_bpb":float(frame.mean()+(a["dictionary_bytes"]+a["model_bytes"])*8/(SIZE*n))}
            for n in REUSE}
        differences["passes_low_order_gate"] = (differences["conditional_delta_interval"][1]<0
            and differences["frame_delta_interval"][1]<0 and differences["reuse"]["20"]["framed_plus_dictionary_bpb"]<base_frames.mean())
        out[name] = differences
    return out


def run(out):
    prior = read(ARCHIVE/"protocol.json")
    chain = ARCHIVE/"trajectory.npz"
    full_report = read(FULL.parent/"report.json")
    assert full_report["fit_identity"] == prior["fit"] and full_report["fit80_sha256"] == sha(FULL)
    assert prior["assets"][str(VOCAB)] == sha(VOCAB) and sha(chain) == read(ARCHIVE/"report.json")["trajectory_sha256"]
    assert not prior["formal_or_sealed_read"] and len(set(prior["fit"]+prior["dev"])) == 100
    with np.load(chain,allow_pickle=False) as stored:
        roles = {k:[np.asarray(row,dtype=np.uint8).tobytes() for row in read_rows(stored,k,"raw","clean")]
                 for k in ("fit","dev")}
    for role,rows in roles.items():
        assert [raw_hash(np.frombuffer(p,dtype=np.uint8)) for p in rows] == prior[role]
    half,full = table(VOCAB),table(FULL)
    assert len(half[1]) == 768 and len(full[1]) == 1280 and half[1] == full[1][:768] and half[3] == full[3][:512]
    start = perf_counter()
    frozen = out/"frozen-plan.md"
    frozen.write_bytes(PLAN.read_bytes())
    save(out/"protocol.json",{"fit":prior["fit"],"dev":prior["dev"],"assets":{"archive":sha(chain),"prefix":sha(VOCAB),"full":sha(FULL)},
        "alpha":ALPHA,"bootstrap_seed":BOOTSTRAP_SEED,"reuse":REUSE,"raw_bytes":SIZE,"frame_header_bytes":FRAME.size,
        "source":sha(Path(__file__)),"frozen_plan":sha(frozen),"formal_or_sealed_read":False})
    results = {name:experiment(out/name,loaded,roles["fit"],roles["dev"]) for name,loaded in zip(ARMS,(None,half,full),strict=True)}
    synthesis = controls(out/"controls")
    summary = summaries(results)
    save(out/"report.json",{"arms":results,"synthetic":synthesis,"summary":summary,"real_run_s":perf_counter()-start,
        "formal_or_sealed_read":False,"generator_updates":0})
    print("conditional bpb",{name:r["conditional_bpb"] for name,r in summary.items()},flush=True)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",required=True,type=Path)
    arg = cli.parse_args()
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    arg.out.mkdir(parents=True,exist_ok=False)
    run(arg.out)
