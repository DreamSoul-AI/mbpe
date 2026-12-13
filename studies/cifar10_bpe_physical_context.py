"""Compare arithmetic code lengths at an identical one-byte decoded history."""

import argparse
from pathlib import Path
from time import perf_counter
import zlib

import numpy as np
import psutil

from cifar10_bpe_conditional_code import (
    ALPHA, ARCHIVE, ARMS, BOOTSTRAP_SEED, BYTE_WORDS, FRAME, FULL, MODEL, PLAN, QUARTER, RECORD, REUSE,
    SIZE, VOCAB, bootstrap, coded, dictionary, frame_decode, frame_encode, raw_hash, read, read_dictionary,
    read_rows, save, sha, summaries, table, toy_load,
)


PRIOR_RUN = Path("tmp/2026-12-07-cifar-conditional-code/run")
BOS, ROWS, CAPACITY = 256, 257, 1280


class PhysicalCDF:
    def __init__(self, array, symbol_history, vocab):
        self.array, self.history, self.vocab = array, symbol_history, vocab

    def __getitem__(self, previous_symbol):
        return self.array[self.history[previous_symbol], :self.vocab+1]


class PhysicalModel:
    def __init__(self, counts, words):
        self.counts, self.vocab = counts, len(words)
        if (counts.shape != (ROWS,CAPACITY) or not 256 <= self.vocab <= CAPACITY or not counts.any()
                or np.any(counts < 0) or counts[:,self.vocab:].any()):
            raise ValueError("Invalid physical context counts")
        self.marginal = counts.sum(0)
        self.history = np.zeros(CAPACITY+1,dtype=np.uint16)
        self.history[:self.vocab] = [word[-1] for word in words]
        self.history[self.vocab] = BOS
        used = counts[:, :self.vocab]
        scale = int(self.marginal.sum())+self.vocab
        weights = used*scale + ALPHA*(self.marginal[:self.vocab]+1)
        self.rows = np.zeros((ROWS,CAPACITY+1),dtype=np.int64)
        np.cumsum(weights,axis=1,out=self.rows[:,1:self.vocab+1])
        assert self.rows[:,self.vocab].max() < QUARTER and np.all(weights > 0)
        self.cdf = PhysicalCDF(self.rows,self.history,self.vocab)

    @classmethod
    def fit(cls, tokens, words):
        counts = np.zeros((ROWS,CAPACITY),dtype=np.int64)
        tail = np.asarray([word[-1] for word in words],dtype=np.int64)
        for row in tokens:
            np.add.at(counts,(np.r_[BOS,tail[row[:-1]]],row),1)
        return cls(counts,words)

    def contexts(self, tokens):
        return self.history[np.r_[self.vocab,tokens[:-1]]]

    def packet(self):
        h,s = np.nonzero(self.counts)
        entries = np.empty(len(h),dtype=RECORD)
        entries["h"],entries["s"],entries["n"] = h,s,self.counts[h,s]
        return zlib.compress(MODEL.pack(b"MBPH",self.vocab,ALPHA,len(h))+entries.tobytes(),9)

    @classmethod
    def load(cls, packet, words):
        raw = zlib.decompress(packet)
        magic,vocab,alpha,count = MODEL.unpack_from(raw)
        if magic != b"MBPH" or vocab != len(words) or alpha != ALPHA or len(raw)!=MODEL.size+count*RECORD.itemsize:
            raise ValueError("Invalid physical history model packet")
        records = np.frombuffer(raw,dtype=RECORD,offset=MODEL.size)
        h,s = (records[key].astype(np.int64) for key in ("h","s"))
        if np.any(h >= ROWS) or np.any(s >= vocab) or np.any(np.diff(h*CAPACITY+s)<=0) or not records["n"].all():
            raise ValueError("Invalid physical history entries")
        counts = np.zeros((ROWS,CAPACITY),dtype=np.int64)
        counts[h,s] = records["n"]
        return cls(counts,words)

    def score(self, tokens, context):
        rows = self.rows
        total = rows[context,self.vocab]
        mass = rows[context,tokens+1]-rows[context,tokens]
        bits = np.log2(total/mass)
        bands = np.digitize(self.marginal[tokens],[1,10,100])
        return {"tokens":len(tokens),"nll_bits":float(bits.sum()),
                "band_tokens":np.bincount(bands,minlength=4).tolist(),
                "band_nll_bits":np.bincount(bands,weights=bits,minlength=4).tolist()}


def verify_positions(model, tokens, words, pixels):
    widths = np.asarray([len(word) for word in words])
    boundaries = np.cumsum(widths[tokens])
    assert boundaries[-1] == len(pixels)
    contexts = model.contexts(tokens)
    previous_resolved_byte = np.frombuffer(pixels,dtype=np.uint8)[boundaries[:-1]-1]
    np.testing.assert_array_equal(contexts,np.r_[BOS,previous_resolved_byte.astype(np.int64)])
    return contexts


def evaluate(base, loaded, fit, dev):
    base.mkdir()
    words = BYTE_WORDS if loaded is None else loaded[1]
    fit_tokens,dev_tokens = coded(loaded,fit),coded(loaded,dev)
    model = PhysicalModel.fit(fit_tokens,words)
    for pixels,ids in zip(fit,fit_tokens,strict=True):
        verify_positions(model,ids,words,pixels)
    (base/"dictionary.bin").write_bytes(dictionary([] if loaded is None else loaded[3],words))
    (base/"model.bin").write_bytes(model.packet())
    path = base/"stream.ac"
    row_reports = []
    with path.open("wb") as output:
        for pixels,tokens in zip(dev,dev_tokens,strict=True):
            context = verify_positions(model,tokens,words,pixels)
            packet,bits = frame_encode(tokens,model,pixels)
            output.write(packet)
            row_reports.append(model.score(tokens,context) | {"arith_bits_before_byte_pad":bits,
                "payload_bytes":len(packet)-FRAME.size,"frame_bytes":len(packet)})
    restored_words,_ = read_dictionary((base/"dictionary.bin").read_bytes())
    assert restored_words == words
    restored = PhysicalModel.load((base/"model.bin").read_bytes(),restored_words)
    np.testing.assert_array_equal(restored.counts,model.counts)
    stream = path.read_bytes()
    decoded = frame_decode(stream,restored,restored_words,SIZE)
    for expected,tokens,(pixels,received) in zip(dev,dev_tokens,decoded,strict=True):
        assert pixels == expected and received == tokens.tolist()
        verify_positions(restored,np.asarray(received),restored_words,pixels)
    return {"rows":row_reports,"vocab":len(words),"fit_symbols":sum(map(len,fit_tokens)),
            "words_mean":float(np.mean(list(map(len,dev_tokens)))),"stream_bytes":len(stream),
            "nonzero_counts":int(np.count_nonzero(model.counts)),"seen_histories":int(np.count_nonzero(model.counts.sum(1))),
            "dictionary_bytes":(base/"dictionary.bin").stat().st_size,"model_bytes":(base/"model.bin").stat().st_size,
            "count_table_bytes":model.counts.nbytes,"cdf_table_bytes":model.rows.nbytes,
            "dev_prefixes_checked":sum(map(len,dev_tokens)),"fit_prefixes_checked":sum(map(len,fit_tokens))}


def fixture(base):
    base.mkdir()
    toy = toy_load([(65,66)])
    words = toy[1]
    pixels = [b"ABCD",b"ABXE"]
    rows = coded(toy,pixels)
    model = PhysicalModel.fit(rows,words)
    np.testing.assert_array_equal(model.cdf[66],model.cdf[256])
    assert model.history[model.vocab] == BOS
    # The same decoded prefix AB has two tokenizations and two prospective next symbols.
    plans = (rows[0],np.array([65,66,67,68]),rows[1],np.array([65,66,88,69]))
    encoded = bytearray()
    for index,tokens in enumerate(plans):
        data = pixels[index//2]
        context = verify_positions(model,tokens,words,data)
        assert context[1 if index%2==0 else 2]==66
        packet,_ = frame_encode(tokens,model,data)
        encoded.extend(packet)
    (base/"stream.ac").write_bytes(encoded)
    (base/"dictionary.bin").write_bytes(dictionary(toy[3],words))
    (base/"model.bin").write_bytes(model.packet())
    resolved,_ = read_dictionary((base/"dictionary.bin").read_bytes())
    restored = PhysicalModel.load((base/"model.bin").read_bytes(),resolved)
    for index,(tokens,(data,received)) in enumerate(zip(plans,frame_decode(encoded,restored,resolved,4),strict=True)):
        assert tokens.tolist()==received and pixels[index//2]==data
    assert not model.counts[255].any()
    np.testing.assert_array_equal(np.diff(model.rows[255,:model.vocab+1]),ALPHA*(model.marginal[:model.vocab]+1))
    return {"frames":len(plans),"physical_prefix":"4142","context_after_prefix":66,
            "same_context_cdf_for_two_tokenizations":True,"same_context_for_two_future_values":True,
            "unseen_context_exact_marginal_backoff":True,"canonical_and_noncanonical_frames_exact":True}


def run(out):
    prior = read(PRIOR_RUN/"protocol.json")
    report = read(PRIOR_RUN/"report.json")
    archive = ARCHIVE/"trajectory.npz"
    assert not prior["formal_or_sealed_read"] and len(set(prior["fit"]+prior["dev"])) == 100
    assert prior["assets"] == {"archive":sha(archive),"prefix":sha(VOCAB),"full":sha(FULL)}
    assert prior["alpha"] == ALPHA and prior["bootstrap_seed"] == BOOTSTRAP_SEED
    with np.load(archive,allow_pickle=False) as data:
        inputs = {role:[np.asarray(v,dtype=np.uint8).tobytes() for v in read_rows(data,role,"raw","clean")]
                  for role in ("fit","dev")}
    for role,rows in inputs.items():
        assert [raw_hash(np.frombuffer(p,dtype=np.uint8)) for p in rows] == prior[role]
    half,full = table(VOCAB),table(FULL)
    assert half[1] == full[1][:768] and half[3] == full[3][:512]
    start = perf_counter()
    frozen = out/"frozen-plan.md"
    frozen.write_bytes(PLAN.read_bytes())
    save(out/"protocol.json",{"fit":prior["fit"],"dev":prior["dev"],"assets":prior["assets"],
        "source":sha(Path(__file__)),"prior_report":sha(PRIOR_RUN/"report.json"),"prior_protocol":sha(PRIOR_RUN/"protocol.json"),
        "raw_bytes":SIZE,"context_raw_bytes":1,"allocated_count_shape":[ROWS,CAPACITY],"allocated_cdf_shape":[ROWS,CAPACITY+1],
        "alpha":ALPHA,"bootstrap_seed":BOOTSTRAP_SEED,"reuse":REUSE,"frame_header_bytes":FRAME.size,
        "frozen_plan":sha(frozen),"formal_or_sealed_read":False})
    arms = {name:evaluate(out/name,loaded,inputs["fit"],inputs["dev"])
            for name,loaded in zip(ARMS,(None,half,full),strict=True)}
    for name,item in arms.items():
        assert sha(out/name/"dictionary.bin") == sha(PRIOR_RUN/name/"dictionary.bin")
        assert [r["tokens"] for r in item["rows"]] == [r["tokens"] for r in report["arms"][name]["rows"]]
    assert sha(out/"raw/stream.ac") == sha(PRIOR_RUN/"raw/stream.ac")
    assert arms["raw"]["rows"] == report["arms"]["raw"]["rows"]
    synthetic = fixture(out/"prefix-control")
    summary = summaries(arms)
    paired = {}
    for name,item in arms.items():
        new,old = item["rows"],report["arms"][name]["rows"]
        nll = np.array([(x["nll_bits"]-y["nll_bits"])/SIZE for x,y in zip(new,old,strict=True)])
        actual = np.array([(x["frame_bytes"]-y["frame_bytes"])*8/SIZE for x,y in zip(new,old,strict=True)])
        paired[name] = {"new_minus_previous_conditional_bpb":float(nll.mean()),"conditional_interval":bootstrap(nll),
                        "new_minus_previous_actual_frame_bpb":float(actual.mean()),"frame_interval":bootstrap(actual)}
    save(out/"report.json",{"arms":arms,"summary":summary,"relative_to_previous_context":paired,"synthetic":synthetic,
        "raw_previous_frames_bit_identical":True,"run_s":perf_counter()-start,"generator_updates":0,"formal_or_sealed_read":False})
    print("one physical byte bpb",{name:r["frame_bpb"] for name,r in summary.items()},flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",required=True,type=Path)
    args = cli.parse_args()
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    args.out.mkdir(parents=True,exist_ok=False)
    run(args.out)
