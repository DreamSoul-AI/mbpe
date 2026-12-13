"""Write and independently reload matched zero-order arithmetic mosaic frames."""

from argparse import ArgumentParser
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from struct import Struct
import zlib

import numpy as np
import psutil
from tokenizers import Tokenizer, models

import cifar10_bpe_conditional_code as ac
import cifar10_mosaic_codecs as mosaic
from cifar10_fm_cost_ledger import read, sha
from rust_bpe_bytes import decode_rows, pack_text


ROOT = Path("tmp/2026-12-08-cifar-mosaic-entropy")
PREVIOUS = mosaic.ROOT/"run-r01"
TOTAL = 65536
ARMS = ("raw","bpe")
HEADER = Struct("<4sHHBBI32s")
SIDE = Struct("<4sBII")
RECORD = Struct("<III")


class StaticModel:
    """The prior range coder's context input maps to a single CDF row."""

    def __init__(self, freq):
        self.freq = np.asarray(freq, dtype="<u2")
        self.vocab = len(freq)
        if self.vocab not in (256,1280) or (self.freq==0).any() or int(self.freq.sum()) != TOTAL:
            raise ValueError("Bad frequency table")
        self.row = np.r_[np.int64(0), np.cumsum(self.freq,dtype=np.int64)]
        self.cdf = np.broadcast_to(self.row, (self.vocab+1,len(self.row)))

    @classmethod
    def fit(cls, raw_counts):
        weights = raw_counts.astype(np.int64)+1
        floor, rem = np.divmod(weights*(TOTAL-len(weights)),weights.sum())
        order = np.lexsort((np.arange(len(weights)), -rem))
        freq = floor+1
        freq[order[:TOTAL-int(freq.sum())]] += 1
        return cls(freq)


def side_packet(arm, model, word_dictionary):
    freq = zlib.compress(model.freq.tobytes(), 9)
    return SIDE.pack(b"MES1", ARMS.index(arm),len(freq),len(word_dictionary)) + freq + word_dictionary


def open_side(side, arm):
    if len(side) < SIDE.size:
        raise ValueError("Missing side packet header")
    magic, kind, f, d = SIDE.unpack_from(side)
    if magic != b"MES1" or kind != ARMS.index(arm) or len(side) != SIDE.size + f + d or bool(d)!=(arm=="bpe"):
        raise ValueError("Side framing or arm mismatch")
    decoded = zlib.decompress(side[SIDE.size:SIDE.size+f])
    if len(decoded) != (512 if arm == "raw" else 2560):
        raise ValueError("Bad frequency side size")
    model = StaticModel(np.frombuffer(decoded,dtype="<u2"))
    words,pairs = ac.read_dictionary(side[SIDE.size+f:])
    if len(words) != model.vocab:
        raise ValueError("Dictionary and frequency alphabets differ")
    tokenizer = None
    if pairs:
        names = ["".join(chr(c+256) for c in w) for w in words]
        tokenizer = Tokenizer(models.BPE({word:i for i,word in enumerate(names)},
                                         [(names[a],names[b]) for a,b in pairs]))
    return model,words,tokenizer,{"side_header_bytes": SIDE.size,
                                "frequency_bytes": f, "dictionary_bytes": d}


def rust_ids(loaded, raw, reverse):
    tokenizer = loaded[0]
    text, = pack_text(raw[None], 256)
    encoding = tokenizer.encode(text,add_special_tokens=False)
    return np.fromiter((reverse[i] for i in encoding.ids),dtype=np.uint16)


def lock_models(out):
    path = mosaic.FIT80/"fit80-bpe.json"
    fit,_,identities = mosaic.prior.vae.roles.image_roles(load_diagnostic=False)
    receipt = read(mosaic.FIT80/"report.json")
    assert receipt["fit_identity"] == identities["fit"] == read(mosaic.FROZEN)["roles"]["fit"]
    assert receipt["fit80_sha256"] == sha(path) and fit.shape == (80,3072)
    loaded = mosaic.bpe.table(path)
    reverse = np.empty(len(loaded[2]),dtype=np.uint16)
    reverse[loaded[2]] = np.arange(len(reverse),dtype=np.uint16)
    rows = [rust_ids(loaded,row,reverse) for row in fit]
    flat = np.concatenate(rows)
    with np.load(mosaic.FIT80/"streams.npz",allow_pickle=False) as archive:
        np.testing.assert_array_equal(flat,archive["fit80_ids"])
    models_by_arm = {"raw": StaticModel.fit(np.bincount(fit.ravel(),minlength=256)),
                     "bpe": StaticModel.fit(np.bincount(flat,minlength=1280))}
    side_hashes = {}
    for arm,model in models_by_arm.items():
        word_dictionary = ac.dictionary(loaded[3],loaded[1]) if arm=="bpe" else b""
        side_file = out/f"{arm}.side"
        side_file.write_bytes(side_packet(arm,model,word_dictionary))
        decoded,words,_,_ = open_side(side_file.read_bytes(),arm)
        np.testing.assert_array_equal(decoded.freq,model.freq)
        assert words == (loaded[1] if arm=="bpe" else ac.BYTE_WORDS)
        side_hashes[arm] = {"fit_symbols": int(len(flat) if arm=="bpe" else fit.size),
                            "packet_sha256": sha(side_file), "packet_bytes": side_file.stat().st_size}
    return loaded,reverse,models_by_arm,identities["fit"],side_hashes


def legacy_ids(file_path, image_side, mode, expected_sha):
    assert sha(file_path) == expected_sha
    with file_path.open("rb") as file:
        assert mosaic.HEADER.unpack(file.read(mosaic.HEADER.size)) == (
            b"MBP1",image_side,image_side,mosaic.MODES.index(mode),mosaic.BITS)
        n = (image_side//32)**2 if mode=="tile-reset" else 1
        for _ in range(n):
            count, = mosaic.COUNT.unpack(file.read(mosaic.COUNT.size))
            yield mosaic.unpack(file.read((count*mosaic.BITS+7)//8),count)
        assert file.read(1) == b""


def header(side, image_side, mode, arm, embedded):
    return HEADER.pack(b"MEA1",image_side,image_side,mosaic.MODES.index(mode),ARMS.index(arm),
                       len(side) if embedded else 0,sha256(side).digest())


def encode_pair(path, standalone, image, mode, arm, loaded, reverse, model, side, previous):
    if arm == "bpe":
        base = PREVIOUS/"objects"/f"{len(image)}-{mode}.mbp"
        reference = legacy_ids(base,len(image),mode,previous["stream_sha256"])
    else:
        reference = [None]*((len(image)//32)**2 if mode=="tile-reset" else 1)
    stats = []
    with path.open("xb") as shared, standalone.open("xb") as exclusive:
        shared.write(header(side,len(image),mode,arm,False))
        exclusive.write(header(side,len(image),mode,arm,True))
        exclusive.write(side)
        for row,expected in zip(mosaic.input_rows(image,mode),reference,strict=True):
            ids = rust_ids(loaded,row,reverse) if arm=="bpe" else row
            if expected is not None:
                np.testing.assert_array_equal(ids,expected)
            payload,bits = ac.arithmetic_encode(ids,model)
            record = RECORD.pack(len(payload),bits,zlib.crc32(row))
            for handle in (shared,exclusive):
                handle.write(record)
                handle.write(payload)
            freq = model.freq[ids].astype(np.float64)
            stats.append({"expanded_bytes": len(row), "tokens": len(ids),
                          "ideal_bits_diagnostic": float((16-np.log2(freq)).sum()),
                          "arith_bits_including_finish": bits, "payload_bytes": len(payload),
                          "pad_bits": 8*len(payload)-bits, "working_input_u8_bytes": row.nbytes,
                          "working_symbol_array_bytes": ids.nbytes,
                          "rust_alphabet_u16_bytes": 2*len(row) if arm=="bpe" else 0,
                          "rust_native_u32_slots": 4*len(ids) if arm=="bpe" else 0})
    return stats


def read_exact(stream, count):
    data = stream.read(count)
    if len(data)!=count:
        raise ValueError("Truncated frame")
    return data


def restore(image_side, mode, decoded_rows):
    image = np.empty((image_side,image_side,3),dtype=np.uint8)
    edge = mosaic.TILE
    if mode == "frame":
        row, = decoded_rows
        return mosaic.offset_inverse(row,image_side,image_side)
    places = mosaic.coords(image_side)
    if mode == "tile-joined":
        row, = decoded_rows
        decoded_rows = row.reshape(len(places),edge*edge*3)
    for (y,x), row in zip(places,decoded_rows,strict=True):
        image[y:y+edge,x:x+edge] = mosaic.offset_inverse(row,edge,edge)
    return image


def decode_file(stream, out_of_band=None):
    magic,h,w,scan,kind,s,digest = HEADER.unpack(read_exact(stream,HEADER.size))
    if magic!=b"MEA1" or h!=w or h not in mosaic.SIDES or scan>=len(mosaic.MODES) or kind>=len(ARMS) or s>65536:
        raise ValueError("Bad mosaic frame geometry")
    side = read_exact(stream,s) if s else out_of_band
    if side is None or sha256(side).digest()!=digest:
        raise ValueError("Missing or altered probability side")
    arm,mode = ARMS[kind],mosaic.MODES[scan]
    model,words,native,_ = open_side(side,arm)
    width = mosaic.TILE**2*3 if mode=="tile-reset" else h*w*3
    n = h*w*3//width
    records = []
    for _ in range(n):
        payload_length,bits,crc = RECORD.unpack(read_exact(stream,RECORD.size))
        if not 0<bits<=24*width or payload_length != (bits+7)//8:
            raise ValueError("Invalid arithmetic record length")
        payload = read_exact(stream,payload_length)
        data,ids = ac.arithmetic_decode(payload,model,words,width)
        if zlib.crc32(data)!=crc:
            raise ValueError("Decoded RGB8 checksum mismatch")
        # Reject trailing padded bits and noncanonical finishing sequences.
        if ac.arithmetic_encode(ids,model)!=(payload,bits):
            raise ValueError("Arithmetic finish or padding differs")
        if native is not None:
            decoded = decode_rows(native,[ids],width,256)[0]
            np.testing.assert_array_equal(decoded,np.frombuffer(data,dtype=np.uint8))
        records.append(np.frombuffer(data,dtype=np.uint8))
    if stream.read(1):
        raise ValueError("Unexpected trailing frame bytes")
    return restore(h,mode,records)


def corrupt_fixtures(path, old_side, wrong_side):
    normal = path.read_bytes()
    bad = { "truncated": (normal[:-1],old_side), "wrong_side": (normal,wrong_side),
            "missing_side": (normal,None), "trailing_bytes": (normal+b"\0",old_side),
            "changed_crc": (normal[:HEADER.size+8]+bytes([normal[HEADER.size+8]^1])+normal[HEADER.size+9:],old_side) }
    outcomes = {}
    for name,(stream,side) in bad.items():
        try:
            decode_file(BytesIO(stream),side)
        except ValueError as exc:
            outcomes[name] = str(exc)
        else:
            raise AssertionError(f"Damaged frame accepted: {name}")
    return outcomes


def panel(out, image, mode, arm, loaded, reverse, model, previous):
    base = out/f"{len(image)}-{mode}-{arm}"
    shared = base.with_suffix(".shared")
    exclusive = base.with_suffix(".standalone")
    side = (out/f"{arm}.side").read_bytes()
    records = encode_pair(shared,exclusive,image,mode,arm,loaded,reverse,model,side,previous)
    with shared.open("rb") as handle:
        np.testing.assert_array_equal(decode_file(handle,side),image)
    with exclusive.open("rb") as handle:
        np.testing.assert_array_equal(decode_file(handle),image)
    data = sum(r["payload_bytes"] for r in records)
    overhead = HEADER.size+len(records)*RECORD.size
    assert shared.stat().st_size == overhead+data
    assert exclusive.stat().st_size == overhead+data+len(side)
    _, _, _, sides = open_side(side,arm)
    return {
        "records": records, "token_count": sum(r["tokens"] for r in records),
        "bits_including_finish": sum(r["arith_bits_including_finish"] for r in records),
        "byte_padding_bits": sum(r["pad_bits"] for r in records), "header_bits": overhead*8,
        "shared_frame_bits": 8*shared.stat().st_size, "standalone_frame_bits": 8*exclusive.stat().st_size,
        "side_bytes": len(side), **sides,
        "probability_cdf_resident_bytes": model.row.nbytes,
        "peak_segment_working_capacities": {k:max(r[k] for r in records) for k in
            ("working_input_u8_bytes","working_symbol_array_bytes","rust_alphabet_u16_bytes",
             "rust_native_u32_slots","payload_bytes")},
        "shared_sha256": sha(shared), "standalone_sha256": sha(exclusive),
    }


def score(rows):
    cumulative = {}
    for mode in mosaic.MODES:
        actual = {arm:sum(r["arms"][mode][arm]["shared_frame_bits"] for r in rows.values()) for arm in ARMS}
        sides = {arm:8*rows["32"]["arms"][mode][arm]["side_bytes"] for arm in ARMS}
        exclusive = {arm:sum(r["arms"][mode][arm]["standalone_frame_bits"] for r in rows.values()) for arm in ARMS}
        cumulative[mode] = {"shared_data_bits": actual, "one_shared_bundle_bits": sides,
                            "shared_including_one_side_bits": {a:actual[a]+sides[a] for a in ARMS},
                            "all_standalone_bits": exclusive}
    chosen = [rows[str(s)]["arms"]["tile-reset"] for s in (128,256)]
    qualifies = all(c["bpe"]["shared_frame_bits"] <= .95*c["raw"]["shared_frame_bits"] for c in chosen)
    qualifies &= chosen[-1]["bpe"]["standalone_frame_bits"] <= chosen[-1]["raw"]["standalone_frame_bits"]
    return cumulative,bool(qualifies)


def run(out):
    out.mkdir(parents=True,exist_ok=False)
    old_manifest = read(PREVIOUS/"manifest.json")
    old = read(PREVIOUS/"report.json")
    assert not old["formal_data_read"] and not old_manifest["formal_data_read"]
    loaded,reverse,models_by_arm,hashes,side_info = lock_models(out)
    input_path = PREVIOUS/"objects/input-256.npy"
    assert sha(input_path) == old["original_object_sha256"]
    assert old_manifest["fit_hashes"] == [[hashes[i] for i in r] for r in old_manifest["layout"]]
    paths = [Path(__file__),Path(mosaic.__file__),Path(ac.__file__),ROOT/"protocol.md",PREVIOUS/"manifest.json",
             PREVIOUS/"report.json", input_path,mosaic.FIT80/"fit80-bpe.json",mosaic.FIT80/"streams.npz",mosaic.FROZEN]
    mosaic.save_json(out/"manifest.json",{"sources": {str(p):sha(p) for p in paths},"fit_hashes":hashes,
        "side":side_info,"arms":ARMS,"modes":mosaic.MODES,"total":TOTAL,"formal_data_read":False})
    canvas = np.load(input_path,allow_pickle=False)
    results = {}
    for side in mosaic.SIDES:
        image = canvas[:side,:side].copy()
        assert mosaic.hash_array(image)==old["sizes"][str(side)]["original_sha256"]
        outputs = {}
        for mode in mosaic.MODES:
            outputs[mode] = {arm:panel(out,image,mode,arm,loaded,reverse,models_by_arm[arm],
                 old["sizes"][str(side)]["bpe"]["arms"][mode]) for arm in ARMS}
            print(side,mode,{a:outputs[mode][a]["shared_frame_bits"] for a in ARMS},flush=True)
        results[str(side)] = {"raw_bytes":image.nbytes,"image_sha256":mosaic.hash_array(image),"arms":outputs}
    fixtures = corrupt_fixtures(out/"32-frame-bpe.shared",(out/"bpe.side").read_bytes(),
                                (out/"raw.side").read_bytes())
    cumulative,gate = score(results)
    mosaic.save_json(out/"report.json",{"sizes":results,"cumulative":cumulative,"device_candidate":gate,
        "rejected_fixtures":fixtures,"formal_data_read":False,"operator_device":"cpu"})
    print("device candidate:",gate,"rejected fixtures:",len(fixtures),flush=True)


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    run(args.out)
