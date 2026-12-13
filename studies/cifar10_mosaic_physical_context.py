"""Four physical-codec cells on CIFAR-10 images and frozen mosaics."""

from argparse import ArgumentParser
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import zlib

import numpy as np
import psutil

import cifar10_bpe_physical_context as physical
import cifar10_fm_backbone_width as inputs
import cifar10_mosaic_entropy as zero


ROOT = Path("tmp/2026-12-10-cifar-mosaic-context")
OLD = zero.ROOT / "run-r01"
FORMER = Path("tmp/2026-12-07-cifar-physical-context/run")
mosaic, ac = zero.mosaic, zero.ac
read, sha, save = zero.read, zero.sha, mosaic.save_json
ARMS, ORDERS = zero.ARMS, ("zero", "prev")
SIDE_LIMIT = 1 << 20


def open_conditional(side, arm):
    if not zero.SIDE.size <= len(side) <= SIDE_LIMIT:
        raise ValueError("Invalid conditional side length")
    sign, kind, frequency, dictionary = zero.SIDE.unpack_from(side)
    if (sign != b"MHS1" or kind != ARMS.index(arm) or not frequency or
            len(side) != zero.SIDE.size + frequency + dictionary or bool(dictionary) != (arm=="bpe")):
        raise ValueError("Invalid conditional side framing")
    edge = zero.SIDE.size + frequency
    try:
        words,_ = ac.read_dictionary(side[edge:])
        model = physical.PhysicalModel.load(side[zero.SIDE.size:edge], words)
    except (zlib.error, ValueError) as err:
        raise ValueError("Invalid conditional probability or dictionary payload") from err
    if len(words) != (1280 if arm == "bpe" else 256):
        raise ValueError("Invalid representation alphabet")
    return model, words, {"side_header_bytes":zero.SIDE.size, "table_bytes":frequency, "dictionary_bytes":dictionary}


def read_conditional(stream, external=None):
    h = zero.read_exact(stream, zero.HEADER.size)
    magic, height, width, scan, kind, size, side_sha = zero.HEADER.unpack(h)
    if (magic != b"MEH1" or height != width or width not in mosaic.SIDES or size > SIDE_LIMIT or
            scan >= len(mosaic.MODES) or kind >= len(ARMS)):
        raise ValueError("Invalid conditional frame header")
    side = zero.read_exact(stream,size) if size else external
    if side is None or sha256(side).digest()!=side_sha:
        raise ValueError("Missing or altered conditional side")
    mode = mosaic.MODES[scan]
    model, words, _ = open_conditional(side, ARMS[kind])
    span = 32*32*3 if mode=="tile-reset" else width*height*3
    rows = []
    for _ in range(width*height*3//span):
        length,bits,crc = zero.RECORD.unpack(zero.read_exact(stream,zero.RECORD.size))
        if not 0 < bits <= 40*span or length != (bits+7)//8:
            raise ValueError("Invalid conditional arithmetic record length")
        payload=zero.read_exact(stream,length)
        pixels,ids=ac.arithmetic_decode(payload,model,words,span)
        if zlib.crc32(pixels)!=crc or ac.arithmetic_encode(ids,model)!=(payload,bits):
            raise ValueError("Invalid RGB8 bytes, arithmetic finish or padding")
        original = np.frombuffer(pixels,dtype=np.uint8)
        physical.verify_positions(model,np.asarray(ids),words,pixels)
        rows.append(original)
    if stream.read(1):
        raise ValueError("Unexpected conditional trailing bytes")
    return zero.restore(width,mode,rows)


def packet_models(fit, words, out):
    specs={}
    for arm in ARMS:
        lex = words if arm=="bpe" else ac.BYTE_WORDS
        rawside=(OLD/f"{arm}.side").read_bytes()
        static, opened, _, info = zero.open_side(rawside,arm)
        assert opened == lex
        counts = np.bincount(np.concatenate(fit[arm]),minlength=len(lex))
        np.testing.assert_array_equal(static.freq,zero.StaticModel.fit(counts).freq)
        info["table_bytes"]=info.pop("frequency_bytes")
        specs[arm,"zero"]=(static,rawside,zero.decode_file,info)
        conditional = physical.PhysicalModel.fit(fit[arm],lex)
        packet = conditional.packet()
        _,_,prefix,d = zero.SIDE.unpack_from(rawside)
        dictionary = rawside[zero.SIDE.size+prefix:]
        assert len(dictionary)==d
        legacy=FORMER/("bpe80" if arm=="bpe" else "raw")
        assert packet==(legacy/"model.bin").read_bytes() and dictionary==(legacy/"dictionary.bin").read_bytes()
        side=zero.SIDE.pack(b"MHS1",ARMS.index(arm),len(packet),len(dictionary))+packet+dictionary
        model, decoded, control = open_conditional(side,arm)
        assert decoded==lex
        np.testing.assert_array_equal(model.counts,conditional.counts)
        specs[arm,"prev"]=(conditional,side,read_conditional,control)
    for (arm,order), (_,side,_,_) in specs.items():
        (out/f"{arm}-{order}.side").write_bytes(side)
    return specs


def write_frames(stem, image, mode, arm, order, raw_rows, tokens, spec, archive_payload=None):
    model,side,decode,info = spec
    shared, exclusive = (stem.with_suffix(p) for p in (".shared",".standalone"))
    size = len(image)
    magic = b"MEA1" if order=="zero" else b"MEH1"
    detail=[]
    with shared.open("xb") as one, exclusive.open("xb") as two:
        for stream,count in ((one,0),(two,len(side))):
            stream.write(zero.HEADER.pack(magic,size,size,mosaic.MODES.index(mode),ARMS.index(arm),count,sha256(side).digest()))
        two.write(side)
        for row, ids in zip(raw_rows,tokens,strict=True):
            bits_data,bits = ac.arithmetic_encode(ids,model)
            if archive_payload is not None:
                assert (bits_data,bits)==archive_payload
            block = zero.RECORD.pack(len(bits_data),bits,zlib.crc32(row)) + bits_data
            one.write(block)
            two.write(block)
            detail.append({"raw_bytes":len(row),"tokens":len(ids),"bits":bits,"payload":len(bits_data),
                           "pad_bits":8*len(bits_data)-bits})
    for path, external in ((shared,side),(exclusive,None)):
        with path.open("rb") as stream:
            np.testing.assert_array_equal(decode(stream,external),image)
    payload=sum(d["payload"] for d in detail)
    header=zero.HEADER.size+len(detail)*zero.RECORD.size
    assert shared.stat().st_size==header+payload and exclusive.stat().st_size==header+payload+len(side)
    return {"shared":str(shared),"standalone":str(exclusive),"shared_sha":sha(shared),"standalone_sha":sha(exclusive),
            "records":detail,"active_tokens":sum(map(len,tokens)),"payload_bytes":payload,"frame_header_bytes":header,
            "shared_bytes":shared.stat().st_size,"standalone_bytes":exclusive.stat().st_size,
            "side_bytes":len(side),**info,"archive_reused":False}


def reused_zero(image, mode, arm, spec, report):
    size = len(image)
    m = report["sizes"][str(size)]["arms"][mode][arm]
    _,side,decoder,info=spec
    rows = []
    for suffix in ("shared","standalone"):
        p=OLD/f"{size}-{mode}-{arm}.{suffix}"
        assert sha(p)==m[f"{suffix}_sha256"]
        with p.open("rb") as source:
            np.testing.assert_array_equal(decoder(source,side if suffix=="shared" else None),image)
        rows.append(p)
    payload=sum(r["payload_bytes"] for r in m["records"])
    assert m["header_bits"]%8==0 and rows[0].stat().st_size==m["header_bits"]//8+payload
    assert rows[1].stat().st_size-rows[0].stat().st_size==len(side)
    details=[{"raw_bytes":v["expanded_bytes"],"tokens":v["tokens"],"bits":v["arith_bits_including_finish"],
              "payload":v["payload_bytes"],"pad_bits":v["pad_bits"]} for v in m["records"]]
    return {"shared":str(rows[0]),"standalone":str(rows[1]),"shared_sha":sha(rows[0]),"standalone_sha":sha(rows[1]),
            "records":details,"active_tokens":m["token_count"],"payload_bytes":payload,"frame_header_bytes":m["header_bits"]//8,
            "shared_bytes":rows[0].stat().st_size,"standalone_bytes":rows[1].stat().st_size,
            "side_bytes":len(side),**info,"archive_reused":True}


def before_dev(arm, images, historical):
    old = FORMER/("bpe80" if arm=="bpe" else "raw")/"stream.ac"
    expected = historical["arms"]["bpe80" if arm=="bpe" else "raw"]["rows"]
    results=[]
    with old.open("rb") as stream:
        for image,info in zip(images,expected,strict=True):
            count,crc = ac.FRAME.unpack(zero.read_exact(stream,ac.FRAME.size))
            assert count==info["payload_bytes"] and crc==zlib.crc32(mosaic.scan(image))
            results.append((zero.read_exact(stream,count),info["arith_bits_before_byte_pad"]))
        assert not stream.read(1)
    return results


def frame_cells(out, image, mode, specs, loaded, reverse, archive, dev_tokens=None, pl=None, tag=None):
    raw = list(mosaic.input_rows(image,mode))
    physical_tokens = {"raw":raw,"bpe":[zero.rust_ids(loaded,row,reverse) for row in raw]}
    if dev_tokens is not None:
        np.testing.assert_array_equal(physical_tokens["bpe"][0],dev_tokens)
    cells={}
    for arm in ARMS:
        cells[arm]={}
        for order in ORDERS:
            info=specs[arm,order]
            if archive is not None and order=="zero":
                result=reused_zero(image,mode,arm,info,archive)
            else:
                stem=out/f"{tag or len(image)}-{mode}-{arm}-{order}"
                result=write_frames(stem,image,mode,arm,order,raw,physical_tokens[arm],info,
                                    pl[arm] if pl and order=="prev" else None)
            assert result["active_tokens"]==sum(map(len,physical_tokens[arm]))
            actual=[r["tokens"] for r in result["records"]]
            result["paid_if_adjacent_b2"]=sum(2*max(actual[i:i+2]) if i+1<len(actual) else actual[i]
                                              for i in range(0,len(actual),2))
            cells[arm][order]=result
    return cells


def totals(cases):
    result={}
    for arm in ARMS:
        result[arm]={}
        for order in ORDERS:
            rows=[v[arm][order] for v in cases]
            values={k:sum(r[k] for r in rows) for k in ("shared_bytes","standalone_bytes","active_tokens","payload_bytes","frame_header_bytes")}
            side=rows[0]["side_bytes"]
            assert all(r["side_bytes"]==side for r in rows)
            values.update({k:rows[0][k] for k in ("table_bytes","dictionary_bytes","side_header_bytes")})
            values.update({"one_shared_side_bytes":side,"shared_including_side_bytes":values["shared_bytes"]+side,
                           "paid_adjacent_dev_b2":sum(2*max(r["active_tokens"] for r in rows[i:i+2])
                           if i+1<len(rows) else rows[i]["active_tokens"] for i in range(0,len(rows),2))})
            result[arm][order]=values
    return result


def corruption(out,cells,specs):
    case=cells["bpe"]["prev"]
    b=Path(case["shared"]).read_bytes()
    s=specs["bpe","prev"][1]
    wrong=specs["raw","prev"][1]
    bad={"missing_side":(b,None),"wrong_side":(b,wrong),"truncated":(b[:-1],s),"trailing_bytes":(b+b"\0",s),
         "crc":(b[:zero.HEADER.size+8]+bytes([b[zero.HEADER.size+8]^1])+b[zero.HEADER.size+9:],s)}
    rejected={}
    for label,(blob,side) in bad.items():
        try:
            read_conditional(BytesIO(blob),side)
        except ValueError as exc:
            rejected[label]=str(exc)
        else:
            raise AssertionError(f"Accepted damaged object {label}")
    control=physical.fixture(out/"prefix-fixture")
    return {"bad_frames":rejected,"prefix_fixture":control}


def run(out):
    meta,words,streams,_=inputs.packed_streams()
    archive_input=zero.PREVIOUS/"objects/input-256.npy"
    original=read(zero.PREVIOUS/"manifest.json")
    original_report=read(zero.PREVIOUS/"report.json")
    old=read(OLD/"report.json")
    prior=read(FORMER/"report.json")
    assert not any(d["formal_data_read"] for d in (original,original_report,old)) and not prior["formal_or_sealed_read"]
    assert sha(archive_input)==original_report["original_object_sha256"]
    assert [[meta["fit_identities"][i] for i in row] for row in original["layout"]]==original["fit_hashes"]
    canvas=np.load(archive_input,allow_pickle=False)
    for y,row in enumerate(original["fit_hashes"]):
        for x,digest in enumerate(row):
            assert mosaic.hash_array(canvas[32*y:32*y+32,32*x:32*x+32])==digest
    loaded=mosaic.bpe.table(mosaic.FIT80/"fit80-bpe.json")
    assert words==loaded[1]
    reverse=np.argsort(loaded[2])
    out.mkdir(parents=True,exist_ok=False)
    specs=packet_models({a:streams["fit",a] for a in ARMS},words,out)
    dev=np.stack([mosaic.offset_inverse(r.astype(np.uint8),32,32) for r in streams["dev","raw"]])
    assert list(map(mosaic.hash_array,dev))==meta["dev_identities"]
    history={a:before_dev(a,dev,prior) for a in ARMS}
    evidence=[Path(__file__),ROOT/"protocol.md",archive_input,zero.PREVIOUS/"manifest.json",zero.PREVIOUS/"report.json",
              OLD/"report.json",FORMER/"report.json",inputs.LEDGER,Path(physical.__file__),Path(ac.__file__),
              Path(zero.__file__),mosaic.FIT80/"fit80-bpe.json",*(out/f"{a}-{o}.side" for a in ARMS for o in ORDERS)]
    save(out/"lock.json",{"sources":{str(f):sha(f) for f in evidence},"fit":meta["fit_identities"],"dev":meta["dev_identities"],
         "mosaic_layout":original["layout"],"formal_data_read":False})
    cells=[]
    for i,(image,ids) in enumerate(zip(dev,streams["dev","bpe"],strict=True)):
        cells.append(frame_cells(out,image,"frame",specs,loaded,reverse,None,ids,{a:history[a][i] for a in ARMS},f"dev{i:02}"))
    print("20 independent development RGB8, both orders and two side arrangements",flush=True)
    mosaics={}
    for size in (32,256):
        img=canvas[:size,:size].copy()
        assert mosaic.hash_array(img)==old["sizes"][str(size)]["image_sha256"]
        mosaics[size]={}
        for mode in ("frame","tile-reset"):
            mosaics[size][mode]=frame_cells(out,img,mode,specs,loaded,reverse,old)
            print(size,mode,{a:{o:p["shared_bytes"] for o,p in d.items()} for a,d in mosaics[size][mode].items()},flush=True)
    dev_totals=totals(cells)
    q=dev_totals["bpe"]["prev"]["shared_bytes"]/dev_totals["raw"]["prev"]["shared_bytes"]
    m=mosaics[256]["tile-reset"]
    threshold=q<=.95 and m["bpe"]["prev"]["shared_bytes"]<=.95*m["raw"]["prev"]["shared_bytes"]
    gate=threshold and m["bpe"]["prev"]["standalone_bytes"]<m["raw"]["prev"]["standalone_bytes"]
    paired=np.array([(d["bpe"]["prev"]["shared_bytes"]-d["raw"]["prev"]["shared_bytes"])*8/3072 for d in cells])
    bootstrap=np.random.default_rng(291210821).integers(20,size=(1999,20))
    ci=np.quantile(paired[bootstrap].mean(1),[.025,.975]).tolist()
    verify=corruption(out,cells[0],specs)
    save(out/"report.json",{"lock_sha":sha(out/"lock.json"),"formal_data_read":False,"dev":cells,"dev_totals":dev_totals,
         "mosaics":mosaics,"paired_dev_bpe_minus_raw_bpb":{"point":float(paired.mean()),"ci95":ci},
         "passed_candidate_gate":gate,"controls":verify})
    print("development",float(paired.mean()),ci,"gate",gate,flush=True)


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("--out",type=Path,required=True)
    args=cli.parse_args()
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    assert psutil.virtual_memory().available>=4*2**30
    run(args.out)
