"""Freeze the largest affordable MED BPE rule prefix using fitting pixels only."""

from argparse import ArgumentParser
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import zlib

import numpy as np
import psutil
from tokenizers import Tokenizer
import torch

import cifar10_bpe80_prefix_cost as cost
import cifar10_med_residual_codec as med
from rust_bpe_bytes import decode_rows, pack_text


ROOT = Path("tmp/2026-12-08-cifar-med-prefix")
PARENT = med.ROOT / "run-r01"
MOTHER = PARENT / "med-bpe.json"
CONTROLS = ("raw", "med", "left_bpe")
KIND = med.ARMS.index("med_bpe")
DEV_PAIRS = list(zip(range(0, 20, 2), range(1, 20, 2), strict=True))


def minimum_prefix_lengths(rows, words, ranks):
    """Shortest directed byte path for every requested nested prefix."""
    width = len(rows[0])
    assert all(len(row) == width for row in rows)
    on_end = [[] for _ in range(width + 1)]
    max_word = max(map(len, words))
    for index, row in enumerate(rows):
        for rank, word in enumerate(words, 1):
            start = row.find(word)
            while start >= 0:
                on_end[start + len(word)].append((index, len(word), rank))
                start = row.find(word, start + 1)
    ring = np.zeros((max_word + 1, len(rows), len(ranks)), dtype=np.int16)
    for end in range(1, width + 1):
        current = ring[end % len(ring)]
        np.add(ring[(end - 1) % len(ring)], 1, out=current)
        for image, span, rank in on_end[end]:
            first = np.searchsorted(ranks, rank)
            if first < len(ranks):
                target = current[image, first:]
                np.minimum(target, ring[(end - span) % len(ring), image, first:] + 1, out=target)
    return ring[width % len(ring)].T.copy()


def models_and_rows(document, text):
    tokenizer = Tokenizer.from_str(json.dumps(document, ensure_ascii=False))
    vocab = document["model"]["vocab"]
    remap = np.arange(len(vocab), dtype=np.uint16)
    for symbol, native_id in vocab.items():
        if len(symbol) == 1:
            remap[native_id] = ord(symbol) - 256
    return [remap[item.ids] for item in tokenizer.encode_batch(text, add_special_tokens=False)]


def shape_work(classes):
    model = med.baseline.flow.pilot.Endpoint(classes)
    layers = {"input": model.input, "body": model.body, "head": model.head}
    macs = {name: layer.weight.numel() for name, layer in layers.items()}
    parts = cost.bill(model, 1)
    assert parts == {name: 12 * count for name, count in macs.items()}
    return macs, {name: amount // 2 for name, amount in parts.items()}


def accounting(rows, schedule, classes):
    slot = med.padded_counts(list(map(len, rows)), schedule, rows)
    macs, flops = shape_work(classes)
    total = {name: n * slot["paid"] for name, n in flops.items()}
    return {**slot, "classes": classes, "image_lengths": list(map(len, rows)),
            "forward_mac_per_paid_position": macs,
            "forward_macs": {name: n * slot["paid"] for name, n in macs.items()},
            "flop_per_paid_position": flops, "layer_conv_flop": total, "conv_flop": sum(total.values())}


def maximum_rows(widths, classes, schedule):
    _, flop = shape_work(classes)
    pairs = np.asarray(schedule)
    paid = int(2 * widths[pairs].max(axis=1).sum())
    return {"paid": paid, "optimistic_conv_flop": paid * sum(flop.values())}


def fit_roles(*, diagnostic=False):
    frozen = med.baseline.read(med.baseline.FROZEN)["roles"]
    fit, dev, roles = med.baseline.flow.roles.image_roles(load_diagnostic=diagnostic)
    assert all(roles[k] == frozen[k] for k in ("fit", "seen_diagnostic"))
    assert len(set(roles["fit"])) == 80 and not set(roles["fit"]) & set(roles["seen_diagnostic"])
    return fit, dev, roles


class StaticPrefix(med.wire.StaticModel):
    def __init__(self, freq):
        self.freq = np.asarray(freq, dtype="<u2")
        self.vocab = len(self.freq)
        if not 257 <= self.vocab <= 512 or np.any(self.freq == 0) or self.freq.sum() != med.wire.TOTAL:
            raise ValueError("Wrong or incomplete prefix frequency table")
        self.row = np.r_[0, np.cumsum(self.freq, dtype=np.int64)]
        self.cdf = (tuple(self.row.tolist()),) * (self.vocab + 1)


def open_side(side, rules):
    magic, kind, f, d = med.wire.SIDE.unpack_from(side)
    if magic != b"MDS1" or kind != KIND or len(side) != med.wire.SIDE.size + f + d:
        raise ValueError("Wrong prefix side container")
    start = med.wire.SIDE.size
    freq = np.frombuffer(zlib.decompress(side[start:start+f]), dtype="<u2")
    words, pairs = med.wire.ac.read_dictionary(side[start+f:])
    if len(freq) != len(words) or len(pairs) != rules or len(words) != 256 + rules:
        raise ValueError("Prefix side does not match frozen rule count")
    return StaticPrefix(freq), words


def read_candidate(stream, side, rules):
    wire = med.wire
    magic, h, w, mode, kind, count, digest = wire.HEADER.unpack(wire.read_exact(stream, wire.HEADER.size))
    if magic != b"MED1" or h != w or h not in med.SIDES or mode >= len(med.MODES) or kind != KIND or count>65536:
        raise ValueError("Wrong candidate geometry or arm")
    packet = wire.read_exact(stream, count) if count else side
    if packet is None or sha256(packet).digest() != digest:
        raise ValueError("Missing or altered side")
    model, words = open_side(packet, rules)
    image, records = np.empty((h,w,3), dtype=np.uint8), []
    for y, x, rh, rw in med.frame_regions(h, w, med.MODES[mode]):
        size,bits,crc = wire.RECORD.unpack(wire.read_exact(stream, wire.RECORD.size))
        width = rh * rw * 3
        if not 0 < bits <= 24 * width or size != (bits+7)//8:
            raise ValueError("Wrong arithmetic record width")
        payload = wire.read_exact(stream, size)
        values, ids = wire.ac.arithmetic_decode(payload, model, words, width)
        if wire.ac.arithmetic_encode(ids, model) != (payload, bits):
            raise ValueError("Arithmetic termination differs")
        rgb = med.restore(med.offset_inverse(np.frombuffer(values, dtype=np.uint8), rh, rw), "med")
        if zlib.crc32(rgb.tobytes()) != crc:
            raise ValueError("Restored RGB8 checksum differs")
        image[y:y+rh, x:x+rw] = rgb
        records.append(len(ids))
    if stream.read(1):
        raise ValueError("Unexpected trailing data")
    return image,records


def write_candidate(base, image, mode, table, model, side, rules):
    wire = med.wire
    packet, records = bytearray(), []
    for y,x,h,w in med.frame_regions(*image.shape[:2], mode):
        block = image[y:y+h, x:x+w]
        row = med.scan(med.residual(block, "med"))
        ids, = med.normal_ids([row], table)
        np.testing.assert_array_equal(decode_rows(table[0], [table[2][ids]], len(row), 256)[0], row)
        payload,bits = wire.ac.arithmetic_encode(ids, model)
        packet.extend(wire.RECORD.pack(len(payload), bits, zlib.crc32(block.tobytes())))
        packet.extend(payload)
        records.append({"tokens": len(ids), "bytes": len(row), "payload_bytes": len(payload),
                        "arithmetic_bits": bits, "padding_bits": len(payload)*8-bits, "in_band_anchors": 3*h})
    files = {}
    digest = sha256(side).digest()
    for variant in ("shared","standalone"):
        embedded = side if variant=="standalone" else b""
        header = wire.HEADER.pack(b"MED1",*image.shape[:2],med.MODES.index(mode),KIND,len(embedded),digest)
        path = base.with_suffix("." + variant)
        with path.open("xb") as handle:
            handle.write(header)
            handle.write(embedded)
            handle.write(packet)
        with path.open("rb") as handle:
            restored,lengths = read_candidate(handle, None if embedded else side, rules)
        np.testing.assert_array_equal(restored, image)
        assert lengths == [row["tokens"] for row in records]
        assert path.stat().st_size == wire.HEADER.size + len(packet) + len(embedded)
        files[variant] = {"bytes": path.stat().st_size, "sha256": wire.sha(path)}
    return {"records": records, "files": files, "token_count": sum(r["tokens"] for r in records),
            "image_sha256": med.hash_array(image), "side_bytes": len(side)}


def fit(out):
    out.mkdir(parents=True, exist_ok=False)
    inputs, dev, roles = fit_roles()
    assert dev is None
    source = med.baseline.read(PARENT / "locked-inputs.json")
    assert not source["formal_data_read"] and source["fit"] == roles["fit"]
    assert {Path(key): digest for key, digest in source["sources"].items()}[MOTHER] == med.wire.sha(MOTHER)
    schedule = med.baseline.read(med.OLD / "protocol.json")["schedule"]
    images = [med.offset_inverse(row,32,32) for row in inputs]
    residual = np.stack([med.scan(med.residual(image, "med")) for image in images])
    text = pack_text(residual, 256)
    original = med.baseline.read(MOTHER)
    baseline = accounting(inputs, schedule, 256)
    entries = []
    for rules in range(1, 257):
        rows = models_and_rows(cost.prefix_document(original, rules), text)
        entries.append({"rules": rules, **accounting(rows, schedule, 256+rules)})
    affordable = [e for e in entries if e["conv_flop"] <= baseline["conv_flop"]]
    med.save_json(out / "fit-rankings.json", {"baseline": baseline, "entries": entries,
                  "fits_5_percent_reserve": [e["rules"] for e in affordable
                                             if e["conv_flop"]/baseline["conv_flop"] <= .95],
                  "formal_data_read": False, "development_pixels_read": False})
    locked = {str(path): med.wire.sha(path) for path in
              (Path(__file__), ROOT/"protocol.md", med.baseline.FROZEN, MOTHER,
               PARENT/"locked-inputs.json", med.OLD/"protocol.json", out/"fit-rankings.json")}
    if not affordable:
        np.testing.assert_array_equal(minimum_prefix_lengths([b"abcabc"], [b"ab",b"bc",b"abc"], [1,2,3]),
                                      [[4],[4],[2]])
        words = med.baseline.table(MOTHER)[1][256:]
        bounds = minimum_prefix_lengths([r.tobytes() for r in residual], words, np.arange(1,257))
        assert all(np.all(lengths <= e["image_lengths"]) for lengths,e in zip(bounds,entries,strict=True))
        lower = [{"rules": i, **maximum_rows(row, 256+i, schedule)} for i,row in enumerate(bounds,1)]
        med.save_json(out/"fit-dp.json", {"bounds": lower, "raw_conv_flop": baseline["conv_flop"],
                      "development_pixels_read": False})
        med.save_json(out/"fit-lock.json", {"selected": None,"sources": locked,
                      "dp_sha256": med.wire.sha(out/"fit-dp.json"),"development_pixels_read": False})
        print("No normal Rust prefix crossed. Exact-fit DP complete.", flush=True)
        return
    chosen = affordable[-1]
    rules = chosen["rules"]
    vocab = out/"chosen-bpe.json"
    med.save_json(vocab, cost.prefix_document(original,rules))
    table = med.baseline.table(vocab)
    rows = med.normal_ids(residual,table)
    assert list(map(len,rows)) == chosen["image_lengths"]
    model = StaticPrefix.fit(np.bincount(np.concatenate(rows),minlength=256+rules))
    side, stats = med.build_side("med_bpe", model, table)
    (out/"chosen.side").write_bytes(side)
    recovered,words = open_side(side,rules)
    np.testing.assert_array_equal(recovered.freq,model.freq)
    assert words==table[1]
    probe = cost.probe(med.baseline.flow.pilot.Endpoint(256+rules),rows,schedule[0],256+rules)
    target = {"selected": rules, "fitting_identities": roles["fit"], "raw": baseline, "picked": chosen,
              "higher_rules_all_over_budget": all(e["conv_flop"] > baseline["conv_flop"]
                                                  for e in entries if e["rules"]>rules),
              "sources": locked, "chosen_vocab_sha256": med.wire.sha(vocab),
              "chosen_side_sha256": med.wire.sha(out/"chosen.side"), "side": stats,
              "probe": probe, "formal_data_read": False, "development_pixels_read": False}
    # This receipt exists before any process invokes the development data loader.
    med.save_json(out/"fit-lock.json", target)
    files = out/"objects"
    files.mkdir()
    fitted = [write_candidate(files/f"fit-{i:02d}-frame-candidate",im,"frame",table,model,side,rules)
              for i,im in enumerate(images)]
    assert [row["token_count"] for row in fitted] == chosen["image_lengths"]
    med.save_json(out/"fit-files.json", {"frames": fitted, "totals": med.file_totals(fitted),
                  "fit_lock_sha256": med.wire.sha(out/"fit-lock.json"), "development_pixels_read": False})
    print("Selected",rules,"FLOP",chosen["conv_flop"],"raw",baseline["conv_flop"],flush=True)


def archived_frames(image, mode, label, parent, result):
    for arm in CONTROLS:
        record = result[arm]
        side = (PARENT/f"{arm}.side").read_bytes()
        for variant, receipt in record["files"].items():
            path = PARENT/"objects"/f"{label}-{arm}.{variant}"
            assert path.stat().st_size == receipt["bytes"] and med.wire.sha(path) == receipt["sha256"]
            with path.open("rb") as stream:
                restored,lengths = med.read_frame(stream, side if variant=="shared" else None,
                                                 check_finish=(variant=="shared"))
            assert lengths == [row["tokens"] for row in record["records"]]
            np.testing.assert_array_equal(restored,image)
        assert parent["occurrences"][arm]["side_sha256"] == sha256(side).hexdigest()
    return {arm: result[arm] for arm in CONTROLS}


def gate_cost(lock, fit, dev, files, mosaics):
    checks = {
        "fitting_cost_5_percent": fit["candidate"]["conv_flop"] <= .95 * lock["raw"]["conv_flop"],
        "development_cost_5_percent": dev["candidate"]["conv_flop"] <= .95 * dev["raw"]["conv_flop"],
        "development_positions": all(dev["candidate"]["paid"] <= .95 * dev[k]["paid"] for k in ("left_bpe","med")),
        "development_file_once_side": all(files["candidate"]["with_once_side_bytes"]
                                          <= .95 * files[k]["with_once_side_bytes"] for k in ("left_bpe","med")),
    }
    for size in (128,256):
        for mode, arms in mosaics[size].items():
            candidate = arms["candidate"]
            checks[f"mosaic_{size}_{mode}_file_once_side"] = all(candidate["with_once_side_bytes"]
                                           <= .95 * arms[k]["with_once_side_bytes"] for k in ("left_bpe","med"))
            if size == 256:
                checks[f"mosaic_{size}_{mode}_standalone"] = all(candidate["standalone_bytes"]
                                                    <= arms[k]["standalone_bytes"] for k in ("left_bpe","med"))
    return {"passes": all(checks.values()),"checks":checks}


def negative_fixtures(out, side, rules):
    valid = (out/"objects/dev-00-frame-candidate.shared").read_bytes()
    wrong_side = (PARENT/"med.side").read_bytes()
    fixtures = {"wrong_depth": (valid,side,rules-1), "truncated": (valid[:-1],side,rules),
                "wrong_side": (valid,wrong_side,rules), "trailing": (valid+b"\0",side,rules)}
    rejections = {}
    for label, (blob, packet, depth) in fixtures.items():
        try:
            read_candidate(BytesIO(blob),packet,depth)
        except ValueError as exc:
            rejections[label] = str(exc)
        else:
            raise AssertionError(f"Invalid {label} fixture accepted")
    return rejections


def evaluate(out):
    lock_path = out/"fit-lock.json"
    lock = med.baseline.read(lock_path)
    assert not lock["development_pixels_read"]
    assert all(med.wire.sha(Path(f)) == h for f,h in lock["sources"].items())
    rules = lock["selected"]
    if rules is None:
        print("No affordable fitted prefix. Development entry skipped.",flush=True)
        return
    fitted = med.baseline.read(out/"fit-files.json")
    assert not fitted["development_pixels_read"] and fitted["fit_lock_sha256"] == med.wire.sha(lock_path)
    table_path,side_path = out/"chosen-bpe.json",out/"chosen.side"
    assert med.wire.sha(table_path) == lock["chosen_vocab_sha256"]
    assert med.wire.sha(side_path) == lock["chosen_side_sha256"]
    if (out/"evaluation-start.json").exists():
        raise ValueError("Evaluation already attempted in this run")
    med.save_json(out/"evaluation-start.json", {"locked_before_development": True,
                  "fit_lock_sha256": med.wire.sha(lock_path),"selected": rules})
    table = med.baseline.table(table_path)
    side = side_path.read_bytes()
    model,_ = open_side(side,rules)
    _, rawdev, roles = fit_roles(diagnostic=True)
    assert roles["fit"] == lock["fitting_identities"]
    control_lock = med.baseline.read(PARENT/"locked-inputs.json")
    assert roles["seen_diagnostic"] == control_lock["dev"] and not control_lock["formal_data_read"]
    parent = med.baseline.read(PARENT/"report.json")
    assert not parent["formal_data_read"]
    fit = {"candidate":lock["picked"], **{k:{"conv_flop":parent["fit_b2"][k]["counted_flop"],
                                          **parent["fit_b2"][k]} for k in CONTROLS}}
    dev, frame_rows = {}, {name:[] for name in ("candidate",*CONTROLS)}
    for i,row in enumerate(rawdev):
        image = med.offset_inverse(row,32,32)
        label = f"dev-{i:02d}-frame"
        frame_rows["candidate"].append(write_candidate(out/"objects"/f"{label}-candidate",
                                                        image,"frame",table,model,side,rules))
        original = {arm:parent["outputs"][arm]["dev"][i] for arm in CONTROLS}
        for arm,value in archived_frames(image,"frame",label,parent,original).items():
            frame_rows[arm].append(value)
    residuals = [med.scan(med.residual(med.offset_inverse(row,32,32),"med")) for row in rawdev]
    dev["candidate"] = accounting(med.normal_ids(residuals,table),DEV_PAIRS,256+rules)
    assert [item["token_count"] for item in frame_rows["candidate"]] == dev["candidate"]["image_lengths"]
    for arm in CONTROLS:
        recon = med.padded_counts([item["token_count"] for item in frame_rows[arm]],DEV_PAIRS)
        old = parent["dev_b2"][arm]
        assert all(old[k]==v for k,v in recon.items())
        dev[arm] = {**old,"conv_flop":old["counted_flop"]}
    dev_files = {arm:med.file_totals(value) for arm,value in frame_rows.items()}
    fit_files = {"candidate":fitted["totals"], **{k:parent["fit_files"][k] for k in CONTROLS}}
    canvas_file = med.MOSAIC/"objects/input-256.npy"
    mosaic_report = med.baseline.read(med.MOSAIC/"report.json")
    assert not mosaic_report["formal_data_read"] and mosaic_report["original_object_sha256"] == med.wire.sha(canvas_file)
    canvas = np.load(canvas_file,allow_pickle=False)
    mosaic_rows,mosaic_files = {},{}
    for n in med.SIDES:
        mosaic_rows[n],mosaic_files[n]={},{}
        image = canvas[:n,:n].copy()
        assert med.hash_array(image) == mosaic_report["sizes"][str(n)]["original_sha256"]
        for mode in med.MODES:
            key = f"mosaic-{n}-{mode}"
            record = write_candidate(out/"objects"/f"{key}-candidate",image,mode,table,model,side,rules)
            sizes = [r["tokens"] for r in record["records"]]
            positions = med.padded_counts(sizes,[(i,i+1) for i in range(0,len(sizes),2)]) if len(sizes)>1 else {
                "active":sizes[0],"paid":sizes[0],"padding":0,"max_width":sizes[0],"batches":1}
            regular = {arm:parent["outputs"][arm]["mosaic"][str(n)][mode] for arm in CONTROLS}
            checked = archived_frames(image,mode,key,parent,regular)
            values = {"candidate":{**record,"positions":positions},**checked}
            mosaic_rows[n][mode]=values
            mosaic_files[n][mode]={a:med.file_totals([value]) for a,value in values.items()}
    gate = gate_cost(lock,fit,dev,dev_files,mosaic_files)
    med.save_json(out/"report.json",{"selected":rules,"fit_lock_sha256":med.wire.sha(lock_path),
                  "development_identities":roles["seen_diagnostic"],"fit":fit,"dev":dev,"dev_rows":frame_rows,
                  "mosaic_rows":mosaic_rows,"fit_files":fit_files,"dev_files":dev_files,"mosaic_files":mosaic_files,
                  "gates":gate,"rejected":negative_fixtures(out,side,rules),"formal_data_read":False,
                  "matched_control_report_sha256":med.wire.sha(PARENT/"report.json")})
    print("Evaluation",rules,gate,flush=True)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--phase",choices=("fit","evaluate"),required=True)
    cli.add_argument("--out",type=Path,required=True)
    args = cli.parse_args()
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    torch.set_num_threads(1)
    (fit if args.phase=="fit" else evaluate)(args.out)
