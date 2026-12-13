"""A real CPU codec and model probe for keeping only the coarse lifting band in bytes."""

from argparse import ArgumentParser
from hashlib import sha256
from itertools import islice
from pathlib import Path
from struct import Struct
from time import perf_counter, process_time
from zlib import crc32

import numpy as np
import psutil
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F
from torch.utils.flop_counter import FlopCounterMode

import cifar10_fm_endpoint_conditional as exact
import cifar10_pixel_lifting as lift
from cifar10_bpe80_prefix_cost import prefix_document
from cifar10_bpe_discrete_fm import Endpoint
from cifar10_fm_cost_ledger import CompleteBudget
from cifar10_lossless_vq_bpe import fit_vocab
from rust_bpe_bytes import pack_text


ROOT = Path("tmp/2026-12-11-cifar-lift-detail")
PARENT = lift.ROOT / "run-r02"
ARMS = ("full512", "seg512", "hybrid")
BASE = list(lift.BASE)
WIRE = lift.wire.ac
FRAME = Struct("<4sBB32sI")
ITEM = Struct("<IH")
SIDE = Struct("<4sB")
LENGTH = Struct("<I")
SIZES = tuple(map(int, np.diff(np.r_[0, lift.ENDS])))
SEED, NOISE, DP_SEED = lift.SEED, 291211902, 291211903


def geometry(arm):
    return (3072,) if arm == "full512" else SIZES


def groups(arm):
    return (0,) if arm == "full512" else (0, 1, 1, 1, 1, 1, 1)


def encode_band(book, coefficients):
    tokenizer, _, mapping, _ = book
    remap = np.argsort(mapping)
    texts = pack_text(coefficients, 256)
    return [remap[item.ids] for item in tokenizer.encode_batch(texts, add_special_tokens=False)]


def encode_rows(arm, coefficients, book):
    if arm == "full512":
        return [[row] for row in lift.encode(book, coefficients)]
    bands = np.split(coefficients, lift.ENDS[:-1], axis=1)
    pieces = [list(bands[0].astype(np.int64)) if arm == "hybrid" else encode_band(book, bands[0])]
    pieces.extend(encode_band(book, band) for band in bands[1:])
    return [list(row) for row in zip(*pieces, strict=True)]


def expand(ids, words, count):
    if len(ids) == 0 or any(not 0 <= x < len(words) for x in ids):
        raise ValueError("Empty segment or symbol outside its local vocabulary")
    raw = b"".join(words[int(x)] for x in ids)
    if len(raw) != count:
        raise ValueError("Wrong expanded band length")
    return raw


def pack_rows(target, arm, rows):
    target[arm+"_ids"] = np.concatenate([part for row in rows for part in row]).astype("<u2")
    target[arm+"_counts"] = np.asarray([[len(part) for part in row] for row in rows], dtype="<u2")


def unzip_rows(target, arm):
    counts = target[arm+"_counts"].astype(int)
    parts = np.split(target[arm+"_ids"], np.cumsum(counts.ravel())[:-1])
    return [parts[i:i+counts.shape[1]] for i in range(0, len(parts), counts.shape[1])]


def read_side(blob, arm):
    count = len(set(groups(arm)))
    if len(blob) < SIDE.size or SIDE.unpack_from(blob) != (b"LDS1", count):
        raise ValueError("Wrong coefficient side bundle")
    header = SIDE.size
    counts, dictionaries = [], []
    for _ in range(count):
        n, = LENGTH.unpack_from(blob, header)
        start = header + LENGTH.size
        packet = blob[start:start+n]
        magic, f, b = lift.SIDE.unpack_from(packet)
        end = lift.SIDE.size + f
        if magic != b"MLS1" or len(packet) != end+b:
            raise ValueError("Invalid coefficient code side")
        counts.append(packet[lift.SIDE.size:end])
        dictionaries.append(packet[end:])
        header = start + n
    if header != len(blob):
        raise ValueError("Unexpected side tail")
    if not dictionaries[-1]:
        raise ValueError("Missing shared dictionary")
    if arm == "seg512":
        if dictionaries[0]:
            raise ValueError("Segmented control must share the detail dictionary")
        dictionaries[0] = dictionaries[1]
    words = [WIRE.read_dictionary(packet)[0] for packet in dictionaries]
    models = [lift.PhysicalModel.load(packet, book) for packet, book in zip(counts, words, strict=True)]
    return models, words


def read_frame(arm, blob, side, models, words):
    lengths = geometry(arm)
    context = groups(arm)
    if len(blob) < FRAME.size + ITEM.size * len(lengths):
        raise ValueError("Truncated coefficient frame")
    head = FRAME.unpack_from(blob)
    if head[:4] != (b"LDF1", ARMS.index(arm), len(lengths), sha256(side).digest()):
        raise ValueError("Frame geometry or side mismatch")
    pos = FRAME.size + ITEM.size * len(lengths)
    decoded = []
    ids = []
    for i, (length, group) in enumerate(zip(lengths, context, strict=True)):
        bits, count = ITEM.unpack_from(blob, FRAME.size + ITEM.size*i)
        size = (bits+7)//8
        payload = blob[pos:pos+size]
        if not 1 <= count <= length or not 0 < bits <= 64*length or len(payload) != size:
            raise ValueError("Invalid coefficient segment size")
        raw, result = WIRE.arithmetic_decode(payload, models[group], words[group], length)
        if len(result) != count or WIRE.arithmetic_encode(result, models[group]) != (payload, bits):
            raise ValueError("Coefficient segment is not its declared integer frame")
        pos += size
        decoded.append(raw)
        ids.append(np.asarray(result))
    rgb = lift.decode_layout(np.frombuffer(b"".join(decoded), dtype=np.uint8), "band")
    if pos != len(blob) or head[-1] != crc32(rgb.tobytes()):
        raise ValueError("Coefficient frame tail or RGB8 checksum mismatch")
    return rgb, ids


def physical_frame(arm, row, expected, p, side, models, words):
    values = np.split(lift.lifted(expected), np.cumsum(geometry(arm))[:-1])
    pieces, entries, nll = [], [], []
    for ids, group, raw in zip(row, groups(arm), values, strict=True):
        model, book = models[group], words[group]
        ctx = lift.verify_positions(model, ids, book, raw.tobytes())
        nll.append(model.score(ids, ctx)["nll_bits"])
        payload, bits = WIRE.arithmetic_encode(ids, model)
        pieces.append(payload)
        entries.append(ITEM.pack(bits, len(ids)))
    header = FRAME.pack(b"LDF1", ARMS.index(arm), len(row), sha256(side).digest(), crc32(expected.tobytes()))
    p.write_bytes(header + b"".join(entries+pieces))
    tick = perf_counter()
    rgb, opened = read_frame(arm, p.read_bytes(), side, models, words)
    seconds = perf_counter()-tick
    np.testing.assert_array_equal(rgb, expected)
    for first, second in zip(row, opened, strict=True):
        np.testing.assert_array_equal(first, second)
    return {"rgb_sha256": lift.hash_array(rgb), "bytes": p.stat().st_size, "sha256": lift.sha(p),
            "payload_bytes": sum(map(len, pieces)), "nll_bits": sum(nll), "band_nll_bits": nll,
            "counts": list(map(len, row)), "file_to_rgb8_readback_and_check_s": seconds}


def fit(out):
    lift.resource()
    source, images, lock = lift.image_source()
    old = lift.read(PARENT/"lock.json")
    assert old["fit"] == lock["fit"] and old["dev"] == lock["dev"]
    out.mkdir(exist_ok=False)
    prefix, detail = out/"full512.json", out/"detail512.json"
    lift.save_json(prefix, prefix_document(lift.read(PARENT/"band-bpe.json"), 256))
    coefficients = np.stack([lift.lifted(im) for im in images])
    detail_bands = np.split(coefficients, lift.ENDS[:-1], axis=1)[1:]
    detail_rows = [row for band in detail_bands for row in band]
    start, cpu = perf_counter(), process_time()
    fit_vocab(detail_rows, detail, budget=256)
    fit_seconds = [perf_counter()-start, process_time()-cpu]
    data, summary = {}, {}
    for arm in ARMS:
        book = lift.table(prefix if arm == "full512" else detail)
        assert len(book[1]) == 512 and len(book[3]) == 256
        rows = encode_rows(arm, coefficients, book)
        words = [book[1]]*len(rows[0])
        if arm == "hybrid":
            words[0] = BASE
        for row, expected in zip(rows, coefficients, strict=True):
            raw = b"".join(expand(ids, word, length) for ids, word, length in zip(
                row, words, geometry(arm), strict=True))
            assert raw == expected.tobytes()
        folder = out/arm
        folder.mkdir()
        bundles, metadata = [], []
        for group in sorted(set(groups(arm))):
            tokens = [segment for row in rows for segment, g in zip(row, groups(arm), strict=True) if g == group]
            byte_group = arm == "hybrid" and group == 0
            wordlist, merges = (BASE, []) if byte_group else (book[1], book[3])
            packet, _, note = lift.save_side(folder/f"group{group}.side",
                lift.PhysicalModel.fit(tokens, wordlist), wordlist, merges)
            if arm == "seg512" and group == 0:
                frequency_bytes = note["frequency_bytes"]
                packet = lift.SIDE.pack(b"MLS1", frequency_bytes, 0) + packet[lift.SIDE.size:lift.SIDE.size+frequency_bytes]
                note["bundle_reuses_group_1_dictionary"] = True
            bundles.append(LENGTH.pack(len(packet))+packet)
            metadata.append(note)
        side = SIDE.pack(b"LDS1", len(bundles)) + b"".join(bundles)
        (folder/"side.bin").write_bytes(side)
        read_side(side, arm)
        pack_rows(data, arm, rows)
        prior = data[arm+"_counts"].tobytes()
        (folder/"prior-u16.bin").write_bytes(prior)
        summary[arm] = {"side_bytes": len(side), "side_sha256": sha256(side).hexdigest(), "groups": metadata,
                        "prior_bytes": len(prior), "prior_sha256": sha256(prior).hexdigest(),
                        "fit_tokens": int(data[arm+"_counts"].sum())}
    np.savez_compressed(out/"fit-streams.npz", **data)
    assets = (source, PARENT/"lock.json", PARENT/"band-bpe.json", Path(__file__), ROOT/"protocol.md",
              prefix, detail, out/"fit-streams.npz")
    lift.save_json(out/"fit-lock.json", lock | {"assets": {str(p): lift.sha(p) for p in assets}, "arms": summary,
                    "fit_detail_rows": len(detail_rows), "fit_detail_bytes": sum(map(len, detail_rows)),
                    "detail_fit_wall_cpu_s": fit_seconds, "dev_pixels_read": False})
    print("frozen fit:", {a: v["fit_tokens"] for a, v in summary.items()}, flush=True)


class SegmentedEndpoint(Endpoint):
    def __init__(self, hybrid):
        super().__init__(512)
        self.coarse = nn.Conv1d(24, 256, 1) if hybrid else None

    def readouts(self, state, time, mask, cut):
        hidden = self.hidden(state, time, mask)
        if self.coarse is None:
            return (self.head(hidden),)
        return self.coarse(hidden[:, :, :cut]), self.head(hidden[:, :, cut:])


def actual_batch(rows, pair):
    width = [max(len(a), len(b)) for a, b in zip(rows[pair[0]], rows[pair[1]], strict=True)]
    target = torch.full((2, sum(width)), -100, dtype=torch.long)
    for batch_i, image in enumerate(pair):
        start = 0
        for count, part in zip(width, rows[image], strict=True):
            target[batch_i, start:start+len(part)] = torch.as_tensor(part.astype(np.int64))
            start += count
    return target, width


def work(arm, positions):
    paid = int(sum(positions))
    coarse = int(positions[0]) if arm == "hybrid" else 0
    return paid*15984+144*(256*coarse+512*(paid-coarse))


def account(arm, rows):
    sizes = np.asarray([[len(part) for part in row] for row in rows])
    pairs = list(islice(lift.batches(SEED, len(rows)), 243))
    observed = np.stack([2*np.maximum(sizes[a], sizes[b]) for a, b in pairs])
    active = np.stack([sizes[a]+sizes[b] for a, b in pairs])
    target, widths = actual_batch(rows, pairs[0])
    model = SegmentedEndpoint(arm == "hybrid")
    masked = target != -100
    corrupted = target.masked_fill(~masked, 0)
    with FlopCounterMode(display=False) as counter:
        outputs = model.readouts(corrupted, torch.tensor([.25, .75]), masked, widths[0])
        targets = target.split([t.shape[-1] for t in outputs], dim=1)
        total = sum(F.cross_entropy(t, u, reduction="sum") for t, u in zip(outputs, targets, strict=True))
        (total/masked.count_nonzero()).backward()
    assert counter.get_total_flops() == work(arm, observed[0])
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    # The same valid classes, features and mask give the same loss if PAD IDs are changed.
    with torch.no_grad():
        replay = model.readouts(corrupted.masked_fill(~masked, 99), torch.tensor([.25, .75]), masked, widths[0])
        for a, b in zip(outputs, replay, strict=True):
            torch.testing.assert_close(a, b, atol=0, rtol=0)
    budget = CompleteBudget(2**38)
    for a, b in lift.batches(SEED, len(rows)):
        value = work(arm, 2*np.maximum(sizes[a], sizes[b]))
        if not budget.fits_closer(value):
            break
        budget.commit(value)
    budget.check()
    paid = observed.sum(0)
    return {"fixed_updates": 243, "paid_by_band": paid.tolist(), "active_by_band": active.sum(0).tolist(),
            "per_update_paid_by_band": observed.tolist(), "backbone_flop": int(paid.sum()*15984),
            "head_flop": work(arm, paid)-int(paid.sum()*15984), "flop": work(arm, paid),
            "model_parameters": sum(p.numel() for p in model.parameters()), "equal_updates": budget.steps,
            "equal_flop": budget.total, "probe_shapes": [list(x.shape) for x in outputs],
            "probe_flop": counter.get_total_flops()}


def endpoint(scores, words, size, seed):
    widths = np.asarray(list(map(len, words)))
    logp, masses, levels, _ = exact.prepare(scores, widths, len(scores))
    delta = size-len(scores)*int(levels[0])
    shift = levels-levels[0]
    grid = exact.suffix(masses, shift, delta)
    result = exact.exact_sample(logp, widths-levels[0], grid, delta, seed)
    assert widths[result].sum() == size
    work_items = len(scores)*sum(max(0, delta+1-int(w)) for w in shift)
    return result, work_items, grid.nbytes, float(-grid[0,delta])


def roundtrip(arm, row, words):
    data = b"".join(expand(ids, words[g], size) for ids, g, size in zip(
        row, groups(arm), geometry(arm), strict=True))
    rgb = lift.decode_layout(np.frombuffer(data, dtype=np.uint8), "band")
    assert lift.lifted(rgb).tobytes() == data
    return rgb


@torch.inference_mode()
def generate(arm, folder, words, prior):
    torch.manual_seed(SEED)
    model = SegmentedEndpoint(arm == "hybrid").eval()
    counts = np.random.default_rng(NOISE).integers(len(prior), size=8)
    logs, arrays = [], {}
    for i, k in enumerate(counts):
        sizes = list(map(int, prior[k]))
        classes = [len(words[g]) for g in groups(arm)]
        rng = torch.Generator().manual_seed(NOISE+100+i)
        state = torch.cat([torch.randint(c, (1, n), generator=rng) for n, c in zip(sizes, classes, strict=True)], dim=1)
        active = torch.ones_like(state, dtype=torch.bool)
        clock = perf_counter()
        for step in range(16):
            block = model.readouts(state, torch.tensor([step/16]), active, sizes[0])
            logits = [segment for head, heap in zip(block, ([sizes[0]], sizes[1:]) if arm == "hybrid" else (sizes,),
                                                     strict=True) for segment in head.split(heap, dim=2)]
            cursor = 0
            for n, matrix in zip(sizes, logits, strict=True):
                refresh = torch.rand(n, generator=rng) < 1/(16-step)
                score = matrix[0].T[refresh]
                if len(score):
                    state[0, cursor:cursor+n][refresh] = torch.multinomial(score.softmax(1), 1, generator=rng).view(-1)
                cursor += n
        model_s = perf_counter()-clock
        clock = perf_counter()
        row, windows, free_widths = [], [], []
        for j, (score, proposed, g, width) in enumerate(zip(logits, state[0].split(sizes), groups(arm),
                                                              geometry(arm), strict=True)):
            book = words[g]
            free = proposed.numpy().copy()
            free_widths.append(sum(len(book[idx]) for idx in free))
            if len(book) == 256:
                row.append(free)
                windows.append({"items": 0, "dp_bytes": 0, "nll": 0.0})
            else:
                ids, items, memory, nll = endpoint(score[0].T.numpy(), book, width, DP_SEED+100*i+j)
                row.append(ids)
                windows.append({"items": items, "dp_bytes": memory, "nll": nll})
        constraint_s = perf_counter()-clock
        clock = perf_counter()
        rgb = roundtrip(arm, row, words)
        file = folder/f"engineering-{i:02}.png"
        Image.fromarray(rgb).save(file)
        with Image.open(file) as opened:
            np.testing.assert_array_equal(np.asarray(opened), rgb)
        decode_s = perf_counter()-clock
        arrays[f"ids_{i:02}"] = np.concatenate(row).astype("<u2")
        arrays[f"rgb_{i:02}"] = rgb
        train_flop_equivalent = work(arm, sizes)
        assert train_flop_equivalent % 3 == 0
        logs.append({"index": int(k), "counts": sizes, "free_widths": free_widths, "free_legal": free_widths == list(geometry(arm)),
                     "sixteen_forward_and_refresh_s": model_s, "constraint_s": constraint_s, "rgb8_readback_s": decode_s,
                     "segments": windows, "max_dp_bytes": max(w["dp_bytes"] for w in windows),
                     "sixteen_conv_inference_flop": 16*(train_flop_equivalent//3),
                     "terminal_logits_bytes": 4*sum(n*c for n, c in zip(sizes, classes, strict=True)),
                     "rgb_sha256": lift.hash_array(rgb), "png_sha256": lift.sha(file)})
    np.savez_compressed(folder/"generated.npz", **arrays)
    return logs


def eval_dev(out):
    lift.resource()
    lock = lift.read(out/"fit-lock.json")
    assert not lock["dev_pixels_read"] and all(lift.sha(Path(p)) == h for p, h in lock["assets"].items())
    with np.load(lift.SOURCE/"inputs.npz", allow_pickle=False) as source:
        pixels = source["reference"]
    assert list(map(lift.hash_array, pixels)) == lock["dev"]
    coefficients = np.stack([lift.lifted(x) for x in pixels])
    dev = {}
    evidence = {}
    pairs = list(islice(lift.batches(SEED, len(pixels)), 10))
    with np.load(out/"fit-streams.npz", allow_pickle=False) as fit_data:
        for arm in ARMS:
            folder = out/arm
            side = (folder/"side.bin").read_bytes()
            prior = (folder/"prior-u16.bin").read_bytes()
            assert sha256(side).hexdigest() == lock["arms"][arm]["side_sha256"]
            assert sha256(prior).hexdigest() == lock["arms"][arm]["prior_sha256"]
            model, words = read_side(side, arm)
            rows = encode_rows(arm, coefficients, lift.table(out/("full512.json" if arm == "full512" else "detail512.json")))
            pack_rows(dev, arm, rows)
            frames = [physical_frame(arm, row, rgb, folder/f"dev-{i:02}.bin", side, model, words)
                      for i, (row, rgb) in enumerate(zip(rows, pixels, strict=True))]
            clip = (folder/"dev-00.bin").read_bytes()
            bad = (clip[:-1], clip+b"\0", clip[:5]+b"\x02"+clip[6:])
            for blob in bad:
                try:
                    read_frame(arm, blob, side, model, words)
                except ValueError:
                    continue
                raise AssertionError("An invalid frame was accepted")
            band = 1 if arm == "hybrid" else 0
            first_group = groups(arm)[band]
            first_size = geometry(arm)[band]
            if arm != "full512":
                whole_right_local_wrong = [np.zeros(n, dtype=np.int64) for n in geometry(arm)]
                whole_right_local_wrong[0] = whole_right_local_wrong[0][:-1]
                whole_right_local_wrong[1] = np.r_[whole_right_local_wrong[1], 0]
                try:
                    roundtrip(arm, whole_right_local_wrong, words)
                except ValueError:
                    pass
                else:
                    raise AssertionError("Correct total passed wrong local geometry")
            if len(words[first_group]) != 256:
                try:
                    endpoint(np.zeros((1, 512)), words[first_group], first_size, NOISE)
                except ValueError:
                    pass
                else:
                    raise AssertionError("Impossible one-slot frame accepted")
            fit_rows = unzip_rows(fit_data, arm)
            distribution = fit_data[arm+"_counts"]
            assert prior == distribution.tobytes()
            positions = np.stack([2*np.maximum(dev[arm+"_counts"][a], dev[arm+"_counts"][b]) for a, b in pairs])
            evidence[arm] = {"frames": frames, "frame_bytes": sum(r["bytes"] for r in frames),
                "frame_payload_bytes": sum(r["payload_bytes"] for r in frames),
                "shared_bytes": sum(r["bytes"] for r in frames)+len(side),
                "nll_bpb": sum(r["nll_bits"] for r in frames)/(len(pixels)*3072),
                "dev_B2_by_band": positions.sum(0).tolist(), "dev_paid": int(positions.sum()),
                "account": account(arm, fit_rows), "generated": generate(arm, folder, words, distribution),
                "negative_frames": 3, "rejects_wrong_band_with_correct_total": arm != "full512",
                "zero_support_rejected": len(words[first_group]) != 256}
            print(arm, evidence[arm]["shared_bytes"], evidence[arm]["account"]["flop"], flush=True)
        for role in (fit_data, dev):
            a, b = (unzip_rows(role, x) for x in ("seg512", "hybrid"))
            for u, v in zip(a, b, strict=True):
                for d, e in zip(u[1:], v[1:], strict=True):
                    np.testing.assert_array_equal(d, e)
    np.savez_compressed(out/"dev-streams.npz", **dev)
    old = lift.read(PARENT/"primary.json")
    anchors = {a: {"fit_native": old["arms"][a]["native"], "dev_paid": old["arms"][a]["dev_B2_paid"],
                   "payload_bytes": sum(r["payload_bytes"] for r in old["arms"][a]["images"]),
                   "frame_bytes": sum(r["file_bytes"] for r in old["arms"][a]["images"]),
                   "side_bytes": old["arms"][a]["side"]["file_bytes"]}
               for a in ("band-bpe", "band-byte", "med")}
    for target in evidence.values():
        rows = target["generated"]
        target["generation_summary"] = {"legal": len(rows), "attempted": 8, "free_legal": sum(r["free_legal"] for r in rows),
            "dp_items": sum(w["items"] for r in rows for w in r["segments"]),
            "max_dp_bytes": max(r["max_dp_bytes"] for r in rows),
            "inference_conv_flop": sum(r["sixteen_conv_inference_flop"] for r in rows)}
    main, base = (evidence[a] for a in ("hybrid", "full512"))
    gm, gb = (a["generation_summary"] for a in (main, base))
    savings = float(np.median([1-(x["constraint_s"]+x["rgb8_readback_s"])/(y["constraint_s"]+y["rgb8_readback_s"])
                   for x, y in zip(main["generated"], base["generated"], strict=True)]))
    gate = {"shared_noninferiority": main["shared_bytes"] <= 1.01*base["shared_bytes"] and main["nll_bpb"] <= base["nll_bpb"]+.05,
            "training_saving": main["account"]["flop"] <= .95*base["account"]["flop"] and main["account"]["flop"] <= anchors["med"]["fit_native"]["conv_flop"],
            "decoding_work": gm["dp_items"] <= .8*gb["dp_items"] and savings > 0 and gm["inference_conv_flop"] <= gb["inference_conv_flop"],
            "legal": gm["legal"] == gm["attempted"]}
    lift.save_json(out/"report.json", {"arms": evidence, "anchors_old_framing": anchors, "gates": gate,
        "decision": "nominate" if all(gate.values()) else "stop", "median_paired_constraint_rgb8_saving": savings,
        "fit_lock_sha256": lift.sha(out/"fit-lock.json"), "formal_or_sealed_read": False})
    print("decision", gate, flush=True)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("phase", choices=("fit", "eval"))
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    {"fit": fit, "eval": eval_dev}[args.phase](args.out)
