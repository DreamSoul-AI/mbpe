"""Test 512 frequency merges with six-byte physical scan boundaries."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import psutil
import torch

import cifar10_discrete_fm_budget as flow
from cifar10_bpe80_prefix_cost import bill, probe
from cifar10_bpe_fit_exposure import table
from cifar10_fm_compute import CompleteBudget
from cifar10_fm_cost_ledger import batches, read, sha
from cifar10_lossless_vq_bpe import fit_vocab, scan, unscan
from rust_bpe_bytes import decode_rows, pack_text


PREFIX = Path("tmp/2026-12-02-cifar-bpe80-prefix/run")
TRAIN = Path("tmp/2026-12-04-cifar-dense512-pilot/gpu")
PREVIOUS = Path("tmp/2026-12-04-cifar-paid-bpe-subset/evaluated-r02")
GALLERY = Path("tmp/2026-12-04-cifar-codec-drift")
PLAN = Path("docs/计划 Plan/研究专题 Research Topics/CIFAR-10 生成 Scaling Law.md")
SIZE, SPAN, CLASSES = 3072, 6, 768
METRICS = ("same_pixel_edges", "horizontal_edges", "other_row_edges",
           "within_block_row_edges", "block_fold_edges", "band_wrap_edges",
           "crossing_tokens", "multi_pixel_tokens", "intact_rgb_pixels")


def save(path, document):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(document, stream, indent=2, allow_nan=False)


def digest(array):
    return sha256(array.tobytes()).hexdigest()


def codebook(path):
    codec, words, native_order, merges = table(path)
    known = {chr(256 + i) for i in range(256)}
    for left, right in merges:
        if left not in known or right not in known or left + right in known:
            raise ValueError("A merge violates dependency order")
        known.add(left + right)
    assert len(merges) == 512 and len(words) == CLASSES and known == set(codec.get_vocab())
    symbols = [left + right for left, right in merges]
    encoded = codec.encode_batch(symbols, add_special_tokens=False)
    assert all(row.ids == [codec.token_to_id(value)] for row, value in zip(encoded, symbols, strict=True))
    return codec, words, native_order


def rust_encode(book, raw, segment):
    codec, _, native_order = book
    packed = pack_text(raw.reshape(-1, segment), 256)
    reverse = np.argsort(native_order)
    encoded = [reverse[row.ids] for row in codec.encode_batch(packed, add_special_tokens=False)]
    count = SIZE // segment
    if segment != SIZE:
        restored = decode_rows(codec, [native_order[row] for row in encoded], segment, 256)
        np.testing.assert_array_equal(restored, raw.reshape(-1, segment))
    return [np.concatenate(encoded[i:i+count]) for i in range(0, len(encoded), count)]


def coordinates():
    y, x, channel = np.indices((32, 32, 3))
    coords = [scan(a.transpose(2, 0, 1)[None])[0] for a in (y, x, channel)]
    np.testing.assert_array_equal(unscan(coords[0]), y.transpose(2, 0, 1))
    same_pixel = (np.diff(coords[0]) == 0) & (np.diff(coords[1]) == 0)
    horizontal = (np.diff(coords[0]) == 0) & (np.diff(coords[1]) == 1)
    other_row = np.diff(coords[0]) != 0
    offsets = np.arange(1, SIZE)
    np.testing.assert_array_equal(other_row, offsets % SPAN == 0)
    np.testing.assert_array_equal(~other_row, same_pixel | horizontal)
    return same_pixel, horizontal, other_row, offsets


def geometry(widths, edges):
    ends = np.cumsum(widths)
    if ends[-1] != SIZE or widths.min() <= 0:
        raise ValueError("Token widths do not exactly cover the image")
    starts = ends - widths
    crossing = (ends - 1) // SPAN != starts // SPAN
    inside = np.ones(SIZE - 1, dtype=bool)
    inside[ends[:-1] - 1] = False
    same, horizontal, other, offsets = edges
    masks = (same, horizontal, other, offsets % 12 == 6,
             (offsets % 12 == 0) & (offsets % 192 != 0), offsets % 192 == 0)
    intact = inside[::3][:1024] & inside[1::3]
    out = [int((inside & mask).sum()) for mask in masks]
    assert sum(out[:3]) == SIZE - len(widths) and sum(out[3:6]) == out[2]
    return out + [int(crossing.sum()), int(((ends - 1) // 3 != starts // 3).sum()), int(intact.sum())]


def verify(book, rows, raw, identities, edges):
    codec, words, native_order = book
    np.testing.assert_array_equal(decode_rows(codec, [native_order[row] for row in rows], SIZE, 256), raw)
    widths = np.fromiter(map(len, words), dtype=np.int16)
    found, values = set(), []
    for row, identity in zip(rows, identities, strict=True):
        restored = np.frombuffer(b"".join(words[i] for i in row), dtype=np.uint8)
        assert digest(unscan(restored).transpose(1, 2, 0)) == identity
        values.append(geometry(widths[row], edges))
        found.update(map(int, row))
    return np.asarray(values, dtype=np.int32), sorted(found)


def account(model, lengths, groups):
    values = [lengths[group] for group in groups]
    widths = [int(batch.max()) for batch in values]
    paid = sum(width * len(batch) for width, batch in zip(widths, values, strict=True))
    active = sum(int(batch.sum()) for batch in values)
    unit = bill(model, 1)
    terms = {key: count * (paid // 2) for key, count in unit.items()}
    return {"batches": len(widths), "paid": paid, "active": active, "padding": paid - active,
            "image_mean": active / sum(map(len, values)), "width_mean": float(np.mean(widths)),
            "width_p95": float(np.quantile(widths, .95)), "width_max": max(widths),
            "flop_by_layer": terms, "conv_flop": sum(terms.values())}


def stop(model, lengths, power):
    ledger = CompleteBudget(2**power)
    unit = sum(bill(model, 1).values())
    for group in batches(flow.SEED, len(lengths)):
        work = unit * int(lengths[group].max())
        if not ledger.fits_closer(work):
            break
        ledger.commit(work)
    ledger.check()
    return {"updates": ledger.steps, "flop": ledger.total}


def run(out):
    out.mkdir(parents=True, exist_ok=False)
    fit, _, roles = flow.roles.image_roles(load_diagnostic=False)
    fit_ids, dev_ids = roles["fit"], roles["seen_diagnostic"]
    source = read(PREFIX / "report.json")
    assert source["fit"] == fit_ids and len(set(fit_ids + dev_ids)) == 100
    original, candidate = PREFIX / "prefix-512.json", out / "spatial-512.json"
    assert sha(original) == read(PREVIOUS / "final-report.json")["arms"]["frequency"]["vocab_sha256"]
    training = read(TRAIN / "training.json")
    checkpoint = Path(training["checkpoint"])
    assert sha(checkpoint) == training["checkpoint_sha256"]
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    assert state["binding"]["fit"] == fit_ids and state["binding"]["vocab_sha256"] == sha(original)
    real = np.asarray([step["fit_indices"] for step in state["state"]["trace"]])
    assert real.shape == (370, 2)
    with np.load(PREVIOUS / "lengths.npz", allow_pickle=False) as previous:
        np.testing.assert_array_equal(real, previous["actual_order"])
        later = previous["actual_later_order"].copy()
        np.testing.assert_array_equal(fit_ids, previous["fit"])
        np.testing.assert_array_equal(dev_ids, previous["development"])
    archived = PREFIX / "streams.npz"
    assert sha(archived) == source["streams_sha256"]
    with np.load(archived, allow_pickle=False) as archive:
        joined, old_lengths = archive["ids_512"], archive["lengths_512"]
        assert digest(joined) == source["arms"]["512"]["payload_sha256"]
        baseline_fit = np.split(joined, np.cumsum(old_lengths)[:-1])

    fit_start = perf_counter()
    fit_vocab(fit.reshape(-1, SPAN), candidate, budget=512)
    fit_seconds = perf_counter() - fit_start
    books = {"frequency": codebook(original), "spatial": codebook(candidate)}
    assert max(map(len, books["spatial"][1])) <= SPAN
    save(out / "fit-lock.json", {"fit": fit_ids, "expected_development": dev_ids,
                                "candidate_sha256": sha(candidate), "baseline_sha256": sha(original),
                                "schedule_sha256": training["checkpoint_sha256"], "plan_sha256": sha(PLAN),
                                "source_sha256": sha(Path(__file__)), "fit_vocab_seconds": fit_seconds,
                                "segment_bytes": SPAN, "fit_segments": fit.size // SPAN,
                                "development_read_at_lock": False, "classes": CLASSES, "merges": 512})

    gallery = read(GALLERY / "audit/independent.json")
    assert not gallery["formal_reference_images_read"] and not gallery["sealed_images_read"]
    assert read(GALLERY / "run/manifest.json")["ref_keys"] == gallery["independent_hwc_sha256"] == dev_ids
    dev_path = GALLERY / "run/panel.npz"
    assert sha(dev_path) == gallery["panel_sha256"]
    with np.load(dev_path, allow_pickle=False) as panel:
        truth, labels = panel["truth"], panel["labels"]
    assert [digest(image) for image in truth] == dev_ids
    np.testing.assert_array_equal(labels, np.repeat(np.arange(10), 2))
    dev = scan(truth.transpose(0, 3, 1, 2))
    edges = coordinates()
    torch.manual_seed(flow.SEED)
    model = flow.pilot.Endpoint(CLASSES)
    arms, packed = {}, {"fit": fit_ids, "dev": dev_ids, "labels": labels,
                        "actual_order": real, "actual_later_order": later}
    for name, book in books.items():
        segment = SIZE if name == "frequency" else SPAN
        fit_rows = baseline_fit if name == "frequency" else rust_encode(book, fit, segment)
        dev_rows = rust_encode(book, dev, segment)
        arm = {}
        for role, rows, raw, identity in (("fit", fit_rows, fit, fit_ids), ("dev", dev_rows, dev, dev_ids)):
            counts, used = verify(book, rows, raw, identity, edges)
            lengths = np.asarray(list(map(len, rows)), dtype=np.int32)
            packed.update({f"{name}_{role}_ids": np.concatenate(rows).astype("<u2"),
                           f"{name}_{role}_lengths": lengths, f"{name}_{role}_geometry": counts})
            arm[role] = {"images": len(rows), "native_isolated_merges": 512, "used_classes": len(used),
                         "unused_shared_ids": sorted(set(range(CLASSES)) - set(used)),
                         "per_image_mean": float(lengths.mean()),
                         "geometry": dict(zip(METRICS, map(int, counts.sum(0)), strict=True))}
        fit_lengths, dev_lengths = packed[f"{name}_fit_lengths"], packed[f"{name}_dev_lengths"]
        arm["fit_b2"] = account(model, fit_lengths, real)
        arm["later_b2"] = account(model, fit_lengths, later)
        arm["dev_batches"] = {str(b): account(model, dev_lengths,
                                             [np.arange(i, min(i+b, 20)) for i in range(0, 20, b)])
                              for b in (2, 4, 8)}
        arm["stops"] = {str(p): stop(model, fit_lengths, p) for p in (38, 40)}
        arm["probe"] = probe(model, fit_rows, real[0], CLASSES)
        model.zero_grad(set_to_none=True)
        arms[name] = arm

    base, new = arms["frequency"], arms["spatial"]
    assert base["fit_b2"]["paid"] == training["paid"]
    with np.load(PREVIOUS / "lengths.npz", allow_pickle=False) as previous:
        np.testing.assert_array_equal(packed["frequency_dev_lengths"], previous["dev_frequency"])
    fit_gap = new["fit_b2"]["paid"] / base["fit_b2"]["paid"] - 1
    dev_gap = new["dev_batches"]["2"]["paid"] / base["dev_batches"]["2"]["paid"] - 1
    rng = np.random.default_rng(291203506)
    sample = rng.integers(0, 2, size=(3999, 10, 2)) + 2 * np.arange(10)[None, :, None]
    def paired_cost(arm):
        return packed[f"{arm}_dev_lengths"][sample].max(2).sum(1)
    basic = (2*dev_gap - np.quantile(paired_cost("spatial")/paired_cost("frequency")-1,
                                     [.975, .025])).tolist()
    legal = [1, 2, 3, 1, 2, 3] + [1] * (SIZE - 12)
    illegal = [1, 2, 1, 3, 2, 3] + [1] * (SIZE - 12)
    assert len(legal) == len(illegal) and sum(legal) == sum(illegal) == SIZE
    assert geometry(np.asarray(legal), edges)[2] == 0 < geometry(np.asarray(illegal), edges)[2]
    gates = {"geometry": all(new[r]["geometry"]["other_row_edges"] == 0
                             < base[r]["geometry"]["other_row_edges"] for r in ("fit", "dev")),
             "fit_paid": fit_gap <= .005, "development_paid": dev_gap <= .005}
    with (out / "streams.npz").open("xb") as stream:
        np.savez_compressed(stream, **packed)
    save(out / "report.json", {"fit_lock_sha256": sha(out / "fit-lock.json"), "streams_sha256": sha(out / "streams.npz"),
                               "metrics": METRICS, "arms": arms, "fit_paid_increase": fit_gap,
                               "development_paid_increase": dev_gap, "development_paired_basic95": basic,
                               "advancement": all(gates.values()), "gates": gates,
                               "shared_geometry_positions": 0, "per_image_side_positions": 0,
                               "formal_or_sealed_read": False})
    print("Spatial BPE", gates, "fit and development paid increases", fit_gap, dev_gap, flush=True)


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--out", type=Path, required=True)
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    run(args.parse_args().out)
