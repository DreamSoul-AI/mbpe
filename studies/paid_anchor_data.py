"""Extract one model-visible raw value from the existing direct BPE prefix."""

import argparse
from pathlib import Path

import numpy as np

import generic_window_data as generic
import raw_bpe_factor_data as direct
import raw_bpe_factor_eval as archive


RUN = Path("tmp/2026-11-30-single-anchor")
DATA = direct.DATA
ARMS = ("above", "foil")
WINDOW, TAIL, BATCH, PAD = direct.WINDOW, direct.TAIL, direct.BATCH, direct.PAD


def public_addresses(ctx):
    indexes = np.arange(len(ctx.rows))
    earlier_row = np.maximum(ctx.rows - 1, 0)
    above = ctx.coordinates[ctx.channels, earlier_row, ctx.cols]
    foil = ctx.coordinates[ctx.channels, earlier_row, ctx.cols ^ 1]
    both = ((ctx.rows > 0) & (above >= indexes - WINDOW) & (above < indexes - TAIL)
            & (foil >= indexes - WINDOW) & (foil < indexes - TAIL))
    if not np.all(above[both] != foil[both]):
        raise ValueError("The comparison source must have a different physical coordinate")
    return {"above": np.where(both, above, -1), "foil": np.where(both, foil, -1)}


def word_bytes(ctx):
    words = direct.exact_words(ctx.dictionary)
    table = np.full((PAD + 1, max(map(len, words.values()))), 256, dtype=np.uint16)
    for token, word in words.items():
        table[token, :len(word)] = np.frombuffer(word, dtype=np.uint8)
    return table


def read_anchors(ids, cuts, addresses, widths, words):
    if (cuts.ndim != 1 or cuts.dtype.kind not in "iu" or np.any((cuts < WINDOW) | (cuts >= len(addresses["above"])))
            or ids.shape != (len(cuts), WINDOW) or ids.dtype.kind not in "iu" or np.any((ids < 0) | (ids > PAD))):
        raise ValueError("The fixed-window packet is malformed")
    span = widths[ids]
    if np.any((span == 0) != (ids == PAD)) or np.any((ids != PAD) & (words[ids, 0] >= 256)):
        raise ValueError("Every actual word must have a registered expansion")
    counts = (ids != PAD).sum(1)
    if np.any((ids != PAD) != (np.arange(WINDOW)[None, :] < counts[:, None])):
        raise ValueError("Padding must trail the direct BPE and the literal tail")
    ends = np.cumsum(span, axis=1, dtype=np.int16)
    if np.any(ends[:, -1] != WINDOW) or np.any(counts <= TAIL):
        raise ValueError("The input did not expand to the declared 192 observed bytes")
    i = np.arange(len(ids))
    if not np.all(ends[i, counts - TAIL - 1] == WINDOW - TAIL):
        raise ValueError("The earlier words do not terminate at the literal-tail boundary")
    final = ids[i[:, None], (counts - TAIL)[:, None] + np.arange(TAIL)]
    if np.any(final >= 256):
        raise ValueError("The common 96-byte literal tail contains a nonliteral token")
    starts = ends - span
    result = {}
    for arm in ARMS:
        loc = addresses[arm][cuts]
        active = loc >= 0
        original_offset = loc - (cuts - WINDOW)
        if np.any(active & ((original_offset < 0) | (original_offset >= WINDOW - TAIL))):
            raise ValueError("A requested auxiliary value is outside the observed early segment")
        owners = (starts <= original_offset[:, None]) & (original_offset[:, None] < ends)
        if np.any(owners[active].sum(1) != 1):
            raise ValueError("A read coordinate must correspond to exactly one actual word")
        slot = owners.argmax(1)
        within = (original_offset - starts[i, slot]).clip(0, words.shape[1] - 1)
        raw = words[ids[i, slot], within]
        if np.any(raw[active] >= 256):
            raise ValueError("The word lookup did not return an exact raw byte")
        result[arm] = np.where(active, raw, PAD).astype(np.uint16)
        result[f"{arm}_span"] = np.where(active, span[i, slot], 0).astype(np.int16)
        result[f"{arm}_offset"] = np.where(active, within, -1).astype(np.int16)
        result[f"{arm}_owner"] = np.where(active, slot, -1).astype(np.int16)
    if not np.array_equal(result["above"] == PAD, result["foil"] == PAD):
        raise ValueError("Both treatments must expose exactly the same availability")
    return result


def paid_from_stream(ids, available):
    base = generic.positions(ids)
    total = base["paid"] + len(ids)
    return dict(**base, with_anchor=total, paid_anchor_positions=len(ids), active_anchor_positions=int(available.sum()),
                with_anchor_nominal_bf16_bytes=384 * total)


def auxiliary(ctx, ids, meta):
    geometry, lookup, widths = public_addresses(ctx), word_bytes(ctx), ctx.widths()
    pieces = [read_anchors(ids[start:start + DATA.CHUNK], meta["cuts"][start:start + DATA.CHUNK], geometry, widths, lookup)
              for start in range(0, len(ids), DATA.CHUNK)]
    info = {key: np.concatenate([block[key] for block in pieces]) for key in pieces[0]}
    if "cross" in meta:
        np.testing.assert_array_equal(info["above"] != PAD, meta["cross"])
    return info


def prefix_check(ctx, packet, geometry, info, imgs):
    counts = packet["lengths"].reshape(-1, BATCH).max(1)
    pick = np.unique(counts, return_index=True)[1]
    sample = (pick[:, None] * BATCH + np.arange(BATCH)).flatten()
    rows, cuts = packet["rows"][sample], packet["cuts"][sample]
    actual = imgs[rows].copy()
    axis = np.arange(actual.shape[1])[None, :]
    actual[(axis < (cuts - WINDOW)[:, None]) | (axis >= cuts[:, None])] ^= np.uint8(255)
    recut, length = direct.pack(ctx.dictionary, direct.CODECS.windows(actual, np.arange(len(cuts)), cuts))
    np.testing.assert_array_equal(recut, packet["ids"][sample])
    np.testing.assert_array_equal(length, packet["lengths"][sample])
    decoded = read_anchors(recut, cuts, geometry, ctx.widths(), word_bytes(ctx))
    for name, value in decoded.items():
        np.testing.assert_array_equal(value, info[name][sample])
    return len(sample)


def token_mutation_checks(ctx, packet, geometry, info):
    content = direct.exact_words(ctx.dictionary)
    tables = word_bytes(ctx)
    widths = ctx.widths()
    result = {}
    for arm in ARMS:
        sample = np.flatnonzero(info[arm] != PAD)[:512]
        for index in sample:
            row = packet["ids"][index:index + 1].copy()
            col, within = (int(info[f"{arm}_{label}"][index]) for label in ("owner", "offset"))
            previous = content[int(row[0, col])]
            available = next(((code, word) for code, word in content.items()
                              if len(word) == len(previous) and word[within] != previous[within]), None)
            if available is None:
                continue
            code, word = available
            row[0, col] = code
            probe = read_anchors(row, packet["cuts"][index:index + 1], geometry, widths, tables)
            assert probe[arm].item() == word[within] != info[arm][index]
            result[arm] = dict(witness_row=int(index), owner=col, original_word=previous.hex(), replacement=word.hex())
            break
        if arm not in result:
            raise ValueError("The word-local replacement could not distinguish a true read from a cached value")
    return result


def prepare(run, source):
    run.mkdir(parents=True, exist_ok=True)
    if (run / "inputs.json").exists():
        raise FileExistsError(run / "inputs.json")
    old_gate, _, ancestor = direct.checked(source)
    reference, protocol, _ = generic.source(ancestor)
    manifest_path = source / "artifact-sha256.json"
    dump = DATA.files.read(manifest_path)
    archive.owned(source / "inputs.json", dump)
    summary = {}
    for name in DATA.DATASETS:
        ctx = direct.context(source, name, old_gate)
        geometry = public_addresses(ctx)
        for role in direct.ROLES:
            key = f"{name}-{role}"
            packet = direct.case(source, name, role, old_gate)
            read = auxiliary(ctx, packet["ids"], packet)
            raw, meta = generic.prior.frozen_inputs(name, role, reference, protocol)
            for field in meta:
                np.testing.assert_array_equal(packet[field], meta[field])
            rows, cuts = packet["rows"], packet["cuts"]
            selected = read["above"] != PAD
            for arm in ARMS:
                np.testing.assert_array_equal(read[arm][selected], raw[rows[selected], geometry[arm][cuts[selected]]])
                assert np.all(read[arm][~selected] == PAD)
            future = prefix_check(ctx, packet, geometry, read, raw)
            mutation = token_mutation_checks(ctx, packet, geometry, read)
            path = run / f"{key}.npz"
            DATA.write_arrays(path, **{field: packet[field] for field in meta}, **read)
            summary[key] = dict(file_sha256=DATA.digest(path), direct_packet_sha256=old_gate["boards"][key]["sha256"],
                                positions=paid_from_stream(packet["ids"], selected), future_test_targets=future,
                                token_mutation=mutation, equal_valid_values=int((selected & (read["above"] == read["foil"])).sum()))
            print(key, summary[key]["positions"], flush=True)
    DATA.files.save(run / "inputs.json", dict(source=source.resolve().as_posix(), old_gate_sha256=DATA.digest(source / "inputs.json"),
                    old_manifest_sha256=DATA.digest(manifest_path), arms=ARMS, boards=summary, utc=DATA.files.utc()))


def checked(run):
    gate = DATA.files.read(run / "inputs.json")
    source = Path(gate["source"])
    DATA.check_path(source / "inputs.json", gate["old_gate_sha256"])
    manifest = DATA.files.read(DATA.check_path(source / "artifact-sha256.json", gate["old_manifest_sha256"]))
    old_gate, old, legacy = direct.checked(source)
    return gate, source, old_gate, old, legacy, manifest


def read_case(run, name, role, gate, source, old_gate):
    raw = direct.case(source, name, role, old_gate)
    rec = gate["boards"][f"{name}-{role}"]
    if old_gate["boards"][f"{name}-{role}"]["sha256"] != rec["direct_packet_sha256"]:
        raise ValueError("The paid anchors no longer refer to the same direct BPE stream")
    p = DATA.check_path(run / f"{name}-{role}.npz", rec["file_sha256"])
    with np.load(p, allow_pickle=False) as bundle:
        side = {key: bundle[key] for key in bundle.files}
    for key in set(side) & set(raw):
        np.testing.assert_array_equal(side[key], raw[key])
    return raw, side


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=RUN)
    parser.add_argument("--source", type=Path, default=direct.RUN)
    args = parser.parse_args()
    generic.prior.HISTORY.configure_cpu()
    prepare(args.run, args.source)
