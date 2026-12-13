"""Verify public coordinate hints on the existing direct BPE token stream."""

import argparse
from pathlib import Path

import numpy as np

import generic_window_data as generic
import paid_anchor_data as geometry
import raw_bpe_factor_data as direct
import raw_bpe_factor_eval as archive


RUN = Path("tmp/2026-11-30-span-hint")
DATA = direct.DATA
ARMS = geometry.ARMS
WINDOW, TAIL, BATCH, PAD = direct.WINDOW, direct.TAIL, direct.BATCH, direct.PAD


def public_coordinates(ctx):
    result = geometry.public_addresses(ctx)
    if any(arr.max() > np.iinfo(np.int16).max for arr in result.values()):
        raise ValueError("The public address table exceeds its registered width")
    return {label: values.astype(np.int16) for label, values in result.items()}


def marked_words(ctx, ids, cuts, coordinates):
    if (cuts.ndim != 1 or cuts.dtype.kind not in "iu" or np.any((cuts < WINDOW) | (cuts >= len(ctx.rows)))
            or ids.shape != (len(cuts), WINDOW) or ids.dtype.kind not in "iu" or np.any((ids < 0) | (ids > PAD))):
        raise ValueError("Shapes and cuts must describe real windows")
    open_token = ids != PAD
    span = ctx.widths()[ids]
    lengths = open_token.sum(1)
    if np.any((span == 0) != (ids == PAD)) or np.any((ids >= 256) & (ids < direct.VOCAB.RESIDUAL_MERGE)):
        raise ValueError("The direct BPE packet contains an unregistered token")
    if np.any(open_token != (np.arange(WINDOW)[None, :] < lengths[:, None])) or np.any(lengths <= TAIL):
        raise ValueError("An early BPE segment and literal tail must precede padding")
    endings = span.cumsum(1, dtype=np.int16)
    indices = np.arange(len(ids))
    if np.any(endings[:, -1] != WINDOW) or np.any(endings[indices, lengths - TAIL - 1] != WINDOW - TAIL):
        raise ValueError("Existing tokens must reconstruct the registered 192-byte observation and 96-byte early fence")
    if np.any(ids[indices[:, None], (lengths - TAIL)[:, None] + np.arange(TAIL)] >= 256):
        raise ValueError("The final 96 observed bytes must remain literal")
    endings = endings + (cuts - WINDOW - 1)[:, None]
    starts = endings - span + 1
    selected = {}
    for arm in ARMS:
        loc = coordinates[arm][cuts]
        eligible = loc >= 0
        if np.any(eligible & ((loc < cuts - WINDOW) | (loc >= cuts - TAIL))):
            raise ValueError("A hint may refer only to the already seen early segment")
        members = eligible[:, None] & open_token & (loc[:, None] >= starts) & (loc[:, None] <= endings)
        if not np.array_equal(members.sum(1), eligible.astype(np.int64)):
            raise ValueError("Every eligible address must mark exactly one live word")
        selected[arm] = np.where(eligible, members.argmax(1), -1).astype(np.int16)
    if not np.array_equal(selected["above"] >= 0, selected["foil"] >= 0):
        raise ValueError("The two tags must have the same support")
    return selected


def witness(ctx, packet, coordinates):
    pieces = []
    for start in range(0, len(packet["rows"]), DATA.CHUNK):
        stop = start + DATA.CHUNK
        pieces.append(marked_words(ctx, packet["ids"][start:stop], packet["cuts"][start:stop], coordinates))
    out = {arm: np.concatenate([part[arm] for part in pieces]) for arm in ARMS}
    if "cross" in packet:
        np.testing.assert_array_equal(out["above"] >= 0, packet["cross"])
    return out


def evidence(packet, marks):
    active = marks["above"] >= 0
    prices = generic.positions(packet["ids"])
    return dict(positions=prices, supported=int(active.sum()), coincident=int((active & (marks["above"] == marks["foil"])).sum()),
                distinct=int((marks["above"] != marks["foil"]).sum()), absent=int((~active).sum()))


def prove_hidden(ctx, packet, marks, sources, coords):
    widths = packet["lengths"].reshape(-1, BATCH).max(1)
    use = np.unique(widths, return_index=True)[1] * BATCH
    take = (use[:, None] + np.arange(BATCH)).flatten()
    rows, cuts = packet["rows"][take], packet["cuts"][take]
    altered = sources[rows].copy()
    index = np.arange(altered.shape[1])[None, :]
    changed = (index < (cuts - WINDOW)[:, None]) | (index >= cuts[:, None])
    altered[changed] ^= np.uint8(255)
    seen = direct.CODECS.windows(altered, np.arange(len(take)), cuts)
    repacked, length = direct.pack(ctx.dictionary, seen)
    np.testing.assert_array_equal(repacked, packet["ids"][take])
    np.testing.assert_array_equal(length, packet["lengths"][take])
    retagged = marked_words(ctx, repacked, cuts, coords)
    for arm in ARMS:
        np.testing.assert_array_equal(retagged[arm], marks[arm][take])
    return len(take)


def prove_no_content_lookup(ctx, packet, marks, coords):
    buckets = {}
    for symbol, content in direct.exact_words(ctx.dictionary).items():
        group = buckets.setdefault(len(content), [])
        group.append(symbol)
    result = {}
    for arm in ARMS:
        for i in np.flatnonzero(marks[arm] >= 0)[:1024]:
            j = marks[arm][i]
            token = packet["ids"][i, j]
            width = ctx.widths()[token]
            similar = buckets[width]
            if len(similar) <= 1:
                continue
            other = similar[0] if similar[0] != token else similar[1]
            ids = packet["ids"][i:i + 1].copy()
            ids[0, j] = other
            tag = marked_words(ctx, ids, packet["cuts"][i:i + 1], coords)
            for name in ARMS:
                np.testing.assert_array_equal(tag[name], marks[name][i:i + 1])
            result[arm] = dict(target_index=int(i), word_slot=int(j), original_token=int(token), replacement=int(other), width=int(width))
            break
        if arm not in result:
            raise ValueError("No witness could distinguish geometry from token contents")
    return result


def prepare(run, source):
    run.mkdir(parents=True, exist_ok=True)
    if (run / "inputs.json").exists():
        raise FileExistsError(run / "inputs.json")
    old_gate, _, prior = direct.checked(source)
    ancestors, protocol, _ = generic.source(prior)
    manifest_path = source / "artifact-sha256.json"
    manifest = DATA.files.read(manifest_path)
    archive.owned(source / "inputs.json", manifest)
    out = {}
    for name in DATA.DATASETS:
        ctx = direct.context(source, name, old_gate)
        coords = public_coordinates(ctx)
        for role in direct.ROLES:
            packet = direct.case(source, name, role, old_gate)
            sources, metadata = generic.prior.frozen_inputs(name, role, ancestors, protocol)
            for key in metadata:
                np.testing.assert_array_equal(metadata[key], packet[key])
            # Decoding here proves the frozen boundary. These original values never enter any model input.
            words = direct.exact_words(ctx.dictionary)
            for begin in range(0, len(packet["rows"]), DATA.CHUNK):
                block = slice(begin, begin + DATA.CHUNK)
                expected = direct.CODECS.windows(sources, packet["rows"][block], packet["cuts"][block])
                np.testing.assert_array_equal(direct.decode(packet["ids"][block], packet["lengths"][block], words), expected)
            marks = witness(ctx, packet, coords)
            hidden = prove_hidden(ctx, packet, marks, sources, coords)
            changed = prove_no_content_lookup(ctx, packet, marks, coords)
            case = f"{name}-{role}"
            path = run / f"{case}-marks.npz"
            DATA.write_arrays(path, **metadata, **marks)
            out[case] = dict(file_sha256=DATA.digest(path), bpe_packet_sha256=old_gate["boards"][case]["sha256"],
                             **evidence(packet, marks), hidden_proof=hidden, content_replacement=changed,
                             address_bytes_per_arm=coords["above"].nbytes)
            print(case, out[case], flush=True)
    DATA.files.save(run / "inputs.json", dict(source=source.resolve().as_posix(), old_sha256=DATA.digest(source / "inputs.json"),
                    manifest_sha256=DATA.digest(manifest_path), boards=out, utc=DATA.files.utc()))


def checked(run):
    gate = DATA.files.read(run / "inputs.json")
    source = Path(gate["source"])
    DATA.check_path(source / "inputs.json", gate["old_sha256"])
    manifest = DATA.files.read(DATA.check_path(source / "artifact-sha256.json", gate["manifest_sha256"]))
    old_gate, generic_run, legacy = direct.checked(source)
    return gate, source, old_gate, generic_run, legacy, manifest


def read_case(run, name, role, gate, source, old_gate):
    raw = direct.case(source, name, role, old_gate)
    rec = gate["boards"][f"{name}-{role}"]
    if old_gate["boards"][f"{name}-{role}"]["sha256"] != rec["bpe_packet_sha256"]:
        raise ValueError("The witness no longer refers to the same direct BPE packet")
    witness_file = DATA.check_path(run / f"{name}-{role}-marks.npz", rec["file_sha256"])
    with np.load(witness_file, allow_pickle=False) as saved:
        marks = {arm: saved[arm] for arm in ARMS}
        for key in set(saved.files) & set(raw):
            np.testing.assert_array_equal(saved[key], raw[key])
    return raw, marks


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=RUN)
    parser.add_argument("--source", type=Path, default=direct.RUN)
    args = parser.parse_args()
    generic.prior.HISTORY.configure_cpu()
    prepare(args.run, args.source)
