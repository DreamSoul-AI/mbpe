"""The existing 192-byte image windows as two real token streams and a literal tail."""

import argparse
from pathlib import Path

import numpy as np

import fixed_position_long_input as prior


RUN = Path("tmp/2026-11-30-generic-head")
DATA = prior.data
WINDOW, TAIL, BATCH, PAD = prior.WINDOW, prior.TAIL, prior.BATCH, prior.PAD
BASE_ARMS = ("raw", "bpe", "tail")
META = (*DATA.KEYS, "cross", "strong")


def source(prior_run):
    gate = DATA.files.read(prior_run / "gate.json")
    location = Path(gate["source"])
    protocol_path = DATA.check_path(location / "protocol.json", gate["protocol_sha256"])
    return location, DATA.files.read(protocol_path), gate


def panel(prior_run, name, role, *, archive_gate=None):
    gate = archive_gate or DATA.files.read(prior_run / "gate.json")
    receipt = gate["cases"][f"{name}-{role}"]
    keys = DATA.KEYS if role != "dev" else META
    path = DATA.check_path(prior_run / f"{name}-{role}.npz", receipt["sha256"])
    with np.load(path, allow_pickle=False) as saved:
        metadata = {key: saved[key] for key in keys}
        raw, bpe, lengths = (saved[key] for key in ("raw-ids", "short-ids", "short-length"))
    return metadata, {"raw": raw, "bpe": bpe, "tail": raw[:, -TAIL:]}, lengths


def wide_bpe(ctx, observed, cuts):
    ids, counts, _ = ctx.kernel.block(observed, cuts)
    result = np.full((len(cuts), WINDOW), PAD, dtype=np.uint16)
    result[:, :ids.shape[1]] = ids
    return result, counts


def positions(stream):
    counts = (stream != PAD).sum(axis=1)
    widths = counts.reshape(-1, BATCH).max(1)
    return dict(targets=len(counts), active=int(counts.sum() + len(counts)),
                paid=int(BATCH * (widths + 1).sum()), min_width=int(widths.min()), max_width=int(widths.max()),
                nominal_bf16_bytes=int(384 * BATCH * (widths + 1).sum()))


def verify_role(name, role, prior_run, location, protocol, gate, ctx):
    images, reference = prior.frozen_inputs(name, role, location, protocol)
    meta, arms, counts = panel(prior_run, name, role, archive_gate=gate)
    for key in meta:
        np.testing.assert_array_equal(meta[key], reference[key])
    DATA.check_metadata(meta, images, len(counts), unique=role == "dev")
    widths = ctx.widths()
    for begin in range(0, len(counts), DATA.CHUNK):
        block = slice(begin, begin + DATA.CHUNK)
        rows, cuts = meta["rows"][block], meta["cuts"][block]
        observed = prior.CODECS.windows(images, rows, cuts)
        decoded, reach, length, _ = prior.decode(ctx, arms["bpe"][block], cuts, "short", widths)
        np.testing.assert_array_equal(arms["raw"][block], observed)
        np.testing.assert_array_equal(arms["tail"][block], observed[:, -TAIL:])
        np.testing.assert_array_equal(decoded[:, -WINDOW:], observed)
        np.testing.assert_array_equal(length, counts[block])
        assert not reach.any()

    # Digests bind the full prior proof, and replay samples each natural batch-width bucket.
    group_widths = counts.reshape(-1, BATCH).max(1)
    first = np.unique(group_widths, return_index=True)[1]
    offsets = (first[:, None] * BATCH + np.arange(BATCH)).flatten()
    rows, cuts = meta["rows"][offsets], meta["cuts"][offsets]
    original = images[rows].copy()
    axis = np.arange(original.shape[1])[None, :]
    invisible = (axis < (cuts - WINDOW)[:, None]) | (axis >= cuts[:, None])
    original[invisible] ^= np.uint8(255)
    changed = prior.CODECS.windows(original, np.arange(len(rows)), cuts)
    encoded, lengths = wide_bpe(ctx, changed, cuts)
    np.testing.assert_array_equal(changed, arms["raw"][offsets])
    np.testing.assert_array_equal(encoded, arms["bpe"][offsets])
    np.testing.assert_array_equal(lengths, counts[offsets])
    return dict(costs={arm: positions(stream) for arm, stream in arms.items()},
                future_and_outside_flips=len(rows), archive_sha256=gate["cases"][f"{name}-{role}"]["sha256"])


def freeze(run, prior_run):
    run.mkdir(exist_ok=True, parents=True)
    output = run / "inputs.json"
    if output.exists():
        raise FileExistsError(output)
    location, protocol, gate = source(prior_run)
    encoders = DATA.seal_encoders()
    cases = {}
    for name in DATA.DATASETS:
        ctx = prior.context(name)
        for role in ("dev", *(f"train-{seed}" for seed in DATA.SEEDS)):
            key = f"{name}-{role}"
            cases[key] = verify_role(name, role, prior_run, location, protocol, gate, ctx)
            print(key, cases[key]["costs"], flush=True)
    DATA.files.save(output, dict(prior_run=prior_run.resolve().as_posix(),
                                prior_gate_sha256=DATA.digest(prior_run / "gate.json"),
                                encoders=encoders, roles=cases, at_utc=DATA.files.utc()))


def qualified(run):
    record = DATA.files.read(run / "inputs.json")
    previous = Path(record["prior_run"])
    DATA.check_path(previous / "gate.json", record["prior_gate_sha256"])
    for path, sha in record["encoders"].items():
        DATA.check_path(Path(path), sha)
    return previous, record


def unmerged(ctx, raw, cuts, bpe):
    older = raw[:, :WINDOW - TAIL].astype(np.uint8)
    shifted = prior.CODECS.transform(older, cuts, *ctx.base_geometry)
    np.testing.assert_array_equal(prior.CODECS.restore(shifted, cuts, *ctx.base_geometry), older)
    literals = np.zeros(256, dtype=np.uint16)
    for token, word in ctx.dictionary.words.items():
        if len(word) == 1:
            literals[word[0]] = token
    if not np.all(literals >= 256):
        raise ValueError("The difference control must use the original singleton vocabulary")
    lengths = (bpe != PAD).sum(1) - TAIL
    for start in range(0, len(lengths), DATA.CHUNK):
        stop = start + DATA.CHUNK
        early = [row[:n] for row, n in zip(bpe[start:stop], lengths[start:stop], strict=True)]
        expanded = prior.CODECS.expand_all(early, ctx.dictionary.words, WINDOW - TAIL)
        np.testing.assert_array_equal(expanded, shifted[start:stop])
    return np.concatenate((literals[shifted], raw[:, -TAIL:]), axis=1)


def swapped(prior_run, name, metadata, streams):
    location, protocol, _ = source(prior_run)
    images, _ = prior.frozen_inputs(name, "dev", location, protocol)
    rows, cuts = metadata["rows"], metadata["cuts"]
    if len(images) % 2:
        raise ValueError("The public half-roster donor rule requires an even roster")
    donors = (rows + len(images) // 2) % len(images)
    older = prior.CODECS.windows(images, donors, cuts)[:, :WINDOW - TAIL]
    mixed = np.concatenate((older, streams["tail"]), axis=1).astype(np.uint8)
    ctx = prior.context(name)
    donor_bpe, _ = wide_bpe(ctx, mixed, cuts)
    decoded, reach, _, _ = prior.decode(ctx, donor_bpe, cuts, "short", ctx.widths())
    np.testing.assert_array_equal(decoded[:, -WINDOW:], mixed)
    assert not reach.any()
    return {"raw": mixed, "bpe": donor_bpe}, donors


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=RUN)
    parser.add_argument("--prior", type=Path, default=prior.RUN)
    args = parser.parse_args()
    prior.HISTORY.configure_cpu()
    freeze(args.run, args.prior)
