"""Train only the missing arms of the preregistered KMNIST window factorial."""

import argparse
from datetime import datetime, timezone
from pathlib import Path
import time

import numpy as np
import psutil
from tokenizers import Tokenizer
import torch
from torch.nn.functional import nll_loss

import independent_window_source as source
import independent_window_study as prior
import mnist_window_vocab_attribution as vocab


RUN = Path("tmp/2026-12-01-kmnist-factor")
OLDER = source.RUN
DIRECT = Path("tmp/2026-11-30-raw-bpe-factor/cifar-raw-bpe.json")
DIRECT_SHA = "c1d9cbb434316bda98582a06342d554b80b48b9831f0ba18253df5ff91859dde"
REFERENCE = prior.reference
CODECS = prior.CODECS
WINDOW, TAIL, BATCH, TILE = prior.WINDOW, prior.TAIL, prior.BATCH, prior.TILE
SEEDS, STEPS = prior.SEEDS, prior.STEPS
ARMS = ("raw", "left", "direct", "diff")
NEW = ("left", "direct")
KEYS = ("rows", "pixels", "cuts", "labels")
ROLES = ("dev", *(f"fit-{seed}" for seed in SEEDS))


def dictionaries():
    if source.digest(DIRECT) != DIRECT_SHA:
        raise ValueError("The fixed direct CIFAR vocabulary changed")
    direct = vocab.native_codec(Tokenizer.from_file(str(DIRECT)), 1024)
    return {"raw": None, "left": vocab.singleton(), "direct": direct, "diff": REFERENCE.vocab()}


def dependencies(arm, geometry):
    return tuple(np.full_like(table, -1) for table in geometry) if arm == "direct" else geometry


def model_for(arm, seed, dictionary):
    model = REFERENCE.GrayReadout("raw" if arm == "raw" else "diff", TILE, dictionary, seed)
    if arm == "direct":
        model.terms = torch.arange(TAIL, dtype=torch.int16).view(1, TAIL, 1).expand(CODECS.GRID, -1, -1)
    return model


def rebuild(raw, arm, dictionary, geometry):
    return raw if arm == "raw" else vocab.encode(raw, arm, dictionary, dependencies(arm, geometry))


def verify_spans(packet, original, arm, dictionary, geometry):
    ids, lengths, cuts = (packet[key] for key in ("ids", "lengths", "cuts"))
    if arm == "raw":
        np.testing.assert_array_equal(ids, original)
        return {"literal_tail": len(ids)*TAIL, "early_merged_words": 0, "max_span": 1}
    strings = []
    merged, widest = 0, 1
    for row, length, raw in zip(ids, lengths, original, strict=True):
        assert np.all(row[length:] == CODECS.PAD)
        np.testing.assert_array_equal(row[length-TAIL:length], raw[-TAIL:])
        words = [dictionary.words[int(token)] for token in row[:length-TAIL]]
        value = b"".join(words)
        assert len(value) == TAIL
        strings.append(value)
        spans = [len(word) for word in words]
        merged += sum(span > 1 for span in spans)
        widest = max(widest, max(spans))
    decoded = np.frombuffer(b"".join(strings), dtype=np.uint8).reshape(-1, TAIL)
    # Independently recover the grayscale value at each scan rank.
    left, green = dependencies(arm, geometry)
    assert (green[cuts] == -1).all()
    values = decoded.copy()
    for j, parent in enumerate(left[cuts].T):
        assert (parent < j).all()
        present = parent >= 0
        values[present, j] += values[present, parent[present]]
    np.testing.assert_array_equal(values, original[:, :TAIL])
    return {"literal_tail": len(ids)*TAIL, "early_merged_words": merged, "max_span": widest}


@torch.no_grad()
def dev_proof(boards, images, codecs, geometry, taps):
    raw = boards["raw"]
    rows, cuts = raw["rows"], raw["cuts"]
    index = np.arange(REFERENCE.PIXELS)
    hidden = (index < cuts[:, None]-WINDOW) | (index >= cuts[:, None])
    altered = images[rows] ^ np.where(hidden, 255, 0).astype(np.uint8)
    other = REFERENCE.visible(altered, np.arange(len(cuts)), cuts)
    np.testing.assert_array_equal(altered[np.arange(len(cuts)), cuts], 255-raw["labels"])
    expected = images[rows[:, None], taps[cuts].clip(0, len(index)-1)].astype(np.int64)
    expected[(taps[cuts] < cuts[:, None]-WINDOW) | (taps[cuts] >= cuts[:, None])] = REFERENCE.history.MASK
    for arm, board in boards.items():
        changed = rebuild({**raw, "ids": other.astype(np.uint16)}, arm, codecs[arm], geometry)
        np.testing.assert_array_equal(changed["ids"], board["ids"])
        np.testing.assert_array_equal(changed["lengths"], board["lengths"])
        model = model_for(arm, SEEDS[0], codecs[arm])
        for start in range(0, len(rows), BATCH):
            ids, _, cut, _ = prior.WINDOW_STUDY.tensor_batch(board, start)
            np.testing.assert_array_equal(model.tap_values(ids, cut).numpy(), expected[start:start+BATCH])
    return {"window_exterior_flips_per_arm": len(rows), "exact_tap_targets_per_arm": len(rows),
            "taps_per_target": expected.shape[1]}


def prepare(run):
    if (run / "protocol.json").exists():
        raise FileExistsError(run / "protocol.json")
    record = prior.record(OLDER)
    groups, roles = source.open_roles(OLDER, witness=OLDER / "independent-admission.json")
    if {role: len(entries) for role, entries in roles.items()} != {"train": 640, "dev": 120}:
        raise ValueError("Unexpected admitted KMNIST roster")
    archive = source.metadata(OLDER / "artifact-sha256.json")
    codecs = dictionaries()
    order, inverse, _, _, taps, _, geometry = REFERENCE.tiled(TILE)
    artifacts, accounts = {}, {}
    proof = None
    for role in ROLES:
        track = "dev" if role == "dev" else "train"
        images = groups[track][:, order]
        raw = prior.load_panel(OLDER, record, f"{role}-raw")
        rows, pixel, cut, label = (raw[key] for key in KEYS)
        np.testing.assert_array_equal(inverse.ravel()[pixel], cut)
        np.testing.assert_array_equal(images[rows, cut], label)
        np.testing.assert_array_equal(REFERENCE.visible(images, rows, cut), raw["ids"])
        boards = {}
        for arm in ARMS:
            packet = (prior.load_panel(OLDER, record, f"{role}-{arm}") if arm in ("raw", "diff")
                      else rebuild(raw, arm, codecs[arm], geometry))
            for key in KEYS:
                np.testing.assert_array_equal(packet[key], raw[key])
            span = verify_spans(packet, raw["ids"], arm, codecs[arm], geometry)
            if arm in NEW:
                path = run / f"{role}-{arm}.npz"
                prior.save_npz(path, **packet)
                artifacts[path.name] = source.digest(path)
            boards[arm] = packet
            accounts[f"{role}-{arm}"] = {
                **CODECS.position_account(packet["ids"], packet["lengths"], arm),
                **span, "shared_cut_int64": len(rows),
            }
        if role == "dev":
            proof = dev_proof(boards, images, codecs, geometry, taps)
        print(role, {arm: accounts[f"{role}-{arm}"]["actual_padded"] for arm in ARMS}, flush=True)
    old_files = [OLDER / f"{seed}-{arm}" / name for seed in SEEDS for arm in ("raw", "diff")
                 for name in ("init.pt", "model.pt", "fit.json", "scores.npz", "trace.npz")]
    for path in old_files:
        if source.digest(path) != archive[path.as_posix()]:
            raise ValueError(f"Archived comparison changed: {path}")
    source.write_json(run / "protocol.json", {
        "old_protocol": source.digest(OLDER / "protocol.json"),
        "old_artifacts": {path.as_posix(): archive[path.as_posix()] for path in old_files},
        "direct": DIRECT_SHA, "difference": record["vocabulary_sha256"],
        "packets": artifacts, "accounts": accounts, "dev_proof": proof,
        "source": "Matched frozen CIFAR fit corpus. KMNIST fitting only updates the AR head.",
        "steps": STEPS, "batch": BATCH, "seeds": SEEDS,
    })


def protocol_for(run):
    protocol = source.metadata(run / "protocol.json")
    if protocol["old_protocol"] != source.digest(OLDER / "protocol.json"):
        raise ValueError("Earlier schedule changed")
    if protocol["steps"] != STEPS or protocol["seeds"] != list(SEEDS) or protocol["batch"] != BATCH:
        raise ValueError("The frozen budget changed")
    prior.record(OLDER)
    return protocol


def checked_file(base, path, expected):
    if source.digest(base / path) != expected:
        raise ValueError(f"Registered artifact changed: {base / path}")
    return base / path


def load_panel(run, protocol, role, arm):
    name = f"{role}-{arm}.npz"
    if arm in NEW:
        return prior.read_npz(checked_file(run, name, protocol["packets"][name]))
    return prior.load_panel(OLDER, prior.record(OLDER), f"{role}-{arm}")


def old_file(protocol, seed, arm, name):
    path = OLDER / f"{seed}-{arm}" / name
    return checked_file(Path("."), path, protocol["old_artifacts"][path.as_posix()])


def fit(run, seed):
    protocol = protocol_for(run)
    codecs = dictionaries()
    initial = torch.load(old_file(protocol, seed, "raw", "init.pt"), weights_only=True)
    for arm in NEW:
        data = load_panel(run, protocol, f"fit-{seed}", arm)
        head = model_for(arm, seed, codecs[arm])
        assert head.state_dict().keys() == initial.keys()
        for key, value in head.state_dict().items():
            torch.testing.assert_close(value, initial[key], rtol=0, atol=0)
        path = run / f"{seed}-{arm}"
        path.mkdir()
        torch.save(head.state_dict(), path / "init.pt")
        optimizer = torch.optim.AdamW(head.parameters(), lr=.001)
        losses, paid, active = [], [], []
        began, begin = datetime.now(timezone.utc).isoformat(), time.perf_counter()
        for start in range(0, STEPS*BATCH, BATCH):
            ids, lengths, cuts, labels = prior.WINDOW_STUDY.tensor_batch(data, start)
            optimizer.zero_grad(set_to_none=True)
            loss = nll_loss(head(ids, cuts), labels)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite NLL for {seed}/{arm}/{start}")
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
            paid.append(ids.numel())
            active.append(int(lengths.sum()))
        assert {int(state["step"]) for state in optimizer.state.values()} == {STEPS}
        assert sum(paid) == protocol["accounts"][f"fit-{seed}-{arm}"]["actual_padded"]
        elapsed = time.perf_counter()-begin
        torch.save(head.state_dict(), path / "model.pt")
        prior.save_npz(path / "trace.npz", nll=np.asarray(losses), paid=np.asarray(paid), active=np.asarray(active))
        source.write_json(path / "fit.json", {
            "steps": STEPS, "targets": STEPS*BATCH, "positions": sum(paid), "effective": sum(active),
            "cut_positions": STEPS*BATCH, "start_utc": began, "elapsed_s": elapsed,
            "hashes": {f: source.digest(path / f) for f in ("init.pt", "model.pt", "trace.npz")},
        })
        print(seed, arm, STEPS, sum(paid), elapsed, losses[-1], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "fit"))
    parser.add_argument("--run", type=Path, default=RUN)
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument("--cpu", type=int, required=True)
    args = parser.parse_args()
    psutil.Process().cpu_affinity([args.cpu])
    REFERENCE.history.configure_cpu()
    torch.use_deterministic_algorithms(True)
    if args.stage == "prepare":
        prepare(args.run)
    elif args.seed is not None:
        fit(args.run, args.seed)
    else:
        parser.error("Fit requires a registered seed")


if __name__ == "__main__":
    main()
