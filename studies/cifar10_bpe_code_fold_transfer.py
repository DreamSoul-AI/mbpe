"""Test whether actual-byte BPE candidate rankings transfer to frozen internal folds."""

import argparse
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path
from time import perf_counter

import numpy as np
import psutil

from cifar10_bpe_code_selected import PRIOR, bill, exchange_grid, export, nomination, paid, pixels
from cifar10_bpe_conditional_code import (
    ARCHIVE, FRAME, REUSE, SIZE, coded, frame_decode, frame_encode, read, read_dictionary, save, sha, table,
)
from cifar10_bpe_physical_context import PhysicalModel, evaluate, verify_positions
from cifar10_mosaic_codecs import hash_array, offset_inverse


ROOT = Path("tmp/2026-12-10-cifar-code-fold-transfer")
MOTHERS = Path("tmp/2026-12-02-cifar-bpe-fit80/verified")
BASELINE = Path("tmp/2026-12-07-cifar-code-selected512")
RAW, CLASSES = 256, 768
HEAD_FLOP, OTHER_FLOP = 144, 15984


def now():
    return datetime.now(timezone.utc).isoformat()


def inputs():
    source = read(PRIOR / "protocol.json")
    roles = read(MOTHERS / "report.json")
    assert not source["formal_or_sealed_read"] and not roles["formal_reference_loaded"]
    assert sha(ARCHIVE / "trajectory.npz") == source["assets"]["archive"]
    fit = pixels("fit", source)
    rgb_hashes = [hash_array(offset_inverse(np.frombuffer(blob, dtype=np.uint8), 32, 32)) for blob in fit]
    by_hash = dict(zip(rgb_hashes, fit, strict=True))
    identities = roles["fit_identity"]
    assert len(by_hash) == len(set(identities)) == 80 and set(by_hash) == set(identities)
    held = []
    for fold in roles["folds"]:
        train, hold = fold["fit_indices"], fold["hold_indices"]
        assert len(train) == 60 and len(hold) == 20 and sorted(train + hold) == list(range(80))
        held.extend(hold)
    assert sorted(held) == list(range(80))
    return by_hash, identities, roles["folds"]


def old_result():
    lock_path = BASELINE / "fit/selection-lock.json"
    report_path = BASELINE / "dev/report.json"
    audit_path = BASELINE / "audit/frame_audit.json"
    report, audit = read(report_path), read(audit_path)
    assert report["selection_lock_sha256"] == audit["lock_sha256"] == sha(lock_path)
    assert not report["formal_or_sealed_read"] and not audit["sealed_or_formal_pixels_accessed"]
    return {"report_sha256": sha(report_path), "audit_sha256": sha(audit_path), "chosen": report["chosen_trial"],
            "bills": report["dev_bills"], "b2": report["dev_b2"], "passes_absolute_gate": report["promote"]}


def report_cost(result):
    order = np.arange(len(result["rows"])).reshape(-1, 2)
    summary = bill(result)
    side = summary["dictionary_bytes"] + summary["model_bytes"]
    summary["side_bytes"] = side
    summary["amortized_bytes_per_image"] = {
        str(n): summary["frame_bytes"] / len(result["rows"]) + side / n for n in REUSE
    }
    summary.update(paid(result, order))
    summary["conv_flop"] = (OTHER_FLOP + HEAD_FLOP * result["vocab"]) * summary["paid"]
    return summary


def fit_phase(out):
    start, started_utc = perf_counter(), now()
    by_hash, identities, folds = inputs()
    old = old_result()
    out.mkdir()
    (out / "frozen-plan.md").write_bytes((ROOT / "protocol.md").read_bytes())
    all_trials = []
    for index, fold in enumerate(folds):
        folder = out / f"fold-{index}"
        (folder / "tokenizers").mkdir(parents=True)
        mother = MOTHERS / f"fold-{index}-bpe.json"
        assert sha(mother) == fold["vocabulary_sha256"]
        train = [by_hash[identities[i]] for i in fold["fit_indices"]]
        target, parents, proxy, frequencies, nomination_receipt = nomination(train, table(mother))
        np.savez_compressed(folder / "nomination.npz", parents=parents, gain_bits=proxy, symbol_counts=frequencies)
        trials = {}
        grid = {"raw": (), **exchange_grid(target, parents)}
        for name, ranks in grid.items():
            loaded, rejected = None, []
            bindings = {}
            if name != "raw":
                vocab = folder / "tokenizers" / f"{name}.json"
                loaded, rejected = export(vocab, read(mother), ranks)
                assert len(loaded[1]) == CLASSES
                bindings[vocab.relative_to(out).as_posix()] = sha(vocab)
            trial = {"ranks": list(ranks), "unreachable_ranks": rejected, "assets": bindings}
            if not rejected:
                result = evaluate(folder / name, loaded, train, train)
                trial.update(fit=report_cost(result), rows=result["rows"])
                for fname in ("model.bin", "dictionary.bin", "stream.ac"):
                    asset = folder / name / fname
                    bindings[asset.relative_to(out).as_posix()] = sha(asset)
            trials[name] = trial
        assert "fit" in trials["frequency"]
        winner = min((k for k, v in trials.items() if k != "raw" and "fit" in v),
                     key=lambda k: (trials[k]["fit"]["standalone_bits"], k != "frequency", trials[k]["ranks"]))
        all_trials.append({"roles": fold, "winner": winner, "nomination": nomination_receipt, "candidates": trials})
        print(f"fit fold {index}: {winner}", flush=True)
    save(out / "fit-lock.json", {"started_utc": started_utc, "finished_utc": now(), "seconds": perf_counter()-start,
         "protocol_sha256": sha(out / "frozen-plan.md"), "source_sha256": sha(Path(__file__)), "old_result": old,
         "fit_identity": identities, "fold_source_sha256": sha(MOTHERS / "report.json"), "folds": all_trials,
         "hold_score_used_for_selection": False, "outer_dev_or_sealed_pixels_read": False})


def encode_hold(out, codes, fit_folder, originals):
    out.mkdir()
    dictionary = (fit_folder / "dictionary.bin").read_bytes()
    model_packet = (fit_folder / "model.bin").read_bytes()
    (out / "dictionary.bin").write_bytes(dictionary)
    (out / "model.bin").write_bytes(model_packet)
    words, _ = read_dictionary(dictionary)
    model = PhysicalModel.load(model_packet, words)
    if codes is not None:
        assert codes[1] == words
    sequences = coded(codes, originals)
    rows = []
    with (out / "stream.ac").open("wb") as output:
        for data, tokens in zip(originals, sequences, strict=True):
            context = verify_positions(model, tokens, words, data)
            frame, bits = frame_encode(tokens, model, data)
            output.write(frame)
            rows.append(model.score(tokens, context) | {"arith_bits_before_byte_pad": bits,
                        "payload_bytes": len(frame)-FRAME.size, "frame_bytes": len(frame)})
    stream = (out / "stream.ac").read_bytes()
    model = PhysicalModel.load((out / "model.bin").read_bytes(), words)
    for data, tokens, (recovered, decoded) in zip(originals, sequences, frame_decode(stream, model, words, SIZE), strict=True):
        assert recovered == data and decoded == tokens.tolist()
        verify_positions(model, np.array(decoded), words, recovered)
    return {"rows": rows, "stream_bytes": len(stream), "model_bytes": len(model_packet),
            "dictionary_bytes": len(dictionary), "vocab": len(words)}


def ranking(fit, hold, field):
    items = [name for name in hold if name != "raw"]
    totals = {"same": 0, "reversed": 0, "tied": 0}
    for a, b in combinations(items, 2):
        old = fit[a]["fit"][field] - fit[b]["fit"][field]
        new = hold[a]["bill"][field] - hold[b]["bill"][field]
        totals["tied" if old == 0 or new == 0 else "same" if (old < 0) == (new < 0) else "reversed"] += 1
    return totals


def hold_phase(out, digest):
    start, started_utc = perf_counter(), now()
    lock_file = out / "fit-lock.json"
    assert sha(lock_file) == digest
    lock = read(lock_file)
    assert lock["source_sha256"] == sha(Path(__file__))
    assert lock["protocol_sha256"] == sha(out / "frozen-plan.md") == sha(ROOT / "protocol.md")
    by_hash, identities, roles = inputs()
    assert lock["fit_identity"] == identities and lock["fold_source_sha256"] == sha(MOTHERS / "report.json")
    hold = out / "hold"
    hold.mkdir()
    results = []
    for index, (fold, role) in enumerate(zip(lock["folds"], roles, strict=True)):
        assert fold["roles"] == role
        for trial in fold["candidates"].values():
            for relative, expected in trial["assets"].items():
                assert sha(out / relative) == expected
        label = f"fold-{index}"
        (hold / label).mkdir()
        originals = [by_hash[identities[i]] for i in role["hold_indices"]]
        cells = {}
        for name, trial in fold["candidates"].items():
            if "fit" not in trial:
                continue
            loaded = None if name == "raw" else table(out / label / "tokenizers" / f"{name}.json")
            target = hold / label / name
            data = encode_hold(target, loaded, out / label / name, originals)
            cells[name] = {"bill": report_cost(data), "rows": data["rows"],
                           "stream_sha256": sha(target / "stream.ac")}
        raw_cost = cells["raw"]["bill"]["conv_flop"]
        for cell in cells.values():
            budget = cell["bill"]
            budget["max_classes_at_raw_cost"] = (raw_cost // budget["paid"] - OTHER_FLOP) // HEAD_FLOP
        winner = fold["winner"]
        fields = ("conditional_bits_per_original_byte", "frame_bytes", "standalone_bits", "active", "paid", "conv_flop")
        vs_freq = {f: cells[winner]["bill"][f] - cells["frequency"]["bill"][f] for f in fields}
        vs_raw = {f: cells[winner]["bill"][f] - cells["raw"]["bill"][f] for f in fields}
        both = all(vs_freq[f] < 0 for f in ("frame_bytes", "standalone_bits", "paid"))
        results.append({"fold": index, "winner": winner, "winner_minus_frequency": vs_freq, "winner_minus_raw": vs_raw,
                        "passes_relative_gate": both, "hold": cells, "rankings": {
                            f: ranking(fold["candidates"], cells, f) for f in ("standalone_bits", "frame_bytes", "paid")}})
        print(f"hold fold {index}: {winner}, {vs_freq}, joint gate {both}", flush=True)
    count = sum(row["passes_relative_gate"] for row in results)
    save(hold / "report.json", {"started_utc": started_utc, "finished_utc": now(), "seconds": perf_counter()-start,
         "fit_lock_sha256": digest, "folds": results, "passes_relative_gate": count, "needs_folds": 3,
         "old_result": lock["old_result"], "outer_dev_or_sealed_pixels_read": False, "generator_updates": 0})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase", choices=("fit", "hold"))
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--fit-lock-sha256")
    args = cli.parse_args()
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    if args.phase == "fit":
        fit_phase(args.out)
    elif args.fit_lock_sha256:
        hold_phase(args.out, args.fit_lock_sha256)
    else:
        cli.error("hold needs --fit-lock-sha256")
