"""Measure small-table reversible RGB differences at the dense flow cost crossing."""

import argparse
from itertools import islice
from pathlib import Path
from time import perf_counter

import numpy as np
import psutil
from tokenizers import __version__ as tokenizers_version
import torch

from cifar10_bpe80_prefix_cost import PARENT, TARGET, account, bill
import cifar10_discrete_fm_budget as flow
from cifar10_bpe_fit_exposure import guard, table
from cifar10_fm_cost_ledger import FROZEN, batches, read, sha
from cifar10_lossless_vq_bpe import fit_vocab, scan, unscan
from cifar10_rgb_bpe_pilot import image_sha
from color_template_codec import color_basis, inverse_color_basis
from rgb_input_codec import difference, restore_difference
from rust_bpe_bytes import pack_text


RULES = 256
UPDATES = 243
ARMS = {"raw": 0, "delta": 0, "raw_bpe": RULES, "delta_bpe": RULES}


def rust_rows(fitting, evaluated, path):
    start = perf_counter()
    fit_vocab(fitting, path, budget=RULES)
    fitted = perf_counter() - start
    tokenizer, words, order, merges = table(path)
    if len(merges) != RULES or len(words) != 256 + RULES:
        raise ValueError("Missing rules at frozen head width")
    remap = np.argsort(order)
    start = perf_counter()
    codes = [remap[row.ids] for row in tokenizer.encode_batch(
        pack_text(evaluated, 256), add_special_tokens=False,
    )]
    return codes, {"fit_wall_s": fitted, "encode_wall_s": perf_counter()-start,
                   "vocab_sha256": sha(path), "vocab_bytes": path.stat().st_size}


def restore_stream(rows, words, residual):
    for row in rows:
        if not row.size or row.max() >= len(words):
            raise ValueError("Token ID outside the shared table")
        decoded = b"".join(words[i] for i in row)
        if len(decoded) != 3072:
            raise ValueError("Expanded row length differs from the shared shape")
        image = unscan(np.frombuffer(decoded, dtype=np.uint8))
        if residual:
            image = inverse_color_basis(restore_difference(image))
        yield image


def read_streams(path, identities):
    rows = {}
    with np.load(path/"streams.npz", allow_pickle=False) as payload:
        for name, rules in ARMS.items():
            ids, lengths = payload[f"ids_{name}"], payload[f"lengths_{name}"]
            if (lengths.dtype != np.dtype("<u2") or ids.dtype != np.dtype("<u2")
                    or lengths.ndim != 1 or ids.ndim != 1
                    or len(lengths) != len(identities) or lengths.min() < 1
                    or int(lengths.sum()) != len(ids)):
                raise ValueError("Malformed image boundaries or token IDs")
            rows[name] = np.split(ids, np.cumsum(lengths)[:-1])
            words = table(path/f"{name.replace('_', '-')}.json")[1] if rules else [
                bytes([i]) for i in range(256)
            ]
            restored = restore_stream(rows[name], words, name.startswith("delta"))
            if [image_sha(image) for image in restored] != identities:
                raise ValueError(f"RGB8 hash mismatch in {name}")
    return rows


def prepare_panel(out, data, fit, report_rows, identities):
    out.mkdir()
    streams, tables = {}, {}
    for name, rules in ARMS.items():
        encoded = data["delta" if name.startswith("delta") else "raw"]
        if rules:
            selected, tables[name] = rust_rows(encoded[fit], encoded[report_rows],
                                              out/f"{name.replace('_', '-')}.json")
        else:
            selected = encoded[report_rows]
        streams[f"ids_{name}"] = np.concatenate(selected).astype("<u2")
        streams[f"lengths_{name}"] = np.asarray(list(map(len, selected)), dtype="<u2")
    np.savez(out/"streams.npz", **streams)
    rows = read_streams(out, [identities[i] for i in report_rows])
    return rows, {"tables": tables, "streams_sha256": sha(out/"streams.npz"),
                  "decoded_images_per_arm": len(report_rows)}


def hold_cost(rows, hold, schedule, per_position):
    by_id = dict(zip(hold, map(len, rows), strict=True))
    active = sum(by_id[a]+by_id[b] for a,b in schedule)
    paid = sum(2*max(by_id[a],by_id[b]) for a,b in schedule)
    parts = {layer: paid*amount for layer,amount in per_position.items()}
    return {"image_tokens": sum(by_id.values()), "active": active, "paid": paid, "padding": paid-active,
            "layer_flop": parts, "conv_flop": sum(parts.values())}


def run(out):
    frozen = read(FROZEN)
    prior = read(PARENT/"report.json")
    fit, _, roles = flow.roles.image_roles(load_diagnostic=False)
    identity = roles["fit"]
    guard(fit, identity, frozen)
    assert identity == prior["fit_identity"] and flow.SEED == frozen["seed"] == 291203
    panels = [{"fit": row["fit_indices"], "hold": row["hold_indices"]} for row in prior["folds"]]
    expected = list(range(80))
    for panel in panels:
        assert len(panel["fit"]) == 60 and len(panel["hold"]) == 20
        assert sorted(panel["fit"]+panel["hold"]) == expected
    assert len(panels) == 4 and sorted(i for panel in panels for i in panel["hold"]) == expected
    schedule = list(islice(batches(flow.SEED, 80), UPDATES))
    per_position = {rules: {layer: count//2 for layer,count in
                    bill(flow.pilot.Endpoint(256+rules), 1).items()} for rules in (0, RULES)}
    raw_cost, bpe_cost = [sum(parts.values()) for parts in per_position.values()]
    assert (raw_cost, bpe_cost) == (52848, 89712)
    ceiling = 2*((UPDATES*3072*raw_cost)//bpe_cost)
    protocol = {"fit": identity, "folds": panels, "scan": "RGB 2x2", "shape": [3,32,32],
                "delta": "G,R-G,B-G then modulo left difference with in-band x=0 anchors",
                "seed": flow.SEED, "schedule": schedule, "merge_rules": RULES, "target_flop": TARGET,
                "per_paid_position_flop": per_position, "main_paid_break_even": ceiling,
                "anchors_per_delta_image": 96, "additional_model_metadata_positions": 0,
                "archive_lengths_bytes_per_image": 2, "references_loaded": False}
    write = flow.roles.source.write_result
    write(out/"protocol.json", protocol)
    raw = np.stack([unscan(row) for row in fit])
    data = {"raw": fit, "delta": scan(np.stack([difference(color_basis(image)) for image in raw]))}
    assert np.array_equal(scan(raw), fit)
    rows, main = prepare_panel(out/"main", data, expected, expected, identity)
    main["arms"] = {name: account(rows[name], rules) for name,rules in ARMS.items()}
    assert main["arms"]["raw"]["paid"] == main["arms"]["delta"]["paid"] == UPDATES*2*3072
    folds = []
    for index, panel in enumerate(panels):
        keep, hold = panel["fit"], panel["hold"]
        rows, result = prepare_panel(out/f"fold-{index}", data, keep, hold, identity)
        picked = [pair for pair in schedule if all(i in hold for i in pair)]
        assert picked
        result.update(pairs=picked, paid_pair_image_count=len({i for pair in picked for i in pair}),
                      arms={name: hold_cost(rows[name], hold, picked, per_position[rules])
                                        for name,rules in ARMS.items()})
        folds.append(result)
    main_arms = main["arms"]
    gate = (main_arms["delta_bpe"]["conv_flop"] < min(main_arms["raw"]["conv_flop"],
                                                     main_arms["raw_bpe"]["conv_flop"])
            and all(fold["arms"]["delta_bpe"]["conv_flop"] < fold["arms"]["raw"]["conv_flop"] for fold in folds))
    write(out/"report.json", {"main": main, "folds": folds, "generator_candidate": gate,
                              "tokenizers_version": tokenizers_version, "torch_version": torch.__version__,
                              "protocol_sha256": sha(out/"protocol.json"), "optimizer_updates": 0, "device": "cpu"})
    print({name: [arm["image_tokens"], arm["paid"], arm["conv_flop"], arm["equal_updates"]]
           for name,arm in main_arms.items()}, "candidate", gate, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--cpu", type=int, required=True)
    args = parser.parse_args()
    psutil.Process().cpu_affinity([args.cpu])
    flow.roles.source.history.configure_cpu()
    run(args.run)
