"""Keep the dense endpoint at 256 classes using byte escapes and 127 merges."""

import argparse
from pathlib import Path
import re
from time import perf_counter

import numpy as np
import psutil
from tokenizers import Tokenizer, models, trainers, __version__ as tokenizers_version

from cifar10_fm_delta_cross import UPDATES, account, hold_cost, read, read_streams, sha, unscan
import cifar10_discrete_fm_budget as flow
from cifar10_fm_cost_ledger import FROZEN
from cifar10_rgb_bpe_pilot import ALPHABET, image_sha
from color_template_codec import inverse_color_basis
from rgb_input_codec import restore_difference
from rust_bpe_bytes import pack_text


SOURCE = Path("tmp/2026-12-02-cifar-fm-delta-cross")
COMMON = ESCAPE = 128
RULES = 127
CLASSES = 256
SEGMENTS = re.compile(r"[\u0100-\u017f]+|[\u0180-\u01ff]")


def codebook_words(common, merges):
    if (len(common) != COMMON or len(set(common)) != COMMON
            or any(type(value) is not int or not 0 <= value < CLASSES for value in common)
            or len(merges) != RULES):
        raise ValueError("Wrong common byte or merge budget")
    words = [bytes([value]) for value in common] + [b""]
    seen = set(words)
    for pair in merges:
        if len(pair) != 2 or any(type(i) is not int or i == ESCAPE or not 0 <= i < len(words) for i in pair):
            raise ValueError("Merge is not closed or crosses escape alphabet")
        word = words[pair[0]] + words[pair[1]]
        if word in seen:
            raise ValueError("Repeated merge expansion")
        words.append(word)
        seen.add(word)
    return words, bytes(sorted(set(range(CLASSES)) - set(common)))


def fit_book(rows, out):
    counts = np.bincount(rows.ravel(), minlength=CLASSES)
    common = np.lexsort((np.arange(CLASSES), -counts))[:COMMON].tolist()
    rare = sorted(set(range(CLASSES)) - set(common))
    rank = np.argsort(common + rare).astype(np.uint8)
    source = [segment for row in pack_text(rank[rows], CLASSES)
              for segment in SEGMENTS.findall(row) if ord(segment[0]) < 256+COMMON]
    tokenizer = Tokenizer(models.BPE())
    trainer = trainers.BpeTrainer(vocab_size=COMMON+RULES, min_frequency=2,
                                  initial_alphabet=ALPHABET[:COMMON], show_progress=False)
    tokenizer.train_from_iterator(source, length=len(source), trainer=trainer)
    tokenizer.save(str(out/"rust.json"))
    model = read(out/"rust.json")["model"]
    wire = {chr(256+i): i for i in range(COMMON)}
    merges = []
    for left, right in model["merges"]:
        merges.append([wire[left], wire[right]])
        wire[left+right] = COMMON + len(merges)
    words, complement = codebook_words(common, merges)
    assert len(words) == CLASSES and list(complement) == rare
    assert set(model["vocab"]) == set(wire)
    native_to_wire = np.empty(COMMON+RULES, dtype=np.uint8)
    for word, native in model["vocab"].items():
        native_to_wire[native] = wire[word]
    flow.roles.source.write_result(out/"codebook.json", {"common": common, "merges": merges})
    return tokenizer, native_to_wire, rank, len(source)


def encode(rows, tokenizer, native_to_wire, rank):
    pieces = [SEGMENTS.findall(row) for row in pack_text(rank[rows], CLASSES)]
    texts = [piece for row in pieces for piece in row if ord(piece[0]) < 256+COMMON]
    batch = iter(tokenizer.encode_batch(texts, add_special_tokens=False))
    no_merge, merged, rare_counts = [], [], []
    for row in pieces:
        raw_codes, bpe_codes, rare = bytearray(), bytearray(), 0
        for piece in row:
            first = ord(piece[0])-256
            if first < COMMON:
                raw_codes.extend(ord(char)-256 for char in piece)
                bpe_codes.extend(native_to_wire[next(batch).ids].tobytes())
            else:
                assert len(piece) == 1
                packet = bytes((ESCAPE, first-COMMON))
                raw_codes.extend(packet)
                bpe_codes.extend(packet)
                rare += 1
        no_merge.append(raw_codes)
        merged.append(bpe_codes)
        rare_counts.append(rare)
    assert next(batch, None) is None
    return {"escape": no_merge, "escape_bpe": merged}, rare_counts


def expand(codes, words, rare, *, allow_merges, expected_length):
    values = bytearray()
    pending = False
    for token in codes:
        if not 0 <= token < CLASSES:
            raise ValueError("Token outside fixed head")
        if pending:
            if token >= COMMON:
                raise ValueError("Escape descriptor outside 0–127")
            values.append(rare[token])
            pending = False
        elif token == ESCAPE:
            pending = True
        elif token < COMMON or allow_merges:
            values.extend(words[token])
        else:
            raise ValueError("Merge in no-merge stream")
        if len(values) > expected_length or (pending and len(values) == expected_length):
            raise ValueError("Stream exceeds shared byte budget")
    if pending or len(values) != expected_length:
        raise ValueError("Truncated escape or wrong expanded size")
    return bytes(values)


def check_grammar(book, tokenizer, wire, rank):
    words, rare = codebook_words(**book)
    alphabet = np.arange(CLASSES, dtype=np.uint8)[None]
    all_symbols, escaped = encode(alphabet, tokenizer, wire, rank)
    assert escaped == [COMMON]
    assert all(expand(rows[0], words, rare, allow_merges=mode=="escape_bpe",
                      expected_length=CLASSES) == alphabet.tobytes()
               for mode, rows in all_symbols.items())
    left, right = book["merges"][0]
    assert left < COMMON and right < COMMON
    row = np.asarray([[words[left][0], rare[0], words[right][0]]], dtype=np.uint8)
    streams, escaped = encode(row, tokenizer, wire, rank)
    assert escaped == [1] and streams["escape_bpe"][0] == bytes([left, ESCAPE, 0, right])
    for malformed in ([ESCAPE], [ESCAPE, ESCAPE], [ESCAPE, 129], [256], [left, ESCAPE]):
        try:
            expand(malformed, words, rare, allow_merges=True, expected_length=3)
        except ValueError:
            continue
        raise AssertionError("Bad escape stream accepted")
    try:
        codebook_words(book["common"], [[left, ESCAPE], *book["merges"][1:]])
    except ValueError:
        return
    raise AssertionError("Merge involving the escape symbol accepted")


def read_panel(panel, identities):
    words, rare = codebook_words(**read(panel/"codebook.json"))
    streams = {}
    with np.load(panel/"streams.npz", allow_pickle=False) as archive:
        for mode in ("escape", "escape_bpe"):
            ids, lens = archive[f"ids_{mode}"], archive[f"lengths_{mode}"]
            if (ids.dtype != np.uint8 or ids.ndim != 1 or lens.ndim != 1
                    or lens.dtype != np.dtype("<u2") or len(lens) != len(identities)
                    or int(lens.sum()) != len(ids) or lens.min() <= 0):
                raise ValueError("Malformed archived IDs or lengths")
            streams[mode] = np.split(ids, np.cumsum(lens)[:-1])
            for row, expected in zip(streams[mode], identities, strict=True):
                restored = expand(row, words, rare, allow_merges=mode=="escape_bpe", expected_length=3072)
                rgb = inverse_color_basis(restore_difference(unscan(np.frombuffer(restored, dtype=np.uint8))))
                if image_sha(rgb) != expected:
                    raise ValueError("Image hash after independent expansion differs")
    return streams


def run(out):
    old = SOURCE/"run"
    bound = read(SOURCE/"audit"/"report-check.json")
    assert bound["parent_report_sha256"] == sha(old/"report.json")
    previous, protocol = read(old/"report.json"), read(old/"protocol.json")
    assert sha(old/"protocol.json") == previous["protocol_sha256"]
    assert protocol["fit"] == read(FROZEN)["roles"]["fit"] and len(protocol["schedule"]) == UPDATES
    assert protocol["anchors_per_delta_image"] == 96 and not protocol["references_loaded"]
    assert protocol["scan"] == "RGB 2x2"
    flow.roles.source.write_result(out/"protocol.json", {
        "parent_sha256": sha(old/"protocol.json"), "fit": protocol["fit"], "folds": protocol["folds"],
        "schedule": protocol["schedule"], "delta": protocol["delta"], "scan": protocol["scan"],
        "shape": protocol["shape"], "common_count": COMMON, "escape": ESCAPE, "merges": RULES,
        "classes": CLASSES, "first_merge": 129, "train_seed": protocol["seed"],
        "main_min_saving": .05, "target_flop": protocol["target_flop"], "anchors_per_image": 96,
        "additional_model_metadata_positions": 0, "logical_shared_codebook_bytes": COMMON+2*RULES,
        "archive_length_bytes_per_image": 2, "reference_loaded": False,
    })
    ids = protocol["fit"]
    main_old = read_streams(old/"main", ids)
    delta = np.stack(main_old["delta"]).astype(np.uint8)
    unit = protocol["per_paid_position_flop"]["0"]
    groups = [("main", list(range(len(ids))), list(range(len(ids))), previous["main"])]
    groups += [(f"fold-{i}", f["fit"], f["hold"], previous["folds"][i])
               for i,f in enumerate(protocol["folds"])]
    panels = {}
    for name, keep, hold, earlier in groups:
        panel = out/name
        panel.mkdir()
        start = perf_counter()
        tokenizer, wire, rank, training_segments = fit_book(delta[keep], panel)
        fit_s = perf_counter()-start
        check_grammar(read(panel/"codebook.json"), tokenizer, wire, rank)
        start = perf_counter()
        encoded, escaped = encode(delta[hold], tokenizer, wire, rank)
        encode_s = perf_counter()-start
        payload = {}
        for arm, rows in encoded.items():
            payload[f"ids_{arm}"] = np.frombuffer(b"".join(rows), dtype=np.uint8)
            payload[f"lengths_{arm}"] = np.asarray(list(map(len, rows)), dtype="<u2")
        np.savez(panel/"streams.npz", **payload)
        rows = read_panel(panel, [ids[i] for i in hold])
        arms = {arm: earlier["arms"][arm] for arm in ("raw", "delta", "delta_bpe")}
        if name == "main":
            arms.update({arm: account(data, 0) for arm,data in rows.items()})
        else:
            arms.update({arm: hold_cost(data, hold, earlier["pairs"], unit) for arm,data in rows.items()})
        assert arms["escape"]["image_tokens"] == 3072*len(hold) + sum(escaped)
        pairs = protocol["schedule"] if name == "main" else earlier["pairs"]
        exposures = dict(zip(hold, escaped, strict=True))
        paid_escapes = sum(exposures[a]+exposures[b] for a,b in pairs)
        panels[name] = {"arms": arms, "pairs": pairs, "training_segments": training_segments,
                        "evaluated_images": len(hold), "hold_indices": hold, "fit_indices": keep,
                        "paired_images": len({i for pair in pairs for i in pair}),
                        "rare_bytes_per_image": escaped, "escaped_values": sum(escaped),
                        "batch_escape_markers": paid_escapes, "batch_descriptor_tokens": paid_escapes,
                        "fit_wall_s": fit_s, "encode_wall_s": encode_s, "encoded_segment_cache": False,
                        "codebook_sha256": sha(panel/"codebook.json"),
                        "codebook_json_bytes": (panel/"codebook.json").stat().st_size,
                        "rust_json_bytes": (panel/"rust.json").stat().st_size,
                        "streams_sha256": sha(panel/"streams.npz")}
    main = panels["main"]["arms"]
    saving = 1-main["escape_bpe"]["conv_flop"]/main["raw"]["conv_flop"]
    fold_pass = all(p["arms"]["escape_bpe"]["paid"] < p["arms"]["raw"]["paid"] and
                    p["arms"]["escape_bpe"]["image_tokens"] < p["arms"]["raw"]["image_tokens"]
                    for name,p in panels.items() if name!="main")
    gate = saving >= .05 and fold_pass
    flow.roles.source.write_result(out/"report.json", {
        "panels": panels, "candidate": gate, "main_saving": saving, "fold_pass": fold_pass,
        "roundtrip_images_new_arms": 2*sum(p["evaluated_images"] for p in panels.values()),
        "grammar_checks": ["exact expansion", "truncated escape", "invalid descriptor",
                           "invalid token", "cross escape merge and invalid merge table"],
        "tokenizers_version": tokenizers_version, "optimizer_updates": 0, "device": "cpu",
        "protocol_sha256": sha(out/"protocol.json"),
    })
    print({arm: [data["image_tokens"], data["paid"], data["conv_flop"], data["equal_updates"]]
           for arm,data in main.items()}, "candidate", gate, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--cpu", type=int, required=True)
    args = parser.parse_args()
    psutil.Process().cpu_affinity([args.cpu])
    flow.roles.source.history.configure_cpu()
    run(args.run)
