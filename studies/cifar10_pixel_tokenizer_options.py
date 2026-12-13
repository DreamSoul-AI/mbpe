"""Separate fixed-vocabulary inference from learned Unigram on raw RGB8."""

from argparse import ArgumentParser
from hashlib import sha256
from io import BytesIO
from itertools import islice
from math import exp, inf, log1p
from pathlib import Path
from struct import Struct
from time import perf_counter, process_time
import zlib

import numpy as np
import psutil
import torch
from tokenizers import Tokenizer, models, trainers, __version__ as tokenizers_version

from cifar10_bpe80_prefix_cost import account
from cifar10_bpe_fit_exposure import encode, table
from cifar10_bpe_physical_context import PhysicalModel, verify_positions
from cifar10_mosaic_codecs import scan, offset_inverse, hash_array, save_json
from cifar10_fm_cost_ledger import batches, read, sha
import cifar10_mosaic_entropy as wire
from rust_bpe_bytes import pack_text


ROOT = Path("tmp/2026-12-11-cifar-tokenizer-options")
DATA = Path("tmp/2026-12-08-cifar-med-byte-flow/run-r01")
BPE = Path("tmp/2026-12-02-cifar-bpe-fit80/verified/fit80-bpe.json")
ARMS = ("rank", "rematch", "unigram")
BASE = wire.ac.BYTE_WORDS
SEED, BOOTSTRAP, DRAWS = 291203, 291211508, 1999
CLASSES, MAX_WORD, STEPS, WIDTH = 1280, 24, 6, 3072
SIDE = Struct("<4sII")


def read_inputs():
    metadata = read(DATA / "protocol.json")
    path = DATA / "inputs.npz"
    assert not metadata["formal_data_read"] and metadata["sources"][str(path)] == sha(path)
    with np.load(path, allow_pickle=False) as data:
        fit, reference = data["raw_fit"], data["reference"]
    fit_rgb = np.stack([offset_inverse(row, 32, 32) for row in fit])
    dev = np.stack([scan(image) for image in reference])
    expected = read(BPE.with_name("report.json"))
    assert metadata["fit"] == expected["fit_identity"] and sha(BPE) == expected["fit80_sha256"]
    assert list(map(hash_array, fit_rgb)) == metadata["fit"]
    assert list(map(hash_array, reference)) == metadata["reference"]
    assert len(set(metadata["fit"] + metadata["reference"])) == 100
    assert fit.dtype == dev.dtype == np.uint8 and fit.shape == (80, WIDTH) and dev.shape == (20, WIDTH)
    return {"fit": fit, "dev": dev}, {"fit": metadata["fit"], "dev": metadata["reference"],
             "dev_labels": metadata["labels"],
             "sources": {str(p): sha(p) for p in (path, DATA / "protocol.json", BPE,
                                                  BPE.with_name("report.json"), Path(__file__), ROOT / "protocol.md")},
             "formal_or_sealed_read": False}


def validate_words(words):
    assert words[:256] == BASE and len(words) == len(set(words)) == CLASSES
    assert all(2 <= len(w) <= MAX_WORD for w in words[256:])


def learn_unigram(fit, out):
    tokenizer = Tokenizer(models.Unigram())
    trainer = trainers.UnigramTrainer(
        vocab_size=CLASSES, show_progress=False, initial_alphabet=[chr(256 + b) for b in range(256)],
        max_piece_length=MAX_WORD, shrinking_factor=.75, n_sub_iterations=2, special_tokens=[])
    started, cpu_started = perf_counter(), process_time()
    tokenizer.train_from_iterator(pack_text(fit, 256), trainer=trainer, length=len(fit))
    tokenizer.save(str(out / "rust-unigram.json"))
    doc = read(out / "rust-unigram.json")
    assert all(doc[key] is None for key in ("normalizer", "pre_tokenizer", "post_processor", "decoder"))
    assert not doc["added_tokens"] and doc["model"]["unk_id"] is None
    original = {bytes(ord(ch) - 256 for ch in text): float(score) for text, score in doc["model"]["vocab"]}
    words = sorted(original, key=lambda word: (len(word) != 1, word))
    validate_words(words)
    assert all(np.isfinite(score) for score in original.values())
    return words, {"trainer_wall_s": perf_counter() - started, "trainer_cpu_s": process_time() - cpu_started,
                   "trainer_log_scores_in_stable_order": [original[w] for w in words]}


def lexicon(words):
    choices = [dict() for _ in range(256)]
    for i, word in enumerate(words):
        choices[word[0]].setdefault(len(word), {})[word] = i
    return [sorted(row.items()) for row in choices]


def lattice(choices, raw):
    edges = []
    for i, head in enumerate(raw):
        found = [(i + length, lookup[chunk])
                 for length, lookup in choices[head] if i + length <= len(raw)
                 and (chunk := raw[i:i + length]) in lookup]
        assert found and found[0] == (i + 1, head)
        edges.append(found)
    return edges


def logadd(a, b):
    if a < b:
        a, b = b, a
    return a if b == -inf else a + log1p(exp(b - a))


def expected_counts(edges, logp, counts):
    n = len(edges)
    forward = [0.0] + [-inf] * n
    backward = [0.0] * (n + 1)
    for i, choices in enumerate(edges):
        for j, token in choices:
            forward[j] = logadd(forward[j], forward[i] + logp[token])
    for i in range(n - 1, -1, -1):
        value = -inf
        for j, token in edges[i]:
            value = logadd(value, logp[token] + backward[j])
        backward[i] = value
    evidence = forward[-1]
    assert abs(evidence - backward[0]) < 1e-7
    for i, choices in enumerate(edges):
        prefix = forward[i] - evidence
        for j, token in choices:
            counts[token] += exp(prefix + logp[token] + backward[j])
    return evidence


def fit_probability(paths):
    start = perf_counter()
    counts = np.bincount([token for image in paths for row in image for _, token in row],
                         minlength=CLASSES).astype(np.float64) + 1.
    objective = []
    for i in range(STEPS + 1):
        logp = np.log(counts / counts.sum()).tolist()
        updated = [1.] * CLASSES
        value = sum(expected_counts(edges, logp, updated) for edges in paths)
        objective.append(value + sum(logp))
        assert not i or objective[-1] >= objective[-2] - 1e-6
        counts = np.asarray(updated)
    return logp, {"fit_penalized_log_evidence": objective, "fit_s": perf_counter() - start,
                  "em_updates": STEPS, "each_pseudocount": 1}


def viterbi(edges, logp):
    n = len(edges)
    value = [0.] * (n + 1)
    best = [None] * n
    for i in range(n - 1, -1, -1):
        selected, score = None, -inf
        for j, token in edges[i]:
            new = logp[token] + value[j]
            if new > score or (new == score and token < selected[1]):
                score, selected = new, (j, token)
        value[i], best[i] = score, selected
    result, i = [], 0
    while i < n:
        i, token = best[i]
        result.append(token)
    return np.asarray(result, dtype=np.int64), value[0]


def read_dictionary(blob):
    result = list(BASE)
    index = 0
    while index < len(blob):
        n = blob[index]
        index += 1
        if not 2 <= n <= MAX_WORD or index + n > len(blob):
            raise ValueError("Truncated or out-of-range word in the byte dictionary")
        result.append(blob[index:index + n])
        index += n
    if len(result) != CLASSES or len(set(result)) != CLASSES:
        raise ValueError("Wrong or duplicate output classes")
    return result


def write_side(path, model, words):
    body = model.packet()
    word_bytes = b"".join(bytes([len(w)]) + w for w in words[256:])
    path.write_bytes(SIDE.pack(b"MTS1", len(body), len(word_bytes)) + body + word_bytes)
    side = path.read_bytes()
    magic, n, w = SIDE.unpack_from(side)
    assert magic == b"MTS1" and len(side) == SIDE.size + n + w
    opened = read_dictionary(side[SIDE.size + n:])
    assert opened == words
    replay = PhysicalModel.load(side[SIDE.size:SIDE.size + n], opened)
    np.testing.assert_array_equal(replay.counts, model.counts)
    return side, replay, opened, {"table_bytes": n, "dictionary_bytes": w, "header_bytes": SIDE.size,
                                  "total_side_bytes": len(side), "side_sha256": sha(path)}


def integer_frame(path, arm, source, ids, model, words, side):
    ac = wire.ac
    payload, bits = ac.arithmetic_encode(ids, model)
    header = wire.HEADER.pack(b"MTP1", 32, 32, 0, ARMS.index(arm), 0, sha256(side).digest())
    path.write_bytes(header + wire.RECORD.pack(len(payload), bits, zlib.crc32(source)) + payload)
    disk = BytesIO(path.read_bytes())
    if wire.read_exact(disk, wire.HEADER.size) != header:
        raise ValueError("Wrong image geometry, tokenizer or side digest")
    length, used, crc = wire.RECORD.unpack(wire.read_exact(disk, wire.RECORD.size))
    binary = wire.read_exact(disk, length)
    raw, decoded = ac.arithmetic_decode(binary, model, words, WIDTH)
    np.testing.assert_array_equal(decoded, ids)
    assert raw == source.tobytes() and zlib.crc32(raw) == crc and not disk.read(1)
    assert ac.arithmetic_encode(decoded, model) == (binary, used) and (used + 7) // 8 == length
    return {"key": str(path), "physical_payload_bytes": length, "arithmetic_bits": used,
            "container_bytes": path.stat().st_size, "frame_sha256": sha(path)}


def write_streams(folder, words, rows, source, identities):
    packed = {}
    for role, samples in rows.items():
        packed[f"{role}_ids"] = np.concatenate(samples).astype("<u2")
        packed[f"{role}_lengths"] = np.array(list(map(len, samples)), dtype="<u4")
    path = folder / "streams.npz"
    np.savez_compressed(path, **packed)
    with np.load(path, allow_pickle=False) as data:
        for role in rows:
            words_flat = data[f"{role}_ids"]
            by_image = np.split(words_flat, np.cumsum(data[f"{role}_lengths"])[:-1])
            for ids, raw, digest in zip(by_image, source[role], identities[role], strict=True):
                byte_string = b"".join(words[int(q)] for q in ids)
                assert byte_string == raw.tobytes()
                assert hash_array(offset_inverse(np.frombuffer(byte_string, dtype=np.uint8), 32, 32)) == digest
    return sha(path)


def measure(folder, arm, words, rows, raw, lock, probabilities, dev_pairs):
    folder.mkdir()
    save_json(folder / "vocab.json", {"words_hex": [w.hex() for w in words], "logp": probabilities})
    streams = write_streams(folder, words, rows, raw, lock)
    model = PhysicalModel.fit(rows["fit"], words)
    side, recipe, opened, overhead = write_side(folder / "predictor.side", model, words)
    per_image = []
    for i, (ids, image) in enumerate(zip(rows["dev"], raw["dev"], strict=True)):
        context = verify_positions(recipe, ids, opened, image.tobytes())
        scored = recipe.score(ids, context)
        actual = integer_frame(folder / f"dev-{i:02d}.ac", arm, image, ids, recipe, opened, side)
        assert abs(scored["nll_bits"] - actual["arithmetic_bits"]) <= 3
        rare = np.digitize(recipe.marginal[ids], [10, 100])
        per_image.append(scored | actual | {"rgb8_sha256": lock["dev"][i],
                         "nll_bits_per_source_byte": scored["nll_bits"] / WIDTH,
                         "rare_token_counts_0_9_10_99_100plus": np.bincount(rare, minlength=3).tolist()})
    paid = [2 * max(len(rows["dev"][a]), len(rows["dev"][b])) for a, b in dev_pairs]
    return {"images": per_image, "development_B2_paid": sum(paid), "development_B2_by_pair": paid,
            "fit_endpoint": account(rows["fit"], 1024), "fit_used_classes": int((model.marginal[:CLASSES] > 0).sum()),
            "dev_used_classes": int(len(np.unique(np.concatenate(rows["dev"])))),
            "stream_sha256": streams, "side_cost": overhead,
            "dev_payload_bytes": sum(row["physical_payload_bytes"] for row in per_image),
            "dev_container_bytes": sum(row["container_bytes"] for row in per_image)}


def paired(first, second):
    rng = np.random.default_rng(BOOTSTRAP)
    n, m = len(first["images"]), len(first["development_B2_by_pair"])
    images = rng.integers(n, size=(DRAWS, n))
    batches_draw = rng.integers(m, size=(DRAWS, m))
    b2a, b2b = (np.array(cell["development_B2_by_pair"]) for cell in (first, second))
    point, effects = {}, {}
    for key in ("tokens", "nll_bits_per_source_byte", "physical_payload_bytes"):
        a, b = (np.array([row[key] for row in arm["images"]]) for arm in (first, second))
        point[key] = float((a - b).mean())
        effects[key] = (a - b)[images].mean(1)
    point["b2_relative"] = float(b2a.sum() / b2b.sum() - 1)
    effects["b2_relative"] = b2a[batches_draw].sum(1) / b2b[batches_draw].sum(1) - 1
    return {k: {"mean": point[k], "interval95": np.quantile(v, [.025, .975]).tolist()} for k, v in effects.items()}


def synthetic():
    words = [b"A", b"B", b"C", b"AB", b"BC"]
    # ABC has equal 2-token paths AB|C and A|BC. A|B|C can be more likely.
    edges = [[(1, 0), (2, 3)], [(2, 1), (3, 4)], [(3, 2)]]
    logp = np.log([.31, .31, .31, .035, .035]).tolist()
    paths = [(0, 1, 2), (0, 4), (3, 2)]
    expected = [exp(sum(logp[i] for i in path)) for path in paths]
    counts = [0.] * len(words)
    evidence = expected_counts(edges, logp, counts)
    assert abs(exp(evidence) - sum(expected)) < 1e-12
    for i in range(len(words)):
        exact = sum(mass for mass, path in zip(expected, paths, strict=True) if i in path) / sum(expected)
        assert abs(counts[i] - exact) < 1e-12
    best, _ = viterbi(edges, logp)
    shortest, _ = viterbi(edges, [-1.] * len(words))
    assert best.tolist() == [0, 1, 2] and shortest.tolist() == [0, 4]
    return {"enumerated_segmentations": len(paths), "soft_evidence_and_posteriors_match": True,
            "likelihood_can_select_more_tokens": True, "tie_break_smallest_original_id": True}


def run(out):
    start = perf_counter()
    out.mkdir(parents=True, exist_ok=False)
    raw, lock = read_inputs()
    save_json(out / "lock.json", lock)
    fixtures = synthetic()
    ranked = table(BPE)
    a_words = ranked[1]
    validate_words(a_words)
    words_c, trainer = learn_unigram(raw["fit"], out)
    coverage = len(set(a_words) & set(words_c))
    words = {"rank": a_words, "rematch": a_words, "unigram": words_c}
    paths = {}
    for arm in ARMS[1:]:
        choices = lexicon(words[arm])
        paths[arm] = {r: [lattice(choices, row.tobytes()) for row in samples] for r, samples in raw.items()}
    probability, em, tokens, scores = {}, {}, {"rank": {r: encode(ranked, x) for r, x in raw.items()}}, {}
    for arm in ARMS[1:]:
        probability[arm], em[arm] = fit_probability(paths[arm]["fit"])
        results = {role: [viterbi(edges, probability[arm]) for edges in pack] for role, pack in paths[arm].items()}
        tokens[arm] = {role: [x[0] for x in row] for role, row in results.items()}
        scores[arm] = {role: [x[1] for x in row] for role, row in results.items()}
    probability["rank"] = probability["rematch"]
    scores["rank"] = {role: [sum(probability["rank"][int(i)] for i in row) for row in pack]
                      for role, pack in tokens["rank"].items()}
    assert all(a + 1e-7 >= b for role in raw for a, b in zip(scores["rematch"][role], scores["rank"][role], strict=True))
    minimum = [viterbi(edges, [-1.] * CLASSES)[0].size for edges in paths["rematch"]["dev"]]
    assert all(m <= min(len(a), len(b))
               for m, a, b in zip(minimum, tokens["rank"]["dev"], tokens["rematch"]["dev"], strict=True))
    dev_pairs = list(islice(batches(SEED, 20), 10))
    measures = {}
    for arm in ARMS:
        measures[arm] = measure(out / arm, arm, words[arm], tokens[arm], raw, lock, probability[arm], dev_pairs)
        print(f"{arm}: 100 exact byte rows, 20 integer files, and B2 head probe", flush=True)
    effects = {f"{a}_minus_{b}": paired(measures[a], measures[b])
               for a, b in (("rematch", "rank"), ("unigram", "rematch"), ("unigram", "rank"))}
    qualifications = {}
    for arm in ARMS[1:]:
        term = effects[f"{arm}_minus_rank"]
        qualifications[arm] = {
            "fit_paid_reduction": measures[arm]["fit_endpoint"]["paid"] <= .99 * measures["rank"]["fit_endpoint"]["paid"],
            "development_B2_interval": term["b2_relative"]["interval95"][1] < -.01,
            "development_path_NLL_interval": term["nll_bits_per_source_byte"]["interval95"][1] <= .05,
        }
    passed = [arm for arm in ARMS[1:] if all(qualifications[arm].values())]
    selected = min(passed, key=lambda a: (measures[a]["development_B2_paid"],
                                          effects[f"{a}_minus_rank"]["nll_bits_per_source_byte"]["mean"])) if passed else None
    save_json(out / "report.json", {"arms": measures, "paired": effects, "decision": qualifications,
              "candidate": selected, "same_B2_development_indices": dev_pairs, "trainer": trainer,
              "overlap_words_including_singletons": coverage, "refit": em, "viterbi_log_likelihood": scores,
              "unit_cost_lower_bound_BPE20": minimum, "fixtures": fixtures, "tokenizers_version": tokenizers_version,
              "official_model_or_reference_read": False, "elapsed_s": perf_counter() - start})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    run(args.out)
