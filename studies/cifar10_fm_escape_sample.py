"""Exercise the two-state escape grammar through normal CIFAR flow sampling."""

import argparse
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np
import psutil
import torch
from torch import nn

import cifar10_discrete_fm_budget as flow
from cifar10_fm_escape256 import CLASSES, COMMON, ESCAPE, codebook_words, expand, read, sha, unscan
from cifar10_fm_sample_shards import SHORT, TRAINING_SEED, generate, load, pilot, store_atomic
from cifar10_rgb_bpe_pilot import image_sha
from color_template_codec import color_basis, inverse_color_basis
from rgb_input_codec import difference, restore_difference
from cifar10_lossless_vq_bpe import scan


SOURCE = Path("tmp/2026-12-02-cifar-fm-escape256")


def reachable(widths, slots, byte_budget):
    """Entry [state, slots, bytes] says whether a complete suffix exists."""
    reach = np.zeros((2, slots+1, byte_budget+1), dtype=bool)
    reach[0, 0, 0] = True
    sizes = np.unique(widths[widths > 0])
    for count in range(1, slots+1):
        reach[1, count, 1:] = reach[0, count-1, :-1]
        reach[0, count] = reach[1, count-1]
        for size in sizes[sizes <= byte_budget]:
            reach[0, count, size:] |= reach[0, count-1, :-size]
    return reach


def allowed_tokens(widths, reach, pending, slots_after, bytes_left):
    allowed = np.zeros(CLASSES, dtype=bool)
    if not 0 <= slots_after < reach.shape[1] or not 0 < bytes_left < reach.shape[2]:
        return allowed
    if pending:
        allowed[:COMMON] = reach[0, slots_after, bytes_left-1]
    else:
        left = bytes_left - widths
        fit = left >= 0
        allowed[fit] = reach[0, slots_after, left[fit]]
        allowed[ESCAPE] = reach[1, slots_after, bytes_left]
    return allowed


def project(logits, widths, reach, seed, byte_budget=pilot.SIZE):
    if logits.ndim != 2 or logits.shape[1] != CLASSES or not np.isfinite(logits).all():
        raise ValueError("Invalid 256-class endpoint logits")
    length = len(logits)
    if (not 0 < length < reach.shape[1] or not 0 < byte_budget < reach.shape[2]
            or not reach[0, length, byte_budget]):
        raise ValueError("Cannot fit the exact byte budget in the prescribed token slots")
    rng = np.random.default_rng(seed)
    tokens = np.empty(length, dtype=np.uint8)
    counts = np.empty(length, dtype=np.uint16)
    pending, left, marks = False, byte_budget, 0
    for i, scores in enumerate(logits):
        legal = np.flatnonzero(allowed_tokens(widths, reach, pending, length-i-1, left))
        if not len(legal):
            raise ValueError("No legal suffix after this prefix")
        weights = scores[legal].astype(np.float64)
        weights = np.exp(weights-weights.max()).cumsum()
        token = legal[np.searchsorted(weights, rng.random()*weights[-1], side="right")]
        tokens[i], counts[i] = token, len(legal)
        if pending:
            left -= 1
        elif token != ESCAPE:
            left -= int(widths[token])
        else:
            marks += 1
        pending = not pending and token == ESCAPE
    if pending or left:
        raise ValueError("Projected endpoint violates the terminal state")
    return tokens, {"mask_shape": [length, CLASSES], "allowed_min": int(counts.min()),
                    "allowed_max": int(counts.max()), "allowed_total": int(counts.sum()),
                    "escape_markers": marks, "descriptor_tokens": marks}


def grammar_check(widths):
    reach = reachable(widths, 3, 5)
    assert not allowed_tokens(widths, reach, False, 0, 1)[ESCAPE]
    allowed = allowed_tokens(widths, reach, True, 0, 1)
    assert allowed[:COMMON].all() and not allowed[COMMON:].any()
    assert not allowed_tokens(widths, reach, True, 0, 2).any()
    assert not allowed_tokens(widths, reach, False, 2, 0).any()
    logits = np.zeros((1, CLASSES), dtype=np.float32)
    try:
        project(logits, widths, reach, TRAINING_SEED, byte_budget=0)
    except ValueError:
        return
    raise AssertionError("Impossible empty-byte endpoint accepted")


def free_status(tokens, widths):
    left = 0
    pending = False
    for token in tokens:
        if pending:
            if token >= COMMON:
                return "invalid_descriptor", None
            left += 1
        elif token != ESCAPE:
            left += int(widths[token])
        pending = not pending and token == ESCAPE
    if pending:
        return "truncated_escape", None
    return (None if left == pilot.SIZE else "wrong_byte_count"), left


def decode(tokens, words, rare):
    raw = expand(tokens, words, rare, allow_merges=True, expected_length=pilot.SIZE)
    image = inverse_color_basis(restore_difference(unscan(np.frombuffer(raw, dtype=np.uint8))))
    if scan(difference(color_basis(image))[None])[0].tobytes() != raw:
        raise ValueError("Inverse RGB8 decode does not round-trip")
    return np.ascontiguousarray(image.transpose(1, 2, 0))


class TraceModel(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model
        self.shapes = []

    def forward(self, state, time, active):
        scores = self.model(state, time, active)
        assert scores.shape == (1, CLASSES, state.shape[-1]) and bool(active.all())
        self.shapes.append(list(scores.shape))
        return scores


def run(out):
    prior = read(SOURCE/"run"/"report.json")
    prior_protocol = read(SOURCE/"run"/"protocol.json")
    independent = read(SOURCE/"audit"/"report-check.json")
    assert independent["report_sha256"] == sha(SOURCE/"run"/"report.json") and independent["candidate"]
    assert prior["protocol_sha256"] == sha(SOURCE/"run"/"protocol.json")
    assert prior_protocol["classes"] == CLASSES and not prior_protocol["reference_loaded"]
    source = SOURCE/"run"/"main"/"codebook.json"
    book_sha = sha(source)
    assert book_sha == prior["panels"]["main"]["codebook_sha256"]
    words, rare = codebook_words(**read(source))
    widths = np.asarray(list(map(len, words)), dtype=np.int16)
    grammar_check(widths)
    prior_lengths = prior["panels"]["main"]["arms"]["escape_bpe"]["lengths"]
    assert len(prior_lengths) == 80 == len(prior_protocol["fit"])
    lengths = np.random.default_rng(np.random.SeedSequence([TRAINING_SEED, 1000, 3])).choice(
        prior_lengths, size=len(SHORT))
    identities = [{"identity": i, "flow_seed": TRAINING_SEED*10000+2*i,
                   "constraint_seed": TRAINING_SEED*10000+2*i+1, "bpe_length": int(n)}
                  for i,n in zip(SHORT, lengths, strict=True)]
    for name in ("raw", "escape", "free"):
        (out/name).mkdir()
    torch.manual_seed(TRAINING_SEED)
    model = TraceModel(pilot.Endpoint(CLASSES).eval())
    init = sha256(b"".join(p.detach().numpy().tobytes() for p in model.parameters())).hexdigest()
    public = {"model_sha256": init, "codebook_sha256": book_sha}
    write = flow.roles.source.write_result
    write(out/"protocol.json", {**public, "identities": identities, "fit_length_count": len(prior_lengths),
          "fit_length_histogram": {int(n): prior_lengths.count(n) for n in sorted(set(prior_lengths))},
          "length_seed_sequence": [TRAINING_SEED, 1000, 3], "generation_steps": pilot.STEPS,
          "initialization": "shared random Endpoint(256)", "batches": 1, "device": "cpu",
          "target_pixels_or_token_order_read": False, "reference_loaded": False})
    tick = perf_counter()
    reach = reachable(widths, int(lengths.max()), pilot.SIZE)
    setup_s = perf_counter()-tick

    def constrained(logits, free, item, timings):
        reason, free_bytes = free_status(free, widths)
        status = {"failure": None, "free_failure": reason, "free_bytes": free_bytes}
        tick = perf_counter()
        try:
            ids, masks = project(logits, widths, reach, item["constraint_seed"])
        except ValueError as error:
            timings["constraint_s"] += perf_counter()-tick
            status["failure"] = f"byte_constraint: {error}"
            return status, free, free, np.empty(0, dtype=np.uint8)
        timings["constraint_s"] += perf_counter() - tick
        tick = perf_counter()
        try:
            rgb = decode(ids, words, rare)
        except ValueError as error:
            status["failure"] = f"pixel_decode: {error}"
            rgb = np.empty(0, dtype=np.uint8)
        timings["decode_s"] += perf_counter()-tick
        assert free.shape == ids.shape
        return ({**status, "changed_positions": int(np.count_nonzero(ids != free)), **masks}, ids, free, rgb)

    def archive(arm, item, row):
        expected = {**public, **item, "arm": arm, "width": (pilot.SIZE if arm=="raw" else item["bpe_length"])}
        path = out/arm/f"{item['identity']:04}.npz"
        store_atomic(path, expected, row)
        load(path, expected)
        return {**row[0], "rgb_sha256": image_sha(row[3].transpose(2, 0, 1)) if row[3].size else None,
                "file_sha256": sha(path)}

    samples = []
    raw_words = [bytes([i]) for i in range(CLASSES)]
    for item in identities:
        raw_time, escape_time = {}, {}
        model.shapes.clear()
        raw = generate(model, raw_words, None, [item], timings=raw_time)[0]
        raw_shapes = model.shapes.copy()
        model.shapes.clear()
        projected = generate(model, words, None, [item], timings=escape_time, endpoint=constrained)[0]
        escape_shapes = model.shapes.copy()
        assert raw_shapes == [[1, CLASSES, pilot.SIZE]]*pilot.STEPS
        assert escape_shapes == [[1, CLASSES, item["bpe_length"]]]*pilot.STEPS
        status, _, free, _ = projected
        tick = perf_counter()
        free_status_record = status.get("free_failure", status["failure"])
        free_rgb = (decode(free, words, rare) if free_status_record is None
                    else np.empty(0, dtype=np.uint8))
        free_time = perf_counter()-tick
        free_row = ({"failure": free_status_record, "free_bytes": status["free_bytes"]},
                    free, free, free_rgb)
        samples.append({"identity": item["identity"], "raw": archive("raw", item, raw),
                         "escape": archive("escape", item, projected), "free": archive("free", item, free_row),
                         "raw_model_shapes": raw_shapes, "escape_model_shapes": escape_shapes,
                         "raw_timing": raw_time, "escape_timing": escape_time, "free_decode_s": free_time})
    gate = all(row["escape"]["failure"] is None and row["raw"]["failure"] is None for row in samples)
    write(out/"report.json", {"samples": samples, "reach_shape": list(reach.shape), "reach_bytes": reach.nbytes,
          "reach_setup_s": setup_s, "codebook_sha256": book_sha, "optimizer_updates": 0, "device": "cpu",
          "protocol_sha256": sha(out/"protocol.json"), "engineering_candidate": gate})
    print({row["identity"]: [row["escape"].get("mask_shape"), row["free"]["failure"]]
           for row in samples}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--cpu", type=int, required=True)
    args = parser.parse_args()
    psutil.Process().cpu_affinity([args.cpu])
    flow.roles.source.history.configure_cpu()
    run(args.run)
