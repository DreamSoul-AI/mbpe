"""Compare full and blockwise inverse-CDF refresh on frozen CIFAR-10 flows."""

from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np
import psutil
import torch
from torch import nn

import cifar10_fm_endpoint24 as source
import cifar10_fm_terminal_chunk_readout as terminal
from cifar10_fm_terminal_position_chunks import (
    ARCHIVE, HIGH, SEEDS, exact_dense, independent_rgb, original, read, sha,
)


ROOT = Path("tmp/2026-12-08-cifar-refresh-inverse-cdf")
BLOCK = terminal.BLOCK
DOMAIN = 0x43444631
MODES = ("grid", "refresh", "split-early", "split-all")


def digest(x):
    return sha256(x.tobytes()).hexdigest()


def inverse_rows(scores, uniform):
    """Consume one supplied uniform per row in the original class order."""
    if scores.ndim != 2 or scores.shape[1] == 0 or uniform.shape != (len(scores),):
        raise ValueError("Expected one uniform per projected refresh row")
    if not ((uniform >= 0) & (uniform < 1)).all():
        raise ValueError("Uniform must be in [0, 1)")
    cdf = np.array(scores, dtype=np.float64, order="C", copy=True)
    if not len(scores):
        return np.empty(0, dtype=np.int64), cdf
    peak = cdf.max(axis=1)
    if not np.isfinite(peak).all():
        raise ValueError("An active row has invalid or zero positive mass")
    cdf -= peak[:, None]
    np.exp(cdf, out=cdf)
    np.cumsum(cdf, axis=1, out=cdf)
    choices = np.empty(len(cdf), dtype=np.int64)
    for i, (values, u, row) in enumerate(zip(cdf, uniform, scores, strict=True)):
        if u == 0:
            # A mathematically positive mass can underflow in the FP64 buffer.
            choices[i] = np.flatnonzero(np.isfinite(row))[0]
            continue
        limit = min(u * values[-1], np.nextafter(values[-1], 0.0))
        choice = np.searchsorted(values, limit, side="right")
        if not np.isfinite(row[choice]):
            raise ValueError("CDF crossed a zero-probability category")
        choices[i] = choice
    return choices, cdf


def bytes_of(a):
    return a.numel() * a.element_size()


def gather_project(head, feature, positions):
    gathered = feature.index_select(2, positions)
    scores = head(gathered)[0].T.numpy()
    return scores, bytes_of(gathered)


def row_blocks(head, feature, positions, uniform, dense_scores, block):
    score_hash, cdf_hash = sha256(), sha256()
    picks = np.empty(len(positions), dtype=np.int64)
    payments = []
    for start in range(0, len(positions), block):
        end = min(start + block, len(positions))
        part = positions[start:end]
        if dense_scores is None:
            scores, feature_bytes = gather_project(head, feature, part)
        else:
            scores, feature_bytes = dense_scores[part.numpy()], 0
        selected, cdf = inverse_rows(scores, uniform[start:end])
        picks[start:end] = selected
        score_hash.update(scores.tobytes())
        cdf_hash.update(cdf.tobytes())
        payments.append({
            "rows": len(part), "score_bytes": scores.nbytes,
            "hidden_gather_bytes": feature_bytes, "cpu_cdf_bytes": cdf.nbytes,
        })
        del scores, cdf
    return picks, score_hash.hexdigest(), cdf_hash.hexdigest(), payments


def generate(model, words, items, mode):
    """Research-only path with the actual model, refresh clock, and exact endpoint."""
    lengths = [item["bpe_length"] if len(words) > 256 else original.TARGET for item in items]
    widths = np.array([len(word) for word in words], dtype=np.int64)
    shape = (len(items), max(lengths))
    mask_rng = [torch.Generator().manual_seed(item["flow_seed"]) for item in items]
    draw_rng = [np.random.default_rng(np.random.SeedSequence([item["flow_seed"], DOMAIN])) for item in items]
    x = torch.zeros(shape, dtype=torch.int64)
    for i, (n, stream) in enumerate(zip(lengths, mask_rng, strict=True)):
        x[i, :n] = torch.randint(len(words), (n,), generator=stream)
    active = torch.arange(shape[1])[None, :] < torch.Tensor(lengths).long()[:, None]
    semantic = []
    account = []
    initial = digest(x.numpy())
    for step in range(original.pilot.STEPS - 1):
        state = digest(x.numpy())
        h = model.hidden(x, torch.full((len(items),), step / original.pilot.STEPS), active)
        full = model.head(h).transpose(1, 2) if mode == "grid" else None
        head_rows = shape[0] * shape[1] if full is not None else 0
        full_bytes = bytes_of(full) if full is not None else 0
        rows = []
        payments = []
        for i, (n, clock, draw) in enumerate(zip(lengths, mask_rng, draw_rng, strict=True)):
            mask = torch.rand(n, generator=clock) < 1 / (original.pilot.STEPS - step)
            positions = torch.nonzero(mask, as_tuple=True)[0]
            rng_before = draw.bit_generator.state
            uniform = draw.random(len(positions))
            block = BLOCK if mode.startswith("split") else max(1, len(positions))
            ids, scores, cdf, pay = row_blocks(
                model.head, h[i:i+1], positions, uniform, full[i].numpy() if full is not None else None, block,
            )
            x[i, positions] = torch.from_numpy(ids)
            if full is None:
                head_rows += len(positions)
            payments.extend(pay)
            rows.append({
                "positions": digest(positions.numpy()), "count": len(positions),
                "scores": scores, "cdf": cdf, "uniform": digest(uniform), "ids": digest(ids),
                "rng_before": rng_before, "rng_after": draw.bit_generator.state,
                "clock_after": digest(clock.get_state().numpy()),
            })
        semantic.append({"step": step, "state_before": state, "state_after": digest(x.numpy()), "draws": rows})
        account.append({
            "step": step, "projected_rows": head_rows,
            "projection_calls": 1 if full is not None else len(payments),
            "hidden_bytes": bytes_of(h), "grid_score_bytes": full_bytes, "chunks": payments,
        })
        del full, h

    preterminal = digest(x.numpy())
    h = model.hidden(x, torch.full((len(items),), 15 / 16), active)
    full = model.head(h).transpose(1, 2) if mode != "split-all" else None
    packed = []
    last = []
    for i, (n, item) in enumerate(zip(lengths, items, strict=True)):
        counts = []
        normalized = sha256()
        if full is None:
            def project(start, end):
                scores = model.head(h[i:i+1, :, start:end].contiguous())[0].T.numpy()
                counts.append({"rows": end - start, "score_bytes": scores.nbytes})
                return scores

            def confirm(_start, values, _dp, _extra):
                normalized.update(values.tobytes())

            tiled = terminal.exact_tiles(project, n, widths, original.TARGET,
                                         [item["constraint_seed"]], observer=confirm)
            ids, log_z = tiled.ids, tiled.log_z
            host_dp = tiled.grouped.nbytes + tiled.dp.nbytes
            endpoint_rng = tiled.rng_after[0]
        else:
            p, grouped, dp, ids, log_z, _ = exact_dense(
                full[i, :n].numpy(), widths, original.TARGET, [item["constraint_seed"]],
            )
            normalized.update(p.tobytes())
            host_dp = grouped.nbytes + dp.nbytes
            stream = np.random.default_rng(item["constraint_seed"])
            stream.random(n)
            endpoint_rng = stream.bit_generator.state
            del p, grouped, dp
        rgb = independent_rgb(words, ids)[0]
        packed.append((ids[0], rgb))
        last.append({"log_z": log_z, "ids": digest(ids), "rgb": digest(rgb),
                     "normalized_logits": normalized.hexdigest(), "host_dp_bytes": host_dp,
                     "endpoint_rng_after": endpoint_rng, "chunks": counts})
    end_account = {"hidden_bytes": bytes_of(h), "grid_score_bytes": bytes_of(full) if full is not None else 0,
                   "projected_rows": shape[0] * shape[1] if full is not None else
                   sum(c["rows"] for r in last for c in r["chunks"]),
                   "projection_calls": 1 if full is not None else sum(len(r["chunks"]) for r in last),
                   "rows": last}
    return packed, {"initial": initial, "early": semantic, "preterminal": preterminal,
                    "early_account": account, "terminal": end_account}


def budget(trace):
    early, final = trace["early_account"], trace["terminal"]
    early_explicit = []
    early_cdf = []
    for step in early:
        resident = step["hidden_bytes"] + step["grid_score_bytes"]
        extras = [r["score_bytes"] + r["hidden_gather_bytes"] for r in step["chunks"]]
        early_explicit.append(resident + max(extras, default=0))
        early_cdf.append(max((r["cpu_cdf_bytes"] for r in step["chunks"]), default=0))
    last_chunks = [p for row in final["rows"] for p in row["chunks"]]
    last_projection = max((p["score_bytes"] for p in last_chunks), default=0) + final["grid_score_bytes"]
    terminal_scores_and_hidden = final["hidden_bytes"] + last_projection
    early_head = sum(s["projected_rows"] for s in early)
    return {
        "early_explicit_tensor_max": max(early_explicit), "early_host_cdf_max": max(early_cdf),
        "terminal_scores_and_hidden_bound": terminal_scores_and_hidden,
        "projection_and_hidden_scope_max": max(max(early_explicit), terminal_scores_and_hidden),
        "terminal_host_dp_max": max(r["host_dp_bytes"] for r in final["rows"]),
        "actual_cpu_device_transfer_bytes": 0,
        "early_rows_for_cpu_host_scores_if_on_gpu": sum(c["rows"] for s in early for c in s["chunks"]),
        "end_rows_for_cpu_host_scores_if_on_gpu": final["projected_rows"],
        "early_projected_rows": early_head, "terminal_projected_rows": final["projected_rows"],
        "head_total_projected_rows": early_head + final["projected_rows"],
    }


def compare(model, words, items, mode, control):
    started = perf_counter()
    packets, trace = generate(model, words, items, mode)
    differences = []

    def check(equal, where):
        if not equal:
            differences.append(where)

    if control is not None:
        expected_packets, expected = control
        check(trace["initial"] == expected["initial"], "initial")
        for a, b in zip(trace["early"], expected["early"], strict=True):
            for key in ("state_before", "state_after"):
                check(a[key] == b[key], [a["step"], key])
            for i, (left, right) in enumerate(zip(a["draws"], b["draws"], strict=True)):
                for key in left:
                    check(left[key] == right[key], [a["step"], i, key])
        check(trace["preterminal"] == expected["preterminal"], "preterminal")
        for a, b in zip(trace["terminal"]["rows"], expected["terminal"]["rows"], strict=True):
            for key in ("ids", "rgb", "normalized_logits", "endpoint_rng_after", "log_z"):
                # In the byte-only law the exact length event is certain.
                if key == "log_z" and len(words) == 256:
                    check(abs(a[key] - b[key]) <= 1e-10, [15, key])
                else:
                    check(a[key] == b[key], [15, key])
        for a, b in zip(packets, expected_packets, strict=True):
            check(np.array_equal(a[0], b[0]), "endpoint_ids")
            check(np.array_equal(a[1], b[1]), "endpoint_rgb")
    return packets, trace, {"cpu_check_s": perf_counter() - started, "differences": differences, **budget(trace)}


def panel(out, name, model, words, items):
    control = None
    traces, costs, arrays = {}, {}, {}
    for mode in MODES:
        packets, trace, cost = compare(model, words, items, mode, control)
        if control is None:
            control = packets, trace
        traces[mode] = trace
        costs[mode] = cost
        arrays.update({f"{mode}_{key}_{i}": image[k] for i, image in enumerate(packets)
                       for k, key in enumerate(("ids", "rgb"))})
    path = out/"objects"/f"{name}.npz"
    np.savez_compressed(path, **arrays)
    fraction = 1 - costs["split-all"]["projection_and_hidden_scope_max"] / costs["refresh"]["projection_and_hidden_scope_max"]
    print(name, "rounds", sum(len(r["draws"]) for r in trace["early"]), "scope savings", fraction, flush=True)
    return {"name": name, "rows": items, "object_sha256": sha(path),
            "scope_reduction_fraction_vs_full_refresh": fraction, "cost": costs, "traces": traces}


def fixtures():
    raw = np.array([[-1000., -np.inf, 0.], [0., -np.inf, 0.], [-np.inf, 0., -np.inf]])
    scores = np.zeros((3, 6))
    scores[:, ::2] = raw
    noncontiguous = scores[:, ::2]
    picks, cdf = inverse_rows(noncontiguous, np.array([0., 0.5, np.nextafter(1., 0.)]))
    np.testing.assert_array_equal(picks, [0, 2, 1])
    np.testing.assert_array_equal(noncontiguous, raw)
    zeros, er = inverse_rows(scores[:0], np.empty(0))
    assert zeros.size == er.size == 0
    for scores, uniform in (([[0., np.nan]], .5), ([[0., np.inf]], .5),
                            ([[-np.inf, -np.inf]], .5), ([[0., 0.]], 1.)):
        try:
            inverse_rows(np.asarray(scores), np.array([uniform]))
        except ValueError:
            pass
        else:
            raise AssertionError("Rejected CDF fixture succeeded")
    return {"boundary_ids": picks.tolist(), "zero_refresh": True, "bad_rows_rejected": 4,
            "cdf_shape": list(cdf.shape), "terminal_checks": terminal.fixtures()}


def run(out):
    (out/"objects").mkdir(parents=True, exist_ok=False)
    fixed = read(ARCHIVE/"manifest.json")
    assert not fixed["reference_loaded"] and not fixed["official_manifest_accessed"]
    words, _, vocab, lengths = source.vocab_and_lengths()
    assert vocab == fixed["vocabulary_sha256"] and lengths == fixed["fitting_lengths_sha256"]
    raw_file = HIGH/"raw.pt"
    models = {seed: source.load_fixed(fixed["checkpoints"][str(seed)], fixed, seed) for seed in SEEDS}
    assert sha(raw_file) == read(Path(fixed["checkpoints"][str(SEEDS[0])]["path"]).parent/"protocol.json")["comparators"]["raw"]["weight_sha256"]
    raw = original.pilot.Endpoint(1280)
    raw.head = nn.Conv1d(24, 256, 1)
    raw.load_state_dict(torch.load(raw_file, weights_only=True, map_location="cpu"))
    raw.eval()
    rows = {seed: [dict(identity=name, flow_seed=v["flow_seed"], bpe_length=v["bpe_length"],
                        constraint_seed=v["endpoint_seeds"][0], seed=seed)
                   for name, v in fixed["rows"].items() if v["training_seed"] == seed] for seed in SEEDS}
    assert all(len(v) == 6 for v in rows.values())
    bound = [Path(__file__), Path(terminal.__file__), Path(original.__file__), Path(original.pilot.__file__),
             ROOT/"protocol.md", ARCHIVE/"manifest.json", raw_file]
    bound.extend(Path(fixed["checkpoints"][str(seed)]["path"]) for seed in SEEDS)
    source.save_json(out/"manifest.json", {"modes": MODES, "block": BLOCK, "uniform_domain": DOMAIN,
                                         "sha256": {str(p): sha(p) for p in bound}, "rows": rows})
    controls = fixtures()
    results, failures = [], []
    batches = [(f"bpe-{v['identity']}", models[seed], words, [v]) for seed in SEEDS for v in rows[seed]]
    batches += [(f"raw-{v['identity']}", raw, words[:256], [v]) for v in rows[SEEDS[0]]]
    batches += [("bpe-ragged-b2", models[SEEDS[0]], words, rows[SEEDS[0]][:2])]
    for name, model, vocabulary, items in batches:
        try:
            results.append(panel(out, name, model, vocabulary, items))
        except (ValueError, AssertionError, RuntimeError) as exc:
            failures.append({"name": name, "message": str(exc), "class": type(exc).__name__})
            print("FAIL", failures[-1], flush=True)
    strict_counts = {mode: sum(not r["cost"][mode]["differences"] for r in results) for mode in MODES}
    qualified = (len(results) == len(batches) and strict_counts["split-all"] == len(results)
                 and all(r["scope_reduction_fraction_vs_full_refresh"] >= .1 for r in results))
    source.save_json(out/"report.json", {"controls": controls, "results": results, "attempts": len(batches), "failures": failures,
                                       "strict_equal_counts": strict_counts,
                                       "device_scope_candidate": qualified, "actual_device": "cpu", "formal_reference_read": False})
    print("Scoped candidate", qualified, "failures", len(failures), flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    torch.set_num_threads(1)
    with torch.inference_mode():
        run(args.out)
