"""Measure candidate support on fixed CIFAR-10 windows and count physical spans."""

import argparse
from pathlib import Path
import time

import numpy as np
import psutil

import cifar10_window_loss_support as prior


coverage, rules, codecs, history = prior.coverage, prior.rules, prior.codecs, prior.history
RUN = Path("tmp/2026-12-01-cifar10-dense-support")
FIRST, STEP, PER_IMAGE, PHASE_MULTIPLIER, PHASE_ADD = 384, 112, 24, 37, 19
OVERLAP_CANDIDATES, PROBE_IMAGE_COUNT = 16, 60
BATCH = history.BATCH
PLAN = Path("docs/计划 Plan/研究专题 Research Topics/真实重切与损失引导选词.md")


def save_npz(path, **values):
    with path.open("xb") as stream:
        np.savez_compressed(stream, **values)


def cuts_for(owners, with_midpoints=False):
    phase = (PHASE_MULTIPLIER*owners+PHASE_ADD) % STEP
    core = FIRST+phase[:, None]+STEP*np.arange(PER_IMAGE)
    if not with_midpoints:
        return core
    between = core[:, :-1]+STEP//2
    return np.sort(np.concatenate((core, between), axis=1), axis=1)


def freeze(run):
    fit, _, _, receipts = prior.source_roles()
    owners = np.arange(len(fit))
    primary = cuts_for(owners)
    assert primary.shape == (6000, PER_IMAGE)
    assert primary.min() >= FIRST and primary.max() < codecs.GRID
    np.testing.assert_array_equal(np.diff(primary, axis=1), STEP)
    assert codecs.OLD < STEP < codecs.WINDOW
    labels = np.array([record["label"] for record in fit])
    selected = np.sort(np.concatenate([np.flatnonzero(labels == i)[:PROBE_IMAGE_COUNT] for i in range(10)]))
    assert len(selected) == 10*PROBE_IMAGE_COUNT
    overlap = cuts_for(selected, with_midpoints=True)
    np.testing.assert_array_equal(np.diff(overlap, axis=1), STEP//2)
    assert overlap.shape == (600, 2*PER_IMAGE-1)
    path = run / "schedule.npz"
    save_npz(path, fit_owners=owners, fit_cuts=primary, overlap_owners=selected, overlap_cuts=overlap)
    snapshot = run / "preregistered-topic.md"
    with snapshot.open("xb") as stream:
        stream.write(PLAN.read_bytes())
    prior.write_result(run / "protocol.json", {
        **receipts, "schedule_sha256": history.digest_file(path), "plan_sha256": history.digest_file(snapshot),
        "fit_targets": int(primary.size), "overlap_targets": int(overlap.size),
        "old_segment": codecs.OLD, "window": codecs.WINDOW, "cut_step": STEP,
        "full_window_overlap": codecs.WINDOW-STEP, "overlap_midpoint_stride": STEP//2,
        "required_pool": prior.REQUIRED, "min_actual_merges": prior.MIN_MERGES,
        "min_fit_images": prior.MIN_IMAGES, "candidate_cap": prior.MAX_POOL,
        "negative_probes_per_offset": 2, "checkpoint_actions": "SHA-256 only",
    })
    print("frozen", primary.shape, overlap.shape, flush=True)


def locked(run):
    protocol = history.read_json(run / "protocol.json")
    path = run / "schedule.npz"
    if history.digest_file(path) != protocol["schedule_sha256"]:
        raise ValueError("The frozen cut schedule changed")
    if history.digest_file(run/"preregistered-topic.md") != protocol["plan_sha256"]:
        raise ValueError("The frozen preregistration changed")
    return protocol, history.read_pack(path)


def fitting_context(run, role):
    protocol, cuts = locked(run)
    fit, _, _, evidence = prior.source_roles()
    checkpoint_key = "checkpoint_sha256_checked_without_loading"
    evidence[checkpoint_key] = {str(seed): fingerprint for seed, fingerprint in evidence[checkpoint_key].items()}
    if any(evidence[key] != protocol[key] for key in evidence):
        raise ValueError("Frozen fitting provenance changed")
    path = history.frozen(codecs.SOURCE, "fit-bytes.npy")
    images = np.load(path, mmap_mode="r", allow_pickle=False)
    prior.check_image_hashes(images, fit)
    owners, planned = cuts[f"{role}_owners"], cuts[f"{role}_cuts"]
    expected = cuts_for(owners, with_midpoints=role == "overlap")
    np.testing.assert_array_equal(planned, expected)
    rows, targets = np.repeat(owners, planned.shape[1]), planned.ravel()
    observed = codecs.windows(images, rows, targets)
    return images, rows, targets, observed


def collect_spans(parent, matching_rows, pair, base, geometry, observed):
    """Check actual tokenizer output against one appended rank, then recover scan spans."""
    size = len(parent["rows"])
    covered = np.zeros(size, dtype=bool)
    covered[matching_rows] = True
    offsets = parent["cuts"] % codecs.BLOCK
    probes = np.concatenate([np.flatnonzero(~covered & (offsets == offset))[:2] for offset in range(codecs.BLOCK)])
    tested = np.sort(np.concatenate((matching_rows, probes)))
    if len(tested) == 0:
        raise ValueError("The validation needs an observable window")
    codec = rules.vocabulary(pair, base, strict=True)
    block = rules.take(parent, tested)
    start = time.perf_counter()
    actual = codecs.encode(observed[tested], block["cuts"], "diff", codec, geometry)
    codecs.verify_streams(actual, observed[tested], block["cuts"], "diff", codec)
    encoding_s = time.perf_counter()-start
    predicted = rules.actual_append(block, pair)
    packed, lengths = codecs.pack(actual)
    np.testing.assert_array_equal(lengths, predicted["lengths"])
    np.testing.assert_array_equal(packed, predicted["ids"])
    change = lengths != block["lengths"]
    np.testing.assert_array_equal(change, covered[tested])
    actual_window = tested[change]

    widths = np.zeros(codecs.PAD+1, dtype=np.int16)
    widths[:256] = 1
    for word, expansion in codec.words.items():
        widths[word] = len(expansion)
    seen_symbol = packed == rules.NEW_ID
    window_index, column = np.nonzero(seen_symbol)
    latest = widths[packed].cumsum(1)[window_index, column]+block["cuts"][window_index]-codecs.WINDOW
    earliest = latest-widths[rules.NEW_ID]
    lower = block["cuts"][window_index]-codecs.WINDOW
    if (earliest < lower).any() or (latest > lower+codecs.OLD).any():
        raise ValueError("An appended rule consumed the literal tail or an unobserved byte")
    spans = np.stack((block["rows"][window_index], earliest, latest), axis=1).astype(np.int32)
    if len(spans) != int((block["lengths"]-lengths).sum()):
        raise ValueError("Actual merged occurrences do not explain token positions saved")
    unique = np.unique(spans, axis=0)
    report = {
        "merges": len(spans), "changed_targets": len(actual_window), "images": int(np.unique(spans[:, 0]).size),
        "unique_physical_spans": len(unique), "duplicate_span_occurrences": len(spans)-len(unique),
        "unique_span_images": int(np.unique(unique[:, 0]).size), "negative_windows_reencoded": len(probes),
        "reencoded_windows": len(actual), "actual_tokenize_and_decode_s": encoding_s,
    }
    return report, spans, actual_window, lengths[change]


def parent_packet(images, rows, cuts, observed, base, geometry):
    started = time.monotonic()
    packet = coverage.encode(observed, rows, cuts, images[rows, cuts], base, geometry)
    elapsed = time.monotonic()-started
    return packet, {"targets": len(rows), "images": int(np.unique(rows).size),
                    "codec_s_including_roundtrip": elapsed,
                    "outside_flip_checks": coverage.verify_future(images, packet, base, geometry)}


def fitting_main(run):
    base, geometry = codecs.fixed_codec("diff"), codecs.geometry()
    images, rows, cuts, observed = fitting_context(run, "fit")
    parent, prefix = parent_packet(images, rows, cuts, observed, base, geometry)
    indexed = time.monotonic()
    occurrences = coverage.occurrences(parent)
    positions = occurrences[0]
    order = sorted(positions, key=lambda key: (-positions[key][1], key))
    indexing_s = time.monotonic()-indexed
    bound = sum(positions[key][1] >= prior.MIN_MERGES for key in order)
    existing, added = set(base.words.values()), set()
    tested, passed, artifacts = [], [], {}
    for index, key in enumerate(order[:bound]):
        pair = divmod(key, rules.ALPHABET)
        expansion = base.words[pair[0]]+base.words[pair[1]]
        candidate = {"pair": pair, "expansion": expansion.hex(), "raw_frequency": positions[key][1]}
        if expansion in existing or expansion in added:
            candidate["status"] = "expansion_collision"
        else:
            hits = np.unique(coverage.matched_hits(occurrences, key, pair))
            report, spans, _, _ = collect_spans(parent, hits, pair, base, geometry, observed)
            if report["duplicate_span_occurrences"]:
                raise ValueError("The disjoint early portions produced repeated physical spans")
            candidate.update(report)
            if report["merges"] >= prior.MIN_MERGES and report["images"] >= prior.MIN_IMAGES:
                candidate["status"] = "eligible"
                added.add(expansion)
                candidate["witness_key"] = f"span_{len(passed)}"
                artifacts[candidate["witness_key"]] = spans
                passed.append(candidate)
            else:
                candidate["status"] = "insufficient_support"
        tested.append(candidate)
        if index % 32 == 31:
            print("rank screened", index+1, "eligible", len(passed), flush=True)
        if len(passed) == prior.MAX_POOL:
            break
    witness = run / "dense-candidate-spans.npz"
    save_npz(witness, **artifacts)
    primary = {
        "prefix": prefix, "distinct_adjacent_pairs": len(order), "raw_frequency_at_least_200": bound,
        "highest_frequency_excluded_by_bound": positions[order[bound]][1] if bound < len(order) else None,
        "checked_pairs": len(tested), "remaining_frequency_eligible_unexamined_after_cap": bound-len(tested),
        "indexing_s": indexing_s, "candidate_cap": prior.MAX_POOL, "required_pool": prior.REQUIRED,
        "tested": tested, "eligible": passed, "passes_candidate_gate": len(passed)>=prior.REQUIRED,
        "span_file_sha256": history.digest_file(witness),
    }
    prior.write_result(run / "dense-support.json", primary)
    print("main", prefix, "pool", len(passed), "raw bound", bound, flush=True)


def admitted(run):
    doc = history.read_json(run / "dense-support.json")
    path = run / "dense-candidate-spans.npz"
    if history.digest_file(path) != doc["span_file_sha256"]:
        raise ValueError("Candidate spans changed after qualification")
    return doc["eligible"], history.read_pack(path)


def overlap_check(run):
    base, geometry = codecs.fixed_codec("diff"), codecs.geometry()
    images, rows, cuts, observed = fitting_context(run, "overlap")
    parent, prefix = parent_packet(images, rows, cuts, observed, base, geometry)
    candidates, dense_spans = admitted(run)
    occurrences = coverage.occurrences(parent)
    results, evidence = [], {}
    for rank, candidate in enumerate(candidates[:OVERLAP_CANDIDATES]):
        pair = tuple(candidate["pair"])
        key = pair[0]*rules.ALPHABET+pair[1]
        hits = np.unique(coverage.matched_hits(occurrences, key, pair))
        report, spans, _, _ = collect_spans(parent, hits, pair, base, geometry, observed)
        primary = dense_spans[candidate["witness_key"]]
        primary = primary[np.isin(primary[:, 0], np.unique(rows))]
        first, later = (set(map(tuple, table.tolist())) for table in (primary, spans))
        if not first <= later:
            raise ValueError("Midpoint windows changed a previously observed span")
        report.update(pair=pair, primary_subset_spans=len(first), extra_occurrences=len(spans)-len(first),
                      new_physical_spans=len(later)-len(first))
        assert report["extra_occurrences"] == report["new_physical_spans"]+report["duplicate_span_occurrences"]
        results.append(report)
        evidence[f"span_{rank}"] = spans
    path = run / "overlap-spans.npz"
    save_npz(path, **evidence)
    prior.write_result(run / "overlap-support.json", {
        "prefix": prefix, "main_cuts_per_image": PER_IMAGE, "additional_midpoints": PER_IMAGE-1,
        "reports": results, "span_file_sha256": history.digest_file(path),
    })
    print("midpoints", len(results), "duplicated", sum(s["duplicate_span_occurrences"] for s in results), flush=True)


def selection_dispatch(run):
    base, geometry = codecs.fixed_codec("diff"), codecs.geometry()
    _, dev, selected, _ = prior.source_roles()
    parent, observed, prefix = prior.selection_panel(dev, selected, base, geometry)
    candidates, _ = admitted(run)
    occurrences = coverage.occurrences(parent)
    n = len(parent["rows"])
    reports, outputs = [], {}
    for i, candidate in enumerate(candidates):
        pair = tuple(candidate["pair"])
        key = pair[0]*rules.ALPHABET+pair[1]
        hits = np.unique(coverage.matched_hits(occurrences, key, pair))
        next_report, _, changed, lengths = collect_spans(parent, hits, pair, base, geometry, observed)
        parent_lengths = parent["lengths"]
        updated = parent_lengths.copy()
        updated[changed] = lengths
        natural = updated.reshape(-1, BATCH).max(axis=1)
        expected = parent_lengths.reshape(-1, BATCH).max(axis=1)
        needed = np.unique(changed//BATCH)
        unchanged = np.setdiff1d(np.arange(n//BATCH), needed)
        np.testing.assert_array_equal(natural[unchanged], expected[unchanged])
        assert needed.size*BATCH >= len(changed)
        next_report.update(pair=pair, batches_changed=int(needed.size), full_b8=n//BATCH,
                           dispatched_original_targets=int(needed.size*BATCH),
                           unmodified_targets_within_dispatch=int(needed.size*BATCH-len(changed)),
                           actual_padded=int(natural.sum()*BATCH), dispatched_padded=int(natural[needed].sum()*BATCH))
        reports.append(next_report)
        outputs.update({f"changed_{i}": changed, f"batch_starts_{i}": needed*BATCH, f"changed_lengths_{i}": lengths})
    path = run / "selection-dispatch.npz"
    save_npz(path, **outputs)
    prior.write_result(run / "selection-dispatch.json", {
        "selection": prefix, "candidates": len(candidates), "reports": reports, "witness_sha256": history.digest_file(path),
        "one_seed_full_candidate_batches": sum(r["full_b8"] for r in reports),
        "one_seed_dispatched_candidate_batches": sum(r["batches_changed"] for r in reports),
        "tokenize_and_decode_s": sum(r["actual_tokenize_and_decode_s"] for r in reports),
        "network_evaluated": False,
    })
    print("dispatch", len(candidates), sum(r["full_b8"] for r in reports), sum(r["batches_changed"] for r in reports),
          flush=True)


def verify_dispatch(run):
    base, geometry = codecs.fixed_codec("diff"), codecs.geometry()
    _, dev, selected, _ = prior.source_roles()
    parent, observed, _ = prior.selection_panel(dev, selected, base, geometry)
    candidates, _ = admitted(run)
    account = history.read_json(run / "selection-dispatch.json")
    dispatch_path = run / "selection-dispatch.npz"
    if history.digest_file(dispatch_path) != account["witness_sha256"]:
        raise ValueError("The proposed dispatch changed after selection accounting")
    witness = history.read_pack(dispatch_path)
    cases = sorted({0, len(candidates)//2, len(candidates)-1}) if candidates else []
    result = []
    for i in cases:
        pair = tuple(candidates[i]["pair"])
        actual_codec = rules.vocabulary(pair, base, strict=True)
        start = time.perf_counter()
        words = codecs.encode(observed, parent["cuts"], "diff", actual_codec, geometry)
        codecs.verify_streams(words, observed, parent["cuts"], "diff", actual_codec)
        full_s = time.perf_counter()-start
        ids, lengths = codecs.pack(words)
        changed = np.flatnonzero(coverage.different({"ids": ids, "lengths": lengths}, parent))
        batches = np.flatnonzero(np.isin(np.arange(len(lengths)), changed).reshape(-1, BATCH).any(1))*BATCH
        np.testing.assert_array_equal(changed, witness[f"changed_{i}"])
        np.testing.assert_array_equal(batches, witness[f"batch_starts_{i}"])
        np.testing.assert_array_equal(lengths[changed], witness[f"changed_lengths_{i}"])
        assert int(lengths.reshape(-1, BATCH).max(1).sum()*BATCH) == account["reports"][i]["actual_padded"]
        selective, _, _, _ = collect_spans(parent, changed, pair, base, geometry, observed)
        result.append({"rank_zero_based": i, "pair": pair, "full_windows": len(lengths),
                       "changed_windows": len(changed), "changed_batches": len(batches),
                       "full_frontend_tokenize_and_decode_s": full_s,
                       "selected_frontend_tokenize_and_decode_s": selective["actual_tokenize_and_decode_s"],
                       "selected_frontend_reencoded_windows": selective["reencoded_windows"]})
    prior.write_result(run / "dispatch-full-check.json", {
        "proof": result, "unchanged_batches_exact": True, "inference_not_executed": True,
    })
    print("dispatch-full-check", result, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    stages = {"freeze": freeze, "support": fitting_main, "overlap": overlap_check,
              "dispatch": selection_dispatch, "verify-dispatch": verify_dispatch}
    parser.add_argument("stage", choices=stages)
    parser.add_argument("--run", type=Path, default=RUN)
    parser.add_argument("--cpu", type=int, required=True)
    args = parser.parse_args()
    psutil.Process().cpu_affinity([args.cpu])
    history.configure_cpu()
    stages[args.stage](args.run)
