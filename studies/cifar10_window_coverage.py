"""Compare frozen-model likelihood under two equal-budget BPE continuations."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np
from tokenizers import Tokenizer

import cifar10_window_loss_dense as dense


study, rules, window, codecs, history = dense.study, dense.rules, dense.window, dense.codecs, dense.history
OLD_RUN = Path("tmp/2026-11-30-cifar10-window-loss")
RUN = Path("tmp/2026-11-30-cifar10-window-coverage")
PARENT_RULES, ADDED, POOL = 1024, 128, 512
FIRST_ID, MIN_FIT_IMAGES = 768, 16
ARMS = ("parent", "frequency", "coverage")
GROUP, LIMIT_SECONDS = 50, 22 * 60
SEEDS = history.SEEDS


def tokenized(images, rows, cuts, codec, geometry):
    source = codecs.windows(images, rows, cuts)
    return encode(source, rows, cuts, images[rows, cuts], codec, geometry)


def encode(source, rows, cuts, labels, codec, geometry):
    streams = codecs.encode(source, cuts, "diff", codec, geometry)
    codecs.verify_streams(streams, source, cuts, "diff", codec)
    ids, lengths = codecs.pack(streams)
    return {"rows": rows, "cuts": cuts, "labels": labels, "ids": ids, "lengths": lengths}


def occurrences(data):
    left, right, valid = rules.adjacent(data)
    rows, columns = np.nonzero(valid)
    codes = left[valid].astype(np.int64) * rules.ALPHABET + right[valid]
    index = np.argsort(codes, kind="stable")
    keys, starts, counts = np.unique(codes[index], return_index=True, return_counts=True)
    items = {int(key):(int(start), int(count)) for key, start, count in zip(keys, starts, counts, strict=True)}
    return items, rows[index], columns[index]


def matched_hits(occurrence, key, pair):
    items, rows, columns = occurrence
    first, count = items.get(key, (0, 0))
    found = rows[first:first+count]
    if pair[0] != pair[1]:
        return found
    last_row, last_column = -1, -2
    keep = []
    for row, column in zip(found, columns[first:first+count], strict=True):
        if row != last_row or column != last_column+1:
            keep.append(row)
            last_row, last_column = row, column
    return np.array(keep, dtype=np.int64)


def candidate_pool(fit, select, base):
    fit_index, select_index = occurrences(fit), occurrences(select)
    fit_pairs = fit_index[0]
    order = sorted(fit_pairs, key=lambda key: (-fit_pairs[key][1], key))
    words = set(base.words.values())
    candidates, select_hits = [], []
    for key in order:
        pair = divmod(key, rules.ALPHABET)
        expansion = base.words[pair[0]] + base.words[pair[1]]
        if expansion in words:
            continue
        supported = matched_hits(fit_index, key, pair)
        image_count = len(np.unique(fit["rows"][supported]))
        if image_count < MIN_FIT_IMAGES:
            continue
        found = np.unique(matched_hits(select_index, key, pair))
        new_id = FIRST_ID + len(candidates)
        if new_id in base.words or new_id >= codecs.vq.CODE_FIRST:
            raise ValueError("A candidate ID collided with the shared representation")
        candidates.append({"pair": pair, "id": new_id, "expansion": expansion.hex(),
                           "fit_frequency": fit_pairs[key][1], "fit_merges": len(supported),
                           "fit_images": image_count, "select_targets": len(found),
                           "select_images": len(np.unique(select["rows"][found]))})
        select_hits.append(found)
        words.add(expansion)
        if len(candidates) == POOL:
            break
    if len(candidates) < ADDED:
        raise ValueError("Too few legal shared candidate pairs")
    return candidates, select_hits


def choose_coverage(rows, edge, hits):
    if not edge.any():
        raise ValueError("Strong-edge coverage panel is empty")
    owners = [np.unique(rows[found]) for found in hits]
    covered = np.zeros(len(rows), dtype=bool)
    seen = np.zeros(int(rows.max())+1, dtype=bool)
    edge_hits = [found[edge[found]] for found in hits]
    n, e, m = len(rows), int(edge.sum()), len(np.unique(rows))
    # Integer common denominator keeps exact ties in the locked frequency order.
    remaining = list(range(len(hits)))
    selected = []
    for _ in range(ADDED):
        gain = [np.count_nonzero(~covered[hits[i]]) * e * m
                + np.count_nonzero(~covered[edge_hits[i]]) * n * m
                + np.count_nonzero(~seen[owners[i]]) * e * n for i in remaining]
        chosen = remaining.pop(int(np.argmax(gain)))
        selected.append(chosen)
        covered[hits[chosen]] = True
        seen[owners[chosen]] = True
    return selected


def vocabulary(base, entries):
    raw = json.loads(rules.PREFIX.read_text(encoding="utf-8"))
    model = raw["model"]
    native = model["vocab"]
    if len(model["merges"]) != PARENT_RULES:
        raise ValueError("A shared parent rank was modified")
    names = {int(base.remap[i]): word for word, i in native.items()}
    remap, words = base.remap.tolist(), dict(base.words)
    for rule in entries:
        left, right = (names[token] for token in rule["pair"])
        word = left + right
        symbol = rule["id"]
        if word in native or symbol in words:
            raise ValueError("The appended grammar conflicts with an existing word")
        native[word] = len(native)
        model["merges"].append([left, right])
        remap.append(symbol)
        words[symbol] = bytes.fromhex(rule["expansion"])
    return codecs.Codec(Tokenizer.from_str(json.dumps(raw)), np.array(remap, dtype=np.uint16), words)


def different(left, right):
    a, b = left["ids"], right["ids"]
    width = min(a.shape[1], b.shape[1])
    return (left["lengths"] != right["lengths"]) | np.any(a[:, :width] != b[:, :width], axis=1)


def support(rows, edge, changed):
    return {"targets": int(changed.sum()), "targets_total": len(changed),
            "target_fraction": float(changed.mean()), "edge": int((changed & edge).sum()),
            "edge_total": int(edge.sum()), "edge_fraction": float(changed[edge].mean()),
            "images": len(np.unique(rows[changed]))}


def verify_future(images, data, codec, geometry):
    cuts = data["cuts"]
    selection = np.concatenate([np.flatnonzero(cuts % codecs.BLOCK == slot)[:8]
                                for slot in range(codecs.BLOCK)])
    rows, cuts = data["rows"][selection], cuts[selection]
    mutated = np.array(images[rows], copy=True)
    indexes = np.arange(codecs.GRID)
    outside = (indexes >= cuts[:, None]) | (indexes < cuts[:, None]-codecs.WINDOW)
    mutated[outside] ^= 255
    encoded = tokenized(mutated, np.arange(len(rows)), cuts, codec, geometry)
    if np.any(encoded["labels"] == data["labels"][selection]) or different(
        encoded, rules.take(data, selection)
    ).any():
        raise ValueError("An unobserved byte affected a model input")
    return len(selection)


def lock(run):
    history.event("window_coverage.lock_start")
    fit_ids, dev_ids, selection, evaluation = rules.identity_rows()
    original = history.read_json(OLD_RUN/"roles.json")
    np.testing.assert_array_equal(selection, original["selection_rows"])
    np.testing.assert_array_equal(evaluation, original["evaluation_rows"])
    if history.digest_file(rules.PREFIX) != original["vocab_prefix_sha256"]:
        raise ValueError("The shared rule file changed")
    select = rules.frozen(OLD_RUN, "select-prefix.npz")
    rows, cuts = select["rows"], select["cuts"]
    np.testing.assert_array_equal(np.unique(rows), selection)
    images = rules.dev_images()
    for i in selection:
        image = codecs.vq.unscan(images[i]).transpose(1, 2, 0)
        if sha256(image.tobytes()).hexdigest() != dev_ids[i]["sha256"]:
            raise ValueError("Selection image identities changed")
    np.testing.assert_array_equal(select["labels"], images[rows, cuts])
    source = codecs.windows(images, rows, cuts)
    _, edge = rules.edge_flags(images, rows, cuts)
    seed = SEEDS[0]
    fit = rules.fit_data(seed)
    unique = np.sort(np.unique(fit["rows"]*codecs.GRID + fit["cuts"], return_index=True)[1])
    base, geometry = codecs.fixed_codec("diff"), codecs.geometry()
    fit = rules.take(fit, unique)
    candidates, hits = candidate_pool(fit, select, base)
    orders = {"frequency": list(range(ADDED)), "coverage": choose_coverage(rows, edge, hits)}
    for candidate, hit in zip(candidates, hits, strict=True):
        candidate["select_edge_targets"] = int(edge[hit].sum())
    data = {"parent": select}
    codecs_by_arm = {"parent": base}
    fit_support = {}
    fit_images, _, _, _ = window.panel(f"fit-{seed}")
    for arm, order in orders.items():
        codec = vocabulary(base, [candidates[i] for i in order])
        codec.tokenizer.save(str(run/f"{arm}-1152.json"))
        codecs_by_arm[arm] = codec
        data[arm] = encode(source, rows, cuts, select["labels"], codec, geometry)
        replay = tokenized(fit_images, fit["rows"], fit["cuts"], codec, geometry)
        np.testing.assert_array_equal(replay["labels"], fit["labels"])
        fit_changed = different(replay, fit)
        fit_support[arm] = {"targets": int(fit_changed.sum()), "total": len(fit_changed),
                            "images": len(np.unique(fit["rows"][fit_changed])),
                            "active_saved": int(fit["lengths"].sum()-replay["lengths"].sum())}
    changes = {"coverage_parent": different(data["coverage"], select),
               "frequency_parent": different(data["frequency"], select),
               "coverage_frequency": different(data["coverage"], data["frequency"])}
    coverage = {key: support(rows, edge, value) for key, value in changes.items()}
    absolute, relative = coverage["coverage_parent"], coverage["coverage_frequency"]
    passed = (absolute["target_fraction"] >= .10 and absolute["edge_fraction"] >= .10
              and absolute["images"] >= 300 and relative["target_fraction"] >= .05
              and relative["edge_fraction"] >= .05 and relative["images"] >= 200)
    samples = {arm: verify_future(images, data[arm], codecs_by_arm[arm], geometry) for arm in ARMS}
    positions = {arm: codecs.position_account(data[arm]["ids"], data[arm]["lengths"], "diff") for arm in ARMS}
    arrays = {name: select[name] for name in ("rows", "cuts", "labels")}
    arrays["edge"] = edge
    for arm, values in data.items():
        for name in ("ids", "lengths"):
            arrays[f"{arm}-{name}"] = values[name]
    np.savez_compressed(run/"coverage-panel.npz", **arrays)
    vocabulary_hashes = {arm: history.digest_file(run/f"{arm}-1152.json") for arm in orders}
    history.save_json(run/"locked.json", {
        "fit_images": len(fit_ids), "selected_rows": selection.tolist(), "locked_evaluation_images": len(evaluation),
        "role_sha256": history.digest_file(OLD_RUN/"roles.json"), "shared_parent_sha256": original["vocab_prefix_sha256"],
        "vocabularies_sha256": vocabulary_hashes, "panel_sha256": history.digest_file(run/"coverage-panel.npz"),
        "candidates": candidates, "orders": orders, "fit_support": fit_support, "selection_support": coverage,
        "future_isolation_samples": samples, "positions": positions, "coverage_gate": passed,
    })
    history.event("window_coverage.lock_complete", gate=passed, targets=len(rows), coverage=coverage,
                  positions={arm: row["actual_padded"] for arm, row in positions.items()})


def panel_data(images, owners, encoders, geometry):
    parent, source = dense.make_base(images, owners, encoders["parent"], geometry)
    rows, cuts, labels = (parent[key] for key in ("rows", "cuts", "labels"))
    data = {"parent": parent, **{arm: encode(source, rows, cuts, labels, encoders[arm], geometry)
                               for arm in ARMS[1:]}}
    _, edge = rules.edge_flags(images, rows, cuts)
    return data, edge


def model_bank(encoders, geometry):
    result = {}
    for seed in SEEDS:
        checkpoint = study.weights(seed)
        for arm, encoder in encoders.items():
            result[arm, seed] = window.routing.TokenReadout("diff", encoder, geometry).eval()
            result[arm, seed].load_state_dict(checkpoint)
    return result


def scope_summary(left, right, rows, mask, classes):
    if not mask.any():
        return {"targets": 0}
    return {"targets": int(mask.sum()), "images": len(np.unique(rows[mask])),
            "nll_coverage": float(left[mask].mean(dtype=np.float64)),
            "nll_reference": float(right[mask].mean(dtype=np.float64)),
            "paired": window.subset_delta(left, right, rows, mask, classes)}


def report(run, groups, classes):
    keys = ("rows", "edge", "different-frequency", "different-parent",
            *(f"{arm}-{seed}" for arm in ARMS for seed in SEEDS))
    arrays = {key: np.concatenate([group[key] for group in groups]) for key in keys}
    rows, edge = arrays["rows"], arrays["edge"]
    result = {"images": len(np.unique(rows)), "targets": len(rows), "arms": {}, "comparisons": {}}
    for arm in ARMS:
        result["arms"][arm] = {"positions": sum(int(group[f"shape-{arm}"].prod(1).sum()) for group in groups),
                               "active": sum(int(group[f"lengths-{arm}"].sum()) for group in groups),
                               "nll_by_seed": {seed: float(arrays[f"{arm}-{seed}"].mean(dtype=np.float64))
                                               for seed in SEEDS}}
    for ref in ("frequency", "parent"):
        changed = arrays[f"different-{ref}"]
        left = np.stack([arrays[f"coverage-{seed}"] for seed in SEEDS]).astype(np.float64)
        right = np.stack([arrays[f"{ref}-{seed}"] for seed in SEEDS]).astype(np.float64)
        scopes = {"all": np.ones(len(rows), dtype=bool), "changed": changed, "unchanged": ~changed,
                  "strong_edge": edge, "strong_edge_changed": edge & changed}
        result["comparisons"][ref] = {
            key: scope_summary(left.mean(0), right.mean(0), rows, flag, classes) for key, flag in scopes.items()
        }
        result["comparisons"][ref]["max_unchanged"] = float(np.max(np.abs((left-right)[:, ~changed]), initial=0.))
        result["comparisons"][ref]["by_seed"] = {seed: float((left[i]-right[i]).mean())
                                                  for i, seed in enumerate(SEEDS)}
        result["comparisons"][ref]["coverage"] = support(rows, edge, changed)
    history.save_json(run/f"frozen-report-{len(np.unique(rows)):03d}.json", result)
    return result


def locked_codecs(run, locked):
    base = codecs.fixed_codec("diff")
    if history.digest_file(rules.PREFIX) != locked["shared_parent_sha256"]:
        raise ValueError("Parent vocabulary changed after the coverage lock")
    encoders = {"parent": base}
    for arm in ARMS[1:]:
        filename = run/f"{arm}-1152.json"
        entries = [locked["candidates"][i] for i in locked["orders"][arm]]
        codec = vocabulary(base, entries)
        if (history.digest_file(filename) != locked["vocabularies_sha256"][arm]
                or json.loads(codec.tokenizer.to_str()) != json.loads(filename.read_text(encoding="utf-8"))):
            raise ValueError("A locked rank list or tokenizer changed")
        encoders[arm] = codec
    return encoders


def frozen_score(run):
    start = time.monotonic()
    locked = history.read_json(run/"locked.json")
    if not locked["coverage_gate"]:
        history.event("window_coverage.score_skipped", reason="Actual recut coverage failed the locked gate")
        return
    if history.digest_file(OLD_RUN/"roles.json") != locked["role_sha256"]:
        raise ValueError("Image roles changed after the coverage lock")
    _, identities, selection, _ = rules.identity_rows()
    np.testing.assert_array_equal(selection, locked["selected_rows"])
    by_class = [sorted((i for i in selection if identities[i]["label"] == label),
                       key=lambda i: identities[i]["sha256"]) for label in range(10)]
    owners = np.array(by_class).ravel(order="F")
    images, geometry = rules.dev_images(), codecs.geometry()
    encoders = locked_codecs(run, locked)
    models = model_bank(encoders, geometry)
    classes = np.array([item["label"] for item in identities])
    groups = []
    for upper in range(GROUP, len(owners)+1, GROUP):
        if time.monotonic()-start >= LIMIT_SECONDS:
            break
        tick = time.monotonic()
        data, edge = panel_data(images, owners[upper-GROUP:upper], encoders, geometry)
        shared = data["parent"]
        output = {key: shared[key] for key in ("rows", "cuts", "labels")}
        output["edge"] = edge
        for ref in ("parent", "frequency"):
            output[f"different-{ref}"] = different(data["coverage"], data[ref])
        for arm, value in data.items():
            output[f"lengths-{arm}"] = value["lengths"]
            for seed in SEEDS:
                nll, shapes = study.odds(value, models[arm, seed])
                output[f"{arm}-{seed}"] = nll
                output[f"shape-{arm}"] = shapes
                history.event("window_coverage.arm", images=upper, arm=arm, seed=seed,
                              targets=len(nll), seconds=time.monotonic()-tick)
        np.savez_compressed(run/f"frozen-group-{upper:03d}.npz", **output)
        groups.append(output)
        verified = report(run, groups, classes)
        history.event("window_coverage.group_complete", images=upper, seconds=time.monotonic()-tick,
                      padded={arm: stats["positions"] for arm, stats in verified["arms"].items()})
    if not groups:
        raise ValueError("The budget expired before a complete set of matched forward passes")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("lock", "score"))
    parser.add_argument("--run", type=Path, default=RUN)
    args = parser.parse_args()
    history.configure_cpu()
    if args.stage == "lock":
        lock(args.run)
    else:
        frozen_score(args.run)


if __name__ == "__main__":
    main()
