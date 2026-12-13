"""Isolate cross-tile prediction and check the placement of causal cut points."""

import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np
import psutil

import irregular_domain_codec as codec
import irregular_domain_study as study
import irregular_real_codec as wire
import irregular_real_pixels as pixels
import irregular_real_study as main


DENSE = (5, 15, 35, 45, 55, 65, 85, 95)
OPEN = "tile-local"
VARIANTS = ("axis", "axis16", "local16", "open-fixed-table", "open-refit")


def inputs(run, dataset, panel):
    if panel == "registered":
        return list(main.cases(run, dataset, "development", "development"))
    images, masks, identities = pixels.frozen(run, dataset, "development")
    result = []
    for family_id, family in enumerate(pixels.FAMILIES):
        for percent in DENSE:
            for i in range(48):
                states, target = pixels.snapshot(masks[i, family_id], percent)
                row = dict(image=i, source_id=identities[i]["id"], family=family, percent=percent, target=target,
                           observed=states.count(codec.OBSERVED), state_sha256=sha256(states).hexdigest())
                result.append((row, images[i], states))
    return result


def output_rows(path, cases, prefit, reuse):
    receipt = study.read(path.with_name(path.name.replace("-rows.jsonl", "-receipt.json")))
    if study.digest(path) != receipt["artifacts"][path.name]:
        raise ValueError("the recorded predecessor rows changed")
    data = study.read_lines(path)
    if len(data) != len(cases) or any(any(official[key] != value for key, value in expected.items())
                                     for official, (expected, _, _) in zip(data, cases, strict=True)):
        raise ValueError("the previously measured image, support or cut changed")
    out = {}
    for name in prefit:
        archive = path.with_name(path.name.replace("-development-rows.jsonl", f"-{name}-development.npz"))
        study.checked(archive, receipt["artifacts"][archive.name])
        rows = [dict(counts=item["arms"][name]["counts"], length=item["arms"][name]["length"],
                     worst=item["arms"][name].get("worst_scalar"), eligible=item["arms"][name].get("eligible"),
                     candidates=len(item.get("probe_candidates", ()))) for item in data]
        paid = main.pad_account(archive, [row["length"] for row in rows])
        out[reuse[name]] = rows, paid
    return out


def encode_cases(path, cases, layout, vocab):
    records, measures = [], []
    checked_reads = tested_hidden = 0
    for row, image, states in cases:
        target = row["target"]
        view = pixels.grids(image, states)
        atoms, counts, _ = wire.pack(view, layout, vocab, target)
        if wire.decode(atoms, image.shape[2], target is not None, layout, vocab) != (target, view):
            raise ValueError("the boundary experiment lost a visible integer")
        candidates, eligible, worst = [], [], 0
        if target is not None:
            candidates = [p for p in wire.points_at(target, image.shape[1]) if p is not None and states[p] == codec.OBSERVED]
            sizes = wire.closures(codec.routes(image.shape[1], states, layout))
            eligible = [p for p in candidates if sizes[p] <= wire.READ_CAP]
            worst = max(sizes.values(), default=0)
            if row["image"] < 2:
                alt = image.copy()
                alt.reshape(-1, image.shape[2])[np.frombuffer(states, dtype=np.uint8) != codec.OBSERVED] ^= 255
                if atoms != wire.pack(pixels.grids(alt, states), layout, vocab, target)[0]:
                    raise ValueError("the boundary diagnostic has a future or hole dependency")
                tested_hidden += 1
                reader = wire.Readable(atoms, image.shape[2], layout, vocab)
                for point in eligible:
                    if reader.read(point)[0] != tuple(map(int, image.reshape(-1, image.shape[2])[point])):
                        raise ValueError("the exact bounded query changed after changing the anchor protocol")
                    checked_reads += 1
                for blocked in (target, *(p for p in candidates if p not in eligible)):
                    main.expect_reject(lambda: reader.read(blocked))
        records.append(atoms)
        measures.append(dict(counts=counts, length=len(atoms), worst=worst if target is not None else None,
                             eligible=len(eligible) if target is not None else None, candidates=len(candidates)))
    indices = np.arange(len(records), dtype=np.int32).reshape(-1, study.BATCH)
    with path.open("xb") as stream:
        np.savez_compressed(stream, **study.pad_examples(records, indices))
    paid = main.pad_account(path, [row["length"] for row in measures])
    return (measures, paid), dict(hidden_perturbations=tested_hidden, exact_reads=checked_reads)


def summarize(board, cases):
    rows = [row for row, _, _ in cases]
    percents = np.asarray([row["percent"] for row in rows])
    families = np.asarray([row["family"] for row in rows])
    partitions = {"prefix": percents < 100}
    if (percents == 100).any():
        partitions["full"] = percents == 100
    for family in pixels.FAMILIES:
        partitions[f"{family}-prefix"] = (families == family) & (percents < 100)
    partitions.update({str(p): percents == p for p in np.unique(percents)})
    grouped = {}
    for name, mask in partitions.items():
        grouped[name] = {}
        select = np.flatnonzero(mask)
        for arm, (measures, charge) in board.items():
            subset = [measures[i] for i in select]
            grouped[name][arm] = dict(paid=int(charge[select].sum()), active=sum(row["length"] for row in subset),
                                      anchors=sum(row["counts"]["anchors"] for row in subset),
                                      content=sum(row["counts"]["content"] for row in subset),
                                      mask=sum(row["counts"]["mask"] for row in subset),
                                      eligible=sum(row["eligible"] or 0 for row in subset),
                                      candidates=sum(row["candidates"] for row in subset),
                                      worst=max(row["worst"] or 0 for row in subset))
    return grouped


def explore(run, dataset):
    start = study.utc()
    out = run / "boundary"
    out.mkdir(exist_ok=True)
    normal, limited = main.frozen_arms(run, dataset), main.frozen_arms(run, dataset, True)
    old_vocab = normal["local"][1]
    fits = main.fitting_grids(run, dataset)
    fresh = codec.Vocabulary.fit(fits, OPEN)
    study.save(out/f"{dataset}-open-vocab.json", dict(layout=OPEN, rules=fresh.rules, fit_grids=len(fits)))
    variants = dict(axis=normal["axis"], axis16=limited["axis"], local16=normal["local"])
    variants.update({"open-fixed-table": (OPEN, old_vocab), "open-refit": (OPEN, fresh)})
    results, tests = {}, {}
    for panel in ("registered", "dense"):
        rows = inputs(run, dataset, panel)
        board = {}
        if panel == "registered":
            name = f"{dataset}-development-rows.jsonl"
            board.update(output_rows(run/name, rows, ("axis", "local"), {"axis": "axis", "local": "local16"}))
            board.update(output_rows(run/"bounded-axis"/name, rows, ("axis",), {"axis": "axis16"}))
        tests[panel] = {}
        for arm in VARIANTS:
            if arm not in board:
                file = out/f"{dataset}-{panel}-{arm}.npz"
                board[arm], tests[panel][arm] = encode_cases(file, rows, *variants[arm])
            print(dataset, panel, arm, int(board[arm][1].sum()), flush=True)
        results[panel] = summarize(board, rows)
        study.write_lines(out/f"{dataset}-{panel}-rows.jsonl", [
            row | {"arms": {arm: measure[i] | {"paid": int(paid[i])}
                             for arm, (measure, paid) in board.items()}}
            for i, (row, _, _) in enumerate(rows)])
    study.save(out/f"{dataset}-summary.json", dict(start_utc=start, end_utc=study.utc(), dense_percents=DENSE, dense_images=48,
               results=results, tests=tests))


def neighboring_difference(image, states):
    height, width, channels = image.shape
    observed = np.frombuffer(states, dtype=np.uint8).reshape(height, width) == codec.OBSERVED
    signed = image.astype(np.int16)
    horizontal = observed[:, 1:] & observed[:, :-1]
    vertical = observed[1:, :] & observed[:-1, :]
    values = abs(signed[:, 1:] - signed[:, :-1])[horizontal].sum() + abs(signed[1:, :] - signed[:-1, :])[vertical].sum()
    return int(values), int(horizontal.sum() + vertical.sum())*channels


def shuffle_diagnostic(run, dataset):
    frozen, output = run/"boundary", run/"boundary-shuffle"
    output.mkdir(exist_ok=True)
    normal = main.frozen_arms(run, dataset)
    arms = {"axis": normal["axis"], "local16": normal["local"], "open-fixed-table": (OPEN, normal["local"][1])}
    rows = {(row["family"], row["image"]): row for row in study.read_lines(frozen/f"{dataset}-registered-rows.jsonl")
            if row["percent"] == 50 and row["image"] < 48}
    outputs = {label: {arm: [] for arm in arms} for label in ("original", "permuted")}
    evidence = []
    for row, image, states in main.cases(run, dataset, "development", "development"):
        if row["percent"] != 50 or row["image"] >= 48:
            continue
        children = (row["family"], row["image"])
        known = rows[children]
        if row["target"] != known["target"] or row["state_sha256"] != known["state_sha256"]:
            raise ValueError("the shuffled-pixel check changed the registered cut")
        changed = image.copy()
        channels = image.shape[2]
        view = changed.reshape(-1, channels)
        visible = np.frombuffer(states, dtype=np.uint8) == codec.OBSERVED
        rng = np.random.default_rng(np.random.SeedSequence(
            (781419, tuple(pixels.SHAPES).index(dataset), row["source_id"], pixels.FAMILIES.index(row["family"]))))
        saved = view[visible]
        view[visible] = saved[rng.permutation(len(saved))]
        if (sorted(map(bytes, saved)) != sorted(map(bytes, view[visible]))
                or not np.array_equal(view[~visible], image.reshape(-1, channels)[~visible])):
            raise ValueError("the control did not preserve the visible histogram and other pixels")
        details = {}
        for label, context in (("original", image), ("permuted", changed)):
            grids = pixels.grids(context, states)
            abssum, pairs = neighboring_difference(context, states)
            details[label] = dict(absolute_sum=abssum, adjacent_integers=pairs, atoms={}, anchors={})
            for arm, (layout, vocab) in arms.items():
                atoms, counts, _ = wire.pack(grids, layout, vocab, row["target"])
                if wire.decode(atoms, channels, True, layout, vocab) != (row["target"], grids):
                    raise ValueError("the visible-only mechanism control failed to roundtrip")
                if label == "original" and len(atoms) != known["arms"][arm]["length"]:
                    raise ValueError("the unshuffled case changed the frozen packet")
                outputs[label][arm].append(atoms)
                details[label]["atoms"][arm], details[label]["anchors"][arm] = len(atoms), counts["anchors"]
        evidence.append(row | details)
    groups = np.arange(len(evidence), dtype=np.int32).reshape(-1, study.BATCH)
    result = {}
    for name, position_rows in outputs.items():
        units = {arm: int(study.pad_examples(packets, groups)["ids"].size) for arm, packets in position_rows.items()}
        distance = sum(row[name]["absolute_sum"] for row in evidence)
        pairs = sum(row[name]["adjacent_integers"] for row in evidence)
        result[name] = dict(paid=units, adjacent_mae=distance/pairs, pairs=pairs,
                            open_savings=1-units["open-fixed-table"]/units["axis"])
    study.write_lines(output/f"{dataset}-rows.jsonl", evidence)
    study.save(output/f"{dataset}-summary.json", dict(cases=len(evidence), results=result))
    print(dataset, result, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default=pixels.RUN, type=Path)
    parser.add_argument("--shuffle-only", action="store_true")
    args = parser.parse_args()
    process = psutil.Process()
    process.cpu_affinity([0])
    process.nice(psutil.IDLE_PRIORITY_CLASS)
    for dataset in pixels.SHAPES:
        if args.shuffle_only:
            shuffle_diagnostic(args.run, dataset)
        else:
            explore(args.run, dataset)
