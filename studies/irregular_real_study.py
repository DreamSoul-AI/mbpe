"""Compare real pixel inputs with a public irregular domain and matched lossless budgets."""

import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path
import time

import numpy as np
import psutil

import irregular_domain_codec as codec
import irregular_domain_study as study
import irregular_real_codec as wire
import irregular_real_pixels as pixels


AXES = ("column-left", "row-up", "column", "row")
ARMS = ("raw", "axis", "local")
PREFIX = (25, 50, 75)
PANELS = ("development", "control")


def cases(run, dataset, role, panel):
    images, masks, identities = pixels.frozen(run, dataset, role)
    families, percents, count = pixels.FAMILIES, (*PREFIX, 100), len(images)
    if role == "fit":
        percents = (100,)
    elif role == "calibration":
        percents = PREFIX
    elif panel == "control":
        families, percents, count = ("sparse20", pixels.CONTROL), (50, 100), 24
    for family in families:
        family_id = (*pixels.FAMILIES, pixels.CONTROL).index(family)
        for percent in percents:
            for i in range(count):
                states, target = pixels.snapshot(masks[i, family_id], percent)
                row = dict(image=i, source_id=identities[i]["id"], family=family, percent=percent, target=target,
                           observed=states.count(codec.OBSERVED), state_sha256=sha256(states).hexdigest())
                yield row, images[i], states


def fitting_grids(run, dataset):
    return [plane for _, image, states in cases(run, dataset, "fit", "development")
            for plane in pixels.grids(image, states)]


def fit(run, dataset):
    timestamp = study.utc()
    fit_planes = fitting_grids(run, dataset)
    calibration = [(row, pixels.grids(image, states))
                   for row, image, states in cases(run, dataset, "calibration", "development")]
    shape = pixels.SHAPES[dataset]
    indices = np.arange(len(calibration), dtype=np.int32).reshape(-1, study.BATCH)
    artifacts, costs = {}, {}
    for layout in (*AXES, codec.BOUNDED_LAYOUT):
        vocab = codec.Vocabulary.fit(fit_planes, layout)
        path = run / f"{dataset}-vocab-{layout}.json"
        study.save(path, dict(layout=layout, rules=vocab.rules, channels=shape[2], training_grids=len(fit_planes)))
        artifacts[path.name] = study.digest(path)
        records = [wire.pack(planes, layout, vocab, row["target"])[0] for row, planes in calibration]
        costs[layout] = int(study.pad_examples(records, indices)["ids"].size)
        print(dataset, layout, costs[layout], flush=True)
    selected = min(AXES, key=costs.__getitem__)
    study.save(run/f"{dataset}-selection.json", dict(axis=selected, calibration_paid=costs, fit_grids=len(fit_planes),
               calibration_cases=len(calibration), rules=codec.BUDGET, order=AXES, start_utc=timestamp, end_utc=study.utc(),
               artifacts=artifacts, protocol_sha256=study.digest(run/"protocol.json")))


def fit_capped(run, dataset):
    started = study.utc()
    parent = run / f"{dataset}-selection.json"
    selection = study.read(parent)
    study.checked(run/"protocol.json", selection["protocol_sha256"])
    filename = result_dir(run, True) / f"{dataset}-capped-axis.json"
    layout = selection["axis"] + codec.AXIS_CAP_SUFFIX
    planes = fitting_grids(run, dataset)
    vocabulary = codec.Vocabulary.fit(planes, layout)
    study.save(filename, dict(layout=layout, rules=vocabulary.rules, fit_grids=len(planes),
               selection_sha256=study.digest(parent), start_utc=started, end_utc=study.utc()))


def result_dir(run, capped):
    return run / "bounded-axis" if capped else run


def frozen_arms(run, dataset, capped=False):
    selection = study.read(run / f"{dataset}-selection.json")
    study.checked(run / "protocol.json", selection["protocol_sha256"])
    arms = {"raw": ("raw", None)}
    for arm, layout in (("axis", selection["axis"]), ("local", codec.BOUNDED_LAYOUT)):
        filename = f"{dataset}-vocab-{layout}.json"
        record = study.read(study.checked(run / filename, selection["artifacts"][filename]))
        if layout != record["layout"] or len(record["rules"]) != codec.BUDGET:
            raise ValueError("the train-only vocabulary contract changed")
        arms[arm] = layout, codec.Vocabulary(record["rules"])
    if capped:
        record = study.read(result_dir(run, True)/f"{dataset}-capped-axis.json")
        study.checked(run/f"{dataset}-selection.json", record["selection_sha256"])
        if record["layout"] != selection["axis"] + codec.AXIS_CAP_SUFFIX or len(record["rules"]) != codec.BUDGET:
            raise ValueError("the capped axis changed the selected orientation or vocabulary budget")
        arms["axis"] = record["layout"], codec.Vocabulary(record["rules"])
    return arms


def expect_reject(action):
    try:
        action()
    except ValueError:
        return
    raise ValueError("an invalid packet or read request was quietly accepted")


def negative_packets(atoms, channels, layout, vocabulary):
    _, _, _, _, _, offset = wire.split(atoms, channels, True)
    invalid = [atoms[:3], atoms[:3]+[-1]+atoms[4:], atoms+[codec.PAD]]
    if channels > 1:
        invalid.append(atoms[:offset]+[-1]+atoms[offset+1:])
    coord = offset + channels - 1
    invalid.append(atoms[:coord]+[-1]+atoms[coord+1:])
    for packet in invalid:
        expect_reject(lambda: wire.decode(packet, channels, True, layout, vocabulary))
    return len(invalid)


def assess_reads(atoms, image, states, target, arms, order, stats):
    channels = image.shape[-1]
    readers, deps = {}, {}
    for arm in order:
        start = time.perf_counter_ns()
        readers[arm] = wire.Readable(atoms[arm], channels, *arms[arm])
        address = time.perf_counter_ns()
        deps[arm] = readers[arm].dependency_sizes()
        stats[arm]["address_ns"] = address - start
        stats[arm]["cap_ns"] = time.perf_counter_ns() - address
        stats[arm]["worst_scalar"] = max(deps[arm].values(), default=0)
        stats[arm]["worst_pixel"] = channels * stats[arm]["worst_scalar"]
        if arm == "local" and stats[arm]["worst_scalar"] > wire.READ_CAP:
            raise ValueError("the local predictor exceeds its declared block")
        hidden = [states.find(codec.HOLE), states.find(codec.UNKNOWN)]
        for unavailable in (*hidden, target):
            if unavailable >= 0:
                expect_reject(lambda: readers[arm].read(unavailable))
    candidates = [point for point in wire.points_at(target, image.shape[1])
                  if point is not None and states[point] == codec.OBSERVED]
    common = tuple(point for point in candidates if all(size[point] <= wire.READ_CAP for size in deps.values()))
    strict = sum(all(channels*size[point] <= wire.READ_CAP for size in deps.values()) for point in candidates)
    original = image.reshape(-1, channels)
    expected = [tuple(map(int, original[p])) for p in common]
    for arm in order:
        stats[arm]["eligible"] = sum(deps[arm][point] <= wire.READ_CAP for point in candidates)
        blocked = next((point for point in candidates if deps[arm][point] > wire.READ_CAP), None)
        if blocked is not None:
            expect_reject(lambda: readers[arm].read(blocked))
        begin = time.perf_counter_ns()
        result = [readers[arm].read(point) for point in common]
        stats[arm]["read_ns"] = time.perf_counter_ns() - begin
        if [row[0] for row in result] != expected or any(row[1] != channels*deps[arm][point]
                                                        for row, point in zip(result, common, strict=True)):
            raise ValueError("the live read did not reproduce the actual shared observed neighbors")
        stats[arm]["read_originals"] = sum(item[1] for item in result)
        stats[arm]["atoms_touched"] = sum(item[2] for item in result)
    return candidates, common, strict


def evaluate(run, dataset, panel, capped=False, remainder=False):
    before = study.utc()
    arms = frozen_arms(run, dataset, capped)
    source = run / "remainder" if remainder else run
    source_protocol = source / "protocol.json"
    if remainder:
        study.checked(run/"protocol.json", study.read(source_protocol)["primary_protocol_sha256"])
    output = result_dir(source, capped)
    output.mkdir(exist_ok=True)
    manifest, stored = [], {arm: [] for arm in ARMS}
    malformed = 0
    for k, (row, image, states) in enumerate(cases(source, dataset, "development", panel)):
        channels = image.shape[-1]
        target = row["target"]
        planes = pixels.grids(image, states)
        perturb = image.copy()
        perturb.reshape(-1, channels)[np.frombuffer(states, dtype=np.uint8) != codec.OBSERVED] ^= 255
        alt = pixels.grids(perturb, states)
        stats, atoms = {}, {}
        order = ARMS[k % len(ARMS):] + ARMS[:k % len(ARMS)]
        for arm in order:
            layout, vocab = arms[arm]
            start = time.perf_counter_ns()
            atoms[arm], counts, bits = wire.pack(planes, layout, vocab, target)
            encode_ns = time.perf_counter_ns() - start
            if (wire.decode(atoms[arm], channels, target is not None, layout, vocab) != (target, planes)
                    or atoms[arm] != wire.pack(alt, layout, vocab, target)[0]
                    or sum(counts.values()) != len(atoms[arm])):
                raise ValueError("roundtrip, shape accounting or unknown/hidden value isolation failed")
            stats[arm] = dict(length=len(atoms[arm]), counts=counts, geometry_bits=bits, encode_ns=encode_ns)
            if k == 0:
                malformed += negative_packets(atoms[arm], channels, layout, vocab)
            stored[arm].append(atoms[arm])
        if len({(s["geometry_bits"], s["counts"]["mask"]) for s in stats.values()}) != 1:
            raise ValueError("the arms encode different public shapes")
        if target is not None:
            row["probe_candidates"], row["common_points"], row["common_under_pixel_cap"] = assess_reads(
                atoms, image, states, target, arms, order, stats)
            if capped and row["probe_candidates"] != list(row["common_points"]):
                raise ValueError("the bounded axis did not deliver the shared observed values")
        manifest.append(row | {"arms": stats})
    index = np.arange(len(manifest), dtype=np.int32).reshape(-1, study.BATCH)
    path = output / f"{dataset}-{panel}-rows.jsonl"
    study.write_lines(path, manifest)
    assets = {path.name: study.digest(path)}
    for arm in ARMS:
        path = output / f"{dataset}-{arm}-{panel}.npz"
        with path.open("xb") as stream:
            np.savez_compressed(stream, **study.pad_examples(stored[arm], index))
        assets[path.name] = study.digest(path)
    study.save(output / f"{dataset}-{panel}-receipt.json", dict(start_utc=before, end_utc=study.utc(), cases=len(manifest),
               source_images=len({row["source_id"] for row in manifest}), independent_perturbed=len(manifest)*len(ARMS),
               malformed_rejections=malformed, artifacts=assets,
               input_protocol_sha256=study.digest(source_protocol),
               capped_axis_sha256=study.digest(result_dir(run, True)/f"{dataset}-capped-axis.json") if capped else None,
               selection_sha256=study.digest(run/f"{dataset}-selection.json")))


def by_family(rows, cost, selection):
    result = {}
    for label, where in selection.items():
        indices = np.flatnonzero(where)
        record = {}
        for arm in ARMS:
            terms = [rows[i]["arms"][arm] for i in indices]
            all_counts = Counter()
            for item in terms:
                all_counts.update(item["counts"])
            paid = int(cost[arm][indices].sum())
            active = sum(item["length"] for item in terms)
            before = [item for item in terms if "address_ns" in item]
            reads = sum(len(rows[i].get("common_points", ())) for i in indices)
            eligible = sum(len(rows[i].get("probe_candidates", ())) for i in indices)
            scalar = before and max(item["worst_scalar"] for item in before)
            record[arm] = dict(paid=paid, active=active, padding=paid-active, nominal_bf16_bytes=384*paid,
                               geometry_bits=sum(item["geometry_bits"] for item in terms), counts=dict(all_counts),
                               encode_us_per_case=sum(item["encode_ns"] for item in terms)/len(terms)/1000,
                               queries=reads, probe_candidates=eligible)
            if before:
                record[arm].update(
                    address_us_per_case=sum(item["address_ns"] for item in before)/len(before)/1000,
                    cap_us_per_case=sum(item["cap_ns"] for item in before)/len(before)/1000,
                    read_us_per_shared_query=(sum(item["read_ns"] for item in before)/reads/1000 if reads else None),
                    worst_scalar=scalar, worst_pixel=max(item["worst_pixel"] for item in before),
                    own_eligible=sum(item["eligible"] for item in before),
                    touched=sum(item["atoms_touched"] for item in before),
                    common_under_pixel_cap=sum(rows[i].get("common_under_pixel_cap", 0) for i in indices),
                )
        result[label] = record
    return result


def pad_account(path, row_lengths):
    with np.load(path, allow_pickle=False) as batch:
        widths, members = batch["widths"], batch["members"]
        if not np.array_equal(members.ravel(), np.arange(len(row_lengths))):
            raise ValueError("the paid schedule does not match immutable row order")
        if not np.array_equal(batch["lengths"].ravel(), row_lengths):
            raise ValueError("the paid row lengths disagree with the original package")
        expected_paid = int(widths.sum()) * study.BATCH
        if expected_paid != batch["ids"].size or int(batch["valid"].sum()) != sum(row_lengths):
            raise ValueError("the actual paid and active positions disagree")
    return np.repeat(widths, study.BATCH)


def report(run, capped=False, remainder=False):
    output = result_dir(run / "remainder" if remainder else run, capped)
    out, clusters = {}, {}
    for dataset in pixels.SHAPES:
        out[dataset] = {}
        for panel in (("development",) if capped or remainder else PANELS):
            receipt = study.read(output / f"{dataset}-{panel}-receipt.json")
            for name, fingerprint in receipt["artifacts"].items():
                study.checked(output / name, fingerprint)
            rows = study.read_lines(output / f"{dataset}-{panel}-rows.jsonl")
            cost = {arm: pad_account(output/f"{dataset}-{arm}-{panel}.npz", [row["arms"][arm]["length"] for row in rows])
                    for arm in ARMS}
            families, percents = (np.asarray([row[field] for row in rows]) for field in ("family", "percent"))
            groups = {f"{family}-{stage}": (families == family) & keep for family in sorted(set(families))
                      for stage, keep in (("full", percents == 100), ("prefix", percents < 100))}
            groups.update(full=percents == 100, prefix=percents < 100)
            out[dataset][panel] = by_family(rows, cost, groups)
            if panel == "development":
                image_blocks = np.array([row["image"]//study.BATCH for row in rows])
                clusters[dataset] = np.stack([np.bincount(image_blocks[percents < 100], weights=cost[arm][percents < 100])
                                              for arm in ("axis", "local")], axis=1)
    rng = np.random.default_rng(781405)
    pooled = np.concatenate(list(clusters.values()))
    total = pooled.sum(axis=0)
    draws = sum(matrix[rng.integers(len(matrix), size=(10000, len(matrix)))].sum(axis=1) for matrix in clusters.values())
    savings = 1 - total[1]/total[0]
    lower, upper = np.quantile(1-draws[:, 1]/draws[:, 0], (.025, .975))
    signs = {dataset: float(1 - data[:, 1].sum()/data[:, 0].sum()) for dataset, data in clusters.items()}
    decision = dict(prefix_pooled_savings=float(savings), ci_95=[float(lower), float(upper)], by_dataset=signs)
    if not capped and not remainder:
        decision["real_prefix_position_gate"] = bool(savings >= .05 and lower > 0 and all(change > 0 for change in signs.values()))
    study.save(output/"report.json", dict(datasets=out, decision=decision, capped_axis=capped, remainder=remainder))
    print(decision, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("freeze", "fit", "evaluate", "report"))
    parser.add_argument("--run", default=pixels.RUN, type=Path)
    parser.add_argument("--capped-axis", action="store_true")
    parser.add_argument("--remainder", action="store_true")
    args = parser.parse_args()
    process = psutil.Process()
    process.cpu_affinity([0])
    process.nice(psutil.IDLE_PRIORITY_CLASS)
    if args.phase == "freeze":
        if args.capped_axis:
            parser.error("the capped axis uses the original frozen data")
        pixels.freeze(args.run, args.remainder)
    elif args.phase == "fit":
        if args.remainder:
            parser.error("the remaining development images cannot fit a vocabulary")
        result_dir(args.run, args.capped_axis).mkdir(exist_ok=True)
        for dataset in pixels.SHAPES:
            if args.capped_axis:
                fit_capped(args.run, dataset)
            else:
                fit(args.run, dataset)
    elif args.phase == "evaluate":
        for dataset in pixels.SHAPES:
            for panel in (("development",) if args.capped_axis or args.remainder else PANELS):
                evaluate(args.run, dataset, panel, args.capped_axis, args.remainder)
    else:
        report(args.run, args.capped_axis, args.remainder)


if __name__ == "__main__":
    main()
