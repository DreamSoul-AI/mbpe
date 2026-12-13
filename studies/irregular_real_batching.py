"""Test whether the position ordering persists under public-only B8 schedules."""

import argparse
from pathlib import Path

import numpy as np
import psutil

import irregular_domain_study as study
import irregular_real_pixels as pixels


ARMS = ("raw", "axis", "axis16", "local")
RANDOM_SCHEDULES = 256
SEED = 781413


def archive(path, rows, arm, receipt):
    with np.load(study.checked(path, receipt["artifacts"][path.name]), allow_pickle=False) as bundle:
        members, widths = bundle["members"], bundle["widths"]
        tokens, active = bundle["ids"], bundle["valid"]
        declared = bundle["lengths"]
    if not np.array_equal(members.ravel(), np.arange(len(rows))):
        raise ValueError("batch rows do not correspond to the public order")
    result, offset = [], 0
    for group, width in enumerate(widths):
        for i, length in enumerate(declared[group]):
            begin = offset + i * width
            row = int(members[group, i])
            if length != rows[row]["arms"][arm]["length"] or int(active[begin:begin+width].sum()) != length:
                raise ValueError("the package length has drifted from the measured payload")
            if not active[begin:begin+length].all():
                raise ValueError("a padding marker is inside an active sample")
            result.append(tokens[begin:begin+length])
        offset += study.BATCH * width
    if offset != tokens.size:
        raise ValueError("input tensor does not agree with the recorded paid widths")
    return result


def packet_sets(source, dataset):
    all_rows, recorded = {}, {}
    for panel in (source, source/"bounded-axis"):
        receipt = study.read(panel/f"{dataset}-development-receipt.json")
        path = panel/f"{dataset}-development-rows.jsonl"
        rows = study.read_lines(study.checked(path, receipt["artifacts"][path.name]))
        label = "axis" if panel == source else "axis16"
        all_rows[label] = rows
        for arm in (("raw", "axis", "local") if label == "axis" else ("axis",)):
            path = panel/f"{dataset}-{arm}-development.npz"
            recorded[label if arm == "axis" else arm] = archive(path, rows, arm, receipt)
    public = ("image", "source_id", "family", "percent", "target", "observed", "state_sha256")
    if any(any(a[key] != b[key] for key in public)
           for a, b in zip(all_rows["axis"], all_rows["axis16"], strict=True)):
        raise ValueError("the public target identity changes across the axis controls")
    return all_rows["axis"], recorded


def difference(main, control):
    return 1 - main / control


def run_board(out, source, dataset, rng):
    inputs, packets = packet_sets(source, dataset)
    design = tuple(dict.fromkeys((row["family"], row["percent"]) for row in inputs if row["target"] is not None))
    strata = [np.array([i for i, row in enumerate(inputs) if (row["family"], row["percent"]) == key])
              for key in design]
    # Shape bucketing only sees already declared geometry and keeps ties in original image order.
    registered = np.concatenate(strata).reshape(-1, study.BATCH)
    geometry = np.concatenate([sorted(block, key=lambda i: inputs[i]["observed"]) for block in strata]).reshape(-1, study.BATCH)
    b1_cases = registered.ravel()
    realized = dict(b1={}, registered_b8={}, geometry_b8={})
    for arm in ARMS:
        data = packets[arm]
        realized["b1"][arm] = sum(np.array(data[i], copy=True).reshape(1, -1).size for i in b1_cases)
        realized["registered_b8"][arm] = int(study.pad_examples(data, registered)["ids"].size)
        realized["geometry_b8"][arm] = int(study.pad_examples(data, geometry)["ids"].size)
    lengths = np.array([[len(p) for p in packets[arm]] for arm in ARMS])
    randomized = []
    for _ in range(RANDOM_SCHEDULES):
        schedule = np.concatenate([rng.permutation(block) for block in strata]).reshape(-1, study.BATCH)
        randomized.append(study.BATCH * lengths[:, schedule].max(axis=-1).sum(axis=-1))
    samples = np.stack(randomized)
    rng_gains = {}
    for control in ("axis", "axis16"):
        gains = difference(samples[:, ARMS.index("local")], samples[:, ARMS.index(control)])
        rng_gains[control] = dict(positive=float((gains > 0).mean()), range_95=np.quantile(gains, [.025, .975]).tolist(),
                                  median=float(np.median(gains)))
    with (out/f"{dataset}-{source.name}-schedules.npz").open("xb") as file:
        np.savez_compressed(file, registered_b8=registered, geometry_b8=geometry, random_paid=samples)
    return dict(positions=realized, random_b8_gain=rng_gains, prefix_cases=len(b1_cases),
                local_savings={setting: {axis: difference(values["local"], values[axis]) for axis in ("axis", "axis16")}
                               for setting, values in realized.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default=pixels.RUN, type=Path)
    args = parser.parse_args()
    process = psutil.Process()
    process.cpu_affinity([0])
    process.nice(psutil.IDLE_PRIORITY_CLASS)
    output = args.run/"batching"
    output.mkdir(exist_ok=True)
    rng = np.random.default_rng(SEED)
    started = study.utc()
    report = {dataset: {source.name: run_board(output, source, dataset, rng)
                        for source in (args.run, args.run/"remainder")} for dataset in pixels.SHAPES}
    study.save(output/"report.json", dict(schedules=RANDOM_SCHEDULES, seed=SEED, start_utc=started,
                                         end_utc=study.utc(), datasets=report))
