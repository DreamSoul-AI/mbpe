"""Read back the shape study, compare paid-slot controls, and validate the replay."""

import argparse
from pathlib import Path

import numpy as np

import irregular_domain_study as study


def replay_matches(path):
    replica = path / "replay"
    original, regenerated = (study.read(folder / "result-main.json") for folder in (path, replica))
    for value in (original, regenerated):
        for field in ("start_utc", "end_utc", "cpu_seconds"):
            del value[field]
    if original != regenerated or study.digest(path / "packets-main.jsonl") != study.digest(replica / "packets-main.jsonl"):
        raise ValueError("the later coordinate and anchor code changed a frozen main packet or result")
    count = 0
    for first_file in sorted(path.glob("batch-main-*.npz")):
        with np.load(first_file, allow_pickle=False) as first, np.load(replica / first_file.name, allow_pickle=False) as second:
            if set(first.files) != set(second.files):
                raise ValueError("the later code changed the B8 input tensor schema")
            for key in first.files:
                if first[key].dtype != second[key].dtype or not np.array_equal(first[key], second[key]):
                    raise ValueError(f"main B8 replay changed {first_file.name} {key}")
            count += len(first["widths"])
    return dict(tensor_batches=count, packet_sha256=study.digest(path / "packets-main.jsonl"))


def compare(arms, treatment, reference):
    changed, original = (arms[name]["block_positions"] for name in (treatment, reference))
    if changed.keys() != original.keys():
        raise ValueError("control arms do not cover the same shape strata")
    effect = {}
    for family in changed:
        a, b = np.asarray(changed[family]), np.asarray(original[family])
        effect[family] = dict(positions=[int(x.sum()) for x in (a, b)],
                              saved_fraction=float(1 - a.sum() / b.sum()),
                              paired_95_interval=study.paired_interval(a, b))
    a, b = (np.asarray([value[key] for key in changed]).sum(0) for value in (changed, original))
    effect["total"] = dict(positions=[int(x.sum()) for x in (a, b)], saved_fraction=float(1 - a.sum() / b.sum()),
                           paired_95_interval=study.paired_interval(a, b))
    return effect


def compare_saved_anchors(path, axis_arms, baseline):
    anchors = study.read(path / "control-anchors.json")["arms"]
    return compare(anchors | axis_arms, "tile-local-reset", baseline)


def topology_effect(arms, baseline):
    result = {}
    for family, reference in arms[baseline]["families"].items():
        data = arms["tile-local"]["families"][family]
        result[family] = dict(observed=data["observed"], anchors=data["anchors"], geometry=data["geometry"],
                              raw=arms["raw"]["families"][family]["positions"],
                              linear=reference["positions"], local=data["positions"])
    return result


def coordinate_effect(path):
    base = study.read(path / "coordinate-reads.json")
    extra = study.read(path / "coordinate-reads-anchors.json")
    if base["panels"] != extra["panels"] or base["chosen_axis"] != extra["chosen_axis"]:
        raise ValueError("the coordinate controls did not use the same observations")
    arms = base["arms"] | extra["arms"]
    targets = {item["lookup"]["query_integers"] for item in arms.values()}
    if len(targets) != 1:
        raise ValueError("coordinate readers queried different observed integers")
    reference = arms[base["chosen_axis"]]["position_billing"]
    comparison = {}
    for layout in ("tile-local", "tile-local-reset"):
        row = arms[layout]["position_billing"]
        comparison[layout] = {size: dict(both_pay_saved=1 - phase["positions"] / reference[size]["positions"],
                                         local_only_pays_saved=1 - phase["positions"] / reference["0"]["positions"])
                              for size, phase in row.items()}
    return dict(panels=base["panels"], chosen_axis=base["chosen_axis"], arms=arms, savings=comparison)


def report(path):
    main = study.read(path / "result-main.json")
    axis_choice = study.read(path / "seal-axis.json")
    baseline, axis = main["baseline"], axis_choice["baseline"]
    axis_arms = study.read(path / "control-axis.json")["arms"]
    vocabulary = study.read(path / "control-vocabulary.json")["arms"]
    no_merge = study.read(path / "control-no-merge.json")["arms"]
    gate = study.read(path / "gate-checks.json")["results"]
    prefix = study.read(path / "prefix-checks.json")["results"]
    data = dict(replay=replay_matches(path), gate=gate, prefix_checks=sum(row["comparisons"] for row in prefix),
                main=main["effects"], axis=compare(axis_arms, "tile-local", axis),
                physical_axis_choice=axis_choice, against_left_axis=compare(axis_arms, "tile-local", "column-left"),
                multiple_choices={key: compare(vocabulary, f"tile-local/{key}", f"{baseline}/{key}")
                                  for key in (baseline, "tile-local")},
                no_merge=compare(no_merge, "tile-local", baseline),
                topology_natural=topology_effect(study.read(path / "control-topology-natural.json")["arms"], baseline),
                topology_matched=topology_effect(study.read(path / "control-topology-matched.json")["arms"], baseline),
                value_scale=topology_effect(study.read(path / "control-scale.json")["arms"], baseline),
                bounded_anchors=compare_saved_anchors(path, axis_arms, axis), coordinates=coordinate_effect(path))
    study.save(path / "research-result.json", data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=study.RUN)
    args = parser.parse_args()
    report(args.run)
