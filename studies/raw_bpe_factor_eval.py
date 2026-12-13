"""Compare the four matched representation and word-merge cells on original targets."""

import argparse
from pathlib import Path

import numpy as np
import psutil
import torch

import generic_window_data as earlier
import generic_window_dense as earlier_dense
import generic_window_eval as evaluation
import generic_window_head as model
import raw_bpe_factor_data as inputs
import raw_bpe_factor_fit as training


DATA = inputs.DATA
CELLS = ("raw", "direct", "delta", "bpe")
CONTRASTS = {"merge_raw": ("raw", "direct"), "merge_difference": ("delta", "bpe"),
             "difference_singletons": ("raw", "delta"), "difference_merged": ("direct", "bpe"),
             "interaction": ("merge_raw_effect", "merge_difference_effect"), "direct_mask": ("direct", "direct-masked")}


def owned(path, manifest):
    key = path.resolve().relative_to(Path.cwd()).as_posix()
    return DATA.check_path(path, manifest[key])


def old_contract(run, name, old, previous, gate, seed, manifest):
    qualification = DATA.files.read(run / "qualified.json")["qualified"][name][str(seed)]
    role = f"train-{seed}"
    _, tt, _ = earlier.panel(previous, name, role)
    new_fit = DATA.files.read(training.target(run, name, seed) / "fit.json")
    if new_fit["previous_role_sha256"] != gate["boards"][f"{name}-{role}"]["previous_packet_sha256"]:
        raise ValueError("The new model consumed a different original-target schedule")
    for arm in ("raw", "delta", "bpe"):
        loc = evaluation.arm_path(old, name, seed, arm)
        proof = DATA.files.read(owned(loc / "fit.json", manifest))
        if (proof["role_sha256"] != new_fit["previous_role_sha256"] or
                proof["initial_sha256"] != qualification["old_initial_sha256"] or
                proof["steps"] != new_fit["steps"] or proof["adamw_steps"] != new_fit["adamw_steps"]):
            raise ValueError(f"Existing arm does not match the original fitting contract: {loc}")
        for file in ("half.pt", "model.pt", "trace.npz", "score.json", "scores.npz"):
            owned(loc / file, manifest)
        with np.load(loc / "trace.npz", allow_pickle=False) as track:
            real = evaluation.widths(tt["raw" if arm == "delta" else arm])
            np.testing.assert_array_equal(track["paid"], inputs.BATCH * (real + 1))
            assert int(track["paid"].sum()) == proof["paid"]


def loaded(run, name, seed, ctx, *, half=False):
    loc = training.target(run, name, seed)
    ledger = DATA.files.read(loc / "fit.json")
    assert ledger["steps"] == model.TOTAL_STEPS[name] and ledger["adamw_steps"] == [ledger["steps"]]
    key = "half" if half else "model"
    file = DATA.check_path(loc / f"{key}.pt", ledger[f"{key}_sha256"])
    head = model.initialized(ctx, seed).eval()
    head.load_state_dict(torch.load(file, weights_only=True))
    return head


def factorize(four):
    return {**four, "merge_raw_effect": four["direct"].astype(np.float64) - four["raw"],
            "merge_difference_effect": four["bpe"].astype(np.float64) - four["delta"]}


def factor_stats(per_seed, meta, classes):
    summarized = {str(seed): evaluation.summarize(factorize(result), CONTRASTS, meta, classes, seed)
                  for seed, result in per_seed.items()}
    combined = evaluation.summarize(factorize(evaluation.merged(per_seed)), CONTRASTS, meta, classes, 498814)
    registered = {scope: all(variant["merge_raw"][scope]["paired_image_ci95"][1] < evaluation.MARGIN
                             for variant in (combined, *summarized.values())) for scope in ("all", "cross", "strong")}
    capable = (all(variant["direct_mask"]["cross"]["delta"] > 0 for variant in summarized.values()) and
               combined["direct_mask"]["cross"]["paired_image_ci95"][0] > 0)
    return dict(by_seed=summarized, seed_mean=combined, direct_history_gate=capable, direct_noninferiority=registered)


def score_main(run):
    gate, old, previous = inputs.checked(run)
    ctxs = {name: inputs.context(run, name, gate) for name in DATA.DATASETS}
    _, manifest = inputs.prior_manifest(old)
    result = {}
    joint = run / "four-cells"
    joint.mkdir()
    for name, ctx in ctxs.items():
        packet = inputs.case(run, name, "dev", gate)
        meta, streams, _ = earlier.panel(previous, name, "dev")
        classes = evaluation.images_by_class(previous, name)
        for key in earlier.META:
            np.testing.assert_array_equal(meta[key], packet[key])
        seeds, half = {}, {}
        cost = gate["boards"][f"{name}-dev"]["cost"]["paid"]
        for seed in DATA.SEEDS:
            old_contract(run, name, old, previous, gate, seed, manifest)
            related = evaluation.read_scores(old, name, seed, meta, ("raw", "delta", "bpe"))
            head = loaded(run, name, seed, ctx)
            values, paid = {}, {}
            values["full"], paid["full"] = evaluation.score(head, meta, packet["ids"])
            values["masked"], paid["masked"] = evaluation.score(head, meta, packet["ids"], mask_old=True)
            values["cropped"], paid["cropped"] = evaluation.score(head, meta, streams["tail"])
            values["half"], paid["half"] = evaluation.score(loaded(run, name, seed, ctx, half=True), meta, packet["ids"])
            np.testing.assert_allclose(values["cropped"], values["masked"], rtol=0, atol=2e-5)
            assert paid["full"] == paid["half"] == paid["masked"] == cost
            assert paid["cropped"] == len(meta["rows"]) * (inputs.TAIL + 1)
            loc = training.target(run, name, seed)
            file = loc / "scores.npz"
            DATA.write_arrays(file, **{key: meta[key] for key in DATA.KEYS}, **values)
            DATA.files.save(loc / "score.json", dict(paid=paid, scores_sha256=DATA.digest(file),
                            max_mask_crop_nll=float(np.max(np.abs(values["cropped"] - values["masked"])))))
            seeds[seed] = {"direct": values["full"], "direct-masked": values["masked"],
                           **{arm: related[f"{arm}-full"] for arm in ("raw", "delta", "bpe")}}
            half[seed] = {"direct": values["half"], **{arm: related[f"{arm}-half"] for arm in ("raw", "delta", "bpe")}}
            DATA.write_arrays(joint / f"{name}-{seed}.npz", **meta, **seeds[seed])
        prior = DATA.files.read(old / "inputs.json")["roles"][f"{name}-dev"]["costs"]
        result[name] = factor_stats(seeds, meta, classes)
        result[name]["fixed_half_step"] = evaluation.summarize(factorize(evaluation.merged(half)),
                {key: pair for key, pair in CONTRASTS.items() if key != "direct_mask"}, meta, classes, 75715)
        result[name]["positions"] = {"raw": prior["raw"], "delta": prior["raw"], "bpe": prior["bpe"],
                                     "direct": gate["boards"][f"{name}-dev"]["cost"]}
        print(name, {k: round(v["all"]["delta"], 6) for k, v in result[name]["seed_mean"].items()}, flush=True)
    DATA.files.save(run / "report.json", result)


def packed_remaining(ctx, raw):
    ids = np.empty_like(raw, dtype=np.uint16)
    lengths = np.empty(len(raw), dtype=np.int16)
    words = inputs.exact_words(ctx.dictionary)
    for start in range(0, len(raw), DATA.CHUNK):
        region = slice(start, start + DATA.CHUNK)
        ids[region], lengths[region] = inputs.pack(ctx.dictionary, raw[region].astype(np.uint8))
        np.testing.assert_array_equal(inputs.decode(ids[region], lengths[region], words), raw[region])
    return ids, lengths


def score_dense(run, name):
    gate, old, previous = inputs.checked(run)
    _, manifest = inputs.prior_manifest(old)
    ctx = inputs.context(run, name, gate)
    meta, streams, archive_sha = earlier_dense.remaining(previous, name)
    classes = evaluation.images_by_class(previous, name)
    packet, length = packed_remaining(ctx, streams["raw"])
    existing = old / "dense" / name
    comparator = DATA.files.read(owned(existing / "report.json", manifest))
    assert comparator["source_sha256"] == archive_sha
    out = run / "dense" / name
    out.mkdir(exist_ok=False, parents=True)
    DATA.write_arrays(out / "packet.npz", **meta, ids=packet, lengths=length)
    merged, key_cost = {}, earlier.positions(packet)
    for seed in DATA.SEEDS:
        source = owned(existing / f"{seed}.npz", manifest)
        DATA.check_path(source, comparator["score_shas"][str(seed)])
        with np.load(source, allow_pickle=False) as old_values:
            for key in earlier.META:
                np.testing.assert_array_equal(meta[key], old_values[key])
            reference = {arm: old_values[arm] for arm in ("raw", "delta", "bpe")}
        head = loaded(run, name, seed, ctx)
        values, actual = evaluation.score(head, meta, packet)
        masked, equal_price = evaluation.score(head, meta, packet, mask_old=True)
        assert actual == equal_price == key_cost["paid"]
        merged[seed] = {"direct": values, "direct-masked": masked, **reference}
        DATA.write_arrays(out / f"{seed}.npz", **meta, **merged[seed])
        print(name, seed, actual, flush=True)
    result = factor_stats(merged, meta, classes)
    result.update(positions={**comparator["costs"], "direct": key_cost}, dense_ancestor_sha256=archive_sha,
                  packet_sha256=DATA.digest(out / "packet.npz"))
    DATA.files.save(out / "report.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("main", "dense"))
    parser.add_argument("--dataset", choices=DATA.DATASETS)
    parser.add_argument("--cpu", type=int)
    parser.add_argument("--run", type=Path, default=inputs.RUN)
    args = parser.parse_args()
    if args.cpu is not None:
        psutil.Process().cpu_affinity([args.cpu])
    earlier.prior.HISTORY.configure_cpu()
    torch.use_deterministic_algorithms(True)
    if args.phase == "main":
        score_main(args.run)
    elif args.dataset is not None:
        score_dense(args.run, args.dataset)
    else:
        parser.error("a dense validation requires an explicit dataset")
