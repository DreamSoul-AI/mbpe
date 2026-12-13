"""Compare repeated and broader CIFAR-10 fitting cuts at a fixed CPU budget."""

import cifar10_ar_gru_curve as curve

import argparse
from pathlib import Path
import threading
import time

import numpy as np
import psutil
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_flow
import torch
from torch.nn import functional as F

from cifar10_ar_nll_eval import padded_positions


pilot = curve.pilot
CHECKS = (500, 750, 1000)
COVERAGE_SEEDS = (291135, 291137)
EXTRA_SEED = 291136
HORIZONS = (128, 512)
UNSEEN_SHA = "466bb107654661cdd399f048d57ee3dbe3735ab409fae66cc32d0d26b71f8cf1"


def key(rows, cuts):
    return rows * 3072 + cuts


def assign_bin(slot_rows, old, used, rng):
    row_values = rng.permutation(np.unique(slot_rows))
    cut_values = rng.permutation(np.unique(old))
    cut_start, sink = 1 + len(row_values), 1 + len(row_values) + len(cut_values)
    graph = np.zeros((sink + 1, sink + 1), dtype=np.int32)
    graph[0, 1:cut_start] = (row_values[:, None] == slot_rows).sum(axis=1)
    graph[cut_start:sink, sink] = (cut_values[:, None] == old).sum(axis=1)
    allowed = [[int(identity not in used) for identity in key(row, cut_values)] for row in row_values]
    graph[1:cut_start, cut_start:sink] = allowed
    flow = maximum_flow(csr_matrix(graph), 0, sink)
    if flow.flow_value != len(slot_rows):
        raise ValueError("The registered stratum cannot supply all distinct cuts")
    assignment = flow.flow[1:cut_start, cut_start:sink].toarray()
    result = np.empty_like(old)
    for row, takes in zip(row_values, assignment, strict=True):
        result[slot_rows == row] = rng.permutation(cut_values[takes == 1])
    return result


def permuted_cuts(rows, old, withheld_rows, withheld_cuts, seed):
    rng = np.random.default_rng(seed)
    used = set(key(rows, old)) | set(key(withheld_rows, withheld_cuts))
    strata = old // 128
    epochs = []
    for _ in range(3):
        epoch = np.empty_like(old)
        for stratum in range(24):
            slots = np.flatnonzero(strata == stratum)
            assigned = assign_bin(rows[slots], old[slots], used, rng)
            ids = set(key(rows[slots], assigned))
            if len(ids) != len(slots) or not ids.isdisjoint(used):
                raise ValueError("A fitted target was repeated or conflicted with a held-out cut")
            epoch[slots] = assigned
            used.update(ids)
        if not np.array_equal(np.sort(epoch), np.sort(old)) or not np.array_equal(epoch // 128, strata):
            raise ValueError("The expanded arm changed the fixed cut-depth histogram")
        epochs.append(epoch)
    return np.stack(epochs)


def freeze(prefix, previous, out):
    launch, _, _, _, identities, schedules, sources = pilot.load_protocol(prefix)
    original = pilot.USAGE.verified(previous / "unseen-cuts.npz", UNSEEN_SHA)
    report = curve.read_json(previous / "independent-audit.json")
    if report["unseen_cut_audit"]["matched_unseen_targets"] != 2000:
        raise ValueError("The original same-image evaluation panel is unverified")
    fit_rows, old = curve.schedule_arrays(schedules["fit"])
    dev_rows, dev_cuts = curve.schedule_arrays(schedules["select"])
    with np.load(original, allow_pickle=False) as reference:
        unseen_rows, unseen_cuts = reference["rows"], reference["unseen_cuts"]
        if (not np.array_equal(unseen_rows, fit_rows) or not np.array_equal(reference["trained_cuts"], old)
                or not set(key(unseen_rows, unseen_cuts)).isdisjoint(key(fit_rows, old))):
            raise ValueError("The fixed same-image evaluation panel differs from its training reference")
    covered, alternative = [permuted_cuts(fit_rows, old, unseen_rows, unseen_cuts, seed) for seed in COVERAGE_SEEDS]
    old_by_image = {row: set(dev_cuts[dev_rows == row]) for row in range(200)}
    rng = np.random.default_rng(EXTRA_SEED)
    extra_rows = np.repeat(np.arange(200), 48)
    extra_cuts = np.concatenate([np.sort(rng.choice([cut for cut in range(s * 512, (s + 1) * 512)
                                                     if cut not in old_by_image[row]], size=8, replace=False))
                                 for row in range(200) for s in range(6)])
    classes = np.array([row["label"] for row in identities["select"]])
    donor_rows = np.arange(200)
    for label in np.unique(classes):
        members = np.flatnonzero(classes == label)
        donor_rows[members] = np.roll(members, 1)
    schedule_path = out / "schedule.npz"
    np.savez_compressed(schedule_path, fit_rows=fit_rows, repeat_cuts=np.repeat(old[None, :], 3, axis=0),
                        covered_cuts=covered, covered_alt_cuts=alternative, unseen_rows=unseen_rows, unseen_cuts=unseen_cuts,
                        dev_rows=dev_rows, dev_cuts=dev_cuts, extra_rows=extra_rows, extra_cuts=extra_cuts,
                        donor_image_rows=donor_rows)
    curve.save_json(out / "protocol.json", {"sources": sources, "schedule_sha256": curve.digest_file(schedule_path),
                    "prior_unseen_sha256": curve.digest_file(original), "origin_checkpoint_sha256": curve.ORIGIN_SHA,
                    "coverage_seeds": COVERAGE_SEEDS, "extra_seed": EXTRA_SEED, "horizons": HORIZONS,
                    "checkpoints": CHECKS, "batch_size": pilot.BATCH_SIZE, "fit_targets_each_epoch": len(fit_rows),
                    "old_development_targets": len(dev_cuts), "extra_development_targets": len(extra_cuts),
                    "frequency_padded_positions": launch["candidate_scoring_development_positions"]["bpe"]["padded"],
                    "terminal_opened": False, "official_test_opened": False, "resource": curve.resource_receipt()})
    pilot.PILOT.event("coverage.frozen", "Froze repeat, coverage, and both evaluation schedules", hash=curve.digest_file(schedule_path))


def load(prefix, out):
    _, words, candidates, images, identities, schedules, sources = pilot.load_protocol(prefix)
    protocol = curve.read_json(out / "protocol.json")
    if sources != protocol["sources"]:
        raise ValueError("Frozen data sources changed since schedule registration")
    with np.load(pilot.USAGE.verified(out / "schedule.npz", protocol["schedule_sha256"]), allow_pickle=False) as data:
        arrays = {name: data[name] for name in data.files}
    raw_images = {role: np.stack([pilot.paired.raw_order(image) for image in group]) for role, group in images.items()}
    frequency = next(row for row in candidates if row["rank"] == curve.FREQUENCY)
    return protocol, arrays, raw_images, identities, schedules, words, frequency


def batches(rows, cuts):
    size = pilot.BATCH_SIZE
    if len(cuts) != len(rows) or len(rows) % size:
        raise ValueError("A frozen panel must have equal rows and cuts in whole batches")
    for offset in range(0, len(rows), size):
        yield rows[offset:offset + size], cuts[offset:offset + size]


def crop_recent(batch, horizon):
    kept = batch.valid_mask & (batch.endpoints > (batch.cuts - horizon)[:, None])
    kept[:, 0] = False
    last = kept.sum(dim=1)
    shape = (len(last), int(last.max()) + 1)
    tokens = torch.full(shape, pilot.PAD, dtype=torch.int64)
    endpoints = torch.zeros(shape, dtype=torch.int64)
    tokens[:, 0] = pilot.BOS
    for i, mask in enumerate(kept):
        tail = int(last[i]) + 1
        tokens[i, 1:tail] = batch.input_ids[i, mask]
        endpoints[i, 1:tail] = batch.endpoints[i, mask]
    return pilot.paired.Batch(tokens, endpoints, torch.arange(shape[1]) <= last[:, None], last,
                               batch.labels, batch.image_rows, batch.cuts)


@torch.inference_mode()
def batch_output(model, batch, targets, new_word):
    padded_positions(batch, pilot.BOS, pilot.PAD)
    logits = model(batch, new_word)
    if logits.shape != (len(targets), 256) or not torch.isfinite(logits).all():
        raise ValueError("Wrong or nonfinite next-byte logits")
    return {"logits": logits.numpy(), "labels": targets, "effective": (batch.last_index + 1).numpy(),
            "padded_width": np.array([batch.input_ids.shape[1]])}


def join_outputs(outputs):
    return {name: np.concatenate([row[name] for row in outputs]) for name in outputs[0]}


def predict(model, packer, originals, rows, cuts, new_word=None):
    start = time.perf_counter()
    buffers = []
    for group_rows, group_cuts in batches(rows, cuts):
        batch = pilot.pack(packer, originals, group_rows, group_cuts)
        buffers.append(batch_output(model, batch, originals[group_rows, group_cuts], new_word))
    return join_outputs(buffers), time.perf_counter() - start


def stats(buf, rows):
    loss = F.cross_entropy(torch.from_numpy(buf["logits"]).to(torch.float64),
                           pilot.paired.as_long(buf["labels"]), reduction="none").numpy()
    totals = np.bincount(rows, weights=loss)
    counts = np.bincount(rows)
    return loss, {"targets": len(loss), "images": len(np.unique(rows)), "nll": float(loss.mean()),
                  "mean_image_nll": float((totals[counts > 0] / counts[counts > 0]).mean()),
                  "effective_positions": int(buf["effective"].sum()),
                  "padded_positions": int(buf["padded_width"].sum() * pilot.BATCH_SIZE),
                  "bf16_padded_capacity_bytes": int(buf["padded_width"].sum() * pilot.BATCH_SIZE * 384)}


def adapted_frequency(model, words, candidate, raw_images, schedules):
    model.eval().requires_grad_(False)
    packer = pilot.paired.PrefixPacker(words[:pilot.WORD] + [words[candidate["father_id"]]])
    initial = model.embedding.weight[candidate["child_ids"]].mean(dim=0).clone()
    new_word = torch.nn.Parameter(initial)
    fit = pilot.fit(model, packer, raw_images["adapt_new_word"], schedules["adapt_new_word"], new_word, candidate["rank"])
    return packer, new_word.detach(), fit


def checked_delta(left, right, rows, identities):
    image_ids, inverse = np.unique(rows, return_inverse=True)
    cls = np.array([identities[i]["label"] for i in image_ids])
    return curve.paired_delta(left, right, inverse, cls)


def train_arm(prefix, origin, out, arm):
    protocol, arrays, raw_images, ids, schedules, words, frequency = load(prefix, out)
    arm_out = out / arm
    arm_out.mkdir(exist_ok=False)
    names = {"repeat": "repeat_cuts", "coverage": "covered_cuts", "coverage-alt": "covered_alt_cuts"}
    epochs = arrays[names[arm]]
    fit_rows = arrays["fit_rows"]
    old = arrays["repeat_cuts"][0]
    init = pilot.USAGE.verified(origin / "common-gru.pt", protocol["origin_checkpoint_sha256"])
    torch.manual_seed(pilot.SEED)
    model = pilot.CausalGru()
    model.load_state_dict(torch.load(init, map_location="cpu", weights_only=True))
    optimizer = torch.optim.Adam(model.parameters(), lr=pilot.LEARNING_RATE)
    parent = pilot.paired.PrefixPacker(words[:pilot.WORD])
    fixed_counts = np.bincount(raw_images["fit"][fit_rows, old], minlength=256)
    own_counts = fixed_counts.copy()
    prior_fit, total = set(key(fit_rows, old)), set(key(np.tile(fit_rows, len(epochs)), epochs.ravel()))
    arm_report = {"arm": arm, "fit_presentations": int(epochs.size), "unique_fit": len(total),
                  "new_unique_fit": len(total - prior_fit), "fit_images": len(np.unique(fit_rows)), "checkpoints": []}
    pilot.PILOT.event("coverage.arm_started", "Started matched arm", **{k: v for k, v in arm_report.items() if k != "checkpoints"})
    for step, cuts in zip(CHECKS, epochs, strict=True):
        own_counts += np.bincount(raw_images["fit"][fit_rows, cuts], minlength=256)
        model.train().requires_grad_(True)
        receipt = pilot.fit(model, parent, raw_images["fit"], list(batches(fit_rows, cuts)),
                            optimizer=optimizer, previous_updates=step - 250)
        if receipt["updates"] != 250:
            raise ValueError("The matched common optimizer update count changed")
        curve.save_json(arm_out / f"fit-{step}.json", receipt)
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "common_updates": step},
                   arm_out / f"checkpoint-{step}.pt")
        freq_packer, new_word, adaptation = adapted_frequency(model, words, frequency, raw_images, schedules)
        dev_rows, dev_cuts = arrays["dev_rows"], arrays["dev_cuts"]
        unseen_rows, unseen_cuts = arrays["unseen_rows"], arrays["unseen_cuts"]
        dev, dev_seconds = predict(model, freq_packer, raw_images["select"], dev_rows, dev_cuts, new_word)
        unseen, unseen_seconds = predict(model, parent, raw_images["fit"], unseen_rows, unseen_cuts)
        dev_loss, dev_stats = stats(dev, dev_rows)
        _, unseen_stats = stats(unseen, unseen_rows)
        if dev_stats["padded_positions"] != protocol["frequency_padded_positions"]:
            raise ValueError("The actual common frequency-arm padding changed")
        np.savez_compressed(arm_out / f"scores-{step}.npz", frequency_vector=new_word.numpy(),
                            **{f"dev_{k}": v for k, v in dev.items()}, **{f"unseen_{k}": v for k, v in unseen.items()})
        baseline = {"uniform": np.full(len(dev_rows), np.log(256))}
        baseline.update({name: -np.log((counts[dev["labels"]] + 1) / (counts.sum() + 256))
                         for name, counts in (("fixed_marginal", fixed_counts), ("own_marginal", own_counts))})
        result = {"common_updates": step, "dev": {**dev_stats, "seconds": dev_seconds},
                  "same_image_unseen": {**unseen_stats, "seconds": unseen_seconds}, "adaptation": adaptation,
                  "baselines": {name: {"nll": float(value.mean()),
                                       **checked_delta(dev_loss, value, dev_rows, ids["select"])}
                                for name, value in baseline.items()}}
        curve.save_json(arm_out / f"scores-{step}.json", result)
        arm_report["checkpoints"].append(result)
        pilot.PILOT.event("coverage.arm_scored", "Scored fixed development and same-image unseen targets",
                          arm=arm, update=step, dev_nll=dev_stats["nll"], unseen_nll=unseen_stats["nll"])
    curve.save_json(arm_out / "result.json", {**arm_report, "resource": curve.resource_receipt()})
    np.savez(arm_out / "marginals.npz", fixed_counts=fixed_counts, own_counts=own_counts)


def diagnose_arm(prefix, out, arm):
    _, arrays, originals, ids, _, words, frequency = load(prefix, out)
    arm_out = out / arm
    if (arm_out / "extra.npz").exists():
        raise ValueError("The matched prefix diagnostic already exists")
    model = pilot.CausalGru()
    model.load_state_dict(torch.load(arm_out / "checkpoint-1000.pt", map_location="cpu", weights_only=True)["model"])
    model.eval()
    packer = pilot.paired.PrefixPacker(words[:pilot.WORD] + [words[frequency["father_id"]]])
    with np.load(arm_out / "scores-1000.npz", allow_pickle=False) as data:
        vector = torch.from_numpy(data["frequency_vector"])
    rows, cuts = arrays["extra_rows"], arrays["extra_cuts"]
    started = time.perf_counter()
    names = ("true", "donor", "recent_128", "recent_512")
    per_batch = {name: [] for name in names}
    for index, (group_rows, group_cuts) in enumerate(batches(rows, cuts), 1):
        values = originals["select"]
        own = pilot.pack(packer, values, group_rows, group_cuts)
        donor = pilot.pack(packer, values, arrays["donor_image_rows"][group_rows], group_cuts)
        targets = values[group_rows, group_cuts]
        contexts = (own, donor, crop_recent(own, HORIZONS[0]), crop_recent(own, HORIZONS[1]))
        for name, context in zip(names, contexts, strict=True):
            per_batch[name].append(batch_output(model, context, targets, vector))
        if index % 400 == 0:
            pilot.PILOT.event("coverage.prefix_scored", "Scored matched prefix contexts", arm=arm,
                              targets=index * pilot.BATCH_SIZE, elapsed=time.perf_counter() - started)
    buffers = {name: join_outputs(records) for name, records in per_batch.items()}
    true = buffers["true"]
    if any(not np.array_equal(true["labels"], buffer["labels"]) for buffer in buffers.values()):
        raise ValueError("A diagnostic used a different original next-byte label")
    np.savez_compressed(arm_out / "extra.npz", **true, **{f"{name}_{key}": value for name, buf in buffers.items()
                        if name != "true" for key, value in buf.items() if key != "labels"})
    losses, metrics = {}, {}
    for name, buf in buffers.items():
        losses[name], metrics[name] = stats(buf, rows)
    contrasts = {name: checked_delta(losses["true"], value, rows, ids["select"])
                 for name, value in losses.items() if name != "true"}
    by_depth = [{"stratum": depth, "targets": int((cuts // 512 == depth).sum()),
                 "means": {name: float(value[cuts // 512 == depth].mean()) for name, value in losses.items()}}
                for depth in range(6)]
    curve.save_json(arm_out / "extra.json", {"metrics": metrics, "seconds": time.perf_counter() - started, "contrasts": contrasts,
                    "by_depth": by_depth, "resource": curve.resource_receipt()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "fit", "diagnose"))
    parser.add_argument("--prefix-run", type=Path, required=True)
    parser.add_argument("--previous", type=Path)
    parser.add_argument("--origin", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--arm", choices=("repeat", "coverage", "coverage-alt"))
    args = parser.parse_args()
    process = psutil.Process()
    process.nice(psutil.IDLE_PRIORITY_CLASS if pilot.paired.os.name == "nt" else 19)
    process.cpu_affinity(process.cpu_affinity()[:1])
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if psutil.virtual_memory().available < pilot.PILOT.MIN_FREE:
        raise RuntimeError("Insufficient CPU memory")
    threading.Thread(target=pilot.PILOT.memory_watch, args=(process,), daemon=True).start()
    if args.stage == "freeze":
        if args.previous is None:
            parser.error("freeze requires --previous")
        args.out.mkdir(parents=True, exist_ok=False)
        freeze(args.prefix_run, args.previous, args.out)
    elif args.stage == "fit":
        if args.origin is None or args.arm is None:
            parser.error("fit requires --origin and --arm")
        train_arm(args.prefix_run, args.origin, args.out, args.arm)
    else:
        if args.arm is None:
            parser.error("diagnose requires --arm")
        diagnose_arm(args.prefix_run, args.out, args.arm)


if __name__ == "__main__":
    main()
