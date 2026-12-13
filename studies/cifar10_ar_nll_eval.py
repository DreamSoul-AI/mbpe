"""Evaluate paired next-original-byte NLL on a frozen schedule."""

import cifar10_ar_prefix_inputs as paired

import argparse
from collections import Counter
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import re
import threading

import numpy as np
import psutil
import torch

from rgb_capacity_study import digest_file, read_json, resource_receipt, save_json


CLASSES = 256
NONINFERIOR_NLL = 0.01
MAX_COMPRESSION_RATIO = 0.8
BOOTSTRAP_SEED = 291134
ARMS = ("raw", "transformed", "frequency", "loss_selected")
FIXTURE_DELTAS = {"raw": 0.0, "transformed": 0.02, "frequency": 0.024, "loss_selected": 0.019}


def terminal_schedule(path, expected_sha256, batch_size):
    """Read only sealed identities, then enumerate their frozen byte cuts."""
    payload = Path(path).read_bytes()
    if sha256(payload).hexdigest() != expected_sha256:
        raise ValueError("The terminal identity manifest digest changed")
    manifest = json.loads(payload)
    samples = manifest.get("images") if isinstance(manifest, dict) else None
    if (not isinstance(samples, list) or len(samples) != 100
            or manifest.get("role") != "internal_terminal_evaluation"
            or Path(manifest["source"]).name != "data_batch_4"
            or manifest["targets_per_image"] != paired.PIXELS
            or manifest["observation_order"] != "G/R/B, columns within channel"
            or Counter(row["class"] for row in samples) != {label: 10 for label in range(10)}
            or len({row["index"] for row in samples}) != len(samples)
            or len({row["sha256_hwc"] for row in samples}) != len(samples)
            or any(type(row["index"]) is not int or not 0 <= row["index"] < 10000
                   or re.fullmatch(r"[a-f0-9]{64}", row["sha256_hwc"]) is None for row in samples)
            or type(batch_size) is not int or batch_size < 1):
        raise ValueError("The requested terminal plan differs from the frozen identity contract")
    rows = np.repeat(np.arange(len(samples), dtype="<u4"), paired.PIXELS)
    cuts = np.tile(np.arange(paired.PIXELS, dtype="<u4"), len(samples))
    targets = np.stack((rows, cuts), axis=1)
    plan = {"identity_manifest_sha256": expected_sha256, "status": manifest["status"], "images": len(samples),
            "targets_per_image": paired.PIXELS, "total_targets_each_arm": len(rows), "batch_size": batch_size,
            "batches": (len(rows) + batch_size - 1) // batch_size,
            "schedule_sha256_le_uint32_row_cut": sha256(targets.tobytes()).hexdigest(), "labels_materialized": False}
    identities = [{"sha256": row["sha256_hwc"], "label": row["class"]} for row in samples]
    return plan, targets, identities


def padded_positions(batch, bos, pad):
    ids, mask = batch.input_ids, batch.valid_mask
    if any(not tensor.is_cpu for tensor in vars(batch).values()):
        raise ValueError("This evaluator requires CPU tensors")
    if (ids.ndim != 2 or ids.dtype != torch.int64 or mask.shape != ids.shape
            or mask.dtype != torch.bool or batch.endpoints.shape != ids.shape
            or batch.endpoints.dtype != torch.int64
            or any(tensor.shape != (len(ids),) or tensor.dtype != torch.int64
                   for tensor in (batch.labels, batch.last_index, batch.image_rows, batch.cuts))):
        raise ValueError("Malformed prediction input tensors")
    if (torch.any(batch.last_index < 0) or torch.any(batch.last_index >= ids.shape[1])
            or not torch.equal(mask, torch.arange(ids.shape[1]) <= batch.last_index[:, None])
            or not (ids[:, 0] == bos).all() or not (ids[~mask] == pad).all()
            or not (batch.endpoints[:, 0] == 0).all() or not (batch.endpoints[~mask] == 0).all()
            or not torch.equal(batch.endpoints[torch.arange(len(ids)), batch.last_index], batch.cuts)):
        raise ValueError("False padding, BOS or final observed endpoint")
    content = ids[:, 1:][mask[:, 1:]]
    if torch.any(content < 0) or torch.any(content >= bos) or torch.any(batch.endpoints.diff(dim=1)[mask[:, 1:]] <= 0):
        raise ValueError("Invalid content token or nonincreasing byte endpoint")
    return ids.numel()


def paired_intervals(delta, labels):
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    totals = np.zeros(10000)
    for label in np.unique(labels):
        values = delta[labels == label]
        totals += values[rng.integers(len(values), size=(len(totals), len(values)))].sum(axis=1)
    estimates = totals / len(delta)
    return {"mean_image_delta": float(delta.mean()),
            "two_sided_95": np.quantile(estimates, [0.025, 0.975]).tolist(),
            "one_sided_upper_95": float(np.quantile(estimates, 0.95))}


def noninferior(upper_nll, padded_ratio):
    return upper_nll <= NONINFERIOR_NLL and padded_ratio <= MAX_COMPRESSION_RATIO


def superior(upper_nll, padded_ratio):
    return upper_nll < 0 and padded_ratio <= 1


class PairedNllEvaluator:
    """Verify every batch against trusted source images and accumulate NLL sums."""

    def __init__(self, images, identities, batches, arms=ARMS, *, bos=paired.BOS, pad=paired.PAD):
        if not arms or len(set(arms)) != len(arms) or not set(arms).issubset(ARMS):
            raise ValueError("Invalid evaluation arms")
        self.identities = [sample["sha256"] for sample in identities]
        self.image_classes = np.array([sample["label"] for sample in identities])
        if (len(set(self.identities)) != len(identities)
                or any(paired.PILOT.image_sha(image) != sample["sha256"]
                       for image, sample in zip(images, identities, strict=True))):
            raise ValueError("Wrong or repeated source image identity")
        originals = np.stack([paired.raw_order(image) for image in images])
        self.schedule = []
        used = set()
        for rows, cuts in batches:
            rows, cuts = np.asarray(rows), np.asarray(cuts)
            if (rows.ndim != 1 or len(rows) == 0 or rows.shape != cuts.shape
                    or rows.dtype.kind not in "iu" or cuts.dtype.kind not in "iu"
                    or np.any(rows < 0) or np.any(rows >= len(originals))
                    or np.any(cuts < 0) or np.any(cuts >= paired.PIXELS)):
                raise ValueError("Invalid frozen target schedule")
            keys = set((rows * paired.PIXELS + cuts).tolist())
            if len(keys) != len(rows) or keys & used:
                raise ValueError("Repeated image and cut in the frozen target schedule")
            used.update(keys)
            # Copy here so the caller cannot mutate the verification schedule afterwards.
            self.schedule.append((rows.copy(), cuts.copy(), originals[rows, cuts].copy()))
        if not self.schedule:
            raise ValueError("No scheduled targets")
        self.bos, self.pad = bos, pad
        self.by_arm = {name: {} for name in arms}

    @classmethod
    def from_terminal(cls, images, manifest, expected_sha256, coverage, *, batch_size=8, arms=ARMS,
                      bos=paired.BOS, pad=paired.PAD):
        plan, targets, identities = terminal_schedule(manifest, expected_sha256, batch_size)
        if (coverage.get("identity_manifest_sha256") != plan["identity_manifest_sha256"]
                or coverage.get("historical_coverage_verified") is not True):
            raise ValueError("Terminal identities are frozen, but historical coverage is unverified")
        batches = [(group[:, 0], group[:, 1]) for group in
                   (targets[i:i + batch_size] for i in range(0, len(targets), batch_size))]
        return cls(images, identities, batches, arms=arms, bos=bos, pad=pad)

    @torch.inference_mode()
    def add(self, arm, index, batch, image_sha256s, logits):
        return self._add(arm, index, batch, image_sha256s, logits, selected=False)

    @torch.inference_mode()
    def add_selected(self, arm, index, batch, image_sha256s, selected_logits):
        """Score a model whose output head runs on the last valid state only."""
        return self._add(arm, index, batch, image_sha256s, selected_logits, selected=True)

    def _add(self, arm, index, batch, image_sha256s, logits, *, selected):
        if arm not in self.by_arm or not 0 <= index < len(self.schedule) or index in self.by_arm[arm]:
            raise ValueError("Unexpected arm or batch, or batch scored twice")
        positions = padded_positions(batch, self.bos, self.pad)
        rows, cuts, labels = self.schedule[index]
        if (tuple(image_sha256s) != tuple(self.identities[row] for row in rows)
                or not np.array_equal(batch.image_rows.numpy(), rows)
                or not np.array_equal(batch.cuts.numpy(), cuts)
                or not np.array_equal(batch.labels.numpy(), labels)):
            raise ValueError("Image, original cut or raw label differs from the frozen schedule")
        if not logits.is_cpu or not logits.is_floating_point():
            raise ValueError("Expected floating point CPU logits")
        chosen = logits if selected else paired.select_next_logits(logits, batch)
        if chosen.shape != (len(batch.labels), CLASSES):
            raise ValueError("Expected one floating point CPU logits vector per scheduled target")
        chosen = chosen.to(torch.float64)
        if not torch.isfinite(chosen).all():
            raise ValueError("Nonfinite selected logits")
        losses = torch.nn.functional.cross_entropy(chosen, batch.labels, reduction="none")
        if not torch.isfinite(losses).all():
            raise ValueError("Nonfinite next-byte NLL")
        self.by_arm[arm][index] = {"loss": losses.numpy(), "padded_positions": positions,
                                   "effective_positions": int(batch.valid_mask.sum())}
        return chosen.numpy()

    def finish(self):
        rows = np.concatenate([row_ids for row_ids, _, _ in self.schedule])
        counts = np.bincount(rows, minlength=len(self.identities))
        scored = counts > 0
        result, by_image = {}, {}
        for arm, receipt in self.by_arm.items():
            if len(receipt) != len(self.schedule):
                raise ValueError("Missing targets in a paired arm")
            batch_results = [receipt[i] for i in range(len(self.schedule))]
            losses = np.concatenate([row["loss"] for row in batch_results])
            totals = np.bincount(rows, weights=losses, minlength=len(counts))
            means = totals[scored] / counts[scored]
            effective = sum(row["effective_positions"] for row in batch_results)
            padded = sum(row["padded_positions"] for row in batch_results)
            by_image[arm] = means
            result[arm] = {"targets": len(losses), "images": int(scored.sum()),
                           "nll_sum": float(losses.sum()), "nll_per_original_byte": float(losses.mean()),
                           "mean_image_nll": float(means.mean()), "image_nll_sums": totals[scored].tolist(),
                           "effective_positions": effective, "padded_positions": padded,
                           "bf16_padded_capacity_bytes": 384 * padded}
        comparisons = {}
        for name, a, b in (("transform", "transformed", "raw"), ("compression", "frequency", "transformed"),
                           ("selection", "loss_selected", "frequency")):
            if a not in result or b not in result:
                continue
            diff = paired_intervals(by_image[a] - by_image[b], self.image_classes[scored])
            ratio = result[a]["padded_positions"] / result[b]["padded_positions"]
            comparisons[name] = {**diff, "positions_ratio": ratio, "contrast": [a, b]}
            if name == "compression":
                comparisons[name]["passes"] = noninferior(diff["one_sided_upper_95"], ratio)
            elif name == "selection":
                comparisons[name]["passes"] = superior(diff["one_sided_upper_95"], ratio)
        return {"images": [{"row": int(i), "sha256": self.identities[i], "class": int(self.image_classes[i]),
                            "targets": int(counts[i])} for i in np.flatnonzero(scored)],
                "arms": result, "comparisons": comparisons}


def synthetic_logits(batch, arm, delta=None):
    # Construct an analytical NLL for the selected label. NaN elsewhere catches wrong gathers.
    expected_loss = 0.7 + (batch.labels.numpy() % 11) * 0.027 + (FIXTURE_DELTAS[arm] if delta is None else delta)
    logit = np.log(255 / np.expm1(expected_loss))
    logits = torch.full((*batch.input_ids.shape, CLASSES), float("nan"), dtype=torch.float32, device="cpu")
    rows = torch.arange(len(batch.labels))
    logits[rows, batch.last_index] = 0
    logits[rows, batch.last_index, batch.labels] = torch.from_numpy(logit.astype(np.float32))
    return logits, expected_loss


def fixture_inputs(input_run):
    report = read_json(input_run / "report.json")
    _, images, identities, _ = paired.load_inputs(Path(report["usage_run"]))
    if identities != report["image_identities"]:
        raise ValueError("The previously exposed fixture images changed")
    with np.load(paired.usage.verified(input_run / "schedule.npz", report["schedule_sha256"]), allow_pickle=False) as data:
        frozen = {name: (data[f"{name}_rows"][:32], data[f"{name}_cuts"][:32]) for name in report["samples"]}
    fixture_batches = []
    seen = set()
    for name, sample in report["samples"].items():
        path = paired.usage.verified(input_run / sample["path"], sample["sha256"])
        with np.load(path, allow_pickle=False) as data:
            if not np.array_equal(data["raw__image_rows"], frozen[name][0]) or not np.array_equal(data["raw__cuts"], frozen[name][1]):
                raise ValueError("Exposure sample differs from its frozen schedule")
            keeper = []
            for i, (row, cut) in enumerate(zip(data["raw__image_rows"], data["raw__cuts"], strict=True)):
                if (row, cut) not in seen:
                    keeper.append(i)
                    seen.add((row, cut))
            batches = {arm: paired.Batch(**{
                field: torch.from_numpy(data[f"{source}__{field}"][keeper]) for field in paired.Batch.__dataclass_fields__
            }) for arm, source in (("raw", "raw"), ("transformed", "transformed"), ("frequency", "bpe"),
                                   ("loss_selected", "bpe"))}
        fixture_batches.append((name, batches))
    return images, identities, fixture_batches


def compact_fixture(compact_run, images, identities):
    launch = read_json(compact_run / "launch.json")
    if (launch["candidate_scoring_samples"] != identities or launch["conditional_budget"]["batch_size"] != 8
            or launch["conditional_budget"]["fit_optimizer_updates"] != 250
            or launch["shape"]["vocab_in"] != 514 or launch["shape"]["vocab_out"] != 256):
        raise ValueError("Compact fixture does not match the frozen 250-update pilot")
    schedule = paired.usage.verified(compact_run / "schedule.npz", launch["schedule_sha256"])
    with np.load(schedule, allow_pickle=False) as data:
        rows, cuts = data["select_rows"][:8], data["select_cuts"][:8]
    engine = PairedNllEvaluator(images, identities, [(rows, cuts)], bos=launch["shape"]["compact_bos"],
                                pad=launch["shape"]["compact_pad"])
    fixture = paired.usage.verified(compact_run / "compact-fixture.npz", launch["compact_fixture_sha256"])
    with np.load(fixture, allow_pickle=False) as data:
        for arm, name in zip(ARMS, ("raw", "transformed", "bpe", "candidate_fixture"), strict=True):
            batch = paired.Batch(**{field: torch.from_numpy(data[f"select__{name}__{field}"])
                                    for field in paired.Batch.__dataclass_fields__})
            logits, expected = synthetic_logits(batch, arm)
            engine.add(arm, 0, batch, [identities[row]["sha256"] for row in rows], logits)
            if not np.allclose(engine.by_arm[arm][0]["loss"], expected, atol=1e-6, rtol=0):
                raise ValueError("The compact fixture NLL differs from the analytical value")
    return engine.finish()


def reject_tests(images, identities, schedule, batch):
    labels = batch.labels.clone()
    labels[0] ^= 1
    wrong_row = batch.image_rows.clone()
    wrong_row[0] = (wrong_row[0] + 1) % len(images)
    wrong_cut = batch.cuts.clone()
    wrong_cut[0] = (wrong_cut[0] + 1) % paired.PIXELS
    wrong_mask = batch.valid_mask.clone()
    wrong_mask[0, 0] = False
    wrong_end = batch.endpoints.clone()
    wrong_end[0, batch.last_index[0]] += 1
    digest_list = [identities[row]["sha256"] for row in batch.image_rows.tolist()]
    wrong_digests = digest_list.copy()
    wrong_digests[0] = "0" * 64
    logits, _ = synthetic_logits(batch, "raw")
    engine = PairedNllEvaluator(images, identities, schedule, arms=("raw",))
    checks = {
        "wrong_image_identity": lambda: engine.add("raw", 0, batch, wrong_digests, logits),
        "wrong_image_row": lambda: engine.add("raw", 0, replace(batch, image_rows=wrong_row), digest_list, logits),
        "wrong_raw_cut": lambda: engine.add("raw", 0, replace(batch, cuts=wrong_cut), digest_list, logits),
        "wrong_raw_label": lambda: engine.add("raw", 0, replace(batch, labels=labels), digest_list, logits),
        "wrong_padding_mask": lambda: engine.add("raw", 0, replace(batch, valid_mask=wrong_mask), digest_list, logits),
        "wrong_end_coordinate": lambda: engine.add("raw", 0, replace(batch, endpoints=wrong_end), digest_list, logits),
        "wrong_class_space": lambda: engine.add("raw", 0, batch, digest_list, logits[..., :255]),
        "missing_targets": engine.finish,
        "duplicate_frozen_target": lambda: PairedNllEvaluator(images, identities, [schedule[0], schedule[0]]),
        "wrong_source_image": lambda: PairedNllEvaluator(images[1:] + images[:1], identities, schedule),
    }
    for operation in checks.values():
        paired.expect_error(operation)
    logits[0, batch.last_index[0], 0] = float("nan")
    paired.expect_error(lambda: engine.add("raw", 0, batch, digest_list, logits))
    logits[0, batch.last_index[0], 0] = 0
    engine.add("raw", 0, batch, digest_list, logits)
    paired.expect_error(lambda: engine.add("raw", 0, batch, digest_list, logits))
    return [*checks, "nonfinite_selected_logits", "duplicate_scored_batch"]


def one_extra_padding_column(batch):
    pad = torch.full((len(batch.labels), 1), paired.PAD, dtype=torch.int64)
    return replace(batch, input_ids=torch.cat((batch.input_ids, pad), dim=1),
                   endpoints=torch.cat((batch.endpoints, torch.zeros_like(pad)), dim=1),
                   valid_mask=torch.cat((batch.valid_mask, torch.zeros_like(pad, dtype=torch.bool)), dim=1))


def negative_decisions(images, identities, schedule, fixture_batches):
    engine = PairedNllEvaluator(images, identities, schedule)
    for i, (_, batches) in enumerate(fixture_batches):
        image_sha256 = tuple(identities[row]["sha256"] for row in batches["raw"].image_rows.tolist())
        for arm, batch in batches.items():
            if arm == "loss_selected":
                batch = one_extra_padding_column(batch)
            offset = {"frequency": 0.035, "loss_selected": 0.029}.get(arm)
            logits, _ = synthetic_logits(batch, arm, delta=offset)
            engine.add(arm, i, batch, image_sha256, logits)
    contrasts = engine.finish()["comparisons"]
    compression, selection = (contrasts[name] for name in ("compression", "selection"))
    if (compression["passes"] or compression["one_sided_upper_95"] <= NONINFERIOR_NLL
            or compression["positions_ratio"] > MAX_COMPRESSION_RATIO
            or selection["passes"] or selection["one_sided_upper_95"] >= 0 or selection["positions_ratio"] <= 1):
        raise ValueError("The two synthetic negative contrasts did not fail on their intended criterion")
    return contrasts


def fixture(input_run, compact_run, terminal_manifest, terminal_sha, out):
    images, identities, fixture_batches = fixture_inputs(input_run)
    schedule = [(arms["raw"].image_rows.numpy(), arms["raw"].cuts.numpy()) for _, arms in fixture_batches]
    engine = PairedNllEvaluator(images, identities, schedule)
    selected = {}
    readback = []
    for i, (name, batches) in enumerate(fixture_batches):
        original = batches["raw"]
        image_sha256 = [identities[row]["sha256"] for row in original.image_rows.tolist()]
        record = {"fixture": name, "rows": original.image_rows.tolist(), "cuts": original.cuts.tolist(),
                  "labels": original.labels.tolist(), "image_sha256": image_sha256, "arms": {}}
        for arm, batch in batches.items():
            logits, expected = synthetic_logits(batch, arm)
            key = f"{i}__{arm}"
            selected[key] = engine.add(arm, i, batch, image_sha256, logits)
            observed = engine.by_arm[arm][i]["loss"]
            if not np.allclose(observed, expected, atol=1e-6, rtol=0):
                raise ValueError("Fixture NLL differs from the analytical value")
            record["arms"][arm] = {"selected_logits_key": key, "padded_width": batch.input_ids.shape[1],
                                   "effective_lengths": (batch.last_index + 1).tolist()}
        readback.append(record)
    results = engine.finish()
    if not all(results["comparisons"][name]["passes"] for name in ("compression", "selection")):
        raise ValueError("Analytical fixture should pass both decision boundaries")
    assert noninferior(0.01, 0.8) and not noninferior(0.01001, 0.8) and not noninferior(0.0, 0.80001)
    assert superior(-0.0001, 1) and not superior(0, 1) and not superior(-0.001, 1.00001)
    rejects = reject_tests(images, identities, schedule, fixture_batches[0][1]["raw"])
    compact = compact_fixture(compact_run, images, identities)
    terminal, cuts, _ = terminal_schedule(terminal_manifest, terminal_sha, batch_size=8)
    if tuple(cuts[0]) != (0, 0) or tuple(cuts[-1]) != (99, 3071):
        raise ValueError("The frozen terminal roster boundary is wrong")
    paired.expect_error(lambda: terminal_schedule(terminal_manifest, "0" * 64, 8))
    rejects.append("wrong_terminal_manifest_digest")
    paired.expect_error(lambda: PairedNllEvaluator.from_terminal(None, terminal_manifest, terminal_sha, {}))
    rejects.append("unverified_terminal_coverage")
    negatives = negative_decisions(images, identities, schedule, fixture_batches)
    out.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(out / "selected-fixture-logits.npz", **selected)
    save_json(out / "fixture-report.json", {"evidence_kind": "synthetic_scoring_contract_fixture",
        "analytical_arm_deltas": FIXTURE_DELTAS, "model_trained_or_evaluated": False,
        "input_run": str(input_run), "input_report_sha256": digest_file(input_run / "report.json"),
        "scoring_plan_batches": readback, "image_identities": identities, "results": results,
        "compact_256_fixture": compact, "compact_launch_sha256": digest_file(compact_run / "launch.json"),
        "terminal_plan_without_images_or_labels": terminal,
        "synthetic_negative_decisions": negatives,
        "input_errors_rejected": rejects, "resource": resource_receipt()})
    print(f"Verified synthetic bookkeeping for {results['arms']['raw']['targets']} paired targets "
          f"and {len(rejects)} rejection checks", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-run", type=Path, required=True)
    parser.add_argument("--compact-run", type=Path, required=True)
    parser.add_argument("--terminal-manifest", type=Path, required=True)
    parser.add_argument("--terminal-sha256", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    process = psutil.Process()
    process.nice(psutil.IDLE_PRIORITY_CLASS if paired.os.name == "nt" else 19)
    process.cpu_affinity(process.cpu_affinity()[:1])
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if psutil.virtual_memory().available < paired.PILOT.MIN_FREE:
        raise RuntimeError("Insufficient free memory")
    threading.Thread(target=paired.PILOT.memory_watch, args=(process,), daemon=True).start()
    fixture(args.input_run.resolve(), args.compact_run.resolve(), args.terminal_manifest.resolve(),
            args.terminal_sha256, args.out.resolve())


if __name__ == "__main__":
    main()
