"""Measure the frozen frequency-arm CIFAR-10 CPU AR learning curve."""

import cifar10_ar_gru_pilot as pilot

import argparse
from pathlib import Path
import threading

import numpy as np
import psutil
import torch
from torch.nn import functional as F

from cifar10_ar_nll_eval import paired_intervals, superior
from rgb_capacity_study import digest_file, read_json, resource_receipt, save_json


CHECKPOINTS = (250, 500, 750, 1000)
ORIGIN_SHA = "03ba4cd37e3f59cbd748e0e8aeb95cb3dc7dde4a3847bf02f88428591bbeb63c"
FREQUENCY, ALTERNATIVE = 256, 260


def schedule_arrays(batches):
    return tuple(np.concatenate(column) for column in zip(*batches, strict=True))


def paired_delta(left, right, rows, classes):
    delta = left - right
    image_delta = np.bincount(rows, weights=delta) / np.bincount(rows)
    return paired_intervals(image_delta, classes)


def fit_baselines(originals, schedules):
    fit_rows, fit_cuts = schedule_arrays(schedules["fit"])
    fit_labels = originals["fit"][fit_rows, fit_cuts]
    rows, cuts = schedule_arrays(schedules["select"])
    labels = originals["select"][rows, cuts]
    counts = np.bincount(fit_labels, minlength=256)
    uniform = np.full(len(labels), np.log(256))
    marginal = -np.log((counts[labels] + 1) / (len(fit_labels) + 256))
    return rows, cuts, labels, counts, uniform, marginal


@torch.inference_mode()
def input_diagnostic(model, packer, originals, schedule, *, new_word=None, donor=None):
    losses, padded, effective = [], 0, 0
    for rows, cuts in schedule:
        observed_rows = rows if donor is None else donor[rows]
        batch = pilot.pack(packer, originals, observed_rows, cuts)
        scores = model(batch, new_word).to(torch.float64)
        actual = pilot.paired.as_long(originals[rows, cuts])
        loss = F.cross_entropy(scores, actual, reduction="none")
        if not torch.isfinite(loss).all():
            raise ValueError("Nonfinite loss in the fixed input diagnostic")
        losses.append(loss.numpy())
        padded += batch.input_ids.numel()
        effective += int(batch.valid_mask.sum())
    return np.concatenate(losses), {"padded_positions": padded, "effective_positions": effective}


def candidate_score(model, candidate, words, originals, images, identities, schedules):
    model.eval().requires_grad_(False)
    packer = pilot.paired.PrefixPacker(words[:pilot.WORD] + [words[candidate["father_id"]]])
    vector = torch.nn.Parameter(model.embedding.weight[candidate["child_ids"]].mean(dim=0).clone())
    adaptation = pilot.fit(model, packer, originals["adapt_new_word"], schedules["adapt_new_word"], vector, candidate["rank"])
    metrics, nll, logits, labels, occurrences = pilot.score(model, packer, originals["select"], images["select"],
                                                          identities["select"], schedules["select"], vector)
    return packer, vector.detach(), adaptation, metrics, nll, logits, labels, occurrences


def run(root, origin, out):
    launch, words, candidates, images, identities, schedules, sources = pilot.load_protocol(root)
    origin_summary = read_json(origin / "result.json")
    if origin_summary["common_fit_updates"] != CHECKPOINTS[0] or origin_summary["common_fit_checkpoint_sha256"] != ORIGIN_SHA:
        raise ValueError("The 250-update origin receipt differs from the registered origin")
    origin_weights = pilot.USAGE.verified(origin / "common-gru.pt", ORIGIN_SHA)
    if read_json(origin / "protocol.json")["inputs"] != sources:
        raise ValueError("The origin and continuation disagree on frozen input sources")
    originals = {role: np.stack([pilot.paired.raw_order(image) for image in group]) for role, group in images.items()}
    parent = pilot.paired.PrefixPacker(words[:pilot.WORD])
    classes = np.array([row["label"] for row in identities["select"]])
    donors = np.arange(len(classes))
    for label in np.unique(classes):
        group = np.flatnonzero(classes == label)
        donors[group] = np.roll(group, 1)
    if np.any(donors == np.arange(len(classes))):
        raise ValueError("Failed to assign a distinct same-class diagnostic donor")
    rows, cuts, labels, counts, uniform, marginal = fit_baselines(originals, schedules)
    save_json(out / "protocol.json", {"sources": sources, "origin_checkpoint_sha256": ORIGIN_SHA,
              "checkpoints": CHECKPOINTS, "common_batch_size": pilot.BATCH_SIZE, "seed": pilot.SEED,
              "optimizer_reset_only_at_origin": True, "marginal_alpha": 1,
              "marginal_fitting_targets": int(counts.sum()), "development_targets": len(labels),
              "terminal_opened": False, "official_test_opened": False, "resource": resource_receipt()})
    np.savez_compressed(out / "baselines.npz", rows=rows, cuts=cuts, labels=labels, counts=counts,
                        uniform_nll=uniform, marginal_nll=marginal, donor_rows=donors)
    torch.manual_seed(pilot.SEED)
    model = pilot.CausalGru()
    model.load_state_dict(torch.load(origin_weights, map_location="cpu", weights_only=True))
    optimizer = torch.optim.Adam(model.parameters(), lr=pilot.LEARNING_RATE)
    previous = CHECKPOINTS[0]
    checked = []
    frequency = next(row for row in candidates if row["rank"] == FREQUENCY)
    alternative = next(row for row in candidates if row["rank"] == ALTERNATIVE)
    for step in CHECKPOINTS:
        if step > previous:
            model.train().requires_grad_(True)
            fit = pilot.fit(model, parent, originals["fit"], schedules["fit"], optimizer=optimizer, previous_updates=previous)
            if previous + fit["updates"] != step:
                raise ValueError("Unexpected cumulative optimizer update count")
            save_json(out / f"fit-{step}.json", fit)
            torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "common_updates": step},
                       out / f"checkpoint-{step}.pt")
        previous = step
        packer, vector, adaptation, metrics, nll, logits, actual, occurrence = candidate_score(
            model, frequency, words, originals, images, identities, schedules)
        if not np.array_equal(actual, labels):
            raise ValueError("Frequency arm changed the frozen original byte labels")
        frequency_positions = launch["candidate_scoring_development_positions"]["bpe"]["padded"]
        if metrics["padded_positions"] != frequency_positions:
            raise ValueError("Frequency arm changed actual padding on the frozen schedule")
        if step == CHECKPOINTS[0]:
            with np.load(origin / "rule-256.npz", allow_pickle=False) as saved:
                np.testing.assert_array_equal(saved["rows"], rows)
                np.testing.assert_array_equal(saved["cuts"], cuts)
                np.testing.assert_array_equal(saved["labels"], labels)
                np.testing.assert_allclose(saved["logits"], logits, rtol=0, atol=1e-6)
        payload = {"logits": logits, "nll": nll, "candidate_token_counts": occurrence, "new_word": vector.numpy()}
        contrasts = {"uniform": paired_delta(nll, uniform, rows, classes),
                     "marginal": paired_delta(nll, marginal, rows, classes)}
        result = {"common_updates": step, "real_nll": metrics["nll_per_original_byte"],
                  "frequency_metrics": metrics, "frequency_adaptation": adaptation, "contrasts": contrasts}
        if step in (CHECKPOINTS[0], CHECKPOINTS[-1]):
            seen, seen_positions = input_diagnostic(model, parent, originals["fit"], schedules["fit"])
            payload["fitting_target_nll"] = seen
            result["parent_fitting_target_nll"] = float(seen.mean())
            result["parent_fitting_target_positions"] = seen_positions
        if step == CHECKPOINTS[-1]:
            wrong_prefix, donor_positions = input_diagnostic(model, packer, originals["select"], schedules["select"],
                                                             new_word=vector, donor=donors)
            payload["donor_nll"] = wrong_prefix
            result["same_class_donor_nll"] = float(wrong_prefix.mean())
            result["donor_positions"] = donor_positions
            contrasts["same_class_donor"] = paired_delta(nll, wrong_prefix, rows, classes)
        np.savez_compressed(out / f"scores-{step}.npz", **payload)
        save_json(out / f"scores-{step}.json", result)
        checked.append(result)
        pilot.PILOT.event("curve.scored", "Scored the frozen frequency arm and paired baselines",
                          update=step, nll=metrics["nll_per_original_byte"], padded=frequency_positions)

    stable = all(stage["contrasts"][baseline]["one_sided_upper_95"] < 0
                 for stage in checked[-2:] for baseline in ("uniform", "marginal"))
    context = checked[-1]["contrasts"]["same_class_donor"]["one_sided_upper_95"] < 0
    gate = {"stable_better_than_both_baselines": stable, "real_prefix_better_than_donor": context,
            "compared_alternative": stable and context}
    if gate["compared_alternative"]:
        candidate_packer, alt_vector, alt_fit, alt_metrics, alt_nll, alt_logits, alt_labels, alt_occurrence = candidate_score(
            model, alternative, words, originals, images, identities, schedules)
        if not np.array_equal(alt_labels, labels):
            raise ValueError("The alternative did not predict the same original byte labels")
        pilot.paired.full_boundaries(candidate_packer, images["select"], originals["select"])
        delta = paired_delta(alt_nll, nll, rows, classes)
        ratio = alt_metrics["padded_positions"] / checked[-1]["frequency_metrics"]["padded_positions"]
        gate.update({"alt_metrics": alt_metrics, "alt_adaptation": alt_fit, "alt_vs_frequency": delta,
                     "alt_padded_ratio": ratio, "alt_passes_superiority": superior(delta["one_sided_upper_95"], ratio)})
        np.savez_compressed(out / "alternative-260.npz", nll=alt_nll, logits=alt_logits, new_word=alt_vector.numpy(),
                            candidate_token_counts=alt_occurrence)
    save_json(out / "result.json", {"checkpoints": checked, "uniform_nll": float(uniform.mean()),
              "fitted_marginal_nll": float(marginal.mean()), "gate": gate, "resource": resource_receipt()})
    pilot.PILOT.event("curve.complete", "Finished frequency-arm continuation", **{name: gate[name] for name in
                      ("stable_better_than_both_baselines", "real_prefix_better_than_donor", "compared_alternative")})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prefix-run", type=Path, required=True)
    parser.add_argument("--origin", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    options = parser.parse_args()
    process = psutil.Process()
    process.nice(psutil.IDLE_PRIORITY_CLASS if pilot.paired.os.name == "nt" else 19)
    process.cpu_affinity(process.cpu_affinity()[:1])
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if psutil.virtual_memory().available < pilot.PILOT.MIN_FREE:
        raise RuntimeError("Insufficient CPU memory")
    threading.Thread(target=pilot.PILOT.memory_watch, args=(process,), daemon=True).start()
    options.out.mkdir(parents=True, exist_ok=False)
    run(options.prefix_run.resolve(), options.origin.resolve(), options.out.resolve())


if __name__ == "__main__":
    main()
