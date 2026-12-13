"""Run the frozen CIFAR-10 256-rule CPU autoregressive development pilot."""

import cifar10_ar_prefix_inputs as paired

import argparse
from dataclasses import replace
from pathlib import Path
import threading
import time

import numpy as np
import psutil
import torch
from torch import nn
from torch.nn import functional as F

from cifar10_ar_nll_eval import PairedNllEvaluator, padded_positions, paired_intervals, superior
from rgb_capacity_study import digest_file, read_json, resource_receipt, save_json


LAUNCH_SHA = "da3ee09de754726357a636f3b7e3ae5c633cbd347441b978ca18161600a860d3"
BATCH_SIZE, SEED, LEARNING_RATE = 8, 291133, 0.001
WORD, BOS, PAD = 511, 512, 513
PILOT, USAGE = paired.PILOT, paired.usage


class CausalGru(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(514, 64, padding_idx=PAD)
        self.gru = nn.GRU(64, 64, batch_first=True)
        self.head = nn.Linear(64, 256)
        phase = torch.arange(paired.PIXELS + 1)[:, None] * (10000 ** (-torch.arange(0, 64, 2) / 64))
        positions = torch.stack((phase.sin(), phase.cos()), dim=-1).flatten(1)
        self.register_buffer("positions", positions, persistent=False)

    def forward(self, batch, new_word=None):
        values = self.embedding(batch.input_ids)
        if new_word is not None:
            values = torch.where(batch.input_ids[..., None] == WORD, new_word, values)
        hidden, _ = self.gru(values + self.positions[batch.endpoints])
        return self.head(hidden[torch.arange(len(batch.labels)), batch.last_index])


def load_protocol(root):
    frozen = root / "paper-launch-256"
    launch = read_json(USAGE.verified(frozen / "launch.json", LAUNCH_SHA))
    SUPPORT = root / "paper-preflight-256" / "support.json"
    support = read_json(USAGE.verified(SUPPORT, launch["support_sha256"]))
    candidates = [row for row in support["candidates"] if row["passes_support_gate"]]
    if len(candidates) != 8 or candidates[0]["rank"] != launch["frozen_frequency_rank"]:
        raise ValueError("The eight original candidates or the frequency reference changed")
    report = read_json(root / "run-01" / "report.json")
    usage_run = Path(report["usage_run"])
    _, dev_images, dev_identities, vocabulary = paired.load_inputs(usage_run)
    if dev_identities != launch["candidate_scoring_samples"] or report["image_identities"] != dev_identities:
        raise ValueError("The frozen development images changed")
    words, _, _ = USAGE.vocabulary(USAGE.verified(Path(vocabulary["path"]), vocabulary["sha256"]))
    for candidate in candidates:
        children = candidate["child_ids"]
        expanded = "".join(words[child] for child in children)
        if (max(children) >= WORD or words[candidate["father_id"]] != expanded
                or bytes(ord(symbol) - 256 for symbol in expanded).hex() != candidate["bytes_hex"]):
            raise ValueError("A candidate no longer has its exact expansion from the shared vocabulary")
    learn_split = Path(read_json(usage_run / "split.json")["parent_split"])
    learn = read_json(learn_split)["splits"]["learn"]
    with np.load(USAGE.verified(learn_split.with_name("learn.npz"), learn["array_sha256"]), allow_pickle=False) as pack:
        allowed = pack["images"]
    learn_rows = {row["sha256"]: i for i, row in enumerate(learn["samples"])}
    identities = {role: launch[key] for role, key in (("fit", "model_fit_samples"),
                  ("adapt_new_word", "new_word_adapt_samples"), ("select", "candidate_scoring_samples"))}
    if len({row["sha256"] for group in identities.values() for row in group}) != 1800:
        raise ValueError("The frozen fitting, adaptation and scoring roles overlap")
    images = {"select": dev_images}
    for role in ("fit", "adapt_new_word"):
        images[role] = [allowed[learn_rows[row["sha256"]]] for row in identities[role]]
    for role, group in images.items():
        if any(PILOT.image_sha(image) != row["sha256"] for image, row in zip(group, identities[role], strict=True)):
            raise ValueError(f"The frozen {role} image content changed")
    schedules = {}
    with np.load(USAGE.verified(frozen / "schedule.npz", launch["schedule_sha256"]), allow_pickle=False) as data:
        for role, count in (("fit", 2000), ("adapt_new_word", 64), ("select", 3200)):
            rows, cuts = data[f"{role}_rows"], data[f"{role}_cuts"]
            if rows.shape != (count,) or cuts.shape != (count,):
                raise ValueError(f"The frozen {role} budget changed")
            schedules[role] = tuple((rows[i:i + BATCH_SIZE], cuts[i:i + BATCH_SIZE]) for i in range(0, count, BATCH_SIZE))
    sources = {"launch_sha256": LAUNCH_SHA, "schedule_sha256": launch["schedule_sha256"],
               "support_sha256": launch["support_sha256"], "vocabulary_sha256": vocabulary["sha256"],
               "learning_images_sha256": learn["array_sha256"], "development_input_report_sha256": digest_file(root / "run-01" / "report.json")}
    return launch, words, candidates, images, identities, schedules, sources


def pack(packer, originals, rows, cuts):
    batch = packer.pack_paired(originals, rows, cuts)["bpe"]
    paired.verify_batch(batch, packer, "bpe", originals)
    ids = batch.input_ids.masked_fill(batch.input_ids == paired.BOS, BOS)
    ids = ids.masked_fill(ids == paired.PAD, PAD)
    return replace(batch, input_ids=ids)


def fit(model, packer, originals, schedule, new_word=None, rank=None, *, optimizer=None, previous_updates=0,
        batch_builder=pack):
    started = time.perf_counter()
    if optimizer is None:
        params = model.parameters() if new_word is None else [new_word]
        optimizer = torch.optim.Adam(params, lr=LEARNING_RATE)
    steps = []
    for i, (rows, cuts) in enumerate(schedule, 1):
        batch = batch_builder(packer, originals, rows, cuts)
        optimizer.zero_grad(set_to_none=True)
        scores = model(batch, new_word)
        loss = F.cross_entropy(scores, batch.labels)
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite autoregressive training loss")
        loss.backward()
        if new_word is not None and not torch.isfinite(new_word.grad).all():
            raise ValueError("Nonfinite candidate embedding gradient")
        optimizer.step()
        steps.append({"update": previous_updates + i, "targets": len(rows), "nll": float(loss.detach()),
                      "effective_positions": int(batch.valid_mask.sum()),
                      "padded_positions": padded_positions(batch, BOS, PAD),
                      "new_word_positions": int((batch.input_ids == WORD).sum())})
        if i == 1 or i == len(schedule) or i % 25 == 0:
            PILOT.event("fit.update" if rank is None else "adapt.update", "Completed optimizer update",
                        rank=rank, elapsed=time.perf_counter() - started, **steps[-1])
    return {"updates": len(steps), "seconds": time.perf_counter() - started, "steps": steps}


@torch.inference_mode()
def score(model, packer, originals, images, identities, schedule, new_word):
    started = time.perf_counter()
    evaluator = PairedNllEvaluator(images, identities, schedule, arms=("frequency",), bos=BOS, pad=PAD)
    logits, labels, occurrences = [], [], []
    for i, (rows, cuts) in enumerate(schedule):
        batch = pack(packer, originals, rows, cuts)
        selected = model(batch, new_word)
        evaluator.add_selected("frequency", i, batch, [identities[row]["sha256"] for row in rows], selected)
        logits.append(selected.numpy())
        labels.append(batch.labels.numpy())
        occurrences.append((batch.input_ids == WORD).sum(dim=1).numpy())
    result = evaluator.finish()["arms"]["frequency"]
    result["seconds"] = time.perf_counter() - started
    nll = np.concatenate([evaluator.by_arm["frequency"][i]["loss"] for i in range(len(schedule))])
    return result, nll, np.concatenate(logits), np.concatenate(labels), np.concatenate(occurrences)


def causal_check(model, batch):
    with torch.inference_mode():
        ids = batch.input_ids.clone()
        ids[~batch.valid_mask] = 0
        altered = replace(batch, input_ids=ids)
        torch.testing.assert_close(model(batch), model(altered), atol=1e-6, rtol=0)
        outputs, _ = model.gru(model.embedding(batch.input_ids) + model.positions[batch.endpoints])
        all_scores = model.head(outputs)
        torch.testing.assert_close(model(batch), paired.select_next_logits(all_scores, batch), atol=1e-6, rtol=0)


def run(root, out):
    launch, words, candidates, images, identities, schedules, sources = load_protocol(root)
    originals = {role: np.stack([paired.raw_order(image) for image in group]) for role, group in images.items()}
    parent = paired.PrefixPacker(words[:WORD])
    torch.manual_seed(SEED)
    model = CausalGru()
    causal_check(model, pack(parent, originals["fit"], *schedules["fit"][0]))
    save_json(out / "protocol.json", {"inputs": sources, "seed": SEED, "batch_size": BATCH_SIZE,
              "learning_rate": LEARNING_RATE, "candidates": candidates, "resource": resource_receipt(),
              "terminal_images_opened": False, "official_test_opened": False})
    PILOT.event("protocol.verified", "Verified frozen CPU inputs and causal output", run_id=out.name)
    main_fit = fit(model, parent, originals["fit"], schedules["fit"])
    torch.save(model.state_dict(), out / "common-gru.pt")
    save_json(out / "common-fit.json", main_fit)
    model.eval().requires_grad_(False)
    rows = np.concatenate([rows for rows, _ in schedules["select"]])
    cuts = np.concatenate([cuts for _, cuts in schedules["select"]])
    summaries, nlls, counts = [], [], []
    for candidate in candidates:
        rank = candidate["rank"]
        packer = paired.PrefixPacker(words[:WORD] + [words[candidate["father_id"]]])
        if len(paired.full_boundaries(packer, images["select"], originals["select"])) != len(images["select"]):
            raise ValueError("The candidate did not round trip all development images")
        new_word = nn.Parameter(model.embedding.weight[candidate["child_ids"]].mean(dim=0).clone())
        adaptation = fit(model, packer, originals["adapt_new_word"], schedules["adapt_new_word"], new_word, rank)
        result, nll, logits, labels, occurrence = score(model, packer, originals["select"], images["select"],
                                                     identities["select"], schedules["select"], new_word)
        if rank == candidates[0]["rank"]:
            expected = launch["candidate_scoring_development_positions"]["bpe"]
            if (result["effective_positions"], result["padded_positions"]) != (expected["effective"], expected["padded"]):
                raise ValueError("Real frequency batches differ from the frozen capacity evidence")
        np.savez_compressed(out / f"rule-{rank}.npz", rows=rows, cuts=cuts, labels=labels, logits=logits, nll=nll,
                            candidate_token_counts=occurrence, new_word=new_word.detach().numpy())
        save_json(out / f"rule-{rank}.json", {"rank": rank, "adaptation": adaptation, "scoring": result})
        PILOT.event("candidate.scored", "Scored all frozen development targets", rank=rank,
                    nll=result["nll_per_original_byte"], seconds=result["seconds"], padded=result["padded_positions"])
        summaries.append({"rank": rank, "bytes_hex": candidate["bytes_hex"], "adaptation_updates": adaptation["updates"],
                          "adaptation_word_positions": sum(step["new_word_positions"] for step in adaptation["steps"]),
                          "full_images_round_tripped": len(images["select"]), **result})
        nlls.append(nll)
        counts.append(occurrence)

    image_classes = np.array([row["label"] for row in identities["select"]])
    for summary, nll, occurrence in zip(summaries, nlls, counts, strict=True):
        delta = nll - nlls[0]
        touched = (occurrence > 0) | (counts[0] > 0)
        per_image = np.bincount(rows, weights=delta) / np.bincount(rows)
        interval = paired_intervals(per_image, image_classes)
        position_ratio = summary["padded_positions"] / summaries[0]["padded_positions"]
        summary.update({"paired_vs_frequency": interval, "padded_positions_ratio_vs_frequency": position_ratio,
                        "passes_development_superiority": superior(interval["one_sided_upper_95"], position_ratio),
                        "touched_targets": int(touched.sum()), "touched_target_delta": float(delta[touched].mean()),
                        "untouched_target_max_abs_delta": float(np.abs(delta[~touched]).max(initial=0))})
    ordered = sorted(summaries, key=lambda entry: (entry["nll_per_original_byte"], entry["rank"]))
    save_json(out / "result.json", {"model": "single-layer causal GRU, width 64", "common_fit_updates": main_fit["updates"],
              "common_fit_checkpoint_sha256": digest_file(out / "common-gru.pt"), "scores": summaries,
              "loss_order": [row["rank"] for row in ordered],
              "loss_order_within_frequency_positions": [row["rank"] for row in ordered
                                                          if row["padded_positions_ratio_vs_frequency"] <= 1],
              "unmerged_development_padded_positions": launch["candidate_scoring_development_positions"]["transformed"]["padded"],
              "resource": resource_receipt(), "terminal_images_opened": False, "official_test_opened": False})
    PILOT.event("run.complete", "Finished frozen CPU AR development pilot", best_rank=ordered[0]["rank"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prefix-run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    process = psutil.Process()
    process.nice(psutil.IDLE_PRIORITY_CLASS if paired.os.name == "nt" else 19)
    process.cpu_affinity(process.cpu_affinity()[:1])
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if psutil.virtual_memory().available < PILOT.MIN_FREE:
        raise RuntimeError("Insufficient CPU memory")
    threading.Thread(target=PILOT.memory_watch, args=(process,), daemon=True).start()
    args.out.mkdir(parents=True, exist_ok=False)
    run(args.prefix_run.resolve(), args.out.resolve())


if __name__ == "__main__":
    main()
