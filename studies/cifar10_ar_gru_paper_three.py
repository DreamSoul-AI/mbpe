"""Fit the matched CPU paper arms on original-byte targets and frozen CIFAR-10 cuts."""

import cifar10_ar_gru_coverage as coverage

import argparse
from dataclasses import replace
from functools import partial
from hashlib import sha256
from pathlib import Path
import threading
import time

import numpy as np
import psutil
import torch


pilot = coverage.pilot
paired = pilot.paired
digest = coverage.curve.digest_file
read = coverage.curve.read_json
save = coverage.curve.save_json
resource = coverage.curve.resource_receipt
CHECKPOINTS = (250, 500, 750, 1000)
ARMS = ("raw", "transformed", "bpe")
COVERAGE_SHA = "1b8359b06bfcce34231ba155b77fe43e16fc6d31bf54d2c4355b145b7807ffc2"
DENSE_SHA = "19399ac9e35ed0b79ca1c72759b369192cbf4d672f0f1f02dc99d499738c984e"


def arm_batch(packer, originals, rows, cuts, *, arm):
    observed = [originals[row, :cut] for row, cut in zip(rows, cuts, strict=True)]
    weight = packer.bytes_width
    if arm != "raw":
        observed = [paired.transformed_prefix(prefix) for prefix in observed]
    if arm == "bpe":
        observed = packer.parse(observed)
        weight = packer.width
    labels, image_rows, targets = (paired.as_long(x) for x in (originals[rows, cuts], rows, cuts))
    batch = paired.tensor_batch(observed, weight, labels, image_rows, targets)
    paired.verify_batch(batch, packer, arm, originals)
    ids = batch.input_ids.masked_fill(batch.input_ids == paired.BOS, pilot.BOS)
    ids = ids.masked_fill(ids == paired.PAD, pilot.PAD)
    return replace(batch, input_ids=ids)


def protocol(prefix, prior):
    pilot.USAGE.verified(prior / "schedule.npz", COVERAGE_SHA)
    dense_path = pilot.USAGE.verified(prior / "dense-unseen-schedule.npz", DENSE_SHA)
    previous, arrays, originals, identities, _, words, frequency = coverage.load(prefix, prior)
    if frequency["rank"] != 256 or words[511] != words[frequency["father_id"]]:
        raise ValueError("The registered 256-rule frequency vocabulary changed")
    with np.load(dense_path, allow_pickle=False) as data:
        dense_rows, dense_cuts = data["rows"], data["cuts"]
    fit_rows = np.tile(arrays["fit_rows"], 4)
    fit_cuts = np.concatenate((arrays["repeat_cuts"][0], arrays["covered_cuts"].ravel()))
    if len(fit_rows) != len(fit_cuts) or len(fit_rows) != 8000:
        raise ValueError("The frozen training schedule must contain 8,000 target presentations")
    panels = {"fit": (fit_rows, fit_cuts), "dense": (dense_rows, dense_cuts)}
    panels.update({name: (arrays[f"{name}_rows"], arrays[f"{name}_cuts"]) for name in ("dev", "unseen", "extra")})
    return previous, panels, arrays["donor_image_rows"], originals, identities, paired.PrefixPacker(words[:512])


def freeze(prefix, prior, out):
    prior_receipt, panels, donors, originals, identities, packer = protocol(prefix, prior)
    saved = {f"{name}_{kind}": value for name, values in panels.items()
             for kind, value in zip(("rows", "cuts"), values, strict=True)}
    saved["donor_image_rows"] = donors
    source = out / "schedule.npz"
    np.savez_compressed(source, **saved)
    torch.manual_seed(pilot.SEED)
    model = pilot.CausalGru()
    initial = out / "initial.pt"
    torch.save(model.state_dict(), initial)
    checks = {}
    fit_rows, fit_cuts = panels["fit"]
    target_bytes = np.stack((fit_rows, fit_cuts, originals["fit"][fit_rows, fit_cuts]), axis=1).astype("<u4").tobytes()
    for arm in ARMS:
        batch = arm_batch(packer, originals["fit"], fit_rows[:8], fit_cuts[:8], arm=arm)
        pilot.causal_check(model, batch)
        checks[arm] = coverage.padded_positions(batch, pilot.BOS, pilot.PAD)
    save(out / "protocol.json", {"sources": prior_receipt["sources"], "coverage_sha256": COVERAGE_SHA,
         "dense_sha256": DENSE_SHA, "schedule_sha256": digest(source), "initial_sha256": digest(initial),
         "fit_rows_cuts_labels_sha256_le_uint32": sha256(target_bytes).hexdigest(),
         "init_seed": pilot.SEED, "model_parameters": sum(p.numel() for p in model.parameters()), "width": 64,
         "vocab_in": 514, "vocab_out": 256, "batch_size": pilot.BATCH_SIZE, "learning_rate": pilot.LEARNING_RATE,
         "checkpoints": CHECKPOINTS, "first_batch_padded_positions": checks,
         "row_counts": {name: len(values[0]) for name, values in panels.items()},
         "used_official_test_images": False, "used_internal_terminal_images": False, "resource": resource()})
    pilot.PILOT.event("paper.frozen", "Validated exact common initial weights and causal batch contract",
                      sha256=digest(initial), schedule_sha256=digest(source), padded=checks)


def load(prefix, prior, out):
    before, panels, donors, originals, identities, packer = protocol(prefix, prior)
    receipt = read(out / "protocol.json")
    if receipt["sources"] != before["sources"]:
        raise ValueError("Original image provenance changed after registration")
    with np.load(pilot.USAGE.verified(out / "schedule.npz", receipt["schedule_sha256"]), allow_pickle=False) as data:
        for name, (rows, cuts) in panels.items():
            np.testing.assert_array_equal(data[f"{name}_rows"], rows)
            np.testing.assert_array_equal(data[f"{name}_cuts"], cuts)
        np.testing.assert_array_equal(data["donor_image_rows"], donors)
    return receipt, panels, donors, originals, identities, packer


def predict(model, packer, arm, originals, rows, cuts, donor=None):
    start = time.perf_counter()
    outputs = []
    for group_rows, group_cuts in coverage.batches(rows, cuts):
        observed = group_rows if donor is None else donor[group_rows]
        batch = arm_batch(packer, originals, observed, group_cuts, arm=arm)
        outputs.append(coverage.batch_output(model, batch, originals[group_rows, group_cuts], None))
    return coverage.join_outputs(outputs), time.perf_counter() - start


def train(prefix, prior, out, arm):
    receipt, panels, _, originals, identities, packer = load(prefix, prior, out)
    folder = out / arm
    folder.mkdir(exist_ok=False)
    model = pilot.CausalGru()
    shared = pilot.USAGE.verified(out / "initial.pt", receipt["initial_sha256"])
    model.load_state_dict(torch.load(shared, map_location="cpu", weights_only=True))
    optimizer = torch.optim.Adam(model.parameters(), lr=pilot.LEARNING_RATE)
    if optimizer.state:
        raise ValueError("Expected a newly constructed Adam without prior updates")
    builder = partial(arm_batch, arm=arm)
    fit_rows, fit_cuts = panels["fit"]
    arm_report = {"arm": arm, "init_sha256": digest(shared), "optimizer_initial_steps": 0,
                  "fit_rows_cuts_labels_sha256_le_uint32": receipt["fit_rows_cuts_labels_sha256_le_uint32"],
                  "update_count": CHECKPOINTS[-1], "checkpoints": []}
    pilot.PILOT.event("paper.arm_started", "Cold-started matched CPU arm", arm=arm,
                      initial_sha256=arm_report["init_sha256"], targets=len(fit_rows))
    for step in CHECKPOINTS:
        start, stop = (step - 250) * pilot.BATCH_SIZE, step * pilot.BATCH_SIZE
        model.train()
        updates = list(coverage.batches(fit_rows[start:stop], fit_cuts[start:stop]))
        trace = pilot.fit(model, packer, originals["fit"], updates, optimizer=optimizer, previous_updates=step - 250,
                          batch_builder=builder)
        if trace["updates"] != 250:
            raise ValueError("The expected shared optimizer update budget changed")
        save(folder / f"fit-{step}.json", trace)
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "updates": step},
                   folder / f"checkpoint-{step}.pt")
        model.eval()
        report, archive = {}, {}
        counts = np.bincount(originals["fit"][fit_rows[:stop], fit_cuts[:stop]], minlength=256)
        for name, role in (("dev", "select"), ("unseen", "fit")):
            rows, cuts = panels[name]
            buf, elapsed = predict(model, packer, arm, originals[role], rows, cuts)
            losses, metrics = coverage.stats(buf, rows)
            uniform = np.full(len(rows), np.log(256))
            marginal = -np.log((counts[buf["labels"]] + 1) / (counts.sum() + 256))
            report[name] = {**metrics, "seconds": elapsed,
                            "vs_uniform": coverage.checked_delta(losses, uniform, rows, identities[role]),
                            "vs_marginal": coverage.checked_delta(losses, marginal, rows, identities[role]),
                            "fitting_marginal_nll": float(marginal.mean())}
            archive.update({f"{name}_{key}": value for key, value in buf.items()})
        np.savez_compressed(folder / f"scores-{step}.npz", **archive)
        save(folder / f"scores-{step}.json", {"updates": step, **report})
        arm_report["checkpoints"].append({"updates": step, **report})
        pilot.PILOT.event("paper.arm_scored", "Scored the frozen original-byte panels", arm=arm, updates=step,
                          dev_nll=report["dev"]["nll"], unseen_nll=report["unseen"]["nll"],
                          dev_positions=report["dev"]["padded_positions"])
    save(folder / "result.json", {**arm_report, "resource": resource()})


def supplemental(prefix, prior, out, arm, panels_to_score):
    _, panels, donor_rows, originals, identities, packer = load(prefix, prior, out)
    folder = out / arm
    state = torch.load(folder / "checkpoint-1000.pt", map_location="cpu", weights_only=True)
    if state["updates"] != CHECKPOINTS[-1]:
        raise ValueError("Supplemental scoring requires the frozen final checkpoint")
    model = pilot.CausalGru()
    model.load_state_dict(state["model"])
    model.eval()
    for name in panels_to_score:
        if (folder / f"{name}.npz").exists():
            raise ValueError("There are already scores for the fixed panel")
        role = "fit" if name in ("dense", "dense_half") else "select"
        panel = {"donor": "extra", "dense_half": "dense"}.get(name, name)
        rows, cuts = panels[panel]
        if name == "dense_half":
            rows, cuts = rows[::2], cuts[::2]
        donor = donor_rows if name == "donor" else None
        start = time.perf_counter()
        buf, seconds = predict(model, packer, arm, originals[role], rows, cuts, donor)
        _, metrics = coverage.stats(buf, rows)
        np.savez_compressed(folder / f"{name}.npz", **buf)
        save(folder / f"{name}.json", {**metrics, "seconds": seconds, "resource": resource()})
        pilot.PILOT.event("paper.supplemental_scored", "Completed frozen zero-update evaluation",
                          arm=arm, panel=name, targets=len(rows), seconds=time.perf_counter() - start)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "fit", "supplemental"))
    parser.add_argument("--prefix-run", type=Path, required=True)
    parser.add_argument("--prior", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--arm", choices=ARMS)
    parser.add_argument("--panels", nargs="+", choices=("extra", "dense", "dense_half", "donor"), default=("extra", "dense"))
    args = parser.parse_args()
    p = psutil.Process()
    p.nice(psutil.IDLE_PRIORITY_CLASS if paired.os.name == "nt" else 19)
    p.cpu_affinity(p.cpu_affinity()[:1])
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if psutil.virtual_memory().available < pilot.PILOT.MIN_FREE:
        raise RuntimeError("Insufficient CPU memory")
    threading.Thread(target=pilot.PILOT.memory_watch, args=(p,), daemon=True).start()
    if args.stage == "freeze":
        args.out.mkdir(parents=True, exist_ok=False)
        freeze(args.prefix_run, args.prior, args.out)
    else:
        if args.arm is None:
            parser.error("fit and supplemental require --arm")
        if args.stage == "fit":
            train(args.prefix_run, args.prior, args.out, args.arm)
        else:
            supplemental(args.prefix_run, args.prior, args.out, args.arm, args.panels)
