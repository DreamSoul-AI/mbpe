"""Recreate the archived 1,200-update own-read heads before CPU timing."""

import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch

import irregular_domain_ar as ar
import irregular_domain_ar_data as data
import irregular_domain_ar_read_control as control
import irregular_domain_codec as codec
import irregular_domain_study as study


RUN = Path("tmp/2026-11-30-irregular-cost")
ARMS = ("raw", codec.BOUNDED_LAYOUT)


def rebuild(run, source, arm, seed):
    began = study.utc()
    ar.anchor_gate(source)
    label = control.short_label("own", arm, seed)
    historical = study.read(source / f"short-{label}.json")
    original = study.checked(source / f"short-scores-{label}.npz", historical["scores_sha256"])
    if historical["seed"] != seed or historical["updates"] != control.SHORT or historical["read_policy"] != "own":
        raise ValueError("the timed model must replay the recorded own-read experiment")
    fit, dev = (ar.Panel(source, role, arm) for role in ("fit", "development"))
    vocabulary = data.dictionaries(Path(study.read(source / "protocol.json")["source"]))[arm]
    reads = {role: control.own_reads(panel, arm, vocabulary) for role, panel in (("fit", fit), ("development", dev))}
    if any(bill != historical["reads"][role] for role, bill in reads.items()):
        raise ValueError("the timing replay has different bounded reads")
    torch.manual_seed(seed)
    model = ar.Readout()
    optimizer = torch.optim.AdamW(model.parameters(), lr=ar.LR)
    order = ar.training_order(len(fit.rows), seed)[:control.SHORT]
    if (ar.model_hash(model) != historical["initialization"]
            or sha256(order.tobytes()).hexdigest() != historical["training_order_sha256"]):
        raise ValueError("the initial weights or actual short training schedule changed")
    paid = active = 0
    for indices in order:
        atoms, kinds, labels = fit.batch(indices)
        logits, center = model(atoms, kinds)
        nll, _ = ar.exact_integer_nll(logits, center, labels)
        loss = nll.mean()
        if not torch.isfinite(loss):
            raise ValueError("nonfinite short-rebuild NLL")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        paid += atoms.numel()
        active += int((kinds != data.PAD).sum())
    if (paid, active) != (historical["actual_fit_positions"], historical["active_fit_positions"]):
        raise ValueError("the original short fitted position budget changed")
    _, score = ar.evaluate(model, dev, full=True)
    with np.load(original, allow_pickle=False) as expected:
        delta = float(np.max(np.abs(score["logits"] - expected["logits"])))
        for key, value in score.items():
            np.testing.assert_array_equal(value, expected[key], err_msg=key)
    archive = run / f"weights-{arm}-{seed}.pt"
    if archive.exists():
        raise FileExistsError(archive)
    torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict()}, archive)
    receipt = dict(arm=arm, seed=seed, rebuild_steps=control.SHORT, archived_records=len(score["order"]),
                   original_scores_sha256=study.digest(original), checkpoint_sha256=study.digest(archive),
                   model_sha256=ar.model_hash(model), maximum_logit_delta=delta, actual_fit_positions=paid,
                   active_fit_positions=active, reads=reads, start_utc=began, end_utc=study.utc())
    study.save(run / f"rebuild-{arm}-{seed}.json", receipt)
    print(arm, seed, "exact archived raw logits", delta, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=RUN)
    parser.add_argument("--source", type=Path, default=data.RUN)
    args = parser.parse_args()
    data.pin()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    args.run.mkdir(parents=True, exist_ok=True)
    for seed in ar.SEEDS:
        for arm in ARMS:
            rebuild(args.run, args.source, arm, seed)
