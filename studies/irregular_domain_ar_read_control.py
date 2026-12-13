"""Matched early replay and per-arm reads under the same finite dependency cap."""

import argparse
from hashlib import sha256
from pathlib import Path
import time

import numpy as np
import torch

import irregular_domain_ar as ar
import irregular_domain_ar_data as data
from irregular_domain_reads import AddressedPacket
import irregular_domain_study as study


SHORT = 1200


def short_label(policy, arm, seed):
    return f"{policy}-{arm}" if seed == ar.SEEDS[0] else f"{policy}-{arm}-{seed}"


def own_reads(panel, arm, vocab):
    tally = dict(taps=0, cases_with_taps=0, original_values=0, source_atoms=0, max_union=0)
    for index, row in enumerate(panel.rows):
        first, end = panel.offsets[index:index + 2]
        part = panel.atoms[first:end - data.ADAPTER].tolist()
        reader = AddressedPacket(part, arm, vocab)
        probes = row["coordinates"]
        potential = [data.count_before_read(reader.dependencies, point) if point in reader.dependencies else 0
                     for point in probes]
        if potential != row["reads"][arm]["potential"]:
            raise ValueError("native read intervention has different public closure sizes")
        retained = [point for point, count in zip(probes, potential, strict=True) if 0 < count <= data.CAP]
        values, original_count, atom_count = reader.lookup(retained)
        if original_count > data.CAP * len(retained):
            raise ValueError("native read has exceeded its original-value budget")
        panel.atoms[end - 3:end] = [values.get(point, 0) for point in probes]
        panel.kinds[end - 3:end] = [data.TAP if point in values else data.MISSING for point in probes]
        tally["taps"] += len(retained)
        tally["cases_with_taps"] += bool(retained)
        tally["original_values"] += original_count
        tally["source_atoms"] += atom_count
        tally["max_union"] = max(tally["max_union"], original_count)
    return tally


def train_short(run, arm, policy, seed):
    started, started_cpu = study.utc(), time.process_time()
    ar.anchor_gate(run)
    ar.trained(run)
    role_panels = {role: ar.Panel(run, role, arm) for role in data.ROLES}
    fit, calibration, development = (role_panels[role] for role in data.ROLES)
    reads = {}
    if policy == "own":
        source = Path(study.read(run / "protocol.json")["source"])
        vocab = data.dictionaries(source)[arm]
        for role, panel in role_panels.items():
            reads[role] = own_reads(panel, arm, vocab)
    torch.manual_seed(seed)
    model = ar.Readout()
    initialization = ar.model_hash(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=ar.LR)
    order = ar.training_order(len(fit.rows), seed)[:SHORT]
    paid = active = 0
    for indices in order:
        atoms, kinds, labels = fit.batch(indices)
        logits, center = model(atoms, kinds)
        nll, _ = ar.exact_integer_nll(logits, center, labels)
        loss = nll.mean()
        if not torch.isfinite(loss):
            raise ValueError("nonfinite NLL in the paired read control")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        paid += atoms.numel()
        active += int((kinds != data.PAD).sum())
    early_calibration, _ = ar.evaluate(model, calibration)
    main = study.read(run / f"train-{arm}-{seed}.json")
    if initialization != main["initial_weight_sha256"] or paid != main["calibration"][str(SHORT)]["cumulative_fit_positions"]:
        raise ValueError("early replay changed the common initialization or actual position budget")
    if policy == "common":
        np.testing.assert_allclose(early_calibration["mean_NLL"], main["calibration"][str(SHORT)]["mean_NLL"],
                                   atol=1e-8, rtol=0)
    stats, scores = ar.evaluate(model, development, full=True)
    label = short_label(policy, arm, seed)
    path = run / f"short-scores-{label}.npz"
    if path.exists():
        raise FileExistsError(path)
    np.savez_compressed(path, **scores)
    output = dict(arm=arm, read_policy=policy, seed=seed, updates=SHORT, fit_original_targets=order.size,
                  training_order_sha256=sha256(order.tobytes()).hexdigest(), actual_fit_positions=paid,
                  active_fit_positions=active, reads=reads, initialization=initialization,
                  calibration=early_calibration, development=stats, scores_sha256=study.digest(path),
                  start_utc=started, end_utc=study.utc(), cpu_seconds=time.process_time()-started_cpu)
    study.save(run / f"short-{label}.json", output)
    print(arm, policy, seed, stats["mean_NLL"], stats["outside_targets"], stats["actual_positions"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=data.RUN)
    parser.add_argument("--arm", choices=data.ARMS, required=True)
    parser.add_argument("--policy", choices=("common", "own"), required=True)
    parser.add_argument("--seed", choices=ar.SEEDS, default=ar.SEEDS[0], type=int)
    args = parser.parse_args()
    data.pin()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    train_short(args.run, args.arm, args.policy, args.seed)
