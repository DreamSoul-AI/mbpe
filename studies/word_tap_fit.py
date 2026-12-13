"""Fit the two word-local byte readers under the frozen direct-BPE schedule."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

import generic_window_data as generic
import raw_bpe_factor_data as direct
import span_hint_fit as prior
import word_tap_head as model
import word_tap_inputs as inputs


DATA, ARMS = inputs.DATA, inputs.ARMS


def folder(run, name, seed, arm):
    return run / f"{name}-{seed}-{arm}"


def fit(run):
    registry, original, _, manifests = inputs.frozen(run)
    for name, seed, _ in model.base.ORDER:
        ctx = direct.context(direct.RUN, name, original)
        role = f"train-{seed}"
        key = f"{name}-{role}"
        contract = registry["boards"][key]
        assert contract["packet_sha256"] == original["boards"][key]["sha256"]
        # Training may read only the real token packet, never an audit's decoded-value array.
        packet = direct.case(direct.RUN, name, role, original)
        assert generic.positions(packet["ids"]) == contract["positions"]
        src = prior.initial(direct.RUN, manifests[direct.RUN], name, seed)
        initial_sha = DATA.digest(src)
        assert registry["head_qualification"][name][str(seed)]["initial_sha256"] == initial_sha
        state = torch.load(src, weights_only=True)
        steps = len(packet["rows"]) // direct.BATCH
        assert steps == model.base.TOTAL_STEPS[name]
        for arm in (ARMS if seed == DATA.SEEDS[0] else ARMS[::-1]):
            destination = folder(run, name, seed, arm)
            destination.mkdir()
            head = model.make(ctx, arm, seed)
            head.load_state_dict(state)
            optimizer = torch.optim.AdamW(head.parameters(), lr=0.001)
            assert not optimizer.state
            losses, paid = [], []
            start_utc, start = DATA.files.utc(), perf_counter()
            for s in range(steps):
                ids, cut, target, cost = model.base.batch(packet["ids"], packet["cuts"], packet["labels"], s * direct.BATCH)
                optimizer.zero_grad(set_to_none=True)
                loss = F.cross_entropy(head(ids, cut), target)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Nonfinite NLL in {destination} at step {s + 1}")
                loss.backward()
                optimizer.step()
                losses.append(loss.item())
                paid.append(cost)
                if s + 1 == steps // 2:
                    torch.save(head.state_dict(), destination / "half.pt")
            duration = perf_counter() - start
            optimizer_steps = sorted({int(item["step"].item()) for item in optimizer.state.values()})
            assert optimizer_steps == [steps] and sum(paid) == contract["positions"]["paid"]
            torch.save(head.state_dict(), destination / "model.pt")
            DATA.write_arrays(destination / "trace.npz", loss=np.asarray(losses), paid=np.asarray(paid, dtype=np.int32))
            DATA.files.save(destination / "fit.json", dict(initial_sha256=initial_sha, steps=steps, adamw_steps=optimizer_steps,
                            targets=len(packet["rows"]), paid=sum(paid), parameters=sum(p.numel() for p in head.parameters()),
                            packet_sha256=contract["packet_sha256"], seconds=duration, start_utc=start_utc, at_utc=DATA.files.utc(),
                            **{f"{path.stem}_sha256": DATA.digest(path) for path in (destination / "half.pt", destination / "model.pt",
                                                                                  destination / "trace.npz")}))
            print(name, seed, arm, steps, sum(paid), round(duration, 3), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=inputs.RUN)
    args = parser.parse_args()
    generic.prior.HISTORY.configure_cpu()
    torch.use_deterministic_algorithms(True)
    fit(args.run)
