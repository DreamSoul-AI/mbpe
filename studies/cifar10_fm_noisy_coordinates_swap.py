"""Change only the position input of frozen models on the existing late-noise panel."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import psutil
import torch

from cifar10_fm_noisy_coordinates import ARMS, DRAW_SEED, contract, dev_batches, inputs, load_model, prior
from cifar10_fm_noisy_coordinates_eval import delta, mean_ratio
from cifar10_fm_length_template import save


@torch.inference_mode()
def replay(out):
    plan = contract(out)
    _, _, widths, streams, _ = inputs()
    models = {arm: load_model(out, plan, widths, arm) for arm in ARMS}
    values = {trained: {given: [] for given in ARMS} for trained in ARMS}
    for phase, start, t, (state, target, lengths) in dev_batches(streams["dev","bpe"]):
        if phase != len(prior.PHASES)-1:
            continue
        active = target != -100
        for trained, model in models.items():
            model.arm = trained
            start_log = model(state, t, active).double().log_softmax(dim=1)
            for given in ARMS:
                model.arm = given
                changed = model(state, t, active).double().log_softmax(dim=1)
                for j,n in enumerate(lengths):
                    y = target[j, :n]
                    multi = model.widths[y] > 1
                    nll = -changed[j, :, :n].gather(0, y[None, :])[0]
                    kl = (start_log[j, :, :n].exp()*(start_log[j, :, :n]-changed[j, :, :n])).sum(0)
                    values[trained][given].append({"image": start+j, "multi_sum": float(nll[multi].sum()),
                                                   "multi": int(multi.sum()), "kl_sum": float(kl.sum()), "tokens": n})
    rng = np.random.default_rng(DRAW_SEED)
    picks = rng.integers(0, len(plan["dev"]), (1999, len(plan["dev"])))
    scores = {}
    for trained, by_input in values.items():
        original = np.asarray([[r["multi_sum"],r["multi"]] for r in by_input[trained]])
        scores[trained] = {}
        for given, rows in by_input.items():
            assert [r["image"] for r in rows] == list(range(len(plan["dev"])))
            pair = np.asarray([[r["multi_sum"],r["multi"]] for r in rows])
            assert np.array_equal(original[:, 1], pair[:, 1])
            assert all(r["kl_sum"] >= -1e-10 for r in rows)
            scores[trained][given] = {
                "late_multi": float(mean_ratio(pair)), "versus_original": delta(pair, original, picks),
                "kl_per_token": sum(r["kl_sum"] for r in rows)/sum(r["tokens"] for r in rows),
            }
    save(out/"swap.json", {"scores": scores, "rows": values, "formal_reference_read": False})
    print(scores, flush=True)


if __name__ == "__main__":
    ap = ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    torch.set_num_threads(1)
    replay(args.out)
