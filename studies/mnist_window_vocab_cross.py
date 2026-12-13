"""Separate changing the observed coding from changing the fitted weights."""

import argparse
from pathlib import Path
import time

import numpy as np
import torch

import mnist_window_vocab_attribution as study


SWAP_STEPS = (2000, 4000, 8000)


def replay_pair(run, target, weights, seed, step, target_data, modes):
    fname = run/f"cross-{target}-with-{weights}-{seed}-{step}.npz"
    model = study.model_for(run, target, seed).eval()
    checkpoint = study.folder(run, seed, weights)/f"step-{step}.pt"
    start = time.monotonic()
    model.load_state_dict(torch.load(checkpoint, weights_only=True))
    values = study.base.checked_predictions(target_data, model, modes)
    np.savez_compressed(fname, **values)
    study.history.event("mnist_vocab.cross", data=target, weights=weights, seed=seed, step=step,
                        targets=len(values["full"]), seconds=time.monotonic()-start)
    return values


def decompose(aa, ab, ba, bb, rows, flags, classes, mode):
    ref, old_input_new_weights, new_input_old_weights, proposed = (
        packet[mode].astype(np.float64) for packet in (aa,ab,ba,bb))
    total = proposed-ref
    lexical = ((new_input_old_weights-ref)+(proposed-old_input_new_weights))*.5
    trained = ((old_input_new_weights-ref)+(proposed-new_input_old_weights))*.5
    interaction = (proposed-old_input_new_weights)-(new_input_old_weights-ref)
    np.testing.assert_allclose(lexical+trained,total,atol=1e-12,rtol=0)
    zero = np.zeros_like(total)
    result = {key: study.compare_scores(values,zero,rows,flags,classes)
              for key, values in (("total", total),("input",lexical),("adaptation",trained),
                                  ("input_weight_interaction",interaction))}
    if mode == "full":
        result["new_input_on_old_weights"] = study.compare_scores(new_input_old_weights,ref,rows,flags,classes)
        result["new_weights_on_old_input"] = study.compare_scores(old_input_new_weights,ref,rows,flags,classes)
    return result


def swap(run):
    gate = study.history.read_json(run/"gate.json")
    sequence = ["raw", "cifar", *gate["admitted"]]
    pairs = [(a,b) for a,b in (("raw","left"),("left","cifar"),("cifar","mnist")) if a in sequence and b in sequence]
    data = {arm: study.stat_group(run,"dev",arm) for arm in sequence}
    common = data["raw"]
    for packet in data.values():
        for name in ("rows","pixels","cuts","labels"):
            np.testing.assert_array_equal(packet[name],common[name])
    rows = common["rows"]
    flags = study.select_scopes(study.base.locked(study.PRIOR,f"dev-flags-{study.TILE}.npz"),len(rows))
    classes = np.zeros(int(rows.max())+1,dtype=np.int64)
    result = {}
    for a,b in pairs:
        comparison = f"{b}-{a}"
        result[comparison] = {}
        for step in SWAP_STEPS:
            modes = study.base.MODES if step in study.CAUSAL else ("full",)
            result[comparison][step] = {}
            for seed in study.SEEDS:
                aa,bb = (study.score(run,arm,seed,step) for arm in (a,b))
                ab = replay_pair(run,a,b,seed,step,data[a],modes)
                ba = replay_pair(run,b,a,seed,step,data[b],modes)
                for mode in modes:
                    np.testing.assert_array_equal(aa[f"shape_{mode}"],ab[f"shape_{mode}"])
                    np.testing.assert_array_equal(bb[f"shape_{mode}"],ba[f"shape_{mode}"])
                if "near96" in modes:
                    np.testing.assert_array_equal(aa["near96"],ba["near96"])
                    np.testing.assert_array_equal(bb["near96"],ab["near96"])
                result[comparison][step][seed] = {
                    mode: decompose(aa,ab,ba,bb,rows,flags,classes,mode) for mode in modes}
        study.history.save_json(run/f"cross-report-{comparison}.json",result[comparison])
    study.history.save_json(run/"cross-report.json",{"paired_targets":len(rows),"comparisons":result})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,default=study.RUN)
    args = parser.parse_args()
    study.history.configure_cpu()
    swap(args.run)


if __name__ == "__main__":
    main()
