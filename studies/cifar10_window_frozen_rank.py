"""Frozen next-byte scoring and image-wise cross-fitting on the signed selection board."""

import argparse
from pathlib import Path

import numpy as np
import psutil
import torch
from scipy.stats import spearmanr

import cifar10_window_dense_support as dense

prior, coverage, rules, codecs, history = dense.prior, dense.coverage, dense.rules, dense.codecs, dense.history
study, window = coverage.study, coverage.window
RUN = Path("tmp/2026-12-01-cifar10-logits")
BATCH = history.BATCH


def inputs():
    _, dev, selected, evidence = prior.source_roles()
    base, geometry = codecs.fixed_codec("diff"), codecs.geometry()
    panel, seen, _ = prior.selection_panel(dev, selected, base, geometry)
    classes = np.asarray([dev[k]["label"] for k in selected])
    candidates, _ = dense.admitted(dense.RUN)
    assert len(candidates) == 128
    manifest = history.read_json(dense.RUN/"selection-dispatch.json")
    path = dense.RUN/"selection-dispatch.npz"
    assert history.digest_file(path) == manifest["witness_sha256"]
    entries = [{**candidate, "id": coverage.FIRST_ID+i} for i,candidate in enumerate(candidates)]
    return panel, seen, classes, dev, selected, entries, base, geometry, history.read_pack(path), evidence


def freeze(run):
    panel, _, classes, dev, selected, _, _, _, _, evidence = inputs()
    folds = np.empty(len(selected), dtype=np.int8)
    for label in range(10):
        group = sorted(np.flatnonzero(classes == label), key=lambda i:dev[selected[i]]["sha256"])
        folds[group] = np.arange(len(group))%5
    np.testing.assert_array_equal(np.bincount(folds), np.full(5,80))
    path = run/"folds.npz"
    dense.save_npz(path, folds=folds, classes=classes, rows=panel["rows"], cuts=panel["cuts"], labels=panel["labels"])
    prior.write_result(run/"protocol.json", dict(folds=history.digest_file(path), evidence=evidence,
                       dense_pool=history.digest_file(dense.RUN/"dense-support.json"),
                       dispatch=history.digest_file(dense.RUN/"selection-dispatch.npz"),
                       rules=32, candidate_count=128, adaptation_updates=0))


def locked(run, panel):
    p = history.read_json(run/"protocol.json")
    assert history.digest_file(run/"folds.npz") == p["folds"]
    assert history.digest_file(dense.RUN/"dense-support.json") == p["dense_pool"]
    assert history.digest_file(dense.RUN/"selection-dispatch.npz") == p["dispatch"]
    data = history.read_pack(run/"folds.npz")
    for name in ("rows","cuts","labels"):
        np.testing.assert_array_equal(data[name], panel[name])
    return data


def model_for(entries, base, geometry, seed):
    model = window.routing.TokenReadout("diff", coverage.vocabulary(base, entries), geometry).eval()
    model.load_state_dict(study.weights(seed))
    return model


@torch.no_grad()
def preflight(model, panel, recut, start):
    ids, _, cuts, labels = window.tensor_batch(recut,start)
    initial, _, _, _ = window.tensor_batch(panel,start)
    torch.testing.assert_close(model.tap_values(ids,cuts), model.tap_values(initial,cuts), atol=0, rtol=0)
    logits = model(ids,cuts)
    assert logits.shape == (BATCH,256)
    torch.testing.assert_close(logits.logsumexp(1), torch.zeros(BATCH), atol=1e-5,rtol=0)
    recorded = -logits.gather(1,labels[:,None]).squeeze(1).numpy()
    return recorded


def score_candidates(run, seed):
    panel, seen, _, _, _, entries, base, geometry, witness, _ = inputs()
    locked(run,panel)
    model = model_for(entries,base,geometry,seed)
    reference,_ = study.odds(panel,model)
    n = len(reference)
    outputs = np.tile(reference,(len(entries),1))
    stats = []
    for i, entry in enumerate(entries):
        starts = witness[f"batch_starts_{i}"]
        changed = witness[f"changed_{i}"]
        absent = np.setdiff1d(np.arange(0,n,BATCH), starts)[:1]
        take = (np.sort(np.concatenate((starts,absent)))[:,None]+np.arange(BATCH)).ravel()
        old = rules.take(panel,take)
        actual = coverage.encode(seen[take],old["rows"],old["cuts"],old["labels"],
                                 coverage.vocabulary(base,[entry]),geometry)
        expected = rules.actual_append(old,tuple(entry["pair"]))
        expected["ids"][expected["ids"] == rules.NEW_ID] = entry["id"]
        np.testing.assert_array_equal(actual["ids"],expected["ids"])
        np.testing.assert_array_equal(actual["lengths"],expected["lengths"])
        different = coverage.different(old,actual)
        np.testing.assert_array_equal(take[different],changed)
        if i in (0,len(entries)//2,len(entries)-1):
            starts_checked = [0, int(np.flatnonzero(different)[0]//BATCH*BATCH)]
            probes = [preflight(model,old,actual,start) for start in starts_checked]
        result,shape = study.odds(actual,model)
        if i in (0,len(entries)//2,len(entries)-1):
            for start, probe in zip(starts_checked, probes, strict=True):
                np.testing.assert_array_equal(probe,result[start:start+BATCH])
        error = np.abs(result[~different]-reference[take[~different]]).max(initial=0)
        if error>1e-5:
            raise ValueError(f"Unchanged input moved NLL: {seed}/{i}/{error}")
        outputs[i,take] = result
        stats.append(dict(candidate=i, batches=len(shape), padded=int(shape.prod(1).sum()),
                          unchanged_error=float(error), changed=int(different.sum())))
        if i%16==15:
            print(seed,i+1,flush=True)
    dense.save_npz(run/f"candidate-{seed}.npz", nll=outputs, parent=reference)
    prior.write_result(run/f"candidate-{seed}.json",stats)


def paired_report(left,right,rows,classes,mask):
    return {str(seed):window.subset_delta(a,b,rows,mask,classes)
            for seed,a,b in zip((*history.SEEDS,"pooled"),
                               (*left,left.mean(0)),(*right,right.mean(0)),strict=True)}


def compare(run):
    panel, seen, classes, _, _, entries, base, geometry, witness, _ = inputs()
    data = locked(run,panel)
    rows = panel["rows"]
    _, dev, selected, _ = prior.source_roles()
    images = np.load(codecs.SOURCE/"dev-bytes.npy",mmap_mode="r",allow_pickle=False)[selected]
    _, edge = rules.edge_flags(images,rows,panel["cuts"])
    results = [history.read_pack(run/f"candidate-{seed}.npz") for seed in history.SEEDS]
    deltas = np.mean([x["nll"].astype(np.float64)-x["parent"] for x in results],axis=0)
    for i in range(len(entries)):
        changed = witness[f"changed_{i}"]
        unchanged = np.ones(len(rows),dtype=bool)
        unchanged[changed] = False
        deltas[i,unchanged] = 0
    image_deltas = np.stack([deltas[:,rows==i].mean(1) for i in range(len(classes))],axis=1)
    folds = data["folds"]
    order = lambda mask: np.lexsort((np.arange(len(entries)),image_deltas[:,mask].mean(1)))[:32]
    choices = {"frequency":list(range(32)), "loss":sorted(order(np.ones(len(classes),bool)).tolist())}
    for f in range(5):
        choices[f"fold{f}"] = sorted(order(folds!=f).tolist())
    prior.write_result(run/"choices.json",choices)
    scores, positions, packets = {}, {}, {}
    for arm, picked in choices.items():
        group = [entries[i] for i in picked]
        codec = coverage.vocabulary(base,group)
        codec.tokenizer.save(str(run/f"{arm}.json"))
        mask = np.ones(len(rows),bool) if not arm.startswith("fold") else folds[rows]==int(arm[-1])
        sample = np.flatnonzero(mask)
        assert np.equal(mask.reshape(-1,BATCH),mask.reshape(-1,BATCH)[:,:1]).all()
        actual = coverage.encode(seen[sample],rows[sample],panel["cuts"][sample],panel["labels"][sample],codec,geometry)
        coverage.verify_future(images, actual, codec, geometry)
        packets[arm] = actual
        out = []
        for seed in history.SEEDS:
            model = model_for(group,base,geometry,seed)
            out.append(study.odds(actual,model)[0])
        scores[arm] = np.stack(out).astype(np.float64)
        positions[arm] = np.repeat(actual["lengths"].reshape(-1,BATCH).max(1),BATCH)
        if arm != "frequency":
            ref = packets["frequency"]
            unchanged = ~coverage.different(rules.take(ref,sample),actual)
            if np.abs(scores[arm][:,unchanged]-scores["frequency"][:,sample[unchanged]]).max(initial=0)>1e-5:
                raise ValueError("Same code changed likelihood in group comparison")
        dense.save_npz(run/f"group-{arm}.npz", sample=sample,nll=scores[arm],lengths=actual["lengths"],
                       ids=actual["ids"],padded=positions[arm],edge=edge[sample],rows=rows[sample],
                       cuts=actual["cuts"],labels=actual["labels"])
        print(arm,int(positions[arm].sum()),flush=True)
    cv = np.empty_like(scores["frequency"])
    cv_pad = np.empty_like(positions["frequency"])
    actual_changed = coverage.different(packets["frequency"],packets["loss"])
    cv_changed = np.zeros(len(rows),bool)
    stability = {}
    for f in range(5):
        arm = f"fold{f}"
        take = np.flatnonzero(folds[rows]==f)
        cv[:,take], cv_pad[take] = scores[arm],positions[arm]
        cv_changed[take] = coverage.different(rules.take(packets["frequency"],take),packets[arm])
        corr = spearmanr(image_deltas[:,folds!=f].mean(1),image_deltas[:,folds==f].mean(1)).statistic
        stability[arm] = dict(overlap_frequency=len(set(choices[arm])&set(choices["frequency"])),
                              overlap_full_loss=len(set(choices[arm])&set(choices["loss"])),spearman=float(corr),
                              delta=(cv[:,take]-scores["frequency"][:,take]).mean(1).tolist())
    report = {}
    for name,a,pad,changed in (("full",scores["loss"],positions["loss"],actual_changed),("crossfit",cv,cv_pad,cv_changed)):
        report[name] = dict(positions=int(pad.sum()),frequency_positions=int(positions["frequency"].sum()),
            changed_targets=int(changed.sum()),changed_images=int(np.unique(rows[changed]).size),
            nll=a.mean(1).tolist(),frequency_nll=scores["frequency"].mean(1).tolist(),
            comparisons={key:paired_report(a,scores["frequency"],rows,classes,mask) for key,mask in
                         (("all",np.ones(len(rows),bool)),("edge",edge),("changed",changed)) if mask.any()})
    prior.write_result(run/"report.json",dict(results=report,stability=stability,edge_targets=int(edge.sum())))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("freeze","score","compare"))
    parser.add_argument("--seed",type=int,choices=history.SEEDS)
    parser.add_argument("--cpu",type=int,required=True)
    parser.add_argument("--run",type=Path,default=RUN)
    args=parser.parse_args()
    psutil.Process().cpu_affinity([args.cpu])
    history.configure_cpu()
    if args.stage=="score":
        score_candidates(args.run,args.seed)
    else:
        {"freeze":freeze,"compare":compare}[args.stage](args.run)
