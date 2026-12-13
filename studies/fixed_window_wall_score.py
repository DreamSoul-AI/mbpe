"""Score time and common-update checkpoints on the same original-byte targets."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import nll_loss

import fixed_window_wall_data as data
import fixed_window_wall_train as train


SCOPES = ("all", "cross", "strong")


def scoring_data(run, name):
    protocol = train.load_plan(run)
    assets = protocol["roles"][name]["assets"]
    image = np.load(data.check_path(run/name/"dev-images.npy", assets["dev-images.npy"]), allow_pickle=False)
    meta_path = data.check_path(run/name/"dev.npz", assets["dev.npz"])
    meta = data.fields(meta_path, (*data.KEYS,"cross","strong"))
    data.check_metadata(meta, image, protocol["roles"][name]["dev_targets"], unique=True)
    return image, meta_path, meta


@torch.no_grad()
def score_encoded(model, encoded, n):
    scores = np.empty(n, dtype=np.float32)
    widths = []
    position = 0
    for block, taps in encoded:
        for offset in range(0,len(block["rows"]),data.BATCH):
            ids, _, cuts, labels = train.tensor_input(model,block,taps,offset)
            result = nll_loss(model(ids,cuts),labels,reduction="none")
            scores[position:position+data.BATCH] = result.numpy()
            widths.append(ids.shape[1])
            position += data.BATCH
        if taps is not None:
            model.block_taps = None
    if position != n or not np.isfinite(scores).all():
        raise ValueError("Scoring did not emit a finite NLL for every original target")
    return scores, np.asarray(widths, dtype=np.int64)


@torch.no_grad()
def score_arm(run, name, seed, arm, image, meta_path, meta):
    start = data.files.utc()
    path = train.case_path(run, name, seed, arm)
    replay_path = path/"replay.json"
    replay = data.files.read(replay_path)
    stop = data.files.read(run/"stops.json")[path.name]
    _, original = train.trace_at(path)
    if not replay["optimizer_and_model_exact"] or replay["steps"] != len(original["steps"]):
        raise ValueError("Cannot score an unmatched reconstruction")
    steps = stop["score_steps"]
    if set(replay["checkpoints"]) != set(map(str, steps)):
        raise ValueError("Scoring would change the mechanical wall-clock stops")
    score_path, receipt_path = path/"dev-scores.npz", path/"score.json"
    metadata_sha, replay_sha = data.digest(meta_path), data.digest(replay_path)
    if receipt_path.exists():
        previous = data.files.read(receipt_path)
        if (previous["steps"],previous["metadata_sha256"],previous["replay_sha256"]) != (steps,metadata_sha,replay_sha):
            raise ValueError("Existing scores refer to a different frozen input")
        data.check_path(score_path, previous["score_sha256"])
        print(path.name, "reused verified scores", flush=True)
        return
    model, kernel, _, _ = train.model_and_kernel(run, name, seed, arm, initial=False, training=False)
    n = len(meta["rows"])
    encoded = [train.block_for(name,image,meta,kernel,start,min(data.CHUNK,n-start))[:2]
               for start in range(0,n,data.CHUNK)]
    scores = np.empty((len(steps), n), dtype=np.float32)
    observed_width = None
    for i, step in enumerate(steps):
        checkpoint = path/"replay"/f"step-{step:06}.pt"
        model.load_state_dict(torch.load(data.check_path(checkpoint, replay["checkpoints"][str(step)]), weights_only=True))
        scores[i], widths = score_encoded(model, encoded, n)
        if observed_width is None:
            observed_width = widths
        else:
            np.testing.assert_array_equal(observed_width, widths)
    active = np.concatenate([block["lengths"] for block, _ in encoded])
    data.write_arrays(score_path, steps=np.asarray(steps), nll=scores, width=observed_width, lengths=active,
                      **{key:meta[key] for key in data.KEYS})
    data.files.save(receipt_path, dict(start_utc=start, end_utc=data.files.utc(), steps=steps,
                    metadata_sha256=metadata_sha, score_sha256=data.digest(score_path),
                    replay_sha256=replay_sha, positions=int(observed_width.sum())*data.BATCH,
                    targets=n, active_positions=int(active.sum())))
    print(path.name, "scored",len(steps),"checkpoints,",n,"targets each",flush=True)


def stats(raw, native, rows, strata, seed):
    rng = np.random.default_rng(seed)
    unique, ordinal = np.unique(rows, return_inverse=True)
    n_images = len(unique)
    delta = native.astype(np.float64)-raw
    if not len(delta):
        raise ValueError("A requested scoring stratum is empty")
    totals = np.bincount(ordinal, weights=delta, minlength=n_images)
    counts = np.bincount(ordinal, minlength=n_images)
    classes = strata[unique]
    aggregate = np.zeros((5000,2),dtype=np.float64)
    for group in np.unique(classes):
        available = np.flatnonzero(classes == group)
        sampled = available[rng.integers(len(available),size=(len(aggregate),len(available)))]
        aggregate[:,0] += totals[sampled].sum(1)
        aggregate[:,1] += counts[sampled].sum(1)
    ci = np.quantile(aggregate[:,0]/aggregate[:,1],(.025,.975)).tolist()
    return dict(targets=len(delta), images=n_images, raw=float(raw.mean(dtype=np.float64)),
                native=float(native.mean(dtype=np.float64)), delta=float(delta.mean()), paired_image_ci95=ci)


def take_scores(path, meta):
    receipt = data.files.read(path/"score.json")
    file = data.check_path(path/"dev-scores.npz", receipt["score_sha256"])
    metrics = data.fields(file,("steps","nll","width","lengths",*data.KEYS))
    for key in data.KEYS:
        np.testing.assert_array_equal(metrics[key],meta[key])
    if (metrics["nll"].shape != (len(metrics["steps"]),len(meta["rows"]))
            or data.BATCH*int(metrics["width"].sum()) != receipt["positions"]
            or int(metrics["lengths"].sum()) != receipt["active_positions"]):
        raise ValueError("Scoring changed the reported denominator")
    return {int(step):row for step,row in zip(metrics["steps"],metrics["nll"],strict=True)}, receipt


def wall_account(info, trace, seconds, completed):
    limit = seconds*train.NS
    steps, blocks = trace["steps"], trace["blocks"]
    if int(np.searchsorted(steps[:,1],limit,side="right")) != completed:
        raise ValueError("A selected checkpoint falls beyond the original wall-clock stop")
    ended = steps[:completed]
    paid, active = map(int,ended[:,2:4].sum(axis=0))
    prepared = int(blocks[blocks[:,2] <= limit,3].sum())
    begun = int((blocks[:,0] < limit).sum())
    consumed = data.BATCH*completed
    if prepared < consumed:
        raise ValueError("A model update used an unencoded target")
    in_progress = steps[(steps[:,0] < limit)&(steps[:,1]>limit)]
    def within(begin, end):
        return int((np.minimum(end, limit)-np.minimum(begin, limit)).sum())

    wall_parts = dict(startup=min(info["ready_ns"],limit), gather=within(blocks[:,0],blocks[:,1]),
                      encode=within(blocks[:,1],blocks[:,2]), tensor_and_update=within(steps[:,0],steps[:,1]))
    unassigned = limit - sum(wall_parts.values())
    if unassigned < 0:
        raise ValueError("Measured stages overlap inside a time budget")
    wall_parts["loop_and_bookkeeping"] = unassigned
    return dict(updates=completed, prepared_targets=prepared, consumed_targets=consumed,
                unused_prepared_targets=prepared-consumed, begun_blocks=begun,
                prepared_blocks=int((blocks[:,2]<=limit).sum()), inflight_updates=len(in_progress),
                positions=paid, active_positions=active, padding_positions=paid-active,
                nominal_bf16_bytes=paid*384, finish_ns=int(ended[-1,1]) if completed else None,
                startup_ns=info["ready_ns"], first_update_ns=int(steps[0,1]), full_wall_ns=info["wall_ns"],
                full_cpu_ns=info["cpu_ns"], budget_phases_ns=wall_parts)


def compare_scopes(raw, native, meta, strata, key):
    out = {}
    for i,scope in enumerate(SCOPES):
        keep = np.ones(len(meta["rows"]),dtype=bool) if scope == "all" else meta[scope]
        out[scope] = stats(raw[keep],native[keep],meta["rows"][keep],strata,key+i)
    return out


def fit_epoch_means(timing, common_steps):
    result = {}
    for arm, (info, trace) in timing.items():
        width = info["epoch_targets"] // data.BATCH
        count = common_steps // width
        values = trace["loss"][:count*width]
        result[arm] = values.reshape(count,width).mean(axis=1,dtype=np.float64).tolist()
    return result


def report_dataset(run, name):
    _, _, meta = scoring_data(run,name)
    ids = data.files.read(run/name/"identities.json")["dev"]
    strata = np.array([row.get("label",0) for row in ids])
    stops = data.files.read(run/"stops.json")
    report, by_budget = {}, {step:[] for step in data.BUDGETS}
    for seed in data.SEEDS:
        arms, timing, snapshots, positions = {}, {}, {}, {}
        for arm in train.ARMS:
            d = train.case_path(run,name,seed,arm)
            snapshots[arm], evaluation = take_scores(d,meta)
            positions[arm] = {key:evaluation[key] for key in ("positions","active_positions","targets")}
            arms[arm] = stops[d.name]
            timing[arm] = train.trace_at(d)
        seed_report = {}
        for seconds in data.BUDGETS:
            key = str(seconds)
            part = {}
            common = {value["common_steps"][key] for value in arms.values()}
            if len(common)!=1:
                raise ValueError("The pair has different common update steps")
            common_step = common.pop()
            for method in ("time","common"):
                chosen = {arm:arms[arm]["time_steps"][key] if method=="time" else common_step for arm in train.ARMS}
                raw = snapshots["raw"][chosen["raw"]]
                native = snapshots["native"][chosen["native"]]
                part[method] = dict(rates=chosen, scopes=compare_scopes(raw,native,meta,strata,seed+seconds*16))
            part["wall"] = {arm:wall_account(*timing[arm],seconds,arms[arm]["time_steps"][key]) for arm in train.ARMS}
            part["common"]["actual_cost"] = {}
            for arm, (_, trace) in timing.items():
                committed = trace["steps"][:common_step]
                part["common"]["actual_cost"][arm] = dict(wall_ns=int(committed[-1,1]) if common_step else None,
                                                           positions=int(committed[:,2].sum()),
                                                           active_positions=int(committed[:,3].sum()))
            for scope in SCOPES:
                current, fixed = (part[method]["scopes"][scope] for method in ("time","common"))
                raw_change = current["raw"]-fixed["raw"]
                native_change = current["native"]-fixed["native"]
                current["extra_updates_nll_delta"] = native_change-raw_change
                current["extra_updates_by_arm"] = {"raw":raw_change, "native":native_change}
            seed_report[key] = part
            by_budget[seconds].append((snapshots,arms))
        initial = compare_scopes(snapshots["raw"][0], snapshots["native"][0], meta, strata, seed)
        latest_common = seed_report[str(max(data.BUDGETS))]["common"]["rates"]["raw"]
        report[str(seed)] = dict(development_positions=positions, initial=initial, budgets=seed_report,
                                 matched_full_training_epoch_nll=fit_epoch_means(timing, latest_common))
    pooled = {}
    for seconds, signals in by_budget.items():
        key = str(seconds)
        result = {}
        for mode, field in (("time","time_steps"),("common","common_steps")):
            a,b = (np.stack([scores[arm][setting[arm][field][key]] for scores,setting in signals]).mean(0,dtype=np.float64)
                   for arm in train.ARMS)
            result[mode] = compare_scopes(a,b,meta,strata,781423+seconds*16)
        for scope in SCOPES:
            current = result["time"][scope]
            fixed = result["common"][scope]
            by_arm = {arm:current[arm]-fixed[arm] for arm in train.ARMS}
            current["extra_updates_nll_delta"] = by_arm["native"]-by_arm["raw"]
            current["extra_updates_by_arm"] = by_arm
        result["both_seeds_faster"] = all(record["budgets"][key]["wall"]["native"]["updates"] >
                                           record["budgets"][key]["wall"]["raw"]["updates"] for record in report.values())
        result["both_seeds_lower_nll"] = all(record["budgets"][key]["time"]["scopes"]["all"]["delta"] < 0
                                              for record in report.values())
        pooled[key] = result
    latest = pooled[str(max(data.BUDGETS))]
    main_gate = (latest["both_seeds_faster"] and latest["both_seeds_lower_nll"]
                 and latest["time"]["all"]["paired_image_ci95"][1] < 0)
    return dict(by_seed=report, seed_mean=pooled, primary_time_gain=main_gate)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase", choices=("score","report"))
    cli.add_argument("--run", type=Path, default=data.RUN)
    args = cli.parse_args()
    data.mnist.history.configure_cpu()
    torch.use_deterministic_algorithms(True)
    if args.phase == "score":
        waiting = [train.case_path(args.run,*case).name for case in data.ORDER if not
                   (train.case_path(args.run,*case)/"replay.json").exists()]
        if waiting:
            raise ValueError("Missing verified replays: " + ", ".join(waiting))
        for name in data.DATASETS:
            image, path, meta = scoring_data(args.run,name)
            for seed in data.SEEDS:
                for arm in train.ARMS:
                    score_arm(args.run,name,seed,arm,image,path,meta)
    else:
        result = {name:report_dataset(args.run,name) for name in data.DATASETS}
        data.files.save(args.run/"report.json", result)
        print({name:values["primary_time_gain"] for name,values in result.items()},flush=True)


if __name__ == "__main__":
    main()
