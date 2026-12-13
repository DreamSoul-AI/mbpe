"""Resolve where the frozen raw-byte CIFAR-10 model obtains its history gain."""

import argparse
from pathlib import Path
import shutil
import time

import numpy as np
import torch
from torch.nn import functional as F

import cifar10_real_byte_history as study


DENSE_WINDOWS = {"full": study.GRID, "recent96": 96, "recent384": 384}
SPATIAL_WINDOWS = {**DENSE_WINDOWS, "recent192": 192, "recent768": 768}
SPATIAL_MODES = (*SPATIAL_WINDOWS, "plus_above", "plus_shifted", "without_above")
DENSE_CHUNK = 200
DENSE_BUDGET = 600


def checkpoint(run, seed):
    model = study.new_model(seed).eval()
    model.load_state_dict(torch.load(run/f"fit-{seed}/checkpoint-4000.pt", weights_only=True))
    return model


def gain(full, other, classes):
    delta = other.astype(np.float64)-full
    results = study.paired_intervals(delta.mean(1), classes)
    results["one_sided_lower_95"] = -study.paired_intervals(-delta.mean(1),classes)["one_sided_upper_95"]
    return results


def window(pixels, cuts, size):
    positions = study.INDEX[None,:]
    visible = (positions < cuts[:,None]) & (positions >= (cuts-size)[:,None])
    return pixels.masked_fill(~visible, study.MASK)


def above_coordinates(model):
    above = model.taps[:, len(study.RAW_LAGS)+2]
    lag = torch.where(above < study.GRID, study.INDEX-above, -1)
    if set(lag.tolist()) != {-1, 6, 186}:
        raise ValueError("Unexpected same-channel vertical distances in 2×2 scan")
    inverse = torch.empty((3,32,32),dtype=torch.int64)
    inverse[model.channel,model.row,model.column] = study.INDEX
    left_shift = torch.where(model.column < 16, model.column+4, model.column-4)
    shifted = inverse[model.channel,(model.row-1).clamp_min(0),left_shift]
    cross = lag==186
    if not (study.INDEX[cross]-shifted[cross] > 96).all():
        raise ValueError("The shifted byte must be outside the recent window")
    return above, shifted, lag


@torch.inference_mode()
def spatial(run, seed, model, images, classes):
    study.event("real_history.spatial_started", seed=seed)
    schedule = study.read_pack(study.frozen(run, "dev-schedule.npz"))
    rows, cuts, labels = (schedule[k] for k in ("rows", "cuts", "labels"))
    above, shifted, lag = above_coordinates(model)
    choices = {mode: [] for mode in SPATIAL_MODES}
    for i in range(0,len(rows),study.BATCH):
        sl = slice(i, i+study.BATCH)
        cut = torch.from_numpy(cuts[sl])
        targets = torch.from_numpy(labels[sl].astype(np.int64))
        pixels = study.images_batch(images,rows[sl])
        states = {mode: window(pixels,cut,size) for mode,size in SPATIAL_WINDOWS.items()}
        cross = torch.where(lag[cut]==186)[0]
        nearest = above[cut[cross]]
        other = shifted[cut[cross]]
        for mode, baseline in (("plus_above","recent96"), ("plus_shifted","recent96"), ("without_above","full")):
            edited = states[baseline].clone()
            if mode == "without_above":
                edited[cross,nearest] = study.MASK
            else:
                edited[cross,nearest] = pixels[cross,nearest if mode=="plus_above" else other]
            difference = (edited != states[baseline]).sum(1)
            if int(difference.sum()) != len(cross):
                raise ValueError("The spatial intervention must change exactly one token at each selected target")
            states[mode] = edited
        for mode, ids in states.items():
            choices[mode].append(F.nll_loss(model(ids,cut),targets,reduction="none").numpy())
    loss = {mode: np.concatenate(parts) for mode,parts in choices.items()}
    strata = lag[cuts].numpy()
    main = study.read_pack(run/f"scores-{seed}-4000.npz")
    np.testing.assert_array_equal(main["labels"],labels)
    for mode in ("full","recent96"):
        np.testing.assert_allclose(loss[mode],main["loss_"+mode],atol=2e-6,rtol=0)
    output = {}
    for value in (-1,6,186):
        selected = strata==value
        if not selected.any():
            output[str(value)] = {"targets": 0, "images": 0, "scores": {}}
            continue
        image_rows = rows[selected]
        active = np.flatnonzero(np.bincount(image_rows,minlength=len(classes)))
        size = np.bincount(image_rows,minlength=len(classes))[active]
        panel = {}
        for mode,values in loss.items():
            means = np.bincount(image_rows,weights=values[selected],minlength=len(classes))[active]/size
            reference = np.bincount(image_rows,weights=loss["full"][selected],minlength=len(classes))[active]/size
            panel[mode] = {"mean_image_nll": float(means.mean()),
                           "delta_vs_full": gain(reference[:,None],means[:,None],classes[active])}
        output[str(value)] = {"targets": int(selected.sum()), "images": len(active), "scores": panel}
    path = run/f"spatial-{seed}.npz"
    np.savez_compressed(path, rows=rows, cuts=cuts, labels=labels, lag=strata, **loss)
    study.save_json(run/f"spatial-report-{seed}.json",output)
    study.event("real_history.spatial_complete", seed=seed, sha256=study.digest_file(path))


def ordered_dense_images(identities):
    classes = np.array([identity["label"] for identity in identities])
    rows = sorted(range(len(classes)),key=lambda i: identities[i]["sha256"])
    ranked = [np.array(rows)[classes[rows]==label] for label in np.unique(classes)]
    return np.stack(ranked).ravel(order="F")


@torch.inference_mode()
def dense_chunk(run, seed, model, images, rows, begin_group):
    dense_loss = {mode: np.zeros((len(rows),study.GRID),dtype=np.float32) for mode in DENSE_WINDOWS}
    positions = torch.arange(study.GRID)
    sums = {mode: 0 for mode in DENSE_WINDOWS}
    stats_tick = time.perf_counter()
    start = stats_tick
    study.event("real_history.dense_chunk_started", seed=seed, first_image=begin_group, images=len(rows))
    for i, row in enumerate(rows):
        raw = torch.from_numpy(images[row].astype(np.int64))
        for lower in range(0,study.GRID,study.BATCH):
            upper = lower+study.BATCH
            cuts = positions[lower:upper]
            pixels = raw.expand(len(cuts),-1)
            labels = raw[lower:upper]
            for condition,size in DENSE_WINDOWS.items():
                if condition!="full" and upper-1<=size:
                    loss = dense_loss["full"][i,lower:upper]
                else:
                    loss = F.nll_loss(model(window(pixels,cuts,size),cuts),labels,reduction="none").numpy()
                dense_loss[condition][i,lower:upper] = loss
        if (i+1)%20 == 0:
            study.event("real_history.dense_progress", seed=seed, rows=begin_group+i+1,
                        last20_seconds=time.perf_counter()-stats_tick)
            stats_tick = time.perf_counter()
    for condition,size in DENSE_WINDOWS.items():
        sums[condition] = len(rows)*int(np.minimum(np.arange(study.GRID),size).sum())
    path = run/f"dense-{seed}-{begin_group+len(rows)}.npz"
    np.savez_compressed(path, rows=rows, **dense_loss)
    study.event("real_history.dense_chunk_complete", seed=seed, first_image=begin_group, images=len(rows),
                elapsed=time.perf_counter()-start, effective=sums, sha256=study.digest_file(path))
    return dense_loss


def dense_report(run, seed, model, classes, rows, parts):
    data = {mode: np.concatenate([delta[mode] for delta in parts]) for mode in DENSE_WINDOWS}
    full = data["full"]
    counts = len(rows)
    channels = model.channel.numpy()
    _, _, lag = above_coordinates(model)
    positions = np.arange(study.GRID)
    slices = {"all": positions>=0, "outside_fit_cuts": positions<384, "fit_cut_range": positions>=384,
              "cross_block_row_above": (lag.numpy()==186)&(positions>=384)}
    for i,name in enumerate(("R","G","B")):
        slices[name] = (channels==i)&(positions>=384)
    output = {"images": counts, "targets": counts*study.GRID, "tensor_positions": counts*study.GRID**2,
              "strata": {}}
    for name,mask in slices.items():
        output["strata"][name] = {"targets": counts*int(mask.sum()),
            "nll": {mode: float(values[:,mask].mean(dtype=np.float64)) for mode,values in data.items()},
            "delta": {mode: gain(full[:,mask], values[:,mask], classes[rows])
                      for mode,values in data.items() if mode!="full"}}
    snapshot = run/f"dense-report-{seed}-{counts}.json"
    study.save_json(snapshot,output)
    pending = snapshot.with_suffix(".pending")
    shutil.copyfile(snapshot,pending)
    pending.replace(run/f"dense-report-{seed}.json")


def rebuild_dense_report(run, seed, model, identities, classes):
    order = np.load(run/"dense-image-order.npy",allow_pickle=False)
    np.testing.assert_array_equal(order,ordered_dense_images(identities))
    files = sorted(run.glob(f"dense-{seed}-*.npz"),key=lambda path: int(path.stem.rsplit("-",1)[1]))
    if not files:
        raise ValueError("No completed dense batch groups to read")
    study.event("real_history.dense_report_recovery_started",seed=seed)
    count = 0
    parts = []
    for path in files:
        completed = study.read_pack(path)
        next_count = count+len(completed["rows"])
        np.testing.assert_array_equal(completed["rows"], order[count:next_count])
        expected = (len(completed["rows"]),study.GRID)
        if any(completed[mode].shape!=expected or not np.isfinite(completed[mode]).all() for mode in DENSE_WINDOWS):
            raise ValueError(f"Incomplete dense predictions in {path}")
        count = next_count
        parts.append(completed)
    dense_report(run,seed,model,classes,order[:count],parts)
    study.event("real_history.dense_report_recovery_complete",seed=seed,images=count)


def dense(run, seed, model, images, identities, classes):
    rows = ordered_dense_images(identities)
    path = run/"dense-image-order.npy"
    if path.is_file():
        np.testing.assert_array_equal(np.load(path,allow_pickle=False),rows)
    else:
        np.save(path, rows)
    started = time.perf_counter()
    study.event("real_history.dense_started",seed=seed,order_sha256=study.digest_file(path),budget_seconds=DENSE_BUDGET)
    parts = []
    count = 0
    last = 0.
    for lower in range(0,len(rows),DENSE_CHUNK):
        if lower and time.perf_counter()-started+1.05*last > DENSE_BUDGET:
            break
        begin = time.perf_counter()
        group = rows[lower:lower+DENSE_CHUNK]
        parts.append(dense_chunk(run,seed,model,images,group,lower))
        count += len(group)
        dense_report(run,seed,model,classes,rows[:count],parts)
        last = time.perf_counter()-begin
    study.event("real_history.dense_complete",seed=seed,images=count)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("spatial","dense","dense-report"))
    parser.add_argument("--run",type=Path,required=True)
    parser.add_argument("--seed",type=int,choices=study.SEEDS,required=True)
    args = parser.parse_args()
    study.configure_cpu()
    if not study.read_json(args.run/"report-291171-4000.json")["passed"]:
        raise ValueError("The recorded main raw-byte gate did not pass")
    model = checkpoint(args.run,args.seed)
    images = np.load(study.frozen(args.run,"dev-bytes.npy"),mmap_mode="r",allow_pickle=False)
    identities = study.read_json(study.frozen(args.run,"dev-identities.json"))
    classes = np.array([identity["label"] for identity in identities])
    if args.action=="spatial":
        spatial(args.run,args.seed,model,images,classes)
    elif args.action=="dense":
        dense(args.run,args.seed,model,images,identities,classes)
    else:
        rebuild_dense_report(args.run,args.seed,model,identities,classes)


if __name__ == "__main__":
    main()
