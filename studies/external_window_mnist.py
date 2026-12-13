"""Test the fixed CIFAR frequency vocabulary on real MNIST prefixes."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import struct
import time

import numpy as np
import torch
from tokenizers import Tokenizer
from torch.nn.functional import nll_loss

import cifar10_window_codec_study as window


history, codecs, routing = window.history, window.codecs, window.routing
RUN = Path("tmp/2026-11-30-external-window-mnist")
SOURCE = Path("D:/GitHub/DreamSoul/RPipe/shared/data/MNIST/raw/train-images-idx3-ubyte")
SOURCE_SHA = "ba891046e6505d7aadcbbe25680a0738ad16aec93bde7f9b65e87a2fc25776db"
ROLES = Path("tmp/2026-11-29-mnist-ar-main/protocol.json")
SMOKE_ROLES = Path("tmp/2026-11-29-mnist-ar-smoke-cpu/protocol.json")
CIFAR = Path("tmp/2026-11-30-cifar10-window-codec")
VOCAB = codecs.previous.PREDICTOR_RUN/"predictor-bpe.json"
SIDE, BATCH = 28, window.BATCH
PIXELS = SIDE*SIDE
TILES, SEEDS, ARMS = (4, 2), (291171, 291172, 291175), ("raw", "diff")
STEPS, MECHANISM_STEPS = (0, 500, 1000, 2000, 4000, 8000), (4000, 8000)
MODES = ("full", "near96", "drop_above")


def images_and_roles(path):
    digest = history.digest_file(path)
    with path.open("rb") as stream:
        prefix = stream.read(16)
    if len(prefix) != 16 or struct.unpack(">4I", prefix) != (2051, 60000, SIDE, SIDE):
        raise ValueError("Expected the known original MNIST training IDX")
    historical = history.read_json(ROLES)
    if digest != SOURCE_SHA or digest != historical["idx_sha256"] or path.stat().st_size != 16+60000*PIXELS:
        raise ValueError("The registered training source identity changed")
    source = np.memmap(path, mode="r", dtype=np.uint8, offset=16, shape=(60000, PIXELS))
    groups, identity_sets, index_sets = {}, [], []
    smoke = history.read_json(SMOKE_ROLES)
    if smoke["idx_sha256"] != digest:
        raise ValueError("The previously reserved smoke identities refer to another source")
    smoke_final = smoke["splits"]["final"]
    reserved_hashes, reserved_indices = set(smoke_final["sha256"]), set(smoke_final["indices"])
    kept_rows = {}
    for name, size in (("train", 8192), ("dev", 192)):
        identity = historical["splits"][name]
        indices = np.asarray(identity["indices"], dtype=np.int64)
        distinct = set(identity["sha256"])
        if len(distinct) != size or len(set(indices)) != size or len(indices) != size:
            raise ValueError("Unregistered sizes or duplicate role identities")
        kept = [i for i, (index, value) in enumerate(zip(indices, identity["sha256"], strict=True))
                if index not in reserved_indices and value not in reserved_hashes]
        kept_rows[name] = indices[kept].tolist()
        images = np.asarray(source[indices[kept]])
        for image, expected in zip(images, (identity["sha256"][i] for i in kept), strict=True):
            if sha256(image.tobytes()).hexdigest() != expected:
                raise ValueError("An existing MNIST image role changed")
        groups[name] = images
        identity_sets.append(distinct)
        index_sets.append(set(indices.tolist()))
    final = historical["splits"]["final"]
    if (identity_sets[0]&identity_sets[1] or index_sets[0]&index_sets[1]
            or set(final["sha256"]) & set.union(*identity_sets)
            or set(final["indices"]) & set.union(*index_sets)):
        raise ValueError("Fitting, development or previous final images overlap")
    return groups, {"source_sha256": digest, "roles_sha256": history.digest_file(ROLES),
                    "smoke_roles_sha256": history.digest_file(SMOKE_ROLES), "source_indices": kept_rows,
                    "train": len(groups["train"]), "dev": len(groups["dev"]),
                    "final_not_indexed": len(final["indices"]), "smoke_final_not_indexed": len(reserved_indices)}


def tiled(tile):
    order = np.arange(PIXELS).reshape(SIDE//tile, tile, SIDE//tile, tile).transpose(0, 2, 1, 3).ravel()
    inverse = np.argsort(order).reshape(SIDE, SIDE)
    row, col = divmod(order, SIDE)
    taps = [np.arange(PIXELS)-lag for lag in history.RAW_LAGS]
    for dy, dx in history.SPATIAL_TAPS:
        y, x = row+dy, col+dx
        inside = (y >= 0) & (y < SIDE) & (x >= 0) & (x < SIDE)
        taps.append(np.where(inside, inverse[y.clip(0, SIDE-1), x.clip(0, SIDE-1)], -1))
    taps = np.stack(taps, axis=1)
    taps[(taps < 0) | (taps >= np.arange(PIXELS)[:, None])] = PIXELS
    left = np.full((codecs.GRID, codecs.OLD), -1, dtype=np.int16)
    starts = np.arange(codecs.WINDOW, PIXELS)[:, None]-codecs.WINDOW
    old = starts+np.arange(codecs.OLD)
    prior = inverse[row[old], (col[old]-1).clip(0)]-starts
    left[codecs.WINDOW:PIXELS] = np.where((col[old] > 0) & (prior >= 0) & (prior < np.arange(codecs.OLD)), prior, -1)
    cross = np.arange(PIXELS)-taps[:, routing.ABOVE] == SIDE*tile-tile*(tile-1)
    guarded = np.arange(PIXELS) >= codecs.WINDOW
    np.testing.assert_array_equal(cross[guarded], (row[guarded] % tile == 0) & (row[guarded] > 0))
    return order, inverse, row, col, taps, cross, (left, np.full_like(left, -1))


def shared_pixels():
    ranks = [tiled(tile)[1].ravel() for tile in TILES]
    return np.flatnonzero(np.logical_and.reduce([index >= codecs.WINDOW for index in ranks]))


def vocab():
    expected = history.read_json(CIFAR/"protocol.json")["sources"]["fixed_difference_vocab"]
    if history.digest_file(VOCAB) != expected:
        raise ValueError("The existing CIFAR frequency vocabulary changed")
    tokenizer = Tokenizer.from_file(str(VOCAB))
    remap, words = codecs.vq.token_table(tokenizer, codecs.vq.RESIDUAL_FIRST, codecs.vq.RESIDUAL_MERGE)
    if len(json.loads(tokenizer.to_str())["model"]["merges"]) != 1024:
        raise ValueError("The unchanged CIFAR tokenizer must have 1,024 rules")
    if any(words[codecs.vq.RESIDUAL_FIRST+i] != bytes([i]) for i in range(256)):
        raise ValueError("A fundamental byte is missing")
    return codecs.Codec(tokenizer, remap, words)


class GrayReadout(routing.TokenReadout):
    def __init__(self, arm, tile, dictionary, seed):
        order, _inverse, rows, cols, taps, cross, geometry = tiled(tile)
        torch.manual_seed(seed)
        super().__init__(arm, dictionary if arm == "diff" else None, geometry if arm == "diff" else None)
        self.core.taps = torch.from_numpy(taps)
        self.core.channel = torch.zeros(len(order), dtype=torch.int64)
        self.core.row = torch.from_numpy(rows)
        self.core.column = torch.from_numpy(cols)
        self.register_buffer("cross", torch.from_numpy(cross), persistent=False)
        self.hide_cross_above = False

    def tap_values(self, ids, cuts, window=codecs.WINDOW):
        taps = super().tap_values(ids, cuts, window)
        if self.hide_cross_above:
            taps[self.cross[cuts], routing.ABOVE] = history.MASK
        return taps

    def forward(self, ids, cuts, window=codecs.WINDOW, drop_above=False):
        self.hide_cross_above = drop_above
        try:
            return super().forward(ids, cuts, window)
        finally:
            self.hide_cross_above = False


def schedule(image_count, pixels, seed):
    rng = np.random.default_rng(seed)
    total = STEPS[-1]*BATCH
    epochs = (total+image_count-1)//image_count
    per_image = np.stack([rng.choice(pixels, epochs, replace=False) for _ in range(image_count)])
    rows = np.stack([rng.permutation(image_count) for _ in range(epochs)])
    choices = per_image[rows, np.arange(epochs)[:, None]]
    return rows.ravel()[:total], choices.ravel()[:total]


def visible(images, rows, cuts):
    return codecs.windows(images, rows, cuts)


def encode(windows, cuts, arm, codec, geometry):
    streams = codecs.encode(windows, cuts, arm, codec, geometry)
    codecs.verify_streams(streams, windows, cuts, arm, codec)
    return codecs.pack(streams)


def data_for(images, rows, pixels, tile, arm, dictionary):
    order, inverse, _y, _x, _taps, _cross, geometry = tiled(tile)
    cuts = inverse.ravel()[pixels]
    scanned = images[:, order]
    prefix = visible(scanned, rows, cuts)
    ids, lengths = encode(prefix, cuts, arm, dictionary, geometry)
    return {"rows": rows, "pixels": pixels, "cuts": cuts, "labels": images[rows, pixels],
            "ids": ids, "lengths": lengths}


def verify_dev(images, arms, tile, dictionary):
    order, _inverse, y, x, taps, cross, geometry = tiled(tile)
    pixels = images[:, order]
    scan = np.arange(PIXELS)
    rows, cuts = arms["raw"]["rows"], arms["raw"]["cuts"]
    source = visible(pixels, rows, cuts)
    future = np.concatenate([np.flatnonzero(cuts % tile**2 == slot)[:8] for slot in range(tile**2)])
    selected = cuts[future]
    protected = (scan[None, :] < selected[:, None]-codecs.WINDOW) | (scan[None, :] >= selected[:, None])
    changed = pixels[rows[future]] ^ np.where(protected, 255, 0).astype(np.uint8)
    other = visible(changed, np.arange(len(future)), selected)
    np.testing.assert_array_equal(changed[np.arange(len(future)), selected], 255-arms["raw"]["labels"][future])
    common = cuts[:, None]-codecs.WINDOW
    observed = taps[cuts]
    expected = pixels[rows[:, None], observed.clip(0, PIXELS-1)].astype(np.int64)
    expected[(observed < common) | (observed >= cuts[:, None])] = history.MASK
    for arm, packet in arms.items():
        for key in ("rows", "cuts", "pixels", "labels"):
            np.testing.assert_array_equal(packet[key], arms["raw"][key])
        rebuilt, lengths = encode(other, selected, arm, dictionary, geometry)
        np.testing.assert_array_equal(lengths, packet["lengths"][future])
        width = len(rebuilt[0])
        np.testing.assert_array_equal(rebuilt, packet["ids"][future, :width])
        model = GrayReadout(arm, tile, dictionary, SEEDS[0])
        with torch.no_grad():
            for start in range(0, len(cuts), BATCH):
                ids, _, targets, _ = window.tensor_batch(packet, start)
                np.testing.assert_array_equal(model.tap_values(ids, targets).numpy(), expected[start:start+BATCH])
    above = taps[cuts, routing.ABOVE]
    across = cross[cuts]
    np.testing.assert_array_equal(x[cuts[across]], x[above[across]])
    np.testing.assert_array_equal(y[cuts[across]]-1, y[above[across]])
    if bool(np.all(above[across] < cuts[across]-codecs.OLD)) != (tile == 4):
        raise ValueError("The geometry no longer distinguishes compressed history from the shared tail")
    sibling = np.zeros_like(above)
    sibling[across] = _inverse[y[above[across]], x[above[across]]^1]
    observed_pair = (sibling[across] < cuts[across]) & (sibling[across] >= cuts[across]-codecs.WINDOW)
    if not observed_pair.all():
        raise ValueError("The edge descriptor attempted to use a hidden byte")
    strong = across & (np.abs(pixels[rows, above.clip(0, PIXELS-1)].astype(np.int16)
                              - pixels[rows, sibling].astype(np.int16)) >= 33)
    return {"cross": across, "strong": strong, "visible_near_ink": np.any(source[:, -16:] > 0, axis=1),
            "visible_old_ink": np.any(source[:, :codecs.OLD] > 0, axis=1)}, len(future)


def prepare(run, source):
    images, roles = images_and_roles(source)
    dictionary = vocab()
    pixels = shared_pixels()
    history.save_json(run/"source-roles.json", roles)
    schedule_by_seed = {seed: schedule(len(images["train"]), pixels, seed) for seed in SEEDS}
    dev_rows = np.repeat(np.arange(len(images["dev"])), len(pixels))
    dev_pixels = np.tile(pixels, len(images["dev"]))
    hashes, accounts, proof = {}, {}, {}
    for tile in TILES:
        for role, indices in (("dev", (dev_rows, dev_pixels)),
                              *((f"fit-{seed}", values) for seed, values in schedule_by_seed.items())):
            data = {}
            for arm in ARMS:
                packet = data_for(images["dev" if role=="dev" else "train"], *indices, tile, arm, dictionary)
                filename = f"{tile}-{role}-{arm}.npz"
                np.savez_compressed(run/filename, **packet)
                hashes[filename] = history.digest_file(run/filename)
                accounts[filename] = codecs.position_account(packet["ids"], packet["lengths"], arm)
                data[arm] = packet
            if role == "dev":
                fields, probes = verify_dev(images["dev"], data, tile, dictionary)
                name = f"dev-flags-{tile}.npz"
                np.savez_compressed(run/name, **fields)
                hashes[name] = history.digest_file(run/name)
                proof[tile] = {"targets": len(dev_rows), "cross": int(fields["cross"].sum()),
                               "strong": int(fields["strong"].sum()), "mutated_prefixes_per_arm": probes}
            history.event("external_mnist.pack", tile=tile, role=role, targets=len(indices[0]))
    history.save_json(run/"protocol.json", {"files": hashes, "accounts": accounts, "proof": proof,
                      "eligible_pixels": pixels.tolist(), "vocabulary_sha256": history.digest_file(VOCAB),
                      "source_roles_sha256": history.digest_file(run/"source-roles.json"),
                      "tiles": TILES, "seeds": SEEDS, "updates": STEPS, "mechanism_steps": MECHANISM_STEPS})


def locked(run, name):
    if history.digest_file(run/name) != history.read_json(run/"protocol.json")["files"][name]:
        raise ValueError(f"Prepared packet changed: {name}")
    return history.read_pack(run/name)


def fit(run, tile, seed, arm, dictionary):
    data = locked(run, f"{tile}-fit-{seed}-{arm}.npz")
    model = GrayReadout(arm, tile, dictionary, seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
    out = run/f"{tile}-{seed}-{arm}"
    out.mkdir()
    torch.save(model.state_dict(), out/"step-0.pt")
    if arm == "diff":
        other = torch.load(run/f"{tile}-{seed}-raw"/"step-0.pt", weights_only=True)
        for key, entry in model.state_dict().items():
            torch.testing.assert_close(other[key], entry, atol=0, rtol=0)
    paid, active, checkpoints = 0, 0, {}
    start = time.monotonic()
    for step in range(1, STEPS[-1]+1):
        ids, lengths, cuts, labels = window.tensor_batch(data, (step-1)*BATCH)
        optimizer.zero_grad(set_to_none=True)
        loss = nll_loss(model(ids, cuts), labels)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Unexpected invalid training loss at step {step}")
        loss.backward()
        optimizer.step()
        paid += ids.numel()
        active += int(lengths.sum())
        if step in STEPS:
            torch.save(model.state_dict(), out/f"step-{step}.pt")
            checkpoints[step] = {"positions": paid, "active": active, "targets": step*BATCH,
                                 "seconds": time.monotonic()-start}
            history.event("external_mnist.fit_step", tile=tile, seed=seed, arm=arm, step=step, **checkpoints[step])
    history.save_json(out/"fit.json", checkpoints)


def checked_predictions(data, model, modes):
    result = window.evaluate(data, model, modes)
    expected = data["lengths"].reshape(-1, BATCH).max(1)
    for mode in modes:
        width = codecs.OLD if mode == "near96" else expected
        np.testing.assert_array_equal(result[f"shape_{mode}"][:, 0], BATCH)
        np.testing.assert_array_equal(result[f"shape_{mode}"][:, 1], width)
        if not np.isfinite(result[mode]).all():
            raise FloatingPointError(f"Nonfinite {mode} prediction")
    return result


def score_checkpoints(run, tile, dictionary, data, flags):
    all_scores = {}
    for arm in ARMS:
        for seed in SEEDS:
            model = GrayReadout(arm, tile, dictionary, seed).eval()
            for step in STEPS:
                proof = run/f"{tile}-{seed}-{arm}"/f"eval-{step}.npz"
                if proof.exists():
                    all_scores[arm, seed, step] = history.read_pack(proof)
                    continue
                tick = time.monotonic()
                model.load_state_dict(torch.load(proof.with_name(f"step-{step}.pt"), weights_only=True))
                modes = MODES if step in MECHANISM_STEPS else ("full",)
                score = checked_predictions(data[arm], model, modes)
                if step in MECHANISM_STEPS:
                    np.testing.assert_allclose(score["full"][~flags["cross"]], score["drop_above"][~flags["cross"]],
                                               atol=1e-5, rtol=0)
                np.savez_compressed(proof, **score)
                all_scores[arm, seed, step] = score
                history.event("external_mnist.eval", tile=tile, arm=arm, seed=seed, step=step,
                              targets=len(score["full"]), modes=modes, seconds=time.monotonic()-tick)
    return all_scores


def summary(boards, data, flags, classes):
    rows = data["rows"]
    scopes = {"all": np.ones(len(rows), bool), **flags}
    result = {}
    for step in STEPS:
        result[step] = {}
        for seed in SEEDS:
            raw, diff = (boards[arm, seed, step] for arm in ARMS)
            box = {}
            for key, mask in scopes.items():
                if not mask.any():
                    continue
                item = {"targets": int(mask.sum()), "images": len(np.unique(rows[mask])),
                        "nll_raw": float(raw["full"][mask].mean(dtype=np.float64)),
                        "nll_diff": float(diff["full"][mask].mean(dtype=np.float64)),
                        "quality": window.subset_delta(diff["full"],raw["full"],rows,mask,classes)}
                if step in MECHANISM_STEPS:
                    for name, score in (("raw", raw), ("diff", diff)):
                        for mode in MODES[1:]:
                            item[f"{name}_{mode}_increase"] = window.subset_delta(
                                score[mode], score["full"], rows, mask, classes)
                box[key] = item
            result[step][seed] = box
    return result


def development(run, tile):
    dictionary = vocab()
    data = {arm: locked(run, f"{tile}-dev-{arm}.npz") for arm in ARMS}
    flags = locked(run, f"dev-flags-{tile}.npz")
    classes = np.zeros(192, dtype=np.int64)
    archived = score_checkpoints(run, tile, dictionary, data, flags)
    results = summary(archived, data["raw"], flags, classes)
    main = 4000
    position = {arm: int(archived[arm, SEEDS[0], main]["shape_full"].prod(1).sum()) for arm in ARMS}
    fits = {seed: {arm: history.read_json(run/f"{tile}-{seed}-{arm}"/"fit.json")[str(main)] for arm in ARMS}
            for seed in SEEDS}
    gates = {seed: {"quality_all": results[main][seed]["all"]["quality"]["one_sided_upper_95"] <= .01,
                    "quality_cross": results[main][seed]["cross"]["quality"]["one_sided_upper_95"] <= .01,
                    "raw_history_positive": results[main][seed]["cross"]["raw_near96_increase"]["one_sided_lower_95"] > 0,
                    "smaller_train_and_dev": fits[seed]["diff"]["positions"] < fits[seed]["raw"]["positions"]
                                             and position["diff"] < position["raw"]}
             for seed in SEEDS}
    history.save_json(run/f"dev-report-{tile}.json", {"reports": results, "main_step": main,
                      "actual_dev_positions": position, "main_train_counts": fits, "main_gates": gates,
                      "passed": all(all(gate.values()) for gate in gates.values())})


def transfer(run):
    dictionary = vocab()
    tile = TILES[0]
    flags = locked(run, f"dev-flags-{tile}.npz")["cross"]
    archive = history.read_json(CIFAR/"artifact-sha256.json")
    output = {}
    for seed in SEEDS[:2]:
        scores = {}
        for arm in ARMS:
            model = GrayReadout(arm, tile, dictionary, seed).eval()
            path = CIFAR/f"{arm}-{seed}"/"checkpoint.pt"
            if history.digest_file(path) != archive[path.as_posix()]:
                raise ValueError("A reused zero-shot checkpoint changed")
            model.load_state_dict(torch.load(path, weights_only=True))
            data = locked(run, f"{tile}-dev-{arm}.npz")
            scores[arm] = checked_predictions(data, model, MODES)
            np.savez_compressed(run/f"transfer-{arm}-{seed}.npz", **scores[arm])
            history.event("external_mnist.transfer", seed=seed, arm=arm, targets=len(data["rows"]))
        output[seed] = {mode: {arm: {"all": float(values[mode].mean(dtype=np.float64)),
                                    "cross": float(values[mode][flags].mean(dtype=np.float64))}
                               for arm, values in scores.items()} for mode in MODES}
    history.save_json(run/"transfer-report.json", output)


def axis_check(run):
    pairs = {tile: locked(run, f"{tile}-dev-raw.npz") for tile in TILES}
    first, second = (pairs[tile] for tile in TILES)
    for key in ("rows", "pixels", "labels"):
        np.testing.assert_array_equal(first[key], second[key])
    cross = {tile: locked(run, f"dev-flags-{tile}.npz")["cross"] for tile in TILES}
    joint = cross[4] & cross[2]
    classes = np.zeros(192,dtype=np.int64)
    output = {}
    for step in MECHANISM_STEPS:
        output[step] = {}
        for seed in SEEDS:
            scores = {(arm,tile): history.read_pack(run/f"{tile}-{seed}-{arm}"/f"eval-{step}.npz")
                      for arm in ARMS for tile in TILES}
            output[step][seed] = {}
            for arm in ARMS:
                for tile in TILES:
                    values = scores[arm,tile]
                    output[step][seed][f"{arm}-{tile}"] = {key: window.subset_delta(
                        values[mode], values["full"], first["rows"], joint, classes)
                        for key, mode in (("older_history", "near96"), ("above", "drop_above"))}
            delta = {tile: scores["diff",tile]["full"].astype(np.float64)-scores["raw",tile]["full"] for tile in TILES}
            output[step][seed]["tile_interaction"] = window.subset_delta(delta[4],delta[2],first["rows"],joint,classes)
    history.save_json(run/"common-pixel-report.json", {"matched_real_targets": int(joint.sum()), "reports": output})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "fit", "score", "transfer", "common"))
    parser.add_argument("--tile", type=int, choices=TILES)
    parser.add_argument("--run", type=Path, default=RUN)
    parser.add_argument("--idx", type=Path, default=SOURCE)
    args = parser.parse_args()
    history.configure_cpu()
    if args.stage == "prepare":
        prepare(args.run, args.idx)
    elif args.stage == "fit":
        dictionary = vocab()
        for seed in SEEDS:
            for arm in ARMS:
                fit(args.run, args.tile, seed, arm, dictionary)
    elif args.stage == "score":
        development(args.run, args.tile)
    elif args.stage == "transfer":
        transfer(args.run)
    else:
        axis_check(args.run)


if __name__ == "__main__":
    main()
