"""Audit actual CIFAR-10 BPE candidate support before opening frozen checkpoints."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np
import psutil

import cifar10_window_coverage as coverage


rules, codecs, history = coverage.rules, coverage.codecs, coverage.history
RUN = Path("tmp/2026-12-01-cifar10-loss32")
REQUIRED, MAX_POOL = 64, 128
MIN_MERGES, MIN_IMAGES = 200, 80
PRIMARY_SEED, CHECK_SEED = history.SEEDS
CHUNK = 4096


def write_result(path, value):
    with path.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False)
        handle.write("\n")


def source_roles():
    fit, dev, select, sealed = rules.identity_rows()
    role_path = coverage.OLD_RUN / "roles.json"
    old = history.read_json(role_path)
    expected = {"fit": [row["sha256"] for row in fit], "select": [dev[i]["sha256"] for i in select],
                "eval": [dev[i]["sha256"] for i in sealed]}
    if old["role_sha256"] != expected:
        raise ValueError("The original-image role identity changed")
    np.testing.assert_array_equal(select, old["selection_rows"])
    np.testing.assert_array_equal(sealed, old["evaluation_rows"])
    if np.intersect1d(select, sealed).size or len(select) != 400 or len(sealed) != 600:
        raise ValueError("Unexpected partition of development roles")
    codec_protocol = rules.PRIOR / "protocol.json"
    protocol = history.read_json(codec_protocol)
    parent_sha = history.digest_file(rules.PREFIX)
    if old["vocab_prefix_sha256"] != parent_sha or protocol["sources"]["fixed_difference_vocab"] != parent_sha:
        raise ValueError("The fixed parent vocabulary changed")
    archived = history.read_json(rules.PRIOR / "artifact-sha256.json")
    state_sha = {}
    for seed in history.SEEDS:
        path = rules.PRIOR / f"diff-{seed}" / "checkpoint.pt"
        actual = history.digest_file(path)
        if archived[path.as_posix()] != actual:
            raise ValueError(f"The 4,000-update checkpoint changed: {path}")
        state_sha[seed] = actual
    receipts = {"role_manifest": history.digest_file(role_path), "codec_protocol": history.digest_file(codec_protocol),
                "fitting_hashes": len(fit), "selection_hashes": len(select), "sealed_identity_metadata_only": len(sealed),
                "parent_vocabulary_sha256": parent_sha, "checkpoint_sha256_checked_without_loading": state_sha}
    return fit, dev, select, receipts


def check_image_hashes(images, expected):
    if len(images) != len(expected) or images.shape[1:] != (codecs.GRID,) or images.dtype != np.uint8:
        raise ValueError("Frozen image roster has the wrong size or byte format")
    for image, entry in zip(images, expected, strict=True):
        raw = codecs.vq.unscan(image).transpose(1, 2, 0)
        if sha256(raw.tobytes()).hexdigest() != entry["sha256"]:
            raise ValueError("A roster image differs from its frozen HWC digest")


def verify_panel(data, visible, base, geometry):
    for first in range(0, len(visible), CHUNK):
        segment = slice(first, first+CHUNK)
        cuts = data["cuts"][segment]
        raw = visible[segment]
        words = codecs.encode(raw, cuts, "diff", base, geometry)
        codecs.verify_streams(words, raw, cuts, "diff", base)
        for offset, row in enumerate(words, first):
            np.testing.assert_array_equal(row, data["ids"][offset, :data["lengths"][offset]])
    assert visible.shape == (len(data["rows"]), codecs.WINDOW)


def selection_panel(dev, allowed, base, geometry):
    # The combined development archive is memory mapped. Only the 400 signed rows are read.
    images_path = codecs.SOURCE / "dev-bytes.npy"
    mapped = np.load(images_path, mmap_mode="r", allow_pickle=False)
    if mapped.shape != (1000, codecs.GRID):
        raise ValueError("Development archive changed shape")
    images = mapped[allowed]
    check_image_hashes(images, [dev[i] for i in allowed])
    locked = rules.frozen(coverage.OLD_RUN, "select-prefix.npz")
    rows, cuts = rules.selection_cuts(allowed)
    np.testing.assert_array_equal(rows, locked["rows"])
    np.testing.assert_array_equal(cuts, locked["cuts"])
    data = {**locked, "rows": np.searchsorted(allowed, rows)}
    np.testing.assert_array_equal(allowed[data["rows"]], rows)
    np.testing.assert_array_equal(images[data["rows"], cuts], data["labels"])
    visible = codecs.windows(images, data["rows"], cuts)
    verify_panel(data, visible, base, geometry)
    further = coverage.verify_future(images, data, base, geometry)
    return data, visible, {"targets": len(rows), "images": len(images), "unknown_flip_targets": further,
                           "actual_padded": codecs.position_account(data["ids"], data["lengths"], "diff")["actual_padded"]}


def exact_support(data, visible, pair, base, geometry):
    new = rules.vocabulary(pair, base, strict=True)
    intended = rules.actual_append(data, pair)
    for first in range(0, len(visible), CHUNK):
        segment = slice(first, first+CHUNK)
        cuts = data["cuts"][segment]
        raw = visible[segment]
        real = codecs.encode(raw, cuts, "diff", new, geometry)
        codecs.verify_streams(real, raw, cuts, "diff", new)
        for idx, token in enumerate(real, first):
            np.testing.assert_array_equal(token, intended["ids"][idx, :intended["lengths"][idx]])
    saved = data["lengths"]-intended["lengths"]
    targets = saved > 0
    return {"merges": int(saved.sum()), "targets": int(targets.sum()),
            "images": int(np.unique(data["rows"][targets]).size)}


def fitting_support(run, seed, fit_images, base, geometry, selection=None):
    start = time.monotonic()
    panel = rules.fit_data(seed)
    raw = rules.window.data_for(rules.PRIOR, f"fit-{seed}", "raw")
    for key in ("rows", "cuts", "labels"):
        np.testing.assert_array_equal(panel[key], raw[key])
    unique = np.sort(np.unique(panel["rows"]*codecs.GRID+panel["cuts"], return_index=True)[1])
    panel = rules.take(panel, unique)
    visible = codecs.windows(fit_images, panel["rows"], panel["cuts"])
    np.testing.assert_array_equal(visible, raw["ids"][unique])
    np.testing.assert_array_equal(fit_images[panel["rows"], panel["cuts"]], panel["labels"])
    verify_panel(panel, visible, base, geometry)
    index, _, _ = coverage.occurrences(panel)
    sorted_keys = sorted(index, key=lambda key: (-index[key][1], key))
    possible = [key for key in sorted_keys if index[key][1] >= MIN_MERGES]
    words = set(base.words.values())
    used, candidates, tested = set(), [], []
    for key in possible:
        pair = divmod(key, rules.ALPHABET)
        word = base.words[pair[0]]+base.words[pair[1]]
        line = {"pair": pair, "fit_frequency": index[key][1], "expansion": word.hex()}
        if word in words:
            line["status"] = "parent_expansion"
        elif word in used:
            line["status"] = "duplicate_selected_expansion"
        else:
            support = exact_support(panel, visible, pair, base, geometry)
            line.update(fit=support, status="insufficient_actual_support")
            if support["merges"] >= MIN_MERGES and support["images"] >= MIN_IMAGES:
                line["status"] = "eligible"
                used.add(word)
                if selection is not None:
                    line["selection"] = exact_support(*selection, pair, base, geometry)
                candidates.append(line)
        tested.append(line)
    if len(candidates) > MAX_POOL:
        candidates = candidates[:MAX_POOL]
    record = {"seed": seed, "recorded_update_targets": len(raw["labels"]), "unique_fitting_targets": len(unique),
              "fitting_images_with_targets": int(np.unique(panel["rows"]).size), "old_width": codecs.OLD,
              "distinct_adjacent_pairs": len(index), "raw_frequency_at_or_above_gate": len(possible),
              "max_raw_frequency_excluded_by_bound": index[sorted_keys[len(possible)]][1] if len(possible)<len(index) else None,
              "min_merges": MIN_MERGES, "min_fit_images": MIN_IMAGES, "required_pool": REQUIRED, "pool_limit": MAX_POOL,
              "tested": tested, "eligible": candidates, "passes_support": len(candidates)>=REQUIRED,
              "elapsed_s": time.monotonic()-start}
    write_result(run / f"support-{seed}.json", record)
    return record


def run_support(run, phase):
    fit, dev, selected, origin = source_roles()
    fit_photo_path = history.frozen(codecs.SOURCE, "fit-bytes.npy")
    photos = np.load(fit_photo_path, mmap_mode="r", allow_pickle=False)
    check_image_hashes(photos, fit)
    base, geometry = codecs.fixed_codec("diff"), codecs.geometry()
    origin["fitting_pixels_sha256"] = history.read_json(codecs.SOURCE/"protocol.json")["sha256"]["fit-bytes.npy"]
    if phase == "primary":
        panel, seen, selection_proof = selection_panel(dev, selected, base, geometry)
        write_result(run / "source-and-prefix-proof.json", {**origin, "selection": selection_proof,
            "selection_artifact_sha256": history.digest_file(coverage.OLD_RUN/"select-prefix.npz")})
        detail = fitting_support(run, PRIMARY_SEED, photos, base, geometry, (panel, seen))
    else:
        earlier = history.read_json(run / f"support-{PRIMARY_SEED}.json")
        if earlier["passes_support"]:
            raise ValueError("The alternate fitting schedule is reserved for a failed qualification")
        detail = fitting_support(run, CHECK_SEED, photos, base, geometry)
    print(phase, "eligible", len(detail["eligible"]), "minimum", REQUIRED,
          "distinct", detail["distinct_adjacent_pairs"], "elapsed", detail["elapsed_s"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("primary", "sensitivity"))
    parser.add_argument("--run", type=Path, default=RUN)
    parser.add_argument("--cpu", type=int, required=True)
    args = parser.parse_args()
    psutil.Process().cpu_affinity([args.cpu])
    history.configure_cpu()
    run_support(args.run, args.phase)
