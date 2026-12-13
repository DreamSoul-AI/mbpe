"""Score the frozen KMNIST factorial on the primary and disjoint-cut panels."""

import argparse
from pathlib import Path

import numpy as np
import psutil
import torch

import independent_window_source as source
import kmnist_window_factor as factor


MODES = factor.REFERENCE.MODES
CONTRASTS = {
    "difference_at_fixed_word_count": ("left", "raw"),
    "direct_merging": ("direct", "raw"),
    "difference_merging": ("diff", "left"),
    "difference_bpe_vs_direct_bpe": ("diff", "direct"),
    "difference_bpe_vs_raw": ("diff", "raw"),
}


def score_paths(run, protocol, seed, arm):
    if arm not in factor.NEW:
        return tuple(factor.old_file(protocol, seed, arm, name) for name in ("model.pt", "fit.json", "scores.npz"))
    path = run / f"{seed}-{arm}"
    details = source.metadata(path / "fit.json")
    for name, expected in details["hashes"].items():
        factor.checked_file(path, name, expected)
    if details["steps"] != factor.STEPS or details["targets"] != factor.STEPS*factor.BATCH:
        raise ValueError(f"Training had the wrong budget: {path}")
    return path / "model.pt", path / "fit.json", None


def boards_for(run, protocol, panel, codecs):
    if panel == "primary":
        boards = {arm: factor.load_panel(run, protocol, "dev", arm) for arm in factor.ARMS}
        flags = factor.prior.load_panel(factor.OLDER, factor.prior.record(factor.OLDER), "dev-flags")
        return boards, flags, {}
    archive = source.metadata(factor.OLDER / "artifact-sha256.json")
    root = factor.OLDER / "dense-cuts"

    def archived(name):
        path = root / f"{name}.npz"
        return factor.prior.read_npz(factor.checked_file(Path("."), path, archive[path.as_posix()]))

    boards = {arm: archived(arm) for arm in ("raw", "diff")}
    raw = boards["raw"]
    geometry = factor.REFERENCE.tiled(factor.TILE)[-1]
    for arm in factor.NEW:
        board = factor.rebuild(raw, arm, codecs[arm], geometry)
        factor.verify_spans(board, raw["ids"], arm, codecs[arm], geometry)
        factor.prior.save_npz(run / f"dense-{arm}.npz", **board)
        boards[arm] = board
    main = factor.load_panel(run, protocol, "dev", "raw")
    assert np.intersect1d(main["pixels"], raw["pixels"]).size == 0
    assert np.array_equal(np.unique(main["rows"]), np.unique(raw["rows"]))
    return boards, archived("flags"), {f"{seed}-{arm}": archived(f"{seed}-{arm}")
                                         for seed in factor.SEEDS for arm in ("raw", "diff")}


def scopes_for(flags, rows):
    return {
        "all": np.ones(len(rows), dtype=bool), "cross": flags["cross"], "strong": flags["strong"],
        "other": ~flags["cross"], "cross_not_strong": flags["cross"] & ~flags["strong"],
        "older_foreground": flags["visible_old_ink"], "near_foreground": flags["visible_near_ink"],
        "neither_foreground": ~(flags["visible_old_ink"] | flags["visible_near_ink"]),
    }


def summarize(scores, rows, classes, scopes, accounts):
    def paired(left, right):
        return factor.prior.WINDOW_STUDY.subset_delta(left, right, rows, mask, classes)

    output = {}
    for scope, mask in scopes.items():
        if not mask.any():
            continue
        values = {arm: record["full"].astype(np.float64) for arm, record in scores.items()}
        item = {"targets": int(mask.sum()), "images": int(np.unique(rows[mask]).size),
                "mean_nll": {arm: float(loss[mask].mean()) for arm, loss in values.items()},
                "word_positions": {arm: int(cost["padded"][mask].sum()) for arm, cost in accounts.items()},
                "active_word_positions": {arm: int(cost["active"][mask].sum()) for arm, cost in accounts.items()},
                "contrasts": {key: paired(values[left], values[right])
                              for key, (left, right) in CONTRASTS.items()},
                "history": {arm: {mode: paired(scores[arm][mode], values[arm]) for mode in MODES if mode != "full"}
                            for arm in factor.ARMS}}
        item["contrasts"]["interaction"] = paired(values["diff"]-values["left"], values["direct"]-values["raw"])
        output[scope] = item
    return output


def score(run, panel):
    protocol = factor.protocol_for(run)
    codecs = factor.dictionaries()
    boards, flags, archived = boards_for(run, protocol, panel, codecs)
    raw = boards["raw"]
    scopes = scopes_for(flags, raw["rows"])
    scores, positions, receipts, timing = {}, {}, {}, {}
    for seed in factor.SEEDS:
        scores[seed], timing[seed] = {}, {}
        for arm in factor.ARMS:
            board = boards[arm]
            model_path, fit_path, old_score = score_paths(run, protocol, seed, arm)
            key = f"{seed}-{arm}"
            if arm in factor.NEW:
                head = factor.model_for(arm, seed, codecs[arm]).eval()
                head.load_state_dict(torch.load(model_path, weights_only=True))
                result = factor.REFERENCE.checked_predictions(board, head, MODES)
                old_score = run / f"{panel}-{key}.npz"
                factor.prior.save_npz(old_score, **result, **{k: board[k] for k in factor.KEYS})
            result = archived[key] if key in archived else factor.prior.read_npz(old_score)
            for name in factor.KEYS:
                np.testing.assert_array_equal(result[name], board[name])
                np.testing.assert_array_equal(result[name], raw[name])
            true_width = board["lengths"].reshape(-1, factor.BATCH).max(1)
            np.testing.assert_array_equal(result["shape_full"][:, 1], true_width)
            assert np.all(result["shape_full"][:, 0] == factor.BATCH)
            assert all(np.isfinite(result[mode]).all() for mode in MODES)
            np.testing.assert_allclose(result["full"][~flags["cross"]], result["drop_above"][~flags["cross"]],
                                       rtol=0, atol=1e-5)
            positions[arm] = {"active": board["lengths"], "padded": np.repeat(true_width, factor.BATCH)}
            if key in archived:
                old_score = factor.OLDER / "dense-cuts" / f"{key}.npz"
            receipts[key] = {"weights_sha256": source.digest(model_path), "score_sha256": source.digest(old_score)}
            scores[seed][arm] = result
            timing[seed][arm] = source.metadata(fit_path)
            print(panel, key, int(positions[arm]["padded"].sum()), float(result["full"].mean()), flush=True)
    grouped = {seed: summarize(result, raw["rows"], flags["class_by_image"], scopes, positions)
               for seed, result in scores.items()}
    pooled = {arm: {key: np.mean([scores[seed][arm][key] for seed in factor.SEEDS], axis=0, dtype=np.float64)
                    for key in MODES} for arm in factor.ARMS}
    mean = summarize(pooled, raw["rows"], flags["class_by_image"], scopes, positions)
    gate = {key: {scope: all(board[scope]["contrasts"][key]["one_sided_upper_95"] <= .01
                             for board in (*grouped.values(), mean))
                  for scope in ("all", "cross", "strong")} for key in CONTRASTS}
    source.write_json(run / f"{panel}-report.json", {
        "panel": panel, "results": grouped, "seed_mean": mean, "noninferiority_margin": .01,
        "noninferiority_all_seeds_and_pooled": gate, "checkpoints_scores": receipts,
        "training": timing, "public_cut_words": len(raw["rows"]), "bf16_bytes_per_word_position": 384,
    })
    print(panel, gate, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", choices=("primary", "dense"))
    parser.add_argument("--cpu", type=int, required=True)
    parser.add_argument("--run", type=Path, default=factor.RUN)
    args = parser.parse_args()
    psutil.Process().cpu_affinity([args.cpu])
    factor.REFERENCE.history.configure_cpu()
    torch.use_deterministic_algorithms(True)
    score(args.run, args.panel)


if __name__ == "__main__":
    main()
