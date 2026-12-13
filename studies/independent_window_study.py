"""Run the already fixed 192-byte GrayReadout on a separately admitted source."""

import argparse
from datetime import datetime, timezone
from pathlib import Path
import time

import numpy as np
import psutil
import torch
from torch.nn.functional import nll_loss

import external_window_mnist as reference
import independent_window_source as source


WINDOW, TAIL, BATCH = reference.codecs.WINDOW, reference.codecs.OLD, reference.BATCH
TILE, STEPS = 4, 4000
SEEDS, ARMS = reference.SEEDS[:2], reference.ARMS
CODECS, WINDOW_STUDY = reference.codecs, reference.window
DEFAULT_WITNESS = source.RUN.with_name(source.RUN.name + "-audit") / "admission.json"


def dev_schedule(n):
    available = reference.shared_pixels()
    _, inverse, _, _, _, cross, _ = reference.tiled(TILE)
    crossed = cross[inverse.ravel()[available]]
    rng = np.random.default_rng(291171)
    selected = np.sort(np.r_[rng.choice(available[crossed], 36, replace=False),
                            rng.choice(available[~crossed], 108, replace=False)])
    return np.repeat(np.arange(n), len(selected)), np.tile(selected, n)


def save_npz(path, **fields):
    with path.open("xb") as target:
        np.savez_compressed(target, **fields)


def read_npz(path):
    with np.load(path, allow_pickle=False) as record:
        return {key: record[key] for key in record.files}


def record(run):
    item = source.metadata(run / "protocol.json")
    for name in ("source-admission.json", "independent-admission.json"):
        if source.digest(run / name) != item["provenance"][name]:
            raise ValueError(f"The independently signed role manifest changed: {name}")
    if item["vocabulary_sha256"] != source.digest(reference.VOCAB):
        raise ValueError("The frozen difference vocabulary changed")
    return item


def load_panel(run, protocol, stem):
    file = f"{stem}.npz"
    if source.digest(run / file) != protocol["files"][file]:
        raise ValueError(f"A prepared original-target packet changed: {file}")
    return read_npz(run / file)


def prepare(run, witness):
    if (run / "protocol.json").exists():
        raise FileExistsError(run / "protocol.json")
    groups, roles = source.open_roles(run, witness=witness)
    source.write_json(run / "independent-admission.json", source.metadata(witness))
    dictionary = reference.vocab()
    files, accounts, proof = {}, {}, {}
    situations = {"dev": dev_schedule(len(roles["dev"]))}
    for seed in SEEDS:
        schedule = reference.schedule(len(roles["train"]), reference.shared_pixels(), seed)
        situations[f"fit-{seed}"] = tuple(item[:STEPS*BATCH] for item in schedule)
    for panel, (rows, pixels) in situations.items():
        images = groups["dev" if panel == "dev" else "train"]
        boards = {}
        for arm in ARMS:
            data = reference.data_for(images, rows, pixels, TILE, arm, dictionary)
            name = f"{panel}-{arm}.npz"
            save_npz(run / name, **data)
            files[name] = source.digest(run / name)
            accounts[panel + "-" + arm] = CODECS.position_account(data["ids"], data["lengths"], arm)
            boards[arm] = data
        for key in ("rows", "pixels", "cuts", "labels"):
            np.testing.assert_array_equal(boards["raw"][key], boards["diff"][key])
        if panel == "dev":
            flags, future_tests = reference.verify_dev(images, boards, TILE, dictionary)
            flags["class_by_image"] = np.asarray([row["label"] for row in roles["dev"]], dtype=np.uint8)
            assert int(flags["cross"].sum()) == len(roles["dev"])*36
            assert flags["strong"].any()
            save_npz(run / "dev-flags.npz", **flags)
            files["dev-flags.npz"] = source.digest(run / "dev-flags.npz")
            proof = dict(count=len(rows), cross=int(flags["cross"].sum()), strong=int(flags["strong"].sum()),
                         changed_unknown_per_arm=future_tests, dev_every_target_exact_neighbor=True)
        print(panel, len(rows), {key: accounts[key] for key in (panel+"-raw", panel+"-diff")}, flush=True)
    source.write_json(run / "protocol.json", dict(vocabulary_sha256=source.digest(reference.VOCAB),
                        provenance={path: source.digest(run / path) for path in ("source-admission.json", "independent-admission.json")},
                        files=files, accounts=accounts, proof=proof, tile=TILE, window=WINDOW, common_tail=TAIL,
                        batch=BATCH, steps=STEPS, seeds=SEEDS, scopes="frozen independent image-level development"))


def fit(run, seed):
    protocol = record(run)
    dictionary = reference.vocab()
    for arm in ARMS:
        path = run / f"{seed}-{arm}"
        data = load_panel(run, protocol, f"fit-{seed}-{arm}")
        head = reference.GrayReadout(arm, TILE, dictionary, seed)
        path.mkdir()
        torch.save(head.state_dict(), path / "init.pt")
        if arm == "diff":
            initial = torch.load(run / f"{seed}-raw" / "init.pt", weights_only=True)
            for key, parameter in head.state_dict().items():
                torch.testing.assert_close(parameter, initial[key], rtol=0, atol=0)
        optimizer = torch.optim.AdamW(head.parameters(), lr=.001)
        nll, paid, active = [], [], []
        began, begin = datetime.now(timezone.utc).isoformat(), time.perf_counter()
        for step in range(STEPS):
            ids, lengths, cuts, labels = WINDOW_STUDY.tensor_batch(data, step*BATCH)
            optimizer.zero_grad(set_to_none=True)
            loss = nll_loss(head(ids, cuts), labels)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite loss in seed {seed}, {arm}, step {step+1}")
            loss.backward()
            optimizer.step()
            nll.append(loss.item())
            paid.append(ids.numel())
            active.append(int(lengths.sum()))
        assert {int(entry["step"]) for entry in optimizer.state.values()} == {STEPS}
        torch.save(head.state_dict(), path / "model.pt")
        save_npz(path / "trace.npz", nll=np.asarray(nll), paid=np.asarray(paid), active=np.asarray(active))
        source.write_json(path / "fit.json", dict(steps=STEPS, targets=STEPS*BATCH, positions=sum(paid), effective=sum(active),
                          cut_positions=STEPS*BATCH, start_utc=began, elapsed_s=time.perf_counter()-begin,
                          hashes={f: source.digest(path / f) for f in ("init.pt", "model.pt", "trace.npz")}))
        print(seed, arm, STEPS, sum(paid), nll[-1], flush=True)


def score(run):
    protocol = record(run)
    dictionary = reference.vocab()
    boards = {arm: load_panel(run, protocol, f"dev-{arm}") for arm in ARMS}
    flags = load_panel(run, protocol, "dev-flags")
    rows = boards["raw"]["rows"]
    scopes = {"all": np.ones(len(rows), bool), **{k: keep for k, keep in flags.items() if k != "class_by_image"}}
    classes = flags["class_by_image"]
    by_seed, nll_by_seed, counts, stats, scores = {}, {}, {}, {}, {}
    dev_positions = {}
    for seed in SEEDS:
        scores[seed] = {}
        counts[seed] = {}
        for arm in ARMS:
            path = run / f"{seed}-{arm}"
            result = source.metadata(path / "fit.json")
            for file, expected in result["hashes"].items():
                if source.digest(path / file) != expected:
                    raise ValueError(f"Training artifact changed: {path / file}")
            counts[seed][arm] = result
            head = reference.GrayReadout(arm, TILE, dictionary, seed).eval()
            head.load_state_dict(torch.load(path / "model.pt", weights_only=True))
            scored = reference.checked_predictions(boards[arm], head, reference.MODES)
            values = {k: boards[arm][k] for k in ("rows", "cuts", "pixels", "labels")}
            target = path / "scores.npz"
            save_npz(target, **scored, **values)
            scores[seed][arm] = scored
            actual = int(scored["shape_full"].prod(1).sum())
            assert actual == dev_positions.setdefault(arm, actual)
            by_seed[f"{seed}-{arm}"] = source.digest(target)
            print(seed, arm, actual, float(scored["full"].mean()), flush=True)
        raw, diff = (scores[seed][arm] for arm in ARMS)
        stats[seed] = comparison(raw, diff, rows, scopes, classes)
        nll_by_seed[seed] = {key: dict(n=len(rows[keep]), raw=float(raw["full"][keep].mean(dtype=np.float64)),
                            diff=float(diff["full"][keep].mean(dtype=np.float64))) for key, keep in scopes.items() if keep.any()}
    pooled = {arm: {key: np.mean([scores[seed][arm][key] for seed in SEEDS], axis=0, dtype=np.float64)
                    for key in reference.MODES} for arm in ARMS}
    aggregate = comparison(pooled["raw"], pooled["diff"], rows, scopes, classes)
    gate = dict(noninferior={scope: all(item[scope]["diff-minus-raw"]["one_sided_upper_95"] <= .01
                for item in (*stats.values(),aggregate)) for scope in ("all", "cross", "strong")},
                useful_older_history=all(item["cross"]["raw-near-minus-full"]["one_sided_lower_95"] > 0
                for item in (*stats.values(),aggregate)), smaller_dev=dev_positions["diff"] < dev_positions["raw"],
                smaller_train=all(d["diff"]["positions"] < d["raw"]["positions"] for d in counts.values()))
    source.write_json(run / "report.json", dict(seeds=stats, seed_mean=aggregate, seed_nll=nll_by_seed, gate=gate,
                        training=counts, scores_sha256=by_seed, actual_dev_positions=dev_positions,
                        original_dev_targets=len(rows), cut_positions=len(rows), fixed_budget=STEPS))
    print(gate, aggregate["cross"], flush=True)


def comparison(raw, diff, rows, scopes, classes):
    return {name: {"targets": int(keep.sum()), "images": len(np.unique(rows[keep])),
                  **{key: WINDOW_STUDY.subset_delta(left, right, rows, keep, classes) for key,(left,right) in
                     {"diff-minus-raw": (diff["full"], raw["full"]), "raw-near-minus-full": (raw["near96"], raw["full"]),
                      "diff-near-minus-full": (diff["near96"], diff["full"]), "raw-drop-above": (raw["drop_above"], raw["full"]),
                      "diff-drop-above": (diff["drop_above"],diff["full"])}.items()}}
            for name, keep in scopes.items() if keep.any()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare","fit","score"))
    parser.add_argument("--run", type=Path, default=source.RUN)
    parser.add_argument("--witness", type=Path, default=DEFAULT_WITNESS)
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument("--cpu", type=int)
    args = parser.parse_args()
    if args.cpu is not None:
        psutil.Process().cpu_affinity([args.cpu])
    reference.history.configure_cpu()
    torch.use_deterministic_algorithms(True)
    if args.stage == "prepare":
        prepare(args.run, args.witness)
    elif args.stage == "fit":
        if args.seed is None:
            parser.error("Fit requires a registered seed")
        fit(args.run, args.seed)
    else:
        score(args.run)
