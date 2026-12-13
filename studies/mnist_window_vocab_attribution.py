"""Separate fixed-window left differences, BPE, and vocabulary transfer on MNIST."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
from tokenizers import Tokenizer, models
from torch.nn.functional import nll_loss

import external_window_mnist as base


RUN = Path("tmp/2026-11-30-mnist-vocab-attribution")
PRIOR = base.RUN
TILE, SEEDS, BATCH = 4, base.SEEDS, base.BATCH
ARMS, NEW = ("raw", "left", "cifar", "mnist"), ("left", "mnist")
PRICE_GATE, COVERAGE_GATE = .01, .05
CHECKS, CAUSAL = base.STEPS, base.MECHANISM_STEPS
history, codecs, window = base.history, base.codecs, base.window
SCOPES = ("all", "cross", "strong", "visible_old_ink", "visible_near_ink")


def native_codec(tokenizer, rules):
    model = json.loads(tokenizer.to_str())["model"]
    if len(model["merges"]) != rules:
        raise ValueError(f"Expected {rules} lexicon merges")
    remap, words = codecs.vq.token_table(tokenizer, codecs.vq.RESIDUAL_FIRST, codecs.vq.RESIDUAL_MERGE)
    if len(words) != 256+rules or any(words[codecs.vq.RESIDUAL_FIRST+i] != bytes([i]) for i in range(256)):
        raise ValueError("A learned vocabulary lost a fundamental byte or a registered merge")
    return codecs.Codec(tokenizer, remap, words)


def singleton():
    alphabet = {chr(256+i): i for i in range(256)}
    tokenizer = Tokenizer(models.BPE(vocab=alphabet, merges=[]))
    remap = np.arange(256, dtype=np.uint16)+codecs.vq.RESIDUAL_FIRST
    words = {int(token): bytes([value]) for value, token in enumerate(remap)}
    return codecs.Codec(tokenizer, remap, words)


def get_codec(run, arm):
    if arm == "raw":
        return None
    if arm == "cifar":
        return base.vocab()
    if arm == "left":
        return singleton()
    lock = history.read_json(run/"gate.json")
    path = run/"mnist-bpe.json"
    if history.digest_file(path) != lock["local_vocabulary_sha256"]:
        raise ValueError("The learned MNIST vocabulary changed after the cost gate")
    return native_codec(Tokenizer.from_file(str(path)), 1024)


def prior_data(role, arm):
    return base.locked(PRIOR, f"{TILE}-{role}-{'raw' if arm=='raw' else 'diff'}.npz")


def stat_group(run, role, arm):
    if arm in ("raw", "cifar"):
        return prior_data(role, arm)
    path = run/f"{role}-{arm}.npz"
    if history.digest_file(path) != history.read_json(run/"gate.json")["packet_sha256"][path.name]:
        raise ValueError(f"An encoded packet changed: {path}")
    return history.read_pack(path)


def encode(raw, arm, dictionary, geometry):
    observed = raw["ids"].astype(np.uint8)
    if not np.array_equal(observed.astype(np.uint16), raw["ids"]) or (raw["lengths"]!=codecs.WINDOW).any():
        raise ValueError("A raw input no longer holds exactly the observed original byte span")
    ids, lengths = base.encode(observed, raw["cuts"], "diff", dictionary, geometry)
    result = {**raw, "ids": ids, "lengths": lengths}
    if arm == "left":
        np.testing.assert_array_equal(lengths, raw["lengths"])
    return result


def input_future_proof(data, arm, dictionary, geometry, image):
    cuts = data["cuts"]
    picks = np.concatenate([np.flatnonzero(cuts%TILE**2 == offset)[:8] for offset in range(TILE**2)])
    at = cuts[picks]
    original = image[data["rows"][picks]]
    selected = np.arange(base.PIXELS)[None, :]
    outside = (selected < at[:, None]-codecs.WINDOW) | (selected >= at[:, None])
    shuffled = original ^ np.where(outside, 255, 0).astype(np.uint8)
    np.testing.assert_array_equal(shuffled[np.arange(len(picks)), at], 255-data["labels"][picks])
    seen = base.visible(shuffled, np.arange(len(picks)), at)
    recut, lengths = base.encode(seen, at, "raw" if arm=="raw" else "diff", dictionary, geometry)
    np.testing.assert_array_equal(lengths, data["lengths"][picks])
    np.testing.assert_array_equal(recut, data["ids"][picks, :recut.shape[1]])
    return len(picks)


def merge_stats(data, raw, dictionary):
    ids, lengths = data["ids"], data["lengths"]
    words = {} if dictionary is None else dictionary.words
    table = np.zeros((codecs.PAD+1,), dtype=np.int16)
    table[:256] = 1
    for token, word in words.items():
        table[token] = len(word)
    pieces = table[ids]
    ends = np.cumsum(pieces, axis=1, dtype=np.int16)
    np.testing.assert_array_equal(ends[:, -1], codecs.WINDOW)
    starts = ends-pieces
    older = (np.arange(ids.shape[1])[None, :] < lengths[:, None]-codecs.OLD)
    merged = older & (pieces > 1)
    if not (ends[older] <= codecs.OLD).all():
        raise ValueError("A shared dictionary merge reached into the original-byte tail")
    raw_old = raw["ids"][:, :codecs.OLD] != 0
    foreground = np.pad(np.cumsum(raw_old, axis=1, dtype=np.int16), ((0, 0), (1, 0)))
    touched = (np.take_along_axis(foreground, ends.clip(0, codecs.OLD), axis=1) -
               np.take_along_axis(foreground, starts.clip(0, codecs.OLD), axis=1))
    owner_position = codecs.WINDOW - base.SIDE*TILE + TILE*(TILE-1)
    upper_in_merge = ((starts <= owner_position) & (ends > owner_position) & merged).any(1)
    merged_ids, counts = np.unique(ids[merged], return_counts=True)
    census = {words[token].hex(): int(n) for token, n in zip(merged_ids, counts, strict=True)}
    return {"old_merges": merged.sum(1), "foreground_inside_merge": np.where(merged, touched, 0).sum(1),
            "foreground_total": raw_old.sum(1), "top_older_owner_merged": upper_in_merge,
            "serialized_old_positions": lengths-codecs.OLD}, census


def select_scopes(flags, count):
    return {"all": np.ones(count, dtype=bool), **{scope: flags[scope] for scope in SCOPES if scope!="all"}}


def scope_cost(data, raw, dictionary, flags):
    lengths = data["lengths"]
    paid = np.repeat(lengths.reshape(-1, BATCH).max(1), BATCH)
    physical = codecs.position_account(data["ids"], lengths, "raw" if dictionary is None else "diff")
    stats, words = merge_stats(data, raw, dictionary)
    scope_result = {}
    for name, keep in select_scopes(flags, len(lengths)).items():
        fg = int(stats["foreground_total"][keep].sum())
        hits = int(stats["foreground_inside_merge"][keep].sum())
        cross = keep & flags["cross"]
        used_upper = int(stats["top_older_owner_merged"][cross].sum())
        scope_result[name] = {"targets": int(keep.sum()), "images": len(np.unique(data["rows"][keep])),
                              "active": int(lengths[keep].sum()), "actual_padded": int(paid[keep].sum()),
                              "foreground_bytes": fg, "foreground_inside_merge": hits,
                              "foreground_coverage": hits/fg if fg else None,
                              "older_cross_upper_total": int(cross.sum()), "older_cross_upper_merged": used_upper,
                              "older_cross_upper_coverage": used_upper/int(cross.sum()) if cross.any() else None,
                              "merged_occurrences": int(stats["old_merges"][keep].sum())}
    if scope_result["all"]["actual_padded"] != physical["actual_padded"]:
        raise ValueError("The per-target allocation no longer sums to the actual batch shapes")
    return {"cost": physical, "scopes": scope_result}, words


def gate(left, right, raw):
    price, cover = {}, {}
    for name in ("all", "visible_old_ink", "strong"):
        price[name] = (left[name]["actual_padded"]-right[name]["actual_padded"])/raw[name]["actual_padded"]
    for scope in ("all", "visible_old_ink", "strong", "cross"):
        a, b = left[scope], right[scope]
        for field in ("foreground_coverage", "older_cross_upper_coverage"):
            if a[field] is not None and b[field] is not None:
                cover[f"{scope}-{field}"] = a[field]-b[field]
    return {"enough": max(map(abs, price.values()))>=PRICE_GATE or max(map(abs, cover.values()))>=COVERAGE_GATE,
            "position_difference_in_raw_fraction": price, "coverage_difference": cover,
            "position_gate": PRICE_GATE, "coverage_gate": COVERAGE_GATE}


def semantic_report(cif, mni):
    first, second = set(cif), set(mni)
    common = first & second
    return {"common_distinct": len(common), "cifar_exclusive_distinct": len(first-common),
            "mnist_exclusive_distinct": len(second-common),
            **{name: {"all_occurrences": sum(book.values()), "common_occurrences": sum(book[w] for w in common),
                      "all_zero_occurrences": sum(n for w,n in book.items() if not any(bytes.fromhex(w))),
                      "contains_nonzero_delta": sum(n for w,n in book.items() if any(bytes.fromhex(w)))}
               for name, book in (("cifar",cif),("mnist",mni))}}


def prepare(run):
    order, *_coordinates, geometry = base.tiled(TILE)
    sample = prior_data("fit-291171", "raw")
    fit_old = codecs.transform(sample["ids"][:, :codecs.OLD].astype(np.uint8), sample["cuts"], *geometry)
    history.event("mnist_vocab.train_vocab", windows=len(fit_old), old_bytes=fit_old.size)
    local = run/"mnist-bpe.json"
    tok = codecs.vq.fit_vocab(fit_old, local)
    dictionaries = {"raw": None, "left": singleton(), "cifar": base.vocab(), "mnist": native_codec(tok, 1024)}
    encoded, prices, usage = {}, {}, {}
    flags = base.locked(PRIOR, f"dev-flags-{TILE}.npz")
    raw = prior_data("dev", "raw")
    source, _identity = base.images_and_roles(base.SOURCE)
    scanned_dev = source["dev"][:, order]
    proof = {}
    for arm in ARMS:
        codec = dictionaries[arm]
        p = prior_data("dev", arm) if arm in ("raw", "cifar") else encode(raw, arm, codec, geometry)
        for key in ("rows", "pixels", "cuts", "labels"):
            np.testing.assert_array_equal(p[key], raw[key])
        proof[arm] = input_future_proof(p, arm, codec, geometry, scanned_dev)
        prices[arm], usage[arm] = scope_cost(p, raw, codec, flags)
        if arm in NEW:
            path = run/f"dev-{arm}.npz"
            np.savez_compressed(path, **p)
            encoded[path.name] = history.digest_file(path)
        history.event("mnist_vocab.packet", role="dev", arm=arm,
                      positions=prices[arm]["cost"]["actual_padded"], windows=len(p["rows"]))
    thresholds = {
        "cifar_vs_left": gate(prices["cifar"]["scopes"], prices["left"]["scopes"], prices["raw"]["scopes"]),
        "mnist_vs_cifar": gate(prices["mnist"]["scopes"], prices["cifar"]["scopes"], prices["raw"]["scopes"]),
    }
    admitted = [arm for arm, comparison in zip(NEW, thresholds.values(), strict=True) if comparison["enough"]]
    for arm in admitted:
        for seed in SEEDS:
            role = f"fit-{seed}"
            data = prior_data(role, "raw")
            p = encode(data, arm, dictionaries[arm], geometry)
            path = run/f"{role}-{arm}.npz"
            np.savez_compressed(path, **p)
            encoded[path.name] = history.digest_file(path)
            history.event("mnist_vocab.packet", role=role, arm=arm,
                          positions=codecs.position_account(p["ids"], p["lengths"],"diff")["actual_padded"],
                          windows=len(p["rows"]))
    old_vocabulary_sha = history.digest_file(base.VOCAB)
    history.save_json(run/"price.json", {"arms": prices, "expanded_merge_words": semantic_report(usage["cifar"],usage["mnist"]),
                      "word_counts_by_expansion": usage, "future_mutation_matches": proof,
                      "fit_windows_for_vocabulary": len(fit_old),
                      "shared_tokenizer_file_bytes": {"cifar": base.VOCAB.stat().st_size,
                                                       "mnist": local.stat().st_size},
                      "cut_metadata_bytes_per_target": 8})
    history.save_json(run/"gate.json", {"compared": thresholds, "admitted": admitted,
                      "local_vocabulary_sha256": history.digest_file(local),
                      "cifar_vocabulary_sha256": old_vocabulary_sha,
                      "vocabulary_train_role": "4-fit-291171-raw", "packet_sha256": encoded})
    history.event("mnist_vocab.locked_gate", comparisons=thresholds, admitted=admitted)


def folder(run, seed, arm):
    if arm in ("raw", "cifar"):
        return PRIOR/f"{TILE}-{seed}-{'raw' if arm=='raw' else 'diff'}"
    return run/f"{seed}-{arm}"


def model_for(run, arm, seed):
    return base.GrayReadout("raw" if arm=="raw" else "diff", TILE, get_codec(run, arm), seed)


def fit_all(run):
    lock = history.read_json(run/"gate.json")
    for arm in lock["admitted"]:
        for seed in SEEDS:
            out = folder(run, seed, arm)
            out.mkdir()
            p = stat_group(run, f"fit-{seed}", arm)
            model = model_for(run, arm, seed)
            initial = torch.load(folder(run,seed,"raw")/"step-0.pt", weights_only=True)
            for key, value in model.state_dict().items():
                torch.testing.assert_close(value,initial[key],atol=0,rtol=0)
            torch.save(model.state_dict(),out/"step-0.pt")
            optimizer = torch.optim.AdamW(model.parameters(),lr=.001)
            paid, active, checkpoints = 0, 0, {}
            start = time.monotonic()
            for step in range(1, CHECKS[-1]+1):
                ids,lengths,cuts,labels = window.tensor_batch(p,(step-1)*BATCH)
                optimizer.zero_grad(set_to_none=True)
                loss = nll_loss(model(ids,cuts),labels)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Nonfinite fit NLL at step {step}")
                loss.backward()
                optimizer.step()
                paid += ids.numel()
                active += int(lengths.sum())
                if step in CHECKS:
                    torch.save(model.state_dict(),out/f"step-{step}.pt")
                    checkpoints[step] = {"positions": paid,"active": active,"targets": step*BATCH,
                                         "seconds": time.monotonic()-start}
                    history.event("mnist_vocab.fit",arm=arm,seed=seed,step=step,**checkpoints[step])
            history.save_json(out/"fit.json",checkpoints)


def score(run, arm, seed, step):
    return history.read_pack(folder(run,seed,arm)/f"eval-{step}.npz")


def compare_scores(first, second, rows, scopes, classes):
    return {name: window.subset_delta(first, second, rows, keep, classes) for name, keep in scopes.items()}


def reports(run):
    lock = history.read_json(run/"gate.json")
    arms = ["raw", "cifar", *lock["admitted"]]
    rows = prior_data("dev","raw")["rows"]
    scopes = select_scopes(base.locked(PRIOR,f"dev-flags-{TILE}.npz"),len(rows))
    classes = np.zeros(int(rows.max())+1,dtype=np.int64)
    comparisons = [(a,b) for a,b in (("cifar","raw"),("left","raw"),("cifar","left"),
                   ("mnist","left"),("mnist","cifar"),("mnist","raw")) if a in arms and b in arms]
    results = {}
    for step in CHECKS:
        results[step] = {}
        for seed in SEEDS:
            scores = {arm: score(run,arm,seed,step) for arm in arms}
            item = {"by_arm": {}, "contrasts":{}}
            for arm, value in scores.items():
                item["by_arm"][arm] = {"raw_byte_mean":{k:float(value["full"][m].mean(dtype=np.float64))
                                                       for k,m in scopes.items()},
                                      "actual_padded":int(value["shape_full"].prod(1).sum())}
                if step in CAUSAL:
                    for mode in base.MODES[1:]:
                        item["by_arm"][arm][mode] = compare_scores(value[mode],value["full"],rows,scopes,classes)
            for a,b in comparisons:
                item["contrasts"][f"{a}-{b}"] = compare_scores(scores[a]["full"],scores[b]["full"],rows,scopes,classes)
            results[step][seed] = item
    history.save_json(run/"quality.json",{"scopes":{k:int(v.sum()) for k,v in scopes.items()},"reports":results})


def evaluate(run):
    lock = history.read_json(run/"gate.json")
    cross = base.locked(PRIOR,f"dev-flags-{TILE}.npz")["cross"]
    for arm in lock["admitted"]:
        data = stat_group(run,"dev",arm)
        for seed in SEEDS:
            model = model_for(run,arm,seed).eval()
            for step in CHECKS:
                start = time.monotonic()
                out = folder(run,seed,arm)
                model.load_state_dict(torch.load(out/f"step-{step}.pt",weights_only=True))
                modes = base.MODES if step in CAUSAL else ("full",)
                result = base.checked_predictions(data,model,modes)
                if step in CAUSAL:
                    np.testing.assert_allclose(result["drop_above"][~cross],result["full"][~cross],atol=1e-5,rtol=0)
                np.savez_compressed(out/f"eval-{step}.npz",**result)
                history.event("mnist_vocab.score",arm=arm,seed=seed,step=step,seconds=time.monotonic()-start)
    reports(run)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    stages = {"prepare": prepare, "fit": fit_all, "score": evaluate}
    parser.add_argument("stage",choices=stages)
    parser.add_argument("--run",type=Path,default=RUN)
    args = parser.parse_args()
    history.configure_cpu()
    stages[args.stage](args.run)


if __name__=="__main__":
    main()
