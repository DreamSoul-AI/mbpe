"""Measure exact RGB prefix positions for direct BPE and local VQ with residuals."""

import argparse
from datetime import datetime, timezone
from pathlib import Path
import json
import os
import time

import numpy as np
import psutil
from sklearn.cluster import MiniBatchKMeans
from threadpoolctl import threadpool_limits
from tokenizers import Tokenizer, models, trainers

from cifar10_rgb_bpe_pilot import ALPHABET, image_sha, load_images
from rgb_capacity_study import digest_file, read_json, resource_receipt, save_json


BYTE_CLASSES, BLOCK, GRID, BATCH = 256, 12, 3072, 8
BUDGET, CODE_FIRST, RESIDUAL_FIRST, ZERO_FIRST, RESIDUAL_MERGE = 1024, 1280, 1536, 1792, 1804
BOS, PAD = 2828, 2829
ARMS = ("raw", "old", "vq-dense", "vq-zero", "vq-bpe")
SOURCE = Path("tmp/2026-11-29-cifar10-bpe-coordination/run-01")
OLD_RUN = Path("tmp/2026-11-29-pixel-vq-compare")
FOLD_SHA = "4eefc30a431687d4ef367ee92cfac70503ac9da74c1dca50490b9207d7ecdd37"
TRANSLATION = {i: ord(c) for i, c in enumerate(ALPHABET)}


def event(kind, **details):
    print(json.dumps({"event": kind, "time_utc": datetime.now(timezone.utc).isoformat(), **details}), flush=True)


def text_for(values):
    return bytes(values).decode("latin1").translate(TRANSLATION)


def scan(images):
    return images.transpose(0, 2, 3, 1).reshape(-1, 16, 2, 16, 2, 3).transpose(0, 1, 3, 2, 4, 5).reshape(-1, GRID)


def unscan(row):
    return np.asarray(row).reshape(16, 16, 2, 2, 3).transpose(0, 2, 1, 3, 4).reshape(32, 32, 3).transpose(2, 0, 1)


def nearest(blocks, book):
    # Integer distance after rounding, with deterministic tie breaking by code ID.
    vectors = blocks.astype(np.int32).reshape(-1, BLOCK)
    centers = book.astype(np.int32)
    base = np.square(centers).sum(axis=1, dtype=np.int32)
    codes = [np.argmin(base[None, :] - 2 * (batch @ centers.T), axis=1)
             for batch in np.array_split(vectors, max(1, (len(vectors)+4095)//4096))]
    return np.concatenate(codes).astype(np.uint16).reshape(blocks.shape[:-1])


def fit_vocab(rows, path, *, budget=BUDGET):
    tokenizer = Tokenizer(models.BPE())
    trainer = trainers.BpeTrainer(vocab_size=BYTE_CLASSES+budget, min_frequency=2,
                                  initial_alphabet=ALPHABET, show_progress=False)
    tokenizer.train_from_iterator(map(text_for, rows), length=len(rows), trainer=trainer)
    tokenizer.save(str(path))
    return tokenizer


def token_table(tokenizer, base, merge):
    remap = []
    words = {}
    next_merge = merge
    for token, _ in sorted(tokenizer.get_vocab().items(), key=lambda entry: entry[1]):
        content = bytes(ord(c)-256 for c in token)
        if len(content)==1:
            assigned = base+content[0]
        else:
            assigned = next_merge
            next_merge += 1
        words[assigned] = content
        remap.append(assigned)
    if len(words) != BYTE_CLASSES+BUDGET or len(set(remap)) != len(remap):
        raise ValueError("Expected 256 exact base bytes and 1,024 distinct merges")
    return np.array(remap, dtype=np.uint16), words


def make_schedule(pixels, classes):
    rng = np.random.default_rng(291148)
    answer = {"classes": classes}
    for panel in ("fit", "dev", "offset"):
        stream = pixels["fit" if panel=="fit" else "dev"]
        if panel == "offset":
            cuts = rng.integers(0, GRID//BLOCK, size=(len(stream), BLOCK))*BLOCK+np.arange(BLOCK)
            original = answer["dev_cuts"].reshape(-1)
            seen = set(zip(answer["dev_rows"].tolist(), original.tolist()))
            for row in range(len(stream)):
                for offset in range(BLOCK):
                    while (row, int(cuts[row, offset])) in seen:
                        cuts[row, offset] = (cuts[row, offset]+BLOCK)%GRID
        else:
            bins = np.linspace(0, GRID, 9, dtype=int)
            cuts = rng.integers(bins[:-1], bins[1:], size=(len(stream), 8))
        rows = np.repeat(np.arange(len(stream)), cuts.shape[1])
        cuts = cuts.ravel()
        move = rng.permutation(len(rows))
        rows, cuts = rows[move], cuts[move]
        answer.update({f"{panel}_rows": rows, f"{panel}_cuts": cuts, f"{panel}_labels": stream[rows, cuts]})
    return answer


def zero_packets(row):
    result = []
    count = 0
    for value in row:
        if value == 0:
            count += 1
        else:
            if count:
                result.append(ZERO_FIRST+count-1)
                count = 0
            result.append(RESIDUAL_FIRST+int(value))
    if count:
        result.append(ZERO_FIRST+count-1)
    return result


def bpe_encode(tokenizer, remap, rows):
    output = []
    for start in range(0, len(rows), 4096):
        entries = tokenizer.encode_batch(list(map(text_for, rows[start:start+4096])), add_special_tokens=False)
        output.extend(remap[entry.ids] for entry in entries)
    return output


class ExactVq:
    def __init__(self, book, residual_words):
        self.book = book
        self.residuals = {RESIDUAL_FIRST+i: bytes([i]) for i in range(256)}
        self.residuals.update({ZERO_FIRST+i: bytes(i+1) for i in range(BLOCK)})
        self.residuals.update(residual_words)

    def decode(self, ids):
        # Code IDs delimit calibrated complete blocks. A final raw suffix can contain fewer than 12 bytes.
        data = bytearray()
        i = 0
        while i < len(ids) and CODE_FIRST <= ids[i] < RESIDUAL_FIRST:
            center = self.book[ids[i]-CODE_FIRST]
            i += 1
            delta = bytearray()
            while len(delta) < BLOCK and i < len(ids) and ids[i] in self.residuals:
                delta.extend(self.residuals[ids[i]])
                i += 1
            if len(delta) != BLOCK:
                raise ValueError("Missing or excess VQ residual values")
            data.extend((a+int(b))&255 for a,b in zip(delta, center, strict=True))
        if len(ids)-i >= BLOCK or any(t<0 or t>=BYTE_CLASSES for t in ids[i:]):
            raise ValueError("Invalid incomplete block or misplaced reserved ID")
        data.extend(int(value) for value in ids[i:])
        return bytes(data)


def block_stream(codes, residuals, arm, tokenizer, remap):
    rows = residuals.reshape(-1, BLOCK)
    if arm == "vq-dense":
        values = rows.astype(np.uint16)+RESIDUAL_FIRST
    elif arm == "vq-zero":
        values = list(map(zero_packets, rows))
    else:
        values = bpe_encode(tokenizer, remap, rows)
    return [np.concatenate((np.array([CODE_FIRST+int(word)],dtype=np.uint16),np.asarray(group,dtype=np.uint16)))
            for word, group in zip(codes.ravel(), values, strict=True)]


def allocate(tokens):
    lengths = np.array([len(row)+1 for row in tokens], dtype=np.uint16)
    ids = np.full((len(tokens), int(lengths.max())), PAD, dtype=np.uint16)
    ids[:, 0] = BOS
    for row, part in enumerate(tokens):
        ids[row, 1:lengths[row]] = part
    return ids, lengths


def summarize(lengths, count_matrix, cuts=None):
    actual = lengths.reshape(-1, BATCH)
    padded = int(actual.max(axis=1).sum()*BATCH)
    active = int(lengths.sum())
    columns = ("raw_tokens", "code_tokens", "residual_literals", "residual_merges", "zero_run_tokens")
    tally = {name: int(total) for name, total in zip(columns, count_matrix.sum(axis=0), strict=True)}
    if sum(tally.values())+len(lengths)!=active:
        raise ValueError("Unaccounted active input positions")
    summary = {**tally, "targets": len(lengths), "bos": len(lengths), "padding": padded-active,
               "actual_padded": padded, "actual_effective": active, "padded_activation_bytes": padded*384}
    if cuts is not None:
        summary["offset_mean_content"] = [(float(lengths[cuts%BLOCK == offset].mean())-1)
                                           if np.any(cuts%BLOCK == offset) else None for offset in range(BLOCK)]
    return summary


def encoder_output_stats(tokens):
    matrix = np.empty((len(tokens), 5), dtype=np.int32)
    for index, row in enumerate(tokens):
        ids = np.asarray(row)
        counts = np.searchsorted((CODE_FIRST, RESIDUAL_FIRST, ZERO_FIRST, RESIDUAL_MERGE), ids, side="right")
        tally = np.bincount(counts, minlength=5)
        matrix[index] = tally[[0,1,2,4,3]]
    return matrix


def freeze(run):
    started = time.perf_counter()
    event("vq_pixel.freeze_started")
    if digest_file(SOURCE/"split.json")!=FOLD_SHA:
        raise ValueError("Different image fold from RGB and ViT/VQ studies")
    fit, fit_meta = load_images(SOURCE, "learn")
    dev, dev_meta = load_images(SOURCE, "holdout")
    if len({m["sha256"] for m in fit_meta+dev_meta})!=2000:
        raise ValueError("Fit and development roles overlap")
    pixels = {"fit": scan(fit), "dev": scan(dev)}
    blocks = {role: values.reshape(-1, GRID//BLOCK, BLOCK) for role, values in pixels.items()}
    run.mkdir(parents=True)
    rng = np.random.default_rng(291147)
    observations = blocks["fit"].reshape(-1, BLOCK)
    sample = observations[rng.choice(len(observations), 24000, replace=False)]
    cluster = MiniBatchKMeans(n_clusters=BYTE_CLASSES, batch_size=512, n_init=1, random_state=291147)
    book = np.rint(cluster.fit(sample.astype(np.float32)).cluster_centers_).clip(0,255).astype(np.uint8)
    np.save(run/"codebook.npy",book,allow_pickle=False)
    codes = {role: nearest(values,book) for role,values in blocks.items()}
    residuals = {role: values-book[codes[role]] for role,values in blocks.items()}
    np.savez_compressed(run/"pixels.npz", **pixels, fit_codes=codes["fit"], dev_codes=codes["dev"])
    schedule = make_schedule(pixels, np.array([entry["label"] for entry in dev_meta]))
    np.savez(run/"schedule.npz", **schedule)
    raw = fit_vocab(pixels["fit"], run/"raw-bpe.json")
    res = fit_vocab(residuals["fit"].reshape(-1, BLOCK), run/"residual-bpe.json")
    historical = OLD_RUN/"raw-rgb-row-1024.json"
    old_meta = read_json(OLD_RUN/"result.json")
    if old_meta["image_fold_sha256"]!=FOLD_SHA or old_meta["raw_vocab_sha256"]!=digest_file(historical):
        raise ValueError("The earlier raw RGB vocabulary changed")
    old = Tokenizer.from_file(str(historical))
    raw_remap, raw_words = token_table(raw, 0, BYTE_CLASSES)
    old_remap, old_words = token_table(old, 0, BYTE_CLASSES)
    res_remap, res_words = token_table(res, RESIDUAL_FIRST, RESIDUAL_MERGE)
    decoder = ExactVq(book, res_words)

    def materialize_window(arm, series, cuts, rows, bank):
        prefixes = [series[row,:cut] for row,cut in zip(rows,cuts,strict=True)]
        if arm in ("raw","old"):
            return bpe_encode(*((raw,raw_remap) if arm=="raw" else (old,old_remap)),prefixes)
        output = []
        for row, cut in zip(rows,cuts,strict=True):
            complete = int(cut)//BLOCK
            begin = int(row)*GRID//BLOCK
            groups = bank[begin:begin+complete]+[series[row,complete*BLOCK:cut]]
            output.append(np.concatenate(groups,dtype=np.uint16))
        return output

    results = {}
    for arm in ARMS:
        tick = time.perf_counter()
        banks = {} if arm in ("raw","old") else {role: block_stream(codes[role], residuals[role], arm, res, res_remap) for role in pixels}
        words = raw_words if arm=="raw" else old_words
        restore = (lambda ids: b"".join(words[i] for i in ids)) if arm in ("raw","old") else decoder.decode
        full = materialize_window(arm, pixels["dev"], np.full(len(dev),GRID), np.arange(len(dev)), banks.get("dev"))
        size = np.array([len(row) for row in full])
        offsets = np.concatenate(([0], size.cumsum()))
        np.savez_compressed(run/f"{arm}-images.npz", offsets=offsets, ids=np.concatenate(full))
        with np.load(run/f"{arm}-images.npz", allow_pickle=False) as saved:
            for row, identity in enumerate(dev_meta):
                recovered = restore(saved["ids"][offsets[row]:offsets[row+1]])
                if len(recovered)!=GRID or image_sha(unscan(np.frombuffer(recovered,dtype=np.uint8)))!=identity["sha256"]:
                    raise ValueError(f"Original image did not round-trip: {arm}/{row}")
        totals = {"whole": summarize(size+1, encoder_output_stats(full))}
        for panel in ("fit","dev","offset"):
            role = "fit" if panel=="fit" else "dev"
            rows,cuts = schedule[f"{panel}_rows"],schedule[f"{panel}_cuts"]
            tokens = materialize_window(arm,pixels[role],cuts,rows,banks.get(role))
            # Check one exact paired prefix for every image on each panel.
            picked = np.unique(rows,return_index=True)[1]
            for i in picked:
                if restore(tokens[i])!=bytes(pixels[role][rows[i],:cuts[i]]):
                    raise ValueError(f"Observed prefix did not round-trip: {arm}/{panel}/{i}")
            ids,lengths = allocate(tokens)
            counts = encoder_output_stats(tokens)
            np.savez_compressed(run/f"{arm}-{panel}.npz",ids=ids,lengths=lengths,counts=counts)
            totals[panel] = summarize(lengths,counts,cuts)
        # Re-encode both images without cached codewords, after replacing the unknown suffix.
        for i,cut in enumerate((0,1,11,12,13,23,24,25,1023,1024,3060,3071)):
            original = pixels["dev"][i].copy()
            changed = original.copy()
            changed[cut:] += np.uint8(1)
            pair = np.stack((original,changed))
            trial_bank = None
            if banks:
                split = pair.reshape(2,-1,BLOCK)
                local = nearest(split,book)
                trial_bank = block_stream(local,split-book[local],arm,res,res_remap)
            outputs = materialize_window(arm,pair,np.array([cut,cut]),np.array([0,1]),trial_bank)
            if not np.array_equal(*outputs) or restore(outputs[0])!=bytes(original[:cut]) or original[cut]==changed[cut]:
                raise ValueError("Target or unknown suffix changed a causal prefix")
        results[arm] = totals
        event("vq_pixel.arm_verified",arm=arm,seconds=time.perf_counter()-tick,dev_padded=totals["dev"]["actual_padded"])
    zero = residuals["dev"]==0
    run_starts = zero & np.concatenate((np.ones((*zero.shape[:-1],1),dtype=bool),~zero[...,:-1]),axis=-1)
    after = zero.sum(axis=-1)-run_starts.sum(axis=-1)-1
    offsets = schedule["dev_cuts"]%BLOCK
    completed = schedule["dev_cuts"]//BLOCK
    sidefree = 1+offsets+completed
    ratios = {arm: {key: results[arm][key]["actual_padded"]/results["raw"][key]["actual_padded"]
                    for key in ("dev","offset","whole")} for arm in ARMS}
    qualified = [arm for arm in ("vq-zero","vq-bpe") if ratios[arm]["dev"]<=.95 and ratios[arm]["offset"]<1]
    choice = min(qualified, key=lambda arm: ratios[arm]["dev"]) if qualified else None
    saved = ["schedule.npz","codebook.npy","pixels.npz","raw-bpe.json","residual-bpe.json",
             *(f"{arm}-{panel}.npz" for arm in ARMS for panel in ("fit","dev","offset","images"))]
    result = {"split_sha256":FOLD_SHA,"source":str(SOURCE),"old_vocabulary":str(historical),"vocabulary_budget":BUDGET,
              "fit_images":len(fit),"dev_images":len(dev),"arms":results,"padding_ratios_to_raw":ratios,"ar_choice":choice,
              "dev_codes_only":{"active_including_tail_and_bos":int(sidefree.sum()),"padded":int(sidefree.reshape(-1,BATCH).max(axis=1).sum()*BATCH)},
              "full_blocks":{"zero_fraction":float(zero.mean()),"mean_zero_runs":float(run_starts.sum(axis=-1).mean()),
                             "fraction_zero_rle_saves_vs_12":float((after>0).mean()),
                             "mean_optimistic_free_mask_positions":float((1+BLOCK-zero.sum(axis=-1)).mean())},
              "sha256":{name:digest_file(run/name) for name in saved},"resources":resource_receipt()}
    save_json(run/"protocol.json",result)
    event("vq_pixel.freeze_complete",seconds=time.perf_counter()-started,choice=choice,ratios=ratios)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,required=True)
    args = parser.parse_args()
    worker = psutil.Process()
    worker.nice(psutil.IDLE_PRIORITY_CLASS if os.name=="nt" else 19)
    eligible = [cpu for cpu in worker.cpu_affinity() if cpu<4] or worker.cpu_affinity()
    worker.cpu_affinity([eligible[0]])
    if psutil.virtual_memory().available<4*1024**3:
        raise RuntimeError("At least 4 GiB of available memory is required")
    with threadpool_limits(limits=1):
        freeze(args.run)
