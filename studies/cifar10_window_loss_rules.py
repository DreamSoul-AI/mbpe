"""Freeze roles and append one late BPE merge on the observed difference window."""

from collections import Counter
import json
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

import cifar10_window_codec_study as window


history, codecs = window.history, window.codecs
PRIOR = Path("tmp/2026-11-30-cifar10-window-codec")
PREFIX = codecs.previous.PREDICTOR_RUN/"predictor-bpe.json"
NEW_ID = 1024
ALPHABET = codecs.PAD+1
ROLE_SEED = 291174
MAX_CANDIDATES = 32
MIN_FIT, MIN_FIT_IMAGES = 200, 80
MIN_SELECT, MIN_SELECT_IMAGES = 120, 60


def identity_rows():
    fit = history.read_json(history.frozen(codecs.SOURCE,"fit-identities.json"))
    dev = history.read_json(history.frozen(codecs.SOURCE,"dev-identities.json"))
    first = {row["sha256"] for row in fit}
    second = {row["sha256"] for row in dev}
    previous = history.read_json(Path("tmp/2026-11-29-cifar10-bpe-coordination/run-01/split.json"))
    prefix_fit = {item["sha256"] for item in previous["splits"]["learn"]["samples"]}
    if (len(first)!=6000 or len(second)!=1000 or first&second
            or len(prefix_fit)!=1000 or not prefix_fit<=first):
        raise ValueError("Invalid fitting, development or historical vocabulary identities")
    selection, evaluation = [],[]
    for label in range(10):
        category = [i for i,entry in enumerate(dev) if entry["label"]==label]
        ordered = sorted(category,key=lambda row:dev[row]["sha256"])
        if len(ordered)!=100:
            raise ValueError("The expected locked development pool is 100 images per class")
        selection.extend(ordered[:40])
        evaluation.extend(ordered[40:])
    return fit,dev,np.sort(selection),np.sort(evaluation)


def selection_cuts(rows):
    rng = np.random.default_rng(ROLE_SEED)
    offsets = np.arange(codecs.BLOCK)
    groups = np.array_split(np.arange(32,codecs.GRID//codecs.BLOCK),4)
    samples = []
    for _ in rows:
        cuts = np.concatenate([rng.choice(group,codecs.BLOCK,replace=False)*codecs.BLOCK
                               +rng.permutation(offsets) for group in groups])
        samples.append(cuts)
    return np.repeat(rows,48),np.concatenate(samples).astype(np.int64)


def edge_flags(images,rows,cuts):
    taps,channel,y,x = (a.numpy() for a in history.layout())
    above = taps[cuts,window.routing.ABOVE]
    cross = cuts-above==186
    public = np.empty((3,32,32),dtype=np.int64)
    public[channel,y,x] = np.arange(codecs.GRID)
    flags = np.zeros(len(cuts),dtype=bool)
    if cross.any():
        observed = above[cross]
        sibling = public[channel[observed],y[observed],x[observed]^1]
        lower,upper = cuts[cross]-codecs.WINDOW,cuts[cross]-codecs.OLD
        if not (((observed>=lower)&(observed<upper)&(sibling>=lower)&(sibling<upper)).all()):
            raise ValueError("A strong-edge statistic used an unobserved position")
        edge = images[rows[cross],observed].astype(np.int16)-images[rows[cross],sibling]
        flags[cross] = np.abs(edge)>=33
    return cross,flags


def dev_images():
    return np.load(history.frozen(codecs.SOURCE,"dev-bytes.npy"),mmap_mode="r",allow_pickle=False)


def take(data,indices):
    return {key:value[indices] for key,value in data.items()}


def freeze(run):
    history.event("window_loss.freeze_started")
    fit,dev,selection,evaluation = identity_rows()
    images = dev_images()
    from hashlib import sha256
    for i,sampled in enumerate(dev):
        observed = codecs.vq.unscan(images[i]).transpose(1,2,0)
        if sha256(observed.tobytes()).hexdigest()!=sampled["sha256"]:
            raise ValueError("Development HWC identity differs from the archived source")
    rows,cuts = selection_cuts(selection)
    source = codecs.windows(images,rows,cuts)
    codec = codecs.fixed_codec("diff")
    geometry = codecs.geometry()
    streams = codecs.encode(source,cuts,"diff",codec,geometry)
    codecs.verify_streams(streams,source,cuts,"diff",codec)
    ids,lengths = codecs.pack(streams)
    select = run/"select-prefix.npz"
    np.savez_compressed(select,ids=ids,lengths=lengths,rows=rows,cuts=cuts,labels=images[rows,cuts])
    previous = window.data_for(PRIOR,"dev","diff")
    seen = np.isin(previous["rows"],evaluation)
    locked = run/"eval-schedule.npz"
    np.savez_compressed(locked,**{key:previous[key][seen] for key in ("rows","cuts","labels")})
    hashes = {path.name:history.digest_file(path) for path in (select,locked)}
    allow = {"fit": [entry["sha256"] for entry in fit],
             "select": [dev[i]["sha256"] for i in selection],"eval": [dev[i]["sha256"] for i in evaluation]}
    history.save_json(run/"roles.json",{"role_sha256":allow,"evaluation_rows":evaluation.tolist(),
                                       "selection_rows":selection.tolist(),"artifacts":hashes,
                                       "vocab_prefix_sha256":history.digest_file(PREFIX),"common_rules":1024,
                                       "old_vocab_role":"1000 audited images within fit6000"})
    history.event("window_loss.freeze_complete",fit=6000,select=400,eval=600,score_targets=len(rows),
                  eval_targets=int(seen.sum()),vocabulary=hashes)


def frozen(run,name):
    path = run/name
    if history.digest_file(path)!=history.read_json(run/"roles.json")["artifacts"][name]:
        raise ValueError(f"Locked role artifact changed: {name}")
    return history.read_pack(path)


def fit_data(seed):
    return window.data_for(PRIOR,f"fit-{seed}","diff")


def evaluation_data(run):
    if not (run/"selection.json").is_file():
        raise ValueError("The two ranking outcomes must be locked first")
    expected = frozen(run,"eval-schedule.npz")
    dataset = window.data_for(PRIOR,"dev","diff")
    allowed = history.read_json(run/"roles.json")["evaluation_rows"]
    actual = take(dataset,np.isin(dataset["rows"],allowed))
    for key in ("rows","cuts","labels"):
        np.testing.assert_array_equal(actual[key],expected[key])
    return actual


def adjacent(data):
    ids,lengths = data["ids"],data["lengths"]
    valid = np.arange(ids.shape[1]-1)[None,:] < (lengths-codecs.OLD-1)[:,None]
    return ids[:,:-1],ids[:,1:],valid


def starts(data,pair):
    left,right,valid = adjacent(data)
    hit = (left==pair[0])&(right==pair[1])&valid
    if pair[0]==pair[1]:
        for i in range(1,hit.shape[1]):
            hit[:,i] &= ~hit[:,i-1]
    return hit


def support(data,pair):
    found = starts(data,pair)
    affected = found.any(1)
    return {"merges":int(found.sum()),"targets":int(affected.sum()),
            "images":len(np.unique(data["rows"][affected]))}


def actual_append(data,pair=None):
    if pair is None:
        return data
    if pair[0]==NEW_ID or pair[1]==NEW_ID:
        raise ValueError("Single late rule must refer only to shared symbols")
    hit = starts(data,pair)
    ids,lengths = data["ids"],data["lengths"]
    present = np.arange(ids.shape[1])[None,:]<lengths[:,None]
    keep = present.copy()
    keep[:,1:] &= ~hit
    changed = ids.copy()
    changed[:,:-1][hit] = NEW_ID
    counts = keep.sum(1)
    result = np.full((len(ids),int(counts.max())),codecs.PAD,dtype=np.uint16)
    rr,cc = np.nonzero(keep)
    index = np.cumsum(keep,axis=1)-1
    result[rr,index[rr,cc]] = changed[rr,cc]
    if not np.array_equal(counts,lengths-hit.sum(1)):
        raise ValueError("An appended rank consumed an inconsistent number of input symbols")
    return {**data,"ids":result,"lengths":counts}


def vocabulary(pair,base,strict=False):
    if pair is None:
        return base
    symbol = base.words[pair[0]]+base.words[pair[1]]
    if NEW_ID in base.words or symbol in base.words.values():
        raise ValueError("A late rule has an existing ID or colliding expansion")
    words = {**base.words,NEW_ID:symbol}
    if not strict:
        return codecs.Codec(base.tokenizer,base.remap,words)
    decoder = json.loads(PREFIX.read_text(encoding="utf-8"))
    model = decoder["model"]
    prior_vocab = model["vocab"]
    old_names = {int(base.remap[value]):key for key,value in prior_vocab.items()}
    left,right = (old_names[token] for token in pair)
    if left+right in prior_vocab or len(model["merges"])!=1024:
        raise ValueError("Actual BPE prefix or new output ID does not match")
    prior_vocab[left+right] = len(prior_vocab)
    model["merges"].append([left,right])
    tokenizer = Tokenizer.from_str(json.dumps(decoder))
    return codecs.Codec(tokenizer,np.append(base.remap,NEW_ID).astype(np.uint16),words)


def candidate_pool(run):
    if history.digest_file(PREFIX)!=history.read_json(run/"roles.json")["vocab_prefix_sha256"]:
        raise ValueError("The shared BPE prefix changed")
    data = fit_data(history.SEEDS[0])
    joined = data["rows"]*codecs.GRID+data["cuts"]
    keep = np.sort(np.unique(joined,return_index=True)[1])
    fit = take(data,keep)
    select = frozen(run,"select-prefix.npz")
    base = codecs.fixed_codec("diff")
    used,excluded,chosen = set(base.words.values()),Counter(),[]
    left,right,ok = adjacent(fit)
    code = left[ok].astype(np.int64)*ALPHABET+right[ok]
    pairs,frequency = np.unique(code,return_counts=True)
    order = np.lexsort((pairs,-frequency))
    count = 0
    for i in order:
        count += 1
        pair = (int(pairs[i]//ALPHABET),int(pairs[i]%ALPHABET))
        word = base.words[pair[0]]+base.words[pair[1]]
        if word in used:
            excluded["existing_or_admitted_output_collision"] += 1
            continue
        a = support(fit,pair)
        if a["merges"]<MIN_FIT or a["images"]<MIN_FIT_IMAGES:
            excluded["fitting_support"] += 1
            # Every later frequency is no larger than this one.
            if int(frequency[i])<MIN_FIT:
                break
            continue
        b = support(select,pair)
        if b["targets"]<MIN_SELECT or b["images"]<MIN_SELECT_IMAGES:
            excluded["selection_support"] += 1
            continue
        used.add(word)
        key = f"{pair[0]}-{pair[1]}"
        chosen.append({"key":key,"pair":pair,"expansion":word.hex(),"raw_frequency":int(frequency[i]),
                       "fitting":a,"selection":b})
        if len(chosen)==MAX_CANDIDATES:
            break
    history.save_json(run/"candidates.json",{"assessed_pairs":count,"all_distinct_pairs":len(pairs),
                      "deduplicated_fit_targets":len(keep),"eligible":chosen,"excluded":dict(excluded)})
    history.event("window_loss.candidates_frozen",queued=len(chosen),assessed=count,excluded=excluded)
