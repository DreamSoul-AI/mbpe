"""Select a closed 512-rule BPE subset by real bytes, then lock before development."""

import argparse
from copy import deepcopy
from pathlib import Path
from time import perf_counter

import numpy as np
import psutil

from cifar10_bpe_conditional_code import (
    ARCHIVE, BYTE_WORDS, FRAME, FULL, PLAN, SIZE, VOCAB, bootstrap, coded, frame_decode, frame_encode,
    raw_hash, read, read_dictionary, read_rows, save, sha, summaries, table,
)
from cifar10_bpe_physical_context import PhysicalModel, evaluate, verify_positions
from cifar10_bpe_usage_study import fill_subset


PRIOR = Path("tmp/2026-12-07-cifar-physical-context/run")
POSITION_PRIOR = Path("tmp/2026-12-04-cifar-paid-bpe-subset/selected")
RULES, BASE = 512, 256


def pixels(role, protocol):
    with np.load(ARCHIVE/"trajectory.npz",allow_pickle=False) as data:
        rows = [np.asarray(row,dtype=np.uint8) for row in read_rows(data,role,"raw","clean")]
    assert list(map(raw_hash,rows)) == protocol[role]
    return [row.tobytes() for row in rows]


def costs_by_symbol(model, tokens):
    context = model.contexts(tokens)
    row = model.rows
    return np.log2(row[context,model.vocab]/(row[context,tokens+1]-row[context,tokens]))


def nomination(fit, full):
    words,merges = full[1],full[3]
    widths = np.asarray(list(map(len,words)))
    lookup = {word:i for i,word in enumerate(words)}
    parents = np.array([[lookup[bytes(ord(c)-256 for c in part)] for part in pair] for pair in merges])
    assert np.all(parents < (np.arange(len(parents))+BASE)[:,None])
    raw,sequences = coded(None,fit),coded(full,fit)
    raw_model,bpe_model = PhysicalModel.fit(raw,BYTE_WORDS),PhysicalModel.fit(sequences,words)
    savings = np.zeros(len(words))
    frequency = np.zeros(len(words),dtype=np.int64)
    for raw_ids,ids in zip(raw,sequences,strict=True):
        raw_prefix = np.r_[0.,np.cumsum(costs_by_symbol(raw_model,raw_ids))]
        boundary = np.r_[0,np.cumsum(widths[ids])]
        assert boundary[-1] == SIZE
        gain = np.diff(raw_prefix[boundary])-costs_by_symbol(bpe_model,ids)
        np.add.at(savings,ids,gain)
        np.add.at(frequency,ids,1)
    chosen = np.arange(len(words))<BASE
    priority = np.argsort(-savings[BASE:],kind="stable")+BASE
    receipt = fill_subset(chosen,parents,priority,RULES,base=BASE)
    return tuple(np.flatnonzero(chosen[BASE:]).tolist()), parents, savings, frequency, receipt


def exchange_grid(target, parents):
    target = set(target)
    old = set(range(RULES))
    size = len(target-old)
    marks = {(n*size+3)//4 for n in range(1,5)}-{0}
    grid = {"frequency":tuple(sorted(old))}
    for i in range(1,size+1):
        remove = max(old-target)
        add = min(target-old)
        assert all(p<BASE or int(p)-BASE in old for p in parents[add])
        assert remove+BASE not in parents[list(old)].ravel()
        old.remove(remove)
        old.add(add)
        if i in marks:
            grid[f"swap-{i}"] = tuple(sorted(old))
    assert old == target
    return grid


def export(path, source, ranks):
    assert len(ranks)==len(set(ranks))==RULES and tuple(sorted(ranks)) == ranks
    doc = deepcopy(source)
    merges = [doc["model"]["merges"][i] for i in ranks]
    vocabulary = {chr(256+i):i for i in range(BASE)}
    for a,b in merges:
        assert a in vocabulary and b in vocabulary and a+b not in vocabulary
        vocabulary[a+b] = len(vocabulary)
    doc["model"].update(vocab=vocabulary,merges=merges)
    save(path,doc)
    loaded = table(path)
    text = ["".join(chr(b+256) for b in word) for word in loaded[1][BASE:]]
    enc = loaded[0].encode_batch(text,add_special_tokens=False)
    rejected = [rank for rank,row,native in zip(ranks,enc,loaded[2][BASE:],strict=True) if row.ids != [native]]
    return loaded,rejected


def paid(item, schedule):
    width = np.asarray([t["tokens"] for t in item["rows"]])[schedule]
    return {"pairs":len(width),"active":int(width.sum()),"paid":int(2*width.max(1).sum())}


def bill(item):
    payload = sum(r["payload_bytes"] for r in item["rows"])
    total = item["stream_bytes"]+item["dictionary_bytes"]+item["model_bytes"]
    return {"frame_bytes":item["stream_bytes"],"payload_bytes":payload,"dictionary_bytes":item["dictionary_bytes"],
            "model_bytes":item["model_bytes"],"standalone_bits":8*total,"frame_bits_per_original_byte":8*item["stream_bytes"]/(SIZE*len(item["rows"])),
            "conditional_bits_per_original_byte":float(np.mean([r["nll_bits"] for r in item["rows"]]))/SIZE,
            "exact_frames":len(item["rows"])}


def select(out):
    protocol = read(PRIOR/"protocol.json")
    assert not protocol["formal_or_sealed_read"] and len(set(protocol["fit"]+protocol["dev"])) == 100
    assert protocol["assets"]["prefix"]==sha(VOCAB) and protocol["assets"]["full"]==sha(FULL)
    oldselection = read(POSITION_PRIOR/"selection.json")
    assert oldselection["fit_sha"]==protocol["fit"] and oldselection["parent_sha256"]==sha(FULL)
    assert oldselection["original_512_sha256"]==sha(VOCAB) and oldselection["fit_archive_sha256"]==sha(POSITION_PRIOR/"fit.npz")
    with np.load(POSITION_PRIOR/"fit.npz",allow_pickle=False) as old:
        batches = old["orders"]
    assert batches.shape == (370,2)
    fit = pixels("fit",protocol)
    source = read(FULL)
    target,parents,proxy,frequency,proposal = nomination(fit,table(FULL))
    grid = exchange_grid(target,parents)
    position_ranks = tuple(oldselection["ranks"])
    if position_ranks not in grid.values():
        grid["previous-position"] = position_ranks
    (out/"tokenizers").mkdir()
    frozen = out/"frozen-plan.md"
    frozen.write_bytes(PLAN.read_bytes())
    np.savez_compressed(out/"nomination.npz",gain_bits=proxy,fit_symbol_count=frequency,parents=parents)
    started = perf_counter()
    trials = {"raw":{"ranks":[],"report":evaluate(out/"raw",None,fit,fit)}}
    for name,ranks in grid.items():
        file = out/"tokenizers"/f"{name}.json"
        loaded,rejected = export(file,source,ranks)
        trials[name] = {"ranks":list(ranks),"vocab_sha256":sha(file),"unreachable_ranks":rejected}
        if not rejected:
            trials[name]["report"] = evaluate(out/name,loaded,fit,fit)
            print(name,bill(trials[name]["report"])["standalone_bits"],flush=True)
    assert not trials["frequency"]["unreachable_ranks"]
    copied,natural = table(out/"tokenizers/frequency.json"),table(VOCAB)
    assert copied[1] == natural[1] and copied[3] == natural[3]
    available = [k for k in grid if k!="frequency" and "report" in trials[k]]
    assert available, "No distinct reachable vocabulary"
    winner = min(available,key=lambda k:(bill(trials[k]["report"])["standalone_bits"],trials[k]["ranks"]))
    for entry in trials.values():
        if "report" in entry:
            entry["bill"] = bill(entry["report"])
            entry["fit_b2"] = paid(entry["report"],batches)
    save(out/"fit-trials.json",{"all_trials":trials,"nomination":proposal,"select_s":perf_counter()-started})
    chosen = trials[winner]
    model,dictfile = out/winner/"model.bin",out/winner/"dictionary.bin"
    save(out/"selection-lock.json",{"winner":winner,"candidate_ranks":chosen["ranks"],"candidate_tokenizer_sha256":chosen["vocab_sha256"],
        "candidate_model_sha256":sha(model),"candidate_dictionary_sha256":sha(dictfile),"fit_trials_sha256":sha(out/"fit-trials.json"),
        "prior_protocol_sha256":sha(PRIOR/"protocol.json"),"frozen_plan":sha(frozen),"source":sha(Path(__file__)),"fit":protocol["fit"],
        "dev_role_sha":protocol["dev"],"fit_improves_frequency_standalone":chosen["bill"]["standalone_bits"] < trials["frequency"]["bill"]["standalone_bits"],
        "development_pixels_read":False,"training_updates":0,"formal_or_sealed_read":False})
    print("locked",winner,sha(out/"selection-lock.json"),flush=True)


def emit_dev(out, loaded, dev, model_file, dictionary_file):
    out.mkdir()
    model_bytes,dict_bytes = model_file.read_bytes(),dictionary_file.read_bytes()
    (out/"model.bin").write_bytes(model_bytes)
    (out/"dictionary.bin").write_bytes(dict_bytes)
    words,_ = read_dictionary(dict_bytes)
    assert words == loaded[1]
    model = PhysicalModel.load(model_bytes,words)
    sequences = coded(loaded,dev)
    rows,stream = [],bytearray()
    for rgb,ids in zip(dev,sequences,strict=True):
        context = verify_positions(model,ids,words,rgb)
        frame,bits = frame_encode(ids,model,rgb)
        stream.extend(frame)
        rows.append(model.score(ids,context) | {"arith_bits_before_byte_pad":bits,
                    "payload_bytes":len(frame)-FRAME.size,"frame_bytes":len(frame)})
    (out/"stream.ac").write_bytes(stream)
    failures = []
    for i,(expected,ids,(rgb,received)) in enumerate(zip(dev,sequences,frame_decode(stream,model,words,SIZE),strict=True)):
        if rgb != expected or received != ids.tolist():
            failures.append(i)
    if failures:
        save(out/"failures.json",{"image_indices":failures})
        raise ValueError("Development frames failed readback")
    return {"rows":rows,"stream_bytes":len(stream),"dictionary_bytes":len(dict_bytes),"model_bytes":len(model_bytes),
        "vocab":len(words),"words_mean":float(np.mean(list(map(len,sequences)))),"failures":failures}


def heldout(out, fit_root, binding):
    lock_file = fit_root/"selection-lock.json"
    assert sha(lock_file)==binding, "Expected the frozen fitted winner"
    lock = read(lock_file)
    assert not lock["development_pixels_read"] and not lock["formal_or_sealed_read"]
    assert lock["source"]==sha(Path(__file__)) and lock["fit_trials_sha256"]==sha(fit_root/"fit-trials.json")
    assert lock["prior_protocol_sha256"]==sha(PRIOR/"protocol.json")
    protocol = read(PRIOR/"protocol.json")
    assert protocol["fit"]==lock["fit"] and protocol["dev"]==lock["dev_role_sha"]
    assert sha(ARCHIVE/"trajectory.npz")==protocol["assets"]["archive"]
    candidate = fit_root/"tokenizers"/f"{lock['winner']}.json"
    model_file = fit_root/lock["winner"]/"model.bin"
    dict_file = fit_root/lock["winner"]/"dictionary.bin"
    for asset,field in ((candidate,"candidate_tokenizer_sha256"),(model_file,"candidate_model_sha256"),(dict_file,"candidate_dictionary_sha256")):
        assert sha(asset)==lock[field]
    baseline_report = read(PRIOR/"report.json")
    audit = read(PRIOR.parent/"audit/physical_frames.json")
    for name in ("raw","bpe512"):
        for asset,digest in audit["results"][name]["sha256"].items():
            assert sha(PRIOR/name/asset)==digest
        assert sum(r["frame_bytes"] for r in baseline_report["arms"][name]["rows"]) == (PRIOR/name/"stream.ac").stat().st_size
    dev = pixels("dev",protocol)
    new = emit_dev(out/"candidate",table(candidate),dev,model_file,dict_file)
    rows = {"raw":baseline_report["arms"]["raw"],"frequency":baseline_report["arms"]["bpe512"],"candidate":new}
    summary = summaries(rows)
    versus_frequency = {}
    for field,scale in (("frame_bytes",8/SIZE),("nll_bits",1/SIZE)):
        delta = np.array([a[field]-b[field] for a,b in zip(new["rows"],rows["frequency"]["rows"],strict=True)])*scale
        versus_frequency[field] = {"delta_bits_per_original_byte":float(delta.mean()),"interval":bootstrap(delta),
                                    "improved_images":int(np.count_nonzero(delta<0))}
    fit = read(fit_root/"fit-trials.json")["all_trials"]
    save(out/"report.json",{"selection_lock_sha256":binding,"chosen_trial":lock["winner"],"dev_images":len(dev),
        "dev_bills":{k:bill(v) for k,v in rows.items()},"dev_rows":{k:v["rows"] for k,v in rows.items()},"summary":summary,
        "candidate_vs_frequency":versus_frequency,
        "dev_b2":{k:paid(v,np.arange(len(dev)).reshape(-1,2)) for k,v in rows.items()},
        "fit_b2":{k:fit[name]["fit_b2"] for k,name in (("raw","raw"),("frequency","frequency"),("candidate",lock["winner"]))},
        "fit_bills":{k:fit[name]["bill"] for k,name in (("raw","raw"),("frequency","frequency"),("candidate",lock["winner"]))},
        "new_frames_failures":new["failures"],"promote":summary["candidate"]["passes_low_order_gate"],
        "generator_updates":0,"formal_or_sealed_read":False})
    print("development actual frames",{k:bill(v)["frame_bytes"] for k,v in rows.items()},flush=True)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase",choices=("fit","dev"))
    cli.add_argument("--out",type=Path,required=True)
    cli.add_argument("--fit-root",type=Path)
    cli.add_argument("--lock-sha")
    args = cli.parse_args()
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    args.out.mkdir(parents=True,exist_ok=False)
    if args.phase=="fit":
        select(args.out)
    elif args.fit_root is None or args.lock_sha is None:
        cli.error("dev requires --fit-root and --lock-sha")
    else:
        heldout(args.out,args.fit_root,args.lock_sha)
