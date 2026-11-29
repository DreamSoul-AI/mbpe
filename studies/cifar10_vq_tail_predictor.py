"""Measure a reversible linear predictor against the same original-byte VQ tail."""

import argparse
from pathlib import Path
import shutil

import numpy as np
import torch
from tokenizers import Tokenizer

import cifar10_vq_tail_attribution as attribution
from color_template_codec import color_basis, inverse_color_basis
from rgb_input_codec import difference, restore_difference


ar, vq, tail, rep = attribution.ar, attribution.vq, attribution.tail, attribution.rep
ATTRIBUTION = Path("tmp/2026-11-30-vq-tail-attribution")
ATTRIBUTION_MANIFEST_SHA = "c0d56f0037b89972d580622e686e5ff17853ab57b453f50fe355bccc941ada94"
RGB_DEV_SHA = {291149:"e81018d6b3560932488ab65b0865106042673bb7dc8bf8c70f52478abdd13c3c",
              291150:"ee7b1958bfc39c815c072aa0cfb59e4c4ba72c09b8026ff7875f10fc8106663a"}
ARMS = ("predictor", "predictor-block", "rgb-block")
PANELS = ("fit", "dev", "dense", "offset", "boundary")


def transform(images):
    # Keep RGB slot ordering while using the shared green-centered transform.
    return vq.scan(np.stack([difference(color_basis(vq.unscan(row)))[[1,0,2]] for row in images]))


def inverse_prefix(values, older):
    if len(values) != older or older%vq.BLOCK or not 0 <= older <= vq.GRID:
        raise ValueError("Invalid length for a complete-block predictor prefix")
    padded = np.zeros(vq.GRID, dtype=np.uint8)
    padded[:older] = np.frombuffer(values, dtype=np.uint8)
    channels = inverse_color_basis(restore_difference(vq.unscan(padded)[[1,0,2]]))
    return bytes(vq.scan(channels[None])[0, :older])


def expanded(words, ids):
    return b"".join(words[int(token)] for token in ids)


def inverse_ids(ids, words):
    raw = np.flatnonzero(ids<256)
    boundary = int(raw[0]) if raw.size else len(ids)
    prefix = expanded(words, ids[:boundary])
    suffix = ids[boundary:]
    if (suffix>=256).any():
        raise ValueError("A coded token follows the original-byte suffix")
    cut = len(prefix)+len(suffix)
    older = max(cut//vq.BLOCK-1, 0)*vq.BLOCK
    return inverse_prefix(prefix, older)+bytes(suffix.astype(np.uint8))


def encoding(arm, run, source, fitting=None):
    if arm == "rgb-block":
        path = ar.verify(tail.SOURCE, "raw-bpe.json", source)
        tokenizer = Tokenizer.from_file(str(path))
        base, merge = 0,256
    else:
        path = run/f"{arm}-bpe.json"
        tokenizer = vq.fit_vocab(fitting, path) if fitting is not None else Tokenizer.from_file(str(path))
        base, merge = vq.RESIDUAL_FIRST, vq.RESIDUAL_MERGE
    remap, words = vq.token_table(tokenizer, base, merge)
    return tokenizer, remap, words


def block_bank(values, encoder):
    return vq.bpe_encode(*encoder[:2], values.reshape(-1, vq.BLOCK))


def token_inputs(images, values, meta, encoder, bank=None):
    rows, cuts = (meta[k] for k in ("rows", "cuts"))
    older = np.maximum(cuts.astype(np.int64)//vq.BLOCK-1, 0)*vq.BLOCK
    if bank is None:
        prefixes = vq.bpe_encode(*encoder[:2], [values[row,:stop] for row,stop in zip(rows, older, strict=True)])
    else:
        prefixes = []
        for row, stop in zip(rows, older, strict=True):
            start = int(row)*(vq.GRID//vq.BLOCK)
            blocks = bank[start:start+int(stop)//vq.BLOCK]
            prefixes.append(np.concatenate(blocks, dtype=np.uint16) if blocks else np.empty(0, dtype=np.uint16))
    result = []
    for row, cut, stop, encoded in zip(rows, cuts, older, prefixes, strict=True):
        if expanded(encoder[2], encoded) != bytes(values[row,:stop]):
            raise ValueError("The BPE vocabulary failed to recover a complete observed predictor prefix")
        result.append(np.concatenate((encoded, images[row,stop:cut]), dtype=np.uint16))
    return result, older


def position_receipt(tokens, older, meta, arm):
    lengths = np.array([len(row)+1 for row in tokens], dtype=np.int64)
    widths = lengths.reshape(-1,vq.BATCH).max(axis=1)
    effective = int(lengths.sum())
    padded = int(widths.sum()*vq.BATCH)
    raw = int((meta["cuts"]-older).sum())
    anchors = int(((older//vq.BLOCK+15)//16*6).sum()) if arm != "rgb-block" else 0
    return lengths, {
        "targets": len(tokens), "actual_effective": effective, "actual_padded": padded,
        "padding": padded-effective, "raw_tail_positions": raw, "bos_positions": len(tokens),
        "older_bpe_positions": effective-raw-len(tokens), "older_expanded_anchor_bytes": anchors,
        "older_expanded_other_bytes": int(older.sum())-anchors, "extra_mode_positions": 0,
        "activation_bytes_192_bf16": padded*384,
    }


def panel_meta(run, source):
    return {panel: tail.read_meta(run/"dense-schedule.npz") if panel == "dense"
            else tail.read_meta(run/"schedule.npz","fit_") if panel == "fit"
            else tail.read_source_meta(source, panel) for panel in PANELS}


def position_reference(source, prior):
    archive = ar.read_json(tail.checked(ATTRIBUTION/"artifact-sha256.json", ATTRIBUTION_MANIFEST_SHA))
    old = ar.read_json(tail.checked(ATTRIBUTION/"protocol.json", archive["protocol.json"]))
    result = {"fit": {"rgb_tail": old["arms"]["rgb-tail"]["fit"]["actual_padded"],
                      "vq_tail": prior["arms"]["tail"]["fit"]["actual_padded"]}}
    for panel in PANELS[1:]:
        name = f"report-{panel}.json"
        data = ar.read_json(tail.checked(ATTRIBUTION/name, archive[name]))[str(rep.SEED)]["vq_tail_vs_rgb_tail"]
        result[panel] = {"rgb_tail": data["raw_padded"], "vq_tail": data["candidate_padded"]}
    if old["source_sha256"] != tail.FILE_SHA["protocol.json"]:
        raise ValueError("The reference uses a different source")
    return result


def prepare(run):
    vq.event("vq_tail_predictor.prepare_started")
    source = tail.source_settings()
    prior = ar.read_json(tail.checked(rep.PREVIOUS/"protocol.json", rep.PREVIOUS_PROTOCOL_SHA))
    launch = ar.read_json(tail.checked(tail.SOURCE/"ar-protocol.json", tail.FILE_SHA["ar-protocol.json"]))
    run.mkdir(exist_ok=True)
    if (run/"protocol.json").exists():
        raise FileExistsError(run/"protocol.json")
    for path in (ar.verify(tail.SOURCE, "schedule.npz", source),
                 tail.checked(rep.PREVIOUS/"dense-schedule.npz", rep.DENSE_SHA)):
        shutil.copyfile(path, run/path.name)
    references = attribution.reference_receipts(source, prior, launch, run)
    original = {role: tail.read_pixels(source, role)[0] for role in ("fit","dev")}
    predicted = {role: transform(images) for role,images in original.items()}
    schedule = panel_meta(run, source)
    for panel, meta in schedule.items():
        tail.verify_meta(original["fit" if panel == "fit" else "dev"], meta)
    fitting = predicted["fit"]
    settings, packed_lengths, artifacts = {}, {}, ["schedule.npz","dense-schedule.npz",
        *(f"pixel-initial-{seed}.pt" for seed in attribution.SEEDS)]
    full_meta = {"rows":np.arange(len(original["dev"])), "cuts":np.full(len(original["dev"]),vq.GRID)}
    for arm in ARMS:
        rows = fitting if arm == "predictor" else fitting.reshape(-1, vq.BLOCK)
        encoder = encoding(arm, run, source, rows)
        if arm != "rgb-block":
            artifacts.append(f"{arm}-bpe.json")
        values = original if arm == "rgb-block" else predicted
        banks = {role:block_bank(rows, encoder) for role,rows in values.items()} if arm != "predictor" else {}
        settings[arm] = {}
        for panel, meta in (*schedule.items(), ("full",full_meta)):
            role = "fit" if panel == "fit" else "dev"
            tokens, older = token_inputs(original[role], values[role], meta, encoder, banks.get(role))
            lengths, settings[arm][panel] = position_receipt(tokens, older, meta, arm)
            packed_lengths[f"{arm}_{panel}"] = lengths
            if panel in {"fit","dev"} and arm != "rgb-block":
                ids, sized = vq.allocate(tokens)
                if not np.array_equal(sized,lengths):
                    raise ValueError("Archived widths do not match actual token IDs")
                filename = f"{arm}-{panel}.npz"
                np.savez_compressed(run/filename, ids=ids, lengths=sized, older=older, **meta)
                artifacts.append(filename)
            if panel == "full":
                for row, token_ids in zip(original["dev"],tokens,strict=True):
                    decoded = expanded(encoder[2],token_ids) if arm == "rgb-block" else inverse_ids(token_ids,encoder[2])
                    if decoded != bytes(row):
                        raise ValueError("Independent full token stream did not recover its RGB image")
                filename = f"{arm}-images.npz"
                np.savez_compressed(run/filename, ids=np.concatenate(tokens), offsets=np.r_[0,(lengths-1).cumsum()])
                artifacts.append(filename)
            if panel == "dev":
                selection = np.arange(40)
                sample_rows,sample_cuts = meta["rows"][selection],meta["cuts"][selection]
                changed = original["dev"][sample_rows].copy()
                for i, cut in enumerate(sample_cuts):
                    changed[i, cut:] ^= 255
                changed_values = changed if arm == "rgb-block" else transform(changed)
                changed_bank = block_bank(changed_values,encoder) if bank_needed(arm) else None
                altered, _ = token_inputs(changed,changed_values,{"rows":selection,"cuts":sample_cuts},
                                          encoder,changed_bank)
                if any(not np.array_equal(tokens[i],other) for i,other in zip(selection,altered,strict=True)):
                    raise ValueError("An unseen byte entered the predictor input")
            vq.event("vq_tail_predictor.positions", arm=arm, panel=panel, **settings[arm][panel])
    reference = position_reference(source, prior)
    pos = lambda arm, panel: settings[arm][panel]["actual_padded"]
    recovery = {panel:(base["rgb_tail"]-pos("predictor", panel))/(base["rgb_tail"]-base["vq_tail"])
                for panel,base in reference.items()}
    continuous_gate = all(recovery[panel]>=.75 for panel in ("dev","dense"))
    block_gate = all(pos("predictor-block",p)<=1.05*reference[p]["vq_tail"]
                     and abs(pos("predictor-block",p)/pos("predictor",p)-1)>=.05 for p in ("dev","dense"))
    np.savez_compressed(run/"position-lengths.npz", **packed_lengths)
    artifacts.append("position-lengths.npz")
    book = ar.verify(tail.SOURCE, "codebook.npy", source)
    settings = {"arms":settings,"sha256":{name:ar.digest_file(run/name) for name in artifacts},
                "baseline_sha256":references, "reference":reference, "recovery":recovery,
                "fit_seeds":{"predictor":list(attribution.SEEDS) if continuous_gate else [],
                             "predictor-block":[rep.SEED] if block_gate else []},
                "shared_budget":{"frequency_rules":vq.BUDGET,"basis_atoms":vq.BYTE_CLASSES,
                                 "vq_codebook_bytes":int(np.load(book,allow_pickle=False).nbytes),
                                 "vq_codebook_serialized_bytes":book.stat().st_size,
                                 "predictor_codebook_bytes":0,"extra_mode_positions":0}}
    protocol = run/"protocol.json"
    ar.save_json(protocol,settings)
    ar.save_json(run/"ar-protocol.json",{"initial":launch["initial"],"source_sha256":ar.digest_file(protocol)})
    vq.event("vq_tail_predictor.prepared",recovery=recovery,fit_seeds=settings["fit_seeds"])


def bank_needed(arm):
    return arm != "predictor"


def load_model(path):
    model = ar.PixelGru()
    model.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
    return model.eval()


def new_weights(run, seed, arm):
    return run/f"{seed}-{arm}"/"checkpoint-1000.pt"


def model_scope(arm, panel, settings):
    seeds = settings["fit_seeds"][arm]
    return seeds if panel in {"dev","dense"} else [seed for seed in seeds if seed == rep.SEED]


def score(run, arm, panel):
    settings = ar.read_json(run/"protocol.json")
    seeds = model_scope(arm,panel,settings)
    if not seeds:
        raise ValueError("This row was outside the registered scoring budget")
    vq.event("vq_tail_predictor.score_started",arm=arm,panel=panel,seeds=seeds)
    images,_,meta,source = attribution.evaluation_panel(run,panel)
    ar.verify(run,f"{arm}-bpe.json",settings)
    encoder = encoding(arm,run,source)
    values = transform(images)
    bank = block_bank(values,encoder) if bank_needed(arm) else None
    tokens, older = token_inputs(images,values,meta,encoder,bank)
    lengths, summary = position_receipt(tokens,older,meta,arm)
    with np.load(ar.verify(run,"position-lengths.npz",settings),allow_pickle=False) as prior:
        if not np.array_equal(lengths, prior[f"{arm}_{panel}"]):
            raise ValueError("Scored sequence lengths differ from position verification")
    files = {seed:run/f"{panel}-{seed}-{arm}.npz" for seed in seeds}
    rep.score_tokens(tokens,{seed:load_model(new_weights(run,seed,arm)) for seed in seeds},meta,files)
    vq.event("vq_tail_predictor.score_complete",arm=arm,panel=panel,padded=summary["actual_padded"])


def candidate_score(run, seed, arm, panel):
    return run/f"{seed}-{arm}"/"dev-1000.npz" if panel == "dev" else run/f"{panel}-{seed}-{arm}.npz"


def baseline_score(seed, arm, panel, settings):
    if arm == "tail":
        path = attribution.reference_score(seed,"tail",panel)
        return tail.checked(path, settings["baseline_sha256"][path.as_posix()])
    archive = ar.read_json(tail.checked(ATTRIBUTION/"artifact-sha256.json", ATTRIBUTION_MANIFEST_SHA))
    path = candidate_score(ATTRIBUTION,seed,"rgb-tail",panel)
    expected = RGB_DEV_SHA[seed] if panel == "dev" else archive[path.relative_to(ATTRIBUTION).as_posix()]
    return tail.checked(path,expected)


def report(run, panel):
    _,classes,meta,_ = attribution.evaluation_panel(run,panel)
    settings = ar.read_json(run/"protocol.json")
    results = {}
    for arm in ARMS[:2]:
        results[arm] = {}
        for seed in model_scope(arm,panel,settings):
            candidate = candidate_score(run,seed,arm,panel)
            comparisons = {name:rep.grade_pairs(baseline_score(seed,name,panel,settings),candidate,meta,classes)
                           for name in ("rgb-tail","tail")}
            older = comparisons["tail"]
            if older["candidate_padded"] != settings["arms"][arm][panel]["actual_padded"]:
                raise ValueError("Recorded scoring tensors differ from the frozen padding proof")
            older["nll_noninferior"] = older["paired"]["all"]["one_sided_upper_95"]<=.01
            older["padded_saving"] = 1-older["padded_ratio"]
            results[arm][seed] = comparisons
    ar.save_json(run/f"report-{panel}.json",results)
    vq.event("vq_tail_predictor.reported",panel=panel,effects={
        arm:{seed:{"delta_nll":stats["tail"]["paired"]["all"]["mean_image_delta"],
                   "upper":stats["tail"]["paired"]["all"]["one_sided_upper_95"],
                   "padded_saving":stats["tail"]["padded_saving"]} for seed,stats in runs.items()}
        for arm,runs in results.items()
    })


def tail_only(run):
    settings = ar.read_json(run/"protocol.json")
    if rep.SEED not in settings["fit_seeds"]["predictor"]:
        raise ValueError("Tail ablation needs the registered predictor checkpoint")
    vq.event("vq_tail_predictor.tail_only_started")
    images,classes,meta,_ = attribution.evaluation_panel(run,"dev")
    older = np.maximum(meta["cuts"].astype(np.int64)//vq.BLOCK-1,0)*vq.BLOCK
    tokens = [images[row,left:cut] for row,left,cut in zip(meta["rows"],older,meta["cuts"],strict=True)]
    models = diagnostic_paths(run,settings)
    files = {arm:run/f"tail-only-{arm}.npz" for arm in models}
    rep.score_tokens(tokens,{arm:load_model(path) for arm,path in models.items()},meta,files)
    full = {arm:baseline_score(rep.SEED,arm,"dev",settings) for arm in ("tail","rgb-tail")}
    full["predictor"] = candidate_score(run,rep.SEED,"predictor","dev")
    ar.save_json(run/"report-tail-only.json", {
        arm:rep.grade_pairs(full[arm],files[arm],meta,classes) for arm in models
    })
    vq.event("vq_tail_predictor.tail_only_complete",targets=len(tokens))


def diagnostic_paths(run, settings):
    vq_weights = attribution.reference_dir(rep.SEED,"tail")/"checkpoint-1000.pt"
    raw_weights = f"{rep.SEED}-rgb-tail/checkpoint-1000.pt"
    archive = ar.read_json(tail.checked(ATTRIBUTION/"artifact-sha256.json", ATTRIBUTION_MANIFEST_SHA))
    return {"predictor":new_weights(run,rep.SEED,"predictor"),
            "tail":tail.checked(vq_weights,settings["baseline_sha256"][vq_weights.as_posix()]),
            "rgb-tail":tail.checked(ATTRIBUTION/raw_weights,archive[raw_weights])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare","fit","score","report","tail-only"))
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--arm", choices=ARMS[:2])
    parser.add_argument("--seed", type=int, choices=attribution.SEEDS)
    parser.add_argument("--panel", choices=PANELS[1:])
    args = parser.parse_args()
    rep.configure_cpu()
    if args.action == "prepare":
        prepare(args.run)
    elif args.action == "fit" and args.arm and args.seed:
        settings = ar.read_json(args.run/"protocol.json")
        if args.seed not in settings["fit_seeds"][args.arm]:
            raise ValueError("This arm did not qualify under the registered position budget")
        ar.fit(args.run,args.seed,args.arm,settings)
    elif args.action == "score" and args.arm and args.panel in PANELS[2:]:
        score(args.run,args.arm,args.panel)
    elif args.action == "report" and args.panel:
        report(args.run,args.panel)
    elif args.action == "tail-only":
        tail_only(args.run)
    else:
        parser.error("fit requires --arm and --seed. score requires --arm and --panel. report requires --panel.")


if __name__=="__main__":
    main()
