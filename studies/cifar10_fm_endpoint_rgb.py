"""Measure the RGB8 effect of a terminal length constraint against draw-to-draw noise."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import psutil
import torch
from torch import nn

import cifar10_discrete_fm_smoke as feature
from cifar10_fm_endpoint_conditional import (
    Capture, FIT80, TARGET, decode, exact_sample, pilot, prepare, read, sha, suffix, table,
)
from cifar10_fm_sample_shards import generate, load

ENDPOINT = Path("tmp/2026-12-04-cifar-endpoint-conditional/run")
MMD_ASSETS = Path("tmp/2026-12-02-cifar-mmd-control/run/protocol.json")
HISTORICAL = Path("tmp/2026-12-02-cifar-fm-sample40")
WEIGHTS = Path("tmp/2026-12-02-cifar-fm-40/verified")
ARCHIVE_IDS = (8, 9, 10, 11)
ANCHOR_SEED = 291203
NSAMPLE = 16
RAW_SAMPLE = 4
BOOTSTRAP = 291203412


def streams(seed, identity, scope, count):
    return np.random.SeedSequence([291203411, seed, identity, scope]).generate_state(count, dtype=np.uint64)


def endpoint_draws(logits, dictionary, seeds):
    widths = np.asarray(list(map(len,dictionary)))
    n = len(logits)
    reach = pilot.reachability(widths, n)
    logp, grouped, lens, _ = prepare(logits, widths, n)
    extra = TARGET - n*int(lens[0])
    dp = suffix(grouped, lens-lens[0], extra)
    ids = np.empty((2,len(seeds),n), dtype=np.int64)
    rgb = np.empty((2,len(seeds),32,32,3), dtype=np.uint8)
    for i, seed in enumerate(seeds):
        ids[0,i] = pilot.feasible_sample(logits, widths, reach, int(seed))
        ids[1,i] = exact_sample(logp, widths-lens[0], dp, extra, int(seed))
        for j in range(2):
            rgb[j,i] = decode(dictionary,ids[j,i])
    assert np.all(widths[ids].sum(axis=-1) == TARGET)
    return ids, rgb, float(dp[0,extra])


def main_inputs():
    original = read(ENDPOINT/"report.json")
    vocab = FIT80/"fit80-bpe.json"
    assert sha(vocab) == original["vocab_sha256"]
    _, words, _, _ = table(vocab)
    assert len(words) == 1280
    for key,row in original["results"].items():
        i = row["identity"]
        count, scope = (RAW_SAMPLE,2) if i["arm"] == "raw" else (NSAMPLE,1)
        scores = ENDPOINT/key/"logits.npy"
        assert sha(scores) == row["logits_sha256"] and i["identity"] in (0,1)
        logits = np.load(scores, allow_pickle=False)
        assert list(logits.shape) == row["shape"] and row["identity_replayed_exactly"]
        yield key, logits, words[:256] if scope == 2 else words, streams(i["training_seed"],i["identity"],scope,count), {
            "seed":i["training_seed"],"id":i["identity"],"arm":i["arm"],"power":i["power"],
            "source_sha256":sha(scores),"scope":scope,"checkpoint_sha256":i["checkpoint_sha256"]}


def historical_inputs(logit_dir):
    panel = read(HISTORICAL/"protocol.json")
    assert not panel["reference_loaded"] and panel["step_count"] == 16 and panel["batch"] == 1
    requested = {p["identity"]:p for p in panel["requested"]}
    old = read(WEIGHTS/"report.json")
    from cifar10_fm_cost_ledger import FROZEN

    frozen = read(FROZEN)
    words = [bytes.fromhex(value) for value in frozen["words_hex"]]
    reach = pilot.reachability(np.asarray(list(map(len,words))), max(requested[i]["bpe_length"] for i in ARCHIVE_IDS))
    ancestor = None
    for budget in (38,40):
        name = f"bpe-{budget}"
        weight = WEIGHTS/f"{name}.pt"
        weight_hash = sha(weight)
        assert weight_hash == panel["checkpoint"][name] == old["bpe"][str(budget)]["sha256"]
        packet = torch.load(weight, map_location="cpu", weights_only=True)
        binding = packet["binding"]
        assert packet["power"] == budget and binding["arm"] == "bpe" and binding["training_seed"] == ANCHOR_SEED
        assert binding["frozen_protocol_sha256"] == sha(FROZEN)
        assert binding["fit_sha256"] == frozen["roles"]["fit"]
        if ancestor is None:
            ancestor = (binding,packet["state"]["trace"])
        else:
            assert binding == ancestor[0] and packet["state"]["trace"][:len(ancestor[1])] == ancestor[1]
        model = pilot.Endpoint(len(words)).eval()
        model.load_state_dict(packet["state"]["model"], strict=True)
        for identity in ARCHIVE_IDS:
            source = HISTORICAL/name/f"{identity}.npz"
            i = {**requested[identity],"arm_budget":name,"checkpoint_sha256":weight_hash,
                 "manifest_sha256":sha(HISTORICAL/"protocol.json")}
            verified = load(source,i)
            captured = Capture(model)
            row = generate(captured, words, reach, [i])[0]
            assert row[0]["failure"] is None and captured.calls == 16
            for actual, archived in zip(row[1:],verified[1:],strict=True):
                np.testing.assert_array_equal(actual,archived)
            key = f"historic-{budget}-{identity}"
            path = logit_dir/f"{key}.npy"
            np.save(path,captured.last,allow_pickle=False)
            yield key, captured.last, words, streams(ANCHOR_SEED,identity,3,NSAMPLE), {
                "seed":ANCHOR_SEED,"id":identity,"power":budget,"arm":"historical_bpe1000","scope":3,
                "checkpoint_sha256":weight_hash,"logit_sha256":sha(path),"source_sha256":sha(source)}


def pixel_features(images):
    normalized = images.astype(np.float64)/255
    return np.concatenate((normalized.mean(axis=(-3,-2)), normalized.std(axis=(-3,-2)),
           np.abs(np.diff(normalized,axis=-2)).mean(axis=(-3,-2)),
           np.abs(np.diff(normalized,axis=-3)).mean(axis=(-3,-2))),axis=-1)


def compare(vectors, cubic=False):
    left, right = vectors
    scaler = left.shape[1]
    def kernel(a,b):
        dot = a@b.T/scaler
        return (1+dot)**3 if cubic else dot
    aa, bb, ab = kernel(left,left), kernel(right,right), kernel(left,right)
    n = len(left)
    def offdiag(m):
        return (m.sum()-np.trace(m))/(n*(n-1))
    dleft = 2*(aa.diagonal().mean()-offdiag(aa))
    dright = 2*(bb.diagonal().mean()-offdiag(bb))
    cross = float((aa.diagonal()+bb.diagonal()-2*ab.diagonal()).mean())
    h = aa+bb-ab-ab.T
    mmd = float(offdiag(h))
    within = float((dleft+dright)/2)
    assert within > 0 and np.isfinite([within,cross,mmd]).all()
    return {"paired_u": mmd,"within": within,"within_reach": float(dleft), "within_exact":float(dright),
            "effect_ratio": mmd/within,"paired_distance":cross,"paired_distance_ratio":cross/within}


def identity_summary(rows, ids):
    values = np.asarray([rows[i]["deit"]["effect_ratio"] for i in ids])
    seeds = np.asarray([rows[i]["identity"]["seed"] for i in ids])
    rng = np.random.default_rng(BOOTSTRAP)
    blocks = [np.flatnonzero(seeds == s) for s in np.unique(seeds)]
    counts = 8000
    boot = np.column_stack([rng.choice(idx,size=(counts,len(idx)),replace=True) for idx in blocks])
    diffs = values[boot].mean(axis=1)
    seedmeans = {str(seed):float(values[seeds==seed].mean()) for seed in np.unique(seeds)}
    leave = [float(values[seeds != seed].mean()) for seed in np.unique(seeds) if len(seedmeans) > 1]
    lo, hi = np.quantile(diffs,[.025,.975]).tolist()
    verdict = "above" if lo > .10 else "below" if hi < .10 else "unresolved"
    return {"identities":len(ids),"mean":float(values.mean()),"ci95_identity_bootstrap":[lo,hi],
            "seed_means":seedmeans,"leave_one_seed_out":leave,"screen_against_point10":verdict,
            "paired_deit_ratio_mean": float(np.mean([rows[i]["deit"]["paired_distance_ratio"] for i in ids])),
            "paired_rgb_ratio_mean": float(np.mean([rows[i]["rgb"]["paired_distance_ratio"] for i in ids]))}


def run(out,panel):
    expected = read(MMD_ASSETS)["weights"]
    assets = {file:sha(feature.ASSET/file) for file in expected}
    assert assets == expected and assets["pytorch_model.bin"] == feature.WEIGHT_SHA
    write = feature.roles.source.write_result
    logit_dir = out/"historical-logits"
    if panel == "historical":
        logit_dir.mkdir()
    generator = main_inputs() if panel == "main" else historical_inputs(logit_dir)
    rows, gallery, tokens, metadata = {}, {}, {}, {}
    observed_seeds = {}
    begin = perf_counter()
    for key,logits,words,seeds,i in generator:
        for seed in seeds:
            origin = (i["seed"],i["id"],i["scope"])
            prior = observed_seeds.setdefault(int(seed),origin)
            assert prior == origin
        tick = perf_counter()
        ids, img, logz = endpoint_draws(logits, words, seeds)
        if panel == "main" and i["arm"] == "raw":
            np.testing.assert_array_equal(ids[0],ids[1])
            np.testing.assert_array_equal(img[0],img[1])
        if panel == "main":
            parent = read(ENDPOINT/key/"receipt.json")
            np.testing.assert_allclose(logz,parent["condition_log_probability"],atol=1e-9,rtol=0)
        rows[key] = {"identity":i,"log_length_probability":logz,"draw_s":perf_counter()-tick,
                     "valid_count_by_arm":[len(seeds),len(seeds)],"token_count":ids.shape[-1]}
        metadata[key] = {**i,"seeds":[int(s) for s in seeds]}
        gallery[key], tokens[key] = img, ids
        print(key, "freeze and decode", flush=True)
    sampling_s = perf_counter()-begin
    np.savez_compressed(out/"samples.npz",**gallery)
    np.savez_compressed(out/"token-ids.npz",**tokens)
    write(out/"protocol.json",{"panel":panel,"rows":metadata,"archive_features_sha256":sha(MMD_ASSETS),
          "deit_assets":assets,"formal_reference_loaded":False,"archive_role":"existing engineering endpoints",
          "method_order":["reach","exact"],"sample_sha256":sha(out/"samples.npz"),"tokens_sha256":sha(out/"token-ids.npz"),
          "implementation_sha256":sha(Path(__file__)),"feature_extractor_sha256":sha(Path(feature.__file__)),
          "primary_statistic":"per-identity common-stream unbiased poly3 U, divided by mean within-arm squared RKHS distance",
          "bootstrap_seed":BOOTSTRAP,"practical_screen":.10})
    started = perf_counter()
    model = feature.ViTForImageClassification.from_pretrained(str(feature.ASSET),local_files_only=True).eval()
    processor = feature.ViTImageProcessor.from_pretrained(str(feature.ASSET),local_files_only=True)
    feats = {}
    for key, img in gallery.items():
        count = img.shape[1]
        x = feature.features(img.reshape((-1,32,32,3)),model,processor).reshape(2,count,192)
        if rows[key]["identity"]["arm"] == "raw":
            np.testing.assert_array_equal(x[0],x[1])
        feats[key] = x
        values = pixel_features(img)
        rows[key].update({"deit":compare(x,cubic=True),"rgb":compare(img.reshape(2,count,-1).astype(np.float64)/255),
                          "pixel_summary":compare(values),"pixel_summary_centroids":values.mean(1).tolist()})
        print(key, rows[key]["deit"]["effect_ratio"], flush=True)
    timing = perf_counter()-started
    np.savez_compressed(out/"features.npz",**feats)
    bpe = [k for k in rows if rows[k]["identity"]["arm"] != "raw"]
    if panel == "main":
        summary = identity_summary(rows,bpe)
        assert len(rows) == 12 and len(bpe) == 6
        controls = [k for k in rows if k not in bpe]
        assert all(abs(rows[k]["deit"]["paired_u"]) < 1e-12 and abs(rows[k]["deit"]["paired_distance"]) < 1e-12
                   for k in controls)
        summary["raw_controls"] = len(controls)
    else:
        assert len(rows) == 8
        summary = {str(p):identity_summary(rows,[k for k in bpe if rows[k]["identity"]["power"] == p]) for p in (38,40)}
        deltas = [rows[f"historic-40-{i}"]["deit"]["effect_ratio"]-
                  rows[f"historic-38-{i}"]["deit"]["effect_ratio"] for i in ARCHIVE_IDS]
        summary["paired_power40_minus_power38_by_id"] = dict(zip(ARCHIVE_IDS,deltas))
        summary["paired_power40_minus_power38_mean"] = float(np.mean(deltas))
    write(out/"report.json",{"summary":summary,"rows":rows,"sampling_s":sampling_s,"feature_s":timing,
          "feature_sha256":sha(out/"features.npz"),"protocol_sha256":sha(out/"protocol.json"),
          "cpu_peak_working_set_bytes":psutil.Process().memory_info().peak_wset})
    print(summary,flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--panel",choices=("main","historical"),required=True)
    parser.add_argument("--cpu",type=int,required=True)
    args = parser.parse_args()
    psutil.Process().cpu_affinity([args.cpu])
    feature.roles.source.history.configure_cpu()
    run(args.out,args.panel)
