"""One prospectively sized panel for two frozen width-head checkpoints."""

from argparse import ArgumentParser
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import psutil
import torch
from PIL import Image

import cifar10_fm_frequency_bands as bands
import cifar10_fm_width_distill as old


ROOT = Path("tmp/2026-12-11-cifar-width-distill-panel")
PRIOR = old.ROOT/"run-r01"
ENGINEERING = Path("tmp/2026-12-04-cifar-endpoint24/run/manifest.json")
PRIOR_WIDTHS = Path("tmp/2026-12-02-cifar-bpe-fit80/verified/streams.npz")
PRIOR_ROLE = PRIOR_WIDTHS.with_name("report.json")
ARM = ("dense","distill")
DOMAIN = "cifar10-width-distill-dev-panel-v1"
N, DRAWS, NI = 36, 1999, 1.0
PAIR, WIDTH = old.PAIR, old.width


def read(path):
    return PAIR.read(path)


def digest(value):
    return sha256(value.tobytes()).hexdigest()


def key_integer(slot, role):
    return int.from_bytes(sha256(f"{DOMAIN}:{slot}:{role}".encode()).digest()[:8],"little")


def freeze(out):
    WIDTH.memory()
    gate = read(ROOT/"precision.json")
    for p,h in gate["inputs"].items():
        assert PAIR.sha(Path(p)) == h
    assert gate["proceed"] and gate["frozen_n_new"] == N and gate["planning_without_old_point"]["36"]["upper_halfwidth_95_normal"] < NI
    frozen = read(PRIOR/"frozen.json")
    source = read(PRIOR_ROLE)
    engineering = read(ENGINEERING)
    assert not frozen["formal_or_sealed_read"] and not source["formal_reference_loaded"]
    assert not engineering["official_manifest_accessed"] and not engineering["reference_loaded"]
    assert source["fit_identity"] == frozen["fit"] and len(set(frozen["fit"]+frozen["dev"])) == 100
    assert PAIR.sha(PRIOR_WIDTHS) == source["streams_sha256"]
    with np.load(PRIOR_WIDTHS,allow_pickle=False) as stored:
        lengths = stored["fit80_lengths"]
    assert lengths.shape == (80,) and 0 < lengths.min() <= lengths.max() <= 3072
    old_names = {row["identity"] for row in frozen["identities"]}
    old_flows = {row["flow_seed"] & 0xffffffff for row in frozen["identities"]}
    old_seeds = {row["constraint_seed"] for row in frozen["identities"]}
    for row in engineering["rows"].values():
        old_names.add(row["id"])
        old_flows.add(row["flow_seed"] & 0xffffffff)
        old_seeds.update(row["endpoint_seeds"])
    panel = []
    for i in range(N):
        row = {"identity":f"{DOMAIN}-{i:02}","slot":i,"flow_seed":0xA7000000|(key_integer(i,"flow")&0xffffff),
               "constraint_seed":key_integer(i,"constraint"),
               "fit_length_index":int(np.random.default_rng(key_integer(i,"length")).integers(len(lengths)))}
        row["bpe_length"] = int(lengths[row["fit_length_index"]])
        row["order"] = list(ARM if i%2==0 else ARM[::-1])
        assert row["identity"] not in old_names and row["flow_seed"] not in old_flows and row["constraint_seed"] not in old_seeds
        old_names.add(row["identity"])
        old_flows.add(row["flow_seed"])
        old_seeds.add(row["constraint_seed"])
        panel.append(row)
    paths = {"dense":old.PARENT/"dense.pt","distill":PRIOR/"distill.pt"}
    assert PAIR.sha(paths["dense"])==frozen["teacher_checkpoint_sha256"]
    assert PAIR.sha(paths["distill"])==read(PRIOR/"student-training.json")["students"]["distill"]["sha256"]
    fit_role = read(WIDTH.PARENT/"inputs-lock.json")
    assert fit_role["fit"] == frozen["fit"] and fit_role["ref"] == frozen["dev"] and not fit_role["formal_read"]
    files = (Path(__file__), Path(WIDTH.__file__), Path(bands.__file__), ROOT/"precision.json", ROOT/"protocol.md",
             PRIOR/"frozen.json", PRIOR/"features.npz", PRIOR_WIDTHS, PRIOR_ROLE, ENGINEERING, PAIR.WORDS,
             WIDTH.PARENT/"inputs-lock.json", *paths.values())
    binding = {"assets":{str(p):PAIR.sha(p) for p in files}, "frozen_pairs":N,"training_seed":WIDTH.SEED,"steps":16,
               "identities":panel,"fit":frozen["fit"],"dev":frozen["dev"],"feature_assets":fit_role["feature_assets"],
               "prior_lengths":lengths.tolist(),"checkpoints":{a:{"path":str(p),"sha256":PAIR.sha(p)} for a,p in paths.items()},
               "reference_role":"same 20 seen development items, disjoint from fit80","bootstrap_draws":DRAWS,
               "bootstrap_seed":PAIR.base.CALIBRATION,"noninferiority_upper_margin":NI,
               "single_look":True,"formal_or_sealed_read":False}
    out.mkdir(exist_ok=False)
    PAIR.save(out/"frozen.json",binding)
    print("frozen new engineering pairs",len(panel),[r["bpe_length"] for r in panel],flush=True)


def load_lock(out):
    lock = read(out/"frozen.json")
    assert lock["frozen_pairs"] == N and lock["steps"] == 16 and lock["single_look"]
    assert not lock["formal_or_sealed_read"] and lock["noninferiority_upper_margin"] == NI
    assert all(PAIR.sha(Path(p)) == h for p,h in lock["assets"].items())
    return lock


def synthesize(out):
    WIDTH.memory()
    lock = load_lock(out)
    assert not torch.cuda.is_initialized()
    codec = PAIR.med.baseline.table(PAIR.WORDS)
    words = codec[1]
    dense = PAIR.NATIVE_ENDPOINT(len(words))
    distill = PAIR.NATIVE_ENDPOINT(len(words))
    layout = WIDTH.WidthLayout(words)
    distill.head = WIDTH.WidthProjection(dense.head,layout)
    models = {"dense":dense,"distill":distill}
    loading = {}
    for arm,name in (("dense","model"),("distill","state")):
        tick = perf_counter()
        state = torch.load(lock["checkpoints"][arm]["path"],map_location="cpu",weights_only=True)
        models[arm].load_state_dict(state[name],strict=True)
        models[arm].eval()
        loading[arm] = perf_counter()-tick
    del state
    assert WIDTH.trunk_hash(dense) == WIDTH.trunk_hash(distill)
    folder = out/"samples"
    folder.mkdir(exist_ok=False)
    records = []
    for i,key in enumerate(lock["identities"]):
        if i%6 == 0:
            WIDTH.memory()
        captured = {}
        for arm in key["order"]:
            p = folder/f"{arm}-{i:02}"
            start = perf_counter()
            try:
                row = WIDTH.generate(models[arm],"dense" if arm=="dense" else "width",layout,words,codec,key,p)
                row.update({"npz_sha256":PAIR.sha(p.with_suffix(".npz")),"png_sha256":PAIR.sha(p.with_suffix(".png"))})
            except (AssertionError,RuntimeError,ValueError) as exc:
                row = {"failure":f"{type(exc).__name__}: {exc}","failed_call_s":perf_counter()-start}
            captured[arm] = row
        a,b = (captured[arm] for arm in ARM)
        if a["failure"] is None and b["failure"] is None:
            if a["initial_noise_sha256"] != b["initial_noise_sha256"] or a["refresh_sha256"] != b["refresh_sha256"]:
                b["failure"] = "shared initial noise or refresh mismatch"
        records.append({"identity":key,"arms":captured})
        print(i, [captured[a]["failure"] for a in ARM],flush=True)
    PAIR.save(out/"generation.json",{"frozen_sha256":PAIR.sha(out/"frozen.json"),"per_arm_attempts":N,"rows":records,
               "cold_checkpoint_load_wall_s":loading,"formal_or_sealed_read":False,"updated":datetime.now().astimezone().isoformat()})


def band_values(rgb):
    fine, high = bands.decompose(rgb.astype(np.float64)/255.)
    axes = (-3,-2,-1)
    return {"low_rms":np.sqrt((fine**2).mean(axis=axes)),"high_rms":np.sqrt((high**2).mean(axis=axes))}


def summarize_generation(rows):
    result = {}
    for a in ARM:
        cut = [x["arms"][a] for x in rows if x["arms"][a]["failure"] is None]
        result[a] = {"attempted":N,"legal":len(cut),"failed":N-len(cut),
             "free_exact_3072":sum(x["free_decoded_bytes"]==3072 for x in cut),
             "median_wall_s":float(np.median([x["wall_s"] for x in cut])) if cut else None,
             "median_dp_s":float(np.median([x["dp_s"] for x in cut])) if cut else None,
             "median_logP_3072":float(np.median([x["log_mass"] for x in cut])) if cut else None,
             "median_free_bytes":float(np.median([x["free_decoded_bytes"] for x in cut])) if cut else None,
             "actual_summed_forward_flop":sum(x["convolution_and_projection_flop"] for x in cut)}
    pairs = [(r["arms"]["dense"],r["arms"]["distill"]) for r in rows
             if all(r["arms"][a]["failure"] is None for a in ARM)]
    return result, (float(np.median([1-b["wall_s"]/a["wall_s"] for a,b in pairs])) if pairs else None)


def decode_panel(out, rows):
    folder = out/"samples"
    images = {a:[] for a in ARM}
    width_counts = {a:[] for a in ARM}
    for i,r in enumerate(rows):
        for a in ARM:
            p = folder/f"{a}-{i:02}"
            entry = r["arms"][a]
            assert PAIR.sha(p.with_suffix(".png")) == entry["png_sha256"]
            assert PAIR.sha(p.with_suffix(".npz")) == entry["npz_sha256"]
            with Image.open(p.with_suffix(".png")) as decoded:
                img = np.asarray(decoded).copy()
            with np.load(p.with_suffix(".npz"),allow_pickle=False) as record:
                np.testing.assert_array_equal(img,record["rgb"])
                chosen = record["width_groups"]
                width_counts[a].append(np.bincount(chosen,minlength=8))
            assert img.shape == (32,32,3) and img.dtype==np.uint8 and digest(img)==entry["rgb_sha256"]
            images[a].append(img)
    return {a:np.stack(rows) for a,rows in images.items()}, width_counts


def score(out):
    WIDTH.memory()
    lock = load_lock(out)
    generated = read(out/"generation.json")
    assert PAIR.sha(out/"frozen.json")==generated["frozen_sha256"] and not generated["formal_or_sealed_read"]
    rows = generated["rows"]
    assert [r["identity"] for r in rows] == lock["identities"] and len(rows)==N
    timing,gain = summarize_generation(rows)
    lock_path = out/"single-scoring-start.json"
    # Mark even the invalid-panel case so a missing pair cannot be dropped and rescored.
    with lock_path.open("x",encoding="utf8") as file:
        json.dump({"at":datetime.now().astimezone().isoformat(),"generated_sha256":PAIR.sha(out/"generation.json"),
                   "frozen_sha256":PAIR.sha(out/"frozen.json"),"normal_attempts":N},file,indent=2)
    if any(timing[a]["failed"] for a in ARM):
        PAIR.save(out/"report.json",{"decision":"unresolved_failed_denominator","runtime":timing,
            "one_look":True,"frozen_n_pairs":N,"formal_or_sealed_read":False})
        return
    panel,word_counts = decode_panel(out,rows)
    # Source images are reused for the predeclared band diagnostics; main scoring
    # uses the byte-bound archived features from exactly the same reference.
    source = PAIR.LOW/"inputs.npz"
    roles = read(PAIR.LOW/"protocol.json")
    assert not roles["formal_data_read"] and PAIR.sha(source) == roles["sources"][str(source)]
    assert roles["reference"] == lock["dev"] and roles["fit"] == lock["fit"]
    with np.load(source,allow_pickle=False) as data:
        ref = data["reference"]
    assert list(map(PAIR.med.hash_array,ref)) == lock["dev"]
    with np.load(PRIOR/"features.npz",allow_pickle=False) as stored:
        ref_feats = stored["reference"]
    assert ref_feats.shape == (20,192)
    metric = PAIR.base.metric
    asset = metric.cover.ASSET
    assert all(PAIR.sha(asset/f)==h for f,h in lock["feature_assets"].items())
    model = metric.ViTForImageClassification.from_pretrained(str(asset),local_files_only=True).eval()
    processor = metric.ViTImageProcessor.from_pretrained(str(asset),local_files_only=True)
    vectors = {a:metric.cover.features(panel[a],model,processor) for a in ARM}
    rng = np.random.default_rng(lock["bootstrap_seed"])
    gen_draw = metric.frequencies(rng,np.zeros(N,dtype=np.uint8),DRAWS)
    ref_draw = metric.frequencies(rng,np.asarray(roles["labels"]),DRAWS)
    absolute, draws = {},{}
    for a in ARM:
        probe = metric.Decomposition(vectors[a],ref_feats,ref_feats)
        absolute[a] = float(probe.evaluate(unbiased=True)[0,0])
        draws[a] = probe.evaluate(gen_draw,ref_draw,unbiased=True)[:,0]
    delta = absolute["distill"]-absolute["dense"]
    paired = PAIR.base.summarize(delta,draws["distill"]-draws["dense"])
    lo,hi = paired["conditional_95_basic"]
    diagnostic = {}
    ref_bands = band_values(ref)
    freq = {a:band_values(panel[a]) for a in ARM}
    for band in ref_bands:
        effects = freq["distill"][band]-freq["dense"][band]
        sampled = gen_draw@effects/N
        item = PAIR.base.summarize(float(effects.mean()),sampled)
        diagnostic[band] = item | {a+"_mean":float(values[band].mean()) for a,values in freq.items()} | {
            "shared_reference_mean":float(ref_bands[band].mean())}
    np.savez_compressed(out/"features.npz",reference=ref_feats,labels=np.asarray(roles["labels"]),**vectors)
    np.savez_compressed(out/"bootstrap.npz",generation_weights=gen_draw,reference_weights=ref_draw,**draws)
    result = {"decision":"development_noninferior" if hi<=NI else "exclude_at_margin" if lo>NI else "unresolved",
              "absolute_MMD2":absolute,"distill_minus_dense":paired,"margin":NI,"n_new_pairs":N,
              "runtime":timing,"paired_runtime_gain":gain,"band_diagnostic":diagnostic,
              "selected_width_counts":{a:np.stack(x).sum(0).tolist() for a,x in word_counts.items()},
              "reference_count":len(ref),"single_look":True,"not_pooled_with_old_12":True,
              "features_sha256":PAIR.sha(out/"features.npz"),"formal_or_sealed_read":False}
    PAIR.save(out/"report.json",result)
    print(result,flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("freeze","generate","score"))
    parser.add_argument("--out",required=True,type=Path)
    cfg = parser.parse_args()
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    {"freeze":freeze,"generate":synthesize,"score":score}[cfg.phase](cfg.out)
