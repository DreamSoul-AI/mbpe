"""Generate and score the frozen dense/rank-5 two-seed RGB8 development panel."""

import argparse
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import psutil
from scipy.special import logsumexp
import torch

import cifar10_bpe80_lowrank_head as prior
import cifar10_bpe80_rank5_joint as joint
from cifar10_discrete_fm_smoke import ASSET, ViTForImageClassification, ViTImageProcessor, features, mmd
from cifar10_fm_blind_decision import frequencies, kernel, sampled_effect
from cifar10_fm_cost_ledger import read, sha
from cifar10_fm_length_template import PLAN, save
from cifar10_fm_sample_shards import generate


ROOT = Path("tmp")
OLD = ROOT/"2026-12-07-cifar-bpe-rank5-joint/run"
SECOND = ROOT/"2026-12-07-cifar-bpe-rank5-length-nll/run/seed291204"
NEAR = ROOT/"2026-12-04-cifar-fit-neighbor/run"
PAIRED_REFERENCE = ROOT/"2026-12-04-cifar-dev-budget24/run"
SECTION = "### 秩 5 联训双初始化的真实 RGB8 先导"
SEEDS = (291203,291204)
LABELS = ("dense","rank5")
BRIDGE = tuple(range(0,12,2))
DRAWS, BOOT_SEED = 1999,29120808


def inputs():
    manifest = read(prior.SAMPLE_MANIFEST)
    neighbor, receipt = [read(NEAR/k) for k in ("manifest.json","report.json")]
    earlier = read(PAIRED_REFERENCE/"report.json")
    assert not manifest["reference_or_formal_outputs_loaded"] and manifest["batch"]==1 and manifest["steps"]==16
    assert not neighbor["formal_reference_loaded"] and not neighbor["formal_outputs_loaded"]
    assert not earlier["formal_reference_or_output_read"]
    assert receipt["manifest_sha256"]==sha(NEAR/"manifest.json")
    assert sha(NEAR/"distance.npz")==receipt["distance_sha256"]
    assert sha(PAIRED_REFERENCE/"features.npz")==earlier["features_sha256"]
    ref = manifest["reference"]
    assert ref["hashes"]==neighbor["diagnostic"] and manifest["feature_assets"]==neighbor["feature_assets"]
    for asset,digest in manifest["feature_assets"].items():
        assert sha(ASSET/asset)==digest
    with np.load(NEAR/"distance.npz",allow_pickle=False) as f:
        assert json.loads(f["meta"].item())["development_roles"]==ref["hashes"]
        reference=f["dev_feat"]
    with np.load(PAIRED_REFERENCE/"features.npz",allow_pickle=False) as f:
        np.testing.assert_array_equal(reference,f["reference"])
    assert reference.shape==(20,192) and np.isfinite(reference).all()
    keys=[{k:r[k] for k in ("identity","flow_seed","constraint_seed","bpe_length")} for r in manifest["pairs"]]
    assert len({r["identity"] for r in keys})==len({r["flow_seed"] for r in keys})==12
    assert all(r["identity"].startswith("mbpe-") and "-dev-v1-" in r["identity"] for r in keys)
    codec = read(prior.CODEC/"report.json")
    assert sha(prior.CODEC/"fit80-bpe.json")==codec["fit80_sha256"]
    words = [bytes.fromhex(w) for w in codec["fit80_words"]]
    assert len(words)==1280 and words[:256]==[bytes([i]) for i in range(256)]
    saved = {}
    prior_audit = read(OLD.parent/"audit/final-readback.json")
    source = read(ROOT/"2026-12-07-cifar-bpe-rank5-length-nll/run/protocol.json")
    assert source["vocabulary_sha256"]==codec["fit80_sha256"] and not source["formal_data_read"]
    for seed,base in zip(SEEDS,(OLD,SECOND),strict=True):
        path = base/"states.pt"
        digest = sha(path)
        if seed == SEEDS[0]:
            assert digest==read(base/"protocol.json")["model_sha256"]==prior_audit["sources"]["states.pt"]
            assert sha(base/"training.json")==prior_audit["sources"]["training.json"]
        else:
            assert digest==read(base/"report.json")["state_sha256"]
            assert source["dev_identities"]==ref["hashes"] and source["fit_identities"]==neighbor["fit"]
        tr = read(base/"training.json")
        assert not tr["formal_data_read"]
        assert [tr[k]["work"] for k in LABELS]==[68854900608,68700360960]
        assert [len(tr[k]["trace"]) for k in LABELS]==[61,221]
        saved[seed] = (path,digest)
    return manifest,keys,reference,words,saved


def make_models(path,seed):
    dense,rank = joint.initialize(seed)
    bridge = deepcopy(rank)
    states = torch.load(path,map_location="cpu",weights_only=True)
    for name,model in (("dense",dense),("rank5",rank),("bridge",bridge)):
        model.load_state_dict(states["rank5-bridge" if name=="bridge" else name],strict=True)
    return {"dense":dense.eval(),"rank5":rank.eval(),"bridge":bridge.eval()}


def endpoint(words, widths, span, reach, address, payload):
    def apply(scores, free, identity, timings):
        start=perf_counter()
        try:
            ids = prior.pilot.feasible_sample(scores,widths,reach,identity["constraint_seed"])
        except ValueError:
            return {"failure":"byte_constraint","free_bytes":int(widths[free].sum())},free,free,np.empty(0,dtype=np.uint8)
        timings["constraint_s"] += perf_counter()-start
        start=perf_counter()
        raw = prior.pilot.pixel_rows(words,ids)
        rgb = prior.pilot.pixels(raw)
        np.testing.assert_array_equal(raw[address],rgb)
        free_bytes = int(widths[free].sum())
        free_rgb = prior.pilot.pixels(prior.pilot.pixel_rows(words,free)) if free_bytes==3072 else np.empty(0,dtype=np.uint8)
        timings["decode_s"] += perf_counter()-start
        length_scores = np.stack([logsumexp(scores[:,widths==length].astype(np.float64),axis=1) for length in span],axis=1)
        length_probs = np.exp(length_scores-logsumexp(length_scores,axis=1,keepdims=True))
        spent = np.cumsum(widths[ids])-widths[ids]
        remaining = 3072-spent[:,None]-span
        supported = (remaining>=0)&reach[np.arange(len(ids)-1,-1,-1)[:,None],remaining.clip(min=0)]
        mass = (length_probs*supported).sum(axis=1)
        assert np.all(mass>0) and np.all(mass<=1+1e-13)
        payload.update(length_prob=length_probs,free_rgb=free_rgb,feasible_mass=mass)
        return {"failure":None,"free_bytes":free_bytes},ids,free,rgb
    return apply


def sample_one(model,words,reach,span,widths,key,out,seed,arm,index):
    yy,xx,cc = np.indices((32,32,3))
    address = 12*(16*(yy//2)+xx//2)+6*(yy%2)+3*(xx%2)+cc
    extras,timing = {},{}
    bound = {**key,"seed":seed,"arm":arm,"index":index,"steps":16}
    start = perf_counter()
    status,ids,free,rgb = generate(model,words,None,[key],timings=timing,endpoint=endpoint(words,widths,span,reach,address,extras))[0]
    record = {**bound,**status,"legal_bytes":0,"free_exact":False,"elapsed_s":perf_counter()-start,"timing":timing}
    if status["failure"] is None:
        assert len(ids)==len(free)==key["bpe_length"] and rgb.dtype==np.uint8 and rgb.shape==(32,32,3)
        legal_hist = np.asarray([(widths[ids]==w).sum() for w in span],dtype=np.int64)
        free_hist = np.asarray([(widths[free]==w).sum() for w in span],dtype=np.int64)
        record.update(legal_bytes=int(legal_hist@span),free_exact=bool(status["free_bytes"]==3072),
                      expected_bytes=float((extras["length_prob"]@span).sum()),
                      mean_neg_log_feasible_mass=float(-np.log(extras["feasible_mass"]).mean()),
                      free_length_histogram=free_hist.tolist(),legal_length_histogram=legal_hist.tolist())
        assert record["legal_bytes"]==3072 and int(free_hist@span)==status["free_bytes"]
    file = out/"samples"/f"seed{seed}-{arm}-{index:02}.npz"
    np.savez_compressed(file,ids=ids,free=free,rgb=rgb,span=span,
                        meta=json.dumps(bound,sort_keys=True),**extras)
    record.update(sha256=sha(file),rgb_sha256=sha256(rgb.tobytes()).hexdigest())
    return record,rgb,extras.get("free_rgb",np.empty(0,dtype=np.uint8))


def paired_scores(features_by_seed,reference,classes,first,second):
    n = len(features_by_seed[SEEDS[0]][first])
    rng = np.random.default_rng(BOOT_SEED)
    wr = frequencies(rng,classes,DRAWS)
    wg = frequencies(rng,np.zeros(n,dtype=np.uint8),DRAWS)
    summaries,points,draws = {},[],[]
    for seed in SEEDS:
        a,b = (features_by_seed[seed][arm] for arm in (first,second))
        absolute = [mmd(x,reference) for x in (a,b)]
        point = absolute[1]-absolute[0]
        draw = sampled_effect(kernel(b,b)-kernel(a,a),kernel(b,reference)-kernel(a,reference),wg,wr)
        summaries[str(seed)] = {"scores":dict(zip((first,second),absolute,strict=True)),"delta":point,
                                "basic95":(2*point-np.quantile(draw,[.975,.025])).tolist()}
        points.append(point)
        draws.append(draw)
    mean,pooled = float(np.mean(points)),np.mean(draws,axis=0)
    return {"n_per_arm_per_seed":n,"by_seed":summaries,"fixed_seed_mean_delta":mean,
            "fixed_seed_mean_basic95":(2*mean-np.quantile(pooled,[.975,.025])).tolist()},np.stack(draws)


def cell_summary(rows,span):
    valid = [r for r in rows if r["failure"] is None]
    ret = {"requested":len(rows),"valid":len(valid),"free_exact":sum(r["free_exact"] for r in rows),
           "failures":[r["failure"] for r in rows if r["failure"] is not None]}
    if valid:
        free,legal = [np.sum([r[f"{tag}_length_histogram"] for r in valid],axis=0) for tag in ("free","legal")]
        ret.update(mean_abs_free_length_error=float(np.mean([abs(r["free_bytes"]-3072) for r in valid])),
                   mean_free_bytes=float(np.mean([r["free_bytes"] for r in valid])),
                   mean_expected_bytes=float(np.mean([r["expected_bytes"] for r in valid])),
                   mean_neg_log_feasible_mass=float(np.mean([r["mean_neg_log_feasible_mass"] for r in valid])),
                   free_multi_token_share=float(free[span>1].sum()/free.sum()),
                   legal_multi_token_share=float(legal[span>1].sum()/legal.sum()))
    return ret


def run(out):
    start = perf_counter()
    frozen = out/"frozen-plan.md"
    text=PLAN.read_text(encoding="utf-8").split(SECTION,1)[1].split("\n### ",1)[0]
    frozen.write_text(SECTION+text,encoding="utf-8")
    panel,keys,reference,words,states = inputs()
    protocol = {"source":sha(Path(__file__)),"frozen_plan":sha(frozen),"sample_source":sha(prior.SAMPLE_MANIFEST),
                "keys":keys,"seeds":SEEDS,"states":{str(k):v[1] for k,v in states.items()},"reference":panel["reference"],
                "feature_assets":panel["feature_assets"],"bridge_indices":BRIDGE,"bootstrap_seed":BOOT_SEED,
                "draws":DRAWS,"formal_data_read":False}
    save(out/"protocol.json",protocol)
    (out/"samples").mkdir()
    widths=np.asarray(list(map(len,words)))
    span=np.unique(widths)
    reach=prior.pilot.reachability(widths,max(r["bpe_length"] for r in keys))
    records,images,free_images = {},{},{}
    model_sets = {seed:make_models(states[seed][0],seed) for seed in SEEDS}
    for seed in SEEDS:
        records[seed],images[seed],free_images[seed] = {},{},{}
        for label in LABELS:
            items = [sample_one(model_sets[seed][label],words,reach,span,widths,keys[i],out,seed,label,i) for i in range(12)]
            records[seed][label],images[seed][label],free_images[seed][label] = [list(t) for t in zip(*items,strict=True)]
            print("Generated",seed,label,len(items),flush=True)
    archive_matches=[]
    for name in LABELS:
        for i in range(2):
            old,new = OLD/f"sample-{name}-{i}.npz",out/"samples"/f"seed291203-{name}-{i:02}.npz"
            with np.load(old,allow_pickle=False) as a, np.load(new,allow_pickle=False) as b:
                archive_matches.append(all(np.array_equal(a[k],b[k]) for k in ("ids","free","rgb")))
    complete = all(all(r["failure"] is None for r in records[s][arm]) for s in SEEDS for arm in LABELS)
    if complete and all(archive_matches):
        for seed in SEEDS:
            items = [sample_one(model_sets[seed]["bridge"],words,reach,span,widths,keys[i],out,seed,"bridge",i) for i in BRIDGE]
            records[seed]["bridge"],images[seed]["bridge"],free_images[seed]["bridge"] = [list(t) for t in zip(*items,strict=True)]
            print("Generated",seed,"bridge",len(items),flush=True)
    summary = {str(s):{name:cell_summary(rows,span) for name,rows in by_arm.items()} for s,by_arm in records.items()}
    bridge_complete = complete and all(archive_matches) and all(summary[str(s)]["bridge"]["valid"]==len(BRIDGE) for s in SEEDS)
    free_complete = complete and all(summary[str(s)][arm]["free_exact"]==12 for s in SEEDS for arm in LABELS)
    results,arrays,boot = {},{"reference":reference},{}
    if complete and all(archive_matches):
        model = ViTForImageClassification.from_pretrained(str(ASSET),local_files_only=True).eval()
        proc = ViTImageProcessor.from_pretrained(str(ASSET),local_files_only=True)
        classes = np.asarray(panel["reference"]["classes"])
        f = {seed:{arm:features(np.stack(images[seed][arm]),model,proc) for arm in
                   (*LABELS,"bridge") if arm!="bridge" or bridge_complete} for seed in SEEDS}
        for s,arms in f.items():
            arrays.update({f"seed{s}_{arm}":value for arm,value in arms.items()})
        results["main"],boot["main"] = paired_scores(f,reference,classes,"dense","rank5")
        if bridge_complete:
            small = {s:{k:v if k=="bridge" else v[list(BRIDGE)] for k,v in arms.items()} for s,arms in f.items()}
            for name,a,b in (("same_updates","dense","bridge"),("additional_updates","bridge","rank5"),("bridge_subset_main","dense","rank5")):
                results[name],boot[name] = paired_scores(small,reference,classes,a,b)
            np.testing.assert_allclose(boot["same_updates"]+boot["additional_updates"],boot["bridge_subset_main"],atol=1e-12)
        if free_complete:
            free_f = {s:{k:features(np.stack(free_images[s][k]),model,proc) for k in LABELS} for s in SEEDS}
            results["free"],boot["free"] = paired_scores(free_f,reference,classes,"dense","rank5")
    promote = "main" in results and all(v["delta"]<0 for v in results["main"]["by_seed"].values()) and results["main"]["fixed_seed_mean_basic95"][1]<0
    np.savez_compressed(out/"features.npz",**arrays)
    np.savez_compressed(out/"bootstrap.npz",**boot)
    save(out/"report.json",{"promotion":promote,"complete":complete,"bridge_complete":bridge_complete,
        "free_panel_complete":free_complete,"records":records,"endpoints":summary,"quality":results,
        "features_sha256":sha(out/"features.npz"),"bootstrap_sha256":sha(out/"bootstrap.npz"),
        "archive_equivalence_samples":sum(archive_matches),"seconds":perf_counter()-start,"formal_data_read":False})
    print("Main development MMD2",results.get("main"),"promote",promote,flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",type=Path,required=True)
    args=cli.parse_args()
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    args.out.mkdir(parents=True,exist_ok=False)
    run(args.out)
