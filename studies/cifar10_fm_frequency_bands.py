"""Diagnose two-budget development quality on fixed low and high pixel bands."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import psutil

from cifar10_fm_cost_ledger import read, sha
from cifar10_fm_length_template import PLAN, save


OLD = Path("tmp/2026-12-04-cifar-dev-budget/run")
NEW = Path("tmp/2026-12-04-cifar-dev-budget24/run")
NEAR = Path("tmp/2026-12-04-cifar-fit-neighbor/run")
CELLS = ("raw38","bpe80-38","raw40","bpe80-40")
COEFF = {"gap38":(-1,1,0,0),"gap40":(0,0,-1,1),"raw_response":(-1,0,1,0),
         "bpe_response":(0,-1,0,1),"gap_change":(1,-1,-1,1)}
TAPS = np.asarray([1,4,6,4,1],dtype=np.float64)/16
SEED, DRAWS, COHORT = 291208021, 3999, 12


def digest(x):
    return sha256(x.tobytes()).hexdigest()


def shard_images(folder, manifest, cell, manifest_hash):
    bundle = read(folder/f"gen-{cell}.json")
    assert bundle["manifest_sha256"] == manifest_hash
    pairs = manifest["pairs"]
    images = []
    identity_keys = ("identity","training_seed","flow_seed","constraint_seed","bpe_length")
    for pair, item in zip(pairs,bundle["rows"],strict=True):
        assert all(item[k] == pair[k] for k in identity_keys) and item["failure"] is None
        base = cell.removesuffix("-replay")
        assert item["checkpoint_sha256"] == manifest["slots"][cell]["sha256"]
        assert item["power"] == (38 if base.endswith("38") else 40)
        assert item["tensor_batch"] == 1 and item["steps"] == 16
        path = folder/"samples"/f"{cell}-{pair['identity']}.npz"
        assert path == Path(item["path"]) and sha(path)==item["sha256"]
        with np.load(path,allow_pickle=False) as saved:
            meta = json.loads(saved["meta"].item())
            assert all(meta[k]==item[k] for k in (*identity_keys,"cell","power","steps","checkpoint_sha256"))
            assert meta["failure"] is None and meta["manifest_sha256"] == manifest_hash
            rgb = saved["rgb"]
            assert rgb.shape == (32,32,3) and rgb.dtype == np.uint8
            assert digest(rgb) == item["rgb_sha256"] == meta["payload_sha256"]["rgb"]
            images.append(rgb)
    return np.stack(images)


def assets():
    old,new = (read(path/"manifest.json") for path in (OLD,NEW))
    old_report,new_report = (read(path/"report.json") for path in (OLD,NEW))
    old_sha,new_sha = (sha(path/"manifest.json") for path in (OLD,NEW))
    assert old_sha==old_report["manifest_sha256"] and new_sha==new_report["manifest_sha256"]
    assert all(row["state"]=="complete" for row in (old_report,new_report))
    assert not old["reference_or_formal_outputs_loaded"] and not new["formal_reference_or_output_read"]
    assert not old_report["reference_or_formal_outputs_loaded"] and not new_report["formal_reference_or_output_read"]
    assert old_report["raw38_choice"] == "archive_after_pixel_exact_replay" and old_report["raw38_different_images"] == 0
    assert old["reference"] == new["reference"] and tuple(new["cells"])==CELLS
    assert all(sha(Path(p))==v for p,v in new["parents"].items())
    old_ids = [row["identity"] for row in old["pairs"]]
    new_ids = [row["identity"] for row in new["pairs"]]
    assert old_ids == new["old_identities"] and len(set(old_ids+new_ids)) == 2*COHORT
    assert {p["training_seed"] for p in old["pairs"]+new["pairs"]} == {291203}
    assert len({p["flow_seed"] for p in old["pairs"]+new["pairs"]}) == 2*COHORT
    near = read(NEAR/"report.json")
    assert near["distance_sha256"] == sha(NEAR/"distance.npz")
    ix = np.asarray([p["archive_indices"] for p in old["pairs"]])
    with np.load(NEAR/"distance.npz",allow_pickle=False) as data:
        early = data["generated"][ix]
        reference = data["dev"]
    assert reference.shape == (20,32,32,3) and reference.dtype == np.uint8
    assert [digest(row) for row in reference] == old["reference"]["hashes"]
    for i,entry in enumerate(old["pairs"]):
        for j,arm in enumerate(("raw","bpe80")):
            archived = near["images"][ix[i,j]]
            assert archived["identity"] == entry["identity"] and archived["arm"] == arm and archived["failure"] is None
            assert digest(early[i,j]) == entry["rgb_sha256"][j] == archived["rgb_sha256"]
            assert archived["checkpoint_sha256"] == new["slots"][CELLS[j]]["sha256"]
    for cell in CELLS[2:]:
        assert old["slots"][cell]["sha256"] == new["slots"][cell]["sha256"]
    old_panel = np.stack([early[:,0],early[:,1],*(shard_images(OLD,old,c,old_sha) for c in CELLS[2:])])
    new_panel = np.stack([shard_images(NEW,new,c,new_sha) for c in CELLS])
    panel = np.concatenate([old_panel,new_panel],axis=1)
    assert panel.shape == (4,24,32,32,3) and panel.dtype==np.uint8
    # Feature archive was produced from exactly these prepared panels and this reference.
    assert new_report["features_sha256"] == sha(NEW/"features.npz")
    with np.load(NEW/"features.npz",allow_pickle=False) as old_features:
        feats,ref_feats = old_features["combined"],old_features["reference"]
    assert feats.shape == (4,24,192) and ref_feats.shape == (20,192)
    return panel,reference,old["reference"]["fixed_split"],new_report,old_ids+new_ids,feats,ref_feats


def decompose(x):
    low = x.copy()
    for axis in (-3,-2):
        padding = [(0,0)]*x.ndim
        padding[axis] = (2,2)
        p = np.pad(low,padding,mode="reflect")
        windows = np.lib.stride_tricks.sliding_window_view(p,5,axis=axis)
        low = np.einsum("...i,i->...",windows,TAPS)
    return low,x-low


def describe(x):
    low,high = decompose(x)
    batch_shape = x.shape[:-3]
    tiles = high.reshape(*batch_shape,4,8,4,8,3)
    local = np.sqrt(np.mean(tiles**2,axis=(-4,-2))).reshape(*batch_shape,48)
    gradients = [np.sqrt(np.mean(np.diff(high,axis=axis)**2,axis=(-3,-2))/2) for axis in (-2,-3)]
    directions = np.concatenate(gradients,axis=-1)
    return {"low":low.reshape(*batch_shape,3072)/np.sqrt(3072),
            "high":np.concatenate([local/np.sqrt(2*48),directions/np.sqrt(2*6)],axis=-1),
            "low_color_means":low.mean(axis=(-3,-2)),"high_RMS":np.sqrt(np.mean(high**2,axis=(-3,-2))),
            "high_directional_RMS":directions}


def dist(a,b):
    # Direct differences also keep exactly matched images at distance zero.
    return np.linalg.norm(a[:,None,:]-b[None,:,:],axis=-1)


def measures(panel,reference):
    return np.stack([dist(x,x) for x in panel]),np.stack([dist(x,reference) for x in panel]),dist(reference,reference)


def estimate(geometry, weights=None, ref_indices=None):
    gg,gr,rr = geometry
    w = np.ones((1,gg.shape[1])) if weights is None else np.atleast_2d(weights)
    ref = np.arange(len(rr)) if ref_indices is None else ref_indices
    each = w @ gg
    denom = w.sum(1)**2-np.sum(w*w,axis=1)
    inside = np.sum(each*w[None,:,:],axis=-1)/denom[None,:]
    cross = (w @ gr[:,:,ref].mean(-1).T).T / w.sum(1)[None,:]
    ref_within = rr[np.ix_(ref,ref)].sum()/(len(ref)*(len(ref)-1))
    return (2*cross-inside-ref_within).T


def contrasts(points):
    return {key:np.asarray(points)@row for key,row in COEFF.items()}


def details(geometry, cuts, weights):
    gg,gr,rr = geometry
    n = gg.shape[1]
    full = estimate(geometry)[0]
    contrib = 2*gr.mean(-1)-gg.sum(-1)/(n-1)-rr.sum()/(len(rr)*(len(rr)-1))
    np.testing.assert_allclose(contrib.mean(1),full,atol=1e-15)
    delta = contrasts(full)
    replicas = contrasts(estimate(geometry,weights))
    split_draws = [contrasts(estimate(geometry,ref_indices=part)[0]) for part in cuts]
    w = np.vstack([np.arange(n)<COHORT,np.arange(n)>=COHORT])
    cohorts = contrasts(estimate(geometry,w))
    leave = contrasts(estimate(geometry,1-np.eye(n)))
    return {"absolute":dict(zip(CELLS,full.tolist(),strict=True)),
            "contrasts":{k:{"point":float(v),"percentile95":np.quantile(replicas[k],[.025,.975]).tolist(),
                 "simultaneous95":np.quantile(replicas[k],[.00625,.99375]).tolist(),
                 "cohorts_old_new":cohorts[k].tolist(),"reference_splits":[float(s[k]) for s in split_draws],
                 "leave_one_range":[float(leave[k].min()),float(leave[k].max())]} for k,v in delta.items()}}, contrib,replicas


def supports(result):
    d = result["contrasts"]
    early,narrow = d["gap38"], d["gap_change"]
    return {"early_negative_interval":early["simultaneous95"][1]<0,
            "narrow_positive_interval":narrow["simultaneous95"][0]>0,
            "cohorts_and_reference_splits_correct_direction":(max(early["cohorts_old_new"]+early["reference_splits"])<0
                and min(narrow["cohorts_old_new"]+narrow["reference_splits"])>0)}


def synthetic():
    y,x = np.indices((32,32))
    wave = ((x+y)%2)*2-1
    images = (.4+np.arange(8)[:,None,None,None]/128 + x[None,:,:,None]/2048 + y[None,:,:,None]/2048
              + np.array([0.,1.,2.])[None,None,None,:]/64 + wave[None,:,:,None]/64)
    color = images+np.array([1.,0.,-1.])[None,None,None,:]/16
    texture = images+wave[None,:,:,None]/16
    assert min(color.min(),texture.min())>0 and max(color.max(),texture.max())<1
    variants = [describe(a) for a in (images,color,texture)]
    result = {}
    for label,i in (("low_only",1),("high_only",2)):
        result[label] = {}
        for band in ("low","high"):
            base,test = variants[0][band],variants[i][band]
            score = estimate(measures([base,test],base))[0]
            result[label][band] = {"mean_paired_norm":float(np.linalg.norm(test-base,axis=1).mean()),
                                   "energy_change":float(score[1]-score[0])}
    for label,target,other in (("low_only","low","high"),("high_only","high","low")):
        assert result[label][target]["mean_paired_norm"]>0 and result[label][target]["energy_change"]>0
        assert result[label][other]["mean_paired_norm"]<1e-14 and abs(result[label][other]["energy_change"])<1e-14
    return result


def original_total(report, panel, ref):
    def kern(a,b):
        return (1+a@b.T/192)**3

    def within(rows):
        gram = kern(rows,rows)
        return (gram.sum()-np.trace(gram))/(len(rows)*(len(rows)-1))

    p = [float(within(cell)+within(ref)-2*kern(cell,ref).mean()) for cell in panel]
    locked = report["pooled_point"]
    np.testing.assert_allclose(p,[locked["mmd2"][c] for c in CELLS],atol=1e-12,rtol=0)
    q = contrasts(p)
    for key,value in q.items():
        original_name = {"bpe_response":"bpe80_response"}.get(key,key)
        assert abs(value-locked[original_name])<1e-12
    return {"absolute":locked["mmd2"],"contrasts":report["pooled_contrasts"],"point":locked,
            "source_report_sha256":sha(NEW/"report.json"),"no_frequency_analysis_in_total":True}


def run(out):
    frozen = out/"frozen-plan.md"
    frozen.write_bytes(PLAN.read_bytes())
    started = perf_counter()
    fixtures = synthetic()
    src,ref,cuts,prior,identities,features,ref_features = assets()
    total = original_total(prior,features,ref_features)
    rng = np.random.default_rng(SEED)
    draws = np.concatenate([rng.integers(COHORT,size=(DRAWS,COHORT)),COHORT+rng.integers(COHORT,size=(DRAWS,COHORT))],axis=1)
    weights = np.stack([np.bincount(row,minlength=24) for row in draws])
    panel,reference = describe(src.astype(np.float64)/255),describe(ref.astype(np.float64)/255)
    bands,assess,by_image,archive = {},{},{},{}
    for band in ("low","high"):
        geometry = measures(panel[band],reference[band])
        summary,contributions,replicas = details(geometry,cuts,weights)
        bands[band],assess[band] = summary,supports(summary)
        archive.update({f"{band}_{name}":values for name,values in zip(("within","cross","reference"),geometry,strict=True)})
        archive.update({f"{band}_draw_{k}":v for k,v in replicas.items()})
        by_image[band] = contributions.tolist()
    for key in ("low_color_means","high_RMS","high_directional_RMS"):
        archive[key], archive[f"reference_{key}"] = panel[key], reference[key]
    save(out/"protocol.json",{"source":sha(Path(__file__)),"frozen_plan":sha(frozen),"training_seed":291203,
        "seed":SEED,"draws":DRAWS,"taps":TAPS.tolist(),"cells":CELLS,"identities":identities,"reference_split":cuts,
        "reference_sha256":[digest(row) for row in ref],"generated_sha256":[[digest(row) for row in arm] for arm in src],
        "assets":{"near":sha(NEAR/"distance.npz"),"old":sha(OLD/"manifest.json"),"new":sha(NEW/"manifest.json"),
                  "original_report":sha(NEW/"report.json")},"formal_data_read":False})
    np.savez_compressed(out/"geometry.npz",weights=weights,**archive)
    save(out/"report.json",{"original_RGB8_DeiT_cubic_MMD2":total,"bands":bands,"gates":assess,
        "supports_narrowing":[k for k,v in assess.items() if all(v.values())],"per_identity_energy_contribution":by_image,
        "controls":fixtures,"counts":prior["denominators"],"run_seconds":perf_counter()-started,"formal_data_read":False})
    print("frequency diagnostics",{k:all(v.values()) for k,v in assess.items()},flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",type=Path,required=True)
    args = cli.parse_args()
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    args.out.mkdir(parents=True,exist_ok=False)
    run(args.out)
