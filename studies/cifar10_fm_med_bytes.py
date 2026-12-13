"""Matched, byte-only discrete flow for RGB8 versus reversible MED on CPU."""

from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter

import numpy as np
import psutil
import torch

import cifar10_med_prefix as prefix
import cifar10_fm_sample_shards as shards
import cifar10_fm_three_budget_codec as metric
from cifar10_fm_codec_spectrum_color import summarize
from cifar10_fm_cost_ledger import batches


ROOT = Path("tmp/2026-12-08-cifar-med-byte-flow")
med = prefix.med
flow = med.baseline.flow
pilot = flow.pilot
SEEDS = (291203, 291204)
ARMS = ("raw","med")
BUDGET = 2**36
EXPECTED_STEPS = 212
WIDTH = pilot.SIZE
BYTE_WORDS = tuple(bytes([x]) for x in range(256))
FAULTS = ((0,0),(0,31),(16,16),(31,31))
CALIBRATION = 291203263


def sha(path):
    return med.wire.sha(path)


def domains(images, arm):
    return np.stack([med.scan(med.residual(image,arm)) for image in images])


def inject(image, arm, point, *, tile=None):
    baseline = np.empty_like(image)
    disturbed = np.empty_like(image)
    side = image.shape[0] if tile is None else tile
    y0,x0 = point
    for y in range(0,len(image),side):
        for x in range(0,len(image),side):
            span = np.s_[y:y+side,x:x+side]
            expected = image[span]
            coded = med.residual(expected,arm)
            baseline[span] = med.restore(coded,arm)
            changed = coded.copy()
            if y<=y0<y+side and x<=x0<x+side:
                value = int(changed[y0-y,x0-x,0])
                changed[y0-y,x0-x,0] = (value+1)&255
            disturbed[span] = med.restore(changed,arm)
    np.testing.assert_array_equal(baseline,image)
    changed = disturbed!=baseline
    yy,xx = np.nonzero(changed.any(axis=2))
    assert len(yy)>0 and yy.min()>=y0 and xx.min()>=x0
    if tile is not None:
        assert yy.max()<((y0//side)+1)*side and xx.max()<((x0//side)+1)*side
    return {"pixels":len(yy),"channels":int(changed.sum()),"maximum_manhattan":int((yy-y0+xx-x0).max()),
            "crosses_next_tile":bool((yy//32!=y0//32).any() or (xx//32!=x0//32).any())}


def byte_controls(out, groups):
    results = {}
    for role, images in groups.items():
        results[role] = {arm:[{f"{y},{x}":inject(image,arm,(y,x)) for y,x in FAULTS}
                              for image in images] for arm in ARMS}
    canvas_path = med.MOSAIC/"objects/input-256.npy"
    receipt = med.baseline.read(med.MOSAIC/"report.json")
    assert not receipt["formal_data_read"] and sha(canvas_path)==receipt["original_object_sha256"]
    canvas = np.load(canvas_path,allow_pickle=False)[:64,:64]
    x,y = np.meshgrid(np.arange(64),np.arange(64))
    green = np.asarray(x+3*y,dtype=np.uint8)
    gradient = np.repeat(green[...,None],3,axis=2)
    results["64"] = {name:{arm:{mode:inject(image,arm,(20,29),tile=tile)
                               for mode,tile in (("frame",None),("tile",32))} for arm in ARMS}
                     for name,image in (("real",canvas),("synthetic",gradient))}
    assert results["64"]["synthetic"]["med"]["frame"]["crosses_next_tile"]
    assert not results["64"]["synthetic"]["med"]["tile"]["crosses_next_tile"]
    med.save_json(out/"faults.json",{"cases":results,"point_coordinate_order":"y,x,channel0",
                  "addition_mod_256":1,"real_64_input_sha256":sha(canvas_path),"formal_data_read":False})


def archived_wire(groups):
    parent = med.baseline.read(prefix.PARENT/"report.json")
    assert not parent["formal_data_read"]
    anchors = {}
    for role,images in groups.items():
        anchors[role] = {}
        for arm in ARMS:
            archived = parent["outputs"][arm][role]
            assert [entry["image_sha256"] for entry in archived]==list(map(med.hash_array,images))
            side = (prefix.PARENT/f"{arm}.side").read_bytes()
            for i in (0,len(images)-1):
                for mode,receipt in archived[i]["files"].items():
                    path = prefix.PARENT/"objects"/f"{role}-{i:02d}-frame-{arm}.{mode}"
                    assert path.stat().st_size==receipt["bytes"] and sha(path)==receipt["sha256"]
                    with path.open("rb") as handle:
                        rgb,lens = med.read_frame(handle,side if mode=="shared" else None,check_finish=True)
                    np.testing.assert_array_equal(rgb,images[i])
                    assert lens==[WIDTH]
            totals = med.file_totals(archived)
            assert totals==parent[f"{role}_files"][arm]
            anchors[role][arm] = totals
    return {"costs":anchors,"parent_report_sha256":sha(prefix.PARENT/"report.json"),
            "matched_archived_file_reopens":16}


def prepare(out):
    out.mkdir(parents=True,exist_ok=False)
    fit,dev,roles = prefix.fit_roles(diagnostic=True)
    initial = med.baseline.read(prefix.PARENT/"locked-inputs.json")
    assert not initial["formal_data_read"] and roles["fit"]==initial["fit"] and roles["seen_diagnostic"]==initial["dev"]
    groups = {name:[med.offset_inverse(row,32,32) for row in band] for name,band in (("fit",fit),("dev",dev))}
    images = {key:np.stack(value) for key,value in groups.items()}
    arrays = {"reference":images["dev"],"raw_fit":fit}
    for arm in ARMS:
        fit_values = domains(images["fit"],arm)
        if arm=="raw":
            np.testing.assert_array_equal(fit_values,fit)
        arrays[f"{arm}_fit"] = fit_values
        for name in ("fit","dev"):
            for row,image in zip(domains(images[name],arm),images[name],strict=True):
                np.testing.assert_array_equal(med.restore(med.offset_inverse(row,32,32),arm),image)
                assert row.dtype==np.uint8 and row.shape==(WIDTH,)
    identity = [dict(identity=f"med-byte-flow-{i:02d}",flow_seed=386000000+i) for i in range(12)]
    byte_controls(out,groups)
    np.savez_compressed(out/"inputs.npz",**arrays)
    sources = (Path(__file__),ROOT/"protocol.md",med.baseline.FROZEN,prefix.PARENT/"locked-inputs.json",
               prefix.PARENT/"report.json",out/"inputs.npz",out/"faults.json")
    med.save_json(out/"protocol.json",{"sources":{str(path):sha(path) for path in sources},"fit":roles["fit"],
                  "reference":roles["seen_diagnostic"],"labels":np.repeat(np.arange(10),2).tolist(),
                  "seed":SEEDS,"budget":BUDGET,"identity":identity,"classes":256,"steps":pilot.STEPS,
                  "static_wire":archived_wire(groups),"formal_data_read":False})
    print("100/100 images both representations exact; boundary and fault archive sealed.",flush=True)


def locked(out):
    lock = med.baseline.read(out/"protocol.json")
    assert not lock["formal_data_read"] and all(sha(Path(k))==v for k,v in lock["sources"].items())
    assert lock["seed"]==list(SEEDS) and lock["budget"]==BUDGET and lock["classes"]==256
    return lock


def train_pair(out):
    lock = locked(out)
    folder = out/"train"
    folder.mkdir()
    with np.load(out/"inputs.npz",allow_pickle=False) as arrays:
        rows = {a:arrays[f"{a}_fit"] for a in ARMS}
    reports = {}
    for offset,seed in enumerate(SEEDS):
        plans = {}
        order = ARMS if offset==0 else ARMS[::-1]
        for arm in order:
            captured = {}
            schedule = map(np.array,batches(seed,len(lock["fit"])))
            noise = lambda i: 358600000 + 1000*offset + i
            _,initial,trace,total,seconds,_,_ = flow.train(rows[arm],256,256,torch.device("cpu"),BUDGET,
                                     seed=seed,capture=captured,schedule=schedule,step_noise=noise)
            assert len(trace)==EXPECTED_STEPS and abs(total-BUDGET)<=.05*BUDGET
            assert all(step["active_lengths"]==[WIDTH,WIDTH] and step["logit_values"]==2*256*WIDTH
                       for step in trace)
            wfile = folder/f"{seed}-{arm}.pt"
            torch.save(captured,wfile)
            report = {"seed":seed,"initial":initial,"steps":len(trace),"total_flop":total,
                      "active_and_paid":len(trace)*2*WIDTH,"seconds":seconds,"trace":trace,
                      "checkpoint_sha256":sha(wfile)}
            med.save_json(folder/f"{seed}-{arm}.json",report)
            plans[arm] = report
            print(seed,arm,len(trace),total,round(seconds,3),flush=True)
        keys = ("fit_indices","active_lengths","conv_shapes","conv_train_flop","noise_seed","noise_times")
        assert plans["raw"]["initial"]==plans["med"]["initial"] and plans["raw"]["total_flop"]==plans["med"]["total_flop"]
        for lhs,rhs in zip(plans["raw"]["trace"],plans["med"]["trace"],strict=True):
            assert all(lhs[k]==rhs[k] for k in keys)
        reports[seed] = {a:{k:v for k,v in report.items() if k!="trace"} for a,report in plans.items()}
    med.save_json(out/"training.json",{"protocol_sha256":sha(out/"protocol.json"),"cases":reports,
                  "paired_work_and_noise_equal":True,"formal_data_read":False})


def generate(model, lock, out, seed, arm):
    results, pixels = [], {}
    for i,identity in enumerate(lock["identity"]):
        tick = perf_counter()
        timings = {}
        record,ids,free,domain = shards.generate(model,BYTE_WORDS,None,[identity],timings=timings)[0]
        inverse_start = perf_counter()
        pixels[f"ids_{i:02d}"] = ids
        pixels[f"free_{i:02d}"] = free
        if record["failure"] is None:
            try:
                assert ids.shape==(WIDTH,) and np.array_equal(ids,free) and record["free_bytes"]==WIDTH
                assert domain.shape==(32,32,3) and domain.dtype==np.uint8
                image = med.restore(domain,arm)
                np.testing.assert_array_equal(med.scan(med.residual(image,arm)),ids)
                pixels[f"rgb_{i:02d}"] = image
                record["rgb_sha256"] = med.hash_array(image)
            except (ValueError,AssertionError) as exc:
                record["failure"] = "representation_decode:" + str(exc)
        results.append({**identity,**record,"inverse_seconds":perf_counter()-inverse_start,
                        "total_seconds":perf_counter()-tick,"sampler_seconds":timings})
    stem = out/"samples"/f"{seed}-{arm}"
    np.savez_compressed(stem.with_suffix(".npz"),**pixels)
    med.save_json(stem.with_suffix(".json"),{"seed":seed,"arm":arm,"rows":results,"attempted":len(results),
                     "successes":sum(r["failure"] is None for r in results),"steps":pilot.STEPS,
                     "samples_sha256":sha(stem.with_suffix(".npz"))})
    return results


def score_features(vectors):
    ref = vectors["reference"]
    labels = vectors["labels"]
    rng = np.random.default_rng(CALIBRATION)
    gen = metric.frequencies(rng,np.zeros(12,dtype=np.uint8),999)
    rw = metric.frequencies(rng,labels,999)
    outputs,mean_points,mean_draws = {},[],[]
    for seed in SEEDS:
        points,draws,deletions = {},{},{}
        for arm in ARMS:
            v = vectors[f"{seed}_{arm}"]
            probe = metric.Decomposition(v,ref,ref)
            points[arm] = probe.evaluate(unbiased=True)[0,0]
            draws[arm] = probe.evaluate(gen,rw,unbiased=True)[:,0]
            deletions[arm] = {k:x[:,0] for k,x in metric.deletion(
                probe,len(labels),labels,unbiased=True).items()}
        point = points["med"]-points["raw"]
        change = draws["med"]-draws["raw"]
        effects = {kind:(deletions["med"][kind]-values).tolist() for kind,values in deletions["raw"].items()}
        outputs[seed] = {"scores":{a:summarize(points[a],draws[a]) for a in ARMS},
                         "med_minus_raw":summarize(point,change),"paired_deletions":effects}
        mean_points.append(point)
        mean_draws.append(change)
    per_seed = [record["med_minus_raw"]["conditional_95_basic"] for record in outputs.values()]
    if all(hi<0 for _,hi in per_seed):
        dual = "improved_both"
    elif all(lo>0 for lo,_ in per_seed):
        dual = "worse_both"
    else:
        dual = "not_resolved_both"
    return {"runs":outputs,"seed_mean":summarize(np.mean(mean_points),np.mean(mean_draws,axis=0)), "dual":dual}


def evaluate(out):
    lock = locked(out)
    train = med.baseline.read(out/"training.json")
    assert train["protocol_sha256"]==sha(out/"protocol.json") and train["paired_work_and_noise_equal"]
    (out/"samples").mkdir()
    samples = {}
    for offset,seed in enumerate(SEEDS):
        order = ARMS[::-1] if offset==0 else ARMS
        for arm in order:
            meta = train["cases"][str(seed)][arm]
            f = out/"train"/f"{seed}-{arm}.pt"
            assert sha(f)==meta["checkpoint_sha256"]
            state = torch.load(f,map_location="cpu",weights_only=True)
            assert state["total"]==meta["total_flop"] and state["seed"]==seed and state["initial"]==meta["initial"]
            model = flow.pilot.Endpoint(256)
            model.load_state_dict(state["model"],strict=True)
            model.eval()
            records = generate(model,lock,out,seed,arm)
            samples[f"{seed}_{arm}"] = records
            print(seed,arm,"valid",sum(r["failure"] is None for r in records),"/",len(records),flush=True)
    accepted = all(len(rows)==12 and all(r["failure"] is None for r in rows) for rows in samples.values())
    report = {"training_sha256":sha(out/"training.json"),"protocol_sha256":sha(out/"protocol.json"),
              "samples":samples,"all_paired_rgb8":accepted,"formal_data_read":False}
    if accepted:
        model = metric.ViTForImageClassification.from_pretrained(str(metric.cover.ASSET),local_files_only=True).eval()
        proc = metric.ViTImageProcessor.from_pretrained(str(metric.cover.ASSET),local_files_only=True)
        with np.load(out/"inputs.npz",allow_pickle=False) as data:
            reference = data["reference"]
        assert list(map(med.hash_array,reference))==lock["reference"]
        vectors = {"reference":metric.cover.features(reference,model,proc),"labels":np.asarray(lock["labels"])}
        for key,records in samples.items():
            path = out/"samples"/f"{key.replace('_','-')}.npz"
            seed,arm = key.split("_")
            recorded = med.baseline.read(path.with_suffix(".json"))
            assert sha(path)==recorded["samples_sha256"] and recorded["seed"]==int(seed) and recorded["arm"]==arm
            with np.load(path,allow_pickle=False) as packet:
                images = np.stack([packet[f"rgb_{i:02d}"] for i in range(12)])
            assert list(map(med.hash_array,images))==[r["rgb_sha256"] for r in records]
            vectors[key] = metric.cover.features(images,model,proc)
        np.savez_compressed(out/"features.npz",**vectors)
        report.update({"score":score_features(vectors),"features_sha256":sha(out/"features.npz")})
        print("RGB8 score",report["score"]["seed_mean"],report["score"]["dual"],flush=True)
    else:
        report["score"] = None
    med.save_json(out/"report.json",report)


if __name__=="__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--phase",choices=("prepare","train","evaluate"),required=True)
    cli.add_argument("--out",type=Path,required=True)
    args = cli.parse_args()
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    torch.set_num_threads(1)
    phases = {"prepare":prepare,"train":train_pair,"evaluate":evaluate}
    phases[args.phase](args.out)
