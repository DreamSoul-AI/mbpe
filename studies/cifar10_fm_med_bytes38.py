"""Resume the matched byte-only RGB8/MED arms to a second CPU budget."""

from argparse import ArgumentParser
from itertools import islice
import json
from pathlib import Path

import numpy as np
import psutil
import torch
from PIL import Image, ImageDraw

import cifar10_fm_med_bytes as base


ROOT = Path("tmp/2026-12-08-cifar-med-byte-flow38")
LOW = base.ROOT/"run-r01"
HIGH = 2**38
WIDTH = base.WIDTH
CLASSES = 256
STEP_FLOP = 324_698_112
STOP = 847
OLD_STEPS = base.EXPECTED_STEPS
ARMS,SEEDS = base.ARMS,base.SEEDS
WORK_KEYS = ("fit_indices","active_lengths","conv_shapes","conv_train_flop","noise_seed","noise_times")


def read(file):
    return base.med.baseline.read(file)


def save(file, body):
    base.med.save_json(file,body)


def same_trace(a,b):
    return json.dumps(a,sort_keys=True)==json.dumps(b,sort_keys=True)


def noise_seed(seed, i):
    return 358600000 + 1000*SEEDS.index(seed)+i


def arm_state(seed, arm, info):
    path = LOW/"train"/f"{seed}-{arm}.pt"
    assert base.sha(path)==info["checkpoint_sha256"]
    return torch.load(path,map_location="cpu",weights_only=True)


def verify_optimizer(state, model):
    weight = state["model"]
    assert set(weight)==set(model.state_dict())
    model.load_state_dict(weight,strict=True)
    opt = torch.optim.AdamW(model.parameters(),lr=.001)
    opt.load_state_dict(state["optimizer"])
    assert len(opt.param_groups)==1 and opt.param_groups[0]["lr"]==.001
    assert len(opt.state)==len(list(model.parameters()))
    for p in model.parameters():
        moments = opt.state[p]
        assert p.isfinite().all() and int(moments["step"])==OLD_STEPS
        for name in ("exp_avg","exp_avg_sq"):
            assert moments[name].shape==p.shape and moments[name].isfinite().all()


def verify_rng_and_batches(seed, trace):
    generator = torch.Generator(device="cpu")
    operations = list(islice(base.batches(seed,80),len(trace)))
    for i,(row,pair) in enumerate(zip(trace,operations,strict=True)):
        noise = noise_seed(seed,i)
        assert row["fit_indices"]==pair and row["noise_seed"]==noise
        generator.manual_seed(noise)
        assert row["noise_times"]==torch.rand(2,generator=generator).tolist()
        torch.randint(256,(2,WIDTH),generator=generator)
        torch.rand((2,WIDTH),generator=generator)
        assert sum(row["conv_train_flop"].values())==STEP_FLOP
        assert row["cumulative_conv_flop"]==(i+1)*STEP_FLOP
        assert row["conv_shapes"][-1][1]==[2,CLASSES,WIDTH]
    return generator.get_state()


def preflight(out):
    out.mkdir(parents=True,exist_ok=False)
    prior = base.locked(LOW)
    low_training = read(LOW/"training.json")
    low_report = read(LOW/"report.json")
    assert not low_report["formal_data_read"] and low_report["all_paired_rgb8"]
    assert base.sha(LOW/"features.npz")==low_report["features_sha256"]
    assert base.sha(LOW/"training.json")==low_report["training_sha256"]
    assert base.sha(LOW/"protocol.json")==low_training["protocol_sha256"]==low_report["protocol_sha256"]
    with np.load(LOW/"inputs.npz",allow_pickle=False) as data:
        assert data["raw_fit"].shape==data["med_fit"].shape==(80,WIDTH)
        for image,source,identity in zip(data["raw_fit"],data["med_fit"],prior["fit"],strict=True):
            rgb = base.med.offset_inverse(image,32,32)
            assert base.med.hash_array(rgb)==identity
            np.testing.assert_array_equal(base.med.restore(base.med.offset_inverse(source,32,32),"med"),rgb)
    sources = [Path(__file__),ROOT/"protocol.md",LOW/"protocol.json",LOW/"inputs.npz",LOW/"training.json",
               LOW/"report.json",LOW/"features.npz",LOW/"fault-green-readback.json"]
    cases = {}
    for seed in SEEDS:
        cases[seed] = {}
        torch.manual_seed(seed)
        endpoint = base.flow.pilot.Endpoint(CLASSES)
        reference_init = base.flow.overlay(endpoint)
        assert sum(base.flow.cost(endpoint,2*WIDTH).values())==STEP_FLOP
        for arm in ARMS:
            info = low_training["cases"][str(seed)][arm]
            previous = LOW/"train"/f"{seed}-{arm}.json"
            trace = read(previous)["trace"]
            state = arm_state(seed,arm,info)
            assert len(trace)==OLD_STEPS and same_trace(state["trace"],trace)
            assert state["seed"]==seed and state["device"]=="cpu"
            assert state["initial"]==reference_init
            assert state["total"]==info["total_flop"]==OLD_STEPS*STEP_FLOP
            assert torch.equal(state["rng"],verify_rng_and_batches(seed,trace))
            verify_optimizer(state,endpoint)
            paths = [previous,previous.with_suffix(".pt"),LOW/"samples"/f"{seed}-{arm}.json"]
            sample = read(paths[-1])
            pixel_path = paths[-1].with_suffix(".npz")
            assert base.sha(pixel_path)==sample["samples_sha256"] and sample["successes"]==12
            assert [r["identity"] for r in sample["rows"]]==[r["identity"] for r in prior["identity"]]
            assert [r["flow_seed"] for r in sample["rows"]]==[r["flow_seed"] for r in prior["identity"]]
            sources.extend((*paths,pixel_path))
            cases[seed][arm] = {"state_sha256":info["checkpoint_sha256"],"steps":len(trace),
                               "paid":len(trace)*2*WIDTH,"work":state["total"],
                               "optimizer_and_rng_verified":True}
    ledger = base.flow.CompleteBudget(HIGH)
    while ledger.fits_closer(STEP_FLOP):
        ledger.commit(STEP_FLOP)
    ledger.check()
    assert ledger.steps==STOP and ledger.total==STOP*STEP_FLOP
    save(out/"resume-lock.json",{"sources":{str(p):base.sha(p) for p in sources},
              "cases":cases,"target":HIGH,"steps":STOP,"new_steps":STOP-OLD_STEPS,
              "total_flop":ledger.total,"per_update":STEP_FLOP,"identity":prior["identity"],
              "seed":SEEDS,"available_host_bytes":psutil.virtual_memory().available,"formal_data_read":False})
    print("Verified 4 complete 212-step states; next",STOP,ledger.total,flush=True)


def locked(out):
    seal = read(out/"resume-lock.json")
    assert not seal["formal_data_read"] and seal["steps"]==STOP
    assert all(base.sha(Path(f))==h for f,h in seal["sources"].items())
    return seal


def resume_training(out):
    seal = locked(out)
    tdir = out/"train"
    tdir.mkdir(exist_ok=True)
    low = read(LOW/"training.json")
    with np.load(LOW/"inputs.npz",allow_pickle=False) as data:
        rows = {arm:data[f"{arm}_fit"] for arm in ARMS}
    for j,seed in enumerate(SEEDS):
        done = tdir/f"{seed}-pair.json"
        if done.is_file():
            continue
        compared = {}
        for arm in ARMS if j==0 else ARMS[::-1]:
            entry = low["cases"][str(seed)][arm]
            predecessor = arm_state(seed,arm,entry)
            assert base.sha(LOW/"train"/f"{seed}-{arm}.pt")==seal["cases"][str(seed)][arm]["state_sha256"]
            captured = {}
            _,initial,trace,total,seconds,_,_ = base.flow.train(rows[arm],CLASSES,CLASSES,torch.device("cpu"),HIGH,
                seed=seed,resume=predecessor,capture=captured,schedule=map(np.array,base.batches(seed,80)),
                step_noise=lambda i:noise_seed(seed,i))
            assert total==seal["total_flop"] and len(trace)==STOP and initial==predecessor["initial"]
            assert same_trace(trace[:OLD_STEPS],predecessor["trace"])
            assert torch.equal(captured["rng"],verify_rng_and_batches(seed,trace))
            for moments in captured["optimizer"]["state"].values():
                assert int(moments["step"])==STOP
            file = tdir/f"{seed}-{arm}.pt"
            assert not file.exists()
            torch.save(captured,file)
            result = {"seed":seed,"arm":arm,"initial":initial,"steps":len(trace),"new_steps":len(trace)-OLD_STEPS,
                      "total_flop":total,"incremental_flop":total-predecessor["total"],"active_and_paid":2*WIDTH*len(trace),
                      "seconds":seconds,"checkpoint_sha256":base.sha(file),"trace":trace,
                      "resume_state_sha256":entry["checkpoint_sha256"]}
            save(file.with_suffix(".json"),result)
            compared[arm] = result
            print(seed,arm,len(trace),total,round(seconds,3),flush=True)
        for raw,med in zip(compared["raw"]["trace"],compared["med"]["trace"],strict=True):
            assert all(raw[k]==med[k] for k in WORK_KEYS)
        save(done,{"seed":seed,"root_lock_sha256":base.sha(out/"resume-lock.json"),
                   "same_steps_shapes_data_and_noise":True,
                   "cases":{arm:{k:v for k,v in rec.items() if k!="trace"} for arm,rec in compared.items()}})


def summarize_matrix(vectors, seeds, low, low_score):
    ref,labels = vectors["reference"],vectors["labels"]
    rng = np.random.default_rng(base.CALIBRATION)
    gw = base.metric.frequencies(rng,np.zeros(12,dtype=np.uint8),999)
    rw = base.metric.frequencies(rng,labels,999)
    points, draws, deletions = {},{},{}
    for level,values in ((36,low),(38,vectors)):
        for seed in seeds:
            for arm in ARMS:
                probe = base.metric.Decomposition(values[f"{seed}_{arm}"],ref,ref)
                key = level,seed,arm
                points[key] = probe.evaluate(unbiased=True)[0,0]
                draws[key] = probe.evaluate(gw,rw,unbiased=True)[:,0]
                deletions[key] = {k:v[:,0] for k,v in base.metric.deletion(
                    probe,len(labels),labels,unbiased=True).items()}
    summary, main, pooled = {}, {}, {}
    for seed in seeds:
        row,changes = {},{}
        for level in (36,38):
            a,b = (points[level,seed,arm] for arm in ARMS)
            p,q = (draws[level,seed,arm] for arm in ARMS)
            effect = b-a
            weighted = q-p
            row[level] = {"raw":base.summarize(a,p),"med":base.summarize(b,q),
                          "med_minus_raw":base.summarize(effect,weighted)}
            changes[level] = effect,weighted
            if level==36:
                old = low_score["runs"][str(seed)]["med_minus_raw"]["estimate"]
                np.testing.assert_allclose(effect,old,rtol=0,atol=1e-12)
        p36,x36 = changes[36]
        p38,x38 = changes[38]
        multi = {}
        for kind in deletions[36,seed,"raw"]:
            a,b,c,d = (deletions[level,seed,arm][kind] for level,arm in
                       ((36,"raw"),(36,"med"),(38,"raw"),(38,"med")))
            multi[kind] = {"high_med_minus_raw":(d-c).tolist(),"difference_of_differences":(d-c-b+a).tolist()}
        row["difference_of_differences"] = base.summarize(p38-p36,x38-x36)
        row["paired_deletions"] = multi
        summary[seed] = row
        main[seed] = p36,p38,p38-p36
        pooled[seed] = x36,x38,x38-x36
    names = ("low_difference","high_difference","difference_of_differences")
    aggregate = {name:base.summarize(np.mean([row[i] for row in main.values()]),
                                    np.mean([row[i] for row in pooled.values()],axis=0))
                 for i,name in enumerate(names)}
    low_ci,high_ci = aggregate[names[-1]]["conditional_95_basic"]
    per_seed_change = [row["difference_of_differences"]["estimate"] for row in summary.values()]
    full_pair = tuple(seeds)==SEEDS
    if full_pair and all(value>0 for value in per_seed_change) and low_ci>0:
        direction = "narrowed"
    elif full_pair and all(value<0 for value in per_seed_change) and high_ci<0:
        direction = "widened"
    else:
        direction = "unresolved"
    still_better = full_pair and all(row[38]["med_minus_raw"]["conditional_95_basic"][1]<0 for row in summary.values())
    return {"runs":summary,"seed_mean":aggregate,"advantage_retained_both":still_better,
            "direction":direction,"both_seeds":full_pair}


def preview(out,seeds):
    tile,margin = 48,156
    sheet = Image.new("RGB",(margin+12*tile,36+len(seeds)*4*tile),"white")
    draw = ImageDraw.Draw(sheet)
    draw.text((8,8),"CIFAR-10 CPU  |  Same 12 identities in every row",fill="black")
    for r,(seed,level,arm) in enumerate((s,p,a) for s in seeds for p in (36,38) for a in ARMS):
        folder = LOW if level==36 else out
        with np.load(folder/"samples"/f"{seed}-{arm}.npz",allow_pickle=False) as f:
            draw.text((8,44+r*tile),f"{seed}  2^{level}  {arm.upper()}",fill="black")
            for i in range(12):
                thumb = Image.fromarray(f[f"rgb_{i:02d}"]).resize((tile,tile),Image.Resampling.NEAREST)
                sheet.paste(thumb,(margin+i*tile,36+r*tile))
    sheet.save(out/"paired-budget-rgb8.png")


def evaluate(out):
    seal = locked(out)
    old = base.locked(LOW)
    old_result = read(LOW/"report.json")
    assert old["identity"]==seal["identity"]
    gallery = read(base.metric.cover.GALLERY/"manifest.json")
    assert not gallery["formal_reference_or_output_read"] and gallery["ref_keys"]==old["reference"]
    assert all(base.sha(base.metric.cover.ASSET/p)==h for p,h in gallery["feature_assets"].items())
    output = out/"samples"
    output.mkdir()
    seeds = [seed for seed in SEEDS if (out/"train"/f"{seed}-pair.json").is_file()]
    assert seeds
    all_records = {}
    for j,seed in enumerate(seeds):
        pair = read(out/"train"/f"{seed}-pair.json")
        assert pair["root_lock_sha256"]==base.sha(out/"resume-lock.json") and pair["same_steps_shapes_data_and_noise"]
        for arm in ARMS[::-1] if j==0 else ARMS:
            path = out/"train"/f"{seed}-{arm}.pt"
            meta = pair["cases"][arm]
            assert base.sha(path)==meta["checkpoint_sha256"]
            state = torch.load(path,map_location="cpu",weights_only=True)
            model = base.flow.pilot.Endpoint(CLASSES)
            model.load_state_dict(state["model"],strict=True)
            assert state["total"]==seal["total_flop"] and len(state["trace"])==STOP
            records = base.generate(model.eval(),old,out,seed,arm)
            all_records[f"{seed}_{arm}"] = records
            print(seed,arm,sum(r["failure"] is None for r in records),"/",len(records),flush=True)
    complete = all(len(rows)==12 and all(r["failure"] is None for r in rows) for rows in all_records.values())
    report = {"root_lock_sha256":base.sha(out/"resume-lock.json"),"samples":all_records,
              "valid_all_attempted":complete,"formal_data_read":False,"seeds":seeds}
    if complete:
        fmodel = base.metric.ViTForImageClassification.from_pretrained(
            str(base.metric.cover.ASSET),local_files_only=True).eval()
        processor = base.metric.ViTImageProcessor.from_pretrained(str(base.metric.cover.ASSET),local_files_only=True)
        with np.load(LOW/"inputs.npz",allow_pickle=False) as data:
            reference = data["reference"]
        assert list(map(base.med.hash_array,reference))==old["reference"]
        features = {"reference":base.metric.cover.features(reference,fmodel,processor),"labels":np.asarray(old["labels"])}
        with np.load(LOW/"features.npz",allow_pickle=False) as origin:
            np.testing.assert_array_equal(features["reference"],origin["reference"])
            for key,rows in all_records.items():
                path = output/f"{key.replace('_','-')}.npz"
                receipt = read(path.with_suffix(".json"))
                assert base.sha(path)==receipt["samples_sha256"] and receipt["rows"]==rows
                with np.load(path,allow_pickle=False) as packet:
                    rgb = np.stack([packet[f"rgb_{i:02d}"] for i in range(12)])
                assert list(map(base.med.hash_array,rgb))==[r["rgb_sha256"] for r in rows]
                features[key] = base.metric.cover.features(rgb,fmodel,processor)
            result = summarize_matrix(features,seeds,origin,old_result["score"])
        np.savez_compressed(out/"features.npz",**features)
        preview(out,seeds)
        report.update({"score":result,"features_sha256":base.sha(out/"features.npz")})
        print(result["seed_mean"],result["direction"],flush=True)
    else:
        report["score"] = None
    save(out/"report.json",report)


if __name__=="__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--phase",choices=("preflight","train","evaluate"),required=True)
    cli.add_argument("--out",type=Path,required=True)
    args = cli.parse_args()
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    torch.set_num_threads(1)
    phases = {"preflight":preflight,"train":resume_training,"evaluate":evaluate}
    phases[args.phase](args.out)
