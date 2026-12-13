"""Rebuild the frozen width-head distillation recipe from the independent 291204 ancestor."""

from argparse import ArgumentParser
from datetime import datetime
from hashlib import sha256
from pathlib import Path
import re
from time import perf_counter
from unittest.mock import patch

import numpy as np
import psutil
import torch

import cifar10_fm_width_distill as old
import cifar10_fm_width_distill_panel as panel


ROOT = Path("tmp/2026-12-11-cifar-width-distill-seed2")
SD = Path("D:/GitHub/DreamSoul/denoising-speculative-decoding/.tmp")
SEED, N = 291204, 36
DOMAIN = "cifar10-width-distill-seed204-v1"
W, PAIR = old.width, old.PAIR
ARMS = old.ORDER


def seed_for(i,role):
    return int.from_bytes(sha256(f"{DOMAIN}:{i}:{role}".encode()).digest()[:8],"little")


def scheduled_ancestor(fit):
    source = W.PARENT/"train"/f"36-{SEED}-bpe.pt"
    note = PAIR.read(source.with_suffix(".json"))
    assert PAIR.sha(source) == note["checkpoint_sha256"] and note["seed"] == SEED and note["power"] == 36
    assert PAIR.sha(W.PARENT/"train/36-291203-bpe.pt") != note["checkpoint_sha256"]
    state = torch.load(source,map_location="cpu",weights_only=True)
    assert state["seed"] == SEED and state["device"] == "cpu" and state["total"] == note["work"]
    assert PAIR.old_high.same_trace(note["trace"],state["trace"])
    work,rng = PAIR.trace_check(state["trace"],SEED,fit,1280)
    stop = PAIR.stop(fit,SEED,36)
    assert torch.equal(state["rng"],rng) and stop["steps"] == len(state["trace"]) == 61 and stop["work"] == work == state["total"]
    assert {int(slot["step"]) for slot in state["optimizer"]["state"].values()} == {61}
    assert state["initial"] == note["initial"] == PAIR.flow.overlay(PAIR.init(SEED))
    return source,{"updates":61,"actual_flop":work,"checkpoint_sha256":PAIR.sha(source),"seed":SEED,
                   "same_training_route":True,"rng_replay_match":True,"network":{k:list(v.shape) for k,v in state["model"].items()}}


def freeze(out):
    W.memory()
    words,codec,streams,_,authority = PAIR.tables()
    parents = PAIR.read(W.PARENT/"inputs-lock.json")
    assert not parents["formal_read"] and authority["fit"]==parents["fit"] and authority["reference"]==parents["ref"]
    assert len(set(parents["fit"]+parents["ref"]))==100 and parents["sources"][str(PAIR.WORDS)]==PAIR.sha(PAIR.WORDS)
    for role in ("fit","dev"):
        rows = streams[role,"bpe"]
        original = W.decode_rows(codec[0],[codec[2][r] for r in rows],3072,256)
        np.testing.assert_array_equal(original,np.stack(streams[role,"raw"]))
    source, proof = scheduled_ancestor(streams["fit","bpe"])
    assert len(words)==1280
    lengths = list(map(len,streams["fit","bpe"]))
    old_study = PAIR.read(panel.PRIOR/"frozen.json")
    old_panel_path = panel.ROOT/"run-r01/frozen.json"
    old_panel = PAIR.read(old_panel_path)
    engineering = PAIR.read(panel.ENGINEERING)
    assert old_study["fit"] == parents["fit"] == old_panel["fit"] and old_study["dev"] == parents["ref"] == old_panel["dev"]
    assert not engineering["official_manifest_accessed"] and not engineering["reference_loaded"]
    used = old_study["identities"]+old_panel["identities"]
    used_id = {r["identity"] for r in used}
    used_flow = {r["flow_seed"] & 0xffffffff for r in used}
    used_constraint = {r["constraint_seed"] for r in used}
    for record in engineering["rows"].values():
        used_id.add(record["id"])
        used_flow.add(record["flow_seed"] & 0xffffffff)
        used_constraint.update(record["endpoint_seeds"])
    identities = []
    for i in range(N):
        index = int(np.random.default_rng(seed_for(i,"length")).integers(len(lengths)))
        identity = f"{DOMAIN}-{i:02}"
        flow = 0xA8000000 | (seed_for(i,"flow") & 0xffffff)
        constraint = seed_for(i,"constraint")
        assert identity not in used_id and flow not in used_flow and constraint not in used_constraint
        used_id.add(identity)
        used_flow.add(flow)
        used_constraint.add(constraint)
        ordering = ARMS[i%4:]+ARMS[:i%4]
        identities.append({"identity":identity,"slot":i,"flow_seed":flow,"bpe_length":lengths[index],
                           "fit_length_index":index,"constraint_seed":constraint,
                           "order":list(ordering if (i//4)%2==0 else ordering[::-1])})
    source_paths = (Path(__file__),Path(W.__file__),Path(old.__file__),source,source.with_suffix(".json"),
                    W.PARENT/"inputs-lock.json",old_panel_path,panel.PRIOR/"frozen.json",panel.ENGINEERING,
                    ROOT/"protocol.md",PAIR.WORDS)
    out.mkdir(exist_ok=False)
    binding = {"assets":{str(p):PAIR.sha(p) for p in source_paths},
               "ancestor":proof | {"weight":str(source)},"seed":SEED,"fit":parents["fit"],"dev":parents["ref"],
               "fit_lengths":lengths,"label_order":authority["labels"],"identities":identities,"sample_pairs":N,
               "feature_assets":parents["feature_assets"],"generation_steps":16,"bootstrap_draws":1999,
               "noninferiority_margin":1.0,"stage_a_updates":60,"stage_b_updates":60,
               "model_preflight":{"network_equal":True,"vocabulary_exact":True,"identities_equal":True,"decoded_fit_dev":100},
               "formal_reference_or_sealed_read":False}
    PAIR.save(out/"frozen.json",binding)
    print("frozen",SEED,proof["actual_flop"],len(identities),flush=True)


def lock_at(out):
    binding = PAIR.read(out/"frozen.json")
    assert binding["seed"]==SEED and binding["sample_pairs"]==N and not binding["formal_reference_or_sealed_read"]
    assert all(PAIR.sha(Path(p))==expected for p,expected in binding["assets"].items())
    return binding


def train(out):
    W.memory()
    binding = lock_at(out)
    words,_,streams,_,authority = PAIR.tables()
    assert binding["fit"]==authority["fit"] and binding["dev"]==authority["reference"]
    a,b = out/"stage-a",out/"stage-b"
    a.mkdir(exist_ok=False)
    b.mkdir(exist_ok=False)
    offset = binding["ancestor"]["updates"]
    assert W.UPDATES == old.UPDATES == 60
    with patch.object(W,"SEED",SEED), patch.object(old,"PARENT",a):
        models,checkpoint,step = W.initial_models(words)
        assert str(checkpoint)==binding["ancestor"]["weight"] and step==offset
        W.train(models,streams["fit","bpe"],step,a)
        models,previous_state = old.bound_models(words)
        data,cache = old.fit_cache(b,models,streams["fit","bpe"],step+W.UPDATES)
        trained = old.update_students(b,models,data,previous_state)
        records,confusion = old.development(models,streams["dev","bpe"])
    PAIR.save(b/"development-nll.json",{"column_order":["length_nll","within_length_content_nll","teacher_kl"],
              "per_image":records,"confusion_counts_and_mass":confusion})
    PAIR.save(out/"training-binding.json",{"initial_freeze_sha256":PAIR.sha(out/"frozen.json"),
        "stage_a_sha256":PAIR.sha(a/"training.json"),"stage_b_sha256":PAIR.sha(b/"student-training.json"),
        "teacher_cache_sha256":cache["cache_sha256"],"students":trained,
        "heldout_nll_sha256":PAIR.sha(b/"development-nll.json"),"seed":SEED})
    print("trained Stage A/Stage B using ancestor",SEED,"saved both root controls",flush=True)


def model_bundle(out):
    lock = lock_at(out)
    tr = PAIR.read(out/"training-binding.json")
    assert tr["initial_freeze_sha256"]==PAIR.sha(out/"frozen.json") and tr["seed"] == SEED
    assert tr["stage_a_sha256"]==PAIR.sha(out/"stage-a/training.json")
    assert tr["stage_b_sha256"]==PAIR.sha(out/"stage-b/student-training.json")
    words,codec,_,_,_ = PAIR.tables()
    with patch.object(W,"SEED",SEED), patch.object(old,"PARENT",out/"stage-a"):
        models,_ = old.bound_models(words)
    for arm in old.STUDENTS:
        p = out/"stage-b"/f"{arm}.pt"
        assert PAIR.sha(p) == tr["students"][arm]["sha256"]
        note = torch.load(p,map_location="cpu",weights_only=True)
        assert note["root_updates"]==120 and note["start_checkpoint_sha256"] == PAIR.sha(out/"stage-a/width.pt")
        models[arm].load_state_dict(note["state"],strict=True)
        assert old.fixed_hashes(models[arm]) == old.fixed_hashes(models["original"])
    return lock,models,words,codec


def sd_clock_snapshot():
    """Observe registered clock workers without changing processes or their state."""
    projects = []
    for folder in sorted(SD.iterdir()):
        if not folder.is_dir() or not re.search(r"cpu.*(?:clock|timing|perf)|(?:clock|timing|perf).*cpu",folder.name,re.I):
            continue
        admissions = [p for p in folder.glob("admission*.json") if "fixture" not in p.name]
        exits = [p for p in folder.glob("exit*.json") if "fixture" not in p.name]
        latest = max(exits,key=lambda p:p.stat().st_mtime,default=None)
        final = None
        if latest is not None:
            doc = PAIR.read(latest)
            final = {k:doc.get(k) for k in ("pid","start","end","exit_code","process_absent")}
            final["sha256"] = PAIR.sha(latest)
            final["path"] = str(latest)
            final["visible_os_pid"] = psutil.pid_exists(final["pid"]) if final["pid"] is not None else None
        wait = max((p.stat().st_mtime for p in admissions),default=0)
        unresolved = bool(admissions and (latest is None or latest.stat().st_mtime<wait
                           or not final["process_absent"] or final["visible_os_pid"]))
        projects.append({"name":folder.name,"unresolved_clock":unresolved,"latest_exit":final})
    return {"time":datetime.now().astimezone().isoformat(),"window_projects":projects,
            "host_available":W.memory(),"system_cpu_times":psutil.cpu_times()._asdict(),
            "visible_process_count":len(psutil.pids())}


def timing_window(before,after):
    active = [x["name"] for sample in (before,after) for x in sample["window_projects"] if x["unresolved_clock"]]
    for attempt in after["window_projects"]:
        final = attempt["latest_exit"]
        if final is not None and final.get("start") and final.get("end"):
            if (datetime.fromisoformat(final["end"]) >= datetime.fromisoformat(before["time"])
                    and datetime.fromisoformat(final["start"]) <= datetime.fromisoformat(after["time"])):
                active.append(attempt["name"])
    return {"controlled_relative_to_registered_sd_cpu_windows":not active,"observed_overlap":sorted(set(active)),
            "before":before,"after":after}


def generate(out):
    assert not torch.cuda.is_initialized()
    binding,models,words,codec = model_bundle(out)
    layout = models["original"].head.layout
    folder = out/"samples"
    folder.mkdir(exist_ok=False)
    for arm,key in zip(ARMS,binding["identities"],strict=False):
        W.generate(models[arm],"dense" if arm=="dense" else "width",layout,words,codec,key,None)
    start = sd_clock_snapshot()
    outcomes = {arm:[] for arm in ARMS}
    for i,key in enumerate(binding["identities"]):
        if i%6==0:
            W.memory()
        for arm in key["order"]:
            try:
                p = folder/f"{arm}-{i:02}"
                received = W.generate(models[arm],"dense" if arm=="dense" else "width",layout,words,codec,key,p)
                received.update(npz_sha256=PAIR.sha(p.with_suffix(".npz")),png_sha256=PAIR.sha(p.with_suffix(".png")))
            except (ValueError,RuntimeError,AssertionError) as error:
                received = key | {"failure":f"{type(error).__name__}: {error}"}
            outcomes[arm].append(received)
        r = [outcomes[a][-1] for a in ARMS if outcomes[a][-1]["failure"] is None]
        assert len({x["initial_noise_sha256"] for x in r})<=1 and len({x["refresh_sha256"] for x in r})<=1
        print(i,[outcomes[a][-1]["failure"] for a in ARMS],flush=True)
    window = timing_window(start,sd_clock_snapshot())
    PAIR.save(out/"generation.json",outcomes)
    PAIR.save(out/"timing-window.json",window)
    assert all(len(rows)==N for rows in outcomes.values())
    print("controlled timing",window["controlled_relative_to_registered_sd_cpu_windows"],flush=True)


def replay_time(out):
    """Use only the prelocked first 12 identities if an SD timing overlapped."""
    previous = PAIR.read(out/"timing-window.json")
    assert not previous["controlled_relative_to_registered_sd_cpu_windows"]
    binding,models,words,codec = model_bundle(out)
    layout = models["distill"].head.layout
    before = sd_clock_snapshot()
    if any(p["unresolved_clock"] for p in before["window_projects"]):
        raise RuntimeError("SD timing is not yet closed; preserve generation results")
    saved = PAIR.read(out/"generation.json")
    rows = []
    for i,key in enumerate(binding["identities"][:12]):
        result = {}
        for arm in (("dense","distill") if i%2==0 else ("distill","dense")):
            row = W.generate(models[arm],"dense" if arm=="dense" else "width",layout,words,codec,key,None)
            assert all(row[k]==saved[arm][i][k] for k in ("rgb_sha256","ids_sha256","log_mass"))
            result[arm] = row
        rows.append(result)
    window = timing_window(before,sd_clock_snapshot())
    gain = float(np.median([1-r["distill"]["wall_s"]/r["dense"]["wall_s"] for r in rows]))
    PAIR.save(out/"controlled-repeat.json",{"window":window,"paired_wall_gain":gain,"identities":rows,"not_scored_again":True})


def score(out):
    lock = lock_at(out)
    tr = PAIR.read(out/"training-binding.json")
    dev = PAIR.read(out/"stage-b/development-nll.json")["per_image"]
    assert PAIR.sha(out/"stage-b/development-nll.json")==tr["heldout_nll_sha256"]
    generated = PAIR.read(out/"generation.json")
    assert all(len(generated[a])==N for a in ARMS)
    assert all([r["identity"] for r in generated[a]]==[k["identity"] for k in lock["identities"]] for a in ARMS)
    _,_,_,ref,authority = PAIR.tables()
    assert lock["fit"]==authority["fit"] and lock["dev"]==authority["reference"]
    with (out/"single-scoring").open("x",encoding="utf8") as handle:
        handle.write(datetime.now().astimezone().isoformat())
    with patch.object(W,"IMAGE_COUNT",N):
        quality = old.scores(out,ref,authority["labels"],lock,generated)
    cache = PAIR.read(out/"stage-b/teacher-cache.json")
    students = PAIR.read(out/"stage-b/student-training.json")["students"]
    old.summarize(out,dev,generated,quality,cache,students)
    primary = PAIR.read(out/"report.json")
    window = PAIR.read(out/"timing-window.json")
    controlled = window["controlled_relative_to_registered_sd_cpu_windows"]
    gain = primary["generation_runtime"]["distill"].get("paired_gain_vs_dense") if controlled else None
    if not controlled and (out/"controlled-repeat.json").is_file():
        repeated = PAIR.read(out/"controlled-repeat.json")
        controlled = repeated["window"]["controlled_relative_to_registered_sd_cpu_windows"]
        gain = repeated["paired_wall_gain"] if controlled else None
    gates = primary["gates"]["distill"] | {"wall_gain_vs_dense":gain is not None and gain>=.10}
    stage_a = PAIR.read(out/"stage-a/training.json")
    costs = {a:{"count":len(stage_a["trace"]),"flop":sum(row["arms"][a]["train_flop"] for row in stage_a["trace"]),
                "wall_s":sum(row["arms"][a]["wall_s"] for row in stage_a["trace"])} for a in ("dense","width")}
    quality_without_timing = all(value for key,value in gates.items() if key!="wall_gain_vs_dense")
    decision = "independent_seed_development_replication" if all(gates.values()) else (
        "quality_only_timing_unverified" if quality_without_timing and not controlled else "not_replicated")
    PAIR.save(out/"seed2-decision.json",{"decision":decision,"gates":gates,"seed":SEED,"distinct_training_seed":True,
        "controlled_wall_gain":gain,"controlled_timing":controlled,"frozen_n_pairs":N,"stage_a_cost":costs,
        "teacher_and_student_cost":primary["standalone_billed_boundaries"],"quality":quality,
        "primary_report_sha256":PAIR.sha(out/"report.json"),"no_new_real_reference":True,"formal_or_sealed_read":False})
    print("second training seed",decision,gates,flush=True)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("phase",choices=("freeze","train","generate","score","replay-time"))
    cli.add_argument("--out",type=Path,required=True)
    args = cli.parse_args()
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    {"freeze":freeze,"train":train,"generate":generate,"replay-time":replay_time,"score":score}[args.phase](args.out)
