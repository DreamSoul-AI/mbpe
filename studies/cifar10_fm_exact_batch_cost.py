"""Measure frozen NumPy and Rust exact decoding through real B1 and B4 requests."""

from argparse import ArgumentParser
from datetime import datetime
from io import BytesIO
import os
from pathlib import Path
import platform
from time import perf_counter, process_time
from unittest.mock import patch

import numpy as np
import psutil
import torch
from PIL import Image
from torch import nn

import cifar10_fm_exact_dispatch as old
from cifar10_fm_sample_shards import generate


ROOT = Path("tmp/2026-12-11-cifar-exact-production")
PREVIOUS = old.ROOT/"run-r01"
PANEL = (0,1,3,4)
ORDERS = (("raw","rust","numpy"),("numpy","rust","raw"),("rust","raw","numpy"),
          ("numpy","raw","rust"),("rust","numpy","raw"),("raw","numpy","rust"))
METHODS = ("raw","numpy","rust")
FLOOR = 4*1024**3
BYTES = 3072


def resources():
    available = psutil.virtual_memory().available
    if available < FLOOR:
        raise RuntimeError(f"Available memory fell below the existing 4 GiB floor: {available}")
    return int(available)


def load_assets():
    freeze = old.lifting.read(PREVIOUS/"frozen.json")
    previous = old.lifting.read(PREVIOUS/"replay.json")
    assert previous["failed"] == 0 and old.lifting.sha(PREVIOUS/"frozen.json") == previous["protocol"]
    for f in (Path(old.__file__),Path(old.__file__).with_suffix(".rs"),old.DLL):
        assert old.lifting.sha(f) == freeze["assets"][str(f)]
    manifest_path = old.RAW/"manifest.json"
    manifest = old.lifting.read(manifest_path)
    assert manifest["identity_namespace"] == old.archive.DOMAIN
    assert not manifest["official_manifest_accessed"] and not manifest["reference_loaded"]
    archive = old.lifting.read(old.RAW/f"shard-{old.SEED}.json")
    assert archive["manifest_sha256"] == old.lifting.sha(manifest_path)
    rows = {i["slot"]:i for i in manifest["rows"].values() if i["training_seed"] == old.SEED}
    lock = old.lifting.read(old.BAND/"lock.json")
    assert lock["fit"] == old.lifting.read(old.archive.FROZEN)["roles"]["fit"] and lock["seed"] == old.SEED and lock["power"] == 38
    raw = lock["anchors"]["raw"]
    assert old.lifting.sha(Path(raw["path"])) == raw["checkpoint_sha256"]
    assert raw["steps"] == 847 and raw["work"] == 275019300864
    panel = {}
    for slot in PANEL:
        row = rows[slot]
        key = {"identity":row["id"],"flow_seed":row["flow_seed"],"bpe_length":row["bpe_length"],
               "constraint_seed":row["endpoint_seeds"][0]}
        p = old.RAW/"objects"/f"{key['identity']}.npz"
        assert old.lifting.sha(p) == archive["records"][key["identity"]]["sha256"]
        panel[slot] = {"key":key,"archive":str(p),"archive_sha256":old.lifting.sha(p)}
    reference = {"device":"cpu","slots":list(PANEL),"b1_slot":4,"b4_order":list(PANEL),"steps":16,"matrix":ORDERS,
        "assets":{str(p):old.lifting.sha(p) for p in (Path(__file__),Path(old.__file__), old.DLL,
                  Path(old.generate.__code__.co_filename), ROOT/"protocol.md", ROOT/"device-gate.json",
                  PREVIOUS/"frozen.json",manifest_path,old.BAND/"lock.json")},
        "raw_checkpoint":raw["path"],"raw_checkpoint_sha256":raw["checkpoint_sha256"],
        "bpe_checkpoint":freeze["checkpoints"]["bpe80"]["path"],
        "bpe_checkpoint_sha256":freeze["checkpoints"]["bpe80"]["sha256"],
        "identities":panel,"torch":torch.__version__,"numpy":np.__version__,
        "python":platform.python_version(),"machine":platform.machine(),"cpu_reported":platform.processor(),
        "host_ram_bytes":int(psutil.virtual_memory().total),"official_or_sealed_read":False}
    start = perf_counter()
    raw_model = old.lifting.prior.NATIVE_ENDPOINT(256)
    raw_model.load_state_dict(torch.load(raw["path"],map_location="cpu",weights_only=True)["model"],strict=True)
    raw_s = perf_counter()-start
    start = perf_counter()
    model, words, tok, mapping = old.context("bpe80",freeze)
    return reference, (raw_model.eval(),words[:256],None,None), (model,words,tok,mapping), {
        "raw":raw_s,"bpe":perf_counter()-start}


def abi(native):
    # Rejection must happen before capsule loading when the runtime ABI is unknown.
    with patch.object(np,"__version__","0.0-unverified"):
        try:
            old.Dispatch()
        except RuntimeError as exc:
            assert "Unverified" in str(exc)
        else:
            raise AssertionError("Unknown ABI was accepted")
    groups = np.array([[0.0,-1024.0],[-2.0,0.0]])
    widths = np.array([0,2])
    expected = old.exact.suffix(groups,widths,2)
    actual,used = native.suffix(groups,widths,2)
    assert used
    old.bitwise(expected,actual)
    with np.errstate(over="raise"):
        fallback,used = native.suffix(groups,widths,2)
        assert not used
        old.bitwise(expected,fallback)
    rejects = 0
    for goal in (1,3,9):
        try:
            native.suffix(groups,widths,goal)
        except ValueError:
            rejects += 1
    assert rejects == 3
    return {"unknown_version_refused":True,"nondefault_fpe_fallback_bitwise":True,
            "zero_mass_refused":rejects,"known_abi_full_table_bitwise":True}


class Clocked(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model
        self.calls = 0
        self.seconds = 0.0
        self.shape = None

    def forward(self, state, time, active):
        tick = perf_counter()
        result = self.model(state,time,active)
        self.seconds += perf_counter()-tick
        self.calls += 1
        if self.shape is not None:
            assert self.shape == list(result.shape)
        self.shape = list(result.shape)
        return result


def request(mode, bundle, keys, native, capture=False):
    model, words, tokenizer, mapping = bundle
    width = np.asarray(list(map(len,words)))
    charged = Clocked(model)
    times, per_image, saved = {}, {}, {}

    def decode(ids):
        source = old.exact.pilot.pixel_rows(words,ids)
        rgb = old.exact.pilot.pixels(source)
        np.testing.assert_array_equal(old.exact.pilot.baseline.roles.vq.scan(rgb.transpose(2,0,1)[None])[0],source)
        return rgb, source

    def encoded(scores, free, key, stage):
        tick = perf_counter()
        prob, grouped, lengths, _ = old.exact.prepare(scores,width,len(free))
        prepared = perf_counter()
        extra = BYTES-len(free)*int(lengths[0])
        if mode == "rust":
            table, used = native.suffix(grouped,lengths-lengths[0],extra)
            assert used
        else:
            table = old.exact.suffix(grouped,lengths-lengths[0],extra)
        built = perf_counter()
        ids = old.exact.exact_sample(prob,width-lengths[0],table,extra,key["constraint_seed"])
        sampled = perf_counter()
        stage["constraint_s"] += sampled-tick
        rgb, source = decode(ids)
        stage["decode_s"] += perf_counter()-sampled
        item = {"group_s":prepared-tick,"dp_s":built-prepared,"draw_s":sampled-built,"log_mass":float(table[0,extra]),
                "terminal_logit_bytes":scores.nbytes,"dp_bytes":table.nbytes,
                "dp_scratch_bytes":8*(extra+1) if mode == "rust" else 0,"used_native":mode == "rust"}
        if capture:
            original = old.decode_rows(tokenizer,[mapping[ids]],BYTES,256)[0]
            np.testing.assert_array_equal(original,source)
            item.update({"logits_sha256":old.digest(scores),"table_sha256":old.digest(table),"table_shape":list(table.shape)})
            saved[key["identity"]] = {"logits":scores.copy(),"dp":table}
        per_image[key["identity"]] = item
        return {"failure":None,"free_bytes":int(width[free].sum())},ids,free,rgb

    def raw(free, key, stage):
        started = perf_counter()
        rgb,_ = decode(free)
        stage["decode_s"] += perf_counter()-started
        per_image[key["identity"]] = {"group_s":0.0,"dp_s":0.0,"draw_s":0.0,"log_mass":None,
                                     "terminal_logit_bytes":0,"dp_bytes":0,"dp_scratch_bytes":0,"used_native":False}
        return {"failure":None,"free_bytes":len(free)},free,free,rgb

    ram_before = psutil.Process().memory_info().rss
    start, cpu = perf_counter(), process_time()
    results = generate(charged,words,None,keys,timings=times,device="cpu",**(
        {"raw_endpoint":raw} if mode == "raw" else {"endpoint":encoded}))
    png = {}
    read = perf_counter()
    for (status,ids,free,rgb),key in zip(results,keys,strict=True):
        if status["failure"] is not None:
            raise ValueError(f"{key['identity']} {status['failure']}")
        stream = BytesIO()
        Image.fromarray(rgb).save(stream,format="PNG")
        png[key["identity"]] = stream.getvalue()
        with Image.open(BytesIO(png[key["identity"]])) as image:
            np.testing.assert_array_equal(rgb,np.asarray(image))
    finished = perf_counter()
    png_s = finished-read
    cpu_s = process_time()-cpu
    wall = finished-start
    mem = psutil.Process().memory_info()
    assert charged.calls == 16
    for (status,ids,free,rgb),key in zip(results,keys,strict=True):
        name = key["identity"]
        per_image[name].update({"ids_sha256":old.digest(ids),"free_sha256":old.digest(free),
                                "rgb_sha256":old.digest(rgb),"free_bytes":status["free_bytes"],"failure":None})
        if capture:
            saved.setdefault(name,{}).update(ids=ids,free=free,rgb=rgb,png=png[name])
    active = [BYTES if mode == "raw" else key["bpe_length"] for key in keys]
    wall_components = times["flow_s"] + times["constraint_s"] + times["decode_s"] + png_s
    return {"wall_s":wall,"cpu_s":cpu_s,"mode":mode,"steps":charged.calls,"flow_s":times["flow_s"],
            "forward_s":charged.seconds,"sampler_and_flow_overhead_s":times["flow_s"]-charged.seconds,
            "constraint_s":times["constraint_s"],"decode_s":times["decode_s"],"png_roundtrip_s":png_s,
            "host_bridge_and_other_wall_s":wall-wall_components,"cpu_gpu_transfer_s":0.0,
            "cpu_gpu_transfer_bytes":0,"terminal_shape":charged.shape,"active_lengths":active,
            "paid_batch_slots":len(keys)*max(active),"padding_slots":len(keys)*max(active)-sum(active),
            "rss_before_bytes":ram_before,"rss_after_bytes":mem.rss,"process_peak_wset_to_date_bytes":mem.peak_wset,
            "images":per_image},saved


def receipt(out):
    out.mkdir(exist_ok=False)
    old.lifting.save(out/"owner.json",{"pid":os.getpid(),"started":datetime.now().astimezone().isoformat(),
                     "resource_start":resources(),"gpu_started":False})
    admission = old.lifting.read(ROOT/"device-gate.json")
    assert admission["backend"] == "cpu" and not admission["gpu_started"]
    assert not torch.cuda.is_initialized()
    native = old.Dispatch()
    pretest = abi(native)
    lock, raw, bpe, load_times = load_assets()
    old.lifting.save(out/"frozen.json",lock | {"abi":pretest,"cold_model_load_wall_s":load_times})
    objects = out/"objects"
    objects.mkdir()
    replay = {}
    capture_hashes = {}
    blocks = {}
    warmup = {}
    context = {}
    try:
        for setting,slots in (("b1",(4,)),("b4",PANEL)):
            keys = [lock["identities"][i]["key"] for i in slots]
            replay[setting] = {}
            capture_hashes[setting] = {}
            capture_base = None
            for mode in METHODS:
                context = {"setting":setting,"phase":"replay","mode":mode}
                bundle = raw if mode == "raw" else bpe
                report, images = request(mode,bundle,keys,native,capture=True)
                replay[setting][mode] = report
                capture_hashes[setting][mode] = report["images"]
                if mode == "numpy":
                    capture_base = images
                    if setting == "b1":
                        p = lock["identities"][slots[0]]["archive"]
                        original = images[keys[0]["identity"]]
                        with np.load(p,allow_pickle=False) as stored:
                            for key,expected in (("logits",stored["logits"]),("ids",stored["ids"][1,0]),("rgb",stored["rgb"][1,0])):
                                old.bitwise(original[key],expected)
                if mode == "rust":
                    for name,row in images.items():
                        baseline = capture_base[name]
                        for field in ("logits","dp","ids","free","rgb"):
                            old.bitwise(row[field],baseline[field])
                        assert row["png"] == baseline["png"]
                for slot,key in zip(slots,keys,strict=True):
                    row = images[key["identity"]]
                    p = objects/f"{setting}-{mode}-{slot}"
                    np.savez(p.with_suffix(".npz"),**{k:v for k,v in row.items() if k not in ("dp","png")})
                    p.with_suffix(".png").write_bytes(row["png"])
            # Each method has made exactly one full, untimed preflight for this shape.
            warmup[setting] = {}
            for mode in reversed(METHODS):
                context = {"setting":setting,"phase":"warmup","mode":mode}
                warmup[setting][mode] = request(mode,raw if mode == "raw" else bpe,keys,native)[0]["wall_s"]
            blocks[setting] = []
            for i,order in enumerate(ORDERS):
                available = resources()
                trials = {}
                for mode in order:
                    context = {"setting":setting,"phase":"timing","round":i,"mode":mode}
                    trial = request(mode,raw if mode == "raw" else bpe,keys,native)[0]
                    for name, image in trial["images"].items():
                        expected = capture_hashes[setting][mode][name]
                        for field in ("ids_sha256","rgb_sha256","free_sha256","log_mass"):
                            assert image[field] == expected[field]
                    trials[mode] = trial
                blocks[setting].append({"round":i,"order":order,"trials":trials,"host_available_before_bytes":available})
                print(setting,i,[(mode,round(trials[mode]["wall_s"],4)) for mode in order],flush=True)
    except (AssertionError,ValueError,RuntimeError) as exc:
        old.lifting.save(out/"failed-request.json",context | {"exception":type(exc).__name__,"message":str(exc),
                         "completed_blocks":blocks,"replay_already_finished":replay})
        raise
    summaries = {}
    for shape,trials in blocks.items():
        reductions = [1-b["trials"]["rust"]["wall_s"]/b["trials"]["numpy"]["wall_s"] for b in trials]
        dt = [1-sum(x["dp_s"] for x in b["trials"]["rust"]["images"].values())/
                   sum(x["dp_s"] for x in b["trials"]["numpy"]["images"].values()) for b in trials]
        medians = {mode:float(np.median([b["trials"][mode]["wall_s"] for b in trials])) for mode in METHODS}
        summaries[shape] = {"wall_s_by_mode":medians,"median_paired_wall_saving":float(np.median(reductions)),
                            "median_paired_dp_saving":float(np.median(dt)),"n_positive":sum(s > 0 for s in reductions),
                            "pairs":len(trials),"pair_wall_savings":reductions}
    primary = summaries["b4"]
    verdict = primary["median_paired_wall_saving"] >= .05 and primary["n_positive"] >= 4
    same_shape_only = {}
    for mode in METHODS:
        shared = lock["identities"][4]["key"]["identity"]
        a,b = (replay[shape][mode]["images"][shared] for shape in ("b1","b4"))
        same_shape_only[mode] = {field:a.get(field)==b.get(field) for field in
                               ("ids_sha256","free_sha256","rgb_sha256","logits_sha256","table_sha256","log_mass")
                               if field in a}
    old.lifting.save(out/"report.json",{"decision":"cpu_b4_pass" if verdict else "previous_b1_only",
        "replay":replay,"warmup_s":warmup,"blocks":blocks,"summary":summaries,"b1_b4_shared_identity_check":same_shape_only,
        "timed_requests":36,"timed_bpe_pairs":12,"failed":0,"gpu_started":False,"reference_or_sealed_read":False,
        "frozen_sha256":old.lifting.sha(out/"frozen.json"),"finished":datetime.now().astimezone().isoformat()})
    print(summaries,flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out",required=True,type=Path)
    args = parser.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") not in ("", "-1"):
        raise RuntimeError("This admission receipt permits CPU only")
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    receipt(args.out)
