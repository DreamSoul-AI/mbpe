"""Train the missing spatial 512 arm and render its paired development comparison."""

import argparse
from hashlib import sha256
import os
from pathlib import Path
from statistics import median
from time import perf_counter, process_time

# The historical CPU data module clears the environment during import.
ADMITTED_VISIBLE_DEVICE = os.environ.get("CUDA_VISIBLE_DEVICES")

import numpy as np
import psutil
import torch
from torch import nn

import cifar10_discrete_fm_budget as flow
from cifar10_bpe_fit_exposure import table
from cifar10_fm_compute import CompleteBudget
from cifar10_fm_cost_ledger import read, sha
from cifar10_fm_reach_index import ReachIndex
from cifar10_fm_sample_shards import generate, load, store_atomic
from cifar10_fm_seed_pair import save_state
from cifar10_fm_spatial_sample import (
    CLASSES, LIBRARY, PLAN, SOURCE, ProjectionError, SegmentSupport, decode, geometry, project, write,
)
from cifar10_lossless_vq_bpe import scan
from rust_bpe_bytes import decode_rows


HISTORY = Path("tmp/2026-12-04-cifar-dense512-pilot")
FREQUENCY_SPEC = Path("tmp/2026-12-04-cifar-dense-prefix/dev-preflight/plan.json")
GALLERY = Path("tmp/2026-12-04-cifar-codec-drift")
ENGINEERING = Path("tmp/2026-12-04-cifar-spatial512-sample")
TARGET = 2**38
ARMS = ("frequency", "spatial_length", "spatial_segment")


def digest(value):
    return sha256(value.tobytes()).hexdigest()


def from_checkpoint(checkpoint):
    model = flow.pilot.Endpoint(1280)
    model.head = nn.Conv1d(flow.pilot.WIDTH, CLASSES, 1)
    model.load_state_dict(checkpoint["state"]["model"], strict=True)
    return model.eval()


def budget(lengths):
    ledger = CompleteBudget(TARGET)
    for indices in flow.groups(len(lengths)):
        work = 2 * int(lengths[indices].max()) * 126576
        if not ledger.fits_closer(work):
            break
        ledger.commit(work)
    ledger.check()
    return ledger.steps, ledger.total


def freeze():
    prior = read(SOURCE / "report.json")
    lock_path = SOURCE / "fit-lock.json"
    lock = read(lock_path)
    vocab = SOURCE / "spatial-512.json"
    source_streams = SOURCE / "streams.npz"
    assert prior["advancement"] and sha(lock_path) == prior["fit_lock_sha256"]
    assert sha(source_streams) == prior["streams_sha256"] and sha(vocab) == lock["candidate_sha256"]
    fit = lock["fit"]
    spec = read(FREQUENCY_SPEC)
    old_book = Path(spec["vocabulary"])
    assert sha(old_book) == lock["baseline_sha256"] == spec["vocabulary_sha256"]
    old_training = read(HISTORY / "gpu/training.json")
    old_pt = Path(old_training["checkpoint"])
    assert sha(old_pt) == old_training["checkpoint_sha256"] == lock["schedule_sha256"]
    assert sha(HISTORY / "gpu/protocol.json") == old_training["protocol_sha256"]
    assert read(HISTORY / "release.json")["exited"]
    old = torch.load(old_pt, map_location="cpu", weights_only=True)
    assert old["binding"] == {"training_seed": flow.SEED, "classes": CLASSES, "power": 38,
                              "fit": fit, "vocab_sha256": sha(old_book), "shared_init_vocab": 1280, "batch": 2}
    state = old["state"]
    assert state["seed"] == flow.SEED and state["initial"] == old_training["initial_sha256"]
    assert all(group["lr"] == .001 for group in state["optimizer"]["param_groups"])
    assert old["complete_updates"] == 370 and old["counted_work"] == old_training["work"]
    assert state["model"]["embedding.weight"].shape == (1281, 12)
    assert state["model"]["head.weight"].shape == (768, 24, 1)
    with np.load(source_streams, allow_pickle=False) as data:
        lengths = data["spatial_fit_lengths"]
        words = data["spatial_fit_ids"]
        old_lengths = data["frequency_fit_lengths"]
        assert fit == data["fit"].tolist() == spec["fit"]
        assert not set(fit) & set(spec["reference"]["hashes"])
        assert list(spec["reference"]["hashes"]) == lock["expected_development"]
        np.testing.assert_array_equal(data["actual_order"], [row["fit_indices"] for row in state["trace"]])
    books = {"frequency": table(old_book), "spatial": table(vocab)}
    assert all(len(book[1]) == CLASSES and len(book[3]) == 512 for book in books.values())
    rows = np.split(words, np.cumsum(lengths)[:-1])
    assert len(rows) == len(set(fit)) == 80 and [len(row) for row in rows] == lengths.tolist()
    for identity, ids in zip(fit, rows, strict=True):
        assert digest(decode(books["spatial"], ids)) == identity
    updates, work = budget(lengths)
    assert updates == 369 and budget(old_lengths) == (370, old["counted_work"])
    assert abs(work - old["counted_work"]) / TARGET <= .05
    gallery = read(GALLERY / "run/manifest.json")
    audit = read(GALLERY / "audit/independent.json")
    assert gallery["ref_keys"] == spec["reference"]["hashes"] == audit["independent_hwc_sha256"]
    assert not (audit["formal_reference_images_read"] or audit["sealed_images_read"])
    assert sha(GALLERY / "run/panel.npz") == audit["panel_sha256"]
    items = []
    for previous in spec["pairs"]:
        index = previous["common_fit_length_index"]
        assert previous["common_fit_length_hash"] == fit[index] and previous["bpe_length"] == old_lengths[index]
        items.append({**previous, "frequency_length": int(old_lengths[index]), "spatial_length": int(lengths[index])})
    assert len({item["identity"] for item in items}) == 12
    old_render = read(HISTORY / "gpu/render.json")
    assert sha(HISTORY / "gpu/training.json") == old_render["training_sha256"]
    assert not old_render["formal_or_sealed_data_read"]
    old_outputs = {row["identity"]: row for row in old_render["gallery"] if row["arm"] == "candidate"}
    assert set(old_outputs) == {item["identity"] for item in items}
    assets = (lock_path, source_streams, vocab, old_book, old_pt, FREQUENCY_SPEC, HISTORY / "release.json",
              HISTORY / "gpu/render.json", GALLERY / "run/manifest.json", GALLERY / "run/panel.npz", LIBRARY,
              ENGINEERING / "run-r02/protocol.json", Path(__file__), PLAN)
    protocol = {"assets": {str(path): sha(path) for path in assets}, "fit": fit, "items": items,
                "reference": spec["reference"], "init_sha256": state["initial"], "training_seed": flow.SEED,
                "noise_seed": flow.SEED+1, "batch_train": 2, "batch_generate": 1, "steps": 16, "classes": CLASSES,
                "target": TARGET, "spatial": {"updates": updates, "work": work, "vocab_sha256": sha(vocab)},
                "frequency": {"updates": old["complete_updates"], "work": old["counted_work"],
                              "vocab_sha256": sha(old_book), "checkpoint_sha256": sha(old_pt)},
                "formal_or_sealed_data_read": False}
    return protocol, books, rows, old, old_outputs


def train(rows, protocol, device, updates, *, ancestor=None):
    state = {}
    result = flow.train(rows, 1280, CLASSES, device, TARGET, seed=flow.SEED, resume=ancestor,
                        capture=state, step_limit=updates)
    model, initial, trace, work, elapsed, cuda_times, peak = result
    assert initial == state["initial"] == protocol["init_sha256"]
    assert len(trace) == updates and len(state["optimizer"]["state"]) == 7
    assert {int(entry["step"]) for entry in state["optimizer"]["state"].values()} == {updates}
    groups = flow.groups(len(rows))
    for record in trace:
        indices = next(groups)
        assert indices.tolist() == record["fit_indices"]
        widths = [len(rows[i]) for i in indices]
        assert record["active_lengths"] == widths
        assert sum(record["conv_train_flop"].values()) == 2*max(widths)*126576
    return model.eval(), state, {"updates": updates, "work": work, "train_s": elapsed,
                               "train_cuda_stream_conv_ms": cuda_times, "train_peak_allocated_bytes": peak,
                               "paid": sum(2*max(r["active_lengths"]) for r in trace), "last_loss": trace[-1]["loss"]}


def exact(first, second):
    if isinstance(first, torch.Tensor):
        return torch.equal(first, second)
    if isinstance(first, dict):
        return first.keys() == second.keys() and all(exact(first[key], second[key]) for key in first)
    if isinstance(first, (tuple, list)):
        return len(first) == len(second) and all(exact(a, b) for a, b in zip(first, second, strict=True))
    return first == second


def project_endpoint(scores, free, item, book, widths, index, segment=None):
    rng = np.random.default_rng(item["constraint_seed"])
    start = perf_counter()
    failure = None
    try:
        ids = project(scores, index, rng, segment)
    except ProjectionError as error:
        failure = error.reason
        ids = np.empty(0, dtype=np.int64)
    projection = perf_counter()-start
    start = perf_counter()
    rgb = np.empty(0, dtype=np.uint8)
    if failure is None:
        try:
            rgb = decode(book, ids)
        except (AssertionError, ValueError):
            failure = "pixel_decode"
    elapsed = perf_counter()-start
    cross, cuts = geometry(ids, widths)
    status = {"failure": failure, "free_bytes": int(widths[free].sum()), "crossing_tokens": cross,
              "rng_state": rng.bit_generator.state}
    return (status, ids, free, rgb), {"constraint_s": projection, "decode_s": elapsed}, cuts


def one_image(model, family, book, item, sampling, device):
    item = {**item, "bpe_length": item[f"{family}_length"]}
    index, widths, segment = sampling
    status, timings = {}, {}

    def endpoint(scores, free, item, times):
        out, cost, cuts = project_endpoint(scores, free, item, book, widths, index, segment)
        status.update(scores=scores, free=free, cuts=cuts)
        times.update(cost)
        return out

    cuda = device.type == "cuda"
    if cuda:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    start, cpu_start = perf_counter(), process_time()
    main = generate(model, book[1], None, [item], endpoint=endpoint, timings=timings, device=device)[0]
    if cuda:
        torch.cuda.synchronize()
    actual = {"wall_s": perf_counter()-start, "process_cpu_s": process_time()-cpu_start,
              "peak_allocated": torch.cuda.max_memory_allocated() if cuda else None,
              "peak_reserved": torch.cuda.max_memory_reserved() if cuda else None,
              "resident_allocated": torch.cuda.memory_allocated() if cuda else None,
              "stages": timings.copy(), "host_logits_bytes": status.get("scores", np.empty(0)).nbytes}
    arm = "frequency" if family == "frequency" else "spatial_segment"
    outcomes = {arm: (main, actual)}
    if "scores" not in status or family == "frequency":
        return item, outcomes, status.get("scores")
    scores = status["scores"]
    diagnostic, cost, _ = project_endpoint(scores, status["free"], item, book, widths, index)
    stages = {**timings, **cost}
    outcomes["spatial_length"] = (diagnostic, {"stages": stages, "wall_s": None, "host_logits_bytes": scores.nbytes,
        "measured_phase_sum_s": stages["flow_s"] + stages.get("transfer_s", 0.) + cost["constraint_s"] + cost["decode_s"]})
    if main[0]["failure"] is None:
        start = perf_counter()
        ids, cuts = main[1], status["cuts"]
        try:
            assert main[0]["crossing_tokens"] == 0 and len(cuts) == 512
            codec, _, native_order, _ = book
            pieces = np.split(native_order[ids], cuts[:-1])
            decoded = decode_rows(codec, pieces, 6, 256).ravel()
            np.testing.assert_array_equal(decoded, scan(main[3].transpose(2, 0, 1)[None])[0])
        except (AssertionError, ValueError):
            main[0]["failure"] = "segment_readback"
            outcomes[arm] = ((*main[:3], np.empty(0, dtype=np.uint8)), actual)
        actual["verification_s"] = perf_counter()-start
    if diagnostic[0]["failure"] is None and main[0]["failure"] is None:
        assert diagnostic[0]["rng_state"] == main[0]["rng_state"]
    return item, outcomes, scores


def search_index(book, items, family):
    widths = np.array(list(map(len, book[1])))
    index = ReachIndex(LIBRARY, widths, tuple(item[f"{family}_length"] for item in items), 3072)
    segment = SegmentSupport(index) if family == "spatial" else None
    return index, widths, segment


def preflight(out):
    protocol, books, rows, _, _ = freeze()
    write(out / "protocol.json", protocol)
    cpu = torch.device("cpu")
    _, part, _ = train(rows, protocol, cpu, 2)
    save_state(out / "resume-2.pt", part)
    prior = torch.load(out / "resume-2.pt", map_location="cpu", weights_only=True)
    model, resumed, receipt = train(rows, protocol, cpu, 6, ancestor=prior)
    _, full, _ = train(rows, protocol, cpu, 6)
    assert exact(resumed, full)
    save_state(out / "resume-6.pt", resumed)
    book = books["spatial"]
    panel = protocol["items"][:2]
    sampling = search_index(book, panel, "spatial")
    count = 0
    for item in panel:
        binding, arms, _ = one_image(model, "spatial", book, item, sampling, cpu)
        for name, (result, _) in arms.items():
            assert result[0]["failure"] is None and result[3].nbytes == 3072
            store_atomic(out/f"{name}-{item['identity']}.npz", {**binding, "arm": name}, result)
            count += 1
    assert count == 4
    write(out / "report.json", {"complete_state_resume_exact": True, "checkpoint_sha256": sha(out/"resume-6.pt"),
                                "protocol_sha256": sha(out/"protocol.json"), "endpoints": count, "train": receipt,
                                "formal_or_sealed_data_read": False})
    print("Exact CPU 2+4 continuation and four diagnostic RGB8 outputs", flush=True)


def actual(out, pre):
    if ADMITTED_VISIBLE_DEVICE != "0":
        raise ValueError("A supervisor must select the admitted card")
    protocol, books, rows, old, old_outputs = freeze()
    proof = read(pre / "report.json")
    assert proof["complete_state_resume_exact"] and proof["endpoints"] == 4
    assert proof["protocol_sha256"] == sha(pre/"protocol.json") and protocol == read(pre/"protocol.json")
    write(out/"protocol.json", protocol)
    (out/"samples").mkdir()
    (out/"logits").mkdir()
    os.environ["CUDA_VISIBLE_DEVICES"] = ADMITTED_VISIBLE_DEVICE
    tick = perf_counter()
    torch.cuda.init()
    assert torch.cuda.get_device_name(0) == "NVIDIA GeForce RTX 5090 D v2"
    context_s = perf_counter()-tick
    device = torch.device("cuda:0")
    trained, state, receipt = train(rows, protocol, device, protocol["spatial"]["updates"])
    assert receipt["work"] == protocol["spatial"]["work"]
    assert receipt["paid"] * 126576 == receipt["work"]
    path = out/"spatial-38.pt"
    save_state(path, {"state":state, "binding":{"training_seed":flow.SEED,"fit":protocol["fit"],"classes":CLASSES,
               "vocab_sha256":protocol["spatial"]["vocab_sha256"],"batch":2,"shared_init_vocab":1280},
               "power":38,"complete_updates":receipt["updates"],"counted_work":receipt["work"]})
    del trained, state
    receipt.update(checkpoint=str(path), checkpoint_sha256=sha(path))
    write(out/"training.json", receipt)
    reports, sessions, failures = [], [], []
    for turn, order in enumerate((("frequency", "spatial"), ("spatial", "frequency"))):
        panel = protocol["items"][turn*6:(turn+1)*6]
        for family in order:
            torch.cuda.empty_cache()
            start = perf_counter()
            state = old if family == "frequency" else torch.load(path, map_location="cpu", weights_only=True)
            model = from_checkpoint(state).to(device)
            torch.cuda.synchronize()
            setup = perf_counter()-start
            book = books[family]
            start = perf_counter()
            sampling = search_index(book, panel, family)
            index_s = perf_counter()-start
            index, _, segment = sampling
            cold = one_image(model, family, book, panel[0], sampling, device)[1]
            sessions.append({"family":family,"turn":turn,"load_s":setup,"index_s":index_s,
                             "index_bytes":index.allocation_bytes,
                             "segment_extra_bytes":0 if segment is None else segment.masks.nbytes+segment.lower.nbytes,
                             "cold":{k:v[1] for k,v in cold.items()}})
            for original in panel:
                item, arms, scores = one_image(model, family, book, original, sampling, device)
                key = item["identity"]
                scores_path = out/"logits"/f"{key}.npy"
                score_sha = None
                if family == "spatial" and scores is not None:
                    np.save(scores_path,scores)
                    score_sha = sha(scores_path)
                for name,(result,timing) in arms.items():
                    expected = {**item,"arm":name,"device":str(device),"steps":16,"vocab_sha256":
                        protocol[family]["vocab_sha256"],"checkpoint_sha256":protocol["frequency"]["checkpoint_sha256"]
                        if family=="frequency" else receipt["checkpoint_sha256"],"logits_sha256":score_sha}
                    sample = out/"samples"/f"{name}-{key}.npz"
                    store_atomic(sample,expected,result)
                    loaded,*back = load(sample,expected)
                    assert all(np.array_equal(x,y) for x,y in zip(back,result[1:],strict=True))
                    equality = None
                    if name == "frequency":
                        record = old_outputs[key]
                        old_sample = Path(record["path"])
                        assert sha(old_sample) == record["sha256"]
                        _,*old_arrays = load(old_sample,{k:record[k] for k in ("identity","bpe_length","flow_seed","constraint_seed","checkpoint_sha256")})
                        equality = all(np.array_equal(a,b) for a,b in zip(back,old_arrays,strict=True))
                    if loaded["failure"] is not None:
                        failures.append({"identity":key,"arm":name,"failure":loaded["failure"]})
                    reports.append({**loaded,"timing":timing,"path":str(sample),"sha256":sha(sample),
                                    "historical_payload_exact":equality})
            del model
    complete = len(reports) == 36 and not failures and all(
        row["historical_payload_exact"] for row in reports if row["arm"]=="frequency")
    write(out/"render.json",{"training_sha256":sha(out/"training.json"),"protocol_sha256":sha(out/"protocol.json"),
        "context_s":context_s,"sessions":sessions,"samples":reports,"failures":failures,"endpoint_gate":complete})
    if not complete:
        raise ValueError("Three-way RGB8 or archived frequency parity failed")
    print("CUDA spatial training", receipt,"and 36 same-card RGB8 outputs",flush=True)


def score(out, gpu, release):
    from cifar10_discrete_fm_smoke import ASSET, ViTForImageClassification, ViTImageProcessor, features, mmd
    from cifar10_fm_blind_decision import BOOT_SEED, DRAWS, frequencies, kernel, sampled_effect

    exit_note = read(release)
    assert exit_note["exited"] and exit_note["phase"]["exit"] == 0 and not exit_note["phase"]["timeout"]
    spec, rendered = read(gpu/"protocol.json"), read(gpu/"render.json")
    assert rendered["endpoint_gate"] and not rendered["failures"] and rendered["protocol_sha256"] == sha(gpu/"protocol.json")
    assert rendered["training_sha256"] == sha(gpu/"training.json")
    panel_path = GALLERY/"run/panel.npz"
    assert spec["assets"][str(panel_path)] == sha(panel_path)
    manifest = read(GALLERY/"run/manifest.json")
    assert all(sha(ASSET/name)==value for name,value in manifest["feature_assets"].items())
    with np.load(panel_path,allow_pickle=False) as data:
        reference, labels = data["truth_feat"], data["labels"]
        assert data["ref_keys"].tolist() == spec["reference"]["hashes"] and reference.shape == (20,192)
    pairs = [item["identity"] for item in spec["items"]]
    samples = {(row["arm"],row["identity"]):row for row in rendered["samples"]}
    assert set(samples) == {(arm,key) for arm in ARMS for key in pairs} and len(pairs)==12
    model = ViTForImageClassification.from_pretrained(str(ASSET),local_files_only=True).eval()
    processor = ViTImageProcessor.from_pretrained(str(ASSET),local_files_only=True)
    vectors, counts = {}, {}
    for arm in ARMS:
        pictures = []
        rows = [samples[arm,key] for key in pairs]
        for row in rows:
            path = Path(row["path"])
            assert sha(path) == row["sha256"] and row["failure"] is None
            _,_,_,rgb = load(path,{k:row[k] for k in ("arm","identity","flow_seed","constraint_seed","checkpoint_sha256")})
            pictures.append(rgb)
        vectors[arm] = features(np.stack(pictures),model,processor)
        counts[arm] = {"attempts":len(rows),"valid_rgb8":len(pictures),"free_wrong_total":sum(r["free_bytes"]!=3072 for r in rows),
                       "any_crossing":sum(r["crossing_tokens"]>0 for r in rows),"crossing_tokens":sum(r["crossing_tokens"] for r in rows)}
    values = {arm:mmd(vector,reference) for arm,vector in vectors.items()}
    rng = np.random.default_rng(BOOT_SEED)
    reference_draws = frequencies(rng,labels,DRAWS)
    sample_draws = frequencies(rng,np.zeros(12,dtype=np.uint8),DRAWS)
    contrasts, draws = {}, {}
    for left,right in (("spatial_segment","frequency"),("spatial_length","frequency"),("spatial_segment","spatial_length")):
        x,y = vectors[left],vectors[right]
        key = f"{left}_minus_{right}"
        draws[key] = sampled_effect(kernel(x,x)-kernel(y,y),kernel(x,reference)-kernel(y,reference),sample_draws,reference_draws)
        point = values[left]-values[right]
        contrasts[key] = {"point":point,"basic95":(2*point-np.quantile(draws[key],[.975,.025])).tolist()}
    a,b = ([samples[arm,key]["timing"] for key in pairs] for arm in ("frequency","spatial_segment"))
    time_ratio = median(y["wall_s"]/x["wall_s"] for x,y in zip(a,b,strict=True))
    memory_ratio = max(row["peak_allocated"] for row in b)/max(row["peak_allocated"] for row in a)
    quality_gate = contrasts["spatial_segment_minus_frequency"]["basic95"][1] < 0
    cost_gate = time_ratio <= 1.10 and memory_ratio <= 1.10
    np.savez_compressed(out/"features.npz",reference=reference,labels=labels,identities=pairs,**vectors,**draws)
    write(out/"report.json",{"values":values,"contrasts":contrasts,"counts":counts,"time_ratio":time_ratio,
        "peak_allocated_ratio":memory_ratio,"quality_gate":quality_gate,"cost_gate":cost_gate,
        "advance":quality_gate and cost_gate,"score_scope":"seen development, conditional on one training seed",
        "render_sha256":sha(gpu/"render.json"),"release_sha256":sha(release),"feature_sha256":sha(out/"features.npz"),
        "draws":DRAWS,"boot_seed":BOOT_SEED,"formal_delta":None})
    print("Development MMD²", values,"contrasts",contrasts,"cost",time_ratio,memory_ratio,flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase", choices=("preflight","cuda","score"))
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--input", type=Path)
    cli.add_argument("--release", type=Path)
    args = cli.parse_args()
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    args.out.mkdir(parents=True, exist_ok=False)
    if args.phase == "preflight":
        preflight(args.out)
    elif args.phase == "cuda":
        actual(args.out,args.input)
    else:
        score(args.out,args.input,args.release)
