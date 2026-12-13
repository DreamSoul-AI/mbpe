"""Score a bounded, balanced dense panel with frozen models and exact windows."""

import argparse
from hashlib import sha256
from pathlib import Path
import time

import numpy as np

import cifar10_window_codec_study as study


FIRST = 384
GROUP = 50
MAX_IMAGES = 400
BUDGET_SECONDS = 18*60
MODES = ("full","near96")
history, codecs, context = study.history, study.codecs, study.context


def freeze_group(images, owners, configurations):
    rows = np.repeat(owners,study.GRID-FIRST)
    cuts = np.tile(np.arange(FIRST,study.GRID,dtype=np.int64),len(owners))
    labels = images[rows,cuts]
    windows = codecs.windows(images,rows,cuts)
    packed, manifest = {}, {}
    for arm,(codec,geometry) in configurations.items():
        tokens = codecs.encode(windows,cuts,arm,codec,geometry)
        codecs.verify_streams(tokens,windows,cuts,arm,codec)
        ids,lengths = codecs.pack(tokens)
        manifest[arm] = {**codecs.position_account(ids,lengths,arm),
                         "tensor_ids_sha256":sha256(memoryview(ids).cast("B")).hexdigest()}
        packed[arm] = {"ids":ids,"lengths":lengths,"rows":rows,"cuts":cuts,"labels":labels}
    return packed,manifest


def finish_group(run, endpoint, packed, manifest, models):
    common = packed["raw"]
    saved = {key:common[key] for key in ("rows","cuts","labels")}
    shapes = {}
    for arm, data in packed.items():
        for seed in study.SEEDS:
            started = time.perf_counter()
            scores = study.evaluate(data,models[arm,seed],MODES)
            props = scores["shape_full"]
            if arm not in shapes:
                shapes[arm] = props
            else:
                np.testing.assert_array_equal(shapes[arm],props)
            if int(props.prod(1).sum())!=manifest[arm]["actual_padded"]:
                raise ValueError("Reported dense tensor width does not match actual model batches")
            for mode in MODES:
                saved[f"{arm}_{seed}_{mode}"] = scores[mode]
            study.event("window_codec.dense_arm_complete",arm=arm,seed=seed,images=endpoint,
                        actual_padded=manifest[arm]["actual_padded"],seconds=time.perf_counter()-started)
    for arm,width in shapes.items():
        saved[f"shape_{arm}"] = width
    path = run/f"dense-group-{endpoint:03}.npz"
    pending = path.with_suffix(".pending.npz")
    np.savez_compressed(pending,**saved)
    pending.replace(path)
    study.save_json(run/f"dense-account-{endpoint:03}.json",
                    {"arm":manifest,"score_sha256":history.digest_file(path),"owners":np.unique(common["rows"]).tolist()})


def summaries(run, endpoint, classes):
    paths = sorted(run.glob("dense-group-*.npz"))
    chunks = [history.read_pack(path) for path in paths]
    if not chunks:
        raise ValueError("No dense score groups found")
    seen = np.concatenate([np.unique(chunk["rows"]) for chunk in chunks])
    if len(np.unique(seen))!=endpoint or len(seen)!=endpoint:
        raise ValueError("Cumulative panel repeated or omitted dense images")
    common = {key:np.concatenate([chunk[key] for chunk in chunks]) for key in ("rows","cuts","labels")}
    result = {}
    for seed in study.SEEDS:
        scores = {}
        for arm in study.ARMS:
            scores[arm] = {**common,"shape_full":np.concatenate([chunk[f"shape_{arm}"] for chunk in chunks]),
                           **{mode:np.concatenate([chunk[f"{arm}_{seed}_{mode}"] for chunk in chunks]) for mode in MODES}}
        result[seed] = study.summarize(scores,classes,None)
    study.save_json(run/f"dense-report-{endpoint:03}.json",{"images":endpoint,"targets":len(common["labels"]),
                                                           "seeds":result})
    if endpoint==100:
        selected = (common["cuts"]-FIRST-common["rows"]%4)%4==0
        seed = study.SEEDS[0]
        raw = np.concatenate([chunk[f"raw_{seed}_full"] for chunk in chunks])
        quarter = {}
        for arm in study.ARMS:
            full = np.concatenate([chunk[f"{arm}_{seed}_full"] for chunk in chunks])
            quarter[arm] = {"nll":float(full[selected].mean(dtype=np.float64)),
                            "paired_delta":study.subset_delta(full,raw,common["rows"],selected,classes)}
        study.save_json(run/"dense-quarter-100.json",{"targets":int(selected.sum()),"seed":seed,"arms":quarter})


def run_dense(run):
    identities = study.read_json(history.frozen(codecs.SOURCE,"dev-identities.json"))
    classes = np.array([item["label"] for item in identities])
    order_path = codecs.SOURCE/"dense-image-order.npy"
    original_order = np.load(order_path,allow_pickle=False)
    np.testing.assert_array_equal(original_order,context.ordered_dense_images(identities))
    order = original_order[:MAX_IMAGES]
    images = np.load(history.frozen(codecs.SOURCE,"dev-bytes.npy"),mmap_mode="r",allow_pickle=False)
    configurations = {arm:study.config_for(arm) for arm in study.ARMS}
    models = {(arm,seed):study.trained(run,arm,seed) for seed in study.SEEDS for arm in study.ARMS}
    study.event("window_codec.dense_started",budget_seconds=BUDGET_SECONDS,roster_sha256=history.digest_file(order_path))
    limit = time.perf_counter()+BUDGET_SECONDS
    last, endpoint = 0., 0
    for start in range(0,MAX_IMAGES,GROUP):
        if start and time.perf_counter()+last*1.08>=limit:
            break
        before = time.perf_counter()
        owners = order[start:start+GROUP]
        if np.bincount(classes[owners],minlength=10).tolist()!=[GROUP//10]*10:
            raise ValueError("Dense subsets must remain balanced by image class")
        study.event("window_codec.dense_group_started",begin=start,images=len(owners))
        tokens, ledger = freeze_group(images,owners,configurations)
        endpoint = start+len(owners)
        finish_group(run,endpoint,tokens,ledger,models)
        summaries(run,endpoint,classes)
        last = time.perf_counter()-before
        study.event("window_codec.dense_group_complete",end=endpoint,seconds=last)
    study.event("window_codec.dense_complete",images=endpoint)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,required=True)
    args = parser.parse_args()
    history.configure_cpu()
    run_dense(args.run)
