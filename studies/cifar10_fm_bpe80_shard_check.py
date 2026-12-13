"""Exercise two frozen identities per formal checkpoint without opening references."""

import argparse
from pathlib import Path

import numpy as np
import psutil
import torch
from torch import nn

from cifar10_bpe_fit_exposure import table
from cifar10_fm_sample_shards import FROZEN, load, pilot, produce, read, receipt, sha, store_atomic


READY = Path("tmp/2026-12-02-cifar-bpe80-blind-seeds/readiness-complete.json")
FIT80 = Path("tmp/2026-12-02-cifar-bpe-fit80/verified")
SEEDS = (291203, 291204, 291205)
IDS = (0, 1)


def manifest():
    ready = read(READY)
    frozen = read(FROZEN)
    vocab = FIT80/"fit80-bpe.json"
    fit_report = read(FIT80/"report.json")
    sampler = ready["sampler"]
    assert sha(FROZEN) == ready["fit_protocol_sha256"]
    assert sha(vocab) == ready["bpe80_vocabulary_sha256"] == fit_report["fit80_sha256"]
    assert fit_report["fit_identity"] == frozen["roles"]["fit"]
    assert sampler["tensor_batch"] == 1 and sampler["steps"] == pilot.STEPS == 16
    assert sampler["columns"] == ["identity","flow_seed","constraint_seed","bpe80_length"]
    assert ready["formal_generated_total_at_this_budget"] == 6000
    assert ready["formal_reference"]["signed_count"] == 0
    with np.load(FIT80/"streams.npz", allow_pickle=False) as archive:
        lengths = archive["fit80_lengths"]
    assert len(lengths) == len(set(frozen["roles"]["fit"])) == 80
    identities = {}
    for seed in SEEDS:
        draws = np.random.default_rng(np.random.SeedSequence([seed,1000,3])).choice(lengths,size=1000)
        rows = [[i, seed*10000+2*i, seed*10000+2*i+1, int(n)] for i,n in enumerate(draws)]
        assert rows == sampler["identities_by_training_seed"][str(seed)]
        identities[str(seed)] = rows
    slots = ready["slots"]
    assert ready["present"] == len(slots) == 6
    assert {(s["seed"],s["arm"]) for s in slots} == {(seed,arm) for seed in SEEDS for arm in ("raw","bpe80")}
    assert len({s["sha256"] for s in slots}) == 6
    for slot in slots:
        path = Path(slot["path"])
        assert slot["state"] == "present" and slot["power"] == 38
        assert abs(slot["flop"]-2**38) <= .05*2**38
        assert sha(path) == slot["sha256"] and sha(path.parent/"protocol.json") == slot["protocol_sha256"]
    return {"readiness_sha256": sha(READY), "fit_protocol_sha256": sha(FROZEN), "vocab_sha256": sha(vocab),
            "slots": slots, "identities_by_seed": identities, "smoke_ids": list(IDS),
            "batch": 1, "steps": pilot.STEPS, "formal_reference_signed": 0}


def context(slot, locked, digest, words):
    arm, seed = slot["arm"], slot["seed"]
    model = pilot.Endpoint(len(words))
    selected = words
    if arm == "raw":
        model.head = nn.Conv1d(pilot.WIDTH,256,1)
        selected = words[:256]
    state = torch.load(slot["path"], map_location="cpu", weights_only=True)
    if "binding" in state:
        binding = state["binding"]
        assert state["power"] == 38 and binding["training_seed"] == seed and binding["arm"] == arm
        assert binding["frozen_protocol_sha256"] == locked["fit_protocol_sha256"]
        if arm == "bpe80":
            assert binding["vocabulary_sha256"] == locked["vocab_sha256"]
        state = state["state"]["model"]
    else:
        assert (arm,seed) == ("raw",SEEDS[0])
    model.load_state_dict(state, strict=True)
    rows = locked["identities_by_seed"][str(seed)]
    reach = None if arm=="raw" else pilot.reachability(np.asarray(list(map(len,selected))),max(row[3] for row in rows))
    bindings = {}
    for i in IDS:
        identity, flow_seed, constraint_seed, length = rows[i]
        bindings[i] = dict(identity=identity, flow_seed=flow_seed, constraint_seed=constraint_seed, bpe_length=length,
                           arm=arm, training_seed=seed, power=38, manifest_sha256=digest,
                           checkpoint_sha256=slot["sha256"], vocab_sha256=locked["vocab_sha256"])
    return bindings, model.eval(), selected, reach


def reject(action):
    try:
        action()
    except ValueError:
        return
    raise AssertionError("Invalid shard accepted")


def run(out, phase):
    write = pilot.baseline.roles.source.write_result
    locked = manifest()
    path = out/"manifest.json"
    if phase == "first":
        write(path,locked)
    else:
        assert read(path) == locked
    digest = sha(path)
    _, words, _, _ = table(FIT80/"fit80-bpe.json")
    assert len(words) == 1280
    results = {}
    previous = read(out/"first.json") if phase=="resume" else None
    for slot in locked["slots"]:
        name = f"{slot['seed']}-{slot['arm']}"
        directory = out/name
        if phase == "first":
            directory.mkdir()
        bindings, model, selected, reach = context(slot,locked,digest,words)
        if phase == "first":
            done = produce(directory,[0],bindings,model,selected,reach)
            reject(lambda: receipt(directory,IDS,bindings,complete=True))
        else:
            assert receipt(directory,IDS,bindings,complete=False)["missing"] == [1]
            done = produce(directory,[1,0],bindings,model,selected,reach)
            assert sha(directory/"0.npz") == previous[name]["samples"][0]["sha256"]
        for field, wrong in (("training_seed",-1),("arm","wrong"),("checkpoint_sha256","wrong")):
            mutated = {**bindings,0:{**bindings[0],field:wrong}}
            reject(lambda: receipt(directory,[0],mutated,complete=True))
        reject(lambda: receipt(directory,[0,0],bindings,complete=True))
        for sample in done["samples"]:
            i = sample["identity"]
            status, ids, free, rgb = load(directory/f"{i}.npz",bindings[i])
            n = pilot.SIZE if slot["arm"]=="raw" else bindings[i]["bpe_length"]
            assert ids.shape == free.shape == (n,)
            assert ids.min() >= 0 and ids.max() < len(selected)
            assert free.min() >= 0 and free.max() < len(selected)
            if status["failure"] is None:
                expanded = b"".join(selected[int(code)] for code in ids)
                assert len(expanded) == pilot.SIZE
                restored = pilot.baseline.roles.vq.scan(rgb.transpose(2,0,1)[None])[0]
                assert restored.tobytes() == expanded
            if phase=="resume" and i==0 and name==f"{SEEDS[0]}-bpe80":
                failure_dir = out/"failure-control"
                failure_dir.mkdir()
                store_atomic(failure_dir/"0.npz",bindings[0],
                             ({"failure":"injected_test"},ids,free,np.empty(0,dtype=np.uint8)))
                before = sha(failure_dir/"0.npz")
                failure = produce(failure_dir,[0],bindings,model,selected,reach)
                assert failure["failures"] == {"injected_test":1}
                assert sha(failure_dir/"0.npz") == before
        results[name] = done
    write(out/f"{phase}.json",results)
    print({key: [len(value["samples"]),value["failures"]] for key,value in results.items()},flush=True)
    if phase=="resume" and any(value["failures"] for value in results.values()):
        raise RuntimeError("A frozen smoke identity failed; receipts retained")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--phase",choices=("first","resume"),required=True)
    parser.add_argument("--cpu",type=int,required=True)
    args = parser.parse_args()
    psutil.Process().cpu_affinity([args.cpu])
    pilot.baseline.roles.source.history.configure_cpu()
    run(args.out,args.phase)
