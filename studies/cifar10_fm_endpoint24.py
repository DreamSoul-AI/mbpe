"""Extend the reference-free terminal sensitivity panel with independent CPU identities."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

import numpy as np
import psutil
from scipy.stats import t as student_t
import torch

from cifar10_discrete_fm_smoke import ASSET, ViTForImageClassification, ViTImageProcessor, features
from cifar10_fm_cost_ledger import FROZEN, read, sha
from cifar10_fm_endpoint_conditional import Capture, FIT80, TARGET, pilot, table
from cifar10_fm_endpoint_mmd import SOURCE, SEEDS, describe, grams, noise_control, offdiag, source
from cifar10_fm_endpoint_rgb import endpoint_draws
from cifar10_fm_sample_shards import generate

DOMAIN = "mbpe-endpoint24-dev-v1"
COPIES = 16
NEW_PER_SEED = 6
OLD_FLOW_ROOT = Path("tmp/2026-12-04-cifar-endpoint-conditional/run")
WEIGHTS = {291203:Path("tmp/2026-12-02-cifar-bpe-fit80-flow38/verified/bpe80-38.pt")}
WEIGHTS.update({seed:Path(f"tmp/2026-12-02-cifar-bpe80-blind-seeds/{seed}/verified/bpe80-38.pt")
                for seed in SEEDS if seed != 291203})


def save_json(path, data):
    with path.open("x",encoding="utf8") as dst:
        json.dump(data,dst,indent=2,allow_nan=False)


def hashed_int(seed, slot, purpose):
    return int.from_bytes(sha256(f"{DOMAIN}/{seed}/{slot}/{purpose}".encode()).digest()[:8],"little")


def vocab_and_lengths():
    path = FIT80/"fit80-bpe.json"
    frozen, fit = read(FROZEN), read(FIT80/"report.json")
    assert sha(path) == fit["fit80_sha256"] and fit["fit_identity"] == frozen["roles"]["fit"]
    _, words, _, _ = table(path)
    assert len(words) == 1280 and [word.hex() for word in words] == fit["fit80_words"]
    stream = FIT80/"streams.npz"
    with np.load(stream,allow_pickle=False) as stored:
        lengths = stored["fit80_lengths"]
    assert len(lengths) == len(set(fit["fit_identity"])) == 80
    assert np.issubdtype(lengths.dtype,np.integer) and ((lengths > 0)&(lengths <= TARGET)).all()
    return words, lengths, sha(path), sha(stream)


def checkpoint_metadata(legacy):
    bindings = {}
    for seed, path in WEIGHTS.items():
        expected = {i["checkpoint_sha256"] for i in legacy["rows"].values()
                    if i["arm"] == "bpe80" and i["seed"] == seed}
        assert expected == {sha(path)}
        p = path.parent/"protocol.json"
        original = read(p)
        assert original["training_seed"] == seed and original["power"] == 38 and original["arm"] == "bpe80"
        assert original["frozen_protocol_sha256"] == sha(FROZEN) and not original["reference_loaded"]
        bindings[str(seed)] = {"path":str(path),"sha256":sha(path),"protocol_sha256":sha(p)}
    return bindings


def freeze(root):
    legacy = read(SOURCE/"main/protocol.json")
    historical = read(SOURCE/"historical/protocol.json")
    anchor = read(OLD_FLOW_ROOT/"report.json")
    assert not legacy["formal_reference_loaded"] and not historical["formal_reference_loaded"]
    words,lengths,vocab_sha,stream_sha = vocab_and_lengths()
    old_bpe = [k for k,i in legacy["rows"].items() if i["arm"] == "bpe80"]
    assert len(old_bpe) == 6
    old_flows = {r["identity"]["flow_seed"] & 0xFFFFFFFF for r in anchor["results"].values()}
    old_terminals = {s for panel in (legacy,historical) for row in panel["rows"].values() for s in row["seeds"]}
    rows = {}
    for seed in SEEDS:
        for slot in range(NEW_PER_SEED):
            label = f"{DOMAIN}-{seed}-{slot}"
            flow = 0xE0000000 | (hashed_int(seed,slot,"flow") & 0x0FFFFFFF)
            length = int(np.random.default_rng(hashed_int(seed,slot,"length")).choice(lengths))
            terminals = [hashed_int(seed,slot,f"terminal-{i}") for i in range(COPIES)]
            assert flow not in old_flows and len(set(terminals)) == COPIES and not old_terminals.intersection(terminals)
            old_flows.add(flow)
            old_terminals.update(terminals)
            rows[label] = {"id":label,"training_seed":seed,"slot":slot,"flow_seed":flow,
                           "bpe_length":length,"endpoint_seeds":terminals}
    assets = legacy["deit_assets"]
    assert all(sha(ASSET/name) == digest for name,digest in assets.items())
    manifest = {"identity_namespace":DOMAIN,"flow_seed_interval":[0xE0000000,0xEFFFFFFF],
            "attempted_new":len(rows),"expected_panel":24,"existing_identities":old_bpe,
            "official_manifest_accessed":False,"reference_loaded":False,"raw_image_source_loaded":False,
            "rows":rows,"checkpoints":checkpoint_metadata(legacy),"feature_assets":assets,
            "prior_feature_sha256":read(SOURCE/"main/report.json")["feature_sha256"],
            "prior_protocol_sha256":sha(SOURCE/"main/protocol.json"),
            "vocabulary_sha256":vocab_sha,"fitting_lengths_sha256":stream_sha,"fitting_protocol_sha256":sha(FROZEN),
            "sampler_steps":16,"tensor_batch":1,"streams_per_identity":COPIES,
            "method_order":["reach","exact"],"implementation_sha256":sha(Path(__file__))}
    assert len(words) == 1280 and len(rows) == 18
    save_json(root/"manifest.json",manifest)
    for name in ("objects","failures"):
        (root/name).mkdir()
    print("frozen",len(rows),sha(root/"manifest.json"),flush=True)


def load_fixed(check,manifest, seed):
    path = Path(check["path"])
    assert sha(path) == check["sha256"] and sha(path.parent/"protocol.json") == check["protocol_sha256"]
    state = torch.load(path, map_location="cpu",weights_only=True)
    binding = state["binding"]
    assert state["power"] == 38 and binding["training_seed"] == seed and binding["arm"] == "bpe80"
    assert binding["frozen_protocol_sha256"] == manifest["fitting_protocol_sha256"]
    assert binding["vocabulary_sha256"] == manifest["vocabulary_sha256"]
    assert binding["fit_sha256"] == read(FROZEN)["roles"]["fit"]
    model = pilot.Endpoint(1280).eval()
    model.load_state_dict(state["state"]["model"],strict=True)
    return model


class StatesCapture(Capture):
    def forward(self,state,time,active):
        if self.calls == 0:
            self.initial = state[0].numpy().copy()
        if self.calls == pilot.STEPS-1:
            self.before_end = state[0].numpy().copy()
        return super().forward(state,time,active)


def save_object(path,meta,**arrays):
    meta = {**meta,"array_sha256":{key:sha256(value.tobytes()).hexdigest() for key,value in arrays.items()}}
    with NamedTemporaryFile(dir=path.parent,suffix=".partial",delete=False) as tmp:
        temporary = Path(tmp.name)
        np.savez(tmp,meta=json.dumps(meta,allow_nan=False),**arrays)
        tmp.flush()
        os.fsync(tmp.fileno())
    try:
        os.link(temporary,path)
    finally:
        temporary.unlink()


def verify_packet(path,item,manifest_sha, model_sha):
    with np.load(path,allow_pickle=False) as z:
        meta = json.loads(z["meta"].item())
        assert meta["identity"] == item and meta["manifest_sha256"] == manifest_sha and meta["checkpoint_sha256"] == model_sha
        names = ("logits","initial","before_end","ids","rgb","features")
        assert set(z.files) == set(names) | {"meta"}
        for name in names:
            assert sha256(z[name].tobytes()).hexdigest() == meta["array_sha256"][name]
        a = z["features"]
        assert a.shape == (2,COPIES,192) and np.isfinite(a).all()
        assert z["rgb"].shape == (2,COPIES,32,32,3) and z["rgb"].dtype == np.uint8
        return meta,a


def shard(root,seed):
    manifest_path = root/"manifest.json"
    manifest = read(manifest_path)
    digest = sha(manifest_path)
    assert manifest["identity_namespace"] == DOMAIN and manifest["implementation_sha256"] == sha(Path(__file__))
    assert not manifest["official_manifest_accessed"] and not manifest["reference_loaded"]
    words, _, vocab_sha, stream_sha = vocab_and_lengths()
    assert vocab_sha == manifest["vocabulary_sha256"] and stream_sha == manifest["fitting_lengths_sha256"]
    checkpoint = manifest["checkpoints"][str(seed)]
    model = load_fixed(checkpoint,manifest,seed)
    assert all(sha(ASSET/name)==value for name,value in manifest["feature_assets"].items())
    extractor = ViTForImageClassification.from_pretrained(str(ASSET),local_files_only=True).eval()
    processor = ViTImageProcessor.from_pretrained(str(ASSET),local_files_only=True)
    selected = {k:i for k,i in manifest["rows"].items() if i["training_seed"] == seed}
    assert len(selected) == NEW_PER_SEED
    widths = np.asarray(list(map(len,words)))
    reach = pilot.reachability(widths,max(i["bpe_length"] for i in selected.values()))
    records = {}
    for key,item in selected.items():
        path = root/"objects"/f"{key}.npz"
        if path.exists():
            meta, _ = verify_packet(path,item,digest,checkpoint["sha256"])
            records[key] = {"status":"reused","sha256":sha(path),"elapsed_s":meta["elapsed_s"]}
            continue
        tick = perf_counter()
        sampler_item = {"identity":key,"flow_seed":item["flow_seed"],
                        "constraint_seed":item["endpoint_seeds"][0],"bpe_length":item["bpe_length"]}
        captured = StatesCapture(model)
        try:
            produced = generate(captured,words,reach,[sampler_item])[0]
            if produced[0]["failure"] is not None:
                raise ValueError(f"Native generation failed: {produced[0]['failure']}")
            assert captured.calls == 16
            rng = torch.Generator(device="cpu").manual_seed(item["flow_seed"])
            np.testing.assert_array_equal(captured.initial,torch.randint(len(words),(item["bpe_length"],),generator=rng).numpy())
            logits = captured.last
            ids,rgb,logz = endpoint_draws(logits,words,item["endpoint_seeds"])
            np.testing.assert_array_equal(ids[0,0],produced[1])
            np.testing.assert_array_equal(rgb[0,0],produced[3])
            np.testing.assert_array_equal(widths[ids].sum(axis=2),TARGET)
            found = features(rgb.reshape(-1,32,32,3),extractor,processor).reshape(2,COPIES,192)
            assert np.isfinite(found).all()
            elapsed = perf_counter()-tick
            meta = {"identity":item,"manifest_sha256":digest,"checkpoint_sha256":checkpoint["sha256"],
                    "free_bytes":produced[0]["free_bytes"],"log_length_event_probability":logz,
                    "elapsed_s":elapsed,"valid_endpoints":2*COPIES,
                    "steps":captured.calls,"decode_length":TARGET,"native_reach_first_exact_match":True}
            save_object(path,meta,logits=logits,initial=captured.initial,before_end=captured.before_end,
                        ids=ids,rgb=rgb,features=found)
            records[key] = {"status":"complete","sha256":sha(path),"elapsed_s":elapsed}
            print(key, "received", elapsed,flush=True)
        except Exception as e:
            failure = {"status":"failed","error_type":type(e).__name__,"error":str(e),
                       "identity":item,"elapsed_s":perf_counter()-tick}
            path = root/"failures"/f"{key}.json"
            if not path.exists():
                save_json(path,failure)
            records[key] = failure
            print(key, failure,flush=True)
    save_json(root/f"shard-{seed}.json",{"expected":len(selected),"success":sum(v["status"]!="failed" for v in records.values()),
                                         "manifest_sha256":digest,"records":records})


def jackknife(g,labels):
    variances, estimates, pseudo = [], [], {}
    for s in SEEDS:
        sel = np.flatnonzero(labels==s)
        z = g[np.ix_(sel,sel)]
        n = len(z)
        assert n >= 3
        estimate = offdiag(z)
        leave = np.asarray([offdiag(np.delete(np.delete(z,j,axis=0),j,axis=1)) for j in range(n)])
        np.testing.assert_allclose(leave.mean(),estimate,rtol=0,atol=1e-10)
        variance = (n-1)/n*np.square(leave-leave.mean()).sum()
        variances.append(float(variance))
        estimates.append(estimate)
        pseudo[str(s)] = {"n":n,"mean":estimate,"delete_one":leave.tolist(),"jackknife_variance":float(variance)}
    sum_v = float(sum(variances))
    dof = sum_v**2/sum(v**2/(pseudo[str(s)]["n"]-1) for v,s in zip(variances,SEEDS,strict=True)) if sum_v else None
    se = np.sqrt(sum_v)/len(SEEDS)
    mean = float(np.mean(estimates))
    half = student_t.ppf(.975,dof)*se if dof is not None else 0
    return {"seed_details":pseudo,"mean":mean,"se":float(se),"dof":dof,
            "interval95_approx":[float(mean-half),float(mean+half)]}


def analyze(root):
    manifest_path = root/"manifest.json"
    digest = sha(manifest_path)
    manifest = read(manifest_path)
    old, protocol, reported = source("main")
    assert reported["protocol_sha256"] == manifest["prior_protocol_sha256"] and reported["feature_sha256"] == manifest["prior_feature_sha256"]
    assert protocol["deit_assets"] == manifest["feature_assets"]
    collected, labels, packet_hashes, states, incomplete = {}, {}, {}, set(), []
    rosters = {str(seed):read(root/f"shard-{seed}.json") for seed in SEEDS if (root/f"shard-{seed}.json").is_file()}
    for key in manifest["existing_identities"]:
        collected[key], labels[key] = old[key],protocol["rows"][key]["seed"]
    for key,item in manifest["rows"].items():
        path = root/"objects"/f"{key}.npz"
        seed = item["training_seed"]
        if not path.is_file():
            incomplete.append(key)
            continue
        meta, value = verify_packet(path,item,digest,manifest["checkpoints"][str(seed)]["sha256"])
        state = meta["array_sha256"]["initial"]
        assert state not in states
        states.add(state)
        packet_hashes[key] = sha(path)
        recorded = rosters[str(seed)]["records"][key]
        assert recorded["status"] in ("complete","reused") and recorded["sha256"] == packet_hashes[key]
        collected[key], labels[key] = value,seed
    summary = {"new_expected":18,"new_received":len(packet_hashes),"panel_expected":24,"panel_received":len(collected),
               "incomplete_identities":incomplete,"recorded_failure_files":sorted(x.name for x in (root/"failures").glob("*.json")),
               "manifest_sha256":digest,"packets":packet_hashes,"reference_loaded":False,"official_manifest_accessed":False}
    if len(collected) == 24:
        order = list(collected)
        full = np.stack([collected[k] for k in order])
        strata = np.asarray([labels[k] for k in order])
        assert list(np.unique(strata,return_counts=True)[1]) == [8,8,8]
        h,aa,bb = grams(full)
        summary["primary"] = describe(h,aa,bb,strata)
        summary["primary_jackknife"] = jackknife(h,strata)
        ix = [i for i,k in enumerate(order) if k in packet_hashes]
        summary["new_only"] = jackknife(h[np.ix_(ix,ix)],strata[ix])
        z = (full[:,0]-full[:,1]).mean(axis=1)
        linear = z@z.T/z.shape[1]
        summary["linear_sensitivity"] = jackknife(linear,strata)
        control = noise_control(full,strata)
        summary["same_protocol_noise"] = {k:{"mean":float(v.mean()),"central95":np.quantile(v,[.025,.975]).tolist()}
                                          for k,v in control.items()}
        summary["necessary_protocol_qualification"] = (
            summary["primary_jackknife"]["interval95_approx"][0]>0
            and summary["new_only"]["mean"]>0
            and min(summary["primary"]["leave_one_seed_out"].values())>0)
        np.savez(root/"panel-grams.npz",h=h,aa=aa,bb=bb,linear=linear,identities=order,seeds=strata,**control)
        summary["panel_grams_sha256"] = sha(root/"panel-grams.npz")
    save_json(root/"analysis.json",summary)
    print({k:v for k,v in summary.items() if k not in ("packets","primary_jackknife","new_only","primary","linear_sensitivity")},flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--phase",choices=("freeze","shard","analyze"),required=True)
    parser.add_argument("--seed",type=int,choices=SEEDS)
    parser.add_argument("--cpu",type=int,required=True)
    args = parser.parse_args()
    psutil.Process().cpu_affinity([args.cpu])
    pilot.baseline.roles.source.history.configure_cpu()
    if args.phase == "freeze":
        freeze(args.out)
    elif args.phase == "shard":
        assert args.seed is not None
        shard(args.out,args.seed)
    else:
        analyze(args.out)
