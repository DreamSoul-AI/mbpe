"""Measure no-cross-batch padding recovery from the frozen CIFAR-10 BPE-80 streams."""

import argparse
from hashlib import sha256
from itertools import islice
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import psutil

from cifar10_bpe_fit_exposure import encode, table
from cifar10_fm_compute import CompleteBudget, LAYERS, convolution_terms
from cifar10_fm_cost_ledger import FROZEN, batches, geometry, read, sha
from cifar10_fm_length_template import PLAN, save
from cifar10_lossless_vq_bpe import scan


SOURCE = Path("tmp/2026-12-02-cifar-bpe-fit80/verified")
NEAR = Path("tmp/2026-12-04-cifar-fit-neighbor/run")
ATLAS = {p:Path(f"tmp/2026-12-02-cifar-bpe-fit80-flow{p}/verified") for p in (38,40)}
SEED, PAD = 291203, -100
SECTION = "### 保持原 B2 优化器批的等长执行"
MODES = ("current", "two_groups", "ideal")
GATE = .05


def digest(a):
    return sha256(a.tobytes()).hexdigest()


def sources():
    fit_report, fit_audit = (read(p) for p in (SOURCE/"report.json", SOURCE.parent/"audit/independent.json"))
    manifest, receipt = (read(NEAR/p) for p in ("manifest.json", "report.json"))
    assert not any(manifest[k] for k in ("formal_reference_loaded", "formal_outputs_loaded"))
    assert not fit_report["formal_reference_loaded"] and fit_report["frozen_sha256"] == sha(FROZEN)
    assert receipt["manifest_sha256"] == sha(NEAR/"manifest.json")
    assert sha(SOURCE/"report.json") == fit_audit["report_sha256"]
    assert fit_audit["matched_original_rgb_hashes"] == 80
    frozen = read(FROZEN)
    assert fit_report["fit_identity"] == manifest["fit"] == frozen["roles"]["fit"]
    assert manifest["diagnostic"] == frozen["roles"]["seen_diagnostic"]
    archive = NEAR/"distance.npz"
    assert sha(archive) == receipt["distance_sha256"]
    with np.load(archive, allow_pickle=False) as obj:
        images = {k:obj[k] for k in ("fit","dev")}
        meta = json.loads(obj["meta"].item())
    assert meta["fit_roles"] == manifest["fit"] and meta["development_roles"] == manifest["diagnostic"]
    for k, ids in (("fit",manifest["fit"]),("dev",manifest["diagnostic"])):
        x = images[k]
        assert x.dtype == np.uint8 and x.shape == (len(ids),32,32,3)
        assert digest(x) == meta["array_sha256"][k] and [digest(row) for row in x] == ids
    return images, fit_report, manifest


def encode_and_restore(images, fit_report):
    path = SOURCE/"fit80-bpe.json"
    assert fit_report["fit80_merge_count"] == 1024 and sha(path) == fit_report["fit80_sha256"]
    loaded = table(path)
    words = loaded[1]
    assert len(words) == 1280 and [w.hex() for w in words] == fit_report["fit80_words"]
    # Explicit span address inverse, independent of the production reshape/unscan.
    r,c,ch = np.indices((32,32,3))
    addresses = 12*(16*(r//2)+c//2)+6*(r%2)+3*(c%2)+ch
    np.testing.assert_array_equal(np.sort(addresses.ravel()),np.arange(3072))
    archive = SOURCE/"streams.npz"
    assert sha(archive) == fit_report["streams_sha256"]
    with np.load(archive,allow_pickle=False) as data:
        frozen_ids, frozen_lengths = data["fit80_ids"], data["fit80_lengths"]
    result = {}
    for role, x in images.items():
        raw = scan(x.transpose(0,3,1,2))
        bpe = encode(loaded,raw)
        np.testing.assert_array_equal(raw[:,addresses],x)
        for row, image in zip(bpe,x,strict=True):
            expanded = np.frombuffer(b"".join(words[i] for i in row),dtype=np.uint8)
            assert expanded.size == 3072 and np.array_equal(expanded[addresses],image)
        if role == "fit":
            payload = np.concatenate(bpe).astype("<u2")
            np.testing.assert_array_equal(payload,frozen_ids)
            np.testing.assert_array_equal(list(map(len,bpe)),frozen_lengths)
            assert digest(payload) == fit_report["fit80_id_payload_sha256"]
        result[role] = {"raw":raw,"bpe":bpe}
    return result


def bill(kind, shapes):
    kernels,_ = geometry(kind)
    total = dict.fromkeys(LAYERS,0)
    for n,width in shapes:
        physical = [([n,c,width],[n,o,width]) for o,c,_ in kernels]
        parts = convolution_terms(physical,kernels)
        for layer,values in parts.items():
            total[layer] += sum(values.values())
    return total


def layout(lengths, mode):
    a,b = lengths
    if mode == "ideal" or (mode == "two_groups" and a != b):
        return ((1,a),(1,b))
    return ((2,max(a,b)),)


def pack(members, shape):
    n,width = shape
    assert len(members) == n
    target = np.full((n,width),PAD,dtype=np.int64)
    for i,row in enumerate(members):
        target[i,:len(row)] = row
    return target


def panel(rows, pairs, kind):
    lengths, arrays = np.asarray(list(map(len,rows))), {}
    pair_lengths = lengths[pairs]
    for mode in MODES:
        shapes = np.zeros((len(pairs),2,2),dtype=np.int64)
        active, paid, ops = [], [], []
        for i,(indices,count) in enumerate(zip(pairs,pair_lengths,strict=True)):
            groups = layout(count,mode)
            shapes[i,:len(groups)] = groups
            active.append(int(count.sum()))
            if mode == "ideal":
                paid.append(int(count.sum()))
            else:
                a,b = (rows[j] for j in indices)
                targets = [pack((a,b),groups[0])] if len(groups) == 1 else [pack((x,),s) for x,s in zip((a,b),groups,strict=True)]
                consumed = [v[v != PAD] for target in targets for v in target]
                np.testing.assert_array_equal(consumed[0],a)
                np.testing.assert_array_equal(consumed[1],b)
                assert tuple(map(len,consumed)) == tuple(count)
                paid.append(sum(x.size for x in targets))
            ops.append(list(bill(kind,groups).values()))
        arrays[mode] = {"shapes":shapes,"active":np.asarray(active),"paid":np.asarray(paid),"ops":np.asarray(ops)}
    for key in ("active","paid","ops"):
        np.testing.assert_array_equal(arrays["two_groups"][key],arrays["ideal"][key])
    return arrays


def summarize(rows):
    by_layer = rows["ops"].sum(axis=0)
    active,paid = int(rows["active"].sum()),int(rows["paid"].sum())
    used = rows["shapes"][rows["shapes"][...,0]>0]
    return {"active":active,"paid":paid,"padding":paid-active,
            "work":int(by_layer.sum()),"work_by_layer":dict(zip(LAYERS,by_layer.tolist(),strict=True)),
            "num_distinct_tensor_shapes":int(len(np.unique(used,axis=0))),
            "single_row_groups":int(np.count_nonzero(used[:,0]==1)),"two_row_groups":int(np.count_nonzero(used[:,0]==2)),
            "width_range":[int(used[:,1].min()),int(used[:,1].max())],
            "maximum_concurrent_group_elements":int(np.prod(used,axis=1).max())}


def stop(lengths, kind, power, mode):
    ledger = CompleteBudget(2**power)
    for pair in batches(SEED,len(lengths)):
        charge = sum(bill(kind,layout([lengths[j] for j in pair],mode)).values())
        if not ledger.fits_closer(charge):
            break
        ledger.commit(charge)
    ledger.check()
    return {"steps":ledger.steps,"work":ledger.total,"exposures":2*ledger.steps}


def comparison(raw,bpe):
    active, original, candidate = bpe["current"]["active"],bpe["current"],bpe["two_groups"]
    raw_paid = raw["current"]["paid"]
    candidates = candidate["work_by_layer"]
    recoverable = original["paid"]-candidate["paid"]
    assert recoverable == original["padding"] and raw_paid == raw["two_groups"]["paid"]
    return {"active_saving_vs_raw":1-active/raw_paid,"current_paid_saving_vs_raw":1-original["paid"]/raw_paid,
            "padding_share_of_potential_position_saving":recoverable/(raw_paid-active),
            "max_work_saving_vs_current_bpe":1-candidate["work"]/original["work"],
            "bpe_to_raw_after_zero_padding":candidate["work"]/raw["current"]["work"],
            "head_saving_needed_vs_zero_pad_bpe":1-(raw["current"]["work"]-candidates["input"]-candidates["body"])/candidates["head"]}


def run(out):
    started = perf_counter()
    plan_text = PLAN.read_text(encoding="utf-8").split(SECTION,1)[1].split("\n### ",1)[0]
    plan = out/"frozen-plan.md"
    plan.write_text(SECTION+plan_text,encoding="utf-8")
    images, fit_report, manifest = sources()
    streams = encode_and_restore(images,fit_report)
    fit_pairs = np.asarray(list(islice(batches(SEED,80),972)))
    dev_pairs = np.arange(20).reshape(-1,2)
    physical = {role:{kind:panel(rows,pairs,kind) for kind,rows in streams[role].items()}
                for role,pairs in (("fit",fit_pairs),("dev",dev_pairs))}
    summaries, snapshots = {}, {}
    for label, role, n in (("fit38","fit",243),("fit40","fit",972),("dev","dev",10)):
        arms = {a:{m:summarize({k:v[:n] for k,v in rows.items()}) for m,rows in panel_rows.items()}
                for a,panel_rows in physical[role].items()}
        summaries[label] = {"steps":n,"arms":arms,"comparison":comparison(arms["raw"],arms["bpe"])}
    budgets = {}
    for power, loc in ATLAS.items():
        meta, archived = [read(loc/name) for name in ("protocol.json","report.json")]
        assert (meta["arm"],meta["classes"],meta["batch"],meta["power"],meta["schedule_seed"],meta["training_seed"]) == ("bpe80",1280,2,power,SEED,SEED)
        assert meta["fit_sha256"] == manifest["fit"] and meta["vocabulary_sha256"] == fit_report["fit80_sha256"]
        assert meta["fit_id_payload_sha256"] == fit_report["fit80_id_payload_sha256"] and not meta["reference_loaded"]
        m = summaries[f"fit{power}"]["arms"]["bpe"]["current"]
        recorded = meta["position_plan"]
        assert [m[k] for k in ("active","paid","work","work_by_layer","width_range")] == [recorded[k] for k in
               ("active","paid","training_conv_flop","training_conv_flop_by_layer","width_range")]
        assert archived["steps"] == summaries[f"fit{power}"]["steps"] and archived["work"] == m["work"]
        budgets[str(power)] = {a:{m:stop(list(map(len,rows)),a,power,m) for m in MODES} for a,rows in streams["fit"].items()}
        for a, existing in (("raw",meta["comparators"]["raw"]),("bpe",archived)):
            assert all(budgets[str(power)][a]["current"][k] == existing[k] for k in ("steps","work"))
        snapshots[str(power)] = {name:sha(loc/name) for name in ("report.json","protocol.json")}
    assets = {str(path):sha(path) for path in (FROZEN,SOURCE/"fit80-bpe.json",SOURCE/"report.json",SOURCE/"streams.npz",NEAR/"distance.npz",NEAR/"manifest.json")}
    archive = {f"{role}_{kind}_{mode}_{metric}":values for role,arms in physical.items()
               for kind,modes in arms.items() for mode,metrics in modes.items() for metric,values in metrics.items()}
    for role,arms in streams.items():
        for kind,rows in arms.items():
            archive[f"{role}_{kind}_ids"] = np.concatenate(rows).astype("<u2")
            archive[f"{role}_{kind}_lengths"] = np.asarray(list(map(len,rows)))
    np.savez_compressed(out/"position-ledger.npz",fit_pairs=fit_pairs,dev_pairs=dev_pairs,**archive)
    gate = all(summaries[k]["comparison"]["max_work_saving_vs_current_bpe"] >= GATE for k in ("fit38","fit40"))
    gate = gate and summaries["dev"]["comparison"]["max_work_saving_vs_current_bpe"] >= 0
    save(out/"report.json",{"summaries":summaries,"budget_projections":budgets,"gate":GATE,"gate_pass":gate,
         "roundtrips_per_arm":{"fit":80,"dev":20},"gradient_ran":False,"formal_data_read":False,
         "run_seconds":perf_counter()-started})
    save(out/"protocol.json",{"source":sha(Path(__file__)),"frozen_plan":sha(plan),"assets":assets,"frozen_runs":snapshots,
         "fit_identities":manifest["fit"],"dev_identities":manifest["diagnostic"],"schedule_seed":SEED,"optimizer_batch_size":2,
         "formal_data_read":False})
    print("Maximum BPE work recovery",{k:v["comparison"]["max_work_saving_vs_current_bpe"] for k,v in summaries.items()}, "gate",gate,flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    args.out.mkdir(parents=True,exist_ok=False)
    run(args.out)
