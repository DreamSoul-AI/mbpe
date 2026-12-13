"""Test a single fixed MED prefix with fitting-fold reserve and a real CPU endpoint."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import psutil
import torch

import cifar10_med_prefix as prefix
from rust_bpe_bytes import decode_rows


ROOT = Path("tmp/2026-12-08-cifar-med35")
PRIOR = prefix.ROOT / "run-r01"
RULES = 35
CLASSES = 256 + RULES
SEED = 291203
WIDTH = 3072
FIT_LENGTH_RANKS = (8,28,51,71)
CONTROLS = ("raw","med")
med = prefix.med
flow = med.baseline.flow


def pictures(rows):
    return [med.offset_inverse(row,32,32) for row in rows]


def residual_rows(images):
    return np.stack([med.scan(med.residual(image,"med")) for image in images])


def restore_all(table, rows, clean, images):
    expanded = decode_rows(table[0], [table[2][row] for row in rows], WIDTH, 256)
    for values, ref, image in zip(expanded, clean, images, strict=True):
        np.testing.assert_array_equal(values,ref)
        np.testing.assert_array_equal(med.restore(med.offset_inverse(values,32,32),"med"),image)


def vocabulary(mother, path):
    doc = prefix.cost.prefix_document(med.baseline.read(mother),RULES)
    med.save_json(path,doc)
    table = med.baseline.table(path)
    assert len(table[1]) == CLASSES and len(table[3]) == RULES
    return table


def fold_check(out, residual, raw, images, schedule, folds, identities):
    receipts = []
    for no, role in enumerate(folds):
        given, hidden = role["fit"],role["hold"]
        assert len(given)==60 and len(hidden)==20 and set(given).isdisjoint(hidden)
        assert sorted(given+hidden)==list(range(80))
        directory = out/f"fold-{no}"
        directory.mkdir()
        mother = directory/"parent-bpe.json"
        med.baseline.fit_vocab(residual[given],mother,budget=256)
        table = vocabulary(mother, directory/"prefix-bpe.json")
        visible = med.normal_ids(residual[hidden],table)
        restore_all(table,visible,residual[hidden],[images[i] for i in hidden])
        np.savez_compressed(directory/"held-streams.npz", ids=np.concatenate(visible).astype("<u2"),
                            lengths=np.asarray(list(map(len,visible)),dtype="<u2"))
        local = {i:j for j,i in enumerate(hidden)}
        pairs = [(a,b) for a,b in schedule if a in local and b in local]
        held = [(local[a],local[b]) for a,b in pairs]
        raw_cost = prefix.accounting(raw[hidden],held,256)
        fitted = prefix.accounting(visible,held,CLASSES)
        saving = 1-fitted["conv_flop"]/raw_cost["conv_flop"]
        receipts.append({"fold":no,"fit_ids":[identities[i] for i in given],"hold_ids":[identities[i] for i in hidden],
                          "original_pairs":pairs,"raw":raw_cost,"med35":fitted,"saving":saving,
                          "pass_10_percent":saving>=.10,"fold_table":med.wire.sha(directory/"prefix-bpe.json"),
                          "held_streams":med.wire.sha(directory/"held-streams.npz"),"rgb8":len(hidden)})
        print(f"Fold {no}: {len(pairs)} pairs, saving {saving:.6%}",flush=True)
    assert len(receipts)==4 and sorted(i for r in folds for i in r["hold"])==list(range(80))
    return receipts


def fitting(out):
    out.mkdir(parents=True,exist_ok=False)
    raw,dev,ids = prefix.fit_roles()
    assert dev is None
    old = med.baseline.read(med.OLD/"protocol.json")
    rankings = med.baseline.read(PRIOR/"fit-rankings.json")
    logged = rankings["entries"][RULES-1]
    assert logged["rules"]==RULES and not rankings["development_pixels_read"]
    prior_source = med.baseline.read(prefix.PARENT/"locked-inputs.json")
    assert prior_source["fit"]==old["fit"]==ids["fit"] and not prior_source["formal_data_read"]
    assert {Path(path):hash for path,hash in prior_source["sources"].items()}[prefix.MOTHER]==med.wire.sha(prefix.MOTHER)
    images = pictures(raw)
    residual = residual_rows(images)
    schedule = old["schedule"]
    vocab_path = out/"chosen-bpe.json"
    table = vocabulary(prefix.MOTHER,vocab_path)
    tokens = med.normal_ids(residual,table)
    restore_all(table,tokens,residual,images)
    base = prefix.accounting(raw,schedule,256)
    candidate = prefix.accounting(tokens,schedule,CLASSES)
    assert candidate=={key:value for key,value in logged.items() if key!="rules"}
    model = prefix.StaticPrefix.fit(np.bincount(np.concatenate(tokens),minlength=CLASSES))
    side, side_stats = med.build_side("med_bpe",model,table)
    side_path = out/"chosen.side"
    side_path.write_bytes(side)
    decoded,words = prefix.open_side(side,RULES)
    assert words==table[1]
    np.testing.assert_array_equal(decoded.freq,model.freq)
    probe = prefix.cost.probe(flow.pilot.Endpoint(CLASSES),tokens,schedule[0],CLASSES)
    folds = fold_check(out,residual,raw,images,schedule,old["folds"],ids["fit"])
    source_paths = (Path(__file__),ROOT/"protocol.md",med.OLD/"protocol.json",med.baseline.FROZEN,
                    PRIOR/"fit-rankings.json",prefix.MOTHER,vocab_path,side_path)
    lengths = np.sort(np.asarray(list(map(len,tokens))))
    locked = {"rules":RULES,"fitting_identities":ids["fit"],"development_pixels_read":False,
              "sources":{str(path):med.wire.sha(path) for path in source_paths},"raw":base,"med35":candidate,
              "folds":folds,"folds_pass":all(p["pass_10_percent"] for p in folds),
              "full_fit_pass":candidate["conv_flop"]<=.9*base["conv_flop"],
              "side":side_stats,"probe":probe,"sample_fit_lengths":lengths[list(FIT_LENGTH_RANKS)].tolist()}
    med.save_json(out/"fit-lock.json",locked)
    files = out/"objects"
    files.mkdir()
    records = [prefix.write_candidate(files/f"fit-{i:02d}-frame-candidate",image,"frame",table,model,side,RULES)
               for i,image in enumerate(images)]
    assert [row["token_count"] for row in records]==candidate["image_lengths"]
    med.save_json(out/"fit-files.json",{"frames":records,"totals":med.file_totals(records),
                   "fit_lock_sha256":med.wire.sha(out/"fit-lock.json"),"development_pixels_read":False})


def validate_lock(out):
    filename = out/"fit-lock.json"
    lock = med.baseline.read(filename)
    assert not lock["development_pixels_read"] and lock["rules"]==RULES
    assert all(med.wire.sha(Path(f))==h for f,h in lock["sources"].items())
    fitted = med.baseline.read(out/"fit-files.json")
    assert fitted["fit_lock_sha256"]==med.wire.sha(filename) and not fitted["development_pixels_read"]
    return lock,fitted


def check_archived(label, image, rows):
    for arm, entry in rows.items():
        side = (prefix.PARENT/f"{arm}.side").read_bytes()
        for name,record in entry["files"].items():
            path = prefix.PARENT/"objects"/f"{label}-{arm}.{name}"
            assert path.stat().st_size==record["bytes"] and med.wire.sha(path)==record["sha256"]
            with path.open("rb") as handle:
                rgb,lengths = med.read_frame(handle,side if name=="shared" else None,check_finish=name=="shared")
            np.testing.assert_array_equal(rgb,image)
            assert lengths==[r["tokens"] for r in entry["records"]]
    return rows


def development(out):
    lock,fitting = validate_lock(out)
    if not lock["folds_pass"] or not lock["full_fit_pass"]:
        med.save_json(out/"development-stop.json", {"reason":"fit_reserve","development_pixels_read":False,
                      "fit_lock_sha256":med.wire.sha(out/"fit-lock.json")})
        print("Fitting reserve gate failed. Development unopened.",flush=True)
        return
    med.save_json(out/"development-entry.json",{"rules":RULES,"fit_lock_sha256":med.wire.sha(out/"fit-lock.json")})
    _,raw,ids = prefix.fit_roles(diagnostic=True)
    assert ids["fit"]==lock["fitting_identities"]
    parent = med.baseline.read(prefix.PARENT/"report.json")
    assert not parent["formal_data_read"]
    original = med.baseline.read(prefix.PARENT/"locked-inputs.json")
    assert original["dev"]==ids["seen_diagnostic"]
    table = med.baseline.table(out/"chosen-bpe.json")
    side = (out/"chosen.side").read_bytes()
    model,_ = prefix.open_side(side,RULES)
    images = pictures(raw)
    values = residual_rows(images)
    tokens = med.normal_ids(values,table)
    restore_all(table,tokens,values,images)
    records = {a:[] for a in ("candidate",*CONTROLS)}
    for i,image in enumerate(images):
        label = f"dev-{i:02d}-frame"
        records["candidate"].append(prefix.write_candidate(out/"objects"/f"{label}-candidate",
                                                            image,"frame",table,model,side,RULES))
        old = {a:parent["outputs"][a]["dev"][i] for a in CONTROLS}
        for a,item in check_archived(label,image,old).items():
            records[a].append(item)
    candidate = prefix.accounting(tokens,prefix.DEV_PAIRS,CLASSES)
    raw_cost = prefix.accounting(raw,prefix.DEV_PAIRS,256)
    assert candidate["image_lengths"]==[r["token_count"] for r in records["candidate"]]
    by_batch = np.asarray([
        1-(2*max(len(tokens[i]),len(tokens[j]))*sum(candidate["flop_per_paid_position"].values()))
          /(2*WIDTH*sum(raw_cost["flop_per_paid_position"].values())) for i,j in prefix.DEV_PAIRS
    ])
    draws = np.random.default_rng(SEED+350).choice(by_batch,size=(999,len(by_batch)),replace=True).mean(axis=1)
    interval = np.quantile(draws,[.025,.975]).tolist()
    saving = 1-candidate["conv_flop"]/raw_cost["conv_flop"]
    assert np.isclose(saving,by_batch.mean())
    mos_source = med.MOSAIC/"objects/input-256.npy"
    desc = med.baseline.read(med.MOSAIC/"report.json")
    assert not desc["formal_data_read"] and med.wire.sha(mos_source)==desc["original_object_sha256"]
    canvas = np.load(mos_source,allow_pickle=False)
    assert med.hash_array(canvas)==desc["sizes"]["256"]["original_sha256"]
    mosaic = {}
    for mode in med.MODES:
        label = f"mosaic-256-{mode}"
        record = prefix.write_candidate(out/"objects"/f"{label}-candidate",canvas,mode,table,model,side,RULES)
        controls = {a:parent["outputs"][a]["mosaic"]["256"][mode] for a in CONTROLS}
        all_rows = {"candidate":record, **check_archived(label,canvas,controls)}
        mosaic[mode] = {"rows":all_rows,"totals":{a:med.file_totals([v]) for a,v in all_rows.items()}}
    checks = prefix.negative_fixtures(out,side,RULES)
    med.save_json(out/"development.json",{"fit_lock_sha256":med.wire.sha(out/"fit-lock.json"),
                  "rules":RULES,"development_identities":ids["seen_diagnostic"],"raw":raw_cost,
                  "med35":candidate,"saving":saving,"per_b2_saving":by_batch.tolist(),"conditional_95":interval,
                  "compute_pass":saving>=.05 and interval[0]>0,
                  "fit_files":{"candidate":fitting["totals"],**{a:parent["fit_files"][a] for a in CONTROLS}},
                  "dev_files":{a:med.file_totals(rows) for a,rows in records.items()},
                  "records":records,"mosaics":mosaic,"rejected":checks,"formal_data_read":False})
    print(f"Development saving {saving:.6%}, interval {interval}",flush=True)


if __name__=="__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--out",type=Path,required=True)
    cli.add_argument("--phase",choices=("fit","development"),required=True)
    args = cli.parse_args()
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    torch.set_num_threads(1)
    (fitting if args.phase=="fit" else development)(args.out)
