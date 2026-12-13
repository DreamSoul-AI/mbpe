"""Measure fixed-width BPE vocabulary coverage on the frozen CIFAR-10 RGB8 panel."""

import argparse
from hashlib import sha256
from itertools import islice
from pathlib import Path
from time import perf_counter

import numpy as np
import psutil
from tokenizers import __version__ as tokenizers_version

import cifar10_bpe_fit_exposure as codec
import cifar10_bpe40_nested as nested
from cifar10_fm_compute import CompleteBudget
from cifar10_fm_cost_ledger import FROZEN, cost, read, sha
from cifar10_fm_length_template import PLAN, save


SECTION = "### 40 到 80 图的词表学习覆盖与付费位置"
ROOT = Path("tmp")
NESTED = ROOT / "2026-12-07-cifar-bpe40-nested/run"
OLD80 = ROOT / "2026-12-02-cifar-bpe-fit80/verified"
SEED, BRIDGE, POWERS = 291203, 48, (36, 38, 40)
TABLES = ("core40", "complement40", "full80")
PANELS = (*TABLES, "development20")


def load_roles():
    original = read(NESTED / "protocol.json")
    frozen = read(FROZEN)
    fit, dev, roles = codec.generation.image_roles(load_diagnostic=True)
    codec.guard(fit, roles["fit"], frozen)
    assert not original["formal_data_read"] and original["fit80_hashes"] == roles["fit"]
    assert frozen["roles"]["seen_diagnostic"] == roles["seen_diagnostic"] == original["development_hashes"]
    assert len(set(roles["fit"] + roles["seen_diagnostic"])) == 100
    subset = np.arange(80).reshape(10, 8)[:, :4].ravel()
    assert subset.tolist() == original["fit40_indices"]
    complement = np.setdiff1d(np.arange(80), subset)
    assert original["fit40_hashes"] == [roles["fit"][i] for i in subset]
    old80 = read(OLD80 / "report.json")
    assert old80["fit_identity"] == roles["fit"] and old80["frozen_sha256"] == sha(FROZEN)
    assert original["vocabulary_sha256"] == sha(NESTED / "fit40-bpe.json")
    assert old80["fit80_sha256"] == sha(OLD80 / "fit80-bpe.json")
    for path, digest in ((NESTED / "streams.npz", original["streams_sha256"]),
                         (OLD80 / "report.json", read(OLD80.parent / "audit/independent.json")["report_sha256"])):
        assert sha(path) == digest
    with np.load(NESTED / "streams.npz", allow_pickle=False) as a:
        np.testing.assert_array_equal(fit, a["raw"])
    return np.concatenate((fit, dev)), roles["fit"] + roles["seen_diagnostic"], {
        "core40": subset, "complement40": complement, "full80": np.arange(80), "development20": np.arange(80, 100)}


def schedule(panel, indices):
    if panel != "development20":
        yield from nested.nested_schedule(indices)
    else:
        rng = np.random.default_rng(SEED)
        while True:
            yield from rng.permutation(len(indices)).reshape(-1, 2)


def row_digest(row):
    return sha256(np.asarray(row, dtype="<u2").tobytes()).hexdigest()


def spans(rows, words):
    counts = np.bincount(np.concatenate(rows), minlength=len(words))
    widths = np.array(list(map(len, words)))
    occurrences = np.bincount(widths, counts, minlength=max(widths)+1).astype(np.int64)
    active = len(np.flatnonzero(counts))
    tokens = int(counts.sum())
    removed = np.arange(len(occurrences)).clip(min=1)-1
    folded = int(removed @ occurrences)
    assert tokens + folded == 3072*len(rows)
    lengths = np.array(list(map(len, rows)))
    return {"images": len(rows), "tokens": tokens, "removed_positions": folded,
            "active_classes": active, "mean": float(lengths.mean()),
            "min_p50_p90_p95_max": np.quantile(lengths, [0,.5,.9,.95,1]).tolist(),
            "mean_span_bytes": 3072*len(rows)/tokens,
            "occurrences_by_span": {str(i): int(n) for i,n in enumerate(occurrences) if n},
            "positions_removed_by_span": {str(i): int(n) for i,n in enumerate(removed * occurrences) if n}}


def costs(kind, width):
    _, parts = cost(kind, width)
    return {name: sum(layer.values()) for name,layer in parts.items()}


def projection(panel, indices, lengths, kind, target):
    ledger = CompleteBudget(target)
    active, paid = 0, 0
    head = 0
    for pair in schedule(panel, indices):
        a, b = map(int,lengths[pair])
        ks = costs(kind,max(a,b))
        work = sum(ks.values())
        if not ledger.fits_closer(work):
            break
        ledger.commit(work)
        active += a+b
        paid += 2*max(a,b)
        head += ks["head"]
    ledger.check()
    return {"steps": ledger.steps, "generator_flop": ledger.total, "head_flop": head, "paid": paid, "active": active,
            "padding": paid-active, "mean_paid_width": paid/(2*ledger.steps),
            "budget_error_fraction": (ledger.total-target)/target}


def batch_matrix(lengths, pairs):
    a,b = lengths[pairs].T
    active, padding = a+b, np.abs(a-b)
    paid = 2*np.maximum(a,b)
    np.testing.assert_array_equal(paid,active+padding)
    return np.stack((active,padding,paid),axis=1)


def table_comparison(points, first_epoch, first, second):
    # Positive gains denote lower charged work/positions under the second table.
    delta = points[first]-points[second]
    active, padding, paid = map(int,delta.sum(axis=0))
    assert paid == active+padding
    other = first_epoch[first]-first_epoch[second]
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0,len(other),(999,len(other)))
    effect = other.mean(axis=0)
    boot = other[idx].mean(axis=1)
    basic = 2*effect - np.quantile(boot,[.975,.025],axis=0)
    return {"saved_active":active,"saved_padding":padding,"saved_paid":paid,
            "saved_paid_fraction":paid/int(points[first][:,2].sum()),
            "B2_pair_gain_min_p50_p90_max":np.quantile(delta[:,2],[0,.5,.9,1]).tolist(),
            "first_epoch_pair_mean_active_padding_paid":effect.tolist(),
            "first_epoch_pair_basic95_active_padding_paid":basic.T.tolist(),
            "first_epoch_disjoint_pairs":len(other)}


def run(out):
    start = perf_counter()
    raw, hashes, roles = load_roles()
    plan = out / "frozen-plan.md"
    plan.write_text(SECTION + PLAN.read_text(encoding="utf-8").split(SECTION,1)[1].split("\n### ",1)[0],encoding="utf-8")
    paths = {"core40":NESTED / "fit40-bpe.json", "complement40":out / "fit-complement40-bpe.json", "full80":OLD80 / "fit80-bpe.json"}
    save(out/"frozen-roles.json", {"hashes_ordered":hashes,"panels":{k:v.tolist() for k,v in roles.items()},
         "known_tables":{str(p):sha(p) for p in (paths["core40"],paths["full80"])}, "plan":sha(plan),
         "seed":SEED,"bridge_steps":BRIDGE,"powers":POWERS,"formal_data_read":False})
    runtime = codec.fit_table(raw[roles["complement40"]], paths["complement40"])
    streams, words = {"raw":list(raw)}, {"raw":[bytes([i]) for i in range(256)]}
    untouched = {"core40": (NESTED/"streams.npz","bpe_ids","bpe_lengths"),
                 "full80": (OLD80/"streams.npz","fit80_ids","fit80_lengths")}
    by_table = {}
    for name, path in paths.items():
        loaded = codec.table(path)
        assert len(loaded[1]) == 1280 and len(loaded[3]) == 1024
        words[name] = loaded[1]
        rows = codec.encode(loaded, raw)
        for image, row, digest in zip(raw,rows,hashes,strict=True):
            scan = codec.pilot.pixel_rows(words[name],row)
            np.testing.assert_array_equal(scan,image)
            assert sha256(codec.pilot.pixels(scan).tobytes()).hexdigest() == digest
        if name in untouched:
            archive, codes, lengths = untouched[name]
            with np.load(archive,allow_pickle=False) as data:
                np.testing.assert_array_equal(np.concatenate(rows[:80]),data[codes])
                np.testing.assert_array_equal(list(map(len,rows[:80])),data[lengths])
        streams[name] = rows
        by_table[name] = {"path":str(path), "sha256":sha(path),"fit_indices":roles[name].tolist(),
                          "words_hex":[w.hex() for w in words[name]],"merges":len(loaded[3]),"active_head_width":len(words[name])}
    data_path = out/"streams.npz"
    np.savez_compressed(data_path, raw=raw, **{
        f"{name}_{key}": (np.concatenate(streams[name]).astype("<u2") if key=="ids"
                         else np.array(list(map(len,streams[name])),dtype=np.int64))
        for name in TABLES for key in ("ids","lengths")})
    save(out/"protocol.json",{"source":sha(Path(__file__)),"role_source":sha(out/"frozen-roles.json"),"tables":by_table,
         "streams_sha256":sha(data_path),"new_fit_runtime":runtime,"tokenizers_version":tokenizers_version,
         "formal_data_read":False})
    out_panels = {}
    for panel, indices in roles.items():
        pairs = np.array(list(islice(schedule(panel,indices),BRIDGE)))
        metrics, matrices, first_epoch = {}, {}, {}
        for name, stream in streams.items():
            selected = [stream[i] for i in indices]
            widths = np.array(list(map(len,selected)),dtype=np.int64)
            matrix = batch_matrix(widths,pairs)
            matrices[name],first_epoch[name] = matrix,matrix[:len(indices)//2]
            kind = "raw" if name=="raw" else "bpe"
            shape = codec.count_positions(selected,pairs,kind)
            assert list(map(int,matrix.sum(axis=0))) == [shape[k] for k in ("active","padding","paid")]
            paired_lengths = np.sort(widths[pairs].ravel())
            ideal_paid = int(2*paired_lengths[1::2].sum())
            metrics[name] = {"spans":spans(selected,words[name]), "same_updates":shape,
                             "per_B2_active_padding_paid":matrix.tolist(),
                             "stops":{str(p):projection(panel,indices,widths,kind,2**p) for p in POWERS},
                             "ideal_paid_same_exposure":ideal_paid,
                             "ideal_paid_removed_padding":shape["paid"]-ideal_paid,
                             "by_image":[{"fit_to_table":bool(i in roles[name]) if name in TABLES else False,
                                          "global":int(i),"sha256":hashes[i],"token_count":len(row),"token_sha256":row_digest(row)}
                                         for i,row in zip(indices,selected,strict=True)]}
        comparisons = {f"{a}_to_{b}":table_comparison(matrices,first_epoch,a,b)
                       for a,b in (("core40","full80"),("complement40","full80"),("core40","complement40"))}
        out_panels[panel] = {"roles":indices.tolist(),"B2_global_pairs":indices[pairs].tolist(),
                             "stats":metrics,"comparisons":comparisons}
    full = out_panels["full80"]["stats"]
    steps = {k:v["stops"]["36"]["steps"] for k,v in full.items()}
    gap = steps["raw"]-steps["core40"]
    recovered = (steps["full80"]-steps["core40"])/gap
    gains = {p:out_panels[p]["comparisons"]["core40_to_full80"]["saved_paid_fraction"]
             for p in ("complement40","development20")}
    gates = {"complement_at_least_5percent":gains["complement40"]>=.05,"development_at_least_5percent":gains["development20"]>=.05,
             "update_gap_recovery_at_least_10percent":recovered>=.10}
    paid_bpe_per_slot = sum(costs("bpe",1).values())//2
    raw_per_update = sum(costs("raw",3072).values())
    save(out/"report.json",{"panels":out_panels,"steps_all80_at_primary":steps,"primary_update_gap_recovery":recovered,
         "primary_paid_reductions":gains,"coverage_gates":gates,"coverage_pass":all(gates.values()),
         "parity_bpe_max_mean_width":raw_per_update/(2*paid_bpe_per_slot),
         "parity_bpe_needed_paid_reduction":1-raw_per_update/(2*paid_bpe_per_slot*3072),
         "roundtrips_per_BPE_table":100,"training_or_scoring_run":False,"formal_data_read":False,"seconds":perf_counter()-start})
    print("Coverage gates",gates,"paid",gains,"steps",steps,flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",type=Path,required=True)
    args = cli.parse_args()
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    args.out.mkdir(exist_ok=False)
    run(args.out)
