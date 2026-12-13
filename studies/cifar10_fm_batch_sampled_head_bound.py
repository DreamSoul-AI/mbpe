"""Distinguish tiling the same denominator from paying for a different denominator."""
from argparse import ArgumentParser
from pathlib import Path

from cifar10_fm_batch_sampled_head import NEGATIVES, ROOT, VOCAB, group_account
from cifar10_fm_cost_ledger import read, sha
from cifar10_fm_length_template import save


def measure(rows):
    raw = sum(r["raw_flop"] for r in rows)
    groups = [(r,b,a,p) for r in rows for b,a,p in r["group_shapes"]["block_aligned"]]
    all_global = sum(a*r["mandatory"] for r,_,a,_ in groups)
    within = sum(a*p for _,_,a,p in groups)
    total_weighted_expected_recovered = sum(a*(r["mandatory"]-p)*min(NEGATIVES,VOCAB-p)/(VOCAB-p)
                                            for r,_,a,p in groups)
    assert all(r["mandatory"] >= p and VOCAB > p for r,_,_,p in groups)
    active = sum(a for _,_,a,_ in groups)
    costs = {}
    for mode in ("active","aligned"):
        by_quota = {}
        for quota in (0,NEGATIVES):
            totals = 0
            for row in rows:
                fixed = row["mandatory"]
                tiled = [(a if mode=="active" else paid,a,fixed)
                         for paid,a,_ in row["group_shapes"]["block_aligned"]]
                account = group_account(tiled,row["accounts"]["block_aligned"]["0"]["trunk_flop"],quota)
                totals += account["total_flop"]
            if mode=="active":
                assert totals == sum(r["accounts"]["batch_active"][str(quota)]["total_flop"] for r in rows)
            by_quota[str(quota)]={"total_flop":totals,"relative_to_raw":totals/raw}
        costs[mode]=by_quota
    return {"rows":len(rows),"groups":len(groups),"active":active,"global_mandatory_class_uses":all_global,
            "kept_as_exact_in_local":within,"expected_recovered_from_sampling":total_weighted_expected_recovered,
            "fraction_global_mandatory_exact":within/all_global,
            "fraction_global_mandatory_present_in_expectation":(within+total_weighted_expected_recovered)/all_global,
            "same_global_candidates_tiled":costs}


def run(out):
    report = read(out/"report.json")
    assert report["optimistic_lower_bound_failed"] and not report["gradient_stage_eligible"]
    assert all(sha(Path(p))==h for p,h in report["binding"].items())
    ledger = read(out/"ledger.json")
    summary = {name:measure(rows) for name,rows in (
        ("fit38",ledger["fit"][:243]),("fit40",ledger["fit"]),("dev",ledger["dev"]))}
    save(out/"coverage-bound.json",{"summary":summary,"source_sha256":sha(Path(__file__)),
         "protocol_sha256":sha(ROOT/"coverage-bound-protocol.md"),"ledger_sha256":sha(out/"ledger.json"),
         "formal_reference_read":False})
    for panel,row in summary.items():
        print(panel,row,flush=True)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    args = p.parse_args()
    run(args.out)
