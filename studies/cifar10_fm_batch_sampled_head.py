"""Measure the minimum head work of a full-batch true-class sampled denominator."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path

import numpy as np
import psutil
import torch

import cifar10_fm_backbone_width as packed
from cifar10_fm_cost_ledger import read, sha
from cifar10_fm_length_template import save


ROOT = Path("tmp/2026-12-08-cifar-batch-sampled-head")
VOCAB = 1280
RAW_VOCAB = 256
NEGATIVES = 32
BLOCK = 256
HIDDEN = 24
WORK_PER_CLASS = 6*HIDDEN
PASS_NUMERATOR = 95
PASS_DENOMINATOR = 100
OPTIONS = ("batch_padded", "batch_active", "batch_ideal", "image_active", "block_active", "block_aligned")


def toy_counterexample():
    """Uniform one-out-of-two complement: unbiased Z, biased log and derivatives."""
    z = torch.tensor([0.,0.,np.log(4.)],dtype=torch.float64,requires_grad=True)
    truth = z.logsumexp(0)-z[0]
    truth_grad, = torch.autograd.grad(truth,z)
    product = []
    for negative in (1,2):
        corrected = torch.stack((z[0],z[negative]+np.log(2.)))
        log_denominator = corrected.logsumexp(0)
        grad, = torch.autograd.grad(log_denominator-z[0],z)
        product.append((float(log_denominator.exp().detach()),float(log_denominator.detach()),grad.numpy()))
    whole = z.exp().sum().detach()
    assert abs(np.mean([r[0] for r in product])-float(whole)) < 1e-12
    mean_grad = np.mean([r[2] for r in product],axis=0)
    log_bias = np.mean([r[1] for r in product])-float(whole.log())
    assert log_bias < 0 and not np.allclose(truth_grad.numpy(),mean_grad)
    all_corrected = z + np.log(2./2.)
    torch.testing.assert_close(torch.autograd.grad(all_corrected.logsumexp(0)-z[0],z)[0],truth_grad)
    return {"denominators":[r[0] for r in product],"true_denominator":float(whole),
            "mean_log_bias":float(log_bias),"dense_gradient":truth_grad.tolist(),
            "expected_sampled_gradient":mean_grad.tolist(),"target_gradient_bias":float(mean_grad[0]-truth_grad[0]),
            "full_complement_exact":True}


def group_account(groups, trunk, quota):
    """groups: (paid head rows, active loss rows, number of mandatory label classes)."""
    projected_columns = selected_rows = complement_scanned = negatives = 0
    active_normalization = paid_normalization = 0
    for paid,active,positive in groups:
        remaining = VOCAB-positive
        sampled = min(quota,remaining)
        candidates = positive+sampled
        projected_columns += paid*candidates
        selected_rows += candidates
        complement_scanned += remaining if sampled else 0
        negatives += sampled
        active_normalization += active*candidates
        paid_normalization += paid*candidates
    return {"trunk_flop":trunk,"head_flop":WORK_PER_CLASS*projected_columns,
            "total_flop":trunk+WORK_PER_CLASS*projected_columns,"groups":len(groups),
            "candidate_rows_loaded_with_repetition":selected_rows,
            "head_weight_bias_elements_gathered":selected_rows*(HIDDEN+1),
            "head_weight_bias_elements_accumulated":selected_rows*(HIDDEN+1),
            "one_dense_head_gradient_buffer_elements":VOCAB*(HIDDEN+1),
            "complement_indices_enumerated":complement_scanned,"negative_class_draws":negatives,
            "vocabulary_mask_elements":VOCAB*len(groups) if quota else 0,
            "active_target_remaps":sum(active for _,active,_ in groups),
            "active_normalization_elements":active_normalization,
            "padded_kernel_normalization_elements":paid_normalization,
            "active_rows":sum(active for _,active,_ in groups),"paid_head_rows":sum(paid for paid,_,_ in groups)}


def make_batch(rows, pair, width):
    x,y = (rows[i].astype(np.int64) for i in pair)
    maximum = max(len(x),len(y))
    target = torch.full((2,maximum),-100,dtype=torch.long)
    for slot,ids in enumerate((x,y)):
        target[slot,:len(ids)] = torch.from_numpy(ids)
    active = target != -100
    np.testing.assert_array_equal(target[active].numpy(),np.r_[x,y])
    assert not ((target[active]<0)|(target[active]>=VOCAB)).any()
    mandatory = int(torch.unique(target[active]).numel())
    paid, valid = target.numel(), int(active.sum())
    images = [(len(row),len(row),len(np.unique(row))) for row in (x,y)]
    blocks = []
    for row in (x,y):
        for pos in range(0,len(row),BLOCK):
            piece = row[pos:pos+BLOCK]
            blocks.append((len(piece),len(piece),len(np.unique(piece))))
    layouts = {
        "batch_padded": [(paid,valid,mandatory)],
        "batch_active": [(valid,valid,mandatory)],
        "batch_ideal": [(valid,valid,mandatory)],
        "image_active": images,
        "block_active": blocks,
        "block_aligned": [(BLOCK,active,positive) for _,active,positive in blocks],
    }
    raw = 2*3072*(width+WORK_PER_CLASS*RAW_VOCAB)
    target_limit = raw*PASS_NUMERATOR
    caps = {}
    for name in ("batch_padded","batch_active","batch_ideal"):
        r = layouts[name][0][0]
        trunk = width*(valid if name=="batch_ideal" else paid)
        caps[name] = {"parity":(raw-trunk)//(WORK_PER_CLASS*r),
                      "at_least_5pct":(target_limit-trunk*PASS_DENOMINATOR)//(WORK_PER_CLASS*r*PASS_DENOMINATOR)}
    accounts={}
    for option,groups in layouts.items():
        trunk = width*(valid if option=="batch_ideal" else paid)
        accounts[option] = {str(quota):group_account(groups,trunk,quota) for quota in (0,NEGATIVES)}
    return {"pair":pair.tolist(),"paid":paid,"active":valid,"padding":paid-valid,"mandatory":mandatory,
            "raw_flop":raw,"candidate_caps":caps,"accounts":accounts,"group_shapes":layouts,
            "target_sha256":sha256(target.numpy().tobytes()).hexdigest()}


def describe(x):
    a = np.array(x)
    return {"min":int(a.min()),"p05":float(np.quantile(a,.05)),"median":float(np.median(a)),
            "p95":float(np.quantile(a,.95)),"max":int(a.max()),"mean":float(a.mean())}


def summarize(rows):
    raw = sum(r["raw_flop"] for r in rows)
    paid = sum(r["paid"] for r in rows)
    valid = sum(r["active"] for r in rows)
    variants = {}
    for policy in OPTIONS:
        by_quota = {}
        for quota in (0,NEGATIVES):
            record = [r["accounts"][policy][str(quota)] for r in rows]
            totals = {k:sum(row[k] for row in record) for k in record[0]}
            totals["relative_to_raw"] = totals["total_flop"]/raw
            totals["within_5pct_batches"] = sum(work["total_flop"]*PASS_DENOMINATOR <= row["raw_flop"]*PASS_NUMERATOR
                                               for work,row in zip(record,rows,strict=True))
            by_quota[str(quota)] = totals
        variants[policy] = by_quota
    caps = {}
    for policy in ("batch_padded","batch_active","batch_ideal"):
        by_row = [r["candidate_caps"][policy]["at_least_5pct"] for r in rows]
        parity = [r["candidate_caps"][policy]["parity"] for r in rows]
        margins = [k-r["mandatory"] for k,r in zip(by_row,rows,strict=True)]
        no_negative_work=variants[policy]["0"]["total_flop"]
        per_negative=WORK_PER_CLASS*variants[policy]["0"]["paid_head_rows"]
        aggregate_margin = (raw*PASS_NUMERATOR - no_negative_work*PASS_DENOMINATOR)//(per_negative*PASS_DENOMINATOR)
        caps[policy] = {"possible_at_5pct":describe(by_row),"possible_at_parity":describe(parity),
                        "negative_quota_margins":describe(margins),"sum_budget_fixed_extra_classes":aggregate_margin,
                        "positive_union_shortfall_batches":sum(k<0 for k in margins)}
    return {"updates":len(rows),"raw_flop":raw,"active":valid,"paid":paid,"padding":paid-valid,
            "mandatory":describe([r["mandatory"] for r in rows]),"candidate_caps":caps,"variants":variants}


def run(out):
    out.mkdir(parents=True,exist_ok=False)
    panel,words,streams,schedule = packed.packed_streams()
    assert not set(panel["fit_identities"]) & set(panel["dev_identities"])
    assert len(schedule)==972
    model = packed.flow.pilot.Endpoint(VOCAB)
    assert tuple(model.head.weight.shape)==(VOCAB,HIDDEN,1)
    terms = packed.flow.cost(model,1)
    trunk = terms["input"]+terms["body"]
    dense = sum(terms.values())
    history = read(packed.prior.PREVIOUS/"report.json")["summaries"]
    rows = {role:[make_batch(streams[role,"bpe"],pair,trunk) for pair in pairs]
            for role,pairs in (("fit",schedule),("dev",np.arange(20).reshape(10,2)))}
    grouped = {"fit38":rows["fit"][:243],"fit40":rows["fit"],"dev":rows["dev"]}
    summary = {}
    for k,v in grouped.items():
        tally = summarize(v)
        old = history[k]["arms"]
        assert tally["raw_flop"]==old["raw"]["current"]["work"]
        assert tally["paid"]*dense==old["bpe"]["current"]["work"]
        assert tally["active"]*dense==old["bpe"]["ideal"]["work"]
        summary[k] = tally
    # Stage one may reject the proposal without comparing any real model logits.
    # If the optimistic lower bound passed, the normal guarded next phase would need the same input contract.
    lower_bound=all(summary[k]["variants"]["batch_ideal"]["0"]["relative_to_raw"] > .95 for k in ("fit38","fit40"))
    go = (not lower_bound and all(summary[k]["variants"]["batch_active"][str(NEGATIVES)]["relative_to_raw"]<=.95
                                  for k in ("fit38","fit40","dev")))
    code_inputs=(Path(__file__),ROOT/"protocol.md",packed.LEDGER,packed.prior.PREVIOUS/"report.json",
                 packed.prior.CODEC/"fit80-bpe.json")
    save(out/"ledger.json",rows)
    save(out/"report.json",{"roundtrip":dict(fit=80,dev=20),"formal_reference_read":False,
             "vocabulary":len(words),"negatives":NEGATIVES,"block":BLOCK,"trunk_per_paid":trunk,
             "head_per_paid_class":WORK_PER_CLASS,"panels":summary,"abstract_estimator_test":toy_counterexample(),
             "optimistic_lower_bound_failed":lower_bound,"gradient_stage_eligible":go,
             "binding":{str(p):sha(p) for p in code_inputs}})
    for k,r in summary.items():
        ratios={a:[round(v[q]["relative_to_raw"],6) for q in ("0",str(NEGATIVES))] for a,v in r["variants"].items()}
        print(k,r["mandatory"],r["candidate_caps"]["batch_ideal"],ratios,flush=True)
    print("Strong lower bound failed:",lower_bound,"real gradient eligible:",go,flush=True)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    a = p.parse_args()
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    torch.set_num_threads(1)
    run(a.out)
