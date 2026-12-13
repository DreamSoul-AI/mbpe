"""Separate one-byte mass from the choice of width among multibyte outputs."""
from argparse import ArgumentParser
from itertools import product
from math import exp, log
from pathlib import Path

import numpy as np
import psutil

from cifar10_fm_cost_ledger import read, sha
from cifar10_fm_endpoint24 import save_json
from cifar10_fm_rollout_state_match import interval
from cifar10_fm_rollout_state_shift import SIZE, STEPS, log_mass


def combine(gate, conditional):
    if gate.shape != conditional.shape or gate.shape[1] < 2:
        raise ValueError("Same one-byte and multibyte supports are required")
    any_multi = np.logaddexp.reduce(gate[:,1:],axis=1,keepdims=True)
    normalized = conditional[:,1:] - np.logaddexp.reduce(conditional[:,1:],axis=1,keepdims=True)
    mix = np.concatenate((gate[:,:1],any_multi+normalized),axis=1)
    np.testing.assert_allclose(np.logaddexp.reduce(mix,axis=1),0,atol=1e-12)
    return mix


def measure(training, rollout, widths, target):
    probabilities = {
        "training": training, "rollout": rollout,
        "rollout_gate": combine(rollout, training),
        "rollout_multibyte_conditional": combine(training, rollout),
    }
    work = {name:log_mass(p,widths,target) for name,p in probabilities.items()}
    if any(v is None for v in work.values()):
        return {"log_mass":work,"gate_contribution":None,"multi_contribution":None,"difference":None}
    tt,rr = -work["training"],-work["rollout"]
    rt,tr = -work["rollout_gate"],-work["rollout_multibyte_conditional"]
    one = ((rt-tt)+(rr-tr))/2
    multi = ((tr-tt)+(rr-rt))/2
    np.testing.assert_allclose(one+multi,rr-tt,rtol=0,atol=1e-11)
    return {"log_mass":work,"gate_contribution":one,"multi_contribution":multi,"difference":rr-tt}


def fixture():
    tt = np.log([[.4,.3,.3],[.5,.2,.3],[.2,.5,.3]])
    rr = np.log([[.6,.1,.3],[.2,.5,.3],[.8,.15,.05]])
    widths = np.array([1,2,4])
    match = measure(tt,rr,widths,6)
    paths = [p for p in product(range(len(widths)),repeat=len(tt)) if widths[list(p)].sum() == 6]
    for name,probs in (("training",tt),("rollout",rr),("rollout_gate",combine(rr,tt)),
                       ("rollout_multibyte_conditional",combine(tt,rr))):
        direct = log(sum(exp(probs[np.arange(len(p)),list(p)].sum()) for p in paths))
        np.testing.assert_allclose(match["log_mass"][name],direct,atol=1e-12)
    return match


def run(out):
    exact = fixture()
    plan = read(out/"manifest.json")
    assert not plan["formal_reference_read"] and all(sha(Path(p)) == h for p,h in plan["sources"].items())
    rows = read(out/"records.json")
    noised = {(x["index"],x["step"]): x for x in read(out/"training-noise.json") if x["role"]=="dev"}
    rollout = {(x["label"],x["step"]): x for x in rows["self"]}
    by_phase = {s:[] for s in STEPS}
    assert len(rows["endpoints"]) == rows["attempted"] == len(plan["old_rows"])
    for x in rows["endpoints"]:
        label = x["identity"]["identity"]
        path = Path(x["artifact"])
        assert sha(path) == x["sha256"] and not x["failure"]
        index = plan["old_rows"][label]["index"]
        with np.load(path,allow_pickle=False) as data:
            widths = data["width_lens"]
            assert widths[0] == 1
            for pos,step in enumerate(STEPS):
                paired = measure(data["training_width_logprobs"][pos],data["self_width_logprobs"][pos],widths,SIZE)
                for source, expected in (("training", noised[index,step]), ("rollout", rollout[label,step])):
                    actual = paired["log_mass"][source]
                    negative = None if actual is None else -actual
                    assert negative == expected["negative_log_legal_mass"]
                by_phase[step].append({"identity":label,**paired})
    summaries = {step:{"attempted":len(rows),
                        **{k:interval([r[k] for r in rows if r[k] is not None])
                           for k in ("difference","gate_contribution","multi_contribution")}}
                 for step,rows in by_phase.items()}
    save_json(out/"width-decomposition.json", {"exact_fixture":exact,"rows":by_phase,"summary":summaries,
                                               "formal_reference_read":False})
    print(summaries,flush=True)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    args = p.parse_args()
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    run(args.out)
