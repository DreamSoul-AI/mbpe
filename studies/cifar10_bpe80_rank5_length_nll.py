"""Separate length mass from within-length content NLL for the BPE-80 CPU pilot."""

import argparse
from copy import deepcopy
from pathlib import Path
from time import perf_counter

import numpy as np
import psutil
import torch

import cifar10_bpe80_lowrank_head as prior
import cifar10_bpe80_rank5_joint as joint
from cifar10_fm_cost_ledger import read, sha
from cifar10_fm_length_template import PLAN, save


ORIGINAL = Path("tmp/2026-12-07-cifar-bpe-rank5-joint/run")
SECTION = "### 秩 5 多字节损失的词长与内容归因"
MODES = ("native","fit_prior_removed","legal")
STRATA = ("all","one","multi","two","three_or_more","multi_fit_at_most_10","multi_fit_11_to_100","multi_fit_over_100")
WEIGHTS = ("token","span","saved")
LABELS = ("dense","rank5-bridge","rank5")
TERMS = ("length","content","total")
SEED2 = 291204


def decompose(logits,targets,widths):
    full = logits.logsumexp(1)
    target = logits.gather(1,targets[:,None])[:,0]
    spans = widths[targets]
    within = torch.empty_like(full)
    for span in spans.unique():
        rows = spans==span
        within[rows] = logits[rows][:,widths==span].logsumexp(1)
    by_length,by_content = full-within,within-target
    total = full-target
    torch.testing.assert_close(by_length+by_content,total,atol=1e-11,rtol=1e-11)
    assert torch.isfinite(total).all() and min(by_length.min(),by_content.min())>=-1e-11
    return torch.stack((by_length,by_content,total),dim=1).numpy()


def controls():
    w,y = torch.tensor([1,2,2,1]),torch.tensor([1])
    z = torch.tensor([[0.,1.5,-.5,-1.]],dtype=torch.float64)
    center = decompose(z,y,w)[0]
    shift = decompose(z+torch.tensor([[0.,1.,1.,0.]],dtype=z.dtype),y,w)[0]-center
    swap = decompose(z[:,[0,2,1,3]],y,w)[0]-center
    assert shift[0]<0 and abs(shift[1])<1e-14 and abs(swap[0])<1e-14 and swap[1]>0
    return {"shift_the_true_length_group":shift.tolist(),"swap_contents_inside_the_same_length":swap.tolist()}


def masks_and_weights(row,widths,freq):
    lengths, f = widths[row],freq[row]
    mult = lengths>1
    masks = np.stack((np.ones(len(row),dtype=bool),~mult,mult,lengths==2,lengths>=3,
                      mult&(f<=10),mult&(f>10)&(f<=100),mult&(f>100)),axis=1)
    return masks,np.column_stack((np.ones(len(row),dtype=np.int64),lengths,lengths-1))


@torch.inference_mode()
def score(models,rows,widths,freq,out):
    lens = torch.from_numpy(widths)
    log_prior = torch.from_numpy(np.log((freq+.5)/(freq.sum()+.5*len(freq))))
    reach = joint.flow.pilot.reachability(widths,max(map(len,rows)))
    matrices = [masks_and_weights(r,widths,freq) for r in rows]
    den = np.stack([m.T@w for m,w in matrices])
    sums = np.empty((3,3,len(rows),3,len(STRATA),3,3))
    baseline = []
    for row,(mask,weights) in zip(rows,matrices,strict=True):
        y = torch.from_numpy(row.astype(np.int64))
        loss = decompose(log_prior.expand(len(row),-1),y,lens)
        baseline.append(np.einsum("ig,iw,ic->gwc",mask,weights,loss,optimize=True))
    for phase in range(3):
        for batch,x,time,target,active in prior.noisy_pairs(rows,1,phase):
            local = [2*batch,2*batch+1]
            groups = [prior.legal_support(rows[i],widths,reach) for i in local]
            for j,model in enumerate(models):
                score = model(x,time,active)
                for k,i in enumerate(local):
                    n = len(rows[i])
                    logits = score[k,:,:n].T.double()
                    y = target[k,:n]
                    mask,weights = matrices[i]
                    for p,z in enumerate((logits,logits-log_prior,logits.masked_fill(~groups[k],-torch.inf))):
                        loss = decompose(z,y,lens)
                        sums[p,phase,i,j] = np.einsum("ig,iw,ic->gwc",mask,weights,loss,optimize=True)
    totals = np.stack(baseline)
    np.savez_compressed(out/"per-image.npz",sums=sums,denominators=den,prior_sums=totals)
    return sums,den,totals


def bootstrap_summary(sums,den):
    n = len(den)
    picks = np.random.default_rng(prior.BOOT_SEED).integers(n,size=(prior.NBOOT,n))
    weights = np.stack([np.bincount(row,minlength=n) for row in picks])
    report = {}
    for name,i in (("equal_flop",2),("equal_updates",1)):
        diffs = sums[:,:,:,i]-sums[:,:,:,0]
        modes = {}
        for m, mode in enumerate(MODES):
            output = []
            for phase in range(3):
                row = {}
                for g,group in enumerate(STRATA):
                    values = {}
                    for w,label in enumerate(WEIGHTS):
                        counts = den[:,g,w]
                        if not counts.sum():
                            values[label] = None
                            continue
                        d = diffs[m,phase,:,g,w]
                        z = weights@counts
                        take = z>0
                        draws = (weights[take]@d)/z[take,None]
                        values[label] = {"delta":(d.sum(0)/counts.sum()).tolist(),
                            "paired95":np.quantile(draws,[.025,.975],axis=0).T.tolist(),
                            "length_minus_content95":np.quantile(draws[:,0]-draws[:,1],[.025,.975]).tolist(),
                            "empty_resamples":int((~take).sum())}
                    row[group] = values
                output.append(row)
            modes[mode] = output
        report[name] = modes
    return report


def frozen_models(seed,fit,out):
    a,b = joint.initialize(seed)
    if seed == joint.flow.SEED:
        existing = read(ORIGINAL/"protocol.json")
        audit = read(ORIGINAL.parent/"audit/final-readback.json")
        path = ORIGINAL/"states.pt"
        assert sha(path)==existing["model_sha256"]==audit["sources"]["states.pt"] and not existing["formal_data_read"]
        states = torch.load(path,map_location="cpu",weights_only=True)
        info = read(ORIGINAL/"training.json")
        assert sha(ORIGINAL/"training.json")==audit["sources"]["training.json"]
        assert all(torch.equal(v,states["init-dense"][k]) for k,v in a.state_dict().items())
    else:
        cpu,shadow = deepcopy(a),deepcopy(b)
        d,_ = joint.train(cpu,fit,61,"dense",bridge=-1)
        r,bridge = joint.train(shadow,fit,221,"rank5",bridge=61)
        assert all(all(x[k]==y[k] for k in ("pair","active","time","noise")) for x,y in zip(d["trace"],r["trace"][:61],strict=True))
        info = {"dense":d,"rank5":r,"formal_data_read":False,"only_initialization_changed":True}
        save(out/"training.json",info)
        states = {"dense":cpu.state_dict(),"rank5-bridge":bridge,"rank5":shadow.state_dict()}
        path = out/"states.pt"
        torch.save(states,path)
    middle = deepcopy(b)
    models = (a,middle,b)
    for model,label in zip(models,LABELS,strict=True):
        model.load_state_dict(states[label],strict=True)
        model.eval()
    assert [info[k]["work"] for k in ("dense","rank5")]==[68854900608,68700360960]
    return models,info,sha(path)


def payment(rows,info):
    active = sum(map(len,rows))
    paid = 2*sum(max(len(rows[i]),len(rows[i+1])) for i in range(0,len(rows),2))
    return {"dev":{"positions":active,"paid":paid,"padding":paid-active,"rgb_bytes":len(rows)*3072},
            "fit_runs":{k:{m:info[k][m] for m in ("valid_tokens","paid_positions","work")} for k in ("dense","rank5")}}


def seed_report(seed,fit,dev,words,widths,freq,out):
    out.mkdir()
    models,info,state_sha = frozen_models(seed,fit,out)
    sums,den,priors = score(models,dev,widths,freq,out)
    denominators = den.sum(0)
    if seed==joint.flow.SEED:
        with np.load(ORIGINAL/"per-image.npz",allow_pickle=False) as prior_data:
            original = prior_data["sums"][:,:,2:]
        primary = sums[0,:,:,:,0,0,2]
        constrained = sums[2,:,:,:,0,0,2]
        np.testing.assert_allclose(np.stack((primary,constrained),axis=-1)/den[:,0,0][None,:,None,None],
                                   original/den[:,0,0][None,:,None,None],atol=2e-6,rtol=0)
    report = {"seed":seed,"state_sha256":state_sha,"splits":bootstrap_summary(sums,den),"payment":payment(dev,info),
              "prior_byte_weighted":[(priors[:,g,1].sum(0)/denominators[g,1]).tolist() if denominators[g,1] else None
                                      for g in range(len(STRATA))],
              "all_denominators":dict(zip(STRATA,denominators.tolist(),strict=True))}
    save(out/"report.json",report)
    return report,info


def classify(report,mode):
    r = report["splits"]["equal_flop"][mode][2]["multi"]["span"]
    if r["paired95"][2][0]<=0:
        return "positive_penalty_unresolved"
    a,b = r["length_minus_content95"]
    if a>0:
        return "length"
    if b<0:
        return "content"
    return "dominance_unresolved"


def run(out):
    began = perf_counter()
    freeze = out/"frozen-plan.md"
    freeze.write_text(SECTION+PLAN.read_text(encoding="utf-8").split(SECTION,1)[1].split("\n### ",1)[0],encoding="utf-8")
    previous,codec,words,fit = joint.prepare()
    dev = prior.inputs("dev",previous)
    joint.roundtrip(dev,words,previous["dev_identities"])
    widths=np.asarray(list(map(len,words)))
    freq=np.bincount(np.concatenate(fit),minlength=len(words))
    np.savez_compressed(out/"fit-prior.npz",counts=freq,widths=widths)
    control = controls()
    first,first_info=seed_report(joint.flow.SEED,fit,dev,words,widths,freq,out/"seed291203")
    second,second_info=seed_report(SEED2,fit,dev,words,widths,freq,out/"seed291204")
    for key in ("dense","rank5"):
        for a,b in zip(first_info[key]["trace"],second_info[key]["trace"],strict=True):
            assert all(a[k]==b[k] for k in ("pair","active","time","noise","conv"))
    labels = {mode:[classify(r,mode) for r in (first,second)] for mode in MODES}
    length_repair = labels["native"]==["length","length"] and labels["fit_prior_removed"]==["length","length"]
    save(out/"protocol.json",{"source":sha(Path(__file__)),"joint_source":sha(Path(joint.__file__)),"frozen_plan":sha(freeze),
        "archived_joint_protocol_sha256":sha(ORIGINAL/"protocol.json"),"vocabulary_sha256":codec["fit80_sha256"],
        "fit_identities":previous["fit_identities"],"dev_identities":previous["dev_identities"],"strata":STRATA,
        "weights":WEIGHTS,"terms":TERMS,"models":LABELS,"modes":MODES,"formal_data_read":False})
    save(out/"report.json",{"primary":{str(r["seed"]):{mode:r["splits"]["equal_flop"][mode][2]["multi"]["span"] for mode in MODES}
        for r in (first,second)},"classification":labels,"length_repair_candidate":length_repair,"controls":control,
        "no_new_samples":True,"roundtrip":{"fit":80,"dev":20},"elapsed_s":perf_counter()-began,"formal_data_read":False})
    print("Length versus content",labels,"length repair",length_repair,flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",type=Path,required=True)
    args=cli.parse_args()
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    args.out.mkdir(parents=True,exist_ok=False)
    run(args.out)
