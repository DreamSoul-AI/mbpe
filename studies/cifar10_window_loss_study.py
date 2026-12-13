"""Run fixed-budget frequency versus next-original-byte NLL selection."""

import argparse
from pathlib import Path
import time

import numpy as np
from scipy.stats import spearmanr
import torch
from torch.nn.functional import nll_loss

import cifar10_window_loss_rules as rules


window, history, codecs = rules.window,rules.history,rules.codecs
read_json, save_json, event = history.read_json,history.save_json,history.event
SEEDS, BATCH = history.SEEDS,history.BATCH
CHECKS = (0,500,2000)
ARMS = ("frequency","loss")


def base_model(geometry,base,pair=None):
    return window.routing.TokenReadout("diff",rules.vocabulary(pair,base),geometry).eval()


def weights(seed):
    return torch.load(rules.PRIOR/f"diff-{seed}/checkpoint.pt",weights_only=True)


def odds(data,model):
    result = window.evaluate(data,model,("full",))
    np.testing.assert_array_equal(result["shape_full"][:,1],data["lengths"].reshape(-1,BATCH).max(1))
    if not np.isfinite(result["full"]).all():
        raise FloatingPointError("A raw-byte likelihood is nonfinite")
    return result["full"],result["shape_full"]


def checked_codec(base,pair,images,data,built,geometry,select=None):
    actual = rules.vocabulary(pair,base,strict=True)
    if select is None:
        select = np.arange(len(data["labels"]))
    for start in range(0,len(select),8192):
        take = select[start:start+8192]
        rows,cuts = data["rows"][take],data["cuts"][take]
        visible = codecs.windows(images,rows,cuts)
        tokens = codecs.encode(visible,cuts,"diff",actual,geometry)
        codecs.verify_streams(tokens,visible,cuts,"diff",actual)
        for i,stream in zip(take,tokens,strict=True):
            np.testing.assert_array_equal(stream,built["ids"][i,:built["lengths"][i]])
    return actual


def candidate_samples(data,pair):
    affected = rules.starts(data,pair).any(1)
    cut = data["cuts"]
    picked = [*np.flatnonzero(~affected)[:16]]
    for prop in range(codecs.BLOCK):
        picked.extend(np.flatnonzero(affected&(cut%codecs.BLOCK==prop))[:4])
    return np.array(picked,dtype=np.int64)


def rank(run,role):
    event("window_loss.rank_started",role=role)
    candidates = read_json(run/"candidates.json")["eligible"]
    images = rules.dev_images()
    data = rules.frozen(run,"select-prefix.npz") if role=="select" else rules.evaluation_data(run)
    rows,cuts,labels = (data[key] for key in ("rows","cuts","labels"))
    np.testing.assert_array_equal(images[rows,cuts],labels)
    _,edge = rules.edge_flags(images,rows,cuts)
    base = codecs.fixed_codec("diff")
    geometry = codecs.geometry()
    checkpoints = {seed:weights(seed) for seed in SEEDS}
    shared = base_model(geometry,base)
    baseline = {}
    for seed,params in checkpoints.items():
        shared.load_state_dict(params)
        baseline[seed],_=odds(data,shared)
    proposals = []
    saved = {key:data[key] for key in ("rows","cuts","labels")}
    saved.update({f"base-{seed}":loss for seed,loss in baseline.items()})
    for candidate in candidates:
        key,pair = candidate["key"],tuple(candidate["pair"])
        recut = rules.actual_append(data,pair)
        affected = recut["lengths"]<data["lengths"]
        sample = candidate_samples(data,pair)
        checked_codec(base,pair,images,data,recut,geometry,sample)
        model = base_model(geometry,base,pair)
        tally = codecs.position_account(recut["ids"],recut["lengths"],"diff")
        row = {**candidate,"score_physical_positions":tally["actual_padded"],
               "affected":int(affected.sum()),"affected_edge":int((affected&edge).sum()),"by_seed":{}}
        for seed,params in checkpoints.items():
            model.load_state_dict(params)
            nll,shapes = odds(recut,model)
            if int(shapes.prod(1).sum())!=tally["actual_padded"]:
                raise ValueError("The evaluated model did not use its accounted input width")
            difference = nll.astype(np.float64)-baseline[seed]
            row["by_seed"][seed] = {"delta":float(difference.mean()),"edge":float(difference[edge].mean()),
                                    "affected_diagnostic":float(difference[affected].mean()) if affected.any() else None}
            saved[f"{key}-{seed}"] = nll
        row["selection_score"] = float(np.mean([x["delta"] for x in row["by_seed"].values()]))
        proposals.append(row)
        event("window_loss.ranked_candidate",role=role,key=key,affected=row["affected"],
              score=row["selection_score"],padded=tally["actual_padded"])
    save_json(run/f"{role}-rank.json",proposals)
    np.savez_compressed(run/f"{role}-rank-scores.npz",**saved)
    if role=="select":
        if not proposals:
            raise ValueError("No legal pair has the preregistered fitting and selection support")
        frequency = proposals[0]
        loss = min(proposals,key=lambda row:(row["selection_score"],-row["raw_frequency"],row["pair"]))
        outcome = {"frequency":frequency,"loss":loss,"same_rule":frequency["pair"]==loss["pair"],
                   "selector":"two frozen checkpoints equal-weight complete selection panel original-byte mean NLL",
                   "rank_sha256":history.digest_file(run/"select-rank.json")}
        for name,row in (("frequency",frequency),("loss",loss)):
            strict = rules.vocabulary(tuple(row["pair"]),base,strict=True)
            strict.tokenizer.save(str(run/f"{name}-1025.json"))
        save_json(run/"selection.json",outcome)
    else:
        old = {row["key"]:row["selection_score"] for row in read_json(run/"select-rank.json")}
        select_rank = np.array([old[row["key"]] for row in proposals])
        eval_rank = np.array([row["selection_score"] for row in proposals])
        correlation = spearmanr(select_rank,eval_rank).statistic if len(old)>1 else float("nan")
        save_json(run/"rank-transfer.json",{"pairs":list(old),"spearman":float(correlation) if np.isfinite(correlation) else None,
                   "select_delta":select_rank.tolist(),"eval_delta":eval_rank.tolist(),
                   "same_sign":int(np.count_nonzero(np.sign(select_rank)==np.sign(eval_rank)))})
    event("window_loss.rank_complete",role=role,candidates=len(proposals))


def chosen_pair(run,arm):
    selection = read_json(run/"selection.json")
    return tuple(selection[arm]["pair"])


def checkpoint_folder(run,arm,seed):
    selection = read_json(run/"selection.json")
    unique_arm = "frequency" if selection["same_rule"] else arm
    return run/f"{unique_arm}-{seed}"


def make_matched(run,arm,seed,step,base=None,geometry=None):
    base = codecs.fixed_codec("diff") if base is None else base
    geometry = codecs.geometry() if geometry is None else geometry
    pair = chosen_pair(run,arm)
    model = base_model(geometry,base,pair)
    model.load_state_dict(torch.load(checkpoint_folder(run,arm,seed)/f"step-{step}.pt",weights_only=True))
    return model


def adapt(run,arm,seed):
    if arm=="loss" and read_json(run/"selection.json")["same_rule"]:
        event("window_loss.shared_rule",arm=arm,seed=seed)
        return
    event("window_loss.adapt_started",arm=arm,seed=seed)
    output = checkpoint_folder(run,arm,seed)
    output.mkdir()
    pair = chosen_pair(run,arm)
    initial = rules.fit_data(seed)
    train = rules.take(initial,slice(0,CHECKS[-1]*BATCH))
    actual = rules.actual_append(train,pair)
    base = codecs.fixed_codec("diff")
    geometry = codecs.geometry()
    images,_,_,_ = window.panel(f"fit-{seed}")
    strict = checked_codec(base,pair,images,train,actual,geometry)
    strict.tokenizer.save(str(output/"effective-tokenizer.json"))
    model = base_model(geometry,base,pair).train()
    model.load_state_dict(weights(seed))
    torch.save(model.state_dict(),output/"step-0.pt")
    optimizer = torch.optim.AdamW(model.parameters(),lr=.0003)
    start,positions = time.perf_counter(),0
    for step in range(1,CHECKS[-1]+1):
        ids,_,cuts,labels = window.tensor_batch(actual,(step-1)*BATCH)
        optimizer.zero_grad(set_to_none=True)
        loss = nll_loss(model(ids,cuts),labels)
        if not torch.isfinite(loss):
            raise ValueError(f"Nonfinite loss at matched adaptation update {step}")
        loss.backward()
        optimizer.step()
        positions += ids.numel()
        if step in CHECKS:
            torch.save(model.state_dict(),output/f"step-{step}.pt")
        if step%250==0:
            event("window_loss.adapt_chunk",arm=arm,seed=seed,step=step,positions=positions,seconds=time.perf_counter()-start)
            start,positions = time.perf_counter(),0
    tally = codecs.position_account(actual["ids"],actual["lengths"],"diff")
    save_json(output/"input-account.json",{**tally,"changed":rules.support(train,pair)})
    event("window_loss.adapt_complete",arm=arm,seed=seed)


def comparison(left,right,rows,flags,classes):
    if not flags.any():
        return {"targets":0,"images":0}
    return {"targets":int(flags.sum()),"images":len(np.unique(rows[flags])),
            "nll_loss_rule":float(left[flags].mean(dtype=np.float64)),
            "nll_frequency_rule":float(right[flags].mean(dtype=np.float64)),
            "delta":window.subset_delta(left,right,rows,flags,classes)}


def effect_sets(data,images,frequency,loss):
    rows,cuts = (data[key] for key in ("rows","cuts"))
    cross,edge = rules.edge_flags(images,rows,cuts)
    changed_frequency = frequency["lengths"]<data["lengths"]
    changed_loss = loss["lengths"]<data["lengths"]
    union = changed_frequency|changed_loss
    return {"all":np.ones(len(rows),dtype=bool),"cross":cross,"strong":edge,
            "changed_union":union,"changed_strong":union&edge,"unchanged":~union}


def paired_report(scores,rows,eligible,classes):
    pairs = {}
    for step in CHECKS:
        a,b = {},{}
        for seed in SEEDS:
            a[seed] = scores["loss",seed,step].astype(np.float64)
            b[seed] = scores["frequency",seed,step].astype(np.float64)
        panels = [(str(seed),a[seed],b[seed]) for seed in SEEDS]
        panels.append(("mean",np.mean(list(a.values()),axis=0),np.mean(list(b.values()),axis=0)))
        pairs[step] = {name:{key:comparison(left,right,rows,mask,classes) for key,mask in eligible.items()}
                       for name,left,right in panels}
    return pairs


def sparse(run):
    event("window_loss.sparse_started")
    images = rules.dev_images()
    data = rules.evaluation_data(run)
    base = codecs.fixed_codec("diff")
    geometry = codecs.geometry()
    built,accounts = {},{}
    rows,cuts,labels = (data[key] for key in ("rows","cuts","labels"))
    identity = read_json(history.frozen(codecs.SOURCE,"dev-identities.json"))
    classes = np.array([row["label"] for row in identity])
    chosen = read_json(run/"selection.json")
    for arm in ARMS:
        pair = chosen_pair(run,arm)
        built[arm] = rules.actual_append(data,pair)
        checked_codec(base,pair,images,data,built[arm],geometry)
        accounts[arm] = codecs.position_account(built[arm]["ids"],built[arm]["lengths"],"diff")
        accounts[arm]["support"] = rules.support(data,pair)
    scores = {}
    for arm,recut in built.items():
        for seed in SEEDS:
            for step in CHECKS:
                key = (arm,seed,step)
                if arm=="loss" and chosen["same_rule"]:
                    scores[key] = scores["frequency",seed,step]
                    continue
                model = make_matched(run,arm,seed,step,base,geometry)
                nll,shape = odds(recut,model)
                if int(shape.prod(1).sum())!=accounts[arm]["actual_padded"]:
                    raise ValueError("The sparse evaluation did not actually receive its charged width")
                scores[key] = nll
    flags = effect_sets(data,images,built["frequency"],built["loss"])
    res = paired_report(scores,rows,flags,classes)
    physical = accounts["loss"]["actual_padded"] <= accounts["frequency"]["actual_padded"]
    paired = res[CHECKS[-1]]["mean"]
    passed = (physical and paired["all"]["delta"]["one_sided_upper_95"]<0 and
              paired["strong"]["delta"]["one_sided_upper_95"]<=.01)
    save_json(run/"sparse-report.json",{"images":int(len(np.unique(rows))),"targets":len(labels),
              "accounts":accounts,"compare":res,"joint_primary_passed":passed})
    np.savez_compressed(run/"sparse-scores.npz",rows=rows,cuts=cuts,labels=labels,
                        **{f"subset-{key}":value for key,value in flags.items()},
                        **{f"{a}-{s}-{t}":nll for (a,s,t),nll in scores.items()})
    event("window_loss.sparse_complete",passed=passed,delta=paired["all"]["delta"]["mean_image_delta"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("select","rank-eval","adapt","sparse"))
    parser.add_argument("--run",type=Path,required=True)
    parser.add_argument("--arm",choices=ARMS,default="frequency")
    parser.add_argument("--seed",type=int,choices=SEEDS,default=SEEDS[0])
    args = parser.parse_args()
    history.configure_cpu()
    if args.action=="select":
        rank(args.run,"select")
    elif args.action=="rank-eval":
        rank(args.run,"eval")
    elif args.action=="adapt":
        adapt(args.run,args.arm,args.seed)
    else:
        sparse(args.run)


if __name__=="__main__":
    main()
