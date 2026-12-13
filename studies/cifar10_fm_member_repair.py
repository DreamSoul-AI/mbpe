"""Update only within-width word heads on the frozen 291204 BPE rollout."""

from argparse import ArgumentParser
from copy import deepcopy
from itertools import islice
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import psutil
import torch
from PIL import Image
from torch.nn import functional as F

import cifar10_fm_width_factor as factor
import cifar10_fm_width_distill_seed2 as replica


ROOT = Path("tmp/2026-12-11-cifar-member-repair")
PRIOR = replica.ROOT / "run-r01"
TRACK = factor.ROOT / "run-r01"
TERMINAL = factor.ROOT / "terminal-r01"
OLD, W, PAIR = replica.old, replica.W, replica.PAIR
SEED, N, UPDATES, SALT = 291204, 36, 60, 0xC2D00D42
ARMS = ("dense", "original", "hard", "distill")
STUDENTS = ("hard", "distill")
FILES = {"hard":"hard.pt", "distill":"repair.pt"}


def immutable(model):
    return {n:W.digest_tensor(p) for n,p in model.state_dict().items() if not n.startswith("head.members.")}


def members(model):
    return {n:p for n,p in model.head.named_parameters() if n.startswith("members.")}


def parent_models():
    prior, bases, words, codec = replica.model_bundle(PRIOR)
    return prior, {"dense":bases["dense"], "original":bases["distill"]}, words, codec


def freeze(out):
    W.memory()
    prior,bases,words,_ = parent_models()
    track = factor.manifest(TRACK)
    term = PAIR.read(TERMINAL / "generation.json")
    assert prior["identities"] == track["identities"][str(SEED)] and len(prior["identities"]) == N
    assert prior["fit"] == track["fit"] and prior["dev"] == track["dev"]
    assert not prior["formal_reference_or_sealed_read"] and not track["formal_or_sealed_read"] and len(words) == 1280
    assert W.trunk_hash(bases["dense"]) == W.trunk_hash(bases["original"])
    for anchor in ("DD","SS"):
        assert len(term["rows"][anchor]) == 12 and all("failure" not in r["result"] for r in term["rows"][anchor])
    stage_a = torch.load(PRIOR/"stage-a/width.pt", map_location="cpu", weights_only=True)
    assert all(torch.equal(stage_a["model"][f"head.{n}"], p) for n,p in members(bases["original"]).items())
    source = (Path(__file__),Path(factor.__file__), Path(W.__file__), Path(OLD.__file__),
              ROOT/"protocol.md", PAIR.WORDS, PRIOR/"frozen.json", PRIOR/"stage-a/width.pt",
              PRIOR/"stage-a/dense.pt", PRIOR/"stage-b/distill.pt", PRIOR/"stage-b/fit-teacher-cache.npz",
              PRIOR/"stage-b/teacher-cache.json", PRIOR/"stage-b/development-nll.json",
              PRIOR/"generation.json", TRACK/"frozen.json", TRACK/"generation.json",
              TERMINAL/"generation.json", TERMINAL/"report.json", PAIR.LOW/"inputs.npz", PAIR.LOW/"protocol.json")
    out.mkdir(exist_ok=False)
    PAIR.save(out/"frozen.json", {"assets":{str(p):PAIR.sha(p) for p in source}, "at":factor.now(),
              "seed":SEED, "updates":UPDATES, "first_training_index":prior["ancestor"]["updates"]+W.UPDATES,
              "teacher_width_salt":SALT, "temperature":1.0, "mixture":[.5,.25,.25], "identities":prior["identities"],
              "fit":prior["fit"], "dev":prior["dev"], "labels":prior["label_order"],
              "feature_assets":prior["feature_assets"], "frozen_nonmember":immutable(bases["original"]),
              "initial_member_hash":{k:W.digest_tensor(p) for k,p in members(bases["original"]).items()},
              "formal_or_sealed_read":False})


def locked(out):
    lock = PAIR.read(out/"frozen.json")
    assert lock["seed"] == SEED and lock["updates"] == UPDATES and not lock["formal_or_sealed_read"]
    assert all(PAIR.sha(Path(p)) == sha for p,sha in lock["assets"].items())
    return lock


def member_optimizer(model, prior):
    lookup = dict(zip([n for n,_ in model.head.named_parameters()],
                      prior["param_groups"][0]["params"],strict=True))
    selected = members(model)
    options = deepcopy(prior["param_groups"][0])
    options["params"] = list(range(len(selected)))
    slots = {j:deepcopy(prior["state"][lookup[name]]) for j,name in enumerate(selected)}
    assert all(0 < int(s["step"]) <= 60 for s in slots.values())
    for name,param in model.named_parameters():
        param.requires_grad_(name.startswith("head.members."))
    opt = torch.optim.AdamW(selected.values(),lr=W.LEARNING_RATE,weight_decay=W.DECAY)
    opt.load_state_dict({"state":slots,"param_groups":[options]})
    return opt


def row_routes(group, truth, draw, *, repair):
    found = np.flatnonzero((truth == group) | (draw == group)) if repair else np.flatnonzero(truth == group)
    true = np.flatnonzero(truth[found] == group)
    sampled = np.flatnonzero(draw[found] == group) if repair else np.empty(0,dtype=np.int64)
    return found,true,sampled


def update(head,opt,h,truth,draw,local_labels,dense_hits,repair):
    started = perf_counter()
    pieces,paid = [],[]
    ce_total, kl_truth, kl_draw = 0.,0.,0.
    group_s, objective_s = 0.,0.
    opt.zero_grad(set_to_none=True)
    for j, ids in enumerate(head.layout.groups):
        if len(ids) == 1:
            continue
        tick = perf_counter()
        ix,take,sampled = row_routes(j,truth,draw,repair=repair)
        if not len(ix):
            group_s += perf_counter()-tick
            continue
        vals = head.members[str(j)](h[ix])
        student = vals.double().log_softmax(1)
        group_s += perf_counter()-tick
        tick = perf_counter()
        label = local_labels[ix[take]]
        ce = -student[take,label].sum()
        ce_total += float(ce.detach())
        if repair:
            teacher = dense_hits[j]
            assert teacher.shape == student.shape
            first = F.kl_div(student[take],teacher[take],log_target=True,reduction="sum")
            second = F.kl_div(student[sampled],teacher[sampled],log_target=True,reduction="sum")
            pieces.append(.50*ce+.25*first+.25*second)
            kl_truth += float(first.detach())
            kl_draw += float(second.detach())
        else:
            pieces.append(ce)
        paid.append([j,len(ix),len(ids),len(take),len(sampled)])
        objective_s += perf_counter()-tick
    loss = torch.stack(pieces).sum()/len(h)
    tick = perf_counter()
    assert torch.isfinite(loss)
    loss.backward()
    gradients = [p.grad for group in opt.param_groups for p in group["params"] if p.grad is not None]
    assert len(gradients) == 2*len(paid) and all(torch.isfinite(g).all() for g in gradients)
    backward_s = perf_counter()-tick
    tick = perf_counter()
    opt.step()
    opt_s = perf_counter()-tick
    elements = sum(rows*count for _,rows,count,_,_ in paid)
    return {"loss":float(loss.detach()),"ce_sum":ce_total,"kl_true_sum":kl_truth,"kl_draw_sum":kl_draw,
            "valid_rows":len(h),"routes":paid,"output_elements":elements,
            "projection_and_weight_gradient_flop":4*W.FM.WIDTH*elements,
            "gather_projection_normalize_s":group_s,"objective_s":objective_s,"backward_s":backward_s,
            "adamw_s":opt_s,"wall_s":perf_counter()-started}


def train(out):
    W.memory()
    lock = locked(out)
    _,model,_,_ = parent_models()
    _,_,streams,_,authority = PAIR.tables()
    assert authority["fit"] == lock["fit"] and authority["reference"] == lock["dev"]
    original = model["original"]
    layout = original.head.layout
    old = torch.load(PRIOR/"stage-a/width.pt",map_location="cpu",weights_only=True)["optimizer"]
    learners = {a:deepcopy(original) for a in STUDENTS}
    opt = {a:member_optimizer(branch,old) for a,branch in learners.items()}
    initial_steps = {n:int(opt["hard"].state[p]["step"]) for n,p in members(learners["hard"]).items()}
    assert initial_steps == {n:int(opt["distill"].state[p]["step"]) for n,p in members(learners["distill"]).items()}
    with np.load(PRIOR/"stage-b/fit-teacher-cache.npz",allow_pickle=False) as z:
        cached = {name:z[name] for name in z.files}
    prior_trace = PAIR.read(PRIOR/"stage-b/teacher-cache.json")["prefix"]
    start = lock["first_training_index"]
    batches = islice(PAIR.base.batches(SEED,len(streams["fit","bpe"])),start,start+UPDATES)
    ledger = []
    for row,(i,pair) in enumerate(enumerate(batches,start)):
        if row % 10 == 0:
            W.memory()
        x,t,target,valid = W.previous.make_batch(streams["fit","bpe"],SEED,i,pair)
        first,last = cached["offsets"][row:row+2]
        previous = prior_trace[row]
        assert previous["index"] == i and list(pair) == previous["fit_pair"] and t.tolist() == previous["noise_time"]
        with torch.no_grad():
            clock = perf_counter()
            h = original.hidden(x,t,valid)
            flat,label = h.transpose(1,2)[valid],target[valid]
            trunk_s = perf_counter()-clock
            np.testing.assert_array_equal(flat.numpy(),cached["hidden"][first:last])
            np.testing.assert_array_equal(label.numpy(),cached["labels"][first:last])
            clock = perf_counter()
            logits = model["dense"].head(h).transpose(1,2)[valid].numpy()
            dense_s = perf_counter()-clock
            clock = perf_counter()
            root, _ = W.mass_by_width(logits,layout)
            np.testing.assert_allclose(root,cached["teacher_logp"][first:last],atol=2e-14,rtol=0)
            rng = np.random.default_rng(SALT+i)
            draws,_,_ = factor.inverse_cdf(root,rng.random(len(label)))
            truth = layout.by_token[label].numpy()
            true_member = layout.member[label].numpy()
            sample_s = perf_counter()-clock
            clock = perf_counter()
            targets = {}
            for j,ids in enumerate(layout.groups):
                if len(ids)>1:
                    at,_,_ = row_routes(j,truth,draws,repair=True)
                    if len(at):
                        view = logits[np.ix_(at,ids.numpy())]
                        targets[j] = torch.from_numpy(factor.normalized(view))
            transfer_s = perf_counter()-clock
        order = STUDENTS if row%2 == 0 else STUDENTS[::-1]
        paid = {a:update(learners[a].head,opt[a],flat,truth,draws,true_member,targets,a=="distill") for a in order}
        ledger.append({"index":i,"fit_pair":list(pair),"noise_time":t.tolist(),"active":len(label),"paid_b2_slots":target.numel(),
                       "truth_sha256":factor.PANEL.digest(truth),"draw_sha256":factor.PANEL.digest(draws),
                       "truth_counts":np.bincount(truth,minlength=len(layout.groups)).tolist(),
                       "draw_counts":np.bincount(draws,minlength=len(layout.groups)).tolist(),
                       "coincident_counts":np.bincount(truth[truth==draws],minlength=len(layout.groups)).tolist(),
                       "frozen_trunk_flop":target.numel()*2*W.FM.WIDTH*3*(W.FM.EMBED+1+W.FM.WIDTH),
                       "teacher_projection_flop":target.numel()*2*W.FM.WIDTH*len(layout.by_token),
                       "teacher_conditional_columns":sum(x.numel() for x in targets.values()),
                       "frozen_trunk_s":trunk_s,"teacher_projection_s":dense_s,"teacher_group_and_draw_s":sample_s,
                       "teacher_conditional_gather_s":transfer_s,"student":paid})
    assert len(ledger) == UPDATES
    result = {}
    for a in STUDENTS:
        branch = learners[a]
        assert immutable(branch) == lock["frozen_nonmember"]
        assert all(p.grad is None for n,p in branch.named_parameters() if not n.startswith("head.members."))
        steps = {n:int(opt[a].state[p]["step"]) for n,p in members(branch).items()}
        updates = {str(j):sum(any(route[0]==j for route in r["student"][a]["routes"]) for r in ledger)
                   for j in range(len(layout.groups))}
        assert all(steps[n] == initial_steps[n]+updates[n.split(".")[1]] for n in steps)
        filename = out/FILES[a]
        torch.save({"state":branch.state_dict(),"optimizer":opt[a].state_dict(),"stage_a_start_steps":initial_steps,
                    "continued_batches":UPDATES,"parent":PAIR.sha(PRIOR/"stage-b/distill.pt")},filename)
        result[a] = {"checkpoint_sha256":PAIR.sha(filename),"optimizer_step_by_member":steps}
    PAIR.save(out/"training.json",{"started_checkpoint":PAIR.sha(PRIOR/"stage-b/distill.pt"),
              "steps":UPDATES,"seed":SEED,"only_fit_used":True,"group_sizes":list(layout.sizes),
              "stage_a_start_steps":initial_steps,"children":result,"trace":ledger})
    print("trained",len(ledger),"fit active",sum(r["active"] for r in ledger),flush=True)


def models(out):
    lock = locked(out)
    tr = PAIR.read(out/"training.json")
    _,bundle,words,codec = parent_models()
    for a in STUDENTS:
        p = out/FILES[a]
        assert PAIR.sha(p) == tr["children"][a]["checkpoint_sha256"]
        archive = torch.load(p,map_location="cpu",weights_only=True)
        assert archive["parent"] == tr["started_checkpoint"] and archive["continued_batches"] == UPDATES
        branch = deepcopy(bundle["original"])
        branch.load_state_dict(archive["state"],strict=True)
        branch.eval()
        assert immutable(branch) == lock["frozen_nonmember"]
        bundle[a] = branch
    return lock,bundle,words,codec


@torch.inference_mode()
def dev_nll(out):
    lock,model,_,_ = models(out)
    _,_,streams,_,authority = PAIR.tables()
    assert lock["dev"] == authority["reference"] and lock["fit"] == authority["fit"]
    original = model["original"]
    layout = original.head.layout
    evidence = []
    for phase,t in enumerate(W.PHASES):
        for idx,x,time,target,mask in W.noisy_pairs(streams["dev","bpe"],1,phase):
            h = original.hidden(x,time,mask)
            flat,y = h.transpose(1,2)[mask],target[mask]
            truth = layout.by_token[y].numpy()
            teacher, dense = OLD.dense_marginal(model["dense"],h,mask,layout)
            student = original.head.root(flat).double().log_softmax(1).numpy()
            ridx = np.arange(len(y))
            computed = {"dense":np.column_stack((-teacher[ridx,truth],teacher[ridx,truth]-dense[ridx,y.numpy()]))}
            for a in ARMS[1:]:
                _,c,_ = model[a].head.loss(flat,y)
                computed[a] = np.column_stack((-student[ridx,truth],c.numpy().astype(np.float64)))
            offset = 0
            for k,n in enumerate(mask.sum(1).tolist()):
                piece = slice(offset,offset+n)
                multi = layout.widths[y[piece].numpy()] > 1
                sizes = []
                for j,l in enumerate(layout.lengths):
                    chosen = truth[piece] == j
                    sizes.append({"width":int(l),"count":int(chosen.sum()),
                                  "group_conditional_sum":{a:float(v[piece][chosen,1].sum()) for a,v in computed.items()}})
                evidence.append({"phase":t,"image":idx*2+k,"active":n,"multi":int(multi.sum()),"widths":sizes,
                    "arms":{a:{"sum":v[piece].sum(0).tolist(),"sum_multi":v[piece][multi].sum(0).tolist()} for a,v in computed.items()}})
                offset += n
    PAIR.save(out/"development-nll.json",{"per_image":evidence,"columns":["length","within_length"],"role":"seen_development"})


def checked_image(path, known=None):
    with Image.open(path) as opened:
        rgb = np.asarray(opened).copy()
    assert rgb.shape == (32,32,3) and rgb.dtype == np.uint8
    if known is not None:
        np.testing.assert_array_equal(rgb,known)
    return rgb


@torch.inference_mode()
def terminal(out):
    lock,model,words,codec = models(out)
    layout = model["original"].head.layout
    groups = factor.groups_numpy(layout)
    source = PAIR.read(TRACK/"generation.json")["panels"][str(SEED)][:12]
    prior = PAIR.read(TERMINAL/"generation.json")["rows"]
    folder = out/"terminal"
    folder.mkdir()
    result = {}
    started = factor.now()
    for anchor in ("DD","SS"):
        rows = []
        for index,entry in enumerate(prior[anchor]):
            base = entry["source"]
            assert base == f"{SEED}-{anchor}-{index:02}" and source[index]["identity"] == lock["identities"][index]
            cue = TRACK/"samples"/f"{base}.npz"
            assert PAIR.sha(cue) == source[index]["arms"][anchor]["sample_sha256"]
            with np.load(cue,allow_pickle=False) as t:
                h,u,width_u = torch.from_numpy(t["terminal_hidden"]),t["member_u"][-1],t["width_u"][-1]
            old_s = TERMINAL/"samples"/f"{base}-SS.npz"
            orig_teacher = TERMINAL/"samples"/f"{base}-SD.npz"
            assert PAIR.sha(old_s) == entry["result"]["SS"]["stream_sha256"]
            assert PAIR.sha(orig_teacher) == entry["result"]["SD"]["stream_sha256"]
            with np.load(old_s,allow_pickle=False) as data, np.load(orig_teacher,allow_pickle=False) as ref:
                chosen,original = data["groups"],data["ids"]
                assert np.array_equal(chosen,ref["groups"])
                teacher_ids = ref["ids"]
            started_model = perf_counter()
            root = factor.normalized(model["original"].head.root(h).numpy())
            root_draw,log_mass,dp_bytes = factor.length_draw(root,layout.lengths,width_u)
            np.testing.assert_array_equal(root_draw,chosen)
            np.testing.assert_allclose(log_mass,entry["result"]["SS"]["log_mass"],atol=1e-9,rtol=0)
            root_s = perf_counter()-started_model
            images = {}
            for arm in ARMS:
                tick = perf_counter()
                if arm == "dense":
                    ids, paid = teacher_ids,0
                else:
                    ids,_,_,paid = factor.choose_members(model[arm].head,h,groups,chosen,u)
                if arm == "original":
                    np.testing.assert_array_equal(ids,original)
                project_s = perf_counter()-tick
                np.testing.assert_array_equal(layout.by_token[ids].numpy(),chosen)
                scan = W.FM.pixel_rows(words,ids)
                rgb = W.FM.pixels(scan)
                np.testing.assert_array_equal(W.decode_rows(codec[0],[codec[2][ids]],3072,256)[0],scan)
                png = folder/f"{anchor}-{arm}-{index:02}.png"
                stream = png.with_suffix(".npz")
                Image.fromarray(rgb).save(png)
                checked_image(png,rgb)
                np.savez_compressed(stream,ids=ids,groups=chosen,scan=scan,rgb=rgb)
                images[arm] = {"path":str(png),"sha256":PAIR.sha(png),"stream_sha256":PAIR.sha(stream),
                               "selected_output_elements":paid,"group_draw_and_projection_s":project_s}
            rows.append({"slot":index,"identity":source[index]["identity"],"chosen_sha256":factor.PANEL.digest(chosen),
                         "log_mass":log_mass,"root_dp_s":root_s,"dp_bytes":dp_bytes,"arms":images})
        result[anchor] = rows
    PAIR.save(out/"terminal.json",{"started":started,"finished":factor.now(),"anchors":result,
                                  "actual_fixed_width":True,"teacher_from_bound_archive":True})


def generate(out):
    lock,model,words,codec = models(out)
    folder = out/"samples"
    folder.mkdir()
    prior = PAIR.read(PRIOR/"generation.json")
    layout = model["original"].head.layout
    for a,k in zip(ARMS,lock["identities"],strict=False):
        W.generate(model[a],"dense" if a=="dense" else "width",layout,words,codec,k,None)
    timing_start = replica.sd_clock_snapshot()
    result = {a:[] for a in ARMS}
    for i,key in enumerate(lock["identities"]):
        if i % 6 == 0:
            W.memory()
        for a in key["order"]:
            tick = perf_counter()
            try:
                file = folder/f"{a}-{i:02}"
                row = W.generate(model[a],"dense" if a=="dense" else "width",layout,words,codec,key,file)
                if a in ("dense","original"):
                    source = prior["dense" if a=="dense" else "distill"][i]
                    assert all(row[n]==source[n] for n in ("identity","rgb_sha256","ids_sha256","refresh_sha256","initial_noise_sha256"))
                row.update(png_sha256=PAIR.sha(file.with_suffix(".png")),npz_sha256=PAIR.sha(file.with_suffix(".npz")))
            except (AssertionError,ValueError,RuntimeError) as exc:
                row = key | {"failure":f"{type(exc).__name__}: {exc}","failed_wall_s":perf_counter()-tick}
            result[a].append(row)
        for field in ("initial_noise_sha256","refresh_sha256"):
            assert len({rows[-1][field] for rows in result.values() if rows[-1]["failure"] is None}) <= 1
        print("generated",i,[result[a][-1]["failure"] for a in ARMS],flush=True)
    PAIR.save(out/"timing-window.json",replica.timing_window(timing_start,replica.sd_clock_snapshot()))
    PAIR.save(out/"generation.json",result)


def nll_summary(rows):
    outcomes = {}
    for t in W.PHASES:
        image_rows = [r for r in rows if r["phase"] == t]
        scores = {}
        for a in ARMS:
            scores[a] = {}
            for denom,numer in (("active","sum"),("multi","sum_multi")):
                count = sum(r[denom] for r in image_rows)
                parts = np.asarray([r["arms"][a][numer] for r in image_rows]).sum(0)/count
                scores[a][denom] = {"length":float(parts[0]),"content":float(parts[1]),"NLL":float(parts.sum()),"n":count}
        for a in ("original",*STUDENTS):
            for label in ("active","multi"):
                scores[a][label]["delta_vs_dense"] = scores[a][label]["NLL"] - scores["dense"][label]["NLL"]
                scores[a][label]["delta_vs_original"] = scores[a][label]["NLL"] - scores["original"][label]["NLL"]
        outcomes[str(t)] = scores
    return outcomes


def detail_scores(out,ref,labels):
    metric = PAIR.base.metric
    terminal = PAIR.read(out/"terminal.json")["anchors"]
    ref_bands = factor.bands.describe(ref.astype(np.float64)/255)
    rng = np.random.default_rng(PAIR.base.CALIBRATION)
    gw = metric.frequencies(rng,np.zeros(12,dtype=np.uint8),1999)
    rw = metric.frequencies(rng,np.asarray(labels),1999)
    result = {}
    vectors = {"ref_low":ref_bands["low"],"ref_high":ref_bands["high"],"gen_weights":gw,"ref_weights":rw}
    for anchor,rows in terminal.items():
        assert len(rows) == 12
        panel = {}
        for a in ARMS:
            images = []
            for row in rows:
                item = row["arms"][a]
                p = Path(item["path"])
                assert PAIR.sha(p) == item["sha256"]
                images.append(checked_image(p))
            panel[a] = factor.bands.describe(np.stack(images).astype(np.float64)/255)
        result[anchor] = {}
        for band in ("high","low"):
            vectors.update({f"{anchor}_{band}_{a}":panel[a][band] for a in ARMS})
            ones = np.ones((1,12)),np.ones((1,len(labels)))
            absolute = {a:float(factor.statistic(metric,panel[a][band],ref_bands[band],*ones,band)[0]) for a in ARMS}
            draws = {a:factor.statistic(metric,panel[a][band],ref_bands[band],gw,rw,band) for a in ARMS}
            pairs = (("original","dense"),("hard","dense"),("distill","dense"),("original","distill"),
                     ("original","hard"),("distill","hard"))
            result[anchor][band] = {"absolute":absolute,"paired":{
                f"{a}-{b}":PAIR.base.summarize(absolute[a]-absolute[b],draws[a]-draws[b]) for a,b in pairs}}
    np.savez_compressed(out/"terminal-features.npz",**vectors)
    return result


def score(out):
    lock = locked(out)
    tr = PAIR.read(out/"training.json")
    seen = PAIR.read(out/"development-nll.json")
    pictures = PAIR.read(out/"generation.json")
    _,_,_,ref,authority = PAIR.tables()
    assert authority["reference"] == lock["dev"] and authority["fit"] == lock["fit"]
    for a in ARMS:
        assert [v["identity"] for v in pictures[a]] == [v["identity"] for v in lock["identities"]]
    with (out/"single-scoring").open("x",encoding="utf8") as handle:
        handle.write(factor.now())
    nll = nll_summary(seen["per_image"])
    bands = detail_scores(out,ref,authority["labels"])
    with patch.object(W,"IMAGE_COUNT",N):
        quality = OLD.scores(out,ref,authority["labels"],lock,pictures)
    anchor = {a:b["high"]["paired"] for a,b in bands.items()}
    old = {a:x["original-dense"]["estimate"] for a,x in anchor.items()}
    rem = {a:x["distill-dense"]["estimate"] for a,x in anchor.items()}
    hard = {a:x["hard-dense"]["estimate"] for a,x in anchor.items()}
    recovery = {a:1-abs(rem[a])/abs(old[a]) for a in anchor}
    local = (old["DD"]>0 and old["SS"]>0 and recovery["DD"]>=.5 and recovery["SS"]>0
             and anchor["DD"]["original-distill"]["conditional_95_basic"][0]>0
             and abs(rem["DD"]) <= abs(hard["DD"]))
    timing = PAIR.read(out/"timing-window.json")
    runtimes = {}
    for a in ARMS:
        good = [v for v in pictures[a] if v["failure"] is None]
        runtimes[a] = {"attempted":N,"legal":len(good),"failed":N-len(good),
                       "free_exact_3072":sum(v["free_decoded_bytes"]==3072 for v in good)}
        for col in ("wall_s","dp_s","exact_draw_including_member_s","prepare_s","decode_s","log_mass"):
            runtimes[a]["median_"+col] = float(np.median([v[col] for v in good])) if good else None
        for col in ("convolution_and_projection_flop","dense_output_elements","member_output_elements","root_output_elements"):
            runtimes[a]["sum_"+col] = sum(v[col] for v in good)
        if all(x["failure"] is None for x in pictures["dense"]+pictures[a]):
            runtimes[a]["paired_gain_vs_dense"] = float(np.median([1-r["wall_s"]/d["wall_s"]
                                            for r,d in zip(pictures[a],pictures["dense"],strict=True)]))
    repair_contrast = quality.get("paired",{}).get("distill-dense")
    gates = {"multiword_nll":all(v["distill"]["multi"]["delta_vs_dense"]<=.15 for v in nll.values()),
             "all_word_nll":all(v["distill"]["active"]["delta_vs_dense"]<=.05 for v in nll.values()),
             "fixed_terminal_detail":local,"complete_rgb8":quality["valid"],
             "whole_image_upper_plus1":bool(repair_contrast and repair_contrast["conditional_95_basic"][1]<=1.0)}
    totals = {col:sum(row[col] for row in tr["trace"]) for col in
              ("frozen_trunk_flop","teacher_projection_flop","teacher_conditional_columns","frozen_trunk_s",
               "teacher_projection_s","teacher_group_and_draw_s","teacher_conditional_gather_s")}
    for a in STUDENTS:
        totals[a] = {col:sum(row["student"][a][col] for row in tr["trace"]) for col in
                    ("projection_and_weight_gradient_flop","output_elements","wall_s","gather_projection_normalize_s",
                    "objective_s","backward_s","adamw_s")}
    PAIR.save(out/"report.json",{"seed":SEED,"gates":gates,"decision":"nominate_confirmation" if all(gates.values()) else "stop",
              "development_nll":nll,"fixed_terminal_bands":bands,"detail_recovery":recovery,"whole_image":quality,
              "whole_image_development_margin":1.0,"runtime":runtimes,
              "controlled_timing":timing["controlled_relative_to_registered_sd_cpu_windows"],
              "training_cost":totals,"formal_or_sealed_read":False})
    print("repair",gates,"detail recovery",recovery,flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("freeze","train","nll","terminal","generate","score"))
    parser.add_argument("--out",required=True,type=Path)
    arg = parser.parse_args()
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    assert not torch.cuda.is_initialized()
    {"freeze":freeze,"train":train,"nll":dev_nll,"terminal":terminal,"generate":generate,"score":score}[arg.phase](arg.out)
