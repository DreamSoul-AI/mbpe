"""Distill exact dense length marginals into only the existing BPE width projection."""

from argparse import ArgumentParser
from copy import deepcopy
from hashlib import sha256
from itertools import islice
from pathlib import Path
from time import perf_counter

import numpy as np
import psutil
import torch
from PIL import Image
from torch.nn import functional as F

import cifar10_fm_width_head as width


ROOT = Path("tmp/2026-12-11-cifar-width-distill")
PARENT = width.ROOT/"run-r01"
PAIR = width.PAIR
ORDER = ("dense","original","hard","distill")
STUDENTS = ("hard","distill")
UPDATES = 60


def fixed_hashes(model):
    return {k:width.digest_tensor(t) for k,t in model.state_dict().items() if not k.startswith("head.root.")}


def bound_models(words):
    models,_,_ = width.initial_models(words)
    trained = PAIR.read(PARENT/"training.json")
    checkpoints = {}
    for arm,model in models.items():
        p = PARENT/f"{arm}.pt"
        assert PAIR.sha(p) == trained["checkpoints"][arm]
        checkpoints[arm] = torch.load(p,map_location="cpu",weights_only=True)
        model.load_state_dict(checkpoints[arm]["model"],strict=True)
        model.eval()
    dense, original = models["dense"], models["width"]
    assert width.trunk_hash(dense) == width.trunk_hash(original)
    source_optimizer = checkpoints["width"]["optimizer"]
    saved_group, = source_optimizer["param_groups"]
    named = list(original.head.named_parameters())
    slots = dict(zip([name for name,_ in named],saved_group["params"],strict=True))
    names = ("root.weight","root.bias")
    prior_root = {j:deepcopy(source_optimizer["state"][slots[name]]) for j,name in enumerate(names)}
    for j,name in enumerate(names):
        param = dict(named)[name]
        assert prior_root[j]["exp_avg"].shape == param.shape and int(prior_root[j]["step"]) == 60
    topology = {"param_groups":[saved_group | {"params":[0,1]}],"state":prior_root}
    return {"dense":dense,"original":original,"hard":deepcopy(original),"distill":deepcopy(original)},topology


def dense_marginal(teacher,hidden,mask,layout):
    scores = teacher.head(hidden).transpose(1,2)[mask]
    group,logp = width.mass_by_width(scores.detach().numpy(),layout)
    return group,logp


@torch.inference_mode()
def fit_cache(out,models,fit_rows,offset):
    frozen, teacher = models["original"], models["dense"]
    layout = frozen.head.layout
    pairs = list(islice(PAIR.base.batches(width.SEED,len(fit_rows)),offset,offset+UPDATES))
    hidden_cache, group_cache, labels_cache, ledger = [],[],[],[]
    marks = [0]
    for i,pair in enumerate(pairs,offset):
        x,time,target,mask = width.previous.make_batch(fit_rows,width.SEED,i,pair)
        tick = perf_counter()
        hidden = frozen.hidden(x,time,mask)
        trunk_s = perf_counter()-tick
        tick = perf_counter()
        scores = teacher.head(hidden).transpose(1,2)[mask]
        teacher_s = perf_counter()-tick
        tick = perf_counter()
        group, _ = width.mass_by_width(scores.numpy(),layout)
        np.testing.assert_allclose(np.exp(group).sum(1),1.,rtol=0,atol=5e-14)
        gather_s = perf_counter()-tick
        hidden_cache.append(hidden.transpose(1,2)[mask].numpy())
        group_cache.append(group)
        labels_cache.append(target[mask].numpy())
        last = marks[-1] + len(group)
        ledger.append({"index":i,"fit_pair":pair,"noise_time":time.tolist(),"paid_slots":target.numel(),
                       "active":len(group),"cache_start":marks[-1],"cache_stop":last,"frozen_trunk_s":trunk_s,
                       "dense_teacher_projection_s":teacher_s,"f64_grouping_s":gather_s,
                       "frozen_trunk_flop":target.numel()*2*width.FM.WIDTH*3*(width.FM.EMBED+1+width.FM.WIDTH),
                       "dense_teacher_projection_flop":target.numel()*2*width.FM.WIDTH*1280})
        marks.append(last)
    file = out/"fit-teacher-cache.npz"
    data = {"hidden":np.concatenate(hidden_cache),"teacher_logp":np.concatenate(group_cache),
            "labels":np.concatenate(labels_cache),"offsets":np.asarray(marks,dtype=np.int64)}
    tick = perf_counter()
    np.savez(file,**data)
    storage = perf_counter()-tick
    tick = perf_counter()
    with np.load(file,allow_pickle=False) as opened:
        roundtrip = {name:opened[name] for name in opened.files}
    read = perf_counter()-tick
    for name,v in data.items():
        np.testing.assert_array_equal(v,roundtrip[name])
    receipt = {"only_fit_used":True,"bytes":file.stat().st_size,"cache_sha256":PAIR.sha(file),
               "arrays":{name:{"shape":list(v.shape),"nbytes":v.nbytes,"dtype":str(v.dtype)} for name,v in data.items()},
               "write_s":storage,"read_s":read,"fit_row_count":marks[-1],"prefix":ledger,
               "totals":{k:sum(r[k] for r in ledger) for k in ("frozen_trunk_flop","dense_teacher_projection_flop",
                                                             "frozen_trunk_s","dense_teacher_projection_s","f64_grouping_s")}}
    PAIR.save(out/"teacher-cache.json",receipt)
    print("teacher cache",receipt["fit_row_count"],receipt["totals"],flush=True)
    return roundtrip,receipt


def update_students(out,models,data,prior_optimizer):
    optimizers = {}
    shared = fixed_hashes(models["original"])
    same_root = {name:width.digest_tensor(param) for name,param in models["original"].head.root.named_parameters()}
    for arm in STUDENTS:
        model = models[arm]
        for name,p in model.named_parameters():
            p.requires_grad_(name.startswith("head.root."))
        assert all(width.digest_tensor(param)==same_root[name] for name,param in model.head.root.named_parameters())
        optimizer = torch.optim.AdamW(model.head.root.parameters(),lr=width.LEARNING_RATE,weight_decay=width.DECAY)
        optimizer.load_state_dict(deepcopy(prior_optimizer))
        assert [int(s["step"]) for s in optimizer.state.values()] == [60,60]
        optimizers[arm] = optimizer
    layout = models["original"].head.layout
    trace = []
    for i,(start,stop) in enumerate(zip(data["offsets"][:-1],data["offsets"][1:],strict=True)):
        h = torch.from_numpy(data["hidden"][start:stop])
        teacher = torch.from_numpy(data["teacher_logp"][start:stop])
        truth = layout.by_token[torch.from_numpy(data["labels"][start:stop])]
        stats = {}
        order = STUDENTS if i%2==0 else STUDENTS[::-1]
        for arm in order:
            opt = optimizers[arm]
            tick = perf_counter()
            opt.zero_grad(set_to_none=True)
            logp = models[arm].head.root(h).double().log_softmax(1)
            projected = perf_counter()
            if arm == "distill":
                loss = F.kl_div(logp,teacher,reduction="batchmean",log_target=True)
            else:
                loss = -logp.gather(1,truth[:,None]).mean()
            assert torch.isfinite(loss)
            scored = perf_counter()
            loss.backward()
            backward = perf_counter()
            assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in models[arm].head.root.parameters())
            opt.step()
            end = perf_counter()
            stats[arm] = {"loss":float(loss.detach()),"root_flop":4*len(h)*width.FM.WIDTH*len(layout.groups),
                          "active_rows":len(h),"root_projection_and_normalize_s":projected-tick,
                          "objective_s":scored-projected,"backward_s":backward-scored,
                          "adamw_s":end-backward,"wall_s":end-tick}
        trace.append({"additional_update":i+1,"order":order,"arms":stats})
    trained = {}
    for arm,optimizer in optimizers.items():
        model = models[arm]
        assert fixed_hashes(model) == shared
        assert all(p.grad is None for name,p in model.named_parameters() if not name.startswith("head.root."))
        assert [int(s["step"]) for s in optimizer.state.values()] == [120,120]
        p = out/f"{arm}.pt"
        torch.save({"state":model.state_dict(),"optimizer":optimizer.state_dict(),
                    "root_updates":120,"start_checkpoint_sha256":PAIR.sha(PARENT/"width.pt")},p)
        trained[arm] = {"sha256":PAIR.sha(p),"root_updates":120,"trained_root_flop":sum(r["arms"][arm]["root_flop"] for r in trace),
                        "wall_s":sum(r["arms"][arm]["wall_s"] for r in trace)}
    PAIR.save(out/"student-training.json",{"starting_root":same_root,"frozen_nonroot":shared,"trace":trace,"students":trained})
    return trained


@torch.inference_mode()
def development(models,dev):
    prior = models["original"]
    layout = prior.head.layout
    evidence = []
    matrix = {}
    for phase,t in enumerate(width.PHASES):
        stage = {arm:{"counts":np.zeros((len(layout.groups),len(layout.groups)),dtype=np.int64),
                      "probabilities":np.zeros((len(layout.groups),len(layout.groups)),dtype=np.float64)} for arm in ORDER}
        for index,x,time,target,active in width.noisy_pairs(dev,1,phase):
            hidden = prior.hidden(x,time,active)
            flat = hidden.transpose(1,2)[active]
            label = target[active]
            truth = layout.by_token[label].numpy()
            teacher,teacher_full = dense_marginal(models["dense"],hidden,active,layout)
            _,content,_ = prior.head.loss(flat,label)
            content = content.numpy().astype(np.float64)
            dense_content = teacher[np.arange(len(truth)),truth]-teacher_full[np.arange(len(truth)),label.numpy()]
            row = {}
            for arm in ORDER:
                logp = teacher if arm=="dense" else models[arm].head.root(flat).double().log_softmax(1).numpy()
                predicted = logp.argmax(1)
                np.add.at(stage[arm]["counts"],(truth,predicted),1)
                np.add.at(stage[arm]["probabilities"],truth,np.exp(logp))
                width_nll = -logp[np.arange(len(truth)),truth]
                conditional = dense_content if arm=="dense" else content
                kl = (np.exp(teacher)*(teacher-logp)).sum(1)
                row[arm] = np.column_stack((width_nll,conditional,kl))
            i = 0
            for local,n in enumerate(active.sum(1).tolist()):
                multi = layout.widths[label[i:i+n].numpy()] > 1
                results = {arm:{"sum":data[i:i+n].sum(0).tolist(),"sum_multi":data[i:i+n][multi].sum(0).tolist()}
                           for arm,data in row.items()}
                evidence.append({"phase":t,"image":index*2+local,"active":n,"multi":int(multi.sum()),"arms":results})
                i += n
        matrix[str(t)] = {a:{k:x.tolist() for k,x in item.items()} for a,item in stage.items()}
    return evidence,matrix


def generation(out,models,words,codec,identities):
    layout = models["original"].head.layout
    historical = PAIR.read(PARENT/"generation.json")
    folder = out/"samples"
    folder.mkdir()
    ledger = {arm:[] for arm in ORDER}
    for i,(arm,model) in enumerate(models.items()):
        width.generate(model,"dense" if arm=="dense" else "width",layout,words,codec,identities[i],None)
    for i,key in enumerate(identities):
        rotation = ORDER[i%len(ORDER):]+ORDER[:i%len(ORDER)]
        for arm in rotation:
            try:
                row = width.generate(models[arm],"dense" if arm=="dense" else "width",layout,words,codec,key,
                                     folder/f"{arm}-{i:02}")
                if arm in ("dense","original"):
                    old = historical["dense" if arm=="dense" else "width"][i]
                    for field in ("ids_sha256","rgb_sha256","log_mass","refresh_sha256"):
                        assert old[field] == row[field]
            except (AssertionError,ValueError,RuntimeError) as exc:
                row = key | {"failure":f"{type(exc).__name__}: {exc}"}
            ledger[arm].append(row)
        successful = [rows[-1] for rows in ledger.values() if rows[-1]["failure"] is None]
        assert len({x["refresh_sha256"] for x in successful})<=1
        assert len({x["initial_noise_sha256"] for x in successful})<=1
        print("RGB8 identity",i,[ledger[a][-1]["failure"] for a in ORDER],flush=True)
    PAIR.save(out/"generation.json",ledger)
    return ledger


def scores(out,ref,labels,locked,generated):
    if any(r["failure"] is not None for arm in ORDER for r in generated[arm]):
        return {"valid":False}
    metric = PAIR.base.metric
    assert all(PAIR.sha(metric.cover.ASSET/k)==v for k,v in locked["feature_assets"].items())
    model = metric.ViTForImageClassification.from_pretrained(str(metric.cover.ASSET),local_files_only=True).eval()
    proc = metric.ViTImageProcessor.from_pretrained(str(metric.cover.ASSET),local_files_only=True)
    ref_feats = metric.cover.features(ref,model,proc)
    rng = np.random.default_rng(PAIR.base.CALIBRATION)
    g = metric.frequencies(rng,np.zeros(width.IMAGE_COUNT,dtype=np.uint8),1999)
    r = metric.frequencies(rng,np.asarray(labels),1999)
    vectors,point,draw = {},{},{}
    for arm in ORDER:
        images = []
        for i,record in enumerate(generated[arm]):
            with Image.open(out/"samples"/f"{arm}-{i:02}.png") as opened:
                rgb = np.asarray(opened).copy()
            assert sha256(rgb.tobytes()).hexdigest() == record["rgb_sha256"]
            images.append(rgb)
        vectors[arm] = metric.cover.features(np.stack(images),model,proc)
        study = metric.Decomposition(vectors[arm],ref_feats,ref_feats)
        point[arm] = float(study.evaluate(unbiased=True)[0,0])
        draw[arm] = study.evaluate(g,r,unbiased=True)[:,0]
    pairs = [(arm,"dense") for arm in ("original",*STUDENTS)]+[("distill","hard"),("distill","original")]
    np.savez_compressed(out/"features.npz", reference=ref_feats,**vectors)
    return {"valid":True,"MMD2":point,"paired":{f"{a}-{b}":PAIR.base.summarize(point[a]-point[b],draw[a]-draw[b]) for a,b in pairs}}


def summarize(out,development_rows,generated,quality,teacher_cost,trained):
    stage = {}
    for t in width.PHASES:
        records = [r for r in development_rows if r["phase"]==t]
        per_arm = {}
        for arm in ORDER:
            terms = {}
            for src,count in (("sum","active"),("sum_multi","multi")):
                per_token = np.asarray([r["arms"][arm][src] for r in records]).sum(0)/sum(r[count] for r in records)
                a,b,c = map(float,per_token)
                terms[count] = {"width":a,"content":b,"NLL":a+b,"teacher_KL":c,"tokens":sum(r[count] for r in records)}
            per_arm[arm] = terms
        for arm in STUDENTS:
            for count in ("active","multi"):
                prob = per_arm[arm][count]
                prob["delta_vs_dense"] = prob["NLL"]-per_arm["dense"][count]["NLL"]
                prob["delta_vs_original"] = prob["NLL"]-per_arm["original"][count]["NLL"]
        stage[str(t)] = per_arm
    runtime = {}
    valid_billed = all(x["failure"] is None for a in ORDER for x in generated[a])
    for arm in ORDER:
        values = [r for r in generated[arm] if r["failure"] is None]
        runtime[arm] = {"requests":len(generated[arm]),"valid":len(values),
                        "median_full_rgb8_wall_s":float(np.median([r["wall_s"] for r in values])) if values else None,
                        "median_dp_s":float(np.median([r["dp_s"] for r in values])) if values else None,
                        "billed_forward_flop":sum(r["convolution_and_projection_flop"] for r in values),
                        "dense_output_elements":sum(r["dense_output_elements"] for r in values),
                        "root_output_elements":sum(r["root_output_elements"] for r in values),
                        "member_output_elements":sum(r["member_output_elements"] for r in values),
                        "all_free_3072":sum(r["free_decoded_bytes"]==width.BYTES for r in values)}
        if valid_billed:
            runtime[arm]["paired_gain_vs_dense"] = float(np.median([1-a["wall_s"]/b["wall_s"]
                                         for a,b in zip(generated[arm],generated["dense"],strict=True)]))
            runtime[arm]["median_log_mass"] = float(np.median([a["log_mass"] for a in values]))
    gates = {}
    for arm in STUDENTS:
        contrast = quality.get("paired",{}).get(f"{arm}-dense")
        gates[arm] = {"all_words_nll":all(s[arm]["active"]["delta_vs_dense"]<=.05 for s in stage.values()),
                      "multi_word_nll":all(s[arm]["multi"]["delta_vs_dense"]<=.15 for s in stage.values()),
                      "development_rgb8":bool(contrast and contrast["estimate"]<=.50 and contrast["conditional_95_basic"][1]<=1.),
                      "generate_legal":valid_billed,
                      "wall_gain_vs_dense":valid_billed and runtime[arm]["paired_gain_vs_dense"]>=.10}
    passed = [arm for arm,g in gates.items() if all(g.values())]
    totals = teacher_cost["totals"]
    standalone = {a:{"root_updates":trained[a]["trained_root_flop"],"shared_frozen_trunk_flop":totals["frozen_trunk_flop"],
                     "one_time_teacher_flop":totals["dense_teacher_projection_flop"] if a=="distill" else 0}
                  for a in STUDENTS}
    PAIR.save(out/"report.json",{"decision":"candidate" if passed else "stop","qualified":passed,"gates":gates,
        "heldout_development_nats_per_valid_word":stage,"quality":quality,"generation_runtime":runtime,
        "teacher_cache_totals":totals,"standalone_billed_boundaries":standalone,"reference_or_sealed_read":False})
    print("gates",gates,"qualified",passed,flush=True)
    print("multi",[(k,v["hard"]["multi"]["delta_vs_dense"],v["distill"]["multi"]["delta_vs_dense"])
                  for k,v in stage.items()],flush=True)


def run(out):
    width.memory()
    assert not torch.cuda.is_initialized()
    words,codec,rows,ref,authority = PAIR.tables()
    before = PAIR.read(PARENT/"frozen.json")
    locked = PAIR.read(width.PARENT/"inputs-lock.json")
    assert not before["formal_or_sealed_read"] and not locked["formal_read"]
    assert before["fit"] == authority["fit"] and before["dev"] == authority["reference"]
    assert before["vocabulary_sha256"] == PAIR.sha(PAIR.WORDS)
    assert len(before["identities"]) == width.IMAGE_COUNT
    position = before["ancestor_updates"]+before["head_updates"]
    assert position==121
    models,optimizer = bound_models(words)
    out.mkdir(exist_ok=False)
    PAIR.save(out/"frozen.json",{"fit":before["fit"],"dev":before["dev"],"identities":before["identities"],
        "vocab":before["vocabulary"],"vocabulary_sha256":before["vocabulary_sha256"],
        "teacher_checkpoint_sha256":PAIR.sha(PARENT/"dense.pt"),"starting_student_checkpoint_sha256":PAIR.sha(PARENT/"width.pt"),
        "original_record_sha256":PAIR.sha(PARENT/"frozen.json"),"source_sha256":PAIR.sha(Path(__file__)),
        "sampler_sha256":PAIR.sha(Path(width.__file__)),"protocol_sha256":PAIR.sha(ROOT/"protocol.md"),
        "start_update":position,"additional_updates":UPDATES,"temperature":1,"optimizer_previous_root_steps":60,
        "formal_or_sealed_read":False})
    data,cache = fit_cache(out,models,rows["fit","bpe"],position)
    trained = update_students(out,models,data,optimizer)
    dev,confusion = development(models,rows["dev","bpe"])
    PAIR.save(out/"development-nll.json",{"column_order":["length_nll","within_length_content_nll","teacher_kl"],
              "widths":before["lengths"],"per_image":dev,"confusion_counts_and_mass":confusion})
    pictures = generation(out,models,words,codec,before["identities"])
    quality = scores(out,ref,authority["labels"],locked,pictures)
    summarize(out,dev,pictures,quality,cache,trained)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--out",required=True,type=Path)
    args = p.parse_args()
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    run(args.out)
