"""CPU pilot for a discrete flow head with one group per actual BPE word width."""

from argparse import ArgumentParser
from copy import deepcopy
from hashlib import sha256
from io import BytesIO
from itertools import islice
from pathlib import Path
from time import perf_counter

import numpy as np
import psutil
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F
from torch.utils.flop_counter import FlopCounterMode

import cifar10_fm_endpoint_conditional as exact
import cifar10_fm_firstbyte as previous
from cifar10_bpe80_lowrank_head import PHASES, noisy_pairs
from rust_bpe_bytes import decode_rows


ROOT = Path("tmp/2026-12-11-cifar-width-head")
PARENT = previous.PREVIOUS
PAIR = previous.pair
FM = previous.FM
SEED = 291203
UPDATES, BYTES, IMAGE_COUNT = 60, 3072, 12
ORDER = ("dense","width")
LEARNING_RATE, DECAY = .001, .01
# Independent draws for schedule, symbols and the two terminal levels.
REFRESH_SALT, SYMBOL_SALT, MEMBER_SALT = 0x732b1a51, 0x3037097b, 0x9e3779b97f4a7c15


class WidthLayout:
    def __init__(self, words):
        if not words or any(not word for word in words) or len(set(words)) != len(words):
            raise ValueError("Invalid word dictionary")
        self.widths = np.array(list(map(len, words)), dtype=np.int64)
        self.lengths, group = np.unique(self.widths,return_inverse=True)
        self.groups = [torch.from_numpy(np.flatnonzero(group==j)) for j in range(len(self.lengths))]
        self.by_token = torch.from_numpy(group)
        self.sizes = [len(x) for x in self.groups]
        self.member = torch.empty(len(words),dtype=torch.long)
        for ids in self.groups:
            self.member[ids] = torch.arange(len(ids))


class WidthProjection(nn.Module):
    def __init__(self, dense, layout):
        super().__init__()
        self.layout = layout
        self.root = nn.Linear(dense.in_channels,len(layout.groups))
        self.members = nn.ModuleDict({str(j):nn.Linear(dense.in_channels,n)
                                      for j,n in enumerate(layout.sizes) if n > 1})
        with torch.no_grad():
            for j, ids in enumerate(layout.groups):
                w,b = dense.weight[ids,:,0],dense.bias[ids]
                self.root.weight[j].copy_(b.softmax(0)@w)
                self.root.bias[j].copy_(b.logsumexp(0))
                if len(ids) > 1:
                    child = self.members[str(j)]
                    child.weight.copy_(w)
                    child.bias.copy_(b)

    def loss(self, state, target):
        if target.ndim != 1 or state.ndim != 2 or len(state) != len(target) or not len(target):
            raise ValueError("Targets and active state rows must match")
        if ((target < 0)|(target >= len(self.layout.by_token))).any():
            raise ValueError("Target outside frozen BPE classes")
        group = self.layout.by_token[target]
        member = self.layout.member[target]
        root = F.cross_entropy(self.root(state),group,reduction="none")
        content = torch.zeros_like(root)
        paid = []
        for index, layer in self.members.items():
            j = int(index)
            rows = torch.where(group == j)[0]
            if len(rows):
                loss = F.cross_entropy(layer(state.index_select(0,rows)),member[rows],reduction="none")
                content.index_copy_(0,rows,loss)
                paid.append([j,len(rows),layer.out_features])
        return root,content,paid

    def draw_members(self,state,groups,rng,precise=False):
        if len(groups) != len(state) or ((groups<0)|(groups>=len(self.layout.groups))).any():
            raise ValueError("Unknown width group")
        output = torch.empty_like(groups)
        work = []
        gathered = 0
        for j, ids in enumerate(self.layout.groups):
            rows = torch.where(groups == j)[0]
            if not len(rows):
                continue
            if len(ids) == 1:
                output[rows] = ids[0]
                continue
            values = self.members[str(j)](state.index_select(0,rows))
            if not torch.isfinite(values).all():
                raise ValueError("Nonfinite within-width logits")
            probabilities = values.double().softmax(1) if precise else values.softmax(1)
            members = torch.multinomial(probabilities,1,generator=rng).flatten()
            output[rows] = ids[members]
            work.append([j,len(rows),len(ids)])
            gathered += len(rows)
        return output,work,gathered

    def expanded(self,state):
        root = self.root(state).log_softmax(1)
        terms = torch.empty((len(state),len(self.layout.by_token)),dtype=state.dtype)
        for j, ids in enumerate(self.layout.groups):
            value = root[:,j:j+1]
            if len(ids)>1:
                value = value + self.members[str(j)](state).log_softmax(1)
            terms[:,ids] = value
        return terms


def digest_tensor(value):
    return sha256(value.detach().contiguous().numpy().tobytes()).hexdigest()


def trunk_hash(model):
    return {k:digest_tensor(t) for k,t in model.state_dict().items() if not k.startswith("head.")}


def memory():
    available = psutil.virtual_memory().available
    if available < 4*1024**3:
        raise RuntimeError(f"Host memory below 4 GiB: {available}")
    return available


def initial_models(words):
    path = PARENT/"train"/f"36-{SEED}-bpe.pt"
    note = PAIR.read(path.with_suffix(".json"))
    assert PAIR.sha(path) == note["checkpoint_sha256"] and note["seed"] == SEED and note["power"] == 36
    state = torch.load(path,map_location="cpu",weights_only=True)
    dense = PAIR.NATIVE_ENDPOINT(len(words))
    dense.load_state_dict(state["model"],strict=True)
    width = deepcopy(dense)
    width.head = WidthProjection(dense.head,WidthLayout(words))
    assert trunk_hash(width) == trunk_hash(dense)
    return {"dense":dense,"width":width},path,len(state["trace"])


def training_call(model,batch,mode,optimizer=None,frozen=True):
    x,time,y,active = batch
    start = perf_counter()
    if optimizer is not None:
        optimizer.zero_grad(set_to_none=True)
    with torch.set_grad_enabled(not frozen):
        h = model.hidden(x,time,active)
    middle = perf_counter()
    valid = int(active.sum())
    if mode == "dense":
        scores = model.head(h)
        assert scores.shape == (len(y),1280,y.shape[1])
        ce = F.cross_entropy(scores,y,reduction="sum")/valid
        root_outputs, conditional_outputs, routes, gathered = 0,0,[],0
        full_outputs = scores.numel()
    else:
        root,child,routes = model.head.loss(h.transpose(1,2)[active],y[active])
        ce = (root.sum()+child.sum())/valid
        root_outputs = valid*len(model.head.layout.groups)
        conditional_outputs = sum(n*c for _,n,c in routes)
        full_outputs = 0
        gathered = valid+sum(n for _,n,_ in routes)
    assert torch.isfinite(ce)
    scored = perf_counter()
    ce.backward()
    backwards = perf_counter()
    if optimizer is not None:
        optimizer.step()
    end = perf_counter()
    # Frozen-head optimizer never requests the input derivative.
    backbone = (2 if frozen else 6)*y.numel()*FM.WIDTH*3*(FM.EMBED+1+FM.WIDTH)
    linear = (4 if frozen else 6)*FM.WIDTH*(root_outputs+conditional_outputs+full_outputs)
    return {"ce":float(ce.detach()),"paid":y.numel(),"active":valid,
            "trunk_flop":backbone,"head_flop":linear,"train_flop":backbone+linear,
            "root_output_elements":root_outputs,"member_output_elements":conditional_outputs,"dense_output_elements":full_outputs,
            "gathered_hidden_rows":gathered,"conditional_routes":routes,"hidden_shape":list(h.shape),
            "trunk_s":middle-start,"loss_s":scored-middle,"backward_s":backwards-scored,"adamw_s":end-backwards,"wall_s":end-start}


def probe(real_models,batch):
    outcome = {}
    for mode,m in real_models.items():
        outcome[mode] = {}
        for frozen in (False,True):
            model = deepcopy(m)
            with FlopCounterMode(display=False) as count:
                stats = training_call(model,batch,mode,frozen=frozen)
            expected = count.get_total_flops()
            assert stats["train_flop"] == expected, (mode,frozen,stats,expected)
            assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
            assert (model.input.weight.grad is None) == frozen
            outcome[mode]["head_only" if frozen else "joint"] = stats | {"registered_flop":expected}
    x,time,y,active = batch
    model = real_models["width"]
    with torch.no_grad():
        flat = model.hidden(x,time,active).transpose(1,2)[active][:192].double()
    target = y[active][:len(flat)]
    flat.requires_grad_()
    projection = deepcopy(model.head).double()
    full = projection.expanded(flat)
    a,b,routes = projection.loss(flat,target)
    measured = (a+b).sum()
    known = -full[torch.arange(len(flat)),target].sum()
    parts = (flat,*projection.parameters())
    left = torch.autograd.grad(measured,parts,allow_unused=True)
    right = torch.autograd.grad(known,parts,allow_unused=True)
    maxerr = max(float((v if u is None else u if v is None else v-u).abs().max())
                 for u,v in zip(left,right,strict=True) if u is not None or v is not None)
    assert maxerr < 1e-10
    torch.testing.assert_close(measured,known,atol=1e-10,rtol=0)
    torch.testing.assert_close(full.logsumexp(1),torch.zeros(len(flat),dtype=flat.dtype),atol=2e-14,rtol=0)
    fail = target.clone()
    fail[0] = -100
    try:
        projection.loss(flat,fail)
    except ValueError:
        pass
    else:
        raise AssertionError("PAD accepted as target class")
    outcome["same_head_probability_oracle"] = {"head_gradient_max_abs":maxerr,
        "routed_minus_expanded_nll":float((measured-known).detach()),"active_rows":len(flat),
        "target_groups":routes,"pad_rejected":True}
    return outcome


def train(models,fit,ancestor,out):
    scheduled = list(islice(PAIR.base.batches(SEED,len(fit)),ancestor,ancestor+UPDATES))
    initial = {k:trunk_hash(v) for k,v in models.items()}
    probe_batch = previous.make_batch(fit,SEED,ancestor,scheduled[0])
    checks = probe(models,probe_batch)
    PAIR.save(out/"probe.json",checks)
    optim = {}
    for key, model in models.items():
        for name,param in model.named_parameters():
            param.requires_grad_(name.startswith("head."))
        optim[key] = torch.optim.AdamW(model.head.parameters(),lr=LEARNING_RATE,weight_decay=DECAY)
    trace = []
    for i,pair in enumerate(scheduled):
        if i%12 == 0:
            memory()
        batch = previous.make_batch(fit,SEED,ancestor+i,pair)
        order = ORDER if i%2==0 else ORDER[::-1]
        cells = {mode:training_call(models[mode],batch,mode,optim[mode]) for mode in order}
        trace.append({"index":i+ancestor,"fit_indices":pair,"time":batch[1].tolist(),"order":order,"arms":cells})
    assert all(trunk_hash(m)==initial[k] for k,m in models.items())
    receipts = {}
    for mode,model in models.items():
        file = out/f"{mode}.pt"
        torch.save({"model":model.state_dict(),"optimizer":optim[mode].state_dict(),"seed":SEED,"updates":UPDATES},file)
        receipts[mode] = PAIR.sha(file)
    PAIR.save(out/"training.json",{"probe_sha256":PAIR.sha(out/"probe.json"),"trace":trace,
        "frozen_trunk_hashes":initial,"checkpoints":receipts,"optimizer_updates":UPDATES,"history_offset":ancestor})
    print("real updates",UPDATES,{k:sum(x["arms"][k]["train_flop"] for x in trace) for k in ORDER},flush=True)
    return trace


@torch.inference_mode()
def development_nll(models,dev,layout):
    rows = []
    for phase in range(len(PHASES)):
        for batch_idx,x,time,y,active in noisy_pairs(dev,1,phase):
            recorded = {}
            for mode, model in models.items():
                h = model.hidden(x,time,active)
                target = y[active]
                group = layout.by_token[target]
                if mode == "dense":
                    logits = model.head(h).transpose(1,2)[active]
                    picked = logits.gather(1,target[:,None]).flatten()
                    norm = logits.logsumexp(1)
                    within = torch.empty_like(picked)
                    for j,ids in enumerate(layout.groups):
                        pos = torch.where(group == j)[0]
                        within[pos] = logits[pos][:,ids].logsumexp(1)
                    root,content = norm-within,within-picked
                else:
                    root,content,_ = model.head.loss(h.transpose(1,2)[active],target)
                recorded[mode] = (root.numpy(),content.numpy())
            offset = 0
            for i in range(2):
                n = int(active[i].sum())
                multi = layout.widths[y[i,:n].numpy()] > 1
                record = {"phase":float(PHASES[phase]),"image_index":batch_idx*2+i,"valid":n,"multi":int(multi.sum())}
                for mode,(a,b) in recorded.items():
                    p,q = a[offset:offset+n],b[offset:offset+n]
                    record[mode] = {"root_nll":float(p.sum(dtype=np.float64)),"member_nll":float(q.sum(dtype=np.float64)),
                        "multi_root_nll":float(p[multi].sum(dtype=np.float64)),"multi_member_nll":float(q[multi].sum(dtype=np.float64))}
                rows.append(record)
                offset += n
    return rows


def mass_by_width(dense,layout):
    normalized = dense.astype(np.float64)
    normalized -= np.logaddexp.reduce(normalized,axis=1,keepdims=True)
    return np.column_stack([np.logaddexp.reduce(normalized[:,ids.numpy()],axis=1) for ids in layout.groups]),normalized


def endpoint(head, hidden, layout, mass, logp, seed):
    # Width selection is exactly the suffix law. The selected width sequence
    # is sufficient to choose the conditional members independently.
    shifts = layout.lengths-int(layout.lengths[0])
    extra = BYTES-len(mass)*int(layout.lengths[0])
    clock = perf_counter()
    dp = exact.suffix(mass,shifts,extra)
    dp_s = perf_counter()-clock
    clock = perf_counter()
    if logp is not None:
        offset = layout.widths-int(layout.lengths[0])
        ids = exact.exact_sample(logp,offset,dp,extra,seed)
        groups = layout.by_token[torch.as_tensor(ids)].numpy()
        work,gathered = [],0
    else:
        groups = exact.exact_sample(mass,shifts,dp,extra,seed)
        gen = torch.Generator().manual_seed(seed^MEMBER_SALT)
        chosen,work,gathered = head.draw_members(hidden,torch.as_tensor(groups),gen,precise=True)
        ids = chosen.numpy()
    elapsed = perf_counter()-clock
    if layout.widths[ids].sum() != BYTES:
        raise ValueError("Exact endpoint not 3072 bytes")
    return ids,groups,work,gathered,{"dp_s":dp_s,"exact_draw_including_member_s":elapsed,"dp_bytes":dp.nbytes,
            "log_mass":float(dp[0,extra])}


@torch.inference_mode()
def generate(model,mode,layout,words,codec,key,write):
    start = perf_counter()
    n = key["bpe_length"]
    state = torch.randint(1280,(1,n),generator=torch.Generator().manual_seed(key["flow_seed"]))
    initial = digest_tensor(state)
    refresh = torch.Generator().manual_seed(key["flow_seed"]^REFRESH_SALT)
    samples = torch.Generator().manual_seed(key["flow_seed"]^SYMBOL_SALT)
    active = torch.ones((1,n),dtype=torch.bool)
    stages = []
    widths = []
    for i in range(16):
        tick = perf_counter()
        h = model.hidden(state,torch.tensor([i/16]),active)
        trunk_s = perf_counter()-tick
        tick = perf_counter()
        positions = torch.rand(n,generator=refresh) < 1/(16-i)
        selected = int(positions.sum())
        widths.append(np.packbits(positions.numpy()))
        row = h[0].T
        if mode == "dense":
            values = model.head(h)[0].T.contiguous()
            dense_outputs = n*1280
            root_outputs = 0
        else:
            values = model.head.root(row[positions])
            dense_outputs = 0
            root_outputs = selected*len(layout.groups)
        if i < 15:
            if mode == "dense":
                if not torch.isfinite(values).all():
                    raise ValueError("Nonfinite dense logits")
                replacement = torch.multinomial(values[positions].softmax(1),1,generator=samples).flatten()
                used,gathered = [],0
            else:
                if not torch.isfinite(values).all():
                    raise ValueError("Nonfinite root logits")
                group = torch.multinomial(values.softmax(1),1,generator=samples).flatten()
                replacement,used,gathered = model.head.draw_members(row[positions],group,samples)
            state[0,positions] = replacement
        else:
            assert selected == n
            used,gathered = [],0
        stages.append({"step":i,"refreshed":selected,"trunk_s":trunk_s,"head_and_sample_s":perf_counter()-tick,
                       "dense_outputs":dense_outputs,"root_outputs":root_outputs,
                       "member_routes":used,"member_gather_rows":gathered,
                       "root_gather_rows":selected if mode == "width" else 0})
    tick = perf_counter()
    if mode == "dense":
        mass,logp = mass_by_width(values.numpy(),layout)
    else:
        mass = values.double().log_softmax(1).numpy()
        logp = None
    prepare_s = perf_counter()-tick
    assert np.isfinite(mass).all()
    ids,groups,used,gathered,ends = endpoint(model.head,row,layout,mass,logp,key["constraint_seed"])
    stages[-1]["member_routes"] = used
    stages[-1]["member_gather_rows"] = gathered
    tick = perf_counter()
    scan = FM.pixel_rows(words,ids)
    rgb = FM.pixels(scan)
    np.testing.assert_array_equal(FM.baseline.roles.vq.scan(rgb.transpose(2,0,1)[None])[0],scan)
    decode_s = perf_counter()-tick
    # Real PNG encoding and RGB8 readback are in the matched request; disk is
    # excluded from the timed path and written separately as experiment evidence.
    tick = perf_counter()
    buffer = BytesIO()
    Image.fromarray(rgb).save(buffer,format="PNG")
    png = buffer.getvalue()
    with Image.open(BytesIO(png)) as opened:
        np.testing.assert_array_equal(rgb,np.asarray(opened))
    png_s = perf_counter()-tick
    wall = perf_counter()-start
    tick = perf_counter()
    if mode == "dense":
        free = torch.multinomial(values.softmax(1),1,generator=samples).flatten()
        free_routes,drew = [],0
    else:
        free_groups = torch.multinomial(values.softmax(1),1,generator=samples).flatten()
        free,free_routes,drew = model.head.draw_members(row,free_groups,samples)
    free_s = perf_counter()-tick
    free_bytes = int(layout.widths[free.numpy()].sum())
    reopened = decode_rows(codec[0],[codec[2][ids]],BYTES,256)[0]
    np.testing.assert_array_equal(reopened,scan)
    if write is not None:
        write.with_suffix(".png").write_bytes(png)
        np.savez_compressed(write.with_suffix(".npz"),ids=ids,rgb=rgb,free=free.numpy(),width_mass=mass,width_groups=groups,
                            scan=scan,refresh=np.stack(widths),terminal_head=values.numpy(),terminal_hidden=row.numpy())
    root = sum(s["root_outputs"] for s in stages)
    members = sum(rows*columns for s in stages for _,rows,columns in s["member_routes"])
    dense = sum(s["dense_outputs"] for s in stages)
    trunk = 16*2*n*FM.WIDTH*3*(FM.EMBED+1+FM.WIDTH)
    return key | ends | {"failure":None,"wall_s":wall,"free_endpoint_probe_s":free_s,"prepare_s":prepare_s,
        "decode_s":decode_s,"png_s":png_s,"free_decoded_bytes":free_bytes,"free_member_routes":free_routes,
        "free_member_gather_rows":drew,"root_output_elements":root,"member_output_elements":members,
        "dense_output_elements":dense,"convolution_and_projection_flop":trunk+2*FM.WIDTH*(root+members+dense),
        "trunk_flop":trunk,"stages":stages,"steps":16,"decoded_bytes":BYTES,
        "initial_noise_sha256":initial,"refresh_sha256":sha256(np.stack(widths).tobytes()).hexdigest(),
        "rgb_sha256":sha256(rgb.tobytes()).hexdigest(),"ids_sha256":sha256(ids.tobytes()).hexdigest()}


def generation(models,layout,words,codec,keys,out):
    folder = out/"samples"
    folder.mkdir()
    for mode in ORDER:
        generate(models[mode],mode,layout,words,codec,keys[0],None)
    rows = {mode:[] for mode in ORDER}
    for i,key in enumerate(keys):
        for mode in ORDER if i%2==0 else ORDER[::-1]:
            try:
                row = generate(models[mode],mode,layout,words,codec,key,folder/f"{mode}-{i:02}")
            except (AssertionError,ValueError,RuntimeError) as exc:
                row = key | {"failure":f"{type(exc).__name__}: {exc}"}
            rows[mode].append(row)
        print("generated",i,[rows[mode][-1]["failure"] for mode in ORDER],flush=True)
    for a,b in zip(rows["dense"],rows["width"],strict=True):
        if a["failure"] is None and b["failure"] is None:
            assert a["initial_noise_sha256"] == b["initial_noise_sha256"] and a["refresh_sha256"] == b["refresh_sha256"]
    PAIR.save(out/"generation.json",rows)
    return rows


def score(out,ref,labels,rows,locked):
    metric = PAIR.base.metric
    assert all(len(rows[k])==IMAGE_COUNT for k in ORDER)
    if any(r["failure"] is not None for reports in rows.values() for r in reports):
        return {"valid_panel":False}
    assert all(PAIR.sha(metric.cover.ASSET/name)==value for name,value in locked["feature_assets"].items())
    model = metric.ViTForImageClassification.from_pretrained(str(metric.cover.ASSET),local_files_only=True).eval()
    processor = metric.ViTImageProcessor.from_pretrained(str(metric.cover.ASSET),local_files_only=True)
    def features(images):
        return metric.cover.features(images,model,processor)
    reference = features(ref)
    labels = np.asarray(labels)
    rng = np.random.default_rng(PAIR.base.CALIBRATION)
    samples = metric.frequencies(rng,np.zeros(IMAGE_COUNT,dtype=np.uint8),1999)
    refs = metric.frequencies(rng,labels,1999)
    absolute,draws,vectors = {},{},{}
    for mode in ORDER:
        images = []
        for i in range(IMAGE_COUNT):
            with Image.open(out/"samples"/f"{mode}-{i:02}.png") as handle:
                rgb = np.asarray(handle).copy()
            assert sha256(rgb.tobytes()).hexdigest() == rows[mode][i]["rgb_sha256"]
            images.append(rgb)
        vectors[mode] = features(np.stack(images))
        study = metric.Decomposition(vectors[mode],reference,reference)
        absolute[mode] = float(study.evaluate(unbiased=True)[0,0])
        draws[mode] = study.evaluate(samples,refs,unbiased=True)[:,0]
    delta = absolute["width"]-absolute["dense"]
    interval = PAIR.base.summarize(delta,draws["width"]-draws["dense"])
    np.savez_compressed(out/"features.npz",reference=reference,**vectors)
    return {"MMD2":absolute,"paired_width_minus_dense":interval,"valid_panel":True}


def decision(out,trace,nll,pictures,quality):
    ce = {}
    for phase in PHASES:
        partition = [r for r in nll if r["phase"] == phase]
        blocks = {}
        for mode in ORDER:
            data = [r[mode] for r in partition]
            blocks[mode] = {k:sum(t[k] for t in data)/sum(r["multi" if k.startswith("multi") else "valid"] for r in partition)
                            for k in data[0]}
        ce[str(phase)] = blocks | {"all_delta":sum(blocks["width"][k]-blocks["dense"][k] for k in ("root_nll","member_nll")),
                                  "multi_delta":sum(blocks["width"][k]-blocks["dense"][k] for k in ("multi_root_nll","multi_member_nll"))}
    info = {}
    for mode in ORDER:
        successful = [r for r in pictures[mode] if r["failure"] is None]
        info[mode] = {"billed":sum(r["arms"][mode]["train_flop"] for r in trace),
            "train_wall_s":sum(r["arms"][mode]["wall_s"] for r in trace),
            "generation_median_s":float(np.median([r["wall_s"] for r in successful])) if successful else None,
            "generated_pass":len(successful),"generated_attempted":len(pictures[mode]),
            "free_legal":sum(r["free_decoded_bytes"] == BYTES for r in successful)}
    dense,width = (info[k] for k in ORDER)
    train_gain = float(np.median([1-r["arms"]["width"]["wall_s"]/r["arms"]["dense"]["wall_s"] for r in trace[4:]]))
    pairs = [(a,b) for a,b in zip(pictures["dense"],pictures["width"],strict=True) if not a["failure"] and not b["failure"]]
    gen_gain = float(np.median([1-b["wall_s"]/a["wall_s"] for a,b in pairs])) if pairs else None
    diff = quality.get("paired_width_minus_dense")
    gates = {"legal":len(pairs)==IMAGE_COUNT,"training_compute":width["billed"]<=.8*dense["billed"],
             "training_wall":train_gain>=0,"generation_wall":gen_gain is not None and gen_gain>=.10,
             "whole_and_multibyte_nll":all(c["all_delta"]<=.05 and c["multi_delta"]<=.15 for c in ce.values()),
             "development_quality":bool(diff and diff["estimate"]<=.5 and diff["conditional_95_basic"][1]<=1)}
    out_data = {"decision":"continue_equal_work" if all(gates.values()) else "stop","gates":gates,
        "paired_step_wall_gain_after_first_four":train_gain,"paired_generation_wall_gain":gen_gain,
        "head_only_same_updates":info,"development_nll_nats_per_valid_token":ce,"development_rgb8":quality,
        "reference_or_sealed_read":False}
    PAIR.save(out/"report.json",out_data)
    print(out_data,flush=True)


def run(out):
    memory()
    assert not torch.cuda.is_initialized()
    words,codec,streams,ref,authority = PAIR.tables()
    locked = PAIR.read(PARENT/"inputs-lock.json")
    assert not locked["formal_read"] and locked["fit"]==authority["fit"] and locked["ref"]==authority["reference"]
    assert locked["sources"][str(PAIR.WORDS)] == PAIR.sha(PAIR.WORDS)
    for role in ("fit","dev"):
        rows = streams[role,"bpe"]
        decoded = decode_rows(codec[0],[codec[2][r] for r in rows],BYTES,256)
        np.testing.assert_array_equal(decoded,np.stack(streams[role,"raw"]))
    out.mkdir(exist_ok=False)
    models,path,ancestor = initial_models(words)
    layout = models["width"].head.layout
    keys = locked["identities"][:IMAGE_COUNT]
    PAIR.save(out/"frozen.json",{"vocabulary":str(PAIR.WORDS),"vocabulary_sha256":PAIR.sha(PAIR.WORDS),
        "fit":locked["fit"],"dev":locked["ref"],"identities":keys,"initial_checkpoint":str(path),
        "initial_checkpoint_sha256":PAIR.sha(path),"ancestor_updates":ancestor,"head_updates":UPDATES,
        "lengths":layout.lengths.tolist(),"sizes":layout.sizes,"head_only":True,"source_sha256":PAIR.sha(Path(__file__)),
        "protocol_sha256":PAIR.sha(ROOT/"protocol.md"),"formal_or_sealed_read":False})
    trace = train(models,streams["fit","bpe"],ancestor,out)
    dev = development_nll(models,streams["dev","bpe"],layout)
    PAIR.save(out/"development-nll.json",dev)
    pictures = generation(models,layout,words,codec,keys,out)
    quality = score(out,ref,authority["labels"],pictures,locked)
    decision(out,trace,dev,pictures,quality)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    cfg = parser.parse_args()
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    run(cfg.out)
