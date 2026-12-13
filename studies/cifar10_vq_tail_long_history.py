"""CPU next-byte retrieval diagnostic with counterfactual RGB template pairs."""

import argparse
from hashlib import sha256
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import cifar10_vq_tail_predictor as predictor


ar, vq, tail, rep = predictor.ar, predictor.vq, predictor.tail, predictor.rep
LABELS = (48,208)
ROLES = {"fit":(2048,291161),"gate":(512,291162),"compare":(512,291163)}
ARCHES = ("attention","gru","unbiased","local-gru")
RAW = "raw"
ARMS = (RAW,"predictor","vq")
SEEDS = (291149,291150)
STEPS = 1000
BLOCK = vq.BLOCK
HIDDEN = ar.WIDTH
CHECKS = (0,250,500,750,1000)
CONDITIONS = ("full","tail","swap","mask","irrelevant")
PREDICTOR_RUN = Path("tmp/2026-11-30-vq-tail-predictor")
STRESS = {"address-shift":(512,291165),"lower-contrast":(512,291166)}


def choose_two(rng, low, high):
    while True:
        a,b = map(int,rng.choice(np.arange(low,high+1),2,replace=False))
        if abs(a-b)>=2:
            return a,b


def examples(count, seed, case=None):
    rng = np.random.default_rng(seed)
    mode = np.arange(count)%2
    rng.shuffle(mode)
    # A low-resolution random base gives compressible spatial structure without label information.
    base = rng.integers(106,147,size=(count,3,4,4),dtype=np.int16).repeat(8,axis=2).repeat(8,axis=3)
    noise = rng.integers(-4,5,base.shape,dtype=np.int16)
    original = vq.scan((base+noise).astype(np.uint8))
    j = rng.choice(np.array([112,176,255]),size=count)
    cuts = j*BLOCK+11
    gray = np.array(LABELS,dtype=np.uint8)
    cues = np.array((80,176) if case=="lower-contrast" else LABELS,dtype=np.uint8)
    order = rng.integers(0,2,count,dtype=np.int64)
    labels = gray[np.stack((order,1-order),axis=1)]
    records = np.empty((count,4),dtype=np.int64)
    templates = np.array([sha256(row.tobytes()).hexdigest() for row in original])
    images = np.repeat(original[:,None,:],2,axis=1)
    for batch in range(count):
        if case=="address-shift":
            q,d = choose_two(rng,1,15) if mode[batch] else choose_two(rng,int(j[batch])-15,int(j[batch])-11)
        else:
            q,d = choose_two(rng,16,45) if mode[batch] else choose_two(rng,int(j[batch])-10,int(j[batch])-3)
        a,b = choose_two(rng,67,85)
        records[batch] = q,d,a,b
        distractor = LABELS[rng.integers(2)]
        for p in range(2):
            scan = images[batch,p]
            scan[q*BLOCK:(q+1)*BLOCK] = cues[int(labels[batch,p]==LABELS[1])]
            scan[d*BLOCK:(d+1)*BLOCK] = cues[int(labels[batch,1-p]==LABELS[1])]
            scan[a*BLOCK:(a+1)*BLOCK] = distractor
            scan[b*BLOCK:(b+1)*BLOCK] = sum(LABELS)-distractor
            stop = cuts[batch]
            scan[stop-2:stop+1] = [q,193,labels[batch,p]]
    return {"images":images,"labels":labels,"cuts":cuts,"is_long":mode,"records":records,"templates":templates}


def check_examples(data,case=None):
    images,labels,cuts,records = (data[k] for k in ("images","labels","cuts","records"))
    if len(set(data["templates"]))!=len(images):
        raise ValueError("Repeated independent texture templates")
    for rgb, label, stop, (q,d,a,b), long in zip(images,labels,cuts,records,data["is_long"],strict=True):
        old = (stop//BLOCK-1)*BLOCK
        if (set(label)!=set(LABELS) or not np.array_equal(rgb[0,old:stop],rgb[1,old:stop])
                or not np.array_equal(rgb[:,stop],label) or (q+1)*BLOCK>old
                or sorted((int(rgb[0,a*BLOCK]),int(rgb[0,b*BLOCK])))!=list(LABELS)):
            raise ValueError("Counterfactual template, source or suffix contract failed")
        changed = np.flatnonzero(rgb[0]!=rgb[1])
        expected = sorted([*range(q*BLOCK,(q+1)*BLOCK),*range(d*BLOCK,(d+1)*BLOCK),stop])
        if changed.tolist()!=expected:
            raise ValueError("Counterfactual twins differ outside the signal and hidden byte")
        gray = np.where(label==LABELS[0],80,176) if case=="lower-contrast" else label
        if (rgb[:,stop-2]!=q).any() or (rgb[:,stop-1]!=193).any() or (rgb[:,q*BLOCK]!=gray).any():
            raise ValueError("Visible query does not determine the registered target")
        gap = stop-(q+1)*BLOCK
        short_range = 120<=gap<192 if case=="address-shift" else 24<=gap<144
        if (long and gap<768) or (not long and not short_range):
            raise ValueError("An address falls outside its declared distance")


def selected(data, condition):
    images = data["images"].copy()
    cuts = np.repeat(data["cuts"],2)
    flat = images.reshape(-1,vq.GRID)
    for rgb, (q,d,a,b) in zip(images,data["records"],strict=True):
        if condition=="mask":
            rgb[:,q*BLOCK:(q+1)*BLOCK] = 128
            rgb[:,d*BLOCK:(d+1)*BLOCK] = 128
        elif condition in {"swap","irrelevant"}:
            one,two = (q,d) if condition=="swap" else (a,b)
            first,second = slice(one*BLOCK,(one+1)*BLOCK),slice(two*BLOCK,(two+1)*BLOCK)
            rgb[:,first],rgb[:,second] = rgb[:,second].copy(),rgb[:,first].copy()
    return flat,cuts


def raw_tokens(images,cuts,condition):
    return [row[(int(cut)//BLOCK-1)*BLOCK if condition=="tail" else 0:cut].astype(np.uint16)
            for row,cut in zip(images,cuts,strict=True)]


def codec_tables(arm,source):
    if arm=="predictor":
        settings = ar.read_json(PREDICTOR_RUN/"protocol.json")
        ar.verify(PREDICTOR_RUN,"predictor-bpe.json",settings)
        return predictor.encoding("predictor",PREDICTOR_RUN,source)
    book,tokenizer,remap,decoder = tail.residual_tools(source)
    return tokenizer,remap,decoder.residuals,book,decoder


def vq_tokens(images,cuts,tables):
    tokenizer,remap,_,book,decoder = tables
    blocks = images.reshape(-1,vq.GRID//BLOCK,BLOCK)
    codes = vq.nearest(blocks,book)
    bank = vq.block_stream(codes,blocks-book[codes],"vq-bpe",tokenizer,remap)
    output = []
    for i,(scan,cut) in enumerate(zip(images,cuts,strict=True)):
        old = max(int(cut)//BLOCK-1,0)
        start = i*(vq.GRID//BLOCK)
        packets = bank[start:start+old]
        coded = np.concatenate(packets,dtype=np.uint16) if packets else np.empty(0,dtype=np.uint16)
        original = scan[old*BLOCK:cut]
        if decoder.decode(coded)+bytes(original)!=bytes(scan[:cut]):
            raise ValueError("The fixed VQ vocabulary did not recover its original prefix")
        output.append(np.concatenate((coded,original),dtype=np.uint16))
    return output


def coded_tokens(images,cuts,arm,condition,source):
    if arm==RAW or condition=="tail":
        return raw_tokens(images,cuts,condition)
    tables = codec_tables(arm,source)
    if arm=="vq":
        return vq_tokens(images,cuts,tables)
    meta = {"rows":np.arange(len(images)), "cuts":cuts}
    tokens, _ = predictor.token_inputs(images,predictor.transform(images),meta,tables)
    for scan,cut,ids in zip(images,cuts,tokens,strict=True):
        if predictor.inverse_ids(ids,tables[2])!=bytes(scan[:cut]):
            raise ValueError("The fixed predictor vocabulary did not recover its original prefix")
    return tokens


def pack(run, role, arm, condition, tokens, data):
    ids,lengths = vq.allocate(tokens)
    out = run/f"{role}-{arm}-{condition}.npz"
    if out.exists():
        raise FileExistsError(out)
    np.savez_compressed(out,ids=ids,lengths=lengths,labels=data["labels"].ravel(),
                        groups=np.repeat(np.arange(len(data["cuts"])),2),is_long=np.repeat(data["is_long"],2))
    vq.event("vq_long_history.packed",arm=arm,role=role,condition=condition,targets=len(tokens),
             padded=int(lengths.reshape(-1,vq.BATCH).max(axis=1).sum())*vq.BATCH)


def prepare(run):
    vq.event("vq_long_history.prepare_started")
    run.mkdir(exist_ok=True)
    if (run/"protocol.json").exists():
        raise FileExistsError(run/"protocol.json")
    templates = set()
    for role, (count,seed) in ROLES.items():
        data = examples(count,seed)
        check_examples(data)
        if templates.intersection(data["templates"]):
            raise ValueError("A generated template crosses roles")
        templates.update(data["templates"])
        np.savez_compressed(run/f"{role}-observed-source.npz",**data)
        if role=="compare":
            continue
        for condition in ("full",) if role=="fit" else CONDITIONS:
            images,cuts = selected(data,condition)
            tokens = raw_tokens(images,cuts,condition)
            pack(run,role,RAW,condition,tokens,data)
    schedule = np.random.default_rng(291164).integers(0,2*ROLES["fit"][0],size=(STEPS,vq.BATCH))
    np.save(run/"training-order.npy",schedule,allow_pickle=False)
    ar.save_json(run/"protocol.json",{"roles":ROLES,"labels":LABELS,"steps":STEPS,"batch_size":vq.BATCH,
        "scored_template_count":len(templates),"sha256":{f.name:ar.digest_file(f) for f in run.glob("*.np*")}})
    vq.event("vq_long_history.prepared",templates=len(templates))


def compressed(run):
    if not ar.read_json(run/"gate.json")["passed"]:
        raise ValueError("No codec comparison before the real raw capability gate")
    vq.event("vq_long_history.compressed_started")
    source = tail.source_settings()
    config = ar.read_json(run/"protocol.json")
    for role in ("fit","compare"):
        file = ar.verify(run,f"{role}-observed-source.npz",config)
        with np.load(file,allow_pickle=False) as readback:
            data = {key:readback[key] for key in readback.files}
        check_examples(data)
        arms = ARMS if role=="compare" else ARMS[1:]
        for condition in CONDITIONS if role=="compare" else ("full",):
            images,cuts = selected(data,condition)
            for arm in arms:
                tokens = coded_tokens(images,cuts,arm,condition,source)
                if condition=="full":
                    changed = images[:24].copy()
                    for row,cut in zip(changed,cuts[:24],strict=True):
                        row[cut:] ^= 255
                    check = coded_tokens(changed,cuts[:24],arm,condition,source)
                    if any(not np.array_equal(a,b) for a,b in zip(tokens[:24],check,strict=True)):
                        raise ValueError("The position or representation of a target leaks from its future")
                pack(run,role,arm,condition,tokens,data)
    vq.event("vq_long_history.compressed_complete")


class AddressAttention(nn.Module):
    """Soft content readout, conditioned on an address in the observed original bytes."""

    def __init__(self, widths, use_prior=True):
        super().__init__()
        self.register_buffer("widths",torch.as_tensor(widths,dtype=torch.int64),persistent=False)
        self.embedding = nn.Embedding(vq.PAD+1,HIDDEN,padding_idx=vq.PAD)
        self.relative = nn.Embedding(65,HIDDEN)
        self.score = nn.Linear(HIDDEN,1,bias=False)
        self.head = nn.Sequential(nn.Linear(HIDDEN,HIDDEN),nn.GELU(),nn.Linear(HIDDEN,vq.BYTE_CLASSES))
        self.distance_weight = .25 if use_prior else 0.

    def forward(self, ids, lengths):
        rows = torch.arange(len(ids))
        # Addresses themselves are the penultimate visible original input byte.
        query = ids[rows,lengths-2]*BLOCK
        spans = self.widths[ids]
        end = spans.cumsum(dim=1)
        start = end-spans
        relative = (end-query[:,None]).clamp(-32,32)+32
        gap = torch.maximum(query[:,None]-BLOCK-end,start-query[:,None]-BLOCK).clamp_min(0)
        h = self.embedding(ids)+self.relative(relative)
        attention = self.score(h).squeeze(-1)-gap*self.distance_weight
        valid = (ids!=vq.PAD)&(ids!=vq.BOS)
        attention = attention.masked_fill(~valid,-1e9).softmax(dim=1)
        pooled = torch.bmm(attention[:,None,:],h).squeeze(1)
        return self.head(pooled)


def word_widths(arm):
    widths = np.zeros(vq.PAD+1,dtype=np.int64)
    widths[:256] = 1
    if arm==RAW:
        return widths
    source = tail.source_settings()
    words = codec_tables(arm,source)[2]
    for token, value in words.items():
        widths[token] = len(value)
    return widths


def model_for(arch,arm):
    return ar.PixelGru() if arch in {"gru","local-gru"} else AddressAttention(word_widths(arm),use_prior=arch=="attention")


def load_pack(run,role,arm,condition):
    with np.load(run/f"{role}-{arm}-{condition}.npz",allow_pickle=False) as data:
        return {key:data[key] for key in data.files}


def tensor_batch(pack_data, batch):
    rows = np.asarray(batch)
    sizes = pack_data["lengths"][rows].astype(np.int64)
    ids = pack_data["ids"][rows,:int(sizes.max())].astype(np.int64)
    labels = pack_data["labels"][rows].astype(np.int64)
    if (ids[:,0]!=vq.BOS).any() or not (ids[np.arange(len(ids)),sizes-1]==193).all():
        raise ValueError("The actual tensor does not end at the known observed marker")
    return torch.from_numpy(ids),torch.from_numpy(sizes),torch.from_numpy(labels)


def fit(run, arch, arm, seed):
    if arm!=RAW and not ar.read_json(run/"gate.json")["passed"]:
        raise ValueError("Original-byte learned history capability has not passed")
    torch.manual_seed(seed)
    model = model_for(arch,arm)
    out = run/f"{arch}-{arm}-{seed}"
    out.mkdir()
    torch.save(model.state_dict(),out/"checkpoint-0.pt")
    optimizer = torch.optim.Adam(model.parameters(),lr=.001)
    data = load_pack(run,"local-fit" if arch=="local-gru" else "fit",arm,"full")
    config = ar.read_json(run/"protocol.json")
    order = np.load(ar.verify(run,"training-order.npy",config),allow_pickle=False)
    if order.shape!=(STEPS,vq.BATCH):
        raise ValueError("The shared optimizer schedule changed")
    blocks = []
    vq.event("vq_long_history.fit_started",arch=arch,arm=arm,seed=seed)
    for block in range(4):
        started = time.perf_counter()
        positions, effective = 0,0
        for rows in order[block*250:(block+1)*250]:
            ids,lens,labels = tensor_batch(data,rows)
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(ids,lens),labels)
            loss.backward()
            optimizer.step()
            positions += ids.numel()
            effective += int(lens.sum())
        step = CHECKS[block+1]
        receipt = {"step":step,"seconds":time.perf_counter()-started,
                   "padded":positions,"effective":effective,"ending_nll":float(loss.detach())}
        blocks.append(receipt)
        torch.save(model.state_dict(),out/f"checkpoint-{step}.pt")
        vq.event("vq_long_history.updates",arch=arch,arm=arm,seed=seed,**receipt)
    ar.save_json(out/"fit.json",{"blocks":blocks,"updates":STEPS,"batch_size":vq.BATCH,
                                "parameters":sum(x.numel() for x in model.parameters())})
    vq.event("vq_long_history.fit_complete",arch=arch,arm=arm,seed=seed)


def checkpoint(run,arch,arm,seed,step=STEPS):
    model = model_for(arch,arm)
    file = run/f"{arch}-{arm}-{seed}"/f"checkpoint-{step}.pt"
    model.load_state_dict(torch.load(file,weights_only=True,map_location="cpu"))
    return model.eval()


@torch.inference_mode()
def evaluate(run,role,arch,arm,seed,conditions=CONDITIONS,step=STEPS):
    model = checkpoint(run,arch,arm,seed,step)
    vq.event("vq_long_history.evaluate_started",role=role,arch=arch,arm=arm,seed=seed,step=step)
    for condition in conditions:
        pack_data = load_pack(run,role,arm,condition)
        outputs, shapes = [],[]
        for first in range(0,len(pack_data["labels"]),vq.BATCH):
            rows = np.arange(first,min(first+vq.BATCH,len(pack_data["labels"])))
            ids,lengths,labels = tensor_batch(pack_data,rows)
            outputs.append(model(ids,lengths).numpy())
            shapes.append(ids.shape)
        logits = np.concatenate(outputs)
        if not np.isfinite(logits).all():
            raise ValueError("A scoring run produced a nonfinite probability")
        np.savez_compressed(score_path(run,role,arch,arm,seed,condition,step),logits=logits,
                            batch_shapes=np.array(shapes),**{k:pack_data[k] for k in ("labels","groups","is_long","lengths")})
    vq.event("vq_long_history.evaluate_complete",role=role,arch=arch,arm=arm,seed=seed,step=step)


def score_path(run,role,arch,arm,seed,condition,step=STEPS):
    return run/f"score-{role}-{arch}-{arm}-{seed}-{step}-{condition}.npz"


def score_data(path):
    with np.load(path,allow_pickle=False) as data:
        values = dict(data)
    values["loss"] = ar.nll(values["logits"],values["labels"])
    values["predicted"] = values["logits"].argmax(axis=1)
    expected = values["lengths"].reshape(-1,vq.BATCH).max(axis=1)
    if (not np.array_equal(values["batch_shapes"][:,1],expected)
            or not (values["batch_shapes"][:,0]==vq.BATCH).all()
            or not np.array_equal(values["groups"],np.repeat(np.arange(len(values["loss"])//2),2))):
        raise ValueError("The saved model tensors changed the paired batches")
    return values


def witness_baselines(values):
    for condition in ("tail","mask"):
        result = values[condition]
        logits = result["logits"].reshape(-1,2,vq.BYTE_CLASSES)
        if not np.allclose(logits[:,0],logits[:,1],rtol=0,atol=2e-6):
            raise ValueError("An uninformative identical-pair input generated unequal predictions")
        if (result["loss"].reshape(-1,2).mean(axis=1)<np.log(2)-1e-6).any():
            raise ValueError("Prediction on identical observable inputs beats the balanced binary bound")


def effect(delta, strata):
    result = ar.paired_intervals(delta,strata)
    result["one_sided_lower_95"] = -ar.paired_intervals(-delta,strata)["one_sided_upper_95"]
    return result


def condition_report(values):
    established = values["full"]
    witness_baselines(values)
    result = {}
    for dep in (0,1):
        name = "long" if dep else "short"
        use = established["is_long"]==dep
        groups = len(established["loss"][use])//2
        result[name] = {}
        for condition, row in values.items():
            for field in ("labels","groups","is_long"):
                if not np.array_equal(row[field],established[field]):
                    raise ValueError("A diagnostic changes the fixed raw target")
            labels = row["labels"][use].reshape(-1,2)
            predictions = row["predicted"][use].reshape(-1,2)
            losses = row["loss"][use].reshape(-1,2)
            differences = (row["loss"][use]-established["loss"][use]).reshape(-1,2).mean(axis=1)
            result[name][condition] = {"groups":groups,"nll":float(losses.mean()),
                "accuracy":float((predictions==labels).mean()),
                "pair_accuracy":float((predictions==labels).all(axis=1).mean()),
                "swap_follows_accuracy":float((predictions==labels[:,::-1]).mean()),
                "delta_to_full":effect(differences,np.zeros(groups,dtype=int)),
                "equal_input_length_pairs":int((np.diff(row["lengths"][use].reshape(-1,2),axis=1)==0).sum())}
    return result


def read_scores(run,role,arch,arm,seed,step=STEPS):
    return {name:score_data(score_path(run,role,arch,arm,seed,name,step)) for name in CONDITIONS}


def capability(run, arch, seed):
    results = condition_report(read_scores(run,"gate",arch,RAW,seed))
    long = results["long"]
    lower,upper = long["irrelevant"]["delta_to_full"]["two_sided_95"]
    checks = {"short_pair":results["short"]["full"]["pair_accuracy"]>=.8,
              "long_pair":long["full"]["pair_accuracy"]>=.8,
              **{f"{name}_damage":long[name]["delta_to_full"]["one_sided_lower_95"]>.2
                 for name in ("tail","swap","mask")},
              "follows_swapped_value":long["swap"]["swap_follows_accuracy"]>=.8,
              "irrelevant_equivalence":-.10<=lower<=upper<=.10}
    passed = all(checks.values())
    file = "gate.json" if arch=="attention" else f"{arch}-gate-{seed}.json"
    ar.save_json(run/file,{"arch":arch,"seed":seed,"passed":passed,"checks":checks,"panels":results})
    vq.event("vq_long_history.capability",arch=arch,seed=seed,passed=passed,checks=checks)


def length_only(run,arm,comparison):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    with np.load(run/"fit-observed-source.npz",allow_pickle=False) as f, np.load(
            run/"compare-observed-source.npz",allow_pickle=False) as c:
        fit_meta = dict(f)
        compare_meta = dict(c)
    fitting = load_pack(run,"fit",arm,"full")

    def features(lengths, meta):
        return np.column_stack((lengths, np.repeat(meta["cuts"],2), np.repeat(meta["records"][:,0],2),
                                np.repeat(meta["is_long"],2), np.repeat(lengths.reshape(-1,vq.BATCH).max(axis=1),vq.BATCH)))

    model = make_pipeline(StandardScaler(),LogisticRegression(max_iter=200))
    model.fit(features(fitting["lengths"],fit_meta),fitting["labels"])
    values = model.predict(features(comparison["lengths"],compare_meta))
    true = comparison["labels"]
    return {"accuracy":float((values==true).mean()),"pair_accuracy":float((values==true).reshape(-1,2).all(axis=1).mean())}


def comparison(run):
    output = {}
    for seed in SEEDS:
        scores = {arm:read_scores(run,"compare","attention",arm,seed) for arm in ARMS[1:]}
        first, second = (scores[arm]["full"] for arm in ARMS[1:])
        for field in ("labels","groups","is_long"):
            if not np.array_equal(first[field],second[field]):
                raise ValueError("The compared codec arms predict different original targets")
        both = {arm:condition_report(values) for arm,values in scores.items()}
        pairs = {}
        for dep in (0,1):
            take = first["is_long"]==dep
            rows = (first["loss"][take]-second["loss"][take]).reshape(-1,2).mean(axis=1)
            matched = np.ones(len(rows),dtype=bool)
            for source in (first,second):
                lengths = source["lengths"][take].reshape(-1,2)
                matched &= lengths[:,0]==lengths[:,1]
            name = "long" if dep else "short"
            pairs[name] = {"groups":len(rows),"nll_predictor_minus_vq":effect(rows,np.zeros(len(rows),dtype=int)),
                "matched_length_groups":int(matched.sum()),
                "matched_length_effect":effect(rows[matched],np.zeros(int(matched.sum()),dtype=int))
                                       if matched.sum()>=16 else None}
        output[seed] = {"arm_panels":both,"paired":pairs,
                         "positions":{arm:int(np.prod(score["full"]["batch_shapes"],axis=1).sum())
                                      for arm,score in scores.items()},
                         "length_only":{arm:length_only(run,arm,score["full"]) for arm,score in scores.items()}}
    ar.save_json(run/"report-comparison.json",output)
    vq.event("vq_long_history.compared",seeds=SEEDS)


def prepare_stress(run):
    source = tail.source_settings()
    config = ar.read_json(run/"protocol.json")
    if not ar.read_json(run/"gate.json")["passed"]:
        raise ValueError("Stress applies only after the recorded positive gate")
    vq.event("vq_long_history.stress_prepare_started")
    seen = set()
    for known in ROLES:
        with np.load(ar.verify(run,f"{known}-observed-source.npz",config),allow_pickle=False) as data:
            seen.update(data["templates"])
    for role,(count,seed) in STRESS.items():
        data = examples(count,seed,role)
        check_examples(data,role)
        if seen.intersection(data["templates"]):
            raise ValueError("A stress template is already used by another role")
        seen.update(data["templates"])
        np.savez_compressed(run/f"{role}-observed-source.npz",**data)
        for condition in CONDITIONS:
            images,cuts = selected(data,condition)
            for arm in ARMS:
                tokens = coded_tokens(images,cuts,arm,condition,source)
                pack(run,role,arm,condition,tokens,data)
    vq.event("vq_long_history.stress_prepare_complete",roles=list(STRESS))


def report_stress(run):
    results = {}
    for role in STRESS:
        results[role] = {}
        for arm in ARMS:
            seeds = (291150,) if arm==RAW else SEEDS
            results[role][arm] = {seed:condition_report(read_scores(run,role,"attention",arm,seed))
                                  for seed in seeds}
    ar.save_json(run/"report-stress.json",results)
    vq.event("vq_long_history.stress_reported",roles=list(STRESS))


def prepare_local(run):
    prior = ar.read_json(run/"gru-gate-291150.json")
    if prior["checks"]["short_pair"] or prior["checks"]["long_pair"]:
        raise ValueError("The registered nearest-record calibration only follows both GRU misses")
    config = ar.read_json(run/"protocol.json")
    vq.event("vq_long_history.local_prepare_started")
    for role in ("fit","gate"):
        source = ar.verify(run,f"{role}-observed-source.npz",config)
        with np.load(source,allow_pickle=False) as f:
            data = {key:f[key] for key in f.files}
        for images, stop, records in zip(data["images"],data["cuts"],data["records"],strict=True):
            use = stop//BLOCK-1
            before = use-1
            for old, new in zip(records[:2],(use,before),strict=True):
                a,b = slice(old*BLOCK,(old+1)*BLOCK),slice(new*BLOCK,(new+1)*BLOCK)
                images[:,a],images[:,b] = images[:,b].copy(),images[:,a].copy()
            images[:,stop-2] = use
            records[:2] = use,before
        np.savez_compressed(run/f"local-{role}-observed-source.npz",**data)
        for condition in ("full",) if role=="fit" else ("full","mask"):
            pixels,cuts = selected(data,condition)
            pack(run,f"local-{role}",RAW,condition,raw_tokens(pixels,cuts,condition),data)
    vq.event("vq_long_history.local_prepare_complete")


def report_local(run):
    def read(condition):
        return score_data(score_path(run,"local-gate","local-gru",RAW,291150,condition))
    full, masked = read("full"),read("mask")
    differences = (masked["loss"]-full["loss"]).reshape(-1,2).mean(axis=1)
    marks = full["is_long"].reshape(-1,2)[:,0]
    report = {name:{"nll":float(entry["loss"].mean()),
        "pair_accuracy":float((entry["predicted"]==entry["labels"]).reshape(-1,2).all(axis=1).mean())}
        for name,entry in (("full",full),("mask",masked))}
    report["difference"] = effect(differences,marks)
    result = masked["logits"].reshape(-1,2,vq.BYTE_CLASSES)
    if not np.allclose(result[:,0],result[:,1],rtol=0,atol=2e-6):
        raise ValueError("Matched local masks differ past the likelihood head")
    ar.save_json(run/"report-local.json",report)
    vq.event("vq_long_history.local_reported",**report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("prepare","fit","evaluate","gate","compressed","compare",
                                          "stress-prepare","stress-report","local-prepare","local-report"))
    parser.add_argument("--run",type=Path,required=True)
    parser.add_argument("--arch",choices=ARCHES)
    parser.add_argument("--arm",choices=ARMS)
    parser.add_argument("--seed",type=int,choices=SEEDS)
    parser.add_argument("--role",choices=("gate","compare","local-gate",*STRESS))
    parser.add_argument("--conditions",nargs="+",choices=CONDITIONS)
    parser.add_argument("--step",type=int,choices=CHECKS,default=STEPS)
    args = parser.parse_args()
    rep.configure_cpu()
    if args.action=="prepare":
        prepare(args.run)
    elif args.action=="fit" and args.arch and args.arm and args.seed:
        fit(args.run,args.arch,args.arm,args.seed)
    elif args.action=="evaluate" and args.role and args.arch and args.arm and args.seed:
        evaluate(args.run,args.role,args.arch,args.arm,args.seed,args.conditions or CONDITIONS,args.step)
    elif args.action=="gate" and args.arch and args.seed:
        capability(args.run,args.arch,args.seed)
    elif args.action=="compressed":
        compressed(args.run)
    elif args.action=="compare":
        comparison(args.run)
    elif args.action=="stress-prepare":
        prepare_stress(args.run)
    elif args.action=="stress-report":
        report_stress(args.run)
    elif args.action=="local-prepare":
        prepare_local(args.run)
    elif args.action=="local-report":
        report_local(args.run)
    else:
        parser.error("fit requires --arch, --arm and --seed. evaluate adds --role. gate requires --arch and --seed.")


if __name__=="__main__":
    main()
