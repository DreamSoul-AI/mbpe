"""Cross BPE-80 and raw bytes with one additional 24-channel residual convolution."""

from argparse import ArgumentParser
from contextlib import nullcontext
from io import BytesIO
from itertools import islice
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import psutil
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F
from torch.utils.flop_counter import FlopCounterMode

import cifar10_fm_exact_dispatch as exact_request
import cifar10_fm_med_bpe_budget as PAIR
import cifar10_fm_width_factor as common
from rust_bpe_bytes import decode_rows


ROOT = Path("tmp/2026-12-11-cifar-depth-factor")
PREVIOUS = PAIR.ROOT/"run-r01"
SEED, N, BUDGET, DRAWS = 291203, 12, 2**36, 1999
flow, pilot = PAIR.flow, PAIR.flow.pilot
ARMS = ("raw0","bpe0","raw1","bpe1")
CLASSES = {"raw":256,"bpe":1280}
DIFF = {"shallow_bpe_minus_raw":(-1,1,0,0),"deep_bpe_minus_raw":(0,0,-1,1),
        "raw_depth":(-1,0,1,0),"bpe_depth":(0,-1,0,1),"interaction":(1,-1,-1,1)}


class DeepEndpoint(PAIR.NATIVE_ENDPOINT):
    def __init__(self, shallow):
        super().__init__(shallow.head.out_channels)
        self.extra = nn.Conv1d(pilot.WIDTH,pilot.WIDTH,3,padding=1)
        nn.init.zeros_(self.extra.weight)
        nn.init.zeros_(self.extra.bias)
        state = self.load_state_dict(shallow.state_dict(),strict=False)
        assert state.missing_keys == ["extra.weight","extra.bias"] and not state.unexpected_keys

    def hidden(self,state,time,active):
        h = super().hidden(state,time,active)
        return h+F.silu(self.extra(h))*active[:,None,:]


def initial(arm):
    torch.manual_seed(SEED)
    return PAIR.NATIVE_ENDPOINT(256) if arm == "raw" else PAIR.init(SEED)


def layers(model):
    named = {"input":model.input,"body":model.body}
    if isinstance(model,DeepEndpoint):
        named["extra"] = model.extra
    return named | {"head":model.head}


def layer_terms(shapes, weights):
    terms = {}
    previous = None
    for name,(inputs,outputs) in shapes.items():
        batch,dim,width = inputs
        co,ci,kernel = weights[name]
        assert dim == ci and outputs == [batch,co,width] and (previous is None or inputs == previous)
        forward = 2*batch*width*co*ci*kernel
        terms[name] = {part:forward for part in ("forward","input_grad","weight_grad")}
        previous = outputs
    return terms


def plan(rows, model):
    named = layers(model)
    weight = {k:p.weight.numel() for k,p in named.items()}
    budget = flow.CompleteBudget(BUDGET)
    for pair in PAIR.base.batches(SEED,len(rows)):
        width = max(len(rows[i]) for i in pair)
        work = 12*width*sum(weight.values())
        if not budget.fits_closer(work):
            break
        budget.commit(work)
    budget.check()
    return {"steps":budget.steps,"work":budget.total,"next_work":work,"error_fraction":(budget.total-BUDGET)/BUDGET,
            "weight_shape":{k:list(p.weight.shape) for k,p in named.items()},
            "params":sum(p.numel() for p in model.parameters())}


def anchor_info(arm):
    if arm == "raw":
        return PAIR.LOW/"train"/f"{SEED}-raw.pt", PAIR.LOW/"samples"/f"{SEED}-raw.npz"
    return PREVIOUS/"train"/f"36-{SEED}-bpe.pt", PREVIOUS/"samples"/f"36-{SEED}-bpe.npz"


def bind_anchor(arm, rows, keys):
    ckpt,sample = anchor_info(arm)
    tr,gen = PAIR.read(ckpt.with_suffix(".json")),PAIR.read(sample.with_suffix(".json"))
    checkpoint_sha,sample_sha = PAIR.sha(ckpt),PAIR.sha(sample)
    assert tr["checkpoint_sha256"] == checkpoint_sha and gen["seed"] == SEED and gen["steps"] == 16
    assert gen["attempted"] == N and len(gen["rows"]) == N
    if arm == "bpe":
        assert gen["sha256"] == sample_sha and gen["checkpoint_sha256"] == checkpoint_sha
        assert tr["fit_lock_sha256"] == PAIR.sha(PREVIOUS/"inputs-lock.json")
    else:
        assert gen["samples_sha256"] == sample_sha and gen["successes"] == N
    match = ("identity","flow_seed") if arm == "raw" else ("identity","flow_seed","bpe_length","constraint_seed")
    assert all(row["failure"] is None and all(row[k] == key[k] for k in match)
               for key,row in zip(keys,gen["rows"],strict=True))
    state = torch.load(ckpt,map_location="cpu",weights_only=True)
    shallow = initial(arm)
    assert state["initial"] == flow.overlay(shallow) and state["seed"] == SEED and state["device"] == "cpu"
    assert all(state["model"][k].dtype == torch.float32 and state["model"][k].shape == v.shape
               for k,v in shallow.state_dict().items())
    assert PAIR.old_high.same_trace(state["trace"],tr["trace"])
    work,rng = PAIR.trace_check(state["trace"],SEED,rows,CLASSES[arm])
    stop = plan(rows,shallow)
    assert len(state["trace"]) == stop["steps"] and work == stop["work"] == state["total"]
    assert torch.equal(state["rng"],rng) and {int(s["step"]) for s in state["optimizer"]["state"].values()} == {stop["steps"]}
    return {"checkpoint":str(ckpt),"checkpoint_sha256":checkpoint_sha,"sample":str(sample),"sample_sha256":sample_sha,
            "overlay_sha256":state["initial"],"plan":stop}


def bytes_from_ids(arm,ids,words,codec):
    if arm == "bpe":
        scan = pilot.pixel_rows(words,ids)
        np.testing.assert_array_equal(scan,decode_rows(codec[0],[codec[2][ids]],3072,256)[0])
    else:
        assert ids.shape == (3072,) and int(ids.min()) >= 0 and int(ids.max()) < 256
        scan = ids.astype(np.uint8)
    assert scan.size == 3072
    return scan


def compare_codec(streams,words,codec):
    receipt = {}
    for role in ("fit","dev"):
        raw,bpe = streams[role,"raw"], streams[role,"bpe"]
        unpacked = decode_rows(codec[0],[codec[2][ids] for ids in bpe],3072,256)
        np.testing.assert_array_equal(unpacked,np.stack(raw))
        for seq,pixels in zip(bpe,raw,strict=True):
            np.testing.assert_array_equal(pilot.pixel_rows(words,seq),pixels)
        receipt[role] = {"images":len(raw),"source_bytes":sum(map(len,raw)),"tokens":sum(map(len,bpe))}
    return receipt


def freeze(out):
    common.W.memory()
    words,codec,streams,_,authority = PAIR.tables()
    prior = PAIR.read(PREVIOUS/"inputs-lock.json")
    assert prior["fit"] == authority["fit"] and prior["ref"] == authority["reference"]
    assert not authority["formal_data_read"] and not prior["formal_read"]
    keys = prior["identities"]
    assert len(keys) == N and [{k:r[k] for k in ("identity","flow_seed")} for r in keys] == authority["identity"]
    fit_bpe = streams["fit","bpe"]
    expected_lengths = np.random.default_rng(291210380).choice(list(map(len,fit_bpe)),size=N).tolist()
    assert [k["bpe_length"] for k in keys] == expected_lengths and [k["constraint_seed"] for k in keys] == list(range(386000100,386000100+N))
    asset = PAIR.base.metric.cover.ASSET
    assert all(PAIR.sha(asset/p) == d for p,d in prior["feature_assets"].items())
    anchors = {a:bind_anchor(a,streams["fit",a],keys) for a in CLASSES}
    assert len({a["overlay_sha256"] for a in anchors.values()}) == 1
    estimates = {a:plan(streams["fit",a],DeepEndpoint(initial(a))) for a in CLASSES}
    assert all(estimates[a]["steps"] < anchors[a]["plan"]["steps"] for a in CLASSES)
    sources = [Path(__file__),Path(PAIR.__file__),Path(flow.__file__),Path(exact_request.__file__),Path(common.bands.__file__),
               Path(exact_request.exact.__file__),Path(PAIR.base.shards.__file__),ROOT/"protocol.md",PAIR.WORDS,
               PAIR.LOW/"inputs.npz",PAIR.LOW/"protocol.json",PREVIOUS/"inputs-lock.json"]
    for a in anchors.values():
        sources.extend(p for kind in ("checkpoint","sample") for p in (Path(a[kind]),Path(a[kind]).with_suffix(".json")))
    out.mkdir(exist_ok=False)
    PAIR.save(out/"frozen.json",{"seed":SEED,"budget":BUDGET,"at":common.now(),"anchors":anchors,"deep_plan":estimates,
              "assets":{str(p):PAIR.sha(p) for p in sources},"identities":keys,"fit":prior["fit"],"dev":prior["ref"],
              "feature_assets":prior["feature_assets"],"labels":authority["labels"],"codec":compare_codec(streams,words,codec),
              "formal_or_sealed_read":False})
    print("deep planned",estimates,flush=True)


def lock_at(out):
    f = PAIR.read(out/"frozen.json")
    assert f["seed"] == SEED and f["budget"] == BUDGET and not f["formal_or_sealed_read"]
    assert all(PAIR.sha(Path(p)) == h for p,h in f["assets"].items())
    return f


def batch_from(rows,indices,classes,i):
    lens = [len(rows[b]) for b in indices]
    y = torch.full((2,max(lens)),-100)
    for row,b in enumerate(indices):
        y[row,:lens[row]] = torch.as_tensor(rows[b],dtype=torch.long)
    rng = torch.Generator().manual_seed(PAIR.old_high.noise_seed(SEED,i))
    time = torch.rand(2,generator=rng)
    x = pilot.transition(y,time,classes,rng)
    return x,time,y,lens,rng


def one_training(model, rows, arm, *, limit=None, measure=False):
    named = layers(model)
    shapes = {}
    weights = {name:tuple(conv.weight.shape) for name,conv in named.items()}
    hooks = [conv.register_forward_hook(
        lambda _,inputs,outputs,k=name: shapes.update({k:(list(inputs[0].shape),list(outputs.shape))}))
        for name,conv in named.items()]
    trace,budget = [],flow.CompleteBudget(BUDGET)
    opt = torch.optim.AdamW(model.parameters(),lr=.001)
    phases = PAIR.base.batches(SEED,len(rows))
    first_counter = None
    started = perf_counter()
    try:
        for i,indices in enumerate(islice(phases,limit) if limit is not None else phases):
            if i%20==0:
                common.W.memory()
            width = max(len(rows[j]) for j in indices)
            expected = {k:12*width*p.weight.numel() for k,p in named.items()}
            work = sum(expected.values())
            if not budget.fits_closer(work):
                break
            x,time,y,lens,rng = batch_from(rows,indices,CLASSES[arm],i)
            shapes.clear()
            counter = FlopCounterMode(display=False) if (measure and i == 0) else nullcontext()
            with counter:
                logits = model(x,time,y!=-100)
                loss = F.cross_entropy(logits,y)
                assert torch.isfinite(loss)
                opt.zero_grad(set_to_none=True)
                loss.backward()
            extra_gradient = None
            if measure and i==0:
                first_counter = int(counter.get_total_flops())
                assert first_counter == work
                extra_gradient = float(model.extra.weight.grad.norm())
                assert extra_gradient > 0
            opt.step()
            assert list(shapes) == list(named)
            terms = layer_terms(shapes,weights)
            assert {k:sum(parts.values()) for k,parts in terms.items()} == expected
            budget.commit(work)
            trace.append({"fit_indices":list(indices),"active_lengths":lens,"conv_shapes":list(shapes.values()),
                          "logit_values":logits.numel(),"conv_train_flop":expected,"conv_flop_terms":terms,
                          "cumulative_conv_flop":budget.total,"loss":float(loss.detach()),"noise_seed":PAIR.old_high.noise_seed(SEED,i),
                          "noise_times":time.tolist(),"noisy_input_sha256":common.W.digest_tensor(x),"extra_gradient_norm":extra_gradient})
    finally:
        for hook in hooks:
            hook.remove()
    if limit is None:
        budget.check()
    return {"trace":trace,"total":budget.total,"seconds":perf_counter()-started,"model":model.state_dict(),
            "optimizer":opt.state_dict(),"rng":rng.get_state(),"device":"cpu","seed":SEED,"first_aten_flop":first_counter}


def compare_state(x,y):
    if isinstance(x,torch.Tensor):
        assert torch.equal(x,y)
    elif isinstance(x,dict):
        assert x.keys() == y.keys()
        for key in x:
            compare_state(x[key],y[key])
    elif isinstance(x,(tuple,list)):
        assert len(x) == len(y)
        for a,b in zip(x,y,strict=True):
            compare_state(a,b)
    else:
        assert x == y


def admission(arm, rows):
    shallow = initial(arm)
    deep = DeepEndpoint(shallow)
    assert flow.overlay(shallow) == flow.overlay(deep)
    assert torch.count_nonzero(deep.extra.weight) == torch.count_nonzero(deep.extra.bias) == 0
    assert all(torch.equal(p,deep.state_dict()[name]) for name,p in shallow.state_dict().items())
    pair = next(PAIR.base.batches(SEED,len(rows)))
    x,time,y,_,_ = batch_from(rows,pair,CLASSES[arm],0)
    with torch.no_grad():
        digest = common.W.digest_tensor(shallow(x,time,y!=-100))
        assert digest == common.W.digest_tensor(deep(x,time,y!=-100))
    expected = {}
    with patch.object(flow.pilot,"Endpoint",return_value=initial(arm)) as factory:
        flow.train(rows,CLASSES[arm],CLASSES[arm],torch.device("cpu"),BUDGET,seed=SEED,capture=expected,
                   step_limit=2,schedule=map(np.asarray,PAIR.base.batches(SEED,len(rows))),
                   step_noise=lambda i:PAIR.old_high.noise_seed(SEED,i))
        factory.assert_called_once_with(CLASSES[arm])
    actual = one_training(initial(arm),rows,arm,limit=2)
    for key in ("model","optimizer","rng","total"):
        compare_state(actual[key],expected[key])
    for new,old in zip(actual["trace"],expected["trace"],strict=True):
        assert {key:new[key] for key in old} == old
    return {"shallow_parity_steps":2,"initial_logits_sha256":digest,"pad_positions":int((y==-100).sum()),
            "all_original_parameters_same":True,"zero_extra":True}


def train(out):
    binding = lock_at(out)
    _,_,streams,_,authority = PAIR.tables()
    assert authority["fit"] == binding["fit"] and authority["reference"] == binding["dev"]
    saved = {}
    folder = out/"train"
    folder.mkdir()
    for a in CLASSES:
        rows = streams["fit",a]
        check = admission(a,rows)
        deep = DeepEndpoint(initial(a))
        initial_hash = {k:common.W.digest_tensor(p) for k,p in deep.state_dict().items()}
        deep = one_training(deep,rows,a,measure=True)
        actual = binding["deep_plan"][a]
        assert (len(deep["trace"]),deep["total"]) == (actual["steps"],actual["work"])
        assert {int(s["step"]) for s in deep["optimizer"]["state"].values()} == {actual["steps"]}
        p = folder/f"{a}.pt"
        torch.save(deep,p)
        saved[a] = {k:v for k,v in deep.items() if k not in ("model","optimizer","rng")}
        saved[a].update(sha256=PAIR.sha(p),path=str(p),init_hashes=initial_hash,parity=check,
                        budget_next_work=actual["next_work"],formal_or_sealed_read=False)
        print("trained",a,actual["steps"],actual["work"],round(deep["seconds"],2),flush=True)
    for name in ("extra.weight","extra.bias","input.weight","input.bias","body.weight","body.bias"):
        assert len({r["init_hashes"][name] for r in saved.values()}) == 1
    PAIR.save(out/"training.json",saved)


def png_bytes(rgb):
    buf = BytesIO()
    Image.fromarray(rgb).save(buf,format="PNG")
    data = buf.getvalue()
    with Image.open(BytesIO(data)) as image:
        np.testing.assert_array_equal(np.asarray(image),rgb)
    return data


def store(folder,arm,i,rgb,ids,free,scan,png,logits=None):
    p = folder/f"{arm}-{i:02}"
    p.with_suffix(".png").write_bytes(png)
    arrays = {"rgb":rgb,"ids":ids,"free":free,"scan":scan}
    if logits is not None:
        arrays["terminal_logits"] = logits
    np.savez_compressed(p.with_suffix(".npz"),**arrays)
    return {"rgb_sha256":common.PANEL.digest(rgb),"ids_sha256":common.PANEL.digest(ids),
            "png_sha256":PAIR.sha(p.with_suffix(".png")),"stream_sha256":PAIR.sha(p.with_suffix(".npz"))}


def copy_anchor(binding,folder,arm,words,codec):
    path = Path(binding["anchors"][arm]["sample"])
    meta = PAIR.read(path.with_suffix(".json"))
    result = []
    target = arm+"0"
    with np.load(path,allow_pickle=False) as z:
        for i,key in enumerate(binding["identities"]):
            name = "rgb" if arm == "raw" else "bpe"
            source = meta["rows"][i]
            rgb,ids,free = (z[f"{field}_{i:02}"] for field in (name,"ids","free"))
            scan = bytes_from_ids(arm,ids,words,codec)
            expected = source["rgb_sha256"] if arm == "raw" else source["exact_sha256"]
            assert common.PANEL.digest(rgb) == expected and rgb.shape == (32,32,3) and rgb.dtype == np.uint8
            np.testing.assert_array_equal(scan,PAIR.med.scan(rgb))
            assert len(ids) == (3072 if arm == "raw" else key["bpe_length"])
            measure = store(folder,target,i,rgb,ids,free,scan,png_bytes(rgb))
            result.append(key | measure | {"steps":16,"source":"bound_archive","failure":None,"free_bytes":source["free_bytes"],
                         "negative_log_mass":source.get("negative_log_mass"),"historical_timing":source.get("timing",source.get("sampler_seconds"))})
    return result


def deeper_image(model,arm,key,words,codec,folder,i):
    if arm == "bpe":
        values,ids,free,rgb,png = exact_request.request(
            "bpe80",(model,words,codec[0],codec[2]),key,capture=True)
        logits = values.pop("scores")
        values.pop("dp")
    else:
        timer = perf_counter()
        times = {}
        status,ids,free,rgb = PAIR.base.shards.generate(model,PAIR.base.BYTE_WORDS,None,[key],timings=times)[0]
        if status["failure"] is not None:
            raise ValueError(status["failure"])
        png = png_bytes(rgb)
        values = status | times | {"steps":16,"wall_s":perf_counter()-timer}
        logits = None
    scan = bytes_from_ids(arm,ids,words,codec)
    np.testing.assert_array_equal(scan,PAIR.med.scan(rgb))
    measure = store(folder,arm+"1",i,rgb,ids,free,scan,png,logits)
    output_n = len(ids)
    paid = {name:16*2*output_n*conv.weight.numel() for name,conv in layers(model).items()}
    return key | values | measure | {"failure":None,"source":"live_cpu","forward_conv_flop":paid,
                                    "logit_values":16*output_n*CLASSES[arm]}


def generate(out):
    binding = lock_at(out)
    traces = PAIR.read(out/"training.json")
    words,codec,_,_,_ = PAIR.tables()
    folder = out/"samples"
    folder.mkdir()
    result = {a+"0":copy_anchor(binding,folder,a,words,codec) for a in CLASSES}
    models = {}
    for a in CLASSES:
        p = Path(traces[a]["path"])
        assert PAIR.sha(p) == traces[a]["sha256"]
        model = DeepEndpoint(initial(a))
        ckpt = torch.load(p,map_location="cpu",weights_only=True)
        model.load_state_dict(ckpt["model"])
        models[a] = model.eval()
        result[a+"1"] = []
    start = common.now()
    for i,key in enumerate(binding["identities"]):
        common.W.memory()
        for a in tuple(CLASSES)[::(1 if i%2==0 else -1)]:
            try:
                row = deeper_image(models[a],a,key,words,codec,folder,i)
            except (AssertionError,RuntimeError,ValueError) as exc:
                row = key | {"failure":f"{type(exc).__name__}: {exc}","source":"live_cpu"}
            result[a+"1"].append(row)
        print(i,[result[a][-1]["failure"] for a in ARMS],flush=True)
    PAIR.save(out/"generation.json",{"start":start,"end":common.now(),"arms":result,"formal_or_sealed_read":False})


def evaluate(metric,images,ref,gw,rw,name):
    unit_g,unit_r = np.ones((1,gw.shape[1])),np.ones((1,rw.shape[1]))
    stats = np.array([common.statistic(metric,images[a],ref,unit_g,unit_r,name)[0] for a in ARMS])
    boot = np.column_stack([common.statistic(metric,images[a],ref,gw,rw,name) for a in ARMS])
    contrasts = {k:PAIR.base.summarize(float(stats @ v),boot @ v) for k,v in DIFF.items()}
    return {"absolute":dict(zip(ARMS,map(float,stats),strict=True)),"contrasts":contrasts},boot


def score(out):
    binding = lock_at(out)
    _,_,_,ref,authority = PAIR.tables()
    assert binding["fit"]==authority["fit"] and binding["dev"]==authority["reference"]
    source = PAIR.read(out/"generation.json")["arms"]
    full = {}
    denominators = {}
    for a in ARMS:
        rows = source[a]
        assert N == len(rows) and all(
            all(key[k] == r[k] for k in ("identity","bpe_length","constraint_seed","flow_seed"))
            for key,r in zip(binding["identities"],rows,strict=True))
        good = [r for r in rows if r["failure"] is None]
        denominators[a] = {"n":N,"legal":len(good),"fails":N-len(good),"free_exact_3072":sum(r["free_bytes"]==3072 for r in good)}
    valid = all(v["legal"] == N for v in denominators.values())
    if not valid:
        PAIR.save(out/"report.json",{"valid":False,"generation":denominators,"decision":"stop_incomplete"})
        return
    with (out/"single-scoring").open("x",encoding="utf8") as handle:
        handle.write(common.now())
    metric = PAIR.base.metric
    assert all(PAIR.sha(metric.cover.ASSET/k)==h for k,h in binding["feature_assets"].items())
    encoder = metric.ViTForImageClassification.from_pretrained(str(metric.cover.ASSET),local_files_only=True).eval()
    processor = metric.ViTImageProcessor.from_pretrained(str(metric.cover.ASSET),local_files_only=True)
    for a in ARMS:
        rgbs = []
        for i,row in enumerate(source[a]):
            p = out/"samples"/f"{a}-{i:02}.png"
            assert PAIR.sha(p) == row["png_sha256"]
            with Image.open(p) as image:
                rgb = np.asarray(image).copy()
            assert common.PANEL.digest(rgb)==row["rgb_sha256"] and rgb.shape==(32,32,3) and rgb.dtype==np.uint8
            rgbs.append(rgb)
        full[a] = np.stack(rgbs)
    ref_features = metric.cover.features(ref,encoder,processor)
    generated = {a:metric.cover.features(v,encoder,processor) for a,v in full.items()}
    labels = np.asarray(binding["labels"])
    rng = np.random.default_rng(PAIR.base.CALIBRATION)
    gw = metric.frequencies(rng,np.zeros(N,dtype=np.uint8),DRAWS)
    rw = metric.frequencies(rng,labels,DRAWS)
    ref_bands = common.bands.describe(ref.astype(np.float64)/255)
    images = {a:common.bands.describe(p.astype(np.float64)/255) for a,p in full.items()}
    pack = {"labels":labels,"ref_full":ref_features,"ref_low":ref_bands["low"],"ref_high":ref_bands["high"]}
    draws = {"gen_weights":gw,"ref_weights":rw}
    scores = {}
    for name,representations,ref_values in (("full",generated,ref_features),
                  ("low",{a:v["low"] for a,v in images.items()},ref_bands["low"]),
                  ("high",{a:v["high"] for a,v in images.items()},ref_bands["high"])):
        scores[name],draws[name] = evaluate(metric,representations,ref_values,gw,rw,name)
        pack.update({f"{name}_{a}":p for a,p in representations.items()})
    np.savez_compressed(out/"features.npz",**pack)
    np.savez_compressed(out/"bootstrap.npz",**draws)
    leave = {}
    for label,g,r in (
        ("one_generated_identity",np.ones((N,N))-np.eye(N),np.ones((N,len(ref)))),
        ("one_reference_class",np.ones((len(np.unique(labels)),N)),(labels[None]!=np.unique(labels)[:,None]).astype(float)),
    ):
        by = np.column_stack([common.statistic(metric,generated[a],ref_features,g,r,"full") for a in ARMS])
        leave[label] = (by @ DIFF["interaction"]).tolist()
    lo,hi = scores["full"]["contrasts"]["interaction"]["conditional_95_basic"]
    tr = PAIR.read(out/"training.json")
    costs = {}
    for a in CLASSES:
        for variant,trace in ((a+"0",PAIR.read(Path(binding["anchors"][a]["checkpoint"]).with_suffix(".json"))["trace"]),
                              (a+"1",tr[a]["trace"])):
            terms = {k:sum(r["conv_train_flop"][k] for r in trace) for k in trace[0]["conv_train_flop"]}
            costs[variant] = {"steps":len(trace),"work":sum(terms.values()),"layer_flop":terms,
                              "paid":sum(2*max(r["active_lengths"]) for r in trace),
                              "active":sum(sum(r["active_lengths"]) for r in trace)}
    live_timing = {a:{k:float(np.median([r[k] for r in source[a]])) for k in ("wall_s","flow_s","constraint_s","decode_s")}
                   for a in ARMS[2:]}
    status = "nominate_capacity_check" if lo>1 or hi< -1 else "stop_no_decision_scale_signal"
    PAIR.save(out/"report.json",{"valid":True,"seed":SEED,"scores":scores,"counts":denominators,"shape_cost":costs,
              "leave_out_interaction":leave,"new_cpu_requests":live_timing,"decision":status,"gate_abs":1.0,
              "formal_or_sealed_read":False})
    print(scores["full"],status,flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("freeze","train","generate","score"))
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    assert not torch.cuda.is_initialized()
    {"freeze":freeze,"train":train,"generate":generate,"score":score}[args.phase](args.out)
