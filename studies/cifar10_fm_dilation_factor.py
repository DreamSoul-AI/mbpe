"""Hold the 24-channel backbone budget fixed while widening the body tap spacing."""

from argparse import ArgumentParser
from pathlib import Path
from unittest.mock import patch

import numpy as np
import psutil
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.flop_counter import FlopCounterMode

import cifar10_fm_backbone_depth as depth


ROOT = Path("tmp/2026-12-11-cifar-dilation-factor")
DEEP = depth.ROOT/"run-r01"
SEED, N, BUDGET, ARMS = depth.SEED,depth.N,depth.BUDGET,depth.ARMS
PAIR, common, flow = depth.PAIR,depth.common,depth.flow
DIFF = {"shallow_bpe_minus_raw":(-1,1,0,0),"dilation_bpe_minus_raw":(0,0,-1,1),
        "raw_dilation":(-1,0,1,0),"bpe_dilation":(0,-1,0,1),"interaction":(1,-1,-1,1)}


class DilatedEndpoint(PAIR.NATIVE_ENDPOINT):
    def __init__(self, shallow):
        super().__init__(shallow.head.out_channels)
        width = flow.pilot.WIDTH
        self.body = nn.Conv1d(width,width,3,padding=2,dilation=2)
        self.load_state_dict(shallow.state_dict(),strict=True)
        assert all(torch.equal(p,self.state_dict()[n]) for n,p in shallow.state_dict().items())


def reachable(n, dilation):
    # The middle convolution consumes valid outputs of the input convolution.
    # In each layer the image ends at n, even when the shared B2 tensor is wider.
    i = np.arange(n)
    middle = i[:,None] + np.array([-dilation,0,dilation])
    source = middle[:,:,None] + np.arange(-1,2)
    valid = (middle[:,:,None]>=0)&(middle[:,:,None]<n)&(source>=0)&(source<n)
    offsets = np.arange(-dilation-1,dilation+2)
    hit = ((source[:,:,:,None] == i[:,None,None,None]+offsets) & valid[:,:,:,None]).any((1,2))
    expected = (i[:,None]+offsets>=0)&(i[:,None]+offsets<n)
    np.testing.assert_array_equal(hit,expected)
    return np.maximum(i-dilation-1,0),np.minimum(i+dilation+2,n)


class RasterGeometry:
    def __init__(self):
        linear = np.arange(3072).reshape(32,32,3)
        offsets = PAIR.med.scan(linear)
        self.y,self.x,self.c = np.unravel_index(offsets,linear.shape)
        manual = 12*((self.y//2)*16+self.x//2)+6*(self.y%2)+3*(self.x%2)+self.c
        np.testing.assert_array_equal(manual,np.arange(3072))
        self.source_address = np.argsort(offsets).reshape(32,32,3)
        tile = (self.y//2)*16+self.x//2
        self.tile_start = tile*12
        self.prefixes = np.pad(np.cumsum(np.arange(32)[:,None] == self.y,axis=1),((0,0),(1,0)))
        self.pairs = self.neighbors()

    def neighbors(self):
        x,y = self.x,self.y
        directions = [(0,1),(0,-1),(1,0),(-1,0)]
        result = {k:[] for k in ("horizontal","vertical","horizontal_cross_tile","vertical_cross_tile","same_tile_other")}
        for index,(dy,dx) in enumerate(directions):
            ty,tx = y+dy,x+dx
            position = np.flatnonzero((ty>=0)&(ty<32)&(tx>=0)&(tx<32))
            target = self.source_address[ty[position],tx[position],0]
            label = "horizontal" if index < 2 else "vertical"
            result[label].append((position,target))
            cross = ((ty[position]//2)!=(y[position]//2))|((tx[position]//2)!=(x[position]//2))
            result[label+"_cross_tile"].append((position[cross],target[cross]))
        positions = np.arange(3072)
        for ty,tx in ((y^1,x),(y,x^1),(y^1,x^1)):
            result["same_tile_other"].append((positions,self.source_address[ty,tx,0]))
        return {name:(np.concatenate([z[0] for z in items]),np.concatenate([z[1] for z in items]))
                for name,items in result.items()}

    def image(self,widths,dilation):
        ends = np.r_[0,np.cumsum(widths)]
        assert ends[-1] == 3072 and (widths>0).all()
        start,stop = reachable(len(widths),dilation)
        owner = np.repeat(np.arange(len(widths)),widths)
        lo,hi = ends[start[owner]],ends[stop[owner]]
        assert np.all(lo<=np.arange(3072)) and np.all(np.arange(3072)<hi)
        accessible = hi-lo
        same_row = self.prefixes[self.y,hi]-self.prefixes[self.y,lo]
        same_tile = np.minimum(hi,self.tile_start+12)-np.maximum(lo,self.tile_start)
        sizes = {"accessible_tokens":float((stop-start)[owner].mean()),"accessible_bytes":float(accessible.mean()),
                 "accessible_pixels":float(((hi-1)//3-lo//3+1).mean()),
                 "same_row_byte_fraction":float(np.mean(same_row/accessible)),
                 "same_tile_byte_fraction":float(np.mean(same_tile/accessible)),
                 "anchor_bytes":len(owner),"visible_byte_sum":int(accessible.sum()),
                 "same_row_byte_sum":int(same_row.sum()),"same_tile_byte_sum":int(same_tile.sum()),
                 "total_anchors_at_token_edges":int(((owner<dilation+1)|(owner>=len(widths)-dilation-1)).sum()),
                 "immediate":{}}
        for label,(position,target) in self.pairs.items():
            any_rgb = (lo[position]<target+3)&(hi[position]>target)
            full_rgb = (lo[position]<=target)&(hi[position]>=target+3)
            sizes["immediate"][label] = {"opportunities":len(target),"any_rgb_hits":int(any_rgb.sum()),
                                          "full_rgb_hits":int(full_rgb.sum())}
        return sizes


def geography(out,streams,words):
    geometry = RasterGeometry()
    word_width = np.asarray(list(map(len,words)))
    roles = {}
    for role in ("fit","dev"):
        rows = []
        raw,bpe = streams[role,"raw"],streams[role,"bpe"]
        assert len(raw) == len(bpe)
        for i,(original,tokens) in enumerate(zip(raw,bpe,strict=True)):
            assert len(original) == 3072
            sizes = {"raw":np.ones(3072,dtype=np.int64),"bpe":word_width[tokens]}
            arms = {arm+str(d-1):geometry.image(widths,d) for arm,widths in sizes.items() for d in (1,2)}
            rows.append({"slot":i,"bpe_tokens":len(tokens),"bpe_max_actual_width":int(sizes["bpe"].max()),"arms":arms})
        roles[role] = {"rows":rows,"summary":{}}
        for a in ARMS:
            matched = [r["arms"][a] for r in rows]
            basic = {field:float(np.mean([r[field] for r in matched]))
                     for field in ("accessible_tokens","accessible_bytes","accessible_pixels","same_row_byte_fraction","same_tile_byte_fraction")}
            pairs = {}
            for n in geometry.pairs:
                counts = {key:sum(r["immediate"][n][key] for r in matched)
                          for key in ("opportunities","any_rgb_hits","full_rgb_hits")}
                pairs[n] = counts | {"any_fraction":counts["any_rgb_hits"]/counts["opportunities"],
                                     "full_fraction":counts["full_rgb_hits"]/counts["opportunities"]}
            roles[role]["summary"][a] = basic | {"immediate":pairs}
    PAIR.save(out/"geometry.json",{"roles":roles,"scan_note":"fixed 2x2 tile rows then within-tile rows, RGB channels",
              "weight":"equal source bytes within each 3072-byte image","formal_or_sealed_read":False})


def freeze(out):
    common.W.memory()
    deep = depth.lock_at(DEEP)
    words,codec,streams,_,authority = PAIR.tables()
    assert authority["fit"] == deep["fit"] and authority["reference"] == deep["dev"]
    assert not authority["formal_data_read"] and not deep["formal_or_sealed_read"]
    anchors = {a:depth.bind_anchor(a,streams["fit",a],deep["identities"]) for a in depth.CLASSES}
    assert anchors == deep["anchors"]
    plan = {a:depth.plan(streams["fit",a],DilatedEndpoint(depth.initial(a))) for a in depth.CLASSES}
    assert all(plan[a]==anchors[a]["plan"] for a in depth.CLASSES)
    data = [Path(__file__),Path(depth.__file__),Path(flow.__file__),Path(PAIR.med.__file__),ROOT/"protocol.md",
            DEEP/"frozen.json",DEEP/"bootstrap.npz",DEEP/"report.json"]
    for n in range(1,10):
        for d in (1,2):
            reachable(n,d)
    out.mkdir(exist_ok=False)
    geography(out,streams,words)
    data.append(out/"geometry.json")
    bindings = deep["assets"] | {str(p):PAIR.sha(p) for p in data}
    PAIR.save(out/"frozen.json",{"seed":SEED,"budget":BUDGET,"at":common.now(),"anchors":anchors,"new_plan":plan,
              "assets":bindings,"identities":deep["identities"],"fit":deep["fit"],"dev":deep["dev"],"labels":deep["labels"],
              "feature_assets":deep["feature_assets"],"codec":depth.compare_codec(streams,words,codec),
              "formal_or_sealed_read":False})
    print("frozen exactly matched stops",[(a,z["steps"],z["work"]) for a,z in plan.items()],flush=True)


def geometry_probe(model,x,time,y,dilation):
    tapped = []
    def record(_, __, output):
        tapped.append(output)
    hook = model.embedding.register_forward_hook(record)
    try:
        h = model.hidden(x,time,y!=-100)
    finally:
        hook.remove()
    observed = []
    for row,n in enumerate((y!=-100).sum(1).tolist()):
        lo,hi = reachable(n,dilation)
        points = sorted({0,1,n//2,n-2,n-1})
        for point in points:
            vector, = torch.autograd.grad(h[row,:,point].sum(),tapped[0],retain_graph=True)
            hit = torch.where(vector[row].abs().sum(1)>0)[0].tolist()
            assert hit == list(range(lo[point],hi[point]))
            assert bool((vector[1-row]==0).all())
            observed.append({"batch_row":row,"target_slot":point,"valid_slots":n,"can_read":hit})
    return observed


def first_probe(arm,rows):
    shallow = depth.initial(arm)
    dilated = DilatedEndpoint(shallow)
    assert dilated.input.dilation == (1,) and dilated.input.padding == (1,) and dilated.body.dilation == (2,)
    assert dilated.body.padding == (2,) and dilated.body.stride == (1,) and dilated.body.padding_mode == "zeros"
    pair = next(PAIR.base.batches(SEED,len(rows)))
    x,time,y,_,_ = depth.batch_from(rows,pair,depth.CLASSES[arm],0)
    variants = {}
    for name,network,d in (("shallow",shallow,1),("dilation",dilated,2)):
        support = geometry_probe(network,x,time,y,d)
        with FlopCounterMode(display=False) as counter:
            scores = network(x,time,y!=-100)
            loss = F.cross_entropy(scores,y)
            loss.backward()
        actual = int(counter.get_total_flops())
        assert actual == sum(flow.cost(network,y.numel()).values())
        variants[name] = {"flop":actual,"score_shape":list(scores.shape),"support":support,
                          "loss":float(loss.detach()),"model_hashes":{n:common.W.digest_tensor(p)
                                                                        for n,p in network.state_dict().items()}}
    a,b = variants["shallow"],variants["dilation"]
    assert a["flop"]==b["flop"] and a["score_shape"]==b["score_shape"] and a["model_hashes"]==b["model_hashes"]
    return {"B2_pad_positions":int((y==-100).sum()),"versions":variants,"input_sha256":common.W.digest_tensor(x)}


def train(out):
    lock = depth.lock_at(out)
    _,_,streams,_,authority = PAIR.tables()
    assert lock["fit"] == authority["fit"] and lock["dev"] == authority["reference"]
    folder = out/"train"
    folder.mkdir()
    result = {}
    for arm,nclass in depth.CLASSES.items():
        common.W.memory()
        rows = streams["fit",arm]
        probe = first_probe(arm,rows)
        network = DilatedEndpoint(depth.initial(arm))
        capture = {}
        with patch.object(flow.pilot,"Endpoint",return_value=network) as factory:
            _,initial,trace,work,sec,_,_ = flow.train(
                rows,nclass,nclass,torch.device("cpu"),BUDGET,seed=SEED,capture=capture,
                schedule=map(np.asarray,PAIR.base.batches(SEED,len(rows))),
                step_noise=lambda i:PAIR.old_high.noise_seed(SEED,i))
            factory.assert_called_once_with(nclass)
        assert flow.pilot.Endpoint is PAIR.NATIVE_ENDPOINT
        cost,rng = PAIR.trace_check(trace,SEED,rows,nclass)
        old = PAIR.read(Path(lock["anchors"][arm]["checkpoint"]).with_suffix(".json"))["trace"]
        assert len(trace)==len(old)==lock["new_plan"][arm]["steps"] and work==cost==lock["new_plan"][arm]["work"]
        assert torch.equal(capture["rng"],rng) and initial == lock["anchors"][arm]["overlay_sha256"]
        assert all(PAIR.old_high.same_trace({k:v for k,v in a.items() if k!="loss"},
                                            {k:v for k,v in b.items() if k!="loss"})
                   for a,b in zip(old,trace,strict=True))
        assert {int(s["step"]) for s in capture["optimizer"]["state"].values()} == {len(trace)}
        p = folder/f"{arm}.pt"
        capture["body_dilation"] = (2,)
        capture["body_padding"] = (2,)
        torch.save(capture,p)
        result[arm] = {"seconds":sec,"trace":trace,"total":work,"path":str(p),"sha256":PAIR.sha(p),"probe":probe,
                       "optimizer_steps":len(trace),"backend":"cpu","body_dilation":2,"body_padding":2}
        print("trained matched",arm,len(trace),work,round(sec,3),flush=True)
    PAIR.save(out/"training.json",result)


def generate(out):
    binding = depth.lock_at(out)
    traces = PAIR.read(out/"training.json")
    words,codec,_,_,_ = PAIR.tables()
    folder = out/"samples"
    folder.mkdir()
    result = {a+"0":depth.copy_anchor(binding,folder,a,words,codec) for a in depth.CLASSES}
    models = {}
    for a,r in traces.items():
        p = Path(r["path"])
        assert PAIR.sha(p) == r["sha256"]
        m = DilatedEndpoint(depth.initial(a))
        ckpt = torch.load(p,map_location="cpu",weights_only=True)
        assert ckpt["body_dilation"] == ckpt["body_padding"] == (2,)
        m.load_state_dict(ckpt["model"],strict=True)
        models[a] = m.eval()
        result[a+"1"] = []
    start = common.now()
    for i,key in enumerate(binding["identities"]):
        common.W.memory()
        order = tuple(depth.CLASSES)
        for a in order if i%2==0 else reversed(order):
            try:
                row = depth.deeper_image(models[a],a,key,words,codec,folder,i)
            except (AssertionError,RuntimeError,ValueError) as exc:
                row = key | {"failure":f"{type(exc).__name__}: {exc}","source":"live_cpu"}
            result[a+"1"].append(row)
        print(i,[result[a][-1]["failure"] for a in ARMS],flush=True)
    PAIR.save(out/"generation.json",{"start":start,"end":common.now(),"arms":result,"formal_or_sealed_read":False})


def score(out):
    with patch.object(depth,"DIFF",DIFF):
        depth.score(out)
    current = PAIR.read(out/"report.json")
    if not current["valid"]:
        return
    prior = PAIR.read(DEEP/"report.json")
    assert prior["seed"] == SEED and prior["valid"]
    effect = np.asarray(DIFF["interaction"])
    comparisons = {}
    with np.load(out/"bootstrap.npz",allow_pickle=False) as dil, np.load(DEEP/"bootstrap.npz",allow_pickle=False) as deep:
        for key in ("gen_weights","ref_weights"):
            np.testing.assert_array_equal(dil[key],deep[key])
        for name in ("full","low","high"):
            np.testing.assert_array_equal(dil[name][:,:2],deep[name][:,:2])
            a,b = current["scores"][name]["contrasts"]["interaction"],prior["scores"][name]["contrasts"]["interaction"]
            differences = dil[name]@effect - deep[name]@effect
            comparisons[name] = {"dilation_interaction":a,"depth_interaction":b,
                "dilation_minus_depth":PAIR.base.summarize(a["estimate"]-b["estimate"],differences)}
    PAIR.save(out/"compared-depth.json",{"shared_seed":SEED,"paired_identity_n":N,"same_shallow_RGB_features":True,
              "dilation_minus_depth":comparisons,"formal_or_sealed_read":False})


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
