"""Train BPE-80 with segmentation noise while preserving every paid B2 shape."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from itertools import islice
from pathlib import Path
import random
import sys
from unittest.mock import patch

import numpy as np
import psutil
import torch
from PIL import Image
from torch.nn import functional as F

import cifar10_fm_backbone_depth as depth
import cifar10_pixel_tokenizer_options as tokens
from cifar10_bpe80_lowrank_head import PHASES, noisy_pairs


ROOT = Path("tmp/2026-12-12-cifar-equal-parse-fm")
PREVIOUS = depth.ROOT/"run-r01"
SEED,N,BUDGET,DRAWS = depth.SEED,depth.N,depth.BUDGET,depth.DRAWS
PAIR,flow,common = depth.PAIR,depth.flow,depth.common
DOMAIN = "cifar10-equal-parse-v1"
ORDER = ("canonical","random")
SHARED = 40


def counts_in_lattice(edges,k):
    """Count exact-length suffix paths only at states some prefix can visit."""
    n = len(edges)
    total = n-k
    if not 0<=total<n:
        raise ValueError("Requested token count is outside the lattice")
    mask = (1<<(total+1))-1
    reachable = [0]*(n+1)
    reachable[0] = 1
    for i,choices in enumerate(edges):
        for j,_ in choices:
            reachable[j] |= (reachable[i]<<(j-i-1)) & mask
    if not (reachable[n] & (1<<total)):
        raise ValueError("No exact-length covering path")
    suffix = [None]*(n+1)
    suffix[n] = {0:1}
    for i in range(n-1,-1,-1):
        count = {}
        for j,_ in edges[i]:
            saved = j-i-1
            for tail,n_paths in suffix[j].items():
                s = tail+saved
                if s<=total and ((reachable[i]>>(total-s))&1):
                    count[s] = count.get(s,0)+n_paths
        suffix[i] = count
    return suffix,total


def by_rank(edges,suffix,saved,rank):
    if not 0<=rank<suffix[0][saved]:
        raise ValueError("Path rank is out of range")
    i,result = 0,[]
    while i < len(edges):
        for j,t in sorted(edges[i],key=lambda z:z[1]):
            now = saved-(j-i-1)
            paths = suffix[j].get(now,0)
            if rank < paths:
                result.append(t)
                i,saved = j,now
                break
            rank -= paths
        else:
            raise AssertionError("Invalid rank partition")
    assert saved==rank==0
    return np.asarray(result,dtype=np.int64)


def example():
    words = [b"A",b"B",b"AB",b"BA"]
    edges = [[(1,0),(2,2)],[(2,1),(3,3)],[(3,0),(4,2)],[(4,1)]]
    dp,s = counts_in_lattice(edges,3)
    expected = [[0,1,2],[0,3,1],[2,0,1]]
    assert dp[0][s]==3
    for i,sequence in enumerate(expected):
        actual = by_rank(edges,dp,s,i)
        assert actual.tolist()==sequence and b"".join(words[q] for q in actual)==b"ABAB"
    dp,s = counts_in_lattice(edges,4)
    assert dp[0][s]==1 and by_rank(edges,dp,s,0).tolist()==[0,1,0,1]
    try:
        counts_in_lattice(edges,1)
    except ValueError:
        pass
    else:
        raise AssertionError("Accepted an impossible exact count")
    return {"integer_rank_roundtrips":3,"unique_path_and_zero_support_checked":True}


def packed_plan(fit,raw,words,codec,identities,steps,folder):
    raw = np.stack(raw)
    assert raw.shape==(80,3072) and np.all((0<=raw)&(raw<256))
    raw = raw.astype(np.uint8,copy=False)
    schedule = list(islice(PAIR.base.batches(SEED,len(fit)),steps+1))
    assert len(set(idx for pair in schedule[:SHARED] for idx in pair)) == 80
    canonical = [fit[i] for batch in schedule for i in batch]
    rng_rows = [None]*len(canonical)
    controlled = [None]*len(canonical)
    metadata = [None]*len(canonical)
    lengths = np.asarray(list(map(len,canonical)),dtype=np.int64)
    offsets = np.r_[0,np.cumsum(lengths)]
    lex = tokens.lexicon(words)
    used_paths = {}
    for image in range(len(fit)):
        where = [(i,j) for i,batch in enumerate(schedule) for j,idx in enumerate(batch) if idx==image]
        edges = tokens.lattice(lex,raw[image].tobytes())
        initial = fit[image]
        suffix,saved = counts_in_lattice(edges,len(initial))
        count = suffix[0][saved]
        first = None
        seen = set()
        for i,j in where:
            slot = 2*i+j
            key = f"{DOMAIN}:{SEED}:{i}:{j}:{identities[image]}"
            digest = sha256(key.encode()).digest()
            rank = random.Random(int.from_bytes(digest,"big")).randrange(count)
            seq = by_rank(edges,suffix,saved,rank)
            assert len(seq)==len(initial)
            if first is None:
                first = seq
            rng_rows[slot],controlled[slot] = seq,first
            different = int((seq!=initial).sum())
            signature = common.W.digest_tensor(torch.from_numpy(seq))
            metadata[slot] = {"image":image,"image_sha256":identities[image],"step":i,"slot":j,"step_consumed":i<steps,
                "count":str(count),"seed_sha256":digest.hex(),"rank":str(rank),"mode":"unique" if count==1 else "uniform",
                "n_tokens":len(seq),"changed_token_slots":different,"token_sha256":signature,
                "differs_from_fixed":bool(np.any(seq!=first))}
            if i<steps:
                seen.add(signature)
        used_paths[image] = {"n_unique":len(seen),"n_paths":str(count),"visits":sum(i<steps for i,_ in where)}
    packed = {"canonical":canonical,"random":rng_rows,"fixed":controlled}
    expected = np.stack([raw[i] for pair in schedule for i in pair])
    for name,rows in packed.items():
        decode = common.W.decode_rows(codec[0],[codec[2][x] for x in rows],3072,256)
        np.testing.assert_array_equal(decode,expected)
        for i,(seq,decoded) in enumerate(zip(rows,decode,strict=True)):
            assert len(seq)==lengths[i] and b"".join(words[j] for j in seq)==decoded.tobytes()
    assert all(np.array_equal(a,b) for a,b in zip(rng_rows[:2*SHARED],controlled[:2*SHARED],strict=True))
    cells = {a:Counter(int(t) for row in rows[:2*steps] for t in row) for a,rows in packed.items()}
    a,b = set(cells["canonical"]),set(cells["random"])
    counted = [x for x in metadata if x["step_consumed"]]
    coverage = {"consumed_draws":len(counted),"draw_changes":sum(x["changed_token_slots"]>0 for x in counted),
        "changed_slots":sum(x["changed_token_slots"] for x in counted),"all_slots":int(lengths[:2*steps].sum()),
        "unique_path_fallbacks":sum(x["mode"]=="unique" for x in counted),
        "sampling_or_codec_failures":0,"repeated_images_with_distinct_paths":sum(x["n_unique"]>1 for x in used_paths.values()),
        "fixed_fork_changed_draws":sum(x["differs_from_fixed"] for x in counted),
        "words_canonical_only":sorted(a-b),"words_random_only":sorted(b-a),
        "support_counts":{k:len(v) for k,v in cells.items()}}
    np.savez_compressed(folder/"paths.npz",offsets=offsets,**{a:np.concatenate(rows).astype("<u2") for a,rows in packed.items()})
    PAIR.save(folder/"paths.json",{"schedule":schedule,"rows":metadata,"coverage":coverage,"fit_images":used_paths,
              "comparison_side_counts":{k:dict(v) for k,v in cells.items()},"fit_only":True,"python":sys.version})
    return coverage


def freeze(out):
    common.W.memory()
    prior = depth.lock_at(PREVIOUS)
    words,codec,rows,_,role = PAIR.tables()
    assert role["fit"]==prior["fit"] and role["reference"]==prior["dev"] and not role["formal_data_read"]
    assert PAIR.sha(PAIR.WORDS)==PAIR.sha(tokens.BPE) and len(words)==1280
    contract = depth.bind_anchor("bpe",rows["fit","bpe"],prior["identities"])
    assert contract == prior["anchors"]["bpe"]
    stop = contract["plan"]
    assert stop["steps"]==61
    out.mkdir(exist_ok=False)
    bound = packed_plan(rows["fit","bpe"],rows["fit","raw"],words,codec,role["fit"],stop["steps"],out)
    sources = (Path(__file__),Path(depth.__file__),Path(flow.__file__),Path(depth.exact_request.__file__),
               Path(tokens.__file__),ROOT/"protocol.md",PREVIOUS/"frozen.json",PAIR.WORDS,PAIR.LOW/"inputs.npz",
               PAIR.LOW/"protocol.json",out/"paths.npz",out/"paths.json")
    shapes = {str(p):PAIR.sha(p) for p in sources}
    shapes.update(prior["assets"])
    PAIR.save(out/"frozen.json",{"assets":shapes,"seed":SEED,"budget":BUDGET,"stop":stop,"path_domain":DOMAIN,
              "sample_identities":prior["identities"],"fit":role["fit"],"dev":role["reference"],"labels":role["labels"],
              "feature_assets":prior["feature_assets"],"canonical_archive":contract,"coverage":bound,
              "fixtures":example(),"formal_or_sealed_read":False})
    print("path coverage",bound,flush=True)


def lock(out):
    binding = PAIR.read(out/"frozen.json")
    assert binding["seed"]==SEED and not binding["formal_or_sealed_read"]
    assert all(PAIR.sha(Path(p))==h for p,h in binding["assets"].items())
    return binding


def read_arm(out,arm):
    p = PAIR.read(out/"paths.json")
    with np.load(out/"paths.npz",allow_pickle=False) as z:
        rows = np.split(z[arm].astype(np.int64),z["offsets"][1:-1])
    assert len(rows)==len(p["rows"])
    return rows,p


def canonicalize(native,indices):
    return [r|{"fit_indices":pair} for r,pair in zip(native,indices,strict=False)]


def train_path(out,arm,stop,*,resume=None,limit=None):
    common.W.memory()
    rows,plan = read_arm(out,arm)
    schedule = np.arange(len(rows)).reshape(-1,2)
    assert len(schedule)==stop["steps"]+1
    model = PAIR.init(SEED)
    capture = {}
    with patch.object(flow.pilot,"Endpoint",return_value=model) as factory:
        _,initial,trace,cost,seconds,_,_ = flow.train(
            rows,1280,1280,torch.device("cpu"),BUDGET,seed=SEED,resume=resume,capture=capture,
            schedule=iter(schedule),step_limit=limit,step_noise=lambda i:PAIR.old_high.noise_seed(SEED,i))
        factory.assert_called_once_with(1280)
    want = limit if limit is not None else stop["steps"]
    assert len(trace)==want and flow.pilot.Endpoint is PAIR.NATIVE_ENDPOINT
    assert {int(t["step"]) for t in capture["optimizer"]["state"].values()}=={want}
    real_path = canonicalize(trace,plan["schedule"])
    if limit is None:
        assert cost==stop["work"]
        tail = len(plan["schedule"])-1
        width = max(len(rows[2*tail]),len(rows[2*tail+1]))
        assert sum(flow.cost(model,2*width).values())==stop["next_work"]
        assert abs(cost+stop["next_work"]-BUDGET)>=abs(cost-BUDGET)
    proof,expected = PAIR.trace_check(real_path,SEED,rows_as_fit(out),1280)
    assert cost==proof and torch.equal(capture["rng"],expected)
    return capture,{"loss_and_real_shapes":real_path,"steps":want,"work":cost,"physical_seconds_this_call":seconds,"initial":initial}


def rows_as_fit(out):
    repeated,info = read_arm(out,"canonical")
    initial = [None]*80
    for row,b in zip(repeated[:2*SHARED],info["rows"][:2*SHARED],strict=True):
        assert initial[b["image"]] is None
        initial[b["image"]] = row
    return initial


def same_cost(first,second):
    names = ("fit_indices","active_lengths","conv_shapes","logit_values","conv_train_flop","conv_flop_terms",
             "cumulative_conv_flop","noise_seed","noise_times")
    for a,b in zip(first,second,strict=True):
        assert PAIR.old_high.same_trace({k:a[k] for k in names},{k:b[k] for k in names})


def train_main(out):
    binding = lock(out)
    stop = binding["stop"]
    place = out/"train"
    place.mkdir()
    baseline,note = train_path(out,"canonical",stop)
    old = torch.load(binding["canonical_archive"]["checkpoint"],map_location="cpu",weights_only=True)
    for k in ("model","rng","optimizer","initial","total"):
        depth.compare_state(baseline[k],old[k])
    assert PAIR.old_high.same_trace(note["loss_and_real_shapes"],old["trace"])
    torch.save(baseline,place/"canonical.pt")
    prefix,evidence = train_path(out,"random",stop,limit=SHARED)
    torch.save(prefix,place/"shared40.pt")
    state = torch.load(place/"shared40.pt",weights_only=True,map_location="cpu")
    variant,report = train_path(out,"random",stop,resume=state)
    torch.save(variant,place/"random.pt")
    same_cost(note["loss_and_real_shapes"],report["loss_and_real_shapes"])
    assert note["initial"]==report["initial"]
    result = {"canonical":note,"random":report,"shared40":evidence,"canonical_archived_parity":True,
              "sha256":{name:PAIR.sha(place/f"{name}.pt") for name in ("canonical","random","shared40")}}
    PAIR.save(out/"train-main.json",result)


def train_fixed(out):
    binding = lock(out)
    main = PAIR.read(out/"main.json")
    assert main["fixed_control_triggered"]
    proof = PAIR.read(out/"train-main.json")
    p = out/"train/shared40.pt"
    assert PAIR.sha(p)==proof["sha256"]["shared40"]
    resume = torch.load(p,weights_only=True,map_location="cpu")
    final,report = train_path(out,"fixed",binding["stop"],resume=resume)
    assert report["initial"] == proof["random"]["initial"]
    same_cost(proof["random"]["loss_and_real_shapes"],report["loss_and_real_shapes"])
    assert PAIR.old_high.same_trace(report["loss_and_real_shapes"][:SHARED],proof["shared40"]["loss_and_real_shapes"])
    new = out/"train/fixed.pt"
    torch.save(final,new)
    PAIR.save(out/"train-fixed.json",report|{"sha256":PAIR.sha(new),"shared40_sha256":PAIR.sha(p),
              "actual_unshared_updates":binding["stop"]["steps"]-SHARED})


def load_model(out,arm,checksum):
    f = out/"train"/f"{arm}.pt"
    assert PAIR.sha(f)==checksum
    model = PAIR.NATIVE_ENDPOINT(1280)
    model.load_state_dict(torch.load(f,map_location="cpu",weights_only=True)["model"],strict=True)
    return model.eval()


def canonical_nll(models,rows,words,identities):
    widths = torch.as_tensor(list(map(len,words)))
    records = {a:[] for a in models}
    with torch.inference_mode():
        for phase,t in enumerate(PHASES):
            for i,x,time,y,active in noisy_pairs(rows,1,phase):
                expanded = widths[y.masked_fill(~active,0)]
                for a,m in models.items():
                    loss = F.cross_entropy(m(x,time,active),y,reduction="none")
                    for j in range(len(y)):
                        valid = active[j]
                        subset = valid & (expanded[j]>1)
                        records[a].append({"identity":identities[2*i+j],"t":t,"valid":int(valid.sum()),
                            "multiword":int(subset.sum()),"nll":float(loss[j,valid].sum(dtype=torch.float64)),
                            "multiword_nll":float(loss[j,subset].sum(dtype=torch.float64))})
    return records


def sample_one(out,model,arm,i,key,words,codec):
    try:
        record,ids,free,rgb,png = depth.exact_request.request(
            "bpe80",(model,words,codec[0],codec[2]),key,capture=i in (0,N-1))
        logits = record.pop("scores",None)
        record.pop("dp",None)
        view = depth.bytes_from_ids("bpe",ids,words,codec)
        np.testing.assert_array_equal(PAIR.med.scan(rgb),view)
        artefact = depth.store(out/"samples",arm,i,rgb,ids,free,view,png,logits)
        return key|record|artefact|{"failure":None,"forward_flop":sum(flow.cost(model,len(ids)).values())*16//3}
    except (AssertionError,RuntimeError,ValueError) as exc:
        return key|{"failure":f"{type(exc).__name__}: {exc}"}


def measure(out,arms,binding,models,rows,words,codec):
    receipt = {"generation":{k:[] for k in arms},"nll":canonical_nll(models,rows,words,binding["dev"])}
    for i,k in enumerate(binding["sample_identities"]):
        common.W.memory()
        for a in arms[::1 if i%2==0 else -1]:
            receipt["generation"][a].append(sample_one(out,models[a],a,i,k,words,codec))
    return receipt


def verify_old_outputs(out,binding,receipt):
    archive = Path(binding["canonical_archive"]["sample"])
    with np.load(archive,allow_pickle=False) as z:
        for i,row in enumerate(receipt["generation"]["canonical"]):
            if row["failure"] is not None:
                continue
            p = out/"samples"/f"canonical-{i:02}.npz"
            with np.load(p,allow_pickle=False) as run:
                for k,old in (("ids","ids"),("free","free"),("rgb","bpe")):
                    np.testing.assert_array_equal(run[k],z[f"{old}_{i:02}"])


def features(out,binding,receipt,ref):
    metric = PAIR.base.metric
    asset = metric.cover.ASSET
    assert all(PAIR.sha(asset/n)==d for n,d in binding["feature_assets"].items())
    net = metric.ViTForImageClassification.from_pretrained(str(asset),local_files_only=True).eval()
    proc = metric.ViTImageProcessor.from_pretrained(str(asset),local_files_only=True)
    result = {}
    for a,rows in receipt["generation"].items():
        images = []
        for i,r in enumerate(rows):
            path = out/"samples"/f"{a}-{i:02}.png"
            assert PAIR.sha(path)==r["png_sha256"]
            with Image.open(path) as frame:
                rgb = np.asarray(frame).copy()
            assert image_match(rgb,r["rgb_sha256"])
            images.append(rgb)
        stacked = np.stack(images)
        band = common.bands.describe(stacked.astype(np.float64)/255)
        result.update({f"{a}_full":metric.cover.features(stacked,net,proc),f"{a}_low":band["low"],f"{a}_high":band["high"]})
    band = common.bands.describe(ref.astype(np.float64)/255)
    return result|{"ref_full":metric.cover.features(ref,net,proc),"ref_low":band["low"],"ref_high":band["high"]}


def image_match(x,digest):
    return x.shape==(32,32,3) and x.dtype==np.uint8 and common.PANEL.digest(x)==digest


def costs(image_rows):
    result = {}
    for arm,rows in image_rows.items():
        good = [r for r in rows if r["failure"] is None]
        result[arm] = {"attempted":len(rows),"legal":len(good),"failed":len(rows)-len(good),
                       "free_3072":sum(r["free_bytes"]==3072 for r in good),
                       "forward_flop":sum(r["forward_flop"] for r in good),
                       "wall_median_s":float(np.median([r["wall_s"] for r in good])) if good else None}
    return result


def intervals(v,arms,labels,comparisons):
    metric = PAIR.base.metric
    rng = np.random.default_rng(PAIR.base.CALIBRATION)
    gw = metric.frequencies(rng,np.zeros(N,dtype=np.uint8),DRAWS)
    rw = metric.frequencies(rng,np.asarray(labels),DRAWS)
    unit = np.ones((1,N)),np.ones((1,len(labels)))
    scores = {}
    for band in ("full","low","high"):
        ref = v[f"ref_{band}"]
        point = {a:float(common.statistic(metric,v[f"{a}_{band}"],ref,*unit,band)[0]) for a in arms}
        boot = {a:common.statistic(metric,v[f"{a}_{band}"],ref,gw,rw,band) for a in arms}
        scores[band] = {"scores":point,"paired":{
            a+"_minus_"+b:PAIR.base.summarize(point[a]-point[b],boot[a]-boot[b]) for a,b in comparisons}}
    return scores


def evaluate(out,fixed):
    binding = lock(out)
    words,codec,streams,ref,role = PAIR.tables()
    assert role["reference"]==binding["dev"] and role["fit"]==binding["fit"]
    main = PAIR.read(out/"train-main.json")
    if fixed:
        old = PAIR.read(out/"main.json")
        assert old["fixed_control_triggered"]
        phases,hashes = ("fixed",),{"fixed":PAIR.read(out/"train-fixed.json")["sha256"]}
    else:
        (out/"samples").mkdir()
        phases,hashes = ORDER,main["sha256"]
    models = {a:load_model(out,a,hashes[a]) for a in phases}
    received = measure(out,phases,binding,models,streams["dev","bpe"],words,codec)
    if not fixed:
        verify_old_outputs(out,binding,received)
    totals = costs(received["generation"])
    valid = all(k["legal"]==N for k in totals.values())
    score = {"valid":valid,"totals":totals,"generation":received["generation"],
             "canonical_development_nll":received["nll"],"formal_or_sealed_read":False}
    if valid:
        v = features(out,binding,received,ref)
        f = out/("features-fixed.npz" if fixed else "features-main.npz")
        np.savez_compressed(f,**v)
        if fixed:
            with np.load(out/"features-main.npz",allow_pickle=False) as original:
                for k in ("ref_full","ref_low","ref_high"):
                    np.testing.assert_array_equal(v[k],original[k])
                v.update({k:original[k] for k in original.files if not k.startswith("ref_")})
            parts = intervals(v,(*ORDER,"fixed"),role["labels"],(("random","canonical"),("fixed","canonical"),("random","fixed")))
            valid_novel = old["main_passed"] and parts["full"]["paired"]["random_minus_fixed"]["conditional_95_basic"][1]<0
            score.update(scores=parts,diversity_gate_passed=valid_novel)
        else:
            parts = intervals(v,ORDER,role["labels"],(("random","canonical"),))
            delta = parts["full"]["paired"]["random_minus_canonical"]
            score.update(scores=parts,main_passed=delta["estimate"]<=-1.0 and delta["conditional_95_basic"][1]<0)
    if not fixed:
        c = binding["coverage"]
        score.update(fixed_control_triggered=valid and c["draw_changes"]>=.25*c["consumed_draws"]
                     and c["repeated_images_with_distinct_paths"]>=12)
    PAIR.save(out/("fixed.json" if fixed else "main.json"),score)
    print("fixed" if fixed else "main",score.get("scores",{}).get("full"),flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("freeze","train-main","evaluate-main","train-fixed","evaluate-fixed"))
    parser.add_argument("--out",required=True,type=Path)
    p = parser.parse_args()
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    assert not torch.cuda.is_initialized()
    phases = {"freeze":freeze,"train-main":train_main,"train-fixed":train_fixed,
              "evaluate-main":lambda out:evaluate(out,False),"evaluate-fixed":lambda out:evaluate(out,True)}
    phases[p.phase](p.out)
