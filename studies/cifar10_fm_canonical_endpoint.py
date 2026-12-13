"""Contrast canonical-support diagnostics for the normal and training-noised terminal states."""

import argparse
import hashlib
from pathlib import Path
from time import perf_counter

import numpy as np
import psutil
import torch
from tokenizers import __version__ as rust_version

from cifar10_bpe_fit_exposure import encode, table
from cifar10_fm_cost_ledger import FROZEN, read, sha
from cifar10_fm_endpoint24 import StatesCapture, load_fixed, save_json, save_object
from cifar10_fm_endpoint_conditional import FIT80, TARGET, exact_sample, pilot, prepare, suffix
from cifar10_fm_sample_shards import generate
from rust_bpe_bytes import pack_text

ANCHOR = Path("tmp/2026-12-04-cifar-endpoint24/run/manifest.json")
DOMAIN = "mbpe-canonical-dev-v1"
SEED = 291203
INDICES = (0,2,4,6,8,10,12,14)
DRAWS=4
TIME = 15/16


def bits(index,purpose):
    return int.from_bytes(hashlib.sha256(f"{DOMAIN}/{index}/{purpose}".encode()).digest()[:8],"little")


def canonical(data,loaded):
    tokenizer, words, order, _ = loaded
    data = np.frombuffer(data,dtype=np.uint8).reshape(1,-1)
    packed, = pack_text(data,256)
    native = tokenizer.encode(packed, add_special_tokens=False).ids
    ids = np.argsort(order)[native]
    assert b"".join(words[int(i)] for i in ids) == data.tobytes()
    return ids


def merge_ranks(loaded):
    merges = loaded[-1]
    decode = lambda text:bytes(ord(c)-256 for c in text)
    return {tuple(decode(t) for t in (m.split(" ") if isinstance(m,str) else m)):r
            for r,m in enumerate(merges)}


def public_fixture(loaded,ranks):
    words = loaded[1]
    raw = bytes.fromhex("202122")
    manufactured = tuple(map(bytes.fromhex,("2021","22")))
    discovered = tuple(words[i] for i in canonical(raw,loaded))
    assert manufactured not in ranks and discovered not in ranks
    assert discovered == (b" ",b'!"') and b"".join(manufactured)==b"".join(discovered)==raw
    assert ranks[(b"!",b'"')] < ranks[(b" ",b"!")]
    return {"hex":raw.hex(),"counterexample_tokens":[w.hex() for w in manufactured],
            "rust_tokens":[w.hex() for w in discovered],"earlier_merge_rank":ranks[(b"!",b'"')],
            "later_merge_rank":ranks[(b" ",b"!")],"direct_adjacent_merge":False,
            "counterexample_ids":[words.index(w) for w in manufactured],"rust_ids":[words.index(w) for w in discovered]}


def load_panel():
    check = read(ANCHOR)
    loaded = table(FIT80/"fit80-bpe.json")
    assert sha(FIT80/"fit80-bpe.json") == check["vocabulary_sha256"]
    assert not check["reference_loaded"] and not check["official_manifest_accessed"]
    _,dev,roles = pilot.baseline.roles.image_roles(load_diagnostic=True)
    frozen = read(FROZEN)["roles"]
    assert roles["seen_diagnostic"]==frozen["seen_diagnostic"] and roles["fit"]==frozen["fit"]
    assert not set(roles["fit"]).intersection(roles["seen_diagnostic"])
    selected = dev[list(INDICES)]
    clean = encode(loaded,selected)
    return check,loaded,selected,clean,[roles["seen_diagnostic"][i] for i in INDICES]


def freeze(out):
    check,loaded,raw,clean,identity = load_panel()
    rows = {}
    seeds = set()
    for idx,ids,digest in zip(INDICES,clean,identity,strict=True):
        name = f"{DOMAIN}-{idx:02d}"
        flow = 0xD0000000 | (bits(idx,"flow")&0x0FFFFFFF)
        noise = 0xC0000000 | (bits(idx,"noise")&0x0FFFFFFF)
        draws = [bits(idx,f"draw-{j}") for j in range(DRAWS)]
        assert len(set((flow,noise,*draws)))==2+DRAWS and not seeds.intersection((flow,noise,*draws))
        seeds.update((flow,noise,*draws))
        rows[name] = {"index":idx,"role":"seen_diagnostic","sha256":digest,"word_count":len(ids),
                      "flow_seed":flow,"training_noise_seed":noise,"paired_draws":draws}
    manifest = {"rows":rows,"checkpoint":check["checkpoints"][str(SEED)],
                "checkpoint_seed":SEED,"checkpoint_ancestor_manifest_sha256":sha(ANCHOR),
                "vocabulary_sha256":check["vocabulary_sha256"],"time":TIME,"batch":1,
                "sampler_steps":16,"reference_loaded":False,"formal_manifest_loaded":False,
                "seed_domain":DOMAIN,"draws_per_state":DRAWS,"source_sha256":sha(Path(__file__)),
                "public_codec_fixture":public_fixture(loaded,merge_ranks(loaded))}
    save_json(out/"manifest.json",manifest)
    print(sha(out/"manifest.json"),tuple(manifest["rows"]),flush=True)


def boundary_summary(ids,recode,widths,ranks,words):
    p=np.r_[0,np.cumsum(widths[ids])]
    q=np.r_[0,np.cumsum(widths[recode])]
    removed = np.setdiff1d(p,q)
    added = np.setdiff1d(q,p)
    direct=sum((words[int(a)],words[int(b)]) in ranks for a,b in zip(ids[:-1],ids[1:],strict=True))
    witness = None
    if len(removed):
        b=removed[0]
        i=int(np.searchsorted(p,b))
        j=int(np.searchsorted(q,b)-1)
        witness = {"offset":int(b),"sampled_words":[words[int(k)].hex() for k in ids[i-1:i+1]],
                   "sampled_offsets":p[i-1:i+2].tolist(),"rust_crossing_word":words[int(recode[j])].hex(),
                   "rust_crossing_offsets":q[j:j+2].tolist()}
    return {"removed_boundary_count":len(removed),"added_boundary_count":len(added),
            "direct_merge_pair_count":int(direct),"first_removed_boundary":witness}


def diagnose(ids,loaded,ranks,widths):
    words=loaded[1]
    raw=b"".join(words[int(i)] for i in ids)
    tick=perf_counter()
    recode=canonical(raw,loaded)
    canonical_wall=perf_counter()-tick
    result={"byte_count":len(raw),"sampled_count":len(ids),"rust_count":len(recode),
            "rust_word_gap":len(ids)-len(recode),"is_canonical":np.array_equal(ids,recode),
            "same_count_rust_feasible":len(raw)==TARGET and len(ids)==len(recode),
            "rust_wall_s":canonical_wall,"decoded_sha256":hashlib.sha256(raw).hexdigest()}
    return {**result,**boundary_summary(ids,recode,widths,ranks,words)}


def free_sample(logits,seed):
    rng=np.random.default_rng(seed)
    pick=np.empty(len(logits),dtype=np.int64)
    for i,raw in enumerate(logits):
        scores=raw.astype(np.float64)
        cdf=np.exp(scores-scores.max()).cumsum()
        pick[i]=np.searchsorted(cdf,rng.random()*cdf[-1],side="right")
    return pick


def target_stats(logp,ids,logz,norm_picked,logits):
    prob=logp[np.arange(len(ids)),ids]
    return {"native_nll_per_token":float(-prob.mean()),
            "exact_conditioned_nll_per_token":float((-prob.sum()+logz)/len(ids)),
            "reach_conditioned_nll_per_token":float((-prob.sum()+norm_picked.sum())/len(ids)),
            "top1":float((logits.argmax(1)==ids).mean())}


def endpoint(logits,seeds,loaded,ranks,widths,clean,reach):
    start=perf_counter()
    lp, group, lens,_=prepare(logits,widths,len(logits))
    extra=TARGET-len(logits)
    post=suffix(group,lens-1,extra)
    logz=float(post[0,extra])
    n=len(clean)
    rem=TARGET-np.r_[0,np.cumsum(widths[clean])[:-1]]
    left=rem[:,None]-lens
    mask=(left>=0)&reach[np.arange(n-1,-1,-1)[:,None],left.clip(min=0)]
    norm=np.logaddexp.reduce(np.where(mask,group,-np.inf),axis=1)
    scores=target_stats(lp,clean,logz,norm,logits)
    expected_bytes=float(np.exp(group).sum(0)@lens)
    samples={"free":[],"reach":[],"exact":[]}
    ids_by_arm={name:[] for name in samples}
    for seed in seeds:
        stream=(free_sample(logits,seed),pilot.feasible_sample(logits,widths,reach,seed),
                exact_sample(lp,widths-lens[0],post,extra,seed))
        for arm,ids in zip(samples,stream,strict=True):
            row=diagnose(ids,loaded,ranks,widths)
            if arm!="free":
                assert row["byte_count"]==TARGET
                rgb=pilot.pixels(pilot.pixel_rows(loaded[1],ids))
                scan=pilot.baseline.roles.vq.scan(rgb.transpose(2,0,1)[None])[0]
                assert hashlib.sha256(scan.tobytes()).hexdigest()==row["decoded_sha256"]
            samples[arm].append(row)
            ids_by_arm[arm].append(ids)
    return {"log_length_event_probability":logz,"expected_free_expanded_bytes":expected_bytes,
            "clean_target":scores,"samples":samples,"wall_s":perf_counter()-start},ids_by_arm


def aggregate(rows):
    report={}
    for source in ("self","training"):
        out={}
        for mode in ("free","reach","exact"):
            samples=[x for r in rows for x in r[source]["samples"][mode]]
            gaps=np.asarray([x["rust_word_gap"] for x in samples])
            counts=[x["byte_count"] for x in samples]
            mean_by_image=[float(np.mean([x["rust_word_gap"] for x in r[source]["samples"][mode]])) for r in rows]
            med_wall=float(np.median([x["rust_wall_s"] for x in samples]))*1000
            out[mode]={"outputs":len(samples),"canonical":sum(x["is_canonical"] for x in samples),
                       "gap_mean":float(gaps.mean()),"gap_range":[int(gaps.min()),int(gaps.max())],
                       "byte_count_mean":float(np.mean(counts)),"byte_count_range":[min(counts),max(counts)],
                       "same_count_rust_feasible":sum(x["same_count_rust_feasible"] for x in samples),
                       "noncanonical_with_no_direct_merge":sum(not x["is_canonical"] and not x["direct_merge_pair_count"] for x in samples),
                       "rust_median_ms":med_wall,"identity_gap_means":mean_by_image}
        report[source]=out
    for mode in ("free","reach","exact"):
        diff=np.asarray(report["training"][mode]["identity_gap_means"])-report["self"][mode]["identity_gap_means"]
        report[f"{mode}_training_minus_self_identity_gap"]=[float(diff.mean()),float(diff.min()),float(diff.max())]
    return report


@torch.inference_mode()
def run(out):
    tick=perf_counter()
    manifest=read(out/"manifest.json")
    assert manifest["source_sha256"]==sha(Path(__file__)) and not manifest["reference_loaded"]
    check,loaded,raw,ids,identity=load_panel()
    assert sha(ANCHOR)==manifest["checkpoint_ancestor_manifest_sha256"]
    model=load_fixed(manifest["checkpoint"],check,SEED)
    words=loaded[1]
    ranks=merge_ranks(loaded)
    widths=np.asarray(list(map(len,words)))
    assert manifest["public_codec_fixture"]==public_fixture(loaded,ranks)
    reach=pilot.reachability(widths,max(map(len,ids)))
    rows=[]
    for (key,item),clean,image,digest in zip(manifest["rows"].items(),ids,raw,identity,strict=True):
        assert item["word_count"]==len(clean) and item["sha256"]==digest
        positive=diagnose(clean,loaded,ranks,widths)
        assert positive["is_canonical"] and positive["same_count_rust_feasible"]
        n=len(clean)
        time=torch.full((1,),TIME)
        generator=torch.Generator(device="cpu").manual_seed(item["training_noise_seed"])
        target=torch.as_tensor(clean.copy(),dtype=torch.long)[None,:]
        noised=pilot.transition(target,time,len(words),generator)
        training=model(noised,time,torch.ones_like(noised,dtype=torch.bool))[0].T.contiguous().numpy()
        capture=StatesCapture(model)
        gen_item={"identity":key,"bpe_length":n,"flow_seed":item["flow_seed"],"constraint_seed":item["paired_draws"][0]}
        produced=generate(capture,words,reach,[gen_item])[0]
        assert capture.calls==16 and produced[0]["failure"] is None
        own=capture.last
        sums, packet={},{}
        for source, logits in (("self",own),("training",training)):
            result,samples=endpoint(logits,item["paired_draws"],loaded,ranks,widths,clean,reach)
            sums[source]=result
            packet.update({f"{source}_{k}":np.stack(v) for k,v in samples.items()})
        np.testing.assert_array_equal(packet["self_reach"][0],produced[1])
        info={"identity":item,"clean":positive,"training_noised_state":diagnose(noised[0].numpy(),loaded,ranks,widths),
              "self_preterminal_state":diagnose(capture.before_end,loaded,ranks,widths),
              "training_corruption_changed_fraction":float((noised!=target).double().mean()),
              "native_reach_matches_first_diagnostic_draw":True,"checkpoint_sha256":manifest["checkpoint"]["sha256"],
              **sums}
        path=out/"packets"/f"{key}.npz"
        save_object(path,info,clean_ids=clean,clean_bytes=image,training_state=noised[0].numpy(),
                    self_initial=capture.initial,self_preterminal=capture.before_end,
                    self_logits=own,training_logits=training,**packet)
        rows.append({**info,"packet_sha256":sha(path)})
        print(key,sums["self"]["clean_target"]["top1"],sums["training"]["clean_target"]["top1"],flush=True)
    report=aggregate(rows)
    flags={state:report[state]["free"]["canonical"]/report[state]["free"]["outputs"] <= .10 for state in ("self","training")}
    save_json(out/"report.json",{"manifest_sha256":sha(out/"manifest.json"),"results":report,"cases":rows,
              "projection_free_noncanonical_gate":flags,"required_constrained_outputs":128,
              "actual_constrained_outputs":sum(report[s][m]["outputs"] for s in ("self","training") for m in ("reach","exact")),
              "elapsed_s":perf_counter()-tick,"tokenizers_version":rust_version,
              "peak_wset_bytes":psutil.Process().memory_info().peak_wset})
    print({s:{m:(v["canonical"],v["gap_mean"],v["byte_count_mean"]) for m,v in report[s].items()} for s in ("self","training")},flush=True)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--phase",choices=("freeze","run"),required=True)
    p.add_argument("--cpu",type=int,required=True)
    args=p.parse_args()
    psutil.Process().cpu_affinity([args.cpu])
    pilot.baseline.roles.source.history.configure_cpu()
    if args.phase=="freeze":
        freeze(args.out)
    else:
        (args.out/"packets").mkdir()
        run(args.out)
