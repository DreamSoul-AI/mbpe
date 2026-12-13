"""Push frozen BPE terminal laws through the RGB8 decoder at a fixed token count."""

import argparse
from itertools import product
from pathlib import Path
from time import perf_counter
import json

import numpy as np
import psutil
from tokenizers import __version__ as tokenizers_version

from cifar10_bpe_fit_exposure import encode
from cifar10_fm_cost_ledger import read, sha
from cifar10_fm_endpoint_conditional import FIT80, TARGET, pilot, prepare, suffix, table

SOURCE = Path("tmp/2026-12-04-cifar-endpoint24/run")
LAWS = ("reach","exact")
PANEL_SLOTS = (0,1)
DRAWS = (0,1)


class FrozenLaws:
    def __init__(self, logits, words, target):
        self.n = len(logits)
        self.target = target
        self.widths = np.asarray(list(map(len,words)))
        self.lp, self.group, self.lens, _ = prepare(logits,self.widths,self.n)
        assert self.lens[0] == 1 and len(set(words)) == len(words)
        self.extra = target-self.n
        self.delta = self.lens-1
        self.posterior = suffix(self.group,self.delta,self.extra)
        self.logz = float(self.posterior[0,self.extra])
        # Boolean reach includes all dictionary widths irrespective of local scores.
        if target == TARGET:
            old = pilot.reachability(self.widths,self.n)
            self.reach = old[np.arange(self.n+1)[:,None],np.arange(self.n+1)[:,None]+np.arange(self.extra+1)]
        else:
            self.reach = np.zeros_like(self.posterior,dtype=bool)
            self.reach[0,0] = True
            for r in range(1,self.n+1):
                for d in self.delta:
                    if d <= self.extra:
                        self.reach[r,d:] |= self.reach[r-1,:self.extra+1-d]
        self.norm = np.full((self.n,self.extra+1),-np.inf)
        for i in range(self.n):
            remaining = self.n-i-1
            for j,d in enumerate(self.delta):
                span = self.extra+1-d
                if span > 0:
                    reach = self.reach[remaining,:span][::-1]
                    add = np.where(reach,self.group[i,j],-np.inf)
                    np.logaddexp(self.norm[i,:span],add,out=self.norm[i,:span])
        assert np.max(self.norm) < 1e-10

    def path(self,ids):
        w = self.widths[ids]
        assert len(ids) == self.n and w.sum() == self.target
        extra = np.r_[0,np.cumsum(w-1)[:-1]]
        original = float(self.lp[np.arange(self.n),ids].sum())
        return np.array([original-self.norm[np.arange(self.n),extra].sum(), original-self.logz])

    def global_kl(self):
        """Exact KL, summing over prefix byte states before the RGB8 quotient."""
        prefix = np.zeros((2,self.extra+1))
        prefix[:,0] = 1
        sums = np.zeros(2)
        max_error = 0.
        for i in range(self.n):
            r = self.n-i-1
            a = self.norm[i]
            ok = np.isfinite(a)
            sums += prefix[:,ok]@a[ok]
            supermass = self.posterior[i,::-1]
            future = np.zeros_like(prefix)
            for j,d in enumerate(self.delta):
                span = self.extra+1-d
                if span <= 0:
                    continue
                tail = self.posterior[i+1,:span][::-1]
                p = self.group[i,j]
                good = ok[:span] & self.reach[r,:span][::-1]
                old = np.zeros(span)
                old[good] = np.exp(p-a[:span][good])
                good = np.isfinite(tail) & np.isfinite(supermass[:span])
                exact = np.zeros(span)
                exact[good] = np.exp(p+tail[good]-supermass[:span][good])
                future[:,d:] += prefix[:,:span]*np.stack((old,exact))
            prefix = future
            max_error = max(max_error,float(np.abs(prefix.sum(1)-1).max()))
        assert max_error < 1e-8
        kl = np.array([self.logz-sums[0],sums[1]-self.logz])
        assert (kl>-1e-8).all()
        return np.maximum(kl,0),max_error


def match_graph(data,words,lens):
    lookups = {int(w):{} for w in lens}
    for k,word in enumerate(words):
        lookups[len(word)][word] = k
    matched = np.full((len(lens),len(data)),-1,dtype=np.int64)
    for j,w in enumerate(lens):
        lookup=lookups[int(w)]
        for b in range(len(data)-int(w)+1):
            matched[j,b] = lookup.get(data[b:b+int(w)],-1)
    return matched


def pixel_mass(data,words,law):
    """Mass and posterior expectation of −Σ log A, for both terminal laws."""
    assert len(data) == law.target
    positions = match_graph(data,words,law.lens)
    shape = (2,law.extra+1)
    previous = np.full(shape,-np.inf)
    costs = np.full(shape,-np.inf)
    counts = np.full(law.extra+1,-np.inf)
    max_path = np.full(shape,-np.inf)
    min_ratio = np.full(law.extra+1,np.inf)
    max_ratio = np.full(law.extra+1,-np.inf)
    previous[:,0] = counts[0] = 0.
    max_path[:,0] = min_ratio[0] = max_ratio[0] = 0.
    for i in range(law.n):
        r = law.n-i-1
        norm = law.norm[i]
        exists = np.isfinite(norm)
        norm_safe = np.where(exists,norm,0.)
        cost = -norm_safe
        log_cost = np.full(cost.shape,-np.inf)
        np.log(cost,out=log_cost,where=cost>0)
        add = np.logaddexp(costs,previous+log_cost)
        following = np.full_like(previous,-np.inf)
        next_costs = np.full_like(costs,-np.inf)
        next_counts = np.full_like(counts,-np.inf)
        next_max_path = np.full_like(max_path,-np.inf)
        next_min_ratio = np.full_like(min_ratio,np.inf)
        next_max_ratio = np.full_like(max_ratio,-np.inf)
        for j,d in enumerate(law.delta):
            span = law.extra+1-d
            if span <= 0:
                continue
            tok = positions[j,i:i+span]
            support = (tok>=0) & law.reach[r,:span][::-1]
            a = law.lp[i,tok.clip(min=0)]
            edge = np.where(support,a,-np.inf)
            reach_edge = np.where(exists[:span],edge-norm_safe[:span],-np.inf)
            transition = np.stack((reach_edge,edge))
            back = following[:,d:]
            np.logaddexp(back,previous[:,:span]+transition,out=back)
            back_c = next_costs[:,d:]
            np.logaddexp(back_c,add[:,:span]+transition,out=back_c)
            counts_here = next_counts[d:]
            np.logaddexp(counts_here,np.where(support,counts[:span],-np.inf),out=counts_here)
            maximum = next_max_path[:,d:]
            np.maximum(maximum,max_path[:,:span]+transition,out=maximum)
            allowed = support & exists[:span] & np.isfinite(a)
            minimum = next_min_ratio[d:]
            maximum = next_max_ratio[d:]
            np.minimum(minimum,np.where(allowed,min_ratio[:span]+norm_safe[:span],np.inf),out=minimum)
            np.maximum(maximum,np.where(allowed,max_ratio[:span]+norm_safe[:span],-np.inf),out=maximum)
        previous,costs,counts = following,next_costs,next_counts
        max_path,min_ratio,max_ratio = next_max_path,next_min_ratio,next_max_ratio
    raw_mass = previous[:,-1]
    if not np.isfinite(raw_mass).all():
        raise ValueError("No positive matching path at fixed word count")
    pixel = raw_mass-np.array([0.,law.logz])
    negA = np.exp(costs[:,-1]-raw_mass)
    odds = np.array([law.logz+negA[0],-law.logz-negA[1]])
    posterior = odds-(pixel-pixel[::-1])
    assert (posterior > -1e-7).all()
    assert (pixel <= 1e-7).all()
    ratio = pixel[1]-pixel[0]
    low,high = min_ratio[-1]-law.logz,max_ratio[-1]-law.logz
    upper = np.asarray([ratio-low,high-ratio])
    assert (posterior <= upper+1e-7).all()
    path_ceiling = np.minimum(0.,max_path[:,-1]-np.array([0.,law.logz])+counts[-1])
    assert (pixel <= path_ceiling+1e-7).all()
    limits = {"log_path_ratio_exact_over_reach_range":[float(low),float(high)],
              "conditional_alias_kl_upper":np.maximum(0.,upper).tolist(),
              "pixel_log_mass_upper":path_ceiling.tolist()}
    return pixel,np.maximum(posterior,0.),float(counts[-1]),positions.nbytes,limits


def small_controls():
    verify = []
    for words in ((b"a",b"aa"),(b"a",b"bb")):
        law = FrozenLaws(np.log([[.6,.4],[.9,.1]]),words,3)
        routes = [(np.array(route),b"".join(words[k] for k in route)) for route in product(range(2),repeat=2)
                  if sum(len(words[k]) for k in route)==3]
        p = np.stack([law.path(ids) for ids,_ in routes])
        np.testing.assert_allclose(np.exp(p).sum(0),1.,atol=1e-14,rtol=0)
        total, _ = law.global_kl()
        brute_kl=np.sum(np.exp(p)*(p-p[:,::-1]),axis=0)
        np.testing.assert_allclose(total,brute_kl,atol=1e-14,rtol=0)
        for data in sorted({text for _,text in routes}):
            sub=p[[text==data for _,text in routes]]
            expect=np.logaddexp.reduce(sub,axis=0)
            cond=sub-expect
            expected_kl=np.sum(np.exp(cond)*(cond-cond[:,::-1]),axis=0)
            got, kl, count, _, _=pixel_mass(data,words,law)
            np.testing.assert_allclose(got,expect,atol=1e-14,rtol=0)
            np.testing.assert_allclose(kl,expected_kl,atol=1e-14,rtol=0)
            np.testing.assert_allclose(count,np.log(len(sub)),atol=1e-14,rtol=0)
            verify.append({"text":data.decode(),"log_path_count":count,"same_pixel_path_kl":kl.tolist(),
                           "global_path_kl":total.tolist()})
    return verify


def evaluate_image(data,tokens,canonical,words,law):
    started = perf_counter()
    pixel,posterior,count,edges_bytes,limits = pixel_mass(data,words,law)
    generated = law.path(tokens)
    lift = pixel-generated
    assert (lift>=-1e-7).all()
    if len(canonical) == law.n:
        canon = law.path(canonical)
        assert (pixel-canon>=-1e-7).all()
        canon = canon.tolist()
    else:
        canon = None
    return {"log_pixel_probability":pixel.tolist(),"log_native_path_probability":generated.tolist(),
            "path_to_pixel_log_gain":lift.tolist(),"posterior_kl":posterior.tolist(),
            "log_matching_path_count":count,"has_alternative":count>1e-9,
            "canonical_log_probability_at_fixed_n":canon,"prefix_graph_bytes":edges_bytes,
            "pixel_dp_wall_s":perf_counter()-started,"finite_pixel_bounds":limits}


def summarise(rows):
    out = {}
    for k,name in enumerate(LAWS):
        per_identity = []
        for item in rows:
            subset = [v for v in item["samples"] if v["origin"] == name]
            post = float(np.mean([v["posterior_kl"][k] for v in subset]))
            total = item["global_path_kl"][k]
            point = float(np.mean([v["log_pixel_probability"][k]-v["log_pixel_probability"][1-k] for v in subset]))
            per_identity.append([total,post,total-post,point])
        result = np.asarray(per_identity)
        avg = result.mean(0)
        out[name] = {"mean_exact_path_kl":float(avg[0]),"mean_conditional_kl_from_sampled_pixels":float(avg[1]),
                     "rb_pixel_kl_estimate":float(avg[2]),"direct_pixel_log_ratio_mean":float(avg[3]),
                     "estimated_path_inside_pixel_share":float(avg[1]/avg[0]),
                     "same_pixel_share_by_identity":(result[:,1]/result[:,0]).tolist(),
                     "independent_identities":len(result),"draws_from_this_law":len(result)*len(DRAWS)}
    return out


def run(out):
    master = read(SOURCE/"manifest.json")
    previous = read(SOURCE/"analysis.json")
    assert sha(SOURCE/"manifest.json") == previous["manifest_sha256"]
    assert master["identity_namespace"] == "mbpe-endpoint24-dev-v1" and len(master["rows"]) == 18
    assert not master["reference_loaded"] and not master["official_manifest_accessed"]
    vocab = FIT80/"fit80-bpe.json"
    assert sha(vocab) == master["vocabulary_sha256"]
    loaded = table(vocab)
    _,words,_,_ = loaded
    scope = {k:previous["packets"][k] for k in master["rows"]}
    record = {"source_manifest_sha256":sha(SOURCE/"manifest.json"),"packets":scope,
              "law_order":LAWS,"panel_slots":PANEL_SLOTS,"draw_indices":DRAWS,
              "reference_loaded":False,"formal_manifest_loaded":False,
              "implementation_sha256":sha(Path(__file__)),"tokenizers_version":tokenizers_version,
              "vocabulary_sha256":sha(vocab)}
    write = pilot.baseline.roles.source.write_result
    write(out/"frozen.json",record)
    started = perf_counter()
    control = small_controls()
    write(out/"toy.json",control)
    rows, all_canonical, raw_example = [], [], None
    for key,digest in scope.items():
        path = SOURCE/"objects"/f"{key}.npz"
        assert sha(path)==digest
        take = master["rows"][key]["slot"] in PANEL_SLOTS
        with np.load(path,allow_pickle=False) as packet:
            meta = json.loads(packet["meta"].item())
            assert meta["identity"] == master["rows"][key] and meta["valid_endpoints"] == 32
            ids, rgb = packet["ids"], packet["rgb"]
            logits = packet["logits"] if take else None
        assert ids.shape[:2]==(2,16) and rgb.shape==(2,16,32,32,3)
        scans = pilot.baseline.roles.vq.scan(rgb.reshape(-1,32,32,3).transpose(0,3,1,2))
        canonical = encode(loaded,scans)
        n = ids.shape[-1]
        for c,(tok,canon,data) in enumerate(zip(ids.reshape(32,n),canonical,scans,strict=True)):
            np.testing.assert_array_equal(pilot.pixel_rows(words,tok),data)
            all_canonical.append({"identity":key,"origin":LAWS[c//16],"draw":c%16,"sampled_count":n,
                                  "canonical_count":len(canon),"same_as_canonical":np.array_equal(tok,canon)})
        if not take:
            continue
        tick = perf_counter()
        law=FrozenLaws(logits,words,TARGET)
        np.testing.assert_allclose(law.logz,meta["log_length_event_probability"],rtol=0,atol=1e-9)
        total,error=law.global_kl()
        result = {"identity":key,"positions":n,"extra":law.extra,"global_path_kl":total.tolist(),
                  "normalization_max_error":error,"law_setup_and_global_kl_s":perf_counter()-tick,
                  "law_threshold_arrays_bytes":law.posterior.nbytes+law.norm.nbytes+law.reach.nbytes,
                  "samples":[]}
        for arm,name in enumerate(LAWS):
            for draw in DRAWS:
                k=arm*16+draw
                item=evaluate_image(scans[k].tobytes(),ids[arm,draw],canonical[k],words,law)
                result["samples"].append({"origin":name,"draw":draw,"canonical_count":len(canonical[k]),**item})
        if raw_example is None:
            raw = scans[0]
            bw = [bytes([k]) for k in range(256)]
            uniform = FrozenLaws(np.zeros((TARGET,256),dtype=np.float32),bw,TARGET)
            vpost,vkl,vcount,_,_ = pixel_mass(raw.tobytes(),bw,uniform)
            np.testing.assert_allclose(vpost,uniform.path(raw),rtol=0,atol=1e-8)
            np.testing.assert_allclose(vkl,0.,rtol=0,atol=1e-8)
            assert vcount == 0.
            raw_example = {"source":key,"word_count":TARGET,"uniform_control_log_probability":vpost.tolist(),
                           "log_path_count":vcount,"synthetic_uniform_previous_stage":True}
        rows.append(result)
        write(out/f"{key}.json",result)
        print(key,"log matching path counts",[round(v["log_matching_path_count"],2) for v in result["samples"]],flush=True)
    assert len(rows)==6 and len(all_canonical)==576
    result = summarise(rows)
    write(out/"canonical.json",all_canonical)
    write(out/"report.json",{"path_decomposition":result,"canonical_count":sum(v["same_as_canonical"] for v in all_canonical),
          "same_token_count_as_canonical":sum(v["sampled_count"]==v["canonical_count"] for v in all_canonical),
          "canonical_attempted":576,"pixel_dp_attempted":24,"pixel_dp_success":sum(len(v["samples"]) for v in rows),
          "raw_control":raw_example,"seconds":perf_counter()-started,"frozen_sha256":sha(out/"frozen.json"),
          "working_set_peak_bytes":psutil.Process().memory_info().peak_wset,"cases":rows})
    print(result,flush=True)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--cpu",type=int,required=True)
    args=p.parse_args()
    psutil.Process().cpu_affinity([args.cpu])
    pilot.baseline.roles.source.history.configure_cpu()
    run(args.out)
