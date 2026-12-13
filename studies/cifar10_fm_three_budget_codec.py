"""Separate real codec drift from generation across three exclusive budgets."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import psutil
import torch
from transformers import ViTForImageClassification, ViTImageProcessor

import cifar10_fm_reference_coverage as cover
import cifar10_fm_five_exclusive39 as middle
import cifar10_bpe_fit_exposure as bpe
from cifar10_fm_blind_decision import frequencies, kernel
from cifar10_fm_cost_ledger import FROZEN, read, sha, validate_panel
from cifar10_fm_endpoint_conditional import decode
from cifar10_fm_five_exclusive38 import CODECS, codec_model, vq
from cifar10_fm_length_template import save


ROOT = Path("tmp/2026-12-08-cifar-three-budget-codec")
BUDGETS = (38,39,40)
NAMES = ("raw","exact","bpe","pixel","vae","vq")
LATENT = ("vae","vq")
BOOT_SEED, DRAWS = 291203263, 999
TERMS = ("total","generator_to_reconstruction","codec_to_original","signed_cross","net_codec")


def weighted(gram, a, b, *, paired_diagonal=False):
    if a.shape[1] != len(gram) or b.shape[1] != gram.shape[1]:
        raise ValueError("Kernel shape differs from sample weights")
    count = a.sum(axis=1)*b.sum(axis=1)
    value = ((a @ gram)*b).sum(axis=1)
    if paired_diagonal:
        if gram.shape[0] != gram.shape[1] or not np.array_equal(a,b):
            raise ValueError("Paired kernel terms require the same identity/slot weights")
        count -= a.sum(axis=1)
        value -= a @ gram.diagonal()
    if np.any(count <= 0):
        raise ValueError("Insufficient kernel sample count")
    return value/count


class Decomposition:
    def __init__(self,g,c,r):
        self.g,self.c,self.r = g,c,r
        self.gg,self.cc,self.rr = kernel(g,g),kernel(c,c),kernel(r,r)
        self.gc,self.gr,self.cr = kernel(g,c),kernel(g,r),kernel(c,r)

    def evaluate(self,gen=None,ref=None,*,unbiased=False):
        gen = np.ones((1,len(self.g))) if gen is None else gen
        ref = np.ones((1,len(self.r))) if ref is None else ref
        gg = weighted(self.gg,gen,gen,paired_diagonal=unbiased)
        cc = weighted(self.cc,ref,ref,paired_diagonal=unbiased)
        rr = weighted(self.rr,ref,ref,paired_diagonal=unbiased)
        cr = weighted(self.cr,ref,ref,paired_diagonal=unbiased)
        gc = weighted(self.gc,gen,ref)
        gr = weighted(self.gr,gen,ref)
        total = gg+rr-2*gr
        generator = gg+cc-2*gc
        codec = cc+rr-2*cr
        signed = 2*(gc-gr-cc+cr)
        net = total-generator
        np.testing.assert_allclose(total,generator+codec+signed,atol=1e-11,rtol=0)
        np.testing.assert_allclose(net,codec+signed,atol=1e-11,rtol=0)
        return np.column_stack((total,generator,codec,signed,net))


def summary(point,samples):
    a,b = np.quantile(samples,[.025,.975],axis=0)
    return {key: {"estimate":float(p),"conditional_95_basic":[float(2*p-hi),float(2*p-lo)]}
            for key,p,lo,hi in zip(TERMS,point,a,b,strict=True)}


def deletion(probe,n_ref,labels,*,unbiased):
    g = len(probe.g)
    def pick(n, indices):
        matrix = np.ones((len(indices),n))
        for i,drop in enumerate(indices):
            matrix[i,drop] = 0
        return matrix
    return {
        "generator": probe.evaluate(pick(g,range(g)),np.ones((g,n_ref)),unbiased=unbiased),
        "reference": probe.evaluate(np.ones((n_ref,g)),pick(n_ref,range(n_ref)),unbiased=unbiased),
        "class": probe.evaluate(np.ones((10,g)),pick(n_ref,[np.flatnonzero(labels==i) for i in range(10)]),
                                unbiased=unbiased),
    }


def ranges(data):
    return {term:{"minimum":float(lo),"maximum":float(hi),"negative":int((data[:,i]<0).sum()),
                  "positive":int((data[:,i]>0).sum())}
            for i,(term,lo,hi) in enumerate(zip(TERMS,data.min(axis=0),data.max(axis=0),strict=True))}


def check_math():
    ref = np.asarray([[0.],[1.],[1.5]])
    codec = ref+.4
    toward = Decomposition(ref,codec,ref)
    empirical = toward.evaluate()[0]
    assert abs(empirical[0])<1e-12 and empirical[2]>0 and empirical[3]<0
    close = Decomposition(codec,codec,ref).evaluate()[0]
    assert abs(close[1])<1e-12 and abs(close[3])<1e-12
    # Same draw slots may duplicate underlying indices, while the self-slot
    # diagonal is still removed in both R and C and their paired cross term.
    ix = [0,0,2]
    weighted_ = toward.evaluate(np.array([[2.,0.,1.]]),np.array([[2.,0.,1.]]),unbiased=True)
    direct = Decomposition(ref[ix],codec[ix],ref[ix]).evaluate(unbiased=True)
    np.testing.assert_allclose(weighted_,direct,atol=1e-12,rtol=0)
    matrix = kernel(codec,ref)
    assert abs(matrix.mean()-(matrix.sum()-matrix.trace())/6)>1e-3
    wrong_order = Decomposition(ref,codec[::-1],ref).evaluate(unbiased=True)
    assert abs(wrong_order[0,2]-toward.evaluate(unbiased=True)[0,2])>1e-3
    try:
        toward.evaluate(np.asarray([[1.,0,0]]),np.ones((1,len(ref))),unbiased=True)
    except ValueError:
        pass
    else:
        raise AssertionError("Invalid U sample denominator accepted")
    return {"negative_signed_cross_with_identical_photos": empirical.tolist(),
            "codec_only_with_generated_equal_reconstruction": close.tolist(),
            "duplicated_bootstrap_slot_verified": True, "paired_diagonal_changes_codec_term": True,
            "bad_denominator_rejected": True}


def load_sources(out):
    roles = read(FROZEN)["roles"]
    root = cover.OUT/"run-r01"
    mid = middle.OUT/"run-r01"
    exact_mid = middle.MID
    rec = cover.GALLERY
    rec_meta = read(rec/"manifest.json")
    fixed = read(cover.ATTRIBUTION/"manifest.json")["identities"]
    identities = [i["identity"] for i in fixed]
    assert rec_meta["fit"]==roles["fit"] and rec_meta["ref_keys"]==roles["seen_diagnostic"]
    assert not rec_meta["formal_reference_or_output_read"]
    assert all(sha(cover.ASSET/p)==h for p,h in rec_meta["feature_assets"].items())
    meta = read(mid/"quality.json")
    assert not meta["formal_reference_read"] and meta["identities"]==identities
    assert meta["training_seed"]==middle.SEED and sha(mid/"features.npz")==meta["features_sha256"]
    before = read(root/"binding.json")
    assert before["all_identities"]==identities and before["references"]==rec_meta["ref_keys"]
    assert sha(root/"pixels.npz")==before["pixels_sha256"] and not before["formal_data"]
    assert sha(rec/"panel.npz")==read(rec/"report.json")["panel_sha256"]
    files = [Path(__file__), ROOT/"protocol.md", FROZEN, root/"pixels.npz",root/"binding.json",
             rec/"panel.npz",rec/"manifest.json",rec/"report.json",mid/"quality.json",mid/"features.npz",
             cover.FIT80/"fit80-bpe.json",cover.ATTRIBUTION/"manifest.json"]
    files.extend(cover.ASSET/v for v in rec_meta["feature_assets"])
    with np.load(rec/"panel.npz",allow_pickle=False) as p:
        references = {key:cover.rgb8(p[key],20) for key in ("truth","raw","bpe","vae","vae_mean","vq")}
        rec_features = {key:p[f"{key}_feat"] for key in references}
        labels = p["labels"]
        assert p["ref_keys"].tolist()==rec_meta["ref_keys"]
    assert [cover.array_hash(im) for im in references["truth"]]==rec_meta["ref_keys"]
    assert labels.tolist()==np.repeat(np.arange(10),2).tolist()
    for arm in LATENT:
        proto = CODECS[arm].parent/"codec-protocol.json"
        record = read(proto)
        assert record["fit"]==roles["fit"] and record["seen_diagnostic"]==roles["seen_diagnostic"]
        assert sha(CODECS[arm])==rec_meta["files"][str(CODECS[arm])]
        expected = read(rec/"report.json")["results"][arm]["rows"]
        assert [r["source_sha256"] for r in expected]==rec_meta["ref_keys"]
        assert [r["rgb_sha256"] for r in expected]==[cover.array_hash(im) for im in references[arm]]
        files += [CODECS[arm],proto]
    all_rgb = {}
    for power in (38,40):
        path = cover.FIVE_ROUTES[power]
        sample, _ = cover.collect(power,fixed)
        aux = read(path/"quality.json")
        assert sha(path/"features.npz")==aux["features_sha256"]
        for arm in ("vae","vq"):
            files += [path/arm/"endpoint.npz",path/arm/"samples.json"]
        files += [path/"quality.json",path/"preflight.json"]
        with np.load(root/"pixels.npz",allow_pickle=False) as prior:
            np.testing.assert_array_equal(prior["reference"],references["truth"])
            for arm,value in sample.items():
                np.testing.assert_array_equal(value,prior[f"{power}_{arm}"])
                all_rgb[power,arm] = value
            exact = cover.rgb8(prior[f"{power}_exact"],12)
            assert [cover.array_hash(im) for im in exact]==[r["exact"]["rgb_sha256"]
                                                            for r in before["streams"][str(power)]]
            all_rgb[power,"exact"] = exact
    current = read(mid/"preflight.json")
    assert current["identities"]==fixed and current["roles"]["seen_diagnostic"]==roles["seen_diagnostic"]
    for arm in ("raw","bpe","pixel","vae","vq"):
        folder = (mid if arm in ("vae","pixel") else exact_mid)/arm
        packet = folder/"endpoint.npz"
        source = read(folder/"samples.json")
        assert source["successes"]==source["attempted"]==12 and sha(packet)==source["endpoint_sha256"]
        assert all(r["failure"] is None and r["steps"]==16 and all(r[k]==v for k,v in item.items())
                   for r,item in zip(source["rows"],fixed,strict=True))
        with np.load(packet,allow_pickle=False) as a:
            rgb = cover.rgb8(a["rgb"],12)
            assert [cover.array_hash(im) for im in rgb]==[r["rgb_sha256"] for r in source["rows"]]
            all_rgb[39,arm] = rgb
            if arm=="bpe":
                all_rgb[39,"exact"] = cover.rgb8(a["exact_rgb"],12)
        files += [packet,folder/"samples.json"]
    low_pre,high_pre = (read(cover.FIVE_ROUTES[k]/"preflight.json") for k in (38,40))
    total_flop = {38:low_pre["exclusive_work"],39:current["costs"],40:high_pre["costs"]}
    for power,work in total_flop.items():
        validate_panel(work,2**power)
    save(out/"manifest.json",{"identities":identities,"reference_ids":rec_meta["ref_keys"],"labels":labels.tolist(),
                             "actual_costs_flop":total_flop,"training_seed":middle.SEED,
                             "sources":{str(f):sha(f) for f in files},"formal_data_read":False})
    with np.load(mid/"features.npz",allow_pickle=False) as features:
        old = {key:features[key] for key in features.files}
    return references,rec_features,labels,all_rgb,old,meta["quality"]


@torch.inference_mode()
def transcode(images,seed_offset):
    raw = vq.codec.source.codecs.vq.scan(images.transpose(0,3,1,2))
    pixels = vq.pixels(raw)
    vae = codec_model("vae")
    mean,_,sample = middle.vae.encode(vae,pixels,middle.vae.noise(len(images),seed_offset))
    quant = codec_model("vq")
    codes,_ = vq.encode_and_check(quant,pixels,torch.device("cpu"))
    return {"vae_mean":vq.codec.rgb8(vae.decoder(mean)).numpy(),
            "vae":vq.codec.rgb8(vae.decoder(sample)).numpy(),
            "vq":vq.codec.rgb8(quant.decode(codes)).numpy()}


def run(out):
    out.mkdir(parents=True,exist_ok=False)
    references,old_rec,labels,pixels,old,old_scores = load_sources(out)
    raw = vq.codec.source.codecs.vq.scan(references["truth"].transpose(0,3,1,2))
    loaded = bpe.table(cover.FIT80/"fit80-bpe.json")
    bpe_tokens = bpe.encode(loaded,raw)
    for arm, tokens in (("raw",raw),("bpe",bpe_tokens)):
        check = np.stack([decode(loaded[1],row) for row in tokens])
        np.testing.assert_array_equal(check,references["truth"])
        np.testing.assert_array_equal(check,references[arm])
    processor = ViTImageProcessor.from_pretrained(str(cover.ASSET),local_files_only=True)
    extractor = ViTForImageClassification.from_pretrained(str(cover.ASSET),local_files_only=True).eval()
    def feat(images):
        return cover.features(images,extractor,processor)
    ref = {k:feat(v) for k,v in references.items()}
    generated = {k:feat(v) for k,v in pixels.items()}
    for name,value in ref.items():
        np.testing.assert_allclose(value,old_rec[name],atol=1e-6,rtol=0)
    for (power,arm),value in generated.items():
        np.testing.assert_allclose(value,old[f"{power}_{arm}"],atol=1e-6,rtol=0)
    np.testing.assert_array_equal(ref["raw"],ref["truth"])
    np.testing.assert_array_equal(ref["bpe"],ref["truth"])

    rng = np.random.default_rng(BOOT_SEED)
    gw = frequencies(rng,np.zeros(12,dtype=np.uint8),DRAWS)
    rw = frequencies(rng,labels,DRAWS)
    primary = {}
    saved = {"reference":ref["truth"],"labels":labels,**{k+"_ref":ref[k] for k in ref if k!="truth"}}
    for u in (False,True):
        name = "paired_u" if u else "empirical_v"
        point,samples,drop,change = {},{},{},{}
        for (power,arm),value in generated.items():
            probe = Decomposition(value,ref[arm] if arm in LATENT else ref["truth"],ref["truth"])
            key = f"{power}_{arm}"
            point[power,arm] = probe.evaluate(unbiased=u)[0]
            samples[power,arm] = probe.evaluate(gw,rw,unbiased=u)
            if u:
                np.testing.assert_allclose(point[power,arm][0],old_scores[key],atol=2e-7,rtol=0)
            if arm in LATENT:
                drop[power,arm] = deletion(probe,len(labels),labels,unbiased=u)
            else:
                np.testing.assert_allclose(point[power,arm][2:],0,atol=1e-11,rtol=0)
            saved[key] = value
        for arm in LATENT:
            np.testing.assert_allclose(np.stack([samples[p,arm][:,2] for p in BUDGETS]),
                                       np.tile(samples[38,arm][:,2],(3,1)),atol=1e-11,rtol=0)
            for a,b in ((38,39),(39,40),(38,40)):
                key = f"{arm}_{a}_to_{b}"
                change[key] = summary(point[b,arm]-point[a,arm],samples[b,arm]-samples[a,arm])
                change[key]["deletions"] = {k:ranges(drop[b,arm][k]-drop[a,arm][k]) for k in drop[b,arm]}
        primary[name] = {"scores":{f"{p}_{a}":summary(v,samples[p,a]) for (p,a),v in point.items()},
                         "deletions":{f"{p}_{a}":{k:ranges(v) for k,v in values.items()} for (p,a),values in drop.items()},
                         "changes":change}

    # Hold sampling and finished pixels fixed. Only the image codec varies.
    postproc, images_out = {},{}
    for power in BUDGETS:
        baseline = Decomposition(generated[power,"exact"],ref["truth"],ref["truth"])
        old_score = baseline.evaluate(unbiased=True)[0,0]
        old_boot = baseline.evaluate(gw,rw,unbiased=True)[:,0]
        for name,rgb in transcode(pixels[power,"exact"],3).items():
            key = f"{power}_{name}"
            images_out[key] = rgb
            value = feat(rgb)
            saved[key+"_postprocess_exact_bpe"] = value
            path = Decomposition(value,ref["truth"],ref["truth"])
            new_score = path.evaluate(unbiased=True)[0,0]
            delta = new_score-old_score
            draws = path.evaluate(gw,rw,unbiased=True)[:,0]-old_boot
            a,b = np.quantile(draws,[.025,.975])
            postproc[key] = {"before":old_score,"after":new_score,"difference":delta,
                            "conditional_95_basic":[float(2*delta-b),float(2*delta-a)]}

    normal = references["truth"].astype(np.int16)
    noise = references["vae"].astype(np.int16)-references["vae_mean"].astype(np.int16)
    noise = np.roll(noise,1,axis=0)
    rr = ref["truth"]
    fixtures = {"math":check_math()}
    for sign in (1,-1):
        shifted = np.clip(normal+sign*noise,0,255).astype(np.uint8)
        alt = feat(shifted)
        d = Decomposition(rr,alt,rr).evaluate()[0]
        assert abs(d[0])<1e-11 and d[2]>0 and d[3]<0
        fixtures[f"fixed_photo_noise_{sign}"] = dict(zip(TERMS,d.tolist(),strict=True))
        images_out[f"fixed_photo_noise_{sign}"] = shifted
    np.savez_compressed(out/"features.npz",**saved)
    np.savez_compressed(out/"postprocess-rgb8.npz",**images_out)
    save(out/"report.json",{"budgets":BUDGETS,"primary":primary,"postprocess_same_bpe":postproc,
        "controls":fixtures,"gen_each":12,"ref_each":20,"feature_count":len(generated),
        "raw_roundtrips":20,"bpe_roundtrips":20,"posterior_noise_offset":3,
        "features_sha256":sha(out/"features.npz"),"postprocess_rgb8_sha256":sha(out/"postprocess-rgb8.npz"),
        "bootstrap":{"draws":DRAWS,"seed":BOOT_SEED,
                     "denominators":"GG m(m-1); CC RR paired CR n(n-1); GC GR m*n; resampled slots"},
        "formal_data_read":False,"device":"cpu"})
    print("Verified original U totals, net codec and paired trends for three budgets.",flush=True)
    for arm in LATENT:
        for p in BUDGETS:
            print(p,arm,[round(primary["paired_u"]["scores"][f"{p}_{arm}"][key]["estimate"],6)
                         for key in TERMS],flush=True)


if __name__=="__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    torch.set_num_threads(1)
    run(args.out)
