"""Hold BPE spatial phase and match each actual VAE reconstruction's amplitude."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import psutil
import torch

import cifar10_fm_codec_spectrum_color as prior


core = prior.core
ROOT = Path("tmp/2026-12-08-cifar-vae-phase-oracle")
LAST = prior.ROOT/"run-r01"
BUDGETS = core.BUDGETS
VARIANTS = ("shape","absolute","color","joint")
N = 32
EDGES = (0,1/16,1/8,1/4,3/8,1/2,3/4)
HIGH = 3
GRID = np.arange(180,221,dtype=np.float64)/200
f = np.fft.fftfreq(N)
RINGS = np.searchsorted(EDGES[1:], np.hypot(f[:,None],f[None,:]),side="right")
MARK = np.arange(len(EDGES)-1)
RING_INDICATORS = (RINGS[...,None]==MARK).astype(np.float64)
RING_INDICATORS[0,0] = 0
MASK_HIGH = RINGS>=HIGH
ENERGY_SCALE = N**4


def spectrum(image):
    values = np.fft.fft2(image,axes=(-3,-2))
    values[...,0,0,:] = 0
    return values


def ring_energy(coefficients):
    power = np.abs(coefficients)**2
    return np.einsum("...xyc,xyk->...kc",power,RING_INDICATORS,optimize=True)/ENERGY_SCALE


def eucl_moments(image):
    return image.mean(axis=(-3,-2)),image.std(axis=(-3,-2))


def phase_error(reference, image):
    other = spectrum(image)
    weights = np.abs(other)**2
    support = (np.abs(reference)>1e-10)&(np.abs(other)>1e-10)
    denominator = weights.sum()
    assert denominator>0
    dot = reference[support]*other[support].conj()
    cosine = np.clip(dot.real/np.abs(dot),-1,1)
    missing = weights[~support].sum()/denominator
    return float((weights[support]*(1-cosine)).sum()/denominator),float(missing)


def matched_template(source,target):
    a,b = ring_energy(source),ring_energy(target)
    if a.min()<=1e-18 or b.min()<=1e-18:
        raise ValueError("A circular band lacks measured RGB8 AC support")
    scale = np.sqrt(b/a)[RINGS]
    amp = source*scale
    np.testing.assert_allclose(ring_energy(amp),b,rtol=1e-10,atol=1e-10)
    low = np.fft.ifft2(np.where(MASK_HIGH[...,None],0,amp),axes=(0,1))
    high = np.fft.ifft2(np.where(MASK_HIGH[...,None],amp,0),axes=(0,1))
    assert max(np.abs(low.imag).max(),np.abs(high.imag).max())<1e-10
    return low.real,high.real,b


def fixed_grid(low,high,target_energy,dc,rms,*,absolute):
    """Use only realized RGB8 high-frequency error to choose a fixed grid point."""
    lo,hi = target_energy[:HIGH].sum(0),target_energy[HIGH:].sum(0)
    denom = np.sqrt(lo[None,:]+GRID[:,None]**2*hi[None,:])
    floating = (low[None]+GRID[:,None,None,None]*high[None])
    floating = dc[None,None,None,:]+floating*(rms/denom)[:,None,None,:]
    rgb = np.rint(np.clip(floating,0,255)).astype(np.uint8)
    realized = ring_energy(spectrum(rgb))
    high_power = realized[:,HIGH:,:].sum(axis=1)
    objective = high_power if absolute else high_power/realized.sum(axis=1)
    wanted = hi if absolute else hi/(hi+lo)
    mismatch = np.abs(objective/wanted-1)
    chosen = np.array([np.lexsort((GRID,np.abs(GRID-1),mismatch[:,ch]))[0] for ch in range(3)])
    return (np.stack([rgb[i,:,:,c] for c,i in enumerate(chosen)],axis=-1),
            np.stack([floating[i,:,:,c] for c,i in enumerate(chosen)],axis=-1), GRID[chosen])


def inspect_case(a, variant, mask_phase, target_energy, dc,rms, gain, *, absolute):
    target_total = target_energy.sum(0)
    target_shares = target_energy/target_total
    resulting = ring_energy(spectrum(variant))
    shares = resulting/resulting.sum(0)
    hv = resulting[HIGH:].sum(0)
    ht = target_energy[HIGH:].sum(0)
    if not absolute:
        hv,ht = hv/resulting.sum(0),ht/target_total
    high_relative = (hv-ht)/ht
    pooled_relative = float(hv.sum()/ht.sum()-1)
    share_l1 = np.abs(shares-target_shares).sum(0)
    mean,std = eucl_moments(variant)
    input_mean,input_std = eucl_moments(a)
    calc = {
        "actual_high":hv.tolist(),"target_high":ht.tolist(),"channel_high_relative_error":high_relative.tolist(),
        "pooled_high_relative_error":pooled_relative, "absolute_hf_comparison":absolute,
        "max_band_share_l1":float(share_l1.max()),"band_share_l1":share_l1.tolist(),
        "mean_error_to_spec":(mean-dc).tolist(),"std_error_to_spec":(std-rms).tolist(),
        "actual_mean_change_from_bpe":(mean-input_mean).tolist(),
        "actual_std_change_from_bpe":(std-input_std).tolist(),
        "phase_weighted_disagreement":phase_error(spectrum(a),variant)[0],
    }
    matched = np.max(np.abs(mean-dc))<=.25 and np.max(np.abs(std-rms))<=.5
    if gain is not None:
        outside = (mask_phase<0)|(mask_phase>255)
        plain,missing = phase_error(spectrum(a),mask_phase)
        rounded,round_missing = phase_error(spectrum(a),variant)
        assert plain < 1e-11 and missing < 1e-11
        calc.update({"float_clipped_fraction":float(outside.mean()),"float_phase_weighted_disagreement":plain,
                     "uint8_unsupported_power":round_missing,"phase_weighted_disagreement":rounded,
                     "pixel_only_high_adjustment":gain.tolist()})
        matched &= (np.max(np.abs(high_relative))<=.01 and abs(pooled_relative)<=.01 and share_l1.max()<=.02)
    else:
        calc["float_clipped_fraction"] = float(((mask_phase<0)|(mask_phase>255)).mean())
    calc["matched"] = bool(matched)
    return calc


def images_for_one(original,actual):
    source,target = spectrum(original),spectrum(actual)
    low,high,energy = matched_template(source,target)
    old_mean,old_std = eucl_moments(original)
    new_mean,new_std = eucl_moments(actual)
    assert (old_std>0).all() and (new_std>0).all()
    out,measure = {},{}
    for name,dc,std,absolute in (("shape",old_mean,old_std,False),
                                 ("absolute",old_mean,new_std,True),
                                 ("joint",new_mean,new_std,True)):
        rgb,floating,gain = fixed_grid(low,high,energy,dc,std,absolute=absolute)
        out[name] = rgb
        measure[name] = inspect_case(original,rgb,floating,energy,dc,std,gain,absolute=absolute)
    floated_color = (original-old_mean)*(new_std/old_std)+new_mean
    color = np.rint(np.clip(floated_color,0,255)).astype(np.uint8)
    out["color"] = color
    measure["color"] = inspect_case(original,color,floated_color,ring_energy(source),
                                    new_mean,new_std,None,absolute=False)
    return out,measure


def verify_archived_bpe(originals, identities, loaded):
    audit = {}
    for power,images in originals.items():
        if power==39:
            folder = core.middle.MID/"bpe"
            items = core.read(folder/"samples.json")["rows"]
            indexed = {r["identity"]:(Path(r["path"]),r["sha256"]) for r in items if r["failure"] is None}
        else:
            folder = core.cover.PREVIOUS
            cell = f"291203_{power}"
            items = core.read(folder/f"cell-{cell}.json")
            indexed = {r["identity"]:(folder/"paths"/f"{cell}-{i:02d}.npz",r["output_sha256"])
                       for i,r in enumerate(items) if r["failure"] is None}
        audit[power] = []
        for identity,image in zip(identities,images,strict=True):
            file,digest = indexed[identity]
            assert core.sha(file)==digest
            with np.load(file,allow_pickle=False) as p:
                np.testing.assert_array_equal(p["exact_rgb"],image)
                ids = p["exact_ids"]
            np.testing.assert_array_equal(core.decode(loaded[1],ids),image)
            audit[power].append({"identity":identity,"token_count":len(ids),"sha256":digest,
                                 "rgb_sha256":core.cover.array_hash(image)})
    return audit


def prepare(out):
    out.mkdir(parents=True,exist_ok=False)
    identity = core.read(LAST/"manifest.json")
    upstream = core.read(LAST/"report.json")
    assert upstream["recorded_real_vae_posterior_offset"]==3 and not upstream["formal_data_read"]
    bank = LAST/"variants-rgb8.npz"
    assert core.sha(bank)==upstream["rgb8_sha256"]
    words = core.bpe.table(core.cover.FIT80/"fit80-bpe.json")
    with np.load(bank,allow_pickle=False) as p:
        original = {b:core.cover.rgb8(p[f"{b}_base"],12) for b in BUDGETS}
        actual = {b:core.cover.rgb8(p[f"{b}_vae_codec"],12) for b in BUDGETS}
    checks = verify_archived_bpe(original,identity["identities"],words)
    saved,metrics = {},{}
    for power in BUDGETS:
        assert prior.check_lossless(original[power],words)==12
        metrics[power] = []
        buffer = {key:[] for key in VARIANTS}
        saved[f"{power}_base"],saved[f"{power}_actual"] = original[power],actual[power]
        for name,a,b in zip(identity["identities"],original[power],actual[power],strict=True):
            out_case,stat = images_for_one(a,b)
            metrics[power].append({"identity":name,"variants":stat,
                                   "original_rgb_sha256":core.cover.array_hash(a),
                                   "true_vae_rgb_sha256":core.cover.array_hash(b)})
            for k,v in out_case.items():
                buffer[k].append(v)
        for name,val in buffer.items():
            saved[f"{power}_{name}"] = np.stack(val)
        print(power,{k:sum(x["variants"][k]["matched"] for x in metrics[power]) for k in VARIANTS},flush=True)
    np.savez_compressed(out/"oracle-rgb8.npz",**saved)
    paths = (Path(__file__),ROOT/"protocol.md",LAST/"manifest.json",LAST/"report.json",bank,
             core.cover.FIT80/"fit80-bpe.json")
    core.save(out/"pixel-contract.json",{"sources":{str(path):core.sha(path) for path in paths},
             "identities":identity["identities"],"reference_ids":identity["reference_ids"],"original_tokens":checks,
             "metrics":metrics,"oracle_rgb8_sha256":core.sha(out/"oracle-rgb8.npz"),
             "deit_used_during_prepare":False,"formal_data_read":False})


def score_one(values,ref,labels,keep):
    rng = np.random.default_rng(core.BOOT_SEED)
    gw = core.frequencies(rng,np.zeros(len(keep),dtype=np.uint8),core.DRAWS)
    rw = core.frequencies(rng,labels,core.DRAWS)
    table = {key:prior.stats(x[keep],ref,gw,rw) for key,x in values.items()}
    baseline,bdraw = table["base"]
    target,tdraw = table["actual"]
    output = {"mmd":{k:prior.summarize(*r) for k,r in table.items()},"effects":{}}
    for key in VARIANTS:
        score,draw = table[key]
        output["effects"][key] = {"delta":prior.summarize(score-baseline,draw-bdraw),
            "remaining_vs_codec":prior.summarize(score-target,draw-tdraw),
            "relative_fraction_point":float((score-baseline)/(target-baseline)),
            "half_gain_difference":prior.summarize(score-.5*(baseline+target),draw-.5*(bdraw+tdraw))}
    return output


def evaluate(out):
    lock = core.read(out/"pixel-contract.json")
    assert not lock["deit_used_during_prepare"] and not lock["formal_data_read"]
    assert all(core.sha(Path(f))==h for f,h in lock["sources"].items())
    assert core.sha(out/"oracle-rgb8.npz")==lock["oracle_rgb8_sha256"]
    ref_file = core.cover.GALLERY/"panel.npz"
    refs_proof = core.read(core.cover.GALLERY/"report.json")
    assert core.sha(ref_file)==refs_proof["panel_sha256"]
    assert not refs_proof["formal_reference_or_output_read"]
    with np.load(ref_file,allow_pickle=False) as f:
        reference,labels = f["truth"],f["labels"]
    assert [core.cover.array_hash(im) for im in reference]==lock["reference_ids"]
    words = core.bpe.table(core.cover.FIT80/"fit80-bpe.json")
    assert prior.check_lossless(reference,words)==20
    proc = core.ViTImageProcessor.from_pretrained(str(core.cover.ASSET),local_files_only=True)
    network = core.ViTForImageClassification.from_pretrained(str(core.cover.ASSET),local_files_only=True).eval()
    ref = core.cover.features(reference,network,proc)
    previous_features = LAST/"variants-features.npz"
    assert core.sha(previous_features)==core.read(LAST/"report.json")["features_sha256"]
    saved,results = {"reference":ref,"labels":labels},{}
    with np.load(out/"oracle-rgb8.npz",allow_pickle=False) as rgb, np.load(previous_features,allow_pickle=False) as old:
        np.testing.assert_array_equal(ref,old["reference"])
        for power in BUDGETS:
            values = {name:core.cover.features(rgb[f"{power}_{name}"],network,proc)
                      for name in ("base","actual",*VARIANTS)}
            np.testing.assert_array_equal(values["base"],old[f"{power}_base"])
            np.testing.assert_array_equal(values["actual"],old[f"{power}_vae_codec"])
            for name,v in values.items():
                saved[f"{power}_{name}"] = v
            metrics = lock["metrics"][str(power)]
            matched = {name:[i for i,r in enumerate(metrics) if r["variants"][name]["matched"]] for name in VARIANTS}
            shared = [i for i in range(12) if all(i in matched[name] for name in VARIANTS)]
            results[power] = {"matched_by_variant":{k:[lock["identities"][i] for i in ids] for k,ids in matched.items()},
                "full":score_one(values,ref,labels,np.arange(12)),"same_all_variant_ids":[lock["identities"][i] for i in shared],
                "same_all_matched":score_one(values,ref,labels,np.array(shared)) if len(shared)>=6 else None}
            print(power,{k:round(v["estimate"],4) for k,v in results[power]["full"]["mmd"].items()},flush=True)
    np.savez_compressed(out/"features.npz",**saved)
    core.save(out/"report.json",{"cases":results,"locked_pixel_contract_sha256":core.sha(out/"pixel-contract.json"),
                                "features_sha256":core.sha(out/"features.npz"),"formal_data_read":False,
                                "bpe_originals_verified_per_budget":12,"reference_roundtrip_each":20,
                                "reference_denominator":20,"generated_denominator_each":12,"device":"cpu"})


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--phase",choices=("prepare","evaluate"),required=True)
    p.add_argument("--out",type=Path,required=True)
    args = p.parse_args()
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    torch.set_num_threads(1)
    (prepare if args.phase=="prepare" else evaluate)(args.out)
