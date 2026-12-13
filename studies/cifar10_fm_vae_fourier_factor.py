"""Freeze exact Fourier magnitude/phase controls before reading any scores."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import psutil
import torch

import cifar10_fm_vae_phase_oracle as prior


core = prior.core
ROOT = Path("tmp/2026-12-08-cifar-vae-fourier-factor")
LAST = prior.ROOT/"run-r01"
RGB8 = "factor-rgb8.npz"
CELLS = ("AA","CA","AC","CC")
MODES = (*CELLS,"wrong","radial","base")
ZERO = 1e-10
NEG = (-np.arange(prior.N)) % prior.N


def conjugate_partner(a):
    return np.conj(a[NEG[:,None],NEG[None,:],:])


def hermitian(a):
    return (a+conjugate_partner(a))*.5


def spectrum(image):
    return hermitian(prior.spectrum(image))


def phase_factor(coeff):
    amplitude = np.abs(coeff)
    return np.divide(coeff,amplitude,out=np.ones_like(coeff),where=amplitude>ZERO)


def normed_original_amp(source, target):
    c = np.abs(source)
    d = np.abs(target)
    a,b = (np.square(t).sum(axis=(0,1)) for t in (c,d))
    if (a<=0).any() or (b<=0).any():
        raise ValueError("Degenerate channel AC energy")
    return c*np.sqrt(b/a)


def phase_error(target, actual):
    weight = np.abs(target)**2
    similarity = (phase_factor(actual)*phase_factor(target).conj()).real
    similarity = np.where(np.abs(actual)>ZERO,np.clip(similarity,-1,1),0)
    return float((weight*(1-similarity)).sum()/weight.sum())


def measure(real, target, dc, std, floating=None, missing=0.0):
    coeff = spectrum(real)
    amp, realized_amp = np.abs(target), np.abs(coeff)
    norm_l2 = np.sqrt(np.square(realized_amp-amp).sum(axis=(0,1))/np.square(amp).sum(axis=(0,1)))
    hi_target, hi_actual = (np.square(np.abs(v[prior.MASK_HIGH])).sum(axis=0) for v in (target,coeff))
    error_channel = hi_actual/hi_target-1
    error_pool = float(hi_actual.sum()/hi_target.sum()-1)
    got_dc,got_std = prior.eucl_moments(real)
    decorrelation = phase_error(target,coeff)
    clip = int(((floating<0)|(floating>255)).sum()) if floating is not None else None
    passed = (clip==0 and np.abs(got_dc-dc).max()<=.25 and np.abs(got_std-std).max()<=.5
              and norm_l2.max()<=.035 and abs(error_pool)<=.02 and np.abs(error_channel).max()<=.03
              and decorrelation<=.005 and missing<=.001)
    return {"shape":list(real.shape),"dtype":str(real.dtype),"ranges":[int(real.min()),int(real.max())],
            "clipped_channels":clip,"mean_error_rgb8":(got_dc-dc).tolist(),"std_error_rgb8":(got_std-std).tolist(),
            "per_freq_amp_l2_relative_channel":norm_l2.tolist(),"high_relative_channel":error_channel.tolist(),
            "high_relative_pooled":error_pool,"phase_weighted_disagreement":decorrelation,
            "unsupported_phase_energy_fraction":missing,"matched":bool(passed),
            "rgb8_sha256":core.cover.array_hash(real)}


def pair_transform(amp, donor, dc, std):
    raw = amp*phase_factor(donor)
    target = hermitian(raw)
    # The only correction is machine-rounding conjugate symmetry.
    np.testing.assert_allclose(target,raw,atol=1e-9,rtol=1e-12)
    np.testing.assert_allclose(np.abs(target),amp,atol=1e-9,rtol=1e-12)
    assert np.max(np.abs(target-conjugate_partner(target)))==0
    assert np.max(np.abs(target[np.ix_([0,16],[0,16])].imag))==0
    inv = np.fft.ifft2(target,axes=(0,1))
    imaginary = float(np.abs(inv.imag).max())
    assert imaginary<1e-10
    floating = inv.real+dc
    np.testing.assert_allclose(prior.eucl_moments(floating),[dc,std],atol=1e-10,rtol=0)
    assert phase_error(target,spectrum(floating))<1e-11
    real = np.rint(np.clip(floating,0,255)).astype(np.uint8)
    missing = float(np.square(amp[np.abs(donor)<=ZERO]).sum()/np.square(amp).sum())
    record = measure(real,target,dc,std,floating,missing)
    record["ifft_max_imaginary"] = imaginary
    return real,record


def fixtures():
    y,x = np.indices((32,32))
    edge = np.cos(2*np.pi*x/8)
    a = np.broadcast_to((120+20*edge)[...,None],(32,32,3))
    b = np.broadcast_to((100+12*np.roll(edge,2,axis=1))[...,None],(32,32,3))
    dc,std = prior.eucl_moments(b)
    aa = spectrum(a)
    bb = spectrum(b)
    identity,_ = pair_transform(np.abs(bb),bb,dc,std)
    wrong,_ = pair_transform(np.abs(bb),aa,dc,std)
    truth = np.rint(b).astype(np.uint8)
    assert np.array_equal(identity,truth) and not np.array_equal(wrong,truth)
    np.testing.assert_allclose(np.square(np.abs(spectrum(identity))).sum(),
                               np.square(np.abs(spectrum(wrong))).sum(),rtol=1e-12)
    zeros = np.zeros((32,32,3),dtype=complex)
    assert np.array_equal(phase_factor(zeros),np.ones_like(zeros))
    return {"translated_periodic_texture_same_energy_distinct_pixels":True,"zero_donor_unit_phase_is_real_one":True}


def prepare(out):
    out.mkdir(parents=True,exist_ok=False)
    original_lock = core.read(LAST/"pixel-contract.json")
    old_report = core.read(LAST/"report.json")
    assert not original_lock["formal_data_read"] and not old_report["formal_data_read"]
    assert core.sha(LAST/"pixel-contract.json")==old_report["locked_pixel_contract_sha256"]
    bank = LAST/"oracle-rgb8.npz"
    assert core.sha(bank)==original_lock["oracle_rgb8_sha256"]
    identities = original_lock["identities"]
    table_path = core.cover.FIT80/"fit80-bpe.json"
    loaded = core.bpe.table(table_path)
    with np.load(bank,allow_pickle=False) as p:
        origins = {k:core.cover.rgb8(p[f"{k}_base"],12) for k in prior.BUDGETS}
        actual = {k:core.cover.rgb8(p[f"{k}_actual"],12) for k in prior.BUDGETS}
        radial = {k:core.cover.rgb8(p[f"{k}_joint"],12) for k in prior.BUDGETS}
        old_color = {k:core.cover.rgb8(p[f"{k}_color"],12) for k in prior.BUDGETS}
    old_checks = prior.verify_archived_bpe(origins,identities,loaded)
    saved,results = {},{}
    for power in prior.BUDGETS:
        assert prior.prior.check_lossless(origins[power],loaded)==12
        rows = []
        matrices = {key:[] for key in MODES if key not in ("base","radial")}
        donors = [spectrum(image) for image in actual[power]]
        prior_metrics = original_lock["metrics"][str(power)]
        for i,(key,base,real,phase_c) in enumerate(zip(identities,origins[power],actual[power],donors,strict=True)):
            phase_a = spectrum(base)
            amp_a,amp_c = normed_original_amp(phase_a,phase_c),np.abs(phase_c)
            dc,std = prior.eucl_moments(real)
            donor = (i+5)%len(identities)
            assert donor!=i
            row = {"identity":key,"wrong_phase_source":identities[donor],"cells":{}}
            configs = {"AA":(amp_a,phase_a),"CA":(amp_c,phase_a),"AC":(amp_a,phase_c),
                       "CC":(amp_c,phase_c),"wrong":(amp_c,donors[donor])}
            for name,(amp,phase) in configs.items():
                output,stats = pair_transform(amp,phase,dc,std)
                if name=="CC":
                    np.testing.assert_array_equal(output,real)
                    assert stats["matched"]
                if name=="AA":
                    distance = np.abs(output.astype(np.int16)-old_color[power][i])
                    assert distance.max()<=1
                    row["AA_old_color_rounding_difference_channels"] = int(np.count_nonzero(distance))
                matrices[name].append(output)
                row["cells"][name] = stats
            assert prior_metrics[i]["identity"]==key and prior_metrics[i]["variants"]["joint"]["matched"]
            row["radial_rgb_sha256"] = core.cover.array_hash(radial[power][i])
            rows.append(row)
        saved[f"{power}_base"],saved[f"{power}_radial"] = origins[power],radial[power]
        for key,items in matrices.items():
            saved[f"{power}_{key}"] = np.stack(items)
        results[power] = rows
        print(power,{key:sum(r["cells"][key]["matched"] for r in rows) for key in matrices},flush=True)
    np.savez_compressed(out/RGB8,**saved)
    links = [Path(__file__),ROOT/"protocol.md",LAST/"pixel-contract.json",LAST/"report.json",bank,table_path]
    core.save(out/"pixel-contract.json",{"sources":{str(p):core.sha(p) for p in links},
             "identities":identities,"reference_ids":original_lock["reference_ids"],"original_bpe_tokens":old_checks,
             "cases":results,"fixtures":fixtures(),"factor_rgb8_sha256":core.sha(out/RGB8),
             "formal_data_read":False,"scored_during_prepare":False})


def stats_by_mode(values,reference,labels,keep,mode_names):
    rng = np.random.default_rng(core.BOOT_SEED)
    gw = core.frequencies(rng,np.zeros(len(keep),dtype=np.uint8),core.DRAWS)
    rw = core.frequencies(rng,labels,core.DRAWS)
    return {k:prior.prior.stats(values[k][keep],reference,gw,rw) for k in mode_names}


def difference(table,a,b):
    return prior.prior.summarize(*(x-y for x,y in zip(table[a],table[b],strict=True)))


CONTRASTS = {
    "amplitude_original_phase":("CA","AA"),"amplitude_codec_phase":("CC","AC"),
    "phase_original_amplitude":("AC","AA"),"phase_codec_amplitude":("CC","CA"),
    "total":("CC","AA"),"wrong_minus_codec":("wrong","CC"),
    "wrong_minus_original_phase":("wrong","CA"),"detailed_minus_radial_keep_phase":("CA","radial"),
}


def factorial(table):
    u,v,w,z = (table[k] for k in CELLS)
    interact,amp,phase = [],[],[]
    for aa,ca,ac,cc in zip(u,v,w,z,strict=True):
        d = cc-ca-ac+aa
        a = (ca-aa+cc-ac)/2
        p = (ac-aa+cc-ca)/2
        np.testing.assert_allclose(cc-aa,(ca-aa)+(ac-aa)+d,atol=1e-10,rtol=0)
        np.testing.assert_allclose(cc-aa,a+p,atol=1e-10,rtol=0)
        interact.append(d)
        amp.append(a)
        phase.append(p)
    return {"interaction":prior.prior.summarize(*interact),"amplitude_marginal":prior.prior.summarize(*amp),
            "phase_marginal":prior.prior.summarize(*phase)}


def fixed_score_panel(values,reference,labels,records,identities):
    full = stats_by_mode(values,reference,labels,np.arange(12),MODES)
    matched = {key:[i for i,r in enumerate(records) if r["cells"][key]["matched"]] for key in (*CELLS,"wrong")}
    common = [i for i in range(12) if all(i in matched[k] for k in CELLS)]
    both = stats_by_mode(values,reference,labels,np.asarray(common),CELLS) if len(common)>=6 else None
    pairwise = {}
    for k,(a,b) in CONTRASTS.items():
        idx = [i for i in range(12) if all(i in matched[c] for c in (a,b) if c!="radial")]
        if len(idx)<6:
            continue
        sub = stats_by_mode(values,reference,labels,np.asarray(idx),(a,b))
        pairwise[k] = {"identities":[identities[i] for i in idx],"effect":difference(sub,a,b)}
    return {"matched_ids_by_cell":{k:[identities[i] for i in v] for k,v in matched.items()},
            "scores":{k:prior.prior.summarize(*v) for k,v in full.items()},
            "contrasts":{k:difference(full,a,b) for k,(a,b) in CONTRASTS.items()},
            "factorial_full":factorial(full),"common_four_ids":[identities[i] for i in common],
            "factorial_matched":None if both is None else factorial(both),"paired_matched":pairwise}


def evaluate(out):
    lock = core.read(out/"pixel-contract.json")
    assert not lock["formal_data_read"] and not lock["scored_during_prepare"]
    assert all(core.sha(Path(n))==h for n,h in lock["sources"].items())
    assert core.sha(out/RGB8)==lock["factor_rgb8_sha256"]
    path = core.cover.GALLERY/"panel.npz"
    proof = core.read(core.cover.GALLERY/"report.json")
    assert not proof["formal_reference_or_output_read"] and core.sha(path)==proof["panel_sha256"]
    with np.load(path,allow_pickle=False) as p:
        refs,labels = p["truth"],p["labels"]
    assert [core.cover.array_hash(x) for x in refs]==lock["reference_ids"]
    loaded = core.bpe.table(core.cover.FIT80/"fit80-bpe.json")
    assert prior.prior.check_lossless(refs,loaded)==20
    proc = core.ViTImageProcessor.from_pretrained(str(core.cover.ASSET),local_files_only=True)
    model = core.ViTForImageClassification.from_pretrained(str(core.cover.ASSET),local_files_only=True).eval()
    def feat(x):
        return core.cover.features(x,model,proc)
    reference = feat(refs)
    saved,rows = {"reference":reference,"labels":labels},{}
    with np.load(out/RGB8,allow_pickle=False) as images, np.load(LAST/"features.npz",allow_pickle=False) as old:
        np.testing.assert_array_equal(reference,old["reference"])
        for p in prior.BUDGETS:
            values = {name:feat(images[f"{p}_{name}"]) for name in MODES}
            for new,previous in (("base","base"),("radial","joint"),("CC","actual")):
                np.testing.assert_array_equal(values[new],old[f"{p}_{previous}"])
            rows[p] = fixed_score_panel(values,reference,labels,lock["cases"][str(p)],lock["identities"])
            for key,v in values.items():
                saved[f"{p}_{key}"] = v
            print(p,{k:round(v["estimate"],4) for k,v in rows[p]["scores"].items()},flush=True)
    np.savez_compressed(out/"features.npz",**saved)
    core.save(out/"report.json",{"cases":rows,"pixel_lock_sha256":core.sha(out/"pixel-contract.json"),
             "features_sha256":core.sha(out/"features.npz"),"formal_data_read":False,
             "reference_denominator":20,"generated_denominator_each":12,"device":"cpu"})


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--phase",choices=("prepare","evaluate"),required=True)
    p.add_argument("--out",type=Path,required=True)
    args = p.parse_args()
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    torch.set_num_threads(1)
    (prepare if args.phase=="prepare" else evaluate)(args.out)
