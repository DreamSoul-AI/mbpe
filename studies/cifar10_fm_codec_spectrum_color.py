"""Fit codec controls on fixed training pairs and replay the held development panel."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import psutil
import torch

import cifar10_fm_three_budget_codec as core
from cifar10_fm_five_exclusive38 import cache


ROOT = Path("tmp/2026-12-08-cifar-codec-spectrum-color")
LAST = core.ROOT/"run-r01"
EDGES = (0,1/16,1/8,1/4,3/8,1/2,3/4)
PAD, EPS = 16, 1e-12
VARIANTS = ("frequency","color","joint")


def radius_bins():
    f = np.fft.fftfreq(64)
    radius = np.hypot(f[:,None],f[None,:])
    idx = np.searchsorted(EDGES[1:],radius,side="right")
    assert idx.max() == len(EDGES)-2
    return idx


BINS = radius_bins()


def moments(images, axis):
    return images.mean(axis=axis,keepdims=True),images.std(axis=axis,keepdims=True)


def normalized_fft(images):
    mean,std = moments(images,(1,2))
    z = (images-mean)/np.maximum(std,EPS)
    exposed = np.pad(z,((0,0),(PAD,PAD),(PAD,PAD),(0,0)),mode="reflect")
    fft = np.fft.fft2(exposed,axes=(1,2))
    fft[:,0,0,:] = 0
    return fft,mean,std


def radial_power(fft):
    spectral = np.abs(fft)**2
    return np.stack([spectral[:,BINS==i,:].sum(axis=(1,2)) for i in range(len(EDGES)-1)],axis=1)


def fit_match(original, decoded):
    raw_power = radial_power(normalized_fft(original)[0]).sum(axis=0)
    dec_power = radial_power(normalized_fft(decoded)[0]).sum(axis=0)
    if not (raw_power>EPS).all() or not (dec_power>EPS).all():
        raise ValueError("Missing spectral power in the fixed fit bins")
    ratio = np.sqrt(dec_power/raw_power)
    gain = np.minimum.accumulate(np.clip(ratio/ratio[0],0,1))
    z_mu,z_std = moments(original,(0,1,2))
    x_mu,x_std = moments(decoded,(0,1,2))
    if not (z_std>EPS).all() or not (x_std>EPS).all():
        raise ValueError("Degenerate fitted channel contrast")
    return {
        "radial_gain":gain.tolist(),"raw_power_share":(raw_power/raw_power.sum()).tolist(),
        "codec_power_share":(dec_power/dec_power.sum()).tolist(),"initial_power_gain":ratio.tolist(),
        "input_mean":z_mu.ravel().tolist(),"input_std":z_std.ravel().tolist(),
        "target_mean":x_mu.ravel().tolist(),"target_std":x_std.ravel().tolist(),
        "color_multiplier":(x_std/z_std).ravel().tolist(),
    }


def frequency_only(images,spec):
    fft,mean,std = normalized_fft(images)
    gain = np.asarray(spec["radial_gain"])
    wave = np.fft.ifft2(fft*gain[BINS][None,:,:,None],axes=(1,2)).real
    wave = wave[:,PAD:-PAD,PAD:-PAD,:]
    actual,scale = moments(wave,(1,2))
    fail = scale <= EPS
    result = np.where(fail,images,(wave-actual)*(std/np.maximum(scale,EPS))+mean)
    actual_mean,actual_std = moments(result,(1,2))
    error = {"max_mean_drift":float(np.max(np.abs(actual_mean-mean))),
             "max_rms_drift":float(np.max(np.abs(actual_std-std))),
             "degenerate_channel_fallbacks":int(fail.sum())}
    assert max(error["max_mean_drift"],error["max_rms_drift"]) < 1e-10
    return result,error


def color_only(images,spec):
    return ((images-np.asarray(spec["input_mean"]))*np.asarray(spec["color_multiplier"])+
            np.asarray(spec["target_mean"]))


def pixel_round(array):
    if not np.isfinite(array).all():
        raise ValueError("Nonfinite RGB8 treatment")
    clipped = (array < 0) | (array > 255)
    return np.rint(np.clip(array,0,255)).astype(np.uint8),clipped.mean(axis=(1,2,3))


def transform(rgb,spec):
    x = rgb.astype(np.float64)
    filtered,error = frequency_only(x,spec)
    return {
        "frequency":pixel_round(filtered),
        "color":pixel_round(color_only(x,spec)),
        "joint":pixel_round(color_only(filtered,spec)),
    },error


def spatial_stats(rgb):
    x = rgb.astype(np.float64)
    stats = np.c_[x.mean(axis=(1,2)),x.std(axis=(1,2))]
    power = radial_power(normalized_fft(x)[0])
    high = power[:,3:].sum(1)/np.maximum(power.sum(1),EPS)
    return np.c_[stats,high]


STATS = ("mean_r","mean_g","mean_b","std_r","std_g","std_b","high_frequency_share_ge_0.25")


def support_from_fit(images):
    lo,hi = np.quantile(spatial_stats(images),[.05,.95],axis=0)
    return {"lower":lo.tolist(),"upper":hi.tolist()}


def diagnostics(images,fit_support, clipped=None):
    values = spatial_stats(images)
    outside = (values < fit_support["lower"]) | (values > fit_support["upper"])
    return {
        "mean":dict(zip(STATS,values.mean(0).tolist(),strict=True)),
        "counts_outside_fit_5_95":dict(zip(STATS,outside.sum(0).tolist(),strict=True)),
        "images_outside_any_fit_band":int(outside.any(1).sum()),"images":len(images),
        "clip_mean_fraction":None if clipped is None else float(clipped.mean()),
        "clip_max_fraction":None if clipped is None else float(clipped.max()),
    }


def check_lossless(rgb,loaded):
    rows = core.vq.codec.source.codecs.vq.scan(rgb.transpose(0,3,1,2))
    encoded = core.bpe.encode(loaded,rows)
    for tokens in (rows,encoded):
        got = np.stack([core.decode(loaded[1],ids) for ids in tokens])
        np.testing.assert_array_equal(got,rgb)
    return len(rgb)


@torch.inference_mode()
def calibrate(out,loaded):
    fit,_,identities = core.middle.vae.roles.image_roles(load_diagnostic=False)
    frozen = core.read(core.FROZEN)["roles"]
    assert identities["fit"]==frozen["fit"] and len(set(frozen["fit"]+frozen["seen_diagnostic"]))==100
    rgb = np.stack([core.decode(loaded[1],row) for row in fit])
    assert [core.cover.array_hash(im) for im in rgb]==frozen["fit"]
    assert check_lossless(rgb,loaded)==80
    pixels = core.vq.pixels(fit)
    systems = {arm:core.codec_model(arm) for arm in core.LATENT}
    for arm in systems:
        assert core.read(core.CODECS[arm].parent/"codec-protocol.json")["fit"]==frozen["fit"]
    _,_,sample = core.middle.vae.encode(systems["vae"],pixels,core.middle.vae.noise(80,2))
    with np.load(core.CODECS["vae"].parent/"codec-endpoint.npz",allow_pickle=False) as packet:
        np.testing.assert_allclose(sample.numpy(),packet["fit_sample"],rtol=1e-4,atol=1e-4)
    codes,_ = core.vq.encode_and_check(systems["vq"],pixels,torch.device("cpu"))
    np.testing.assert_array_equal(codes.numpy().reshape(80,-1),cache("vq"))
    actual = {"vae":core.vq.codec.rgb8(systems["vae"].decoder(sample)).numpy(),
              "vq":core.vq.codec.rgb8(systems["vq"].decode(codes)).numpy()}
    np.savez_compressed(out/"calibration-rgb8.npz",original=rgb,**actual)
    model = {}
    for arm in core.LATENT:
        settings = fit_match(rgb,actual[arm])
        fitted,error = transform(rgb,settings)
        supports = {"base":support_from_fit(rgb),"codec":support_from_fit(actual[arm]),
                    **{k:support_from_fit(v[0]) for k,v in fitted.items()}}
        measured = {"base":diagnostics(rgb,supports["base"]),"codec":diagnostics(actual[arm],supports["codec"]),
                    **{k:diagnostics(v,supports[k],clip) for k,(v,clip) in fitted.items()}}
        model[arm] = {"settings":settings,"fit_5_95":supports,"fit_diagnostics":measured,
                      "fit_frequency_float_moment_drift":error}
    core.save(out/"calibration.json",{"model":model,"fit_hashes":frozen["fit"],"vae_noise_offset":2,
        "codec_sha256":{k:core.sha(v) for k,v in core.CODECS.items()},
        "fit_rgb8_sha256":core.sha(out/"calibration-rgb8.npz"),"bands":EDGES,
        "lossless_each":80,"development_used":False})


def stats(value,reference,gw,rw):
    probe = core.Decomposition(value,reference,reference)
    return probe.evaluate(unbiased=True)[0,0],probe.evaluate(gw,rw,unbiased=True)[:,0]


def summarize(point,draws):
    a,b = np.quantile(draws,[.025,.975])
    return {"estimate":float(point),"conditional_95_basic":[float(2*point-b),float(2*point-a)]}


def controls():
    y,x = np.indices((32,32),dtype=np.float64)
    color = np.array([60.,85.,123.])
    flat = np.broadcast_to(color,(1,32,32,3)).copy()
    artificial = flat + (10*np.sin(2*np.pi*x/16)+3*(-1)**(x+y))[None,:,:,None]
    model = {"radial_gain":[1,1,.8,.5,.3,.1],"input_mean":color.tolist(),
             "target_mean":(color+12).tolist(),"color_multiplier":[.75,1.25,1]}
    smooth,_ = frequency_only(artificial,model)
    moved = color_only(artificial,model)
    assert spatial_stats(smooth)[0,-1]<spatial_stats(artificial)[0,-1]
    np.testing.assert_allclose(spatial_stats(artificial)[:,:6],spatial_stats(smooth)[:,:6],atol=1e-10)
    np.testing.assert_allclose((color_only(flat,model)-flat),12,atol=1e-10)
    np.testing.assert_array_equal(frequency_only(flat,model)[0],flat)
    assert moved.min() >= 0 and moved.max() <= 255
    return {"flat_color_identity_passed":True,"frequency_fixture_high_share":float(spatial_stats(smooth)[0,-1]),
            "source_fixture_high_share":float(spatial_stats(artificial)[0,-1]),"mean_and_contrast_float_exact":True}


def evaluate(out,loaded):
    settings = core.read(out/"calibration.json")
    assert not settings["development_used"] and settings["fit_rgb8_sha256"]==core.sha(out/"calibration-rgb8.npz")
    refs,old_ref,labels,pixels,_,scores = core.load_sources(out)
    assert check_lossless(refs["truth"],loaded)==20
    old = core.read(LAST/"report.json")
    assert not old["formal_data_read"] and old["posterior_noise_offset"]==3
    assert core.sha(LAST/"postprocess-rgb8.npz")==old["postprocess_rgb8_sha256"]
    assert core.sha(LAST/"features.npz")==old["features_sha256"]
    processor = core.ViTImageProcessor.from_pretrained(str(core.cover.ASSET),local_files_only=True)
    model = core.ViTForImageClassification.from_pretrained(str(core.cover.ASSET),local_files_only=True).eval()
    def feat(image):
        return core.cover.features(image,model,processor)
    reference = feat(refs["truth"])
    np.testing.assert_array_equal(reference,old_ref["truth"])
    rng = np.random.default_rng(core.BOOT_SEED)
    gw = core.frequencies(rng,np.zeros(12,dtype=np.uint8),core.DRAWS)
    rw = core.frequencies(rng,labels,core.DRAWS)
    saved,feature_rows,records = {},{"reference":reference,"labels":labels},{}
    with np.load(LAST/"postprocess-rgb8.npz",allow_pickle=False) as rgb, np.load(LAST/"features.npz",allow_pickle=False) as verified:
        for power in core.BUDGETS:
            images = pixels[power,"exact"]
            baseline_feat = feat(images)
            np.testing.assert_array_equal(baseline_feat,verified[f"{power}_exact"])
            saved[f"{power}_base"] = images
            feature_rows[f"{power}_base"] = baseline_feat
            baseline = stats(baseline_feat,reference,gw,rw)
            np.testing.assert_allclose(baseline[0],scores[f"{power}_exact"],atol=1e-8,rtol=0)
            for arm in core.LATENT:
                real = rgb[f"{power}_{arm}"]
                real_feat = feat(real)
                np.testing.assert_array_equal(real_feat,verified[f"{power}_{arm}_postprocess_exact_bpe"])
                fit = settings["model"][arm]
                images_by_kind,error = transform(images,fit["settings"])
                key = f"{power}_{arm}"
                saved[key+"_codec"] = real
                feature_rows[key+"_codec"] = real_feat
                measured = {"base":baseline,"codec":stats(real_feat,reference,gw,rw)}
                metrics = {"base":diagnostics(images,fit["fit_5_95"]["base"]),
                           "codec":diagnostics(real,fit["fit_5_95"]["codec"])}
                for name,(variant,clip) in images_by_kind.items():
                    x = feat(variant)
                    measured[name] = stats(x,reference,gw,rw)
                    metrics[name] = diagnostics(variant,fit["fit_5_95"][name],clip)
                    saved[key+"_"+name] = variant
                    feature_rows[key+"_"+name] = x
                c = {"scores":{k:summarize(*v) for k,v in measured.items()},"pixels":metrics,
                     "frequency_float_moment_drift":error}
                for name,left,right in (("codec_delta","codec","base"),("frequency_delta","frequency","base"),
                                        ("color_delta","color","base"),("joint_delta","joint","base"),
                                        ("frequency_minus_color","frequency","color"),("joint_minus_codec","joint","codec")):
                    d = tuple(a-b for a,b in zip(measured[left],measured[right],strict=True))
                    c[name] = summarize(*d)
                d = tuple(a+b-c_-d_ for a,b,c_,d_ in
                          zip(measured["joint"],measured["base"],measured["frequency"],measured["color"],strict=True))
                c["interaction"] = summarize(*d)
                c["joint_fraction_of_codec_drop_point"] = (
                    c["joint_delta"]["estimate"]/c["codec_delta"]["estimate"] if c["codec_delta"]["estimate"] < 0 else None)
                records[key] = c
                print(key,{k:round(v[0],4) for k,v in measured.items()},flush=True)
    np.savez_compressed(out/"variants-rgb8.npz",**saved)
    np.savez_compressed(out/"variants-features.npz",**feature_rows)
    core.save(out/"report.json",{"cases":records,"controls":controls(),"calibration_sha256":core.sha(out/"calibration.json"),
        "previous_same_pixel_report_sha256":core.sha(LAST/"report.json"),
        "previous_same_pixel_rgb8_sha256":core.sha(LAST/"postprocess-rgb8.npz"),
        "features_sha256":core.sha(out/"variants-features.npz"),"rgb8_sha256":core.sha(out/"variants-rgb8.npz"),
        "reference_sha256":core.cover.array_hash(refs["truth"]),"fit_images":80,"reference_images":20,
        "generated_per_cell":12,"lossless_fit_each":80,"lossless_reference_each":20,
        "recorded_real_vae_posterior_offset":3,"formal_data_read":False,"device":"cpu"})


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--phase",choices=("calibrate","evaluate"),required=True)
    args = p.parse_args()
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    torch.set_num_threads(1)
    words = core.bpe.table(core.cover.FIT80/"fit80-bpe.json")
    if args.phase=="calibrate":
        args.out.mkdir(parents=True,exist_ok=False)
        calibrate(args.out,words)
    else:
        evaluate(args.out,words)
