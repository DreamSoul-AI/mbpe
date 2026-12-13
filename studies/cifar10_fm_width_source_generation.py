"""Train the BPE-80 width-matched source under the archived dense contract."""

from argparse import ArgumentParser
from itertools import islice
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import psutil
import torch
from PIL import Image, ImageDraw

import cifar10_bpe80_rank5_joint as joint
import cifar10_bpe80_rank5_rgb8 as gallery
import cifar10_fm_endpoint_conditional as exact
import cifar10_fm_nonuniform_source as sources
import cifar10_fm_sample_shards as shards


ROOT = Path("tmp/2026-12-10-cifar-bpe-width-source")
SOURCE = sources.ROOT / "run-r01"
TAIL = Path("tmp/2026-12-07-cifar-bpe-rank5-tail/run")
NEW_PANEL = gallery.PAIRED_REFERENCE / "manifest.json"
STEPS, WORK = 61, 68_854_900_608
SEEDS, ARMS = gallery.SEEDS, ("uniform", "width")
read, save, sha = sources.read, sources.save, sources.sha
CPU = torch.device("cpu")


class TrainingSource(sources.Source):
    def sample(self, raw, seed):
        return super().sample(raw, seed+4096*len(self.trace))

    def transition(self,clean,time,classes,rng):
        result=super().transition(clean,time,classes,rng)
        self.trace[-1]["clock_sha"]=joint.digest(rng.get_state())
        return result


def data():
    meta, words, streams, _ = sources.prior.width.packed_streams()
    gallery_manifest, keys, reference, archived_words, archives = gallery.inputs()
    assert words == archived_words and meta["dev_identities"] == gallery_manifest["reference"]["hashes"]
    base = read(SOURCE/"lock.json")
    assert not base["formal_data_read"] and base["fit"]==meta["fit_identities"] and base["dev"]==meta["dev_identities"]
    traces = sources.fields(words,streams["fit","bpe"])
    width, counts, order, cdf, q = traces
    with np.load(SOURCE/"source.npz",allow_pickle=False) as state:
        assert sha(SOURCE/"source.npz")==base["law_sha256"]
        np.testing.assert_array_equal(width,state["width"])
        np.testing.assert_array_equal(cdf["width"],state["cdf_width"])
        np.testing.assert_array_equal(q["width"],state["q_width"])
    extra = read(NEW_PANEL)
    assert not extra["formal_reference_or_output_read"] and extra["reference"]==gallery_manifest["reference"]
    assert extra["feature_assets"]==gallery_manifest["feature_assets"] and extra["steps"]==16 and extra["batch"]==1
    other = [{k:v[k] for k in ("identity","flow_seed","constraint_seed","bpe_length")} for v in extra["pairs"]]
    assert len(other)==12 and len({r["identity"] for r in keys+other})==24
    assert len({r["flow_seed"] for r in keys+other})==24
    assert all(r["bpe_length"] in set(map(len,streams["fit","bpe"])) for r in keys+other)
    return (meta, words, streams["fit","bpe"], keys, other, reference, gallery_manifest, archives,
            (order,cdf,width,(width>1)&(counts<=32)))


def replay_uniform_train(fit, archive, seed):
    incoming = read(archive.parent/"training.json")["dense"]
    assert incoming["work"]==WORK and len(incoming["trace"])==STEPS
    assert incoming["first_step_probe"]["actual_conv"]==incoming["first_step_probe"]["formula_conv"]
    torch.manual_seed(seed)
    native = joint.flow.pilot.Endpoint(1280)
    weights = torch.load(archive,map_location=CPU,weights_only=True)
    if "init-dense" in weights:
        assert all(torch.equal(v,weights["init-dense"][k]) for k,v in native.state_dict().items())
    initialization = joint.flow.overlay(native)
    rng = torch.Generator().manual_seed(joint.flow.SEED+1)
    events = []
    for pair,row in zip(islice(joint.flow.groups(80),STEPS),incoming["trace"],strict=True):
        assert pair.tolist()==row["pair"]
        lengths = [len(fit[i]) for i in pair]
        y = torch.full((2,max(lengths)),-100,dtype=torch.long)
        for j,i in enumerate(pair):
            y[j,:lengths[j]]=torch.from_numpy(fit[i].astype(np.int64))
        time = torch.rand(2,generator=rng)
        before = rng.get_state().clone()
        native_state = joint.flow.pilot.transition(y,time,1280,rng)
        assert row["noise"]==joint.digest(native_state) and time.tolist()==row["time"]
        if not events:
            with torch.no_grad():
                loss = torch.nn.functional.cross_entropy(native(native_state,time,y!=-100),y)
            assert abs(float(loss)-row["loss"]) < 1e-7
        clone = torch.Generator().set_state(before)
        raw = torch.randint(1280,y.shape,generator=clone)
        keep = torch.rand(y.shape,generator=clone)<time[:,None]
        assert torch.equal(native_state,torch.where(keep,y,raw)) and torch.equal(rng.get_state(),clone.get_state())
        assert row["active"]==lengths and row["paid"]==2*max(lengths)
        events.append({"raw_sha":joint.digest(raw),"keep_sha":joint.digest(keep),"time":time.tolist(),"clock_sha":joint.digest(rng.get_state())})
    return incoming,events,initialization


def old_sample(seed, i, identity, words):
    p = TAIL/"paths"/f"seed{seed}-dense-{i:02}.npz"
    info = read(TAIL/f"cell-{seed}_dense.json")[i]
    assert info["path_sha256"]==sha(p) and all(info[k]==v for k,v in identity.items())
    with np.load(p,allow_pickle=False) as f:
        pixels,ids,free = f["exact_rgb"],f["exact_ids"],f["free"]
    assert len(ids)==len(free)==identity["bpe_length"]
    np.testing.assert_array_equal(exact.decode(words,ids),pixels)
    init = torch.randint(1280,(len(ids),),generator=torch.Generator().manual_seed(identity["flow_seed"])).numpy()
    return {**identity,"failure":None,"archive_sha256":sha(p),"free_bytes":info["free"]["bytes"],
            "negative_log_mass":-info["condition_log_probability"],"first_bytes":sum(len(words[z]) for z in init),
            "first_source_reconstructed":True}, (pixels,ids,free,init), p


def prepare(out):
    meta,words,fit,keys,extra,_,_,archives,_ = data()
    tail = read(TAIL/"protocol.json")
    assert not tail["formal_data_read"] and read(TAIL/"report.json")["complete"]
    assert tail["keys"]==keys and tail["states"]=={str(k):v[1] for k,v in archives.items()}
    assert tail["conditional_implementation"]==sha(Path(exact.__file__))
    evidence = [Path(__file__),ROOT/"protocol.md",SOURCE/"lock.json",SOURCE/"source.npz",NEW_PANEL,TAIL/"protocol.json",
                TAIL/"report.json",Path(joint.__file__),Path(exact.__file__),Path(shards.__file__),Path(sources.__file__)]
    uniform = {}
    for s,(archive,digest) in archives.items():
        assert sha(archive)==digest
        train,events,initialization = replay_uniform_train(fit,archive,s)
        uniform[s] = {"archive":str(archive),"archive_sha":digest,"trace":train["trace"],"source_events":events,
                      "work":train["work"],"first_profiler":train["first_step_probe"],"initialization":initialization}
        evidence.extend((archive,archive.parent/"training.json",TAIL/f"cell-{s}_dense.json"))
        for i,key in enumerate(keys):
            _,_,p = old_sample(s,i,key,words)
            evidence.append(p)
    out.mkdir(parents=True,exist_ok=False)
    save(out/"lock.json",{"files":{str(p):sha(p) for p in evidence},"formal_data_read":False,
         "fit":meta["fit_identities"],"dev":meta["dev_identities"],"keys":keys,"supplement":extra,
         "uniform":uniform,"steps":STEPS,"total":WORK,"reuse_archive":True})
    print("Uniform retained: two exact training trajectories and 24 exact RGB8",flush=True)


def locked(out):
    info=read(out/"lock.json")
    assert not info["formal_data_read"] and all(sha(Path(p))==h for p,h in info["files"].items())
    return info


def train(out):
    info=locked(out)
    meta,_,fit,_,_,_,_,_,src=data()
    assert info["fit"]==meta["fit_identities"]
    tdir=out/"train"
    tdir.mkdir(exist_ok=False)
    for seed in SEEDS:
        source = TrainingSource("width",*src)
        torch.manual_seed(seed)
        model = joint.flow.pilot.Endpoint(1280)
        prev = info["uniform"][str(seed)]
        assert joint.flow.overlay(model)==prev["initialization"]
        with patch.object(joint.flow.pilot,"transition",source.transition):
            trace,_ = joint.train(model,fit,STEPS,"dense",bridge=-1)
        assert len(trace["trace"])==len(source.trace)==STEPS and trace["work"]==WORK
        assert trace["first_step_probe"]==prev["first_profiler"] or trace["first_step_probe"]["actual_conv"]==prev["first_profiler"]["actual_conv"]
        for a,b,c,d in zip(trace["trace"],prev["trace"],source.trace,prev["source_events"],strict=True):
            assert all(a[k]==b[k] for k in ("step","pair","width","active","paid","logits","conv","conv_layers","cumulative","time"))
            assert all(c[k]==d[k] for k in ("time","raw_sha","keep_sha","clock_sha"))
        savefile = tdir/f"{seed}-width.pt"
        torch.save(model.state_dict(),savefile)
        save(savefile.with_suffix(".json"),{**trace,"source_trace":source.trace,"source_seconds":source.seconds,
              "checkpoint_sha256":sha(savefile),"lock_sha256":sha(out/"lock.json")})
        print(seed,trace["work"],len(source.trace),trace["seconds"],flush=True)


def generated(model,words,key,arm,src):
    source = sources.Source(arm,*src)
    widths = src[2]
    def endpoint(z,free,identity,timings):
        assert identity==key
        t0=perf_counter()
        logp,g,lens,_=exact.prepare(z,widths,len(free))
        extra=3072-len(free)*int(lens[0])
        dp=exact.suffix(g,lens-lens[0],extra)
        ids=exact.exact_sample(logp,widths-lens[0],dp,extra,key["constraint_seed"])
        timings["constraint_s"]+=perf_counter()-t0
        t0=perf_counter()
        image=exact.decode(words,ids)
        timings["decode_s"]+=perf_counter()-t0
        return {"failure":None,"free_bytes":int(widths[free].sum()),"negative_log_mass":float(-dp[0,extra])},ids,free,image
    timings={}
    try:
        with patch.object(shards,"torch",source):
            r,ids,free,rgb=shards.generate(model,words,None,[key],timings=timings,endpoint=endpoint)[0]
        assert len(source.initial)==1 and len(ids)==key["bpe_length"] and widths[ids].sum()==3072
        assert rgb.shape==(32,32,3) and rgb.dtype==np.uint8
        initial=source.initial[0].numpy()
        return {**key,**r,"first_bytes":int(widths[initial].sum()),"source_seconds":source.seconds,"timings":timings,
                "first_source_reconstructed":False},(rgb,ids,free,initial)
    except (ValueError,AssertionError) as err:
        return {**key,"failure":str(err) or type(err).__name__},None


@torch.inference_mode()
def evaluate(out,panel):
    lock=locked(out)
    meta,words,_,main,extra,reference,manifest,archives,src=data()
    assert lock["dev"]==meta["dev_identities"] and main==lock["keys"] and extra==lock["supplement"]
    keys = main if panel=="main" else extra
    dest=out/panel
    dest.mkdir(exist_ok=False)
    sampledir=dest/"samples"
    sampledir.mkdir()
    encoder=gallery.ViTForImageClassification.from_pretrained(str(gallery.ASSET),local_files_only=True).eval()
    processing=gallery.ViTImageProcessor.from_pretrained(str(gallery.ASSET),local_files_only=True)
    rows,features={},{}
    sheet=Image.new("RGB",(160+len(keys)*48,32+4*48),"white")
    draw=ImageDraw.Draw(sheet)
    draw.text((8,8),f"BPE-80 continuous-clock discrete FM | {panel}",fill="black")
    for j,seed in enumerate(SEEDS):
        old = joint.flow.pilot.Endpoint(1280).eval()
        old.load_state_dict(torch.load(archives[seed][0],map_location=CPU,weights_only=True)["dense"],strict=True)
        new_path=out/"train"/f"{seed}-width.pt"
        receipt=read(new_path.with_suffix(".json"))
        assert receipt["checkpoint_sha256"]==sha(new_path) and receipt["lock_sha256"]==sha(out/"lock.json")
        new=joint.flow.pilot.Endpoint(1280).eval()
        new.load_state_dict(torch.load(new_path,map_location=CPU,weights_only=True),strict=True)
        rows[seed],features[seed]={},{}
        for k,(arm,model) in enumerate(zip(ARMS,(old,new),strict=True)):
            records,images=[],[]
            for i,key in enumerate(keys):
                if panel=="main" and arm=="uniform":
                    r,result,_=old_sample(seed,i,key,words)
                    if i==0:
                        probe,fresh=generated(old,words,key,"uniform",src)
                        assert probe["failure"] is None
                        for a,b in zip(result,fresh,strict=True):
                            np.testing.assert_array_equal(a,b)
                        assert abs(probe["negative_log_mass"]-r["negative_log_mass"])<1e-10
                        r["real_full_replay"] = True
                else:
                    r,result=generated(model,words,key,arm,src)
                if result is not None:
                    pixels,ids,free,init = result
                    path=sampledir/f"{seed}-{arm}-{i:02}.npz"
                    np.savez_compressed(path,rgb=pixels,ids=ids,free=free,initial=init)
                    r.update(payload_sha256=sha(path),rgb_sha256=joint.digest(torch.from_numpy(pixels)),
                             initial_rare=int(src[3][init].sum()),first_width_sha256=joint.digest(torch.from_numpy(src[2][init])))
                    images.append(pixels)
                    sheet.paste(Image.fromarray(pixels).resize((48,48),Image.Resampling.NEAREST),(160+48*i,32+(2*j+k)*48))
                records.append(r)
            rows[seed][arm]=records
            draw.text((8,39+(2*j+k)*48),f"{seed} {arm}",fill="black")
            if len(images)==len(keys):
                features[seed][arm]=gallery.features(np.stack(images),encoder,processing)
            print(panel,seed,arm,len(images),"/",len(keys),flush=True)
    result=None
    promote=False
    if all(len(a)==2 for a in features.values()):
        result,draws=gallery.paired_scores(features,reference,np.asarray(manifest["reference"]["classes"]),*ARMS)
        promote=all(r["delta"]<=-.1 for r in result["by_seed"].values()) and result["fixed_seed_mean_basic95"][1]<0
        np.savez_compressed(dest/"features.npz",reference=reference,draws=draws,
                            **{f"{s}_{a}":v for s,arms in features.items() for a,v in arms.items()})
        sheet.save(dest/"paired-rgb8.png")
    save(dest/"report.json",{"lock_sha":sha(out/"lock.json"),"panel":panel,"score":result,"promotion":promote,
          "formal_data_read":False,"samples":rows,"features_sha":sha(dest/"features.npz") if result else None})
    print(result, "passes",promote,flush=True)


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("--out",type=Path,required=True)
    cli.add_argument("--phase",choices=("prepare","train","main","supplement"),required=True)
    args=cli.parse_args()
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    torch.set_num_threads(2)
    assert psutil.virtual_memory().available>=4*2**30
    if args.phase in ("prepare","train"):
        {"prepare":prepare,"train":train}[args.phase](args.out)
    else:
        evaluate(args.out,args.phase)
