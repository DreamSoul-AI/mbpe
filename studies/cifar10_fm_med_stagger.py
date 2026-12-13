"""Compare one fixed staggered MED grid with the old byte-model baselines."""

from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
from time import perf_counter
import zlib

import numpy as np
from PIL import Image,ImageDraw
import psutil
import torch

import cifar10_fm_med8 as straight


ROOT = Path("tmp/2026-12-08-cifar-med-stagger-flow")
PRIOR = straight.ROOT/"run-r01"
base = straight.base
LOW = straight.LOW
med,wire = straight.med,straight.wire
read,save = straight.read,straight.save
ARM = "stagger"
CONTROLS = straight.ALL
ALL = (*CONTROLS,ARM)
EDGE,SIDE,SIZE = straight.EDGE,straight.SIDE,straight.SIZE
KIND,MAGIC = straight.KIND,b"MS84"
STRAIGHT = (0,8,16,24,32)
SHIFTED = (0,4,12,20,28,32)
BOXES = tuple((y,y+EDGE,x,z) for j,y in enumerate(range(0,SIDE,EDGE))
              for cuts in (SHIFTED if j%2 else STRAIGHT,)
              for x,z in zip(cuts[:-1],cuts[1:],strict=True))


def transform(image, operation):
    if image.dtype!=np.uint8 or image.shape!=(SIDE,SIDE,3):
        raise ValueError("Expected one 32×32 RGB8 image")
    out = np.empty_like(image)
    for y,z,x,w in BOXES:
        out[y:z,x:w] = operation(image[y:z,x:w],"med")
    return out


def encode(rgb):
    return med.scan(transform(rgb,med.residual))


def decode(values):
    if values.dtype!=np.uint8 or values.shape!=(SIZE,):
        raise ValueError("Expected 3,072 byte symbols")
    return transform(med.offset_inverse(values,SIDE,SIDE),med.restore)


def fault(image,values,y,x):
    area = next((y0,y1,x0,x1) for y0,y1,x0,x1 in BOXES if y0<=y<y1 and x0<=x<x1)
    y0,y1,x0,x1 = area
    single = values.copy()
    i = straight.GRID[y,x,0]
    single[i] = (int(single[i])+1)&255
    changed = decode(single)!=image
    yy,xx = np.nonzero(changed.any(axis=-1))
    assert 1<=len(yy)<=(y1-y0)*(x1-x0)<=64
    assert (yy>=y0).all() and (yy<y1).all() and (xx>=x0).all() and (xx<x1).all()
    assert (straight.GRID[yy,xx,0]>=i).all()
    return {"box":area,"pixels":len(yy),"channels":int(changed.sum()),
            "maximum_manhattan":int((np.abs(yy-y)+np.abs(xx-x)).max()),"cross_block":False}


def masks():
    x = np.arange(1,SIDE)
    vx = np.broadcast_to(np.isin(x,STRAIGHT[1:-1]),(SIDE,SIDE-1))
    ov = np.broadcast_to(np.isin(x,SHIFTED[1:-1]),(SIDE,SIDE-1))
    stagger = np.where(((np.arange(SIDE)//EDGE)%2)[:,None],ov,vx)
    hy = np.broadcast_to(np.isin(x,STRAIGHT[1:-1])[:,None],(SIDE-1,SIDE))
    result = {"vertical":(vx,stagger),"horizontal":(hy,hy)}
    assert [int(v.sum()) for v in result["vertical"]]==[96,112]
    assert int(hy.sum())==96
    return result


MASKS = masks()


def seam_metrics(image):
    x = image.astype(np.int16)
    gradients = {"vertical":np.abs(np.diff(x,axis=1)).mean(axis=2),
                 "horizontal":np.abs(np.diff(x,axis=0)).mean(axis=2)}
    output = {}
    for name,diff in gradients.items():
        a,b = MASKS[name]
        union = a|b
        background = diff[~union].mean()
        output[f"{name}_background"] = float(background)
        output[f"{name}_all_mean"] = float(diff.mean())
        for role,mask in (("straight",a),("stagger",b),("union",union)):
            above = diff[mask]-background
            output[f"{name}_{role}_mean"] = float(diff[mask].mean())
            output[f"{name}_{role}_excess"] = float(above.sum()/diff.size)
    for role in ("straight","stagger","union","all_mean"):
        key = role if role=="all_mean" else role+"_excess"
        output[f"combined_{key}"] = .5*(output[f"vertical_{key}"]+output[f"horizontal_{key}"])
    return output


def fixtures():
    y,x = np.indices((SIDE,SIDE))
    image = np.repeat((x+3*y).astype(np.uint8)[...,None],3,axis=-1)
    regions = np.zeros((SIDE,SIDE),dtype=int)
    for a,b,c,d in BOXES:
        regions[a:b,c:d] += 1
    assert np.all(regions==1) and len(BOXES)==18
    symbols = encode(image)
    np.testing.assert_array_equal(decode(symbols),image)
    tests = {(8,0):(8,16,0,4),(8,28):(8,16,28,32),(24,0):(24,32,0,4),(24,28):(24,32,28,32)}
    faults = {}
    for (y,x),bounds in tests.items():
        proof = fault(image,symbols,y,x)
        assert proof["box"]==bounds and proof["pixels"]<=32
        faults[f"{y},{x}"] = proof
    a,b = [np.full((SIDE,SIDE,3),64,dtype=np.uint8) for _ in range(2)]
    a[8:16,8:16] = 96
    b[8:16,12:20] = 96
    before,after = seam_metrics(a),seam_metrics(b)
    assert before["vertical_straight_excess"]>after["vertical_straight_excess"]
    assert before["combined_union_excess"]==after["combined_union_excess"]>0
    assert before["vertical_union_excess"]==after["vertical_union_excess"]>0
    return {"short_edge_faults":faults,"shift_only_keeps_common_energy":True,
            "apparently_removed_straight_seam":[before["vertical_straight_excess"],after["vertical_straight_excess"]],
            "fixed_union_energy":[before["combined_union_excess"],after["combined_union_excess"]]}


def read_frame(file, side=None):
    magic,h,w,mode,kind,n,digest = wire.HEADER.unpack(wire.read_exact(file,wire.HEADER.size))
    if (magic,h,w,mode,kind)!=(MAGIC,SIDE,SIDE,0,KIND) or n>65536:
        raise ValueError("Wrong fixed stagger frame format")
    packet = wire.read_exact(file,n) if n else side
    if packet is None or sha256(packet).digest()!=digest:
        raise ValueError("Wrong stagger frequency side")
    table,words = med.open_side(packet,KIND)
    size,bits,crc = wire.RECORD.unpack(wire.read_exact(file,wire.RECORD.size))
    if not 0<bits<=24*SIZE or size!=(bits+7)//8:
        raise ValueError("Invalid arithmetic payload length")
    payload = wire.read_exact(file,size)
    data,ids = wire.ac.arithmetic_decode(payload,table,words,SIZE)
    if file.read(1) or wire.ac.arithmetic_encode(ids,table)!=(payload,bits):
        raise ValueError("Arithmetic finish or trailing data differs")
    image = decode(np.frombuffer(data,dtype=np.uint8))
    if zlib.crc32(image.tobytes())!=crc:
        raise ValueError("Restored stagger RGB8 checksum differs")
    return image


def write_frames(stem,rgb,row,table,side):
    payload,bits = wire.ac.arithmetic_encode(row,table)
    block = wire.RECORD.pack(len(payload),bits,zlib.crc32(rgb.tobytes()))
    records = {}
    for mode,embedded in (("shared",b""),("standalone",side)):
        path = stem.with_suffix("."+mode)
        header = wire.HEADER.pack(MAGIC,SIDE,SIDE,0,KIND,len(embedded),sha256(side).digest())
        with path.open("xb") as f:
            f.write(header+embedded+block+payload)
        with path.open("rb") as f:
            np.testing.assert_array_equal(read_frame(f,side if not embedded else None),rgb)
        assert path.stat().st_size == len(header)+len(embedded)+len(block)+len(payload)
        records[mode] = {"bytes":path.stat().st_size,"sha256":base.sha(path)}
    return {"files":records,"original_sha256":med.hash_array(rgb),"arithmetic_bits":bits,
            "padding_bits":len(payload)*8-bits,"bytes":SIZE,"side_bytes":len(side)}


def prepare(out):
    out.mkdir(parents=True,exist_ok=False)
    old = straight.locked(PRIOR)
    initial = base.locked(LOW)
    same_keys = ("fit","reference","identity","labels")
    assert all(old[k]==initial[k] for k in same_keys)
    with np.load(LOW/"inputs.npz",allow_pickle=False) as p:
        pics = {"fit":np.stack([med.offset_inverse(x,SIDE,SIDE) for x in p["raw_fit"]]),
                "dev":p["reference"]}
    assert list(map(med.hash_array,pics["fit"]))==old["fit"]
    assert list(map(med.hash_array,pics["dev"]))==old["reference"]
    rows = {role:np.stack([encode(im) for im in images]) for role,images in pics.items()}
    faults = {}
    for role,pictures in pics.items():
        fault_records = []
        for image,values in zip(pictures,rows[role],strict=True):
            np.testing.assert_array_equal(decode(values),image)
            fault_records.append({f"{y},{x}":fault(image,values,y,x) for y,x in base.FAULTS})
        faults[role] = fault_records
    reference = [seam_metrics(im) for im in pics["dev"]]
    save(out/"geometry.json",{"boxes":BOXES,"in_band_anchors":len(BOXES)*EDGE*3,
               "faults":faults,"cases":400,"reference_seams":reference,"fixtures":fixtures(),
               "formal_data_read":False})
    table = med.Static512.fit(np.bincount(rows["fit"].ravel(),minlength=256))
    side,parts = med.build_side("med",table,None)
    (out/"chosen.side").write_bytes(side)
    directory = out/"objects"
    directory.mkdir()
    files = {role:[write_frames(directory/f"{role}-{i:02d}",rgb,row,table,side)
                   for i,(rgb,row) in enumerate(zip(pics[role],values,strict=True))]
             for role,values in rows.items()}
    previous = read(PRIOR/"frames.json")
    save(out/"frames.json",{"rows":files,"stagger":{a:straight.file_totals(v) for a,v in files.items()},
              "straight":previous["med8"],"raw_med":previous["previous_raw_med"],"side":parts,"formal_data_read":False})
    np.savez_compressed(out/"stagger-inputs.npz",**rows)
    probe = base.prefix.cost.probe(base.flow.pilot.Endpoint(256),rows["fit"],next(base.batches(base.SEEDS[0],80)),256)
    assert probe["head_shape"]==[2,256,SIZE] and probe["registered_flop"]*212==68_835_999_744
    dependencies = [Path(__file__),ROOT/"protocol.md",LOW/"protocol.json",LOW/"inputs.npz",LOW/"training.json",
                    PRIOR/"lock.json",PRIOR/"features.npz",PRIOR/"report.json",PRIOR/"frames.json",
                    out/"chosen.side",out/"geometry.json",out/"frames.json",out/"stagger-inputs.npz"]
    for seed in base.SEEDS:
        for a in CONTROLS:
            parent = PRIOR if a=="med8" else LOW
            path = parent/"samples"/f"{seed}-{a}"
            assert base.sha(path.with_suffix(".npz"))==read(path.with_suffix(".json"))["samples_sha256"]
            dependencies.extend((path.with_suffix(".npz"),path.with_suffix(".json"),parent/"train"/f"{seed}-{a}.json"))
    save(out/"lock.json",{"sources":{str(f):base.sha(f) for f in dependencies},
                 **{k:old[k] for k in same_keys},"all_reconstructed":100,"faults_isolated":400,
                 "classes":256,"probe":probe,"formal_data_read":False})
    print("18 public blocks; 200 files and 400 G faults meet the entry gate.",flush=True)


def locked(out):
    result = read(out/"lock.json")
    assert not result["formal_data_read"] and result["all_reconstructed"]==100 and result["faults_isolated"]==400
    assert all(base.sha(Path(p))==h for p,h in result["sources"].items())
    return result


def fit(out):
    lock = locked(out)
    directory = out/"train"
    directory.mkdir()
    with np.load(out/"stagger-inputs.npz",allow_pickle=False) as packet:
        rows = packet["fit"]
    assert rows.shape==(80,SIZE)
    results = {}
    keys = ("fit_indices","active_lengths","conv_train_flop","noise_seed","noise_times")
    for j,seed in enumerate(base.SEEDS):
        capture = {}
        _,initial,trace,total,seconds,_,_ = base.flow.train(rows,256,256,torch.device("cpu"),base.BUDGET,
                    seed=seed,capture=capture,schedule=map(np.array,base.batches(seed,len(lock["fit"]))),
                    step_noise=lambda i:358600000+1000*j+i)
        for arm in CONTROLS:
            parent = PRIOR if arm=="med8" else LOW
            previous = read(parent/"train"/f"{seed}-{arm}.json")
            assert previous["initial"]==initial and previous["steps"]==len(trace)==212
            assert previous["total_flop"]==total==68_835_999_744
            for current,old in zip(trace,previous["trace"],strict=True):
                assert all(current[k]==old[k] for k in keys)
                assert [list(s) for s in current["conv_shapes"]]==old["conv_shapes"]
        assert all(int(m["step"])==212 for m in capture["optimizer"]["state"].values())
        path = directory/f"{seed}-stagger.pt"
        torch.save(capture,path)
        record = {"seed":seed,"arm":ARM,"initial":initial,"steps":len(trace),"total_flop":total,
                  "active_and_paid":len(trace)*2*SIZE,"seconds":seconds,"trace":trace,
                  "checkpoint_sha256":base.sha(path),"paired_update_shape_noise_equal":True}
        save(path.with_suffix(".json"),record)
        results[seed] = {k:v for k,v in record.items() if k!="trace"}
        print(seed,ARM,len(trace),total,round(seconds,3),flush=True)
    save(out/"training.json",{"cases":results,"lock_sha256":base.sha(out/"lock.json"),"formal_data_read":False})


def generate(model,lock,stem):
    stored,records = {},[]
    for i,item in enumerate(lock["identity"]):
        tick = perf_counter()
        sampler = {}
        status,ids,free,_ = base.shards.generate(model,base.BYTE_WORDS,None,[item],timings=sampler)[0]
        stored[f"ids_{i:02d}"],stored[f"free_{i:02d}"] = ids,free
        inv = perf_counter()
        if status["failure"] is None:
            try:
                assert status["free_bytes"]==SIZE and np.array_equal(ids,free)
                rgb = decode(ids.astype(np.uint8))
                np.testing.assert_array_equal(encode(rgb),ids)
                stored[f"rgb_{i:02d}"] = rgb
                status["rgb_sha256"] = med.hash_array(rgb)
            except (AssertionError,ValueError) as exc:
                status["failure"] = "stagger_decode:" + str(exc)
        records.append({**item,**status,"sampler_seconds":sampler,
                        "inverse_seconds":perf_counter()-inv,"total_seconds":perf_counter()-tick})
    np.savez_compressed(stem.with_suffix(".npz"),**stored)
    save(stem.with_suffix(".json"),{"rows":records,"steps":base.pilot.STEPS,"attempted":len(records),
        "successes":sum(r["failure"] is None for r in records),"samples_sha256":base.sha(stem.with_suffix(".npz"))})
    return records


def preview(out,pixels):
    tile,margin = 48,152
    panel = Image.new("RGB",(margin+12*tile,32+8*tile),"white")
    draw = ImageDraw.Draw(panel)
    draw.text((8,8),"CIFAR-10  |  Same 12 identities per row  |  2^36 CPU",fill="black")
    for i,(seed,arm) in enumerate((s,k) for s in base.SEEDS for k in ALL):
        draw.text((8,43+i*tile),f"{seed}  {arm.upper()}",fill="black")
        for j,rgb in enumerate(pixels[seed,arm]):
            panel.paste(Image.fromarray(rgb).resize((tile,tile),Image.Resampling.NEAREST),(margin+tile*j,32+tile*i))
    panel.save(out/"paired-rgb8.png")


def statistics(vectors,profiles):
    reference,labels = vectors["reference"],vectors["labels"]
    rng = np.random.default_rng(base.CALIBRATION)
    gw = base.metric.frequencies(rng,np.zeros(12,dtype=np.uint8),999)
    rw = base.metric.frequencies(rng,labels,999)
    results,score_stack,energy_stack = {},{},{}
    for seed in base.SEEDS:
        point,draws,removed = {},{},{}
        for arm in ALL:
            probe = base.metric.Decomposition(vectors[f"{seed}_{arm}"],reference,reference)
            point[arm] = probe.evaluate(unbiased=True)[0,0]
            draws[arm] = probe.evaluate(gw,rw,unbiased=True)[:,0]
            removed[arm] = {k:v[:,0] for k,v in base.metric.deletion(
                probe,len(labels),labels,unbiased=True).items()}
        score = {}
        for arm in CONTROLS:
            p,d = point[ARM]-point[arm],draws[ARM]-draws[arm]
            score[arm] = base.summarize(p,d)
            score_stack.setdefault(arm,[]).append((p,d))
        si,base8 = profiles[seed,ARM],profiles[seed,"med8"]
        energy = {}
        for key in si[0]:
            paired = np.asarray([a[key]-b[key] for a,b in zip(si,base8,strict=True)])
            p,d = paired.mean(),(gw@paired)/len(paired)
            energy[key] = base.summarize(p,d)
            energy_stack.setdefault(key,[]).append((p,d))
        results[seed] = {"absolute_score":{a:base.summarize(point[a],draws[a]) for a in ALL},
               "stagger_minus":score,"seam_stagger_minus_med8":energy,
               "delete_score":{a:{k:(removed[ARM][k]-x).tolist() for k,x in removed[a].items()} for a in CONTROLS}}
    def aggregate(data):
        return {k:base.summarize(np.mean([p for p,_ in v]),np.mean([d for _,d in v],axis=0)) for k,v in data.items()}

    both = list(results.values())
    def below(s):
        return s["conditional_95_basic"][1]<0

    def higher(s):
        return s["conditional_95_basic"][0]>0

    improvement = all(below(row["seam_stagger_minus_med8"]["combined_union_excess"])
                      and below(row["seam_stagger_minus_med8"]["vertical_union_excess"])
                      and not higher(row["seam_stagger_minus_med8"]["horizontal_union_excess"]) for row in both)
    return {"seed":results,"aggregate_stagger_minus":aggregate(score_stack),
            "aggregate_seam_stagger_minus_med8":aggregate(energy_stack),
            "common_seam_gate":improvement,"advantage_vs_raw_both":all(below(row["stagger_minus"]["raw"]) for row in both),
            "quality_cost_vs_med8_both":all(higher(row["stagger_minus"]["med8"]) for row in both)}


def evaluate(out):
    lock = locked(out)
    records = read(out/"training.json")
    assert records["lock_sha256"]==base.sha(out/"lock.json")
    folder = out/"samples"
    folder.mkdir()
    outputs = {}
    for seed in base.SEEDS:
        path = out/"train"/f"{seed}-stagger.pt"
        case = records["cases"][str(seed)]
        assert base.sha(path)==case["checkpoint_sha256"]
        state = torch.load(path,map_location="cpu",weights_only=True)
        model = base.flow.pilot.Endpoint(256)
        model.load_state_dict(state["model"],strict=True)
        assert state["seed"]==seed and state["total"]==case["total_flop"] and len(state["trace"])==212
        items = generate(model.eval(),lock,folder/f"{seed}-stagger")
        outputs[seed] = items
        print(seed,"valid",sum(r["failure"] is None for r in items),"/",len(items),flush=True)
    complete = all(len(items)==12 and all(r["failure"] is None for r in items) for items in outputs.values())
    report = {"lock_sha256":base.sha(out/"lock.json"),"training_sha256":base.sha(out/"training.json"),
              "all_new_identities_valid":complete,"samples":outputs,"formal_data_read":False}
    if complete:
        gallery = read(base.metric.cover.GALLERY/"manifest.json")
        assert not gallery["formal_reference_or_output_read"] and gallery["ref_keys"]==lock["reference"]
        assert all(base.sha(base.metric.cover.ASSET/p)==h for p,h in gallery["feature_assets"].items())
        fmodel = base.metric.ViTForImageClassification.from_pretrained(
            str(base.metric.cover.ASSET),local_files_only=True).eval()
        proc = base.metric.ViTImageProcessor.from_pretrained(str(base.metric.cover.ASSET),local_files_only=True)
        with np.load(PRIOR/"features.npz",allow_pickle=False) as old:
            vectors = {f:old[f] for f in old.files}
        all_pixels = {}
        for seed in base.SEEDS:
            for arm in ALL:
                source = out if arm==ARM else (PRIOR if arm=="med8" else LOW)
                pixels = straight.image_array(source,seed,arm,lock)
                all_pixels[seed,arm] = pixels
                if arm==ARM:
                    vectors[f"{seed}_{arm}"] = base.metric.cover.features(pixels,fmodel,proc)
        stats = {key:[seam_metrics(rgb) for rgb in images] for key,images in all_pixels.items()}
        np.savez_compressed(out/"features.npz",**vectors)
        score = statistics(vectors,stats)
        report.update({"statistics":score,"features_sha256":base.sha(out/"features.npz"),
                       "profiles":{f"{s}_{a}":v for (s,a),v in stats.items()}})
        preview(out,all_pixels)
        print(score["aggregate_stagger_minus"],score["common_seam_gate"],score["quality_cost_vs_med8_both"],flush=True)
    else:
        report["statistics"] = None
    save(out/"report.json",report)


if __name__=="__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--phase",choices=("prepare","train","evaluate"),required=True)
    cli.add_argument("--out",type=Path,required=True)
    args = cli.parse_args()
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    torch.set_num_threads(1)
    {"prepare":prepare,"train":fit,"evaluate":evaluate}[args.phase](args.out)
