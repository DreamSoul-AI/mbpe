"""Measure fixed 8×8 reset of the MED inverse at matched byte-model compute."""

from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
from time import perf_counter
import zlib

import numpy as np
from PIL import Image,ImageDraw
import psutil
import torch

import cifar10_fm_med_bytes as base


ROOT = Path("tmp/2026-12-08-cifar-med8-flow")
LOW = base.ROOT/"run-r01"
ARM = "med8"
ALL = ("raw","med",ARM)
EDGE, SIDE = 8, 32
SIZE = base.WIDTH
WIRE_MAGIC = b"ME81"
med = base.med
wire = med.wire
KIND = med.ARMS.index("med")
GRID = med.offset_inverse(np.arange(SIZE),SIDE,SIDE)


def read(p):
    return med.baseline.read(p)


def save(p,value):
    med.save_json(p,value)


def tile_map(image, operation):
    if image.dtype!=np.uint8 or image.shape!=(SIDE,SIDE,3):
        raise ValueError("Expected one 32×32 RGB8 domain")
    out = np.empty_like(image)
    for y in range(0,SIDE,EDGE):
        for x in range(0,SIDE,EDGE):
            area = np.s_[y:y+EDGE,x:x+EDGE]
            out[area] = operation(image[area],"med")
    return out


def encode(image):
    return med.scan(tile_map(image,med.residual))


def decode(row):
    if row.shape!=(SIZE,) or row.dtype!=np.uint8:
        raise ValueError("Invalid MED8 byte stream")
    return tile_map(med.offset_inverse(row,SIDE,SIDE),med.restore)


def fault_check(images,rows):
    result = []
    for pixel,row in zip(images,rows,strict=True):
        assert np.array_equal(decode(row),pixel)
        faults = {}
        for y,x in base.FAULTS:
            address = GRID[y,x,0]
            changed = row.copy()
            changed[address] = (int(row[address])+1)&255
            positions = (decode(changed)!=pixel)
            yy,xx = np.nonzero(positions.any(axis=2))
            assert 1 <= len(yy) <= EDGE**2
            assert np.all(yy//EDGE == y//EDGE) and np.all(xx//EDGE == x//EDGE)
            assert (GRID[yy,xx,0] >= address).all()
            faults[f"{y},{x}"] = {"pixels":len(yy),"channels":int(positions.sum()),
                    "maximum_manhattan":int((np.abs(yy-y)+np.abs(xx-x)).max()),"cross_block":False}
        result.append(faults)
    return result


def synthetic():
    y,x = np.indices((SIDE,SIDE))
    gradient = np.repeat((x+3*y).astype(np.uint8)[...,None],3,axis=-1)
    encoded = encode(gradient)
    np.testing.assert_array_equal(decode(encoded),gradient)
    shifted = gradient.copy()
    shifted[:EDGE,EDGE:2*EDGE] ^= 255
    np.testing.assert_array_equal(
        med.offset_inverse(encode(shifted),SIDE,SIDE)[:EDGE,:EDGE],
        med.offset_inverse(encoded,SIDE,SIDE)[:EDGE,:EDGE])
    address = GRID[4,5,0]
    injured = encoded.copy()
    injured[address] = (int(injured[address])+1)&255
    affected = (decode(injured)!=gradient).any(axis=2)
    wide = np.asarray(base.inject(gradient,"med",(4,5))["pixels"])
    assert not affected[:,8:].any() and int(affected.sum()) < int(wide)
    return {"full_pixels":int(wide),"blocked_pixels":int(affected.sum()),"upstream_and_cross_block_clear":True}


def read_frame(file, supplied=None):
    magic,h,w,mode,arm,nside,digest = wire.HEADER.unpack(wire.read_exact(file,wire.HEADER.size))
    if (magic,h,w,mode,arm)!=(WIRE_MAGIC,SIDE,SIDE,0,KIND) or nside>65536:
        raise ValueError("Wrong fixed MED8 wire contract")
    side = wire.read_exact(file,nside) if nside else supplied
    if side is None or sha256(side).digest()!=digest:
        raise ValueError("Wrong MED8 frequency side")
    table,words = med.open_side(side,KIND)
    size,bits,crc = wire.RECORD.unpack(wire.read_exact(file,wire.RECORD.size))
    if not 0<bits<=24*SIZE or size!=(bits+7)//8:
        raise ValueError("Invalid arithmetic length")
    payload = wire.read_exact(file,size)
    data,ids = wire.ac.arithmetic_decode(payload,table,words,SIZE)
    if file.read(1) or wire.ac.arithmetic_encode(ids,table)!=(payload,bits):
        raise ValueError("Noncanonical finish or trailing data")
    rgb = decode(np.frombuffer(data,dtype=np.uint8))
    if crc!=zlib.crc32(rgb.tobytes()):
        raise ValueError("Restored RGB8 CRC differs")
    return rgb


def write_frames(stem,rgb,row,table,side):
    payload,bits = wire.ac.arithmetic_encode(row,table)
    block = wire.RECORD.pack(len(payload),bits,zlib.crc32(rgb.tobytes()))
    result = {}
    for mode,embedded in (("shared",b""),("standalone",side)):
        path = stem.with_suffix("."+mode)
        with path.open("xb") as stream:
            stream.write(wire.HEADER.pack(WIRE_MAGIC,SIDE,SIDE,0,KIND,len(embedded),sha256(side).digest()))
            stream.write(embedded)
            stream.write(block)
            stream.write(payload)
        with path.open("rb") as stream:
            np.testing.assert_array_equal(read_frame(stream,side if not embedded else None),rgb)
        assert path.stat().st_size==wire.HEADER.size+len(block)+len(payload)+len(embedded)
        result[mode] = {"bytes":path.stat().st_size,"sha256":base.sha(path)}
    return {"files":result,"original_sha256":med.hash_array(rgb),"arithmetic_bits":bits,
            "padding_bits":len(payload)*8-bits,"bytes":SIZE,"side_bytes":len(side)}


def file_totals(records):
    shared = sum(i["files"]["shared"]["bytes"] for i in records)
    return {"bytes":SIZE*len(records),"shared_bytes":shared,"with_once_side_bytes":shared+records[0]["side_bytes"],
            "standalone_bytes":sum(i["files"]["standalone"]["bytes"] for i in records)}


def prepare(out):
    out.mkdir(parents=True,exist_ok=False)
    old = base.locked(LOW)
    training = read(LOW/"training.json")
    archived = read(LOW/"report.json")
    assert not archived["formal_data_read"] and archived["all_paired_rgb8"]
    assert base.sha(LOW/"protocol.json")==training["protocol_sha256"]==archived["protocol_sha256"]
    assert base.sha(LOW/"training.json")==archived["training_sha256"]
    assert base.sha(LOW/"features.npz")==archived["features_sha256"]
    with np.load(LOW/"inputs.npz",allow_pickle=False) as frozen:
        pictures = {"fit":np.stack([med.offset_inverse(x,SIDE,SIDE) for x in frozen["raw_fit"]]),
                    "dev":frozen["reference"]}
    assert list(map(med.hash_array,pictures["fit"]))==old["fit"]
    assert list(map(med.hash_array,pictures["dev"]))==old["reference"]
    rows = {role:np.stack([encode(im) for im in rgb]) for role,rgb in pictures.items()}
    faults = {role:fault_check(pictures[role],v) for role,v in rows.items()}
    fixture = synthetic()
    green = read(LOW/"fault-green-readback.json")
    assert green["checks"]==404 and green["both_target"]=="G"
    assert base.sha(LOW/"faults.json")==green["original_fault_archive_sha256"]
    model = med.Static512.fit(np.bincount(rows["fit"].ravel(),minlength=256))
    side,parts = med.build_side("med",model,None)
    (out/"chosen.side").write_bytes(side)
    objects = out/"objects"
    objects.mkdir()
    files = {role:[write_frames(objects/f"{role}-{i:02d}",p,row,model,side)
                  for i,(p,row) in enumerate(zip(pictures[role],values,strict=True))] for role,values in rows.items()}
    np.savez_compressed(out/"med8-inputs.npz",**rows)
    save(out/"frames.json",{"rows":files,"med8":{a:file_totals(v) for a,v in files.items()},
                 "previous_raw_med":old["static_wire"]["costs"],"side":parts,"formal_data_read":False})
    save(out/"faults.json",{"med8":faults,"synthetic":fixture,"prior_whole_sha256":base.sha(LOW/"faults.json"),
                 "rotation_or_search":False,"formal_data_read":False})
    model = base.flow.pilot.Endpoint(256)
    pairs = next(base.batches(base.SEEDS[0],80))
    probe = base.prefix.cost.probe(model,rows["fit"],pairs,256)
    assert probe["head_shape"]==[2,256,SIZE] and probe["registered_flop"]*base.EXPECTED_STEPS==68_835_999_744
    sources = [Path(__file__),ROOT/"protocol.md",LOW/"protocol.json",LOW/"training.json",LOW/"report.json",
               LOW/"features.npz",LOW/"inputs.npz",LOW/"faults.json",LOW/"fault-green-readback.json",
               out/"med8-inputs.npz",out/"frames.json",out/"faults.json",out/"chosen.side"]
    for seed in base.SEEDS:
        for arm in base.ARMS:
            ref = LOW/"samples"/f"{seed}-{arm}"
            assert base.sha(ref.with_suffix(".npz"))==read(ref.with_suffix(".json"))["samples_sha256"]
            sources.extend((ref.with_suffix(".npz"),ref.with_suffix(".json"),LOW/"train"/f"{seed}-{arm}.json"))
    save(out/"lock.json",{"sources":{str(p):base.sha(p) for p in sources},"fit":old["fit"],"reference":old["reference"],
               "identity":old["identity"],"labels":old["labels"],"classes":256,"probe":probe,
               "same_pixel_slots":SIZE,"all_reconstructed":100,"edge":EDGE,"faults_isolated":400,
               "formal_data_read":False})
    print("200 files, 400 fault endpoints, 8×8 isolation and equal shape verified.",flush=True)


def locked(out):
    lock = read(out/"lock.json")
    assert not lock["formal_data_read"] and lock["all_reconstructed"]==100 and lock["faults_isolated"]==400
    assert all(base.sha(Path(p))==h for p,h in lock["sources"].items())
    return lock


def fit(out):
    lock = locked(out)
    directory = out/"train"
    directory.mkdir()
    with np.load(out/"med8-inputs.npz",allow_pickle=False) as rows:
        data = rows["fit"]
    assert data.shape==(80,SIZE)
    state_ids = {}
    keys = ("fit_indices","active_lengths","conv_shapes","conv_train_flop","noise_seed","noise_times")
    for offset,seed in enumerate(base.SEEDS):
        captured = {}
        _,initial,trace,total,seconds,_,_ = base.flow.train(data,256,256,torch.device("cpu"),base.BUDGET,
                       seed=seed,capture=captured,schedule=map(np.array,base.batches(seed,len(lock["fit"]))),
                       step_noise=lambda i:358600000 + 1000*offset+i)
        for arm in base.ARMS:
            old = read(LOW/"train"/f"{seed}-{arm}.json")
            assert old["initial"]==initial and old["total_flop"]==total and old["steps"]==len(trace)==212
            for a,b in zip(trace,old["trace"],strict=True):
                # Torch trace stores inner tuples in memory and lists through JSON.
                assert all(a[k]==b[k] for k in keys if k!="conv_shapes")
                assert [list(shape) for shape in a["conv_shapes"]]==b["conv_shapes"]
        path = directory/f"{seed}-med8.pt"
        torch.save(captured,path)
        assert all(int(s["step"])==212 for s in captured["optimizer"]["state"].values())
        item = {"seed":seed,"arm":ARM,"initial":initial,"steps":len(trace),"total_flop":total,
                "active_and_paid":2*SIZE*len(trace),"seconds":seconds,"trace":trace,
                "checkpoint_sha256":base.sha(path),"same_shapes_order_and_noise":True}
        save(path.with_suffix(".json"),item)
        state_ids[seed] = {k:v for k,v in item.items() if k!="trace"}
        print(seed,ARM,len(trace),total,round(seconds,3),flush=True)
    save(out/"training.json",{"lock_sha256":base.sha(out/"lock.json"),"cases":state_ids,"formal_data_read":False})


def generate(model, seal, stem):
    saved, records = {}, []
    for i,identity in enumerate(seal["identity"]):
        tick = perf_counter()
        timing = {}
        record,ids,free,domain = base.shards.generate(model,base.BYTE_WORDS,None,[identity],timings=timing)[0]
        saved[f"ids_{i:02d}"],saved[f"free_{i:02d}"] = ids,free
        decoding = perf_counter()
        if record["failure"] is None:
            try:
                assert record["free_bytes"]==SIZE and np.array_equal(ids,free)
                rgb = decode(med.scan(domain))
                np.testing.assert_array_equal(encode(rgb),ids)
                saved[f"rgb_{i:02d}"] = rgb
                record["rgb_sha256"] = med.hash_array(rgb)
            except (ValueError,AssertionError) as exc:
                record["failure"] = "med8_decode:" + str(exc)
        records.append({**identity,**record,"inverse_seconds":perf_counter()-decoding,
                        "total_seconds":perf_counter()-tick,"sampler_seconds":timing})
    np.savez_compressed(stem.with_suffix(".npz"),**saved)
    save(stem.with_suffix(".json"),{"rows":records,"successes":sum(r["failure"] is None for r in records),
                "attempted":len(records),"steps":base.pilot.STEPS,"samples_sha256":base.sha(stem.with_suffix(".npz"))})
    return records


def line_stats(array):
    pixels,longest = 0,0
    for line in array:
        edges = np.flatnonzero(np.any(line[1:]!=line[:-1],axis=-1)) + 1
        lengths = np.diff(np.r_[0,edges,len(line)])
        pixels += int(lengths[lengths>=8].sum())
        longest = max(longest,int(lengths.max()))
    return pixels/(SIDE*SIDE),longest


def band_stats(rgb):
    h,hmax = line_stats(rgb)
    v,vmax = line_stats(rgb.transpose(1,0,2))
    source = rgb.astype(np.int16)
    hor = np.abs(np.diff(source,axis=1)).mean(axis=(0,2))
    ver = np.abs(np.diff(source,axis=0)).mean(axis=(1,2))
    mask = np.isin(np.arange(1,SIDE),(8,16,24))
    x_gap,y_gap = (float(vec[mask].mean()-vec[~mask].mean()) for vec in (hor,ver))
    return {"horizontal_fraction":h,"vertical_fraction":v,"long_fraction_mean":.5*(h+v),
            "longest_horizontal":hmax,"longest_vertical":vmax,
            "column_seam_excess":x_gap,"row_seam_excess":y_gap,"seam_mean":.5*(x_gap+y_gap)}


def image_array(folder,seed,arm,lock):
    path = folder/"samples"/f"{seed}-{arm}"
    receipt = read(path.with_suffix(".json"))
    assert receipt["successes"]==receipt["attempted"]==12
    assert receipt["samples_sha256"]==base.sha(path.with_suffix(".npz"))
    assert all(all(row[k]==v for k,v in item.items()) for row,item in zip(receipt["rows"],lock["identity"],strict=True))
    with np.load(path.with_suffix(".npz"),allow_pickle=False) as data:
        rgb = np.stack([data[f"rgb_{i:02d}"] for i in range(12)])
    assert list(map(med.hash_array,rgb))==[r["rgb_sha256"] for r in receipt["rows"]]
    return rgb


def preview(out,pixels):
    tile,margin = 48,136
    panel = Image.new("RGB",(margin+12*tile,32+6*tile),"white")
    text = ImageDraw.Draw(panel)
    text.text((8,8),"CIFAR-10 CPU  |  2^36  |  Same 12 identities per row",fill="black")
    for i,(seed,arm) in enumerate((s,a) for s in base.SEEDS for a in ALL):
        text.text((8,43+i*tile),f"{seed}  {arm.upper()}",fill="black")
        for j,rgb in enumerate(pixels[seed,arm]):
            panel.paste(Image.fromarray(rgb).resize((tile,tile),Image.Resampling.NEAREST),(margin+tile*j,32+tile*i))
    panel.save(out/"paired-rgb8.png")


def statistics(features, bands):
    ref,labels = features["reference"], features["labels"]
    rng = np.random.default_rng(base.CALIBRATION)
    gw = base.metric.frequencies(rng,np.zeros(12,dtype=np.uint8),999)
    rw = base.metric.frequencies(rng,labels,999)
    summary,band_cis,stack = {},{},{}
    points,draws,deletions = {},{},{}
    for seed in base.SEEDS:
        for a in ALL:
            probe = base.metric.Decomposition(features[f"{seed}_{a}"],ref,ref)
            points[seed,a] = probe.evaluate(unbiased=True)[0,0]
            draws[seed,a] = probe.evaluate(gw,rw,unbiased=True)[:,0]
            deletions[seed,a] = {k:v[:,0] for k,v in base.metric.deletion(
                    probe,len(labels),labels,unbiased=True).items()}
        comparison = {}
        for a in base.ARMS:
            p = points[seed,ARM]-points[seed,a]
            s = draws[seed,ARM]-draws[seed,a]
            comparison[a] = base.summarize(p,s)
            stack.setdefault(a,[]).append((p,s))
        summary[seed] = {"score":{a:base.summarize(points[seed,a],draws[seed,a]) for a in ALL},
               "med8_minus":comparison,
               "deletions":{a:{k:(deletions[seed,ARM][k]-x).tolist() for k,x in deletions[seed,a].items()}
                            for a in base.ARMS}}
        left,right = bands[seed,"med"],bands[seed,ARM]
        band_cis[seed] = {}
        for k in left[0]:
            paired = np.asarray([b[k]-a[k] for a,b in zip(left,right,strict=True)])
            band_cis[seed][k] = base.summarize(paired.mean(),(gw@paired)/12)
    aggregate = {a:base.summarize(np.mean([p for p,_ in v]),np.mean([s for _,s in v],axis=0)) for a,v in stack.items()}
    retained = all(row["med8_minus"]["raw"]["conditional_95_basic"][1]<0 for row in summary.values())
    worse = all(row["med8_minus"]["med"]["conditional_95_basic"][0]>0 for row in summary.values())
    runs_reduced = all(s["long_fraction_mean"]["conditional_95_basic"][1]<0 for s in band_cis.values())
    return {"seed":summary,"aggregate_med8_minus":aggregate,"rgb_proxy_med8_minus_med":band_cis,
            "advantage_retained_both":retained,"metric_loss_vs_whole_both":worse,
            "long_rgb_runs_reduced_both":runs_reduced}


def evaluate(out):
    lock = locked(out)
    frozen = read(out/"training.json")
    assert frozen["lock_sha256"]==base.sha(out/"lock.json")
    directory = out/"samples"
    directory.mkdir()
    results = {}
    for seed in base.SEEDS:
        path = out/"train"/f"{seed}-med8.pt"
        case = frozen["cases"][str(seed)]
        assert base.sha(path)==case["checkpoint_sha256"]
        model = base.flow.pilot.Endpoint(256)
        state = torch.load(path,map_location="cpu",weights_only=True)
        model.load_state_dict(state["model"],strict=True)
        assert state["total"]==case["total_flop"] and state["seed"]==seed and len(state["trace"])==212
        results[seed] = generate(model.eval(),lock,directory/f"{seed}-med8")
        print(seed,ARM,sum(r["failure"] is None for r in results[seed]),"/",len(results[seed]),flush=True)
    complete = all(len(rs)==12 and all(r["failure"] is None for r in rs) for rs in results.values())
    report = {"lock_sha256":base.sha(out/"lock.json"),"training_sha256":base.sha(out/"training.json"),
              "all_new_identities_valid":complete,"samples":results,"formal_data_read":False}
    if complete:
        gallery = read(base.metric.cover.GALLERY/"manifest.json")
        assert not gallery["formal_reference_or_output_read"] and gallery["ref_keys"]==lock["reference"]
        assert all(base.sha(base.metric.cover.ASSET/p)==h for p,h in gallery["feature_assets"].items())
        fmodel = base.metric.ViTForImageClassification.from_pretrained(
            str(base.metric.cover.ASSET),local_files_only=True).eval()
        proc = base.metric.ViTImageProcessor.from_pretrained(str(base.metric.cover.ASSET),local_files_only=True)
        pixels = {(s,a):image_array(out if a==ARM else LOW,s,a,lock) for s in base.SEEDS for a in ALL}
        values = {key:[band_stats(im) for im in value] for key,value in pixels.items()}
        with np.load(LOW/"features.npz",allow_pickle=False) as old:
            vectors = {k:old[k] for k in old.files}
        for seed in base.SEEDS:
            vectors[f"{seed}_{ARM}"] = base.metric.cover.features(pixels[seed,ARM],fmodel,proc)
        np.savez_compressed(out/"features.npz",**vectors)
        score = statistics(vectors,values)
        report.update({"statistics":score,"features_sha256":base.sha(out/"features.npz"),
                       "image_proxy":{f"{s}_{a}":rows for (s,a),rows in values.items()}})
        preview(out,pixels)
        print(score["aggregate_med8_minus"],score["advantage_retained_both"],score["metric_loss_vs_whole_both"],flush=True)
    else:
        report["statistics"] = None
    save(out/"report.json",report)


if __name__=="__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--phase",choices=("prepare","train","evaluate"),required=True)
    parser.add_argument("--out",type=Path,required=True)
    options = parser.parse_args()
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    torch.set_num_threads(1)
    {"prepare":prepare,"train":fit,"evaluate":evaluate}[options.phase](options.out)
