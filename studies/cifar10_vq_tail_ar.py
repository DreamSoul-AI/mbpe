"""Train and test a causal, lossless original-byte tail on frozen CIFAR-10 VQ blocks."""

import argparse
from pathlib import Path
import shutil
import time

import numpy as np
import psutil
import torch
from tokenizers import Tokenizer

import cifar10_lossless_vq_ar as ar
import cifar10_lossless_vq_bpe as vq


SOURCE = Path("tmp/2026-11-29-vq-pixel-02")
SEED = 291149
MODEL_DIR = {"raw": "291149-raw", "old": "291149-vq-bpe", "tail": "291149-tail"}
FILE_SHA = {
    "protocol.json": "eb88c7e37044006050e228aad68e90a23bb7b1059727ef5672007a05288d4ff5",
    "ar-protocol.json": "4b9f3bc4f9878ca59da661d9e6ee8f706a0b43e843a19eef47e8d63abaae057a",
    "ar-report-291149.json": "f84b1b08f86d6106827070802a063b86e57bfbcf2f7be7b589bf91cfe847bde7",
    "boundary-schedule.npz": "d103281e06bab27138f58201f8635eb169bfcaae08ee07e253403bee8a1a6f77",
    "pixel-initial-291149.pt": "23438f80910c7ced8249b1cf82db18cc3196bec226b1923dc634eae7b01d87f1",
    "291149-raw/checkpoint-1000.pt": "295a6e6ff4d4d6f3f3e8f5e3b0c5788c5f8499f1489411e3713bb714136d6021",
    "291149-vq-bpe/checkpoint-1000.pt": "f51f353dbc5761578eb4d3d3e7bceadf2a2c96837604b8dd84b16fbf7f3f8eba",
    "291149-vq-bpe/restored-last-block.npz": "93d1fbe2566103341c4a569b74c77188eb6047765834bd951c3f117539a6a020",
    "source-snapshot-sha256.json": "bb81b53c648e778864fbc15e152e9e837b5cd78be4e94733e960aeec70e5e9a1",
}
PANELS = ("dev", "offset", "boundary")
N_BLOCKS = vq.GRID // vq.BLOCK


def checked(path, expected):
    if ar.digest_file(path) != expected:
        raise ValueError(f"Frozen source changed: {path}")
    return path


def source_settings():
    return ar.read_json(checked(SOURCE/"protocol.json", FILE_SHA["protocol.json"]))


def read_meta(path, prefix=""):
    with np.load(path,allow_pickle=False) as f:
        return {key:f[prefix+key] for key in ("rows","cuts","labels")}


def read_source_meta(settings, panel):
    if panel=="boundary":
        return read_meta(checked(SOURCE/"boundary-schedule.npz", FILE_SHA["boundary-schedule.npz"]))
    return read_meta(ar.verify(SOURCE,"schedule.npz",settings),panel+"_")


def verify_meta(images,meta):
    if not np.array_equal(images[meta["rows"],meta["cuts"]],meta["labels"]):
        raise ValueError("A target no longer matches the original observed prefix")


def read_pixels(settings, role):
    with np.load(ar.verify(SOURCE,"pixels.npz",settings),allow_pickle=False) as data:
        return data[role],data[role+"_codes"]


def residual_tools(settings):
    book=np.load(ar.verify(SOURCE,"codebook.npy",settings),allow_pickle=False)
    tokenizer=Tokenizer.from_file(str(ar.verify(SOURCE,"residual-bpe.json",settings)))
    remap,words=vq.token_table(tokenizer,vq.RESIDUAL_FIRST,vq.RESIDUAL_MERGE)
    return book,tokenizer,remap,vq.ExactVq(book,words)


def make_bank(pixels,codes,tools):
    book,tokenizer,remap,_=tools
    blocks=pixels.reshape(-1,N_BLOCKS,vq.BLOCK)
    return vq.block_stream(codes,blocks-book[codes],"vq-bpe",tokenizer,remap)


def old_prefixes(bank, images, meta):
    output=[]
    for row,cut in zip(meta["rows"],meta["cuts"],strict=True):
        blocks=int(cut)//vq.BLOCK
        start=int(row)*N_BLOCKS
        output.append(np.concatenate(bank[start:start+blocks]+[images[row,blocks*vq.BLOCK:cut]],dtype=np.uint16))
    return output


def change_block(encoded,observed,decoder,distance=1):
    complete=len(observed)//vq.BLOCK
    if complete<distance:
        if decoder.decode(encoded)!=bytes(observed):
            raise ValueError("Short observed prefix was not recovered")
        return encoded
    starts=np.flatnonzero((encoded>=vq.CODE_FIRST)&(encoded<vq.RESIDUAL_FIRST))
    if len(starts)!=complete:
        raise ValueError("A VQ code straddles the original observation cut")
    left=starts[-distance]
    right=len(encoded) if distance==1 else starts[-distance+1]
    raw_start=(complete-distance)*vq.BLOCK
    raw_stop=len(observed) if distance==1 else raw_start+vq.BLOCK
    chunk=observed[raw_start:raw_stop]
    if decoder.decode(encoded[:left])+bytes(chunk)+decoder.decode(encoded[right:])!=bytes(observed):
        raise ValueError("Replacing a local block changed the recoverable input")
    return np.concatenate((encoded[:left],chunk,encoded[right:]),dtype=np.uint16)


def read_packed(run, filename):
    with np.load(run/filename,allow_pickle=False) as f:
        ids,lengths=f["ids"],f["lengths"]
    return [row[1:width] for row,width in zip(ids,lengths,strict=True)]


def make_pack(output, meta, directory, name=None):
    ids,lengths=vq.allocate(output)
    counts=vq.encoder_output_stats(output)
    if name:
        np.savez_compressed(directory/name,ids=ids,lengths=lengths,counts=counts,**meta)
    logged=vq.summarize(lengths,counts,meta["cuts"])
    return ids,lengths,logged


def prep(run):
    vq.event("vq_tail.freeze_started")
    old=source_settings()
    for filename,checksum in FILE_SHA.items():
        checked(SOURCE/filename,checksum)
    launch=ar.read_json(SOURCE/"ar-protocol.json")
    snapshot=ar.read_json(SOURCE/"ar-report-291149.json")
    code_sha=ar.digest_file(Path(ar.__file__))
    if (launch["source_sha256"]!=FILE_SHA["protocol.json"] or launch["steps"]!=list(ar.STEPS)
            or launch["initial"][f"pixel-initial-{SEED}.pt"]!=FILE_SHA[f"pixel-initial-{SEED}.pt"]
            or code_sha!="18a56eee2cd71c299f448cd3c44bb9595e03db3f6a78ae5c72eb9eb4b171c0c1"
            or any(sum(record["updates"] for record in snapshot["training"][arm]["updates"])!=1000 for arm in ("raw","vq-bpe"))):
        raise ValueError("Prior AR protocol or schedule does not match the proposed training")
    initial=torch.load(SOURCE/f"pixel-initial-{SEED}.pt",map_location="cpu",weights_only=True)
    for arm in ("raw","old"):
        reference=torch.load(SOURCE/MODEL_DIR[arm]/"checkpoint-0.pt",map_location="cpu",weights_only=True)
        if reference.keys()!=initial.keys() or not all(torch.equal(initial[k],reference[k]) for k in initial):
            raise ValueError(f"Reference cold start is different: {arm}")
    run.mkdir(parents=True)
    files=["schedule.npz","boundary-schedule.npz", f"pixel-initial-{SEED}.pt"]
    for name in files:
        shutil.copy2(SOURCE/name,run/name)
    fit,_=read_pixels(old,"fit")
    dev,dev_codes=read_pixels(old,"dev")
    tools=residual_tools(old)
    book,tokenizer,remap,decoder=tools
    bank=make_bank(dev,dev_codes,tools)
    totals={}
    baseline={}
    for panel in ("fit",*PANELS):
        images=fit if panel=="fit" else dev
        meta=read_source_meta(old,panel)
        verify_meta(images,meta)
        if panel=="boundary":
            original=old_prefixes(bank,images,meta)
            with np.load(SOURCE/MODEL_DIR["raw"]/"recent-256.npz",allow_pickle=False) as f:
                if any(not np.array_equal(meta[key],f[key]) for key in meta):
                    raise ValueError("Frozen direct boundaries changed")
            baseline[panel]=ar.read_json(SOURCE/MODEL_DIR["raw"]/"recent-256.json")["positions"]["actual_padded"]
        else:
            ar.verify(SOURCE,f"vq-bpe-{panel}.npz",old)
            original=read_packed(SOURCE,f"vq-bpe-{panel}.npz")
            baseline[panel]=old["arms"]["raw"][panel]["actual_padded"]
        out=[change_block(ids,images[row,:cut],decoder) for ids,row,cut in zip(original,meta["rows"],meta["cuts"],strict=True)]
        filename=f"tail-{panel}.npz"
        _,_,totals[panel]=make_pack(out,meta,run,filename)
        files.append(filename)
        vq.event("vq_tail.panel_verified",panel=panel,targets=len(out),padded=totals[panel]["actual_padded"])
    with np.load(ar.verify(SOURCE,"vq-bpe-images.npz",old),allow_pickle=False) as f:
        original=np.split(f["ids"],f["offsets"][1:-1])
    full=[change_block(encoded,original_pixels,decoder) for encoded,original_pixels in zip(original,dev,strict=True)]
    counts=np.array([len(row) for row in full])
    np.savez_compressed(run/"tail-images.npz",ids=np.concatenate(full),offsets=np.concatenate(([0],counts.cumsum())))
    files.append("tail-images.npz")
    totals["images"]=vq.summarize(counts+1,vq.encoder_output_stats(full))
    for row,cut in enumerate([0,1,11,12,13,23,24,25,767,768,769,3060,3071]):
        original_image=dev[row].copy()
        other=original_image.copy()
        other[cut:]+=np.uint8(1)
        trials=np.stack((original_image,other))
        rebuilt=make_bank(trials,vq.nearest(trials.reshape(2,N_BLOCKS,vq.BLOCK),book),tools)
        meta={"rows":np.array([0,1]),"cuts":np.full(2,cut)}
        plain=old_prefixes(rebuilt,trials,meta)
        if original_image[cut]==other[cut] or not np.array_equal(*[change_block(ids,row_pixels[:cut],decoder)
            for ids,row_pixels in zip(plain,trials,strict=True)]):
            raise ValueError("An unknown byte altered the VQ tail prefix")
    ratios={panel:totals[panel]["actual_padded"]/baseline[panel] for panel in baseline}
    protocol={"source":str(SOURCE),"source_sha":FILE_SHA,"training_entry_sha":code_sha,"arms":{"tail":totals},
              "direct_padded":baseline,"position_ratios":ratios,"gate":ratios["dev"]<=.95 and ratios["offset"]<1,
              "sha256":{name:ar.digest_file(run/name) for name in files}}
    ar.save_json(run/"protocol.json",protocol)
    ar.save_json(run/"ar-protocol.json",{"chosen":"tail","initial":{f"pixel-initial-{SEED}.pt":FILE_SHA[f"pixel-initial-{SEED}.pt"]},
                                        "source_sha256":ar.digest_file(run/"protocol.json")})
    vq.event("vq_tail.frozen",gate=protocol["gate"],ratios=ratios)


def dense_freeze(run,settings):
    rng=np.random.default_rng(291152)
    pixels,_=read_pixels(settings,"dev")
    used=[set() for _ in pixels]
    for panel in PANELS:
        prior=read_source_meta(settings,panel)
        for row,cut in zip(prior["rows"],prior["cuts"],strict=True):
            used[row].add(int(cut))
    rows=[]
    cuts=[]
    for row,old_cuts in enumerate(used):
        for band in np.array_split(np.arange(N_BLOCKS),4):
            for offset in range(vq.BLOCK):
                allowed=[int(k)*vq.BLOCK+offset for k in band if int(k)*vq.BLOCK+offset not in old_cuts]
                cuts.append(int(rng.choice(allowed)))
                rows.append(row)
    order=rng.permutation(len(rows))
    rows,cuts=np.array(rows)[order],np.array(cuts)[order]
    out=run/"dense-schedule.npz"
    if out.exists():
        raise FileExistsError(out)
    np.savez(out,rows=rows,cuts=cuts,labels=pixels[rows,cuts])
    vq.event("vq_tail.dense_frozen",targets=len(rows),sha256=ar.digest_file(out))


def model_for(run, arm):
    if arm=="tail":
        path=run/MODEL_DIR[arm]/"checkpoint-1000.pt"
    else:
        name=f"{MODEL_DIR[arm]}/checkpoint-1000.pt"
        path=checked(SOURCE/name,FILE_SHA[name])
    model=ar.PixelGru()
    model.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
    model.eval()
    return model


@torch.inference_mode()
def replay(run, stage, panel, arm, settings):
    started=time.perf_counter()
    real_panel="dense" if stage=="dense" else panel
    vq.event("vq_tail.replay_started",stage=stage, panel=real_panel,arm=arm)
    images,codes=read_pixels(settings,"dev")
    meta=read_meta(run/"dense-schedule.npz") if stage=="dense" else read_source_meta(settings,panel)
    verify_meta(images,meta)
    if stage in {"frozen","trained"}:
        output=read_packed(run,f"tail-{panel}.npz")
    else:
        if stage=="dense" and arm=="raw":
            tokenizer=Tokenizer.from_file(str(ar.verify(SOURCE,"raw-bpe.json",settings)))
            remap,words=vq.token_table(tokenizer,0,256)
            prefixes=[images[row,:cut] for row,cut in zip(meta["rows"],meta["cuts"],strict=True)]
            output=vq.bpe_encode(tokenizer,remap,prefixes)
            if any(b"".join(words[t] for t in tokens)!=bytes(prefix) for tokens,prefix in zip(output,prefixes,strict=True)):
                raise ValueError("Direct BPE dense prefix failed recovery")
        else:
            tools=residual_tools(settings)
            if stage=="crossover" and panel in {"dev","offset"}:
                output=read_packed(SOURCE,f"vq-bpe-{panel}.npz")
            else:
                output=old_prefixes(make_bank(images,codes,tools),images,meta)
            decoder=tools[-1]
            if stage=="distal" or (stage=="dense" and arm=="tail"):
                distance=2 if stage=="distal" else 1
                output=[change_block(token,images[row,:cut],decoder,distance) for token,row,cut in
                        zip(output,meta["rows"],meta["cuts"],strict=True)]
            elif stage=="dense" and any(decoder.decode(tokens)!=bytes(images[row,:cut]) for tokens,row,cut in
                                         zip(output,meta["rows"],meta["cuts"],strict=True)):
                raise ValueError("Old VQ dense prefix failed recovery")
    model=model_for(run,arm)
    logits=[]
    batch_shapes=[]
    positions=[]
    for start in range(0,len(output),4000):
        end=min(len(output),start+4000)
        group=output[start:end]
        ids,lengths=vq.allocate(group)
        for i in range(0,len(ids),vq.BATCH):
            lens=lengths[i:i+vq.BATCH].astype(np.int64)
            trimmed=torch.from_numpy(ids[i:i+vq.BATCH,:int(lens.max())].astype(np.int64))
            logits.append(model(trimmed,torch.from_numpy(lens)).numpy())
            batch_shapes.append(trimmed.shape)
        positions.append(vq.summarize(lengths,vq.encoder_output_stats(group)))
    logits=np.concatenate(logits)
    if not np.isfinite(logits).all():
        raise ValueError("Non-finite next byte predictions")
    padded=sum(x["actual_padded"] for x in positions)
    if padded!=sum(a*b for a,b in batch_shapes):
        raise ValueError("Actual tensor is not the advertised batch shape")
    stem=f"{stage}-{real_panel}-{arm}"
    np.savez(run/f"{stem}.npz",logits=logits,batch_shapes=np.array(batch_shapes),**meta)
    totals={key:sum(x[key] for x in positions) for key in positions[0]}
    ar.save_json(run/f"{stem}.json",{"padded":padded,"positions":totals,"targets":len(logits)})
    if stage=="frozen" and panel=="boundary":
        path=checked(SOURCE/"291149-vq-bpe/restored-last-block.npz",FILE_SHA["291149-vq-bpe/restored-last-block.npz"])
        with np.load(path,allow_pickle=False) as prior:
            if any(not np.array_equal(meta[key],prior[key]) for key in meta) or not np.allclose(prior["logits"],logits,rtol=0,atol=2e-5):
                raise ValueError("The verified prior boundary intervention did not reproduce")
    vq.event("vq_tail.replay_complete",stage=stage,panel=real_panel,arm=arm,padded=padded,targets=len(logits),
             average_nll=float(ar.nll(logits,meta["labels"]).mean()),seconds=time.perf_counter()-started)


def grade(path,meta):
    with np.load(path,allow_pickle=False) as f:
        if any(not np.array_equal(meta[key],f[key]) for key in meta):
            raise ValueError(f"Different original targets: {path}")
        value=ar.nll(f["logits"],meta["labels"])
        if "batch_shapes" in f:
            return value,int(np.prod(f["batch_shapes"],axis=1).sum())
    if path.name!="recent-256.npz" or path.parent.parent!=SOURCE:
        raise ValueError(f"Missing actual batch-width evidence: {path}")
    receipt=ar.read_json(path.with_suffix(".json"))
    if receipt["reconstructed_windows"]!=len(value):
        raise ValueError(f"The prior boundary position ledger has a different sample count: {path}")
    return value,receipt["positions"]["actual_padded"]


def old_score_path(panel, arm):
    return SOURCE/MODEL_DIR[arm]/("recent-256.npz" if panel=="boundary" else f"{panel}-1000.npz")


def summary(views,rows,cuts,classes):
    base,old=views["raw"][0],views["old"][0]
    output={"targets":len(rows),"raw_nll":float(base.mean()),"old_nll":float(old.mean()),"results":{}}
    for arm,(values,padded) in views.items():
        if arm in ("raw","old"):
            continue
        comparisons={}
        for name,include in (("all",np.ones(len(rows),bool)),("full_block",(cuts>0)&(cuts%12==0)),
                             ("raw_partial",cuts%12>0),("distal_eligible",cuts>=24)):
            selected=rows[include]
            count=np.bincount(selected,minlength=len(classes))
            present=count>0
            toward_raw=np.bincount(selected,weights=(values-base)[include],minlength=len(classes))[present]/count[present]
            toward_old=np.bincount(selected,weights=(values-old)[include],minlength=len(classes))[present]/count[present]
            comparisons[name]={"targets":int(include.sum()),"versus_raw":ar.paired_intervals(toward_raw,classes[present]),
                               "versus_old":ar.paired_intervals(toward_old,classes[present])}
        output["results"][arm]={"nll":float(values.mean()),"padded":padded,"padded_ratio":padded/views["raw"][1],
                                "fraction_gap_closed":float((old-values).mean()/(old-base).mean()),"comparisons":comparisons}
    return {**output,"raw_padded":views["raw"][1],"old_padded":views["old"][1]}


def report(run,stage,settings):
    with np.load(ar.verify(SOURCE,"schedule.npz",settings),allow_pickle=False) as f:
        classes=f["classes"]
    packed={}
    panels=("dense",) if stage=="dense" else ("dev","offset") if stage in ("crossover","distal") else PANELS
    arm="tail" if stage in ("trained","dense","crossover") else "old"
    for panel in panels:
        meta=read_meta(run/"dense-schedule.npz") if stage=="dense" else read_source_meta(settings,panel)
        views={key:grade(run/f"dense-dense-{key}.npz" if stage=="dense" else old_score_path(panel,key),meta)
               for key in ("raw","old")}
        if stage!="dense":
            path=run/MODEL_DIR["tail"]/"dev-1000.npz" if stage=="trained" and panel=="dev" else run/f"{stage}-{panel}-{arm}.npz"
            if not path.exists():
                raise FileNotFoundError(path)
            views[stage]=grade(path,meta)
        else:
            views["tail"]=grade(run/"dense-dense-tail.npz",meta)
        if stage in ("crossover","distal"):
            reference="trained" if stage=="crossover" else "frozen"
            path=run/MODEL_DIR["tail"]/"dev-1000.npz" if reference=="trained" and panel=="dev" else run/f"{reference}-{panel}-{'tail' if reference=='trained' else 'old'}.npz"
            views["reference_tail"]=grade(path,meta)
        packed[panel]=(meta,views)
    results={panel:summary(views,meta["rows"],meta["cuts"],classes) for panel,(meta,views) in packed.items()}
    if len(packed)>1:
        values=list(packed.values())
        rows=np.concatenate([meta["rows"] for meta,_ in values])
        cuts=np.concatenate([meta["cuts"] for meta,_ in values])
        joined={key:(np.concatenate([view[key][0] for _,view in values]),sum(view[key][1] for _,view in values))
                for key in values[0][1]}
        results["pooled"]=summary(joined,rows,cuts,classes)
    ar.save_json(run/f"report-{stage}.json",results)
    vq.event("vq_tail.reported",stage=stage,panels=list(results),primary=results.get("dev",results.get("dense")))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("prepare","fit","replay","dense-freeze","report"))
    parser.add_argument("--run",type=Path,required=True)
    parser.add_argument("--stage",choices=("frozen","trained","crossover","distal","dense"))
    parser.add_argument("--panel",choices=PANELS)
    parser.add_argument("--arm",choices=MODEL_DIR)
    args=parser.parse_args()
    process=psutil.Process()
    process.nice(psutil.IDLE_PRIORITY_CLASS)
    process.cpu_affinity(process.cpu_affinity()[:1])
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if psutil.virtual_memory().available<4*1024**3:
        raise RuntimeError("At least 4 GiB of available memory is required")
    if args.action=="prepare":
        prep(args.run)
    elif args.action=="fit":
        config=ar.read_json(args.run/"protocol.json")
        if not config["gate"] or not (args.run/"report-frozen.json").is_file():
            raise ValueError("Position gate and frozen model verification must precede training")
        ar.fit(args.run,SEED,"tail",config)
    elif args.action=="dense-freeze":
        dense_freeze(args.run,source_settings())
    elif args.action=="replay":
        if not args.stage or not args.arm or (not args.panel and args.stage!="dense"):
            parser.error("replay requires stage, model arm and panel (or dense stage)")
        replay(args.run,args.stage,args.panel,args.arm,source_settings())
    else:
        if not args.stage:
            parser.error("report requires stage")
        report(args.run,args.stage,source_settings())
