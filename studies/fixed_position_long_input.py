"""Put more observed pixels in the same auditable B8 input budget."""

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np

import fixed_window_wall_data as data
import fixed_window_wall_train as old


RUN = Path("tmp/2026-11-30-fixed-position-long")
ARMS = ("raw","short","long")
WINDOW, TAIL, BATCH, CHUNK = data.WINDOW, 96, data.BATCH, data.CHUNK
CODECS, HISTORY = old.RGB.codecs, old.RGB.history
PAD, MASK = CODECS.PAD, HISTORY.MASK
EXTENSIONS = {"cifar":(0,12,24,36,48),"mnist":(0,16,24,32,48,64,80)}
VERTICAL = np.asarray([False]*len(HISTORY.RAW_LAGS)+[y<0 for y,x in HISTORY.SPATIAL_TAPS])
PAID = WINDOW+1+len(VERTICAL)


@dataclass(frozen=True)
class CodecContext:
    dictionary: object
    kernel: object
    base_geometry: tuple
    taps: np.ndarray
    channels: np.ndarray
    rows: np.ndarray
    cols: np.ndarray
    coordinates: np.ndarray
    extensions: tuple

    def widths(self):
        result = np.zeros(PAD+1,dtype=np.int16)
        result[:256] = 1
        for token, word in self.dictionary.words.items():
            result[token] = len(word)
        return result


def context(name):
    if name == "cifar":
        dictionary = data.rgb_check.registered_dictionary()
        kernel = old.RGB.RGBKernel.create(old.RGB.RUN/old.RGB.LIBRARY,dictionary)
        geometry = CODECS.geometry()
        taps,c,y,x = (tensor.numpy() for tensor in HISTORY.layout())
        coordinates = np.empty((3,32,32),dtype=np.int64)
        coordinates[c,y,x] = np.arange(len(c))
    else:
        dictionary = data.local_vocab.get_codec(data.local_vocab.RUN,"mnist")
        kernel = old.MONO.Kernel.create(old.MONO.RUN/old.MONO.LIBRARY,dictionary)
        order,inverse,y,x,taps,_,geometry = data.mnist.tiled(4)
        c = np.zeros(len(order),dtype=np.int64)
        coordinates = inverse.reshape(1,28,28)
    return CodecContext(dictionary,kernel,geometry,taps,c,y,x,coordinates,EXTENSIONS[name])


def segment_geometry(ctx, starts, size):
    point = starts[:,None]+np.arange(size)
    c,y,x = (field[point] for field in (ctx.channels,ctx.rows,ctx.cols))
    green = np.full_like(point,-1)
    if ctx.coordinates.shape[0] == 3:
        candidate = ctx.coordinates[1,y,x]-starts[:,None]
        green = np.where((c!=1)&(candidate>=0)&(candidate<size),candidate,-1)
    left = ctx.coordinates[c,y,(x-1).clip(0)]-starts[:,None]
    centered = green>=0
    comparable = centered == np.take_along_axis(centered,left.clip(0,size-1),axis=1)
    return np.where((x>0)&(left>=0)&(left<np.arange(size))&comparable,left,-1),green


def segment_transform(values, left, green):
    base = values-np.where(green>=0,np.take_along_axis(values,green.clip(0),axis=1),0).astype(np.uint8)
    return base-np.where(left>=0,np.take_along_axis(base,left.clip(0),axis=1),0).astype(np.uint8)


def segment_restore(values, left, green):
    base = values.copy()
    for i, deps in enumerate(left.T):
        base[:,i] += np.where(deps>=0,base[np.arange(len(base)),deps.clip(0)],0).astype(np.uint8)
    return base+np.where(green>=0,np.take_along_axis(base,green.clip(0),axis=1),0).astype(np.uint8)


def select_extension(short_lengths, cuts, choices):
    free = np.minimum(WINDOW-short_lengths,cuts-WINDOW)
    selected = np.asarray(choices)[np.searchsorted(choices,free,side="right")-1]
    if np.any(selected>free) or np.any(free<0):
        raise ValueError("A BPE prefix would exceed the actual position budget")
    return selected


def add_history(ctx, images, rows, cuts, short, lengths, extent):
    long = short.copy()
    for size in np.unique(extent[extent>0]):
        indices = np.flatnonzero(extent==size)
        starts = cuts[indices]-WINDOW-size
        earlier = images[rows[indices,None],starts[:,None]+np.arange(size)]
        residual = segment_transform(earlier,*segment_geometry(ctx,starts,int(size)))
        left = CODECS.vq.bpe_encode(ctx.dictionary.tokenizer,ctx.dictionary.remap,residual)
        for index, sequence in zip(indices,left,strict=True):
            prefix = len(sequence)
            stop = prefix+lengths[index]
            if prefix>size or stop>WINDOW:
                raise ValueError("An encoded historical segment exceeded its literal bound")
            long[index,prefix:stop] = short[index,:lengths[index]]
            long[index,:prefix] = sequence
    return long


def pack_block(ctx, images, rows, cuts):
    # Length is decided before the extension values are fetched.
    observed = CODECS.windows(images,rows,cuts)
    short_ids,lengths,native_taps = ctx.kernel.block(observed,cuts)
    short = np.full((len(rows),WINDOW),PAD,dtype=np.uint16)
    short[:,:short_ids.shape[1]] = short_ids
    extent = select_extension(lengths,cuts,ctx.extensions)
    long = add_history(ctx,images,rows,cuts,short,lengths,extent)
    return {"raw":observed.astype(np.uint16),"short":short,"long":long},extent,native_taps


def decode(ctx, ids, cuts, arm, widths):
    if ids.shape!=(len(cuts),WINDOW) or np.any(ids>PAD):
        raise ValueError("Invalid fixed-budget packet width or symbol")
    lengths = (ids!=PAD).sum(axis=1)
    if np.any((ids!=PAD)!=(np.arange(WINDOW)[None,:]<lengths[:,None])):
        raise ValueError("Padding must be strictly trailing")
    span = widths[ids]
    if np.any((span==0)&(ids!=PAD)):
        raise ValueError("A token has no shared byte expansion")
    total = span.sum(axis=1)
    if arm=="raw":
        if np.any(ids>=256):
            raise ValueError("The raw control must occupy 192 literal values")
        return ids.astype(np.uint8), np.zeros(len(ids),dtype=np.int64), lengths, np.zeros(len(ids),dtype=np.int64)
    extension = total-WINDOW
    if np.any(~np.isin(extension,ctx.extensions)) or np.any(cuts<total) or (arm=="short" and np.any(extension)):
        raise ValueError("The decoded original span is outside the common protocol")
    ends = np.cumsum(span,axis=1)
    split_at = ((ends<=extension[:,None])&(ids!=PAD)).sum(axis=1)
    prior = np.where(split_at>0,ends[np.arange(len(ids)),(split_at-1).clip(0)],0)
    if np.any(prior!=extension) or np.any(lengths-split_at<TAIL):
        raise ValueError("A word crosses the independently reversible segment fence")
    fences = lengths-TAIL
    residual = [row[a:b] for row,a,b in zip(ids,split_at,fences,strict=True)]
    recent = ids[np.arange(len(ids))[:,None],fences[:,None]+np.arange(TAIL)]
    if np.any(recent>=256) or any((values<256).any() for values in residual):
        raise ValueError("The packet does not carry the same literal recent tail")
    base_old = CODECS.expand_all(residual,ctx.dictionary.words,TAIL)
    base = CODECS.restore(base_old,cuts,*ctx.base_geometry)
    reach = np.zeros((len(ids),WINDOW+max(ctx.extensions)),dtype=np.uint8)
    reach[:,-WINDOW:-TAIL] = base
    reach[:,-TAIL:] = recent
    for width in np.unique(extension[extension>0]):
        selected = np.flatnonzero(extension==width)
        read = [ids[i,:split_at[i]] for i in selected]
        if any((values<256).any() for values in read):
            raise ValueError("The additional history must use the shared residual dictionary")
        previous = CODECS.expand_all(read,ctx.dictionary.words,int(width))
        starts = cuts[selected]-WINDOW-width
        reach[selected,-WINDOW-width:-WINDOW] = segment_restore(previous,*segment_geometry(ctx,starts,int(width)))
    return reach,extension,lengths,split_at


def taps_from_code(ctx, decoded, extension, cuts):
    wanted = ctx.taps[cuts]
    relate = wanted-cuts[:,None]
    read = decoded[np.arange(len(decoded))[:,None],(relate+decoded.shape[1]).clip(0,decoded.shape[1]-1)].astype(np.uint16)
    present = (relate>=-WINDOW-extension[:,None])&(relate<0)
    return np.where(present,read,np.uint16(MASK))


def frozen_inputs(name, role, source, protocol):
    dataset = source/name
    assets = protocol["roles"][name]["assets"]
    images = "dev-images.npy" if role=="dev" else "fit-images.npy"
    record = f"{role}.npz"
    image = np.load(data.check_path(dataset/images,assets[images]),allow_pickle=False)
    keys = (*data.KEYS,"cross","strong") if role=="dev" else data.KEYS
    meta = data.fields(data.check_path(dataset/record,assets[record]),keys)
    return image,meta


def verify_packet(ctx, images, rows, cuts, packs, extension, native_taps, widths):
    taps, lengths = {}, {}
    baseline = CODECS.windows(images,rows,cuts)
    for arm in ARMS:
        visible, expanded, lengths[arm], split_at = decode(ctx,packs[arm],cuts,arm,widths)
        np.testing.assert_array_equal(visible[:,-WINDOW:],baseline)
        np.testing.assert_array_equal(expanded,extension if arm=="long" else np.zeros(len(rows),dtype=np.int64))
        if arm=="long":
            for size in np.unique(expanded[expanded>0]):
                idx = np.flatnonzero(expanded==size)
                start = cuts[idx]-WINDOW-size
                expected = images[rows[idx,None],start[:,None]+np.arange(size)]
                np.testing.assert_array_equal(visible[idx,-WINDOW-size:-WINDOW],expected)
            for i, (fence, count) in enumerate(zip(split_at,lengths["short"],strict=True)):
                np.testing.assert_array_equal(packs[arm][i,fence:fence+count],packs["short"][i,:count])
        taps[arm] = taps_from_code(ctx,visible,expanded,cuts)
    np.testing.assert_array_equal(taps["raw"],taps["short"])
    np.testing.assert_array_equal(taps["short"],native_taps)
    new = (taps["short"]==MASK)&(taps["long"]!=MASK)
    if np.any((taps["short"]!=MASK)&(taps["long"]!=taps["short"])):
        raise ValueError("Extending a window changed a previously observed read value")
    return taps,lengths,new


def prove_hidden(ctx, images, rows, cuts, packs, extensions):
    original = images[rows].copy()
    coordinates = np.arange(original.shape[1])[None,:]
    hidden = (coordinates>=cuts[:,None])|(coordinates<(cuts-WINDOW-extensions)[:,None])
    original[hidden] ^= 255
    changed, reach, _ = pack_block(ctx,original,np.arange(len(rows)),cuts)
    np.testing.assert_array_equal(reach,extensions)
    for arm in ARMS:
        np.testing.assert_array_equal(changed[arm],packs[arm])


def prepare_role(run, source, protocol, name, role, ctx):
    images,meta = frozen_inputs(name,role,source,protocol)
    n = len(meta["rows"])
    blocks = []
    widths = ctx.widths()
    for begin in range(0,n,CHUNK):
        subset = slice(begin,begin+CHUNK)
        rows,cuts,labels = (meta[key][subset] for key in data.KEYS)
        np.testing.assert_array_equal(images[rows,cuts],labels)
        packs,extent,native_taps = pack_block(ctx,images,rows,cuts)
        taps,lengths,new = verify_packet(ctx,images,rows,cuts,packs,extent,native_taps,widths)
        prove_hidden(ctx,images,rows,cuts,packs,extent)
        blocks.append(dict(extension=extent,new=new,
                      **{f"{arm}-{key}":value for arm in ARMS for key,value in
                         (("ids",packs[arm]),("taps",taps[arm]),("length",lengths[arm]))}))
    result = {key:np.concatenate([block[key] for block in blocks]) for key in blocks[0]}
    output = run/f"{name}-{role}.npz"
    with output.open("xb") as stream:
        np.savez_compressed(stream,**meta,**result)
    observed = result["new"][:,VERTICAL]
    if not observed.any():
        raise ValueError("The frozen target board acquired no new causal upper neighbors")
    costs = {}
    for arm in ARMS:
        ids,taps = result[f"{arm}-ids"],result[f"{arm}-taps"]
        paid = ids.size+taps.size+len(meta["cuts"])
        sizes = result[f"{arm}-length"]
        if paid!=PAID*n or ids.shape!=(n,WINDOW) or taps.shape!=(n,len(VERTICAL)):
            raise ValueError("The actual physical model arrays no longer match the baseline budget")
        costs[arm] = dict(physical=int(paid), active=int(sizes.sum())+(PAID-WINDOW)*n,
                          natural=int(sizes.reshape(-1,BATCH).max(1).sum()*BATCH)+(PAID-WINDOW)*n,
                          token_axis_actual=int(ids.size), cut_positions=n, tap_positions=int(taps.size),
                          nominal_bf16_bytes=int(paid)*384)
    return dict(sha256=data.digest(output),targets=n,images=int(len(np.unique(meta["rows"]))),
                costs=costs, new_upper_targets=int(observed.any(axis=1).sum()),new_upper_slots=int(observed.sum()),
                new_slots=int(result["new"].sum()), max_obs=int(result["extension"].max()+WINDOW),
                added_bytes_mean=float(result["extension"].mean()), lowered_cuts=int((meta["cuts"]<WINDOW+max(ctx.extensions)).sum()),
                reencoded_hidden=n)


def prepare(run, source):
    run.mkdir(exist_ok=True,parents=True)
    start = data.files.utc()
    if (run/"gate.json").exists():
        raise FileExistsError(run/"gate.json")
    protocol = old.load_plan(source)
    encoders = data.seal_encoders()
    if protocol["encoder_sources"]!=encoders:
        raise ValueError("The existing native codecs or dictionaries changed")
    cases = {}
    for name in data.DATASETS:
        ctx = context(name)
        for role in ("dev",*(f"train-{seed}" for seed in data.SEEDS)):
            cases[f"{name}-{role}"] = prepare_role(run,source,protocol,name,role,ctx)
            print(name,role,cases[f"{name}-{role}"]["new_upper_targets"],flush=True)
    data.files.save(run/"gate.json",dict(source=source.as_posix(), protocol_sha256=data.digest(source/"protocol.json"),
                    start_utc=start,end_utc=data.files.utc(),extents=EXTENSIONS,batch=BATCH,
                    fixed_token_width=WINDOW,input_positions_each=PAID,physical_same=True,cases=cases))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,default=RUN)
    parser.add_argument("--source",type=Path,default=data.RUN)
    args = parser.parse_args()
    HISTORY.configure_cpu()
    prepare(args.run,args.source)
