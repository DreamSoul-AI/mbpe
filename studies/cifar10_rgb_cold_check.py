"""Frozen RGB sources and input, causality, and model qualification."""

import argparse
from hashlib import sha256
from pathlib import Path
import time

import numpy as np
import torch

import cifar10_rgb_cold_codec as rgb


study,history,codecs = rgb.original,rgb.history,rgb.codecs
bench = rgb.mono.bench
SEEDS, BATCH, CHUNK = study.SEEDS,study.BATCH,bench.CHUNK
PANELS = {"sparse":(24000,4608000,3928552),"dense":(134400,25804800,None)}
ATOL = 1e-5
KEYS = ("rows","cuts","labels")


def source_files(run):
    files = (run/rgb.LIBRARY,Path(rgb.__file__),
             Path(rgb.__file__).with_name("cifar10_rgb_cold_kernel.c"),
             Path(rgb.mono.__file__),Path(rgb.mono.__file__).with_name("mnist_window_cold_kernel.c"))
    return {path.name:history.digest_file(path) for path in files}


def registered_dictionary():
    protocol = history.read_json(rgb.PRIOR/"protocol.json")
    path = codecs.previous.PREDICTOR_RUN/"predictor-bpe.json"
    if history.digest_file(path)!=protocol["sources"]["fixed_difference_vocab"]:
        raise ValueError("The registered RGB frequency vocabulary changed")
    return codecs.fixed_codec("diff")


def load_panel(panel,seeds):
    images,rows,cuts,labels = study.panel("dev")
    checksums = history.read_json(rgb.PRIOR/"artifact-sha256.json")
    if panel=="dense":
        path = rgb.PRIOR/"dense-group-050.npz"
        account = history.read_json(rgb.PRIOR/"dense-account-050.json")
        if history.digest_file(path)!=account["score_sha256"]:
            raise ValueError("The registered dense target board changed")
        with np.load(path,allow_pickle=False) as archive:
            meta = {key:archive[key] for key in KEYS}
            anchor = {(seed,arm):archive[f"{arm}_{seed}_full"]
                      for seed in seeds for arm in ("raw","diff")}
            dense_shapes = {arm:archive[f"shape_{arm}"] for arm in ("raw","diff")}
        if np.unique(meta["rows"]).tolist()!=sorted(account["owners"]):
            raise ValueError("The archived dense image identities changed")
        accounts = account["arm"]
    else:
        meta = dict(zip(KEYS,(rows,cuts,labels),strict=True))
        anchor,dense_shapes = {},{}
        protocol = history.read_json(rgb.PRIOR/"protocol.json")
        accounts = {arm:protocol["accounts"][f"dev-{arm}"] for arm in ("raw","diff")}
        for seed in seeds:
            for arm in ("raw","diff"):
                path = rgb.PRIOR/f"scores-{arm}-{seed}.npz"
                bench.trusted(path,checksums)
                with np.load(path,allow_pickle=False) as archive:
                    anchor[seed,arm] = archive["full"]
                    shape = archive["shape_full"]
                    if arm in dense_shapes:
                        np.testing.assert_array_equal(dense_shapes[arm],shape)
                    dense_shapes[arm] = shape
                    for key in KEYS:
                        np.testing.assert_array_equal(archive[key],meta[key])
    count,raw,diff = PANELS[panel]
    if (len(meta["rows"])!=count or len(np.unique(meta["rows"]*rgb.GRID+meta["cuts"]))!=count
            or accounts["raw"]["actual_padded"]!=raw or (diff is not None and accounts["diff"]["actual_padded"]!=diff)):
        raise ValueError("The board is no longer the registered group of unique RGB targets")
    np.testing.assert_array_equal(images[meta["rows"],meta["cuts"]],meta["labels"])
    states = {}
    for seed in seeds:
        for arm in ("raw","diff"):
            path = rgb.PRIOR/f"{arm}-{seed}"/"checkpoint.pt"
            bench.trusted(path,checksums)
            states[seed,arm] = path
    return images,meta,anchor,dense_shapes,states,accounts


def metadata_hash(meta):
    return sha256(b"".join(meta[key].tobytes() for key in KEYS)).hexdigest()


def models(dictionary,geometry,seed,checkpoint):
    old = study.routing.new_model("diff",seed,dictionary,geometry)
    new = rgb.RGBReadout(dictionary,seed)
    state = torch.load(checkpoint,weights_only=True)
    for model in (old,new):
        model.load_state_dict(state)
        model.eval()
    for key in ("width","representative"):
        torch.testing.assert_close(getattr(old,key),getattr(new,key),rtol=0,atol=0)
    return old,new


def updated_pairs(images,meta,kernel,old,new):
    for model in (old,new):
        model.train()
    opt = [torch.optim.AdamW(model.parameters(),lr=.001) for model in (old,new)]
    starts = np.linspace(0,len(meta["rows"])//BATCH-1,32,dtype=np.int64)*BATCH
    max_loss = 0.
    for offset in starts:
        batch = bench.fields(meta,offset,offset+BATCH)
        rgb_window = codecs.windows(images,batch["rows"],batch["cuts"])
        batch["ids"],batch["lengths"],taps = kernel.block(rgb_window,batch["cuts"])
        ids,_,cuts,labels = study.tensor_batch(batch,0)
        new.block_taps = torch.from_numpy(taps).long()
        a = bench.step_for(old,ids,cuts,labels,opt[0])
        b = bench.step_for(new,ids,cuts,labels,opt[1])
        max_loss = max(max_loss,abs(a-b))
        for pa,pb in zip(old.parameters(),new.parameters(),strict=True):
            torch.testing.assert_close(pa,pb,rtol=0,atol=ATOL)
            torch.testing.assert_close(pa.grad,pb.grad,rtol=0,atol=ATOL)
        torch.testing.assert_close(opt[0].state_dict(),opt[1].state_dict(),rtol=0,atol=ATOL)
    if max_loss>ATOL:
        raise ValueError("A true RGB update diverged after the readout replacement")
    return {"batches":len(starts),"max_loss_delta":max_loss,"tolerance":ATOL}


@torch.no_grad()
def checked_logits(batch,taps,pairs):
    matches = dict.fromkeys(pairs,0)
    errors = dict.fromkeys(pairs,0.)
    for i in range(0,len(taps),BATCH):
        ids,_,cuts,_ = study.tensor_batch(batch,i)
        read = torch.from_numpy(taps[i:i+BATCH]).long()
        for seed,(old,new) in pairs.items():
            new.block_taps = read
            torch.testing.assert_close(old.tap_values(ids,cuts),read,rtol=0,atol=0)
            a,b = old(ids,cuts),new(ids,cuts)
            torch.testing.assert_close(a,b,rtol=0,atol=ATOL)
            matches[seed] += int((a==b).sum())
            errors[seed] = max(errors[seed],float((a-b).abs().max()))
    return matches,errors


def gate_panel(panel,run,dictionary,kernel):
    seeds = SEEDS if panel=="sparse" else SEEDS[:1]
    images,meta,_,shapes,states,accounts = load_panel(panel,seeds)
    geometry = codecs.geometry()
    pairs = {seed:models(dictionary,geometry,seed,states[seed,"diff"]) for seed in seeds}
    reference = study.data_for(rgb.PRIOR,"dev","diff") if panel=="sparse" else None
    absolute_taps = next(iter(pairs.values()))[0].core.taps.numpy()
    width = accounts["diff"]["width_max"]
    stream_hash = sha256()
    bits,errors = dict.fromkeys(seeds,0),dict.fromkeys(seeds,0.)
    paid,above_old,above_tail,with_green = 0,0,0,0
    n = len(meta["rows"])
    addresses = np.arange(rgb.GRID)[None,:]
    for i in range(0,n,CHUNK):
        stop = min(i+CHUNK,n)
        pack = bench.fields(meta,i,stop)
        rows,cuts = pack["rows"],pack["cuts"]
        observed = codecs.windows(images,rows,cuts)
        ids,lengths,taps = kernel.block(observed,cuts)
        if reference is None:
            expect = bench.encode_and_pack(observed,cuts,{"name":"diff","dictionary":dictionary},geometry)
        else:
            expect = reference["ids"][i:stop,:ids.shape[1]],reference["lengths"][i:stop]
        np.testing.assert_array_equal(ids,expect[0])
        np.testing.assert_array_equal(lengths,expect[1])
        np.testing.assert_array_equal(lengths.reshape(-1,BATCH).max(1),shapes["diff"][i//BATCH:stop//BATCH,1])
        padded = np.full((len(ids),width),codecs.PAD,dtype=np.uint16)
        padded[:,:ids.shape[1]] = ids
        stream_hash.update(padded)
        old_words = [row[:int(n_tokens)-rgb.OLD] for row,n_tokens in zip(ids,lengths,strict=True)]
        old = codecs.expand_all(old_words,dictionary.words,rgb.OLD)
        np.testing.assert_array_equal(codecs.restore(old,cuts,*geometry),observed[:,:rgb.OLD])
        tail_indices = lengths[:,None]-rgb.OLD+np.arange(rgb.OLD)
        np.testing.assert_array_equal(np.take_along_axis(ids,tail_indices,axis=1),observed[:,rgb.OLD:])
        green = geometry[1][cuts]
        anchor = np.take_along_axis(observed[:,:rgb.OLD],green.clip(0),axis=1)
        centered = observed.copy()
        centered[:,:rgb.OLD] -= np.where(green>=0,anchor,0).astype(np.uint8)
        np.testing.assert_array_equal(kernel.center(observed,cuts),centered)

        at = absolute_taps[cuts]
        wanted = (at>=cuts[:,None]-rgb.WINDOW)&(at<cuts[:,None])
        raw_values = images[rows[:,None],at.clip(0,rgb.GRID-1)].astype(np.uint16)
        raw_values[~wanted] = history.MASK
        np.testing.assert_array_equal(raw_values,taps)
        distance = cuts-at[:,study.routing.ABOVE]
        above_old += int((distance==186).sum())
        above_tail += int((distance==6).sum())
        with_green += int((green>=0).sum())
        for mask in (addresses>=cuts[:,None],addresses<cuts[:,None]-rgb.WINDOW):
            mutated = images[rows] ^ (mask.astype(np.uint8)*255)
            new_window = codecs.windows(mutated,np.arange(len(rows)),cuts)
            for a,b in zip(kernel.block(new_window,cuts),(ids,lengths,taps),strict=True):
                np.testing.assert_array_equal(a,b)
        pack.update(ids=ids,lengths=lengths)
        eq,err = checked_logits(pack,taps,pairs)
        for seed in pairs:
            bits[seed] += eq[seed]
            errors[seed] = max(errors[seed],err[seed])
        paid += int(lengths.reshape(-1,BATCH).max(1).sum()*BATCH)
        if stop%(32*CHUNK)==0 or stop==n:
            history.event("rgb_cold.gate_progress",panel=panel,targets=stop)
    if paid!=accounts["diff"]["actual_padded"]:
        raise ValueError("The actual RGB gate charged a different width")
    if panel=="dense" and stream_hash.hexdigest()!=accounts["diff"]["tensor_ids_sha256"]:
        raise ValueError("Dense reconstructed token tensor differs from the original saved SHA")
    updates = {seed:updated_pairs(images,meta,kernel,*pairs[seed]) for seed in seeds} if panel=="sparse" else {}
    return {"targets":n,"logits_exact":bits,"logits_max_abs_diff":errors,
            "ids_sha256":stream_hash.hexdigest(),"actual_padded":paid,"updates":updates,
            "observed_green_addresses":with_green,"above_old":above_old,"above_tail":above_tail,
            "future_and_before_window_checks":n,"metadata_sha256":metadata_hash(meta)}


def check(run):
    library = run/rgb.LIBRARY
    dictionary = registered_dictionary()
    kernel = rgb.RGBKernel.create(library,dictionary)
    results = {panel:gate_panel(panel,run,dictionary,kernel) for panel in PANELS}
    result = {"panels":results,"sources":source_files(run),"shared_tables":kernel.shared_bytes}
    history.save_json(run/"gate.json",result)
    history.event("rgb_cold.gate_pass",**result)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,default=rgb.RUN)
    args = parser.parse_args()
    history.configure_cpu()
    check(args.run)
