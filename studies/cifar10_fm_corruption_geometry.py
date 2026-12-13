"""Measure clean-coordinate retention under the existing discrete-flow transition."""

import argparse
from pathlib import Path

import numpy as np
import psutil
import torch

import cifar10_bpe_discrete_fm as pilot
import cifar10_generation_controls as roles
from cifar10_bpe_fit_exposure import encode, table
from cifar10_fm_cost_ledger import FROZEN, cost, geometry, read, sha
from cifar10_lossless_vq_bpe import scan, unscan
from cifar10_rgb_bpe_pilot import image_sha


FIT80 = Path("tmp/2026-12-02-cifar-bpe-fit80/verified")
TIMES = (0., .25, .5, .75, 1.)
ARMS = ("raw","bpe","iid")
REPEATS = 64
BOOT_SEED = 291203404
SIDE = 32
SIZE = 3072


def noisy_keep(clean, t, classes, seed):
    time = torch.full((2,), t)
    result = pilot.transition(clean,time,classes,torch.Generator().manual_seed(seed))
    replay = torch.Generator().manual_seed(seed)
    noise = torch.randint(classes,clean.shape,generator=replay)
    keep = torch.rand(clean.shape,generator=replay)<time[:,None]
    assert torch.equal(result,torch.where(keep,clean,noise))
    return result.numpy(),keep.numpy()


def longest_gap(mask):
    boundaries = np.flatnonzero(np.diff(np.r_[True,mask,True]))
    return np.diff(boundaries)[::2].max(initial=0)


def metrics(mask, coord):
    image = mask[...,coord]
    absent = ~image
    neighbors = ((absent[...,1:,:]&absent[...,:-1,:]).sum(axis=(-3,-2,-1))+
                 (absent[...,:,1:]&absent[...,:,:-1]).sum(axis=(-3,-2,-1)))
    longest = np.fromiter((longest_gap(row) for row in mask.reshape(-1,SIZE)),
                          dtype=np.int16).reshape(mask.shape[:-1])
    return {
        "kept_fraction": mask.mean(axis=-1),
        "full_rgb": image.all(axis=-3).mean(axis=(-2,-1)),
        "longest_gap": longest,
        "spatial_both_missing": neighbors/(2*3*SIDE*(SIDE-1)),
    }


def costs(rows):
    per_pair = []
    for i in range(0,len(rows),2):
        pair = [i,i+1]
        values = {"images":pair}
        for arm in ("raw","bpe"):
            lengths = [SIZE,SIZE] if arm=="raw" else [len(rows[k]) for k in pair]
            width = max(lengths)
            _, charges = cost(arm,width)
            values[arm] = {"effective":sum(lengths),"paid":2*width,
                "head_classes":geometry(arm)[0][-1][0],
                "conv_flop":{layer:sum(parts.values()) for layer,parts in charges.items()}}
        per_pair.append(values)
    return per_pair


def draw_masks(raw, rows, words):
    shape = (len(TIMES),REPEATS,len(rows))
    masks = np.empty((len(ARMS),*shape,SIZE),dtype=bool)
    # Counts are per valid row. Width-change counts apply only to replaced tokens.
    counts = np.empty((2,*shape,4),dtype=np.int32)
    widths = (np.ones(256,dtype=np.int16),np.asarray(list(map(len,words)),dtype=np.int16))
    for begin in range(0,len(rows),2):
        pair = slice(begin,begin+2)
        bpe = rows[pair]
        bpe_clean = torch.full((2,max(map(len,bpe))),-100,dtype=torch.long)
        for slot,tokens in enumerate(bpe):
            bpe_clean[slot,:len(tokens)] = torch.as_tensor(tokens)
        clean_rows = (raw[pair], bpe)
        for repetition in range(REPEATS):
            seed = pilot.SEED + 10_000 + (begin//2)*REPEATS + repetition
            for arm,clean in enumerate((torch.as_tensor(raw[pair],dtype=torch.long),bpe_clean)):
                for it,t in enumerate(TIMES):
                    noisy, keep = noisy_keep(clean,t,len(widths[arm]),seed)
                    for slot,ids in enumerate(clean_rows[arm]):
                        taken = keep[slot,:len(ids)]
                        corrupted = noisy[slot,:len(ids)]
                        source_widths, noisy_widths = widths[arm][ids], widths[arm][corrupted]
                        masks[arm,it,repetition,begin+slot] = np.repeat(taken,source_widths)
                        counts[arm,it,repetition,begin+slot] = (
                            int((~taken).sum()), int(((~taken)&(corrupted==ids)).sum()),
                            int(((~taken)&(source_widths!=noisy_widths)).sum()), int(noisy_widths.sum()),
                        )
            for slot in range(2):
                image = begin+slot
                permutation = np.random.default_rng(seed*2+slot).permutation(SIZE)
                kept = masks[1,:,repetition,image].sum(axis=-1)
                for it,k in enumerate(kept):
                    match = masks[2,it,repetition,image]
                    match.fill(False)
                    match[permutation[:k]] = True
    np.testing.assert_array_equal(masks[1].sum(axis=-1),masks[2].sum(axis=-1))
    assert not (masks[:,:-1]&~masks[:,1:]).any()
    assert not masks[:,0].any() and masks[:,-1].all()
    assert not counts[0,...,2].any() and (counts[0,...,3]==SIZE).all()
    return masks,counts


def contrast(values, resamples):
    return {"mean":float(values.mean()), "ci95":np.quantile(values[resamples].mean(axis=1),[.025,.975]).tolist(),
            "n_images":len(values)}


def run(out):
    path = FIT80/"fit80-bpe.json"
    fit_record = read(FIT80/"report.json")
    frozen = read(FROZEN)
    fit, raw, identity = roles.image_roles(load_diagnostic=True)
    assert raw.shape==(20,SIZE) and len(set(identity["seen_diagnostic"]))==20
    assert identity["seen_diagnostic"]==frozen["roles"]["seen_diagnostic"]
    assert identity["fit"]==fit_record["fit_identity"]==frozen["roles"]["fit"] and fit.shape==(80,SIZE)
    assert sha(path)==fit_record["fit80_sha256"]
    tok = table(path)
    words = tok[1]
    assert len(words)==1280 and [word.hex() for word in words]==fit_record["fit80_words"]
    rows = encode(tok,raw)
    coord = unscan(np.arange(SIZE))
    np.testing.assert_array_equal(scan(coord[None])[0],np.arange(SIZE))
    for clean,tokens,digest in zip(raw,rows,identity["seen_diagnostic"],strict=True):
        restored = pilot.pixel_rows(words,tokens)
        np.testing.assert_array_equal(restored,clean)
        assert image_sha(unscan(restored))==digest
    write = roles.source.write_result
    write(out/"protocol.json", {
        "source_sha256": {"transition":sha(Path(pilot.__file__)), "vocabulary":sha(path),
                          "role_protocol":sha(FROZEN),"script":sha(Path(__file__))},
        "role":"already-seen 20 generation diagnostic images, two per CIFAR-10 class",
        "image_hashes":identity["seen_diagnostic"],"labels":np.repeat(np.arange(10),2).tolist(),
        "arms":ARMS,"time":TIMES,"repeats":REPEATS,"torch_seed":pilot.SEED,
        "seed_recipe":"transition=291203+10000+pair_index*64+repetition; iid=2*transition+pair_slot",
        "bootstrap_seed":BOOT_SEED,"bootstrap_repeats":4000,"primary_t":.5,
        "primary_gates":{"longest_gap":1,"full_rgb":.005},"target":"latent original retention",
        "torch_version":torch.__version__,"numpy_version":np.__version__,"reference_loaded":False,
        "model_updates":0,"device":"cpu",
    })
    masks, counts = draw_masks(raw,rows,words)
    values = metrics(masks,coord)
    by_image = {key:value.mean(axis=2) for key,value in values.items()}
    np.savez_compressed(out/"masks.npz",packed=np.packbits(masks,axis=-1),
                        lengths=np.asarray(list(map(len,rows))),replacement_counts=counts)
    resamples = (np.random.default_rng(BOOT_SEED).integers(0,2,size=(4000,10,2))+
                 2*np.arange(10)[None,:,None]).reshape(-1,len(rows))
    k = masks[1].sum(axis=-1).astype(np.float64)
    p_full_matched = (k*(k-1)*(k-2)/(SIZE*(SIZE-1)*(SIZE-2))).mean(axis=1)
    lengths = [np.asarray([len(words[i]) for i in row]) for row in rows]
    token_per_rgb = [1+np.count_nonzero(np.diff(np.repeat(np.arange(len(w)),w).reshape(-1,3),axis=-1),
                                       axis=-1) for w in lengths]
    output, per_image = [], []
    for it,t in enumerate(TIMES):
        details = {}
        for name,metric in by_image.items():
            details[name] = {"arm_mean":dict(zip(ARMS,metric[:,it].mean(axis=-1).tolist(),strict=True)),
                "bpe_minus_raw":contrast(metric[1,it]-metric[0,it],resamples),
                "bpe_minus_iid":contrast(metric[1,it]-metric[2,it],resamples)}
        expected = np.array([(t**q).mean() for q in token_per_rgb])
        observed = values["kept_fraction"][:,it].var(axis=1,ddof=1).mean(axis=-1)
        theory = [t*(1-t)/SIZE, float(np.mean([t*(1-t)*sum(w*w)/SIZE**2 for w in lengths]))]
        replacement = {}
        for arm,name in enumerate(ARMS[:2]):
            totals = counts[arm,it,...,:3].sum(axis=(0,1)).tolist()
            sizes = counts[arm,it,...,3]
            replacement[name] = dict(zip(("replaced","accidental_same_id","changed_width"),totals,strict=True))
            replacement[name].update(expanded_bytes_mean=float(sizes.mean()),
                                     wrong_rgb_byte_count=int(np.count_nonzero(sizes!=SIZE)))
        output.append({"time":t,"metrics":details,"replacement":replacement,
                       "full_rgb_expected":{"raw":t**3,"bpe":float(expected.mean()),
                                            "iid_exact_k":float(p_full_matched[it].mean())},
                       "mean_per_image_keep_variance":dict(zip(ARMS,observed.tolist(),strict=True)),
                       "keep_variance_expected_raw_bpe":theory})
        for i,digest in enumerate(identity["seen_diagnostic"]):
            record = {"image":i,"sha256":digest,"label":i//2,"time":t,"bpe_tokens":len(rows[i])}
            for arm,name in enumerate(ARMS):
                record[name] = {key:float(value[arm,it,i]) for key,value in by_image.items()}
            per_image.append(record)
    primary = output[TIMES.index(.5)]["metrics"]
    nominated = any((lo>limit or hi<-limit) for key,limit in (("longest_gap",1),("full_rgb",.005))
                    for lo,hi in [primary[key]["bpe_minus_iid"]["ci95"]])
    write(out/"per-image.json",per_image)
    write(out/"report.json", {"curves":output,"costs_by_pair":costs(rows),"nominate_structure_ablation":nominated,
                             "masks_sha256":sha(out/"masks.npz"),"protocol_sha256":sha(out/"protocol.json"),
                             "roundtrip_images":len(rows),"bootstrap_unit":"image after averaging repeat draws"})
    print({"primary":primary,"nominate":nominated},flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,required=True)
    parser.add_argument("--cpu",type=int,required=True)
    args = parser.parse_args()
    psutil.Process().cpu_affinity([args.cpu])
    roles.source.history.configure_cpu()
    run(args.run)
