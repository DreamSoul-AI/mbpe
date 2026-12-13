"""Remove the far part of the added history without changing trained weights."""

import argparse
from pathlib import Path

import numpy as np
import torch

import fixed_position_long_input as packet
import fixed_position_long_model as model
import fixed_position_long_score as scoring
import fixed_window_wall_score as paired_stats


data = packet.data


def retained_board(ctx,images,panel):
    n = len(panel["rows"])
    reduced = np.asarray(ctx.extensions)[np.searchsorted(ctx.extensions,panel["extension"]//2,side="right")-1]
    ids = np.empty_like(panel["long-ids"])
    taps = np.empty_like(panel["long-taps"])
    availability = np.empty_like(panel["new"],dtype=bool)
    widths = ctx.widths()
    for begin in range(0,n,packet.CHUNK):
        sl = slice(begin,begin+packet.CHUNK)
        rows,cuts = panel["rows"][sl],panel["cuts"][sl]
        short = panel["short-ids"][sl]
        amount = reduced[sl]
        coded = packet.add_history(ctx,images,rows,cuts,short,panel["short-length"][sl],amount)
        recovered,extra,_,fence = packet.decode(ctx,coded,cuts,"long",widths)
        np.testing.assert_array_equal(extra,amount)
        np.testing.assert_array_equal(recovered[:,-packet.WINDOW:],packet.CODECS.windows(images,rows,cuts))
        for width in np.unique(extra[extra>0]):
            i = np.flatnonzero(extra==width)
            x = cuts[i,None]-packet.WINDOW-width+np.arange(width)
            np.testing.assert_array_equal(recovered[i,-packet.WINDOW-width:-packet.WINDOW],images[rows[i,None],x])
        for i,(offset,count) in enumerate(zip(fence,panel["short-length"][sl],strict=True)):
            np.testing.assert_array_equal(coded[i,offset:offset+count],short[i,:count])
        read = packet.taps_from_code(ctx,recovered,extra,cuts)
        earlier = (read!=packet.MASK)&(panel["short-taps"][sl]==packet.MASK)
        if np.any(earlier&~panel["new"][sl]):
            raise ValueError("Truncating the long history introduced a new readable position")
        ids[sl],taps[sl],availability[sl] = coded,read,earlier
    return panel|{"long-ids":ids,"long-taps":taps},reduced,availability


def evaluate(run):
    source,gate = model.lookup(run)
    source_protocol = data.files.read(source/"protocol.json")
    dense = run/"dense-remainder"
    sealed = data.files.read(dense/"frozen.json")
    output = run/"half-extension"
    output.mkdir()
    result = {}
    started = data.files.utc()
    for name in data.DATASETS:
        archive = data.check_path(dense/f"{name}.npz",sealed["results"][name]["sha256"])
        with np.load(archive,allow_pickle=False) as bundle:
            panel = {key:bundle[key] for key in bundle.files}
        identities = data.files.read(source/name/"identities.json")["dev"]
        groups = np.array([item.get("label",0) for item in identities],dtype=np.int64)
        images,_ = packet.frozen_inputs(name,"dev",source,source_protocol)
        inputs,extent,new = retained_board(packet.context(name),images,panel)
        scopes = dict(all=np.ones(len(extent),dtype=bool),cross=panel["cross"],strong=panel["strong"],
                      keeps_new_upper=new[:,packet.VERTICAL].any(axis=1))
        samples, by_seed = {},{}
        for seed in data.SEEDS:
            fit = run/f"{name}-{seed}-long"
            trained = data.files.read(fit/"fit.json")
            head = model.new_model(source,name,seed,"long").eval()
            head.load_state_dict(torch.load(data.check_path(fit/"trained.pt",trained["checkpoint_sha256"]),
                                            weights_only=True))
            earlier = data.fields(dense/f"{name}-{seed}-scores.npz",(*data.KEYS,"long","extension-removed"))
            for key in data.KEYS:
                np.testing.assert_array_equal(earlier[key],panel[key])
            loss,paid = scoring.scores(head,inputs,"long",None)
            if paid!=sealed["results"][name]["paid"]:
                raise ValueError("Truncating the added history changed the actual model budget")
            np.testing.assert_array_equal(loss[extent==0],earlier["extension-removed"][extent==0])
            data.write_arrays(output/f"{name}-{seed}.npz",half=loss,extent=extent,
                              **{key:panel[key] for key in data.KEYS})
            samples[seed] = dict(full=earlier["long"], half=loss, none=earlier["extension-removed"])
        for seed,scores in samples.items():
            by_seed[str(seed)] = {k:paired_stats.stats(scores["full"][keep],scores["half"][keep],
                                                      panel["rows"][keep],groups,seed)
                                  for k,keep in scopes.items()}
        averages = {key:np.stack([s[key] for s in samples.values()]).mean(0,dtype=np.float64)
                    for key in ("full","half","none")}
        result[name] = dict(mean_added_bytes=float(extent.mean()),keeps_new_upper=int(scopes["keeps_new_upper"].sum()),
                            paid=paid,by_seed=by_seed,seed_mean={
                                name:{alternative:paired_stats.stats(averages["full"][mask],averages[alternative][mask],
                                             panel["rows"][mask],groups,781461)
                                for alternative in ("half","none")} for name,mask in scopes.items()})
        print(name,result[name]["seed_mean"]["all"]["half"]["delta"],flush=True)
    data.files.save(output/"report.json",dict(start_utc=started,end_utc=data.files.utc(),results=result))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,default=packet.RUN)
    args = parser.parse_args()
    packet.HISTORY.configure_cpu()
    torch.use_deterministic_algorithms(True)
    evaluate(args.run)
