"""Compare true and mismatched history with fixed trained or transferred weights."""

import argparse
from pathlib import Path

import numpy as np
import psutil
import torch
from torch.nn.functional import nll_loss

import fixed_position_long_input as packet
import fixed_position_long_model as model
import fixed_position_long_score as evaluate
import fixed_window_wall_score as previous


data = packet.data


def replacement(ctx, panel, images, out):
    ids,taps = [],[]
    altered = np.zeros(len(panel["rows"]),dtype=bool)
    n = len(images)
    for begin in range(0,len(panel["rows"]),packet.CHUNK):
        sl = slice(begin,begin+packet.CHUNK)
        rows,cuts,extension = (panel[key][sl] for key in ("rows","cuts","extension"))
        lengths,short = (panel[key][sl] for key in ("short-length","short-ids"))
        peer = (rows+n//2) % n
        if np.any(peer==rows):
            raise ValueError("The deterministic donor must be another registered image")
        new = short.copy()
        for width in np.unique(extension[extension>0]):
            selected = np.flatnonzero(extension==width)
            starts = cuts[selected]-packet.WINDOW-width
            coords = starts[:,None]+np.arange(width)
            older = images[peer[selected,None],coords]
            original = images[rows[selected,None],coords]
            altered[begin+selected] = (older!=original).any(axis=1)
            residual = packet.segment_transform(older,*packet.segment_geometry(ctx,starts,int(width)))
            tokens = packet.CODECS.vq.bpe_encode(ctx.dictionary.tokenizer,ctx.dictionary.remap,residual)
            for i,words in zip(selected,tokens,strict=True):
                fence = len(words)
                stop = fence+lengths[i]
                if fence>width or stop>packet.WINDOW:
                    raise ValueError("Mismatched history changed the physical budget")
                new[i,fence:stop] = short[i,:lengths[i]]
                new[i,:fence] = words
        restored,ext,_,fences = packet.decode(ctx,new,cuts,"long",ctx.widths())
        np.testing.assert_array_equal(ext,extension)
        for i, (offset, count) in enumerate(zip(fences,lengths,strict=True)):
            np.testing.assert_array_equal(new[i,offset:offset+count],short[i,:count])
        for width in np.unique(ext[ext>0]):
            idx = np.flatnonzero(ext==width)
            older = cuts[idx,None]-packet.WINDOW-width+np.arange(width)
            np.testing.assert_array_equal(restored[idx,-packet.WINDOW-width:-packet.WINDOW],images[peer[idx,None],older])
        visible = packet.taps_from_code(ctx,restored,ext,cuts)
        short_taps = panel["short-taps"][sl]
        present = short_taps!=packet.MASK
        np.testing.assert_array_equal(visible[present],short_taps[present])
        np.testing.assert_array_equal((visible!=packet.MASK)&~present,panel["new"][sl])
        ids.append(new)
        taps.append(visible)
    altered_input = {"long-ids":np.concatenate(ids),"long-taps":np.concatenate(taps)}
    with out.open("xb") as stream:
        np.savez_compressed(stream, changed=altered,**altered_input,**{key:panel[key] for key in data.KEYS})
    return panel|altered_input,altered


def pair_stats(a,b,panel,groups,selected,seed):
    rows = panel["rows"]
    scopes = dict(all=np.ones(len(rows),dtype=bool),new_upper=panel["new"][:,packet.VERTICAL].any(axis=1),
                  cross=panel["cross"],strong=panel["strong"],changed_segment=selected)
    return {name:previous.stats(a[keep],b[keep],rows[keep],groups,seed+i)
            for i,(name,keep) in enumerate(scopes.items()) if keep.any()}


def controls(run):
    source,gate = model.lookup(run)
    protocol = data.files.read(source/"protocol.json")
    target = run/"history-controls"
    target.mkdir()
    begin = data.files.utc()
    result = {}
    for name in data.DATASETS:
        panel = model.read_panel(run,name,"dev")
        images, _ = packet.frozen_inputs(name,"dev",source,protocol)
        group = np.array([row.get("label",0) for row in data.files.read(source/name/"identities.json")["dev"]])
        suppl,changed = replacement(packet.context(name),panel,images,target/f"{name}-donor-input.npz")
        n = len(panel["rows"])
        counts, by_seed, pure = {},{},{}
        for seed in data.SEEDS:
            long_path = run/f"{name}-{seed}-long"
            fit = data.files.read(long_path/"fit.json")
            long_state = data.check_path(long_path/"trained.pt",fit["checkpoint_sha256"])
            long = model.new_model(source,name,seed,"long").eval()
            long.load_state_dict(torch.load(long_state,weights_only=True))
            true = evaluate.get_scores(run,name,panel,seed)["long"]
            donor,counts["donor"] = evaluate.scores(long,suppl,"long",None)
            np.testing.assert_array_equal(true[~changed],donor[~changed])

            archive = source/"first-pass"/f"{name}-{seed}-native"
            proof = data.files.read(archive/"proof.json")
            reference = data.check_path(archive/"first-epoch.pt",proof["model_sha256"])
            old_model = model.new_model(source,name,seed,"short").eval()
            old_model.load_state_dict(torch.load(reference,weights_only=True))
            short,counts["short_transfer"] = evaluate.scores(old_model,panel,"short",None)
            expanded,counts["long_transfer"] = evaluate.scores(old_model,panel,"long",None)
            old_metrics = data.fields(data.check_path(archive/"first-epoch-scores.npz",proof["score_sha256"]),
                                      (*data.KEYS,"nll"))
            for key in data.KEYS:
                np.testing.assert_array_equal(old_metrics[key],panel[key])
            np.testing.assert_allclose(short,old_metrics["nll"],rtol=0,atol=1e-5)
            np.testing.assert_array_equal(short[panel["extension"]==0],expanded[panel["extension"]==0])
            old_delta = float(np.abs(short-old_metrics["nll"]).max())
            expected = gate["cases"][f"{name}-dev"]["costs"]["raw"]["physical"]
            if set(counts.values())!={expected}:
                raise ValueError("The additional control changed the physical model shapes")
            data.write_arrays(target/f"{name}-{seed}-scores.npz",real=true,donor=donor,old_short=short,old_long=expanded,
                              **{key:panel[key] for key in data.KEYS})
            pure[seed] = (true,donor,short,expanded)
            by_seed[str(seed)] = dict(donor_minus_real=pair_stats(true,donor,panel,group,changed,seed),
                                      transfer_long_minus_short=pair_stats(short,expanded,panel,group,changed,seed),
                                      checkpoint_sha256=fit["checkpoint_sha256"],transfer_sha256=proof["model_sha256"],
                                      old_short_max_logprob_difference=old_delta,counts=counts.copy())
        true,donor,short,expanded = np.stack(list(pure.values())).mean(axis=0,dtype=np.float64)
        result[name] = dict(targets=n,changed=int(changed.sum()),donor_stride=len(images)//2,by_seed=by_seed,
                            seed_mean=dict(donor_minus_real=pair_stats(true,donor,panel,group,changed,781451),
                                transfer_long_minus_short=pair_stats(short,expanded,panel,group,changed,781451)))
        print(name,result[name]["seed_mean"]["donor_minus_real"]["all"]["delta"],
              result[name]["seed_mean"]["transfer_long_minus_short"]["all"]["delta"],flush=True)
    data.files.save(target/"report.json",dict(start_utc=begin,end_utc=data.files.utc(),results=result))


@torch.no_grad()
def natural_forward(head,panel,arm):
    values,paid = [],0
    for start in range(0,len(panel["rows"]),packet.BATCH):
        stop = start+packet.BATCH
        ids,cuts,taps,labels,_ = model.tensors(panel,arm,start,stop)
        width = int(panel[f"{arm}-length"][start:stop].max())
        natural = ids[:,:width]
        values.append(nll_loss(head(natural,cuts,taps),labels,reduction="none").numpy())
        paid += natural.numel()+cuts.numel()+taps.numel()
    return np.concatenate(values),paid


def all_new_mask(panel, ids=None, taps=None):
    if ids is None:
        ids,taps = panel["long-ids"],panel["long-taps"]
    return panel|{"long-ids":ids,
                  "long-taps":np.where(panel["new"],np.uint16(packet.MASK),taps.astype(np.uint16))}


def mechanisms(run):
    source,gate = model.lookup(run)
    target = run/"history-mechanisms"
    target.mkdir()
    report = {}
    for name in data.DATASETS:
        panel = model.read_panel(run,name,"dev")
        other = data.fields(run/"history-controls"/f"{name}-donor-input.npz",
                            (*data.KEYS,"changed","long-ids","long-taps"))
        for key in data.KEYS:
            np.testing.assert_array_equal(other[key],panel[key])
        groups = np.array([x.get("label",0) for x in data.files.read(source/name/"identities.json")["dev"]])
        actuals, costs, outcomes = {},{},{}
        for seed in data.SEEDS:
            baseline = evaluate.get_scores(run,name,panel,seed)
            costs[str(seed)] = {}
            for arm in packet.ARMS:
                folder = run/f"{name}-{seed}-{arm}"
                receipt = data.files.read(folder/"fit.json")
                weights = data.check_path(folder/"trained.pt",receipt["checkpoint_sha256"])
                head = model.new_model(source,name,seed,arm).eval()
                head.load_state_dict(torch.load(weights,weights_only=True))
                fresh, paid = natural_forward(head,panel,arm)
                price = gate["cases"][f"{name}-dev"]["costs"][arm]["natural"]
                if paid!=price:
                    raise ValueError("Natural B8 did not consume the claimed real number of positions")
                np.testing.assert_allclose(fresh,baseline[arm],rtol=0,atol=1e-5)
                costs[str(seed)][arm] = dict(paid=paid,max_nll_difference=float(np.abs(fresh-baseline[arm]).max()))
                if arm=="long":
                    real, a = evaluate.scores(head,all_new_mask(panel),"long",None)
                    donor, b = evaluate.scores(head,all_new_mask(panel,other["long-ids"],other["long-taps"]),"long",None)
                    if a!=b or a!=gate["cases"][f"{name}-dev"]["costs"][arm]["physical"]:
                        raise ValueError("The masked donor test changed physical positions")
                    actuals[seed] = (real,donor)
                    data.write_arrays(target/f"{name}-{seed}-scores.npz",real=real,donor=donor,
                                      **{key:panel[key] for key in data.KEYS})
                    outcomes[str(seed)] = pair_stats(real,donor,panel,groups,other["changed"],seed)
        real,donor = np.stack(list(actuals.values())).mean(0,dtype=np.float64)
        donors = (other["long-ids"]!=packet.PAD).sum(axis=1)
        reference = panel["long-length"]
        report[name] = dict(costs=costs,by_seed=outcomes,seed_mean=pair_stats(real,donor,panel,groups,other["changed"],781459),
                            donor_active_axis=int(donors.sum()),real_active_axis=int(reference.sum()),
                            donor_natural_axis=int(donors.reshape(-1,packet.BATCH).max(1).sum()*packet.BATCH),
                            real_natural_axis=int(reference.reshape(-1,packet.BATCH).max(1).sum()*packet.BATCH))
        print(name,report[name]["seed_mean"]["all"]["delta"],flush=True)
    data.files.save(target/"report.json",report)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,default=packet.RUN)
    parser.add_argument("--mechanism-check",action="store_true")
    parser.add_argument("--cpu",type=int)
    args = parser.parse_args()
    if args.cpu is not None:
        psutil.Process().cpu_affinity([args.cpu])
    packet.HISTORY.configure_cpu()
    torch.use_deterministic_algorithms(True)
    if args.mechanism_check:
        mechanisms(args.run)
    else:
        controls(args.run)
