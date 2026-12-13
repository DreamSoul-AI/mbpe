"""Use the same causal head at the exact shared physical position width."""

import argparse
from pathlib import Path
import time

import numpy as np
import psutil
import torch
from torch.nn import functional as F

import fixed_position_long_input as packet


data,old = packet.data,packet.old
ORDER = (("cifar",291171,("raw","short","long")),
         ("mnist",291171,("short","long","raw")),
         ("mnist",291172,("long","raw","short")),
         ("cifar",291172,("long","short","raw")))


class BudgetReadout(old.RGB.original.routing.TokenReadout):
    def __init__(self, name, dictionary, seed):
        torch.manual_seed(seed)
        super().__init__("raw",None,None)
        if name=="mnist":
            order,_,row,col,taps,_,_ = data.mnist.tiled(4)
            self.core.taps = torch.from_numpy(taps)
            self.core.channel = torch.zeros(len(order),dtype=torch.int64)
            self.core.row = torch.from_numpy(row)
            self.core.column = torch.from_numpy(col)
        if dictionary is not None:
            for token,word in dictionary.words.items():
                self.width[token] = len(word)
                self.representative[token] = (sum(word)+len(word)//2)//len(word)

    def forward(self, ids, cuts, taps):
        # Keep the previous head and all read slots. Derive each row's start from its coded span.
        core = self.core
        valid = ids != packet.PAD
        embeddings = core.byte(self.representative[ids]).masked_fill(~valid[:,:,None],0.)
        span = self.width[ids]
        total = span.sum(1)
        position = torch.minimum((span.cumsum(1)-span.sign()).clamp_min(0),total[:,None]-1)+(cuts-total)[:,None]
        coordinate = core.channel[cuts]*16+core.row[cuts]//8*4+core.column[cuts]//8
        tapped = core.byte(taps).flatten(1)
        query = F.gelu(core.query(torch.cat((tapped,core.coordinate(coordinate)),dim=1)))
        key = core.attention(query)[:,:,None].contiguous()
        weight = torch.bmm(embeddings,key).squeeze(2)*.25
        lag = (core.row[cuts,None]-core.row[position]).clamp(0,32)
        channel = (core.channel[cuts,None]-core.channel[position])%3
        bias = core.row_bias(lag).squeeze(2)+core.channel_bias(channel).squeeze(2)
        weight = (weight+bias).masked_fill(~valid,torch.finfo(weight.dtype).min).softmax(1).masked_fill(~valid,0.)
        memory = torch.bmm(weight[:,None,:],embeddings).squeeze(1)
        hidden = F.gelu(core.combine(torch.cat((query,memory),dim=1)))
        values = taps[:,packet.HISTORY.BYTE_EXPERTS]
        laplace = -(core.levels[None,None,:]-values[:,:,None]).abs()/core.scales[None,:,None]
        distributions = torch.cat((core.category(hidden).log_softmax(-1)[:,None,:],laplace.log_softmax(-1)),dim=1)
        unavailable = F.pad(values==packet.MASK,(1,0),value=False)
        mixing = core.mixture(hidden).masked_fill(unavailable,-torch.inf).log_softmax(1)
        return (distributions+mixing[:,:,None]).logsumexp(1)


def dictionary(name):
    return data.rgb_check.registered_dictionary() if name=="cifar" else data.local_vocab.get_codec(data.local_vocab.RUN,"mnist")


def lookup(run):
    gate = data.files.read(run/"gate.json")
    source = Path(gate["source"])
    data.check_path(source/"protocol.json",gate["protocol_sha256"])
    if gate["input_positions_each"]!=packet.PAID or gate["batch"]!=packet.BATCH or not gate["physical_same"]:
        raise ValueError("Invalid frozen position gate")
    return source,gate


def read_panel(run, name, role):
    _,gate = lookup(run)
    entry = gate["cases"][f"{name}-{role}"]
    archive = data.check_path(run/f"{name}-{role}.npz",entry["sha256"])
    with np.load(archive,allow_pickle=False) as bundle:
        return {key:bundle[key] for key in bundle.files}


def tensors(panel, arm, begin, stop, *, ablation=None):
    sl = slice(begin,stop)
    ids = torch.from_numpy(panel[f"{arm}-ids"][sl].astype(np.int64))
    taps = torch.from_numpy(panel[f"{arm}-taps"][sl].astype(np.int64))
    cuts = torch.from_numpy(panel["cuts"][sl].astype(np.int64))
    labels = torch.from_numpy(panel["labels"][sl].astype(np.int64))
    if ablation == "new-upper":
        mask = panel["new"][sl]&packet.VERTICAL[None,:]
        taps[torch.from_numpy(mask)] = packet.MASK
    if ablation == "immediate-above":
        taps[:,old.RGB.original.routing.ABOVE] = packet.MASK
    paid = ids.numel()+cuts.numel()+taps.numel()
    if (ids.shape!=(packet.BATCH,packet.WINDOW) or taps.shape!=(packet.BATCH,len(packet.VERTICAL))
            or paid!=packet.PAID*packet.BATCH):
        raise ValueError("A model forward no longer uses the exact registered position budget")
    return ids,cuts,taps,labels,paid


def new_model(source, name, seed, arm):
    model = BudgetReadout(name,None if arm=="raw" else dictionary(name),seed)
    protocol = data.files.read(source/"protocol.json")
    filename = f"initial-{seed}.pt"
    path = data.check_path(source/name/filename,protocol["roles"][name]["assets"][filename])
    model.load_state_dict(torch.load(path,weights_only=True))
    return model


@torch.no_grad()
def qualify(run):
    source, gate = lookup(run)
    checks = {}
    for name in data.DATASETS:
        panel = read_panel(run,name,"dev")
        chosen = np.linspace(0,len(panel["rows"])//packet.BATCH-1,64,dtype=np.int64)*packet.BATCH
        receipts = {}
        for seed in data.SEEDS:
            for arm in ("raw","short"):
                case = f"{name}-{seed}-{arm}"
                archive = source/"first-pass"/f"{name}-{seed}-{'raw' if arm=='raw' else 'native'}"
                proof = data.files.read(archive/"proof.json")
                path = data.check_path(archive/"first-epoch.pt",proof["model_sha256"])
                state = torch.load(path,weights_only=True)
                previous,_,_,_ = old.model_and_kernel(source,name,seed,"raw" if arm=="raw" else "native",initial=False,training=False)
                candidate = new_model(source,name,seed,arm).eval()
                previous.load_state_dict(state)
                candidate.load_state_dict(state)
                worst,pad = 0.,0.
                for offset in chosen:
                    ids,cuts,taps,_,_ = tensors(panel,arm,int(offset),int(offset)+packet.BATCH)
                    if arm!="raw":
                        previous.block_taps = taps
                    original = previous(ids,cuts)
                    actual = candidate(ids,cuts,taps)
                    width = int(panel[f"{arm}-length"][offset:offset+packet.BATCH].max())
                    narrow = previous(ids[:,:width],cuts)
                    torch.testing.assert_close(actual,original,rtol=0,atol=1e-6)
                    torch.testing.assert_close(actual,narrow,rtol=0,atol=1e-5)
                    worst = max(worst,float((actual-original).abs().max()))
                    pad = max(pad,float((actual-narrow).abs().max()))
                receipts[case] = dict(checkpoint_sha256=proof["model_sha256"],fixed_max=worst,extra_pad_max=pad,
                                      checked_targets=len(chosen)*packet.BATCH,
                                      params=sum(p.numel() for p in candidate.parameters()),
                                      learned_tensors=len(candidate.state_dict()))
        checks[name] = receipts
    if len({(r["params"],r["learned_tensors"]) for by_ds in checks.values() for r in by_ds.values()})!=1:
        raise ValueError("The readout changed parameter capacity")
    data.files.save(run/"qualify.json",dict(gate_sha256=data.digest(run/"gate.json"),checks=checks,
                    source=source.as_posix(),order=ORDER,ready=True,at_utc=data.files.utc()))


def fit(run, name, seed, arms):
    source,gate = lookup(run)
    check = data.files.read(run/"qualify.json")
    data.check_path(run/"gate.json",check["gate_sha256"])
    role = f"train-{seed}"
    if not check["ready"] or any(gate["cases"][f"{name}-{role}"]["new_upper_targets"]<=0 for role in ("dev",role)):
        raise ValueError("The arm does not have a causal position-budget qualification")
    panel = read_panel(run,name,role)
    for arm in arms:
        path = run/f"{name}-{seed}-{arm}"
        path.mkdir()
        model = new_model(source,name,seed,arm)
        if sum(p.numel() for p in model.parameters()) != 28044:
            raise ValueError("The model capacity changed")
        optimizer = torch.optim.AdamW(model.parameters(),lr=.001)
        paid = 0
        losses,positions = [],[]
        t0 = time.perf_counter()
        started = data.files.utc()
        for begin in range(0,len(panel["rows"]),packet.BATCH):
            ids,cuts,taps,label,count = tensors(panel,arm,begin,begin+packet.BATCH)
            optimizer.zero_grad(set_to_none=True)
            value = F.nll_loss(model(ids,cuts,taps),label)
            if not torch.isfinite(value):
                raise FloatingPointError("A trained prefix emitted non-finite loss")
            value.backward()
            optimizer.step()
            paid += count
            losses.append(float(value.detach()))
            positions.append(count)
        after = data.files.utc()
        elapsed = time.perf_counter()-t0
        if paid != gate["cases"][f"{name}-{role}"]["costs"][arm]["physical"]:
            raise ValueError("Timed training used a different physical input budget")
        steps = {int(state["step"]) for state in optimizer.state_dict()["state"].values()}
        if steps!={len(losses)}:
            raise ValueError("A model parameter missed a registered AdamW update")
        torch.save(model.state_dict(),path/"trained.pt")
        data.write_arrays(path/"training.npz",loss=np.asarray(losses),positions=np.asarray(positions))
        data.files.save(path/"fit.json",dict(dataset=name,seed=seed,arm=arm,targets=len(panel["rows"]),
                        updates=len(losses),paid=paid,params=sum(p.numel() for p in model.parameters()),
                        gate_sha256=data.digest(run/"gate.json"), checkpoint_sha256=data.digest(path/"trained.pt"),
                        trace_sha256=data.digest(path/"training.npz"),
                        run_wall_seconds=elapsed,start_utc=started,end_utc=after))
        print(path.name,"updates",len(losses),"positions",paid,"mean training NLL",float(np.mean(losses)),flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("qualify","fit"))
    parser.add_argument("--run",type=Path,default=packet.RUN)
    args = parser.parse_args()
    packet.HISTORY.configure_cpu()
    torch.use_deterministic_algorithms(True)
    if psutil.Process().cpu_affinity()!=[0] or torch.get_num_threads()!=1:
        raise ValueError("This task uses the registered single CPU0 contract")
    if args.phase=="qualify":
        qualify(args.run)
    else:
        for name,seed,arms in ORDER:
            fit(args.run,name,seed,arms)
