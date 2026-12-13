"""Run a frozen-checkpoint, full-alphabet low-rank BPE-80 readout diagnostic."""

import argparse
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np
import psutil
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.flop_counter import FlopCounterMode

import cifar10_bpe_discrete_fm as pilot
from cifar10_fm_cost_ledger import FROZEN, geometry, read, sha
from cifar10_fm_length_template import PLAN, save
from cifar10_fm_sample_shards import generate


PREVIOUS = Path("tmp/2026-12-07-cifar-bpe-same-b2/run")
CHECKPOINT = Path("tmp/2026-12-02-cifar-bpe-fit80-flow38/verified")
CODEC = Path("tmp/2026-12-02-cifar-bpe-fit80/verified")
SAMPLE_MANIFEST = Path("tmp/2026-12-04-cifar-dev-budget/run/manifest.json")
SECTION = "### 保留 1,280 类的秩 5 稠密读出"
PHASES = (2/16,8/16,15/16)
METHODS = ("original","svd","covariance")
METRICS = ("target_ce","kl_from_original","constrained_target_ce")
RANK, NOISE_SEED, BOOT_SEED = 5, 29120804, 29120805
NBOOT, MARGIN, RIDGE, TOL = 1999, .05, 1e-6, 2e-5


def budget():
    old = read(PREVIOUS/"report.json")
    raw_kernels,_ = geometry("raw")
    bpe_kernels,_ = geometry("bpe")
    fixed = sum(6*out*inc*k for out,inc,k in bpe_kernels[:2])
    original = sum(6*out*inc*k for out,inc,k in bpe_kernels)
    increment = 6*(bpe_kernels[-1][0]+bpe_kernels[-1][1])
    raw_unit = sum(6*out*inc*k for out,inc,k in raw_kernels)
    result = {}
    for name,row in old["summaries"].items():
        arms = row["arms"]
        raw = arms["raw"]["current"]
        assert raw_unit*raw["paid"] == raw["work"]
        result[name] = {}
        for layout in ("current","two_groups"):
            source = arms["bpe"][layout]
            n = source["paid"]
            assert source["work"] == original*n
            maximum = (raw["work"]//n-fixed)//increment
            r5, r6 = ((fixed+increment*j)*n for j in (5,6))
            assert maximum == RANK and r5 <= raw["work"] < r6
            result[name][layout] = {"rank_max":maximum,"raw":raw["work"],"bpe_full":source["work"],
                "rank5":r5,"rank6":r6,"logit_elements":n*1280,"extra_bottleneck_elements":n*RANK,
                "rank5_head":n*increment*RANK,"full_head":source["work_by_layer"]["head"]}
    return result


def inputs(role, previous):
    with np.load(PREVIOUS/"position-ledger.npz",allow_pickle=False) as archive:
        ids,lengths = (archive[f"{role}_bpe_{k}"] for k in ("ids","lengths"))
    assert len(lengths) == len(previous[f"{role}_identities"]) == (80 if role == "fit" else 20)
    assert lengths.sum() == len(ids) and np.all((ids >= 0)&(ids < 1280))
    return np.split(ids,np.cumsum(lengths)[:-1])


def load_model(previous, words):
    meta, receipt = [read(CHECKPOINT/k) for k in ("protocol.json","report.json")]
    path = CHECKPOINT/"bpe80-38.pt"
    assert sha(path) == receipt["checkpoint_sha256"]
    pack = torch.load(path,map_location="cpu",weights_only=True)
    assert pack["power"] == meta["power"] == 38 and receipt["steps"] == 243
    bind = pack["binding"]
    assert all(meta[k] == v for k,v in bind.items()) and meta["fit_sha256"] == previous["fit_identities"]
    assert meta["vocabulary_sha256"] == sha(CODEC/"fit80-bpe.json")
    assert meta["frozen_protocol_sha256"] == sha(FROZEN) and not meta["reference_loaded"]
    assert len(words) == meta["classes"] == 1280 and meta["training_seed"] == 291203
    model = pilot.Endpoint(1280).eval()
    model.load_state_dict(pack["state"]["model"], strict=True)
    return model,receipt["checkpoint_sha256"],meta


def noisy_pairs(rows, role, phase):
    for batch_index in range(len(rows)//2):
        pair = rows[2*batch_index:2*batch_index+2]
        target = torch.full((2,max(map(len,pair))),-100,dtype=torch.long)
        for i,row in enumerate(pair):
            target[i,:len(row)] = torch.from_numpy(row.astype(np.int64))
        time = torch.full((2,),PHASES[phase])
        rng = torch.Generator().manual_seed(NOISE_SEED+100000*role+1000*phase+batch_index)
        state = pilot.transition(target,time,1280,rng)
        yield batch_index, state,time,target,target!=-100


def fit_moments(model, rows):
    count = 0
    total, second = np.zeros(24),np.zeros((24,24))
    for phase in range(len(PHASES)):
        for _, state,time,_,active in noisy_pairs(rows,0,phase):
            h = model.hidden(state,time,active).transpose(1,2)[active].numpy().astype(np.float64)
            assert np.isfinite(h).all()
            count += len(h)
            total += h.sum(axis=0)
            second += h.T @ h
    mean = total/count
    covariance = second/count-np.outer(mean,mean)
    return mean,covariance,count


def factors(weight,bias,mean,cov):
    eig, vectors = np.linalg.eigh(cov+np.trace(cov)/24*RIDGE*np.eye(24))
    assert eig.min() > 0
    root = (vectors*np.sqrt(eig))@vectors.T
    inv = (vectors/np.sqrt(eig))@vectors.T
    methods = {}
    for name, scale, inverse in (("svd",np.eye(24),np.eye(24)),("covariance",root,inv)):
        u,s,v = np.linalg.svd(weight@scale,full_matrices=False)
        for r in (RANK,24):
            left,right = u[:,:r]*s[:r],v[:r]@inverse
            residual = weight-left@right
            if r == 24:
                np.testing.assert_allclose(residual,0,atol=1e-11)
            methods[name,r] = (left,right,bias+residual@mean)
    return methods


def projection(parts):
    left,right,bias = parts
    first = nn.Conv1d(24,len(right),1,bias=False)
    second = nn.Conv1d(len(right),1280,1)
    first.weight.copy_(torch.from_numpy(right[...,None]))
    second.weight.copy_(torch.from_numpy(left[...,None]))
    second.bias.copy_(torch.from_numpy(bias))
    return nn.Sequential(first,second).eval()


def precheck(model, heads, rows):
    errors, probe = {},None
    for phase in range(len(PHASES)):
        _,state,time,_,active = next(noisy_pairs(rows,1,phase))
        hidden = model.hidden(state,time,active)
        z = model(state,time,active)
        for name in METHODS[1:]:
            full = heads[name,24](hidden)
            torch.testing.assert_close(full,z,atol=TOL,rtol=TOL)
            errors.setdefault(name,[]).append(float((full-z).abs().max()))
        if phase == 0:
            candidate = deepcopy(model)
            candidate.head = heads["covariance",RANK]
            width = state.shape[1]
            predicted = (15984+6*RANK*(24+1280))*2*width//3
            with FlopCounterMode(display=False) as counter:
                logits = candidate(state,time,active)
            work = sum(n for op,n in counter.get_flop_counts()["Global"].items() if "convolution" in str(op))
            assert logits.shape == (2,1280,width) and work == predicted
            probe = {"input_shape":list(state.shape),"logits_shape":list(logits.shape),"forward_conv_flop":work,"predicted":predicted}
    return errors,probe


def legal_support(target,widths,reach):
    used = np.cumsum(widths[target])-widths[target]
    next_budget = 3072-used[:,None]-widths
    left = np.arange(len(target)-1,-1,-1)[:,None]
    allowed = (next_budget>=0)&reach[left,next_budget.clip(min=0)]
    assert int(widths[target].sum()) == 3072 and np.all(allowed[np.arange(len(target)),target])
    return torch.from_numpy(allowed)


def losses(logits,target,base,allowed):
    log_prob = F.log_softmax(logits,dim=1)
    selected = logits.gather(1,target[:,None])[:,0]
    constrained = logits.masked_fill(~allowed,-torch.inf).logsumexp(dim=1)-selected
    ce = -log_prob.gather(1,target[:,None])[:,0]
    kl = (base.exp()*(base-log_prob)).sum(dim=1)
    ret = np.asarray([float(x.double().sum()) for x in (ce,kl,constrained)])
    assert np.isfinite(ret).all()
    return ret


def evaluate(model,heads,rows,widths,reach,out):
    count = np.asarray(list(map(len,rows)))
    text = np.concatenate(rows).astype("<u2")
    values = np.empty((len(PHASES),len(rows),len(METHODS),len(METRICS)))
    hidden_log, state_log = [],[]
    for phase in range(len(PHASES)):
        for batch_index,state,time,target,active in noisy_pairs(rows,1,phase):
            hidden = model.hidden(state,time,active)
            z = [model.head(hidden),*(heads[m,RANK](hidden) for m in METHODS[1:])]
            hidden_log.append(hidden.transpose(1,2)[active].numpy())
            state_log.append(state[active].numpy().astype("<u2"))
            for i in range(2):
                index = 2*batch_index+i
                length = count[index]
                y = target[i,:length]
                allowed = legal_support(y.numpy(),widths,reach)
                base = F.log_softmax(z[0][i,:,:length].T,dim=1)
                for k,logits in enumerate(z):
                    values[phase,index,k] = losses(logits[i,:,:length].T,y,base,allowed)
    np.savez_compressed(out/"dev-inputs.npz",hidden=np.stack([np.concatenate(hidden_log[i*10:(i+1)*10]) for i in range(3)]),
                        noise=np.stack([np.concatenate(state_log[i*10:(i+1)*10]) for i in range(3)]),targets=text,lengths=count)
    np.savez_compressed(out/"per-image.npz",sums=values,active=count,phases=np.asarray(PHASES))
    picks = np.random.default_rng(BOOT_SEED).integers(len(rows),size=(NBOOT,len(rows)))
    den = count[picks].sum(axis=1)
    detail = {}
    for j,name in enumerate(METHODS):
        delta = values[:,:,j,:]-values[:,:,0,:]
        samples = delta[:,picks,:].sum(axis=2)/den[None,:,None]
        uppers = np.quantile(samples,.95,axis=1)
        detail[name] = {"absolute":(values[:,:,j].sum(axis=1)/count.sum()).tolist(),
                        "delta":(delta.sum(axis=1)/count.sum()).tolist(),"upper95":uppers.tolist(),
                        "passed":bool((uppers<=MARGIN).all())}
    return detail


def samples(model,heads,words,reach,keys,out):
    results = {}
    y,x,c = np.indices((32,32,3))
    address = 12*(16*(y//2)+x//2)+6*(y%2)+3*(x%2)+c
    for label in METHODS:
        candidate = deepcopy(model)
        if label != "original":
            candidate.head = heads[label,RANK]
        rows = []
        for i,key in enumerate(keys):
            status,ids,free,rgb = generate(candidate,words,reach,[key])[0]
            path = out/f"sample-{label}-{i}.npz"
            if status["failure"] is None:
                block = np.frombuffer(b"".join(words[int(j)] for j in ids),dtype=np.uint8)
                assert len(block)==3072 and rgb.shape==(32,32,3) and rgb.dtype==np.uint8
                np.testing.assert_array_equal(block[address],rgb)
            np.savez_compressed(path,ids=ids,free=free,rgb=rgb)
            rows.append({**key,**status,"path":str(path),"sha256":sha(path),"rgb_sha256":sha256(rgb.tobytes()).hexdigest()})
        results[label] = rows
    return results


@torch.inference_mode()
def run(out):
    started = perf_counter()
    frozen = out/"frozen-plan.md"
    plan = PLAN.read_text(encoding="utf-8").split(SECTION,1)[1].split("\n### ",1)[0]
    frozen.write_text(SECTION+plan,encoding="utf-8")
    costs = budget()
    save(out/"budget.json",costs)
    previous = read(PREVIOUS/"protocol.json")
    audit = read(PREVIOUS.parent/"audit/main-readback.json")
    assert not previous["formal_data_read"] and audit["sha256"]["run/position-ledger.npz"] == sha(PREVIOUS/"position-ledger.npz")
    codec = read(CODEC/"report.json")
    words = [bytes.fromhex(w) for w in codec["fit80_words"]]
    widths = np.asarray(list(map(len,words)))
    model,ckpt,meta = load_model(previous,words)
    fit = inputs("fit",previous)
    assert sha256(np.concatenate(fit).astype("<u2").tobytes()).hexdigest() == meta["fit_id_payload_sha256"]
    mean,cov,n = fit_moments(model,fit)
    weight,bias = model.head.weight[:,:,0].numpy().astype(np.float64),model.head.bias.numpy().astype(np.float64)
    parts = factors(weight,bias,mean,cov)
    heads = {k:projection(p) for k,p in parts.items()}
    np.savez_compressed(out/"factors.npz",weight=weight,bias=bias,mean=mean,cov=cov,fit_active=n,
        **{f"{name}{rank}_{k}":v for (name,rank),row in parts.items() for k,v in zip(("left","right","bias"),row,strict=True)})
    freeze_sha = sha(out/"factors.npz")
    dev = inputs("dev",previous)
    equivalent,profile = precheck(model,heads,dev)
    manifest = read(SAMPLE_MANIFEST)
    assert not manifest["reference_or_formal_outputs_loaded"] and manifest["slots"]["bpe80-38"]["sha256"] == ckpt
    keys = [{k:row[k] for k in ("identity","flow_seed","constraint_seed","bpe_length")} for row in manifest["pairs"][:2]]
    reach = pilot.reachability(widths,max(*map(len,dev),*(k["bpe_length"] for k in keys)))
    scores = evaluate(model,heads,dev,widths,reach,out)
    outputs = samples(model,heads,words,reach,keys,out)
    assert sha(out/"factors.npz") == freeze_sha
    assert all(r["failure"] is None for r in outputs["original"])
    verdict = {k:scores[k]["passed"] and all(r["failure"] is None for r in outputs[k]) for k in METHODS[1:]}
    save(out/"report.json",{"budget":costs,"full_rank_max_abs_error":equivalent,"forward_probe":profile,"dev":scores,
         "samples":outputs,"promotion":verdict,"fit_active_for_covariance":n,"run_seconds":perf_counter()-started,"formal_data_read":False})
    save(out/"protocol.json",{"source":sha(Path(__file__)),"frozen_plan":sha(frozen),"checkpoint_sha256":ckpt,
        "vocabulary_sha256":meta["vocabulary_sha256"],"factor_freeze_sha256":freeze_sha,
        "previous_protocol_sha256":sha(PREVIOUS/"protocol.json"),"sample_manifest_sha256":sha(SAMPLE_MANIFEST),
        "fit_identities":previous["fit_identities"],"dev_identities":previous["dev_identities"],"phases":PHASES,
        "rank":RANK,"metrics":METRICS,"margin":MARGIN,"noise_seed":NOISE_SEED,"bootstrap_seed":BOOT_SEED,
        "bootstrap_draws":NBOOT,"formal_data_read":False})
    print("Rank-5 promotion",verdict,flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    args.out.mkdir(parents=True,exist_ok=False)
    run(args.out)
