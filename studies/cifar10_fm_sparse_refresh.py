"""Audit sparse refresh projections against the existing frozen CPU sampler."""

import argparse
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np
import psutil
import torch
from torch import nn

from cifar10_fm_input_only import PLAN, Reader, VOCAB, read, save, sha
from cifar10_fm_reach_index import ReachIndex
from cifar10_fm_sample_shards import _all_finite_scores, generate, pilot


OLD = Path("tmp/2026-12-04-cifar-dense512-pilot/gpu")
RAW = Path("tmp/2026-12-01-cifar-fm-38/dense/raw.pt")
RUST = Path("tmp/2026-12-04-cifar-rust-reach/reach_index.dll")
IDENTITIES = (0, 1, 6, 7)
GROUPS = tuple((i,) for i in IDENTITIES) + ((0, 1), (6, 7))
TRUNK_FORWARD = 5328


def digest(tensor):
    return sha256(tensor.detach().contiguous().numpy().tobytes()).hexdigest()


def decode(words, ids):
    return pilot.pixels(pilot.pixel_rows(words, ids))


def assets(reader):
    prior = read(OLD/"protocol.json")
    training = read(OLD/"training.json")
    assert not prior["formal_or_sealed_data_read"] and len(set(prior["fit"])) == 80
    assert sha(OLD/"protocol.json") == training["protocol_sha256"]
    for path in (RAW, RUST, VOCAB):
        assert sha(path) == prior["files"][str(path)]
    bpe_path = OLD/"bpe512-38.pt"
    assert sha(bpe_path) == training["checkpoint_sha256"]
    bpe_state = torch.load(bpe_path, map_location="cpu", weights_only=True)
    assert bpe_state["binding"]["classes"] == 768 and bpe_state["binding"]["power"] == 38
    models = {}
    for arm, weights, words in (("raw", torch.load(RAW, map_location="cpu", weights_only=True), reader.words[:256]),
                                ("bpe512", bpe_state["state"]["model"], reader.words)):
        model = pilot.Endpoint(weights["embedding.weight"].shape[0]-1)
        model.head = nn.Conv1d(pilot.WIDTH, len(words), 1)
        model.load_state_dict(weights, strict=True)
        models[arm] = model.eval(), words
    people = {i: prior["identity_pairs"][i] for i in IDENTITIES}
    reach = ReachIndex(RUST, np.asarray(list(map(len, reader.words))), tuple(x["bpe_length"] for x in people.values()), pilot.SIZE)
    return models, people, reach.endpoint(reader.words, decode), {"prior": sha(OLD/"protocol.json"),
        "raw": sha(RAW), "bpe512": sha(bpe_path), "vocab": sha(VOCAB), "reach": sha(RUST)}


def compact(head, hidden, masks):
    sizes = [int(mask.sum()) for mask in masks]
    rows, positions = torch.nonzero(masks, as_tuple=True)
    selected = hidden.transpose(1, 2)[rows, positions]
    if selected.numel():
        scores = head(selected.T.unsqueeze(0))[0].T.contiguous()
    else:
        scores = hidden.new_empty((0, head.out_channels))
    return scores.split(sizes), {"input_index_bytes": (rows.numel()+positions.numel())*rows.element_size(),
        "gathered_hidden_bytes": selected.numel()*selected.element_size(), "scores_bytes": scores.numel()*scores.element_size()}


def tests(model):
    head = model.head
    hidden = torch.ones((2, pilot.WIDTH, 4), dtype=torch.float32)
    active = torch.tensor([[False, True, False, False], [False, False, False, False]])
    for error in (float("nan"), float("inf"), -float("inf")):
        hidden.fill_(1.)
        hidden[:, :, 2:]=error
        dense = head(hidden).transpose(1, 2)
        rows, _ = compact(head, hidden, active)
        assert _all_finite_scores(dense[active], None) and all(_all_finite_scores(x, None) for x in rows)
        hidden[0, :, 1] = error
        dense = head(hidden).transpose(1, 2)
        rows, _ = compact(head, hidden, active)
        assert not _all_finite_scores(dense[active], None) and not _all_finite_scores(rows[0], None)
    none, stats = compact(head, hidden, torch.zeros_like(active))
    assert not any(len(x) for x in none) and not stats["gathered_hidden_bytes"]
    return {"nonfinite_cases": 3, "unselected_and_padding_ignored": True, "empty_refresh": True}


def init(items, lengths, classes):
    rng = [torch.Generator().manual_seed(item["flow_seed"]) for item in items]
    state = torch.zeros((len(lengths),max(lengths)), dtype=torch.long)
    for i, (n, g) in enumerate(zip(lengths, rng, strict=True)):
        state[i,:n] = torch.randint(classes,(n,),generator=g)
    return state, rng


def mask_steps(state, rng, lengths, step, bad):
    masks = torch.zeros_like(state, dtype=torch.bool)
    for i, (g, n) in enumerate(zip(rng,lengths,strict=True)):
        if i not in bad:
            masks[i,:n] = torch.rand(n,generator=g) < 1/(pilot.STEPS-step)
    return masks


def advance(state, masks, rngs, scores, bad):
    for i, rows in enumerate(scores):
        if i in bad:
            continue
        if not _all_finite_scores(rows,None):
            bad[i] = "nonfinite_logits"
        elif len(rows):
            state[i,masks[i]] = torch.multinomial(rows.softmax(1),1,generator=rngs[i]).ravel()


def finish(x, full, items, lengths, words, endpoint, bad):
    results = []
    for i,(item,n) in enumerate(zip(items,lengths,strict=True)):
        free = x[i,:n].numpy().copy()
        if i in bad:
            results.append(({"failure":bad[i], "free_bytes":None},free,free,np.empty((0,),dtype=np.uint8)))
        elif endpoint is not None:
            results.append(endpoint(full[i,:n].numpy(),free,item,None))
        else:
            results.append(({"failure":None,"free_bytes":n},free,free,decode(words,free)))
    return results


def equality(a, b):
    return [a[0] == b[0], *(bool(np.array_equal(x,y)) for x,y in zip(a[1:],b[1:],strict=True))]


@torch.inference_mode()
def compare(arm, model, words, items, endpoint, reader, trace, tag):
    classes = len(words)
    lengths = [pilot.SIZE if arm=="raw" else item["bpe_length"] for item in items]
    xd, gd = init(items,lengths,classes)
    xs, gs = init(items,lengths,classes)
    active = torch.arange(xd.shape[1])[None,:] < torch.as_tensor(lengths)[:,None]
    trace[f"{tag}_dense_0"] = xd.numpy().copy()
    trace[f"{tag}_sparse_0"] = xs.numpy().copy()
    bad_d, bad_s, rows = {},{},[]
    last = pilot.STEPS-1
    for step in range(pilot.STEPS):
        t = torch.full((len(items),),step/pilot.STEPS)
        tick = perf_counter()
        hd = model.hidden(xd,t,active)
        trunk_s = perf_counter()-tick
        tick = perf_counter()
        dense = model.head(hd).transpose(1,2)
        dense_s = perf_counter()-tick
        dm = mask_steps(xd,gd,lengths,step,bad_d)
        sm = mask_steps(xs,gs,lengths,step,bad_s)
        hs = model.hidden(xs,t,active)
        same_state = torch.equal(xd,xs) and torch.equal(dm,sm)
        if same_state:
            assert torch.equal(hd,hs)
        tick = perf_counter()
        if step == last:
            sparse_end = model.head(hs).transpose(1,2)
            actual = [sparse_end[i,m] for i,m in enumerate(sm)]
            copies = {"input_index_bytes":0,"gathered_hidden_bytes":0,"scores_bytes":sparse_end.numel()*sparse_end.element_size()}
        else:
            actual,copies = compact(model.head,hs,sm)
        sparse_s = perf_counter()-tick
        baseline = [dense[i,m] for i,m in enumerate(dm)]
        reference = baseline if same_state else [a[m] for a,m in zip(model.head(hs).transpose(1,2),sm,strict=True)]
        mismatches = sum(int(torch.count_nonzero(a!=b)) for a,b in zip(actual,reference,strict=True))
        peak_diff = max((float((a-b).abs().max()) for a,b in zip(actual,reference,strict=True) if a.numel()), default=0.)
        probabilities = sum(int(torch.count_nonzero(a.softmax(1)!=b.softmax(1))) for a,b in zip(actual,reference,strict=True))
        recut_lengths = None
        if arm=="raw":
            recut,_ = reader.parse(xd.numpy())
            recut_lengths = [len(row[0]) for row in recut]
        trace[f"{tag}_mask_{step}"] = sm.numpy().copy()
        trace[f"{tag}_dense_mask_{step}"] = dm.numpy().copy()
        advance(xd,dm,gd,baseline,bad_d)
        advance(xs,sm,gs,actual,bad_s)
        rng_d, rng_s = [[digest(g.get_state()) for g in group] for group in (gd,gs)]
        input_paid = xd.numel()
        sparse_paid = input_paid if step==last else int(sm.sum())
        conv = TRUNK_FORWARD*input_paid + 48*classes*sparse_paid
        shape_only = None if recut_lengths is None else TRUNK_FORWARD*len(items)*max(recut_lengths)+48*classes*sparse_paid
        rows.append({"step":step,"dense_refreshed":dm.sum(1).tolist(),"sparse_refreshed":sm.sum(1).tolist(),
            "input_paid":input_paid,"head_dense_paid":input_paid,"head_sparse_paid":sparse_paid,
            "forward_dense_conv":TRUNK_FORWARD*input_paid+48*classes*input_paid,"forward_sparse_conv":conv,
            "raw_with_recut_lengths":recut_lengths,"hypothetical_recut_input_sparse_byte_conv":shape_only,
            "nonidentical_score_values":mismatches,"max_abs_score_difference":peak_diff,"nonidentical_softmax_values":probabilities,
            "ref_score_hashes":[digest(t) for t in reference],"sparse_score_hashes":[digest(t) for t in actual],
            "state_before_equal":same_state,"state_after_equal":torch.equal(xd,xs),"rng_state_equal":rng_d==rng_s,
            "rng_dense":rng_d,"rng_sparse":rng_s,"copies":copies,"trunk_seconds":trunk_s,
            "dense_head_seconds":dense_s,"compact_and_head_seconds":sparse_s})
        trace[f"{tag}_dense_{step+1}"] = xd.numpy().copy()
        trace[f"{tag}_sparse_{step+1}"] = xs.numpy().copy()
    a = finish(xd,dense,items,lengths,words,endpoint,bad_d)
    b = finish(xs,sparse_end,items,lengths,words,endpoint,bad_s)
    prod = generate(model,words,None,items,endpoint=endpoint,device="cpu")
    assert all(all(equality(x,y)) for x,y in zip(a,prod,strict=True))
    for i,(v,w) in enumerate(zip(a,b,strict=True)):
        assert v[0]["failure"] is not None or v[-1].nbytes == pilot.SIZE
        assert w[0]["failure"] is not None or w[-1].nbytes == pilot.SIZE
        for label,item in (("dense",v),("sparse",w)):
            if item[0]["failure"] is None and arm=="bpe512":
                values = np.frombuffer(b"".join(words[int(i)] for i in item[1]),dtype=np.uint8)
                reader.parse(values[None])
            trace[f"{tag}_{label}_rgb_{i}"] = item[-1]
    return {"identities":[item["identity"] for item in items],"lengths":lengths,"classes":classes,"steps":rows,
            "original_generate_equal":True,"endpoints":[equality(v,w) for v,w in zip(a,b,strict=True)],
            "statuses":[[x[0] for x in r] for r in (a,b)]}


def summary(result, batch):
    both = {}
    for arm, groups in result.items():
        selected = [r for r in groups if len(r["lengths"])==batch]
        steps = [s for group in selected for s in group["steps"]]
        both[arm] = {"calls":len(selected),"valid_slots":sum(sum(g["lengths"]) for g in selected)*pilot.STEPS,
            "refreshed":sum(sum(s["sparse_refreshed"]) for s in steps),
            **{k:sum(s[k] for s in steps) for k in ("head_dense_paid","head_sparse_paid","forward_dense_conv","forward_sparse_conv","nonidentical_score_values")},
            "steps_equal":sum(s["state_after_equal"] for s in steps),"steps":len(steps),
            "rng_equal_steps":sum(s["rng_state_equal"] for s in steps),
            "all_endpoints_equal":all(all(check) for r in selected for check in r["endpoints"]),
            "maximum_score_difference":max(s["max_abs_score_difference"] for s in steps),
            "head_index_bytes":sum(s["copies"]["input_index_bytes"] for s in steps),
            "head_gather_bytes":sum(s["copies"]["gathered_hidden_bytes"] for s in steps)}
        if arm == "raw":
            both[arm]["hypothetical_recut_input_sparse_byte_conv"] = sum(s["hypothetical_recut_input_sparse_byte_conv"] for s in steps)
    raw_cost = both["raw"]["forward_sparse_conv"]
    return both | {"token_BPE_relative_saving":1-both["bpe512"]["forward_sparse_conv"]/raw_cost,
                   "input_only_BPE_optimistic_relative_saving":1-both["raw"]["hypothetical_recut_input_sparse_byte_conv"]/raw_cost}


def run(out):
    reader = Reader()
    models,people,endpoint,hashes = assets(reader)
    frozen = out/"frozen-plan.md"
    frozen.write_bytes(PLAN.read_bytes())
    save(out/"protocol.json",{"assets":hashes,"identities":people,"groups":GROUPS,"steps":pilot.STEPS,
        "dtype":"CPU FP32","mkldnn":torch.backends.mkldnn.enabled,"torch":torch.__version__,"source":sha(Path(__file__)),
        "frozen_plan":sha(frozen),"formal_or_sealed_read":False})
    checks = {arm:tests(model) for arm,(model,_) in models.items()}
    results, trace = {}, {}
    for arm,(model,words) in models.items():
        results[arm] = [compare(arm,model,words,[people[i] for i in ids],endpoint if arm=="bpe512" else None,
                               reader,trace,f"{arm}_{j}") for j,ids in enumerate(GROUPS)]
    board = {str(batch):summary(results,batch) for batch in (1,2)}
    np.savez_compressed(out/"states.npz",**trace)
    save(out/"report.json",{"checks":checks,"groups":results,"board":board,"training_updates":0,
        "BPE_cost_gate":all(max(board[b]["token_BPE_relative_saving"],board[b]["input_only_BPE_optimistic_relative_saving"])>=.05
                        for b in board),"formal_or_sealed_read":False})
    print("sparse refresh",{b:{arm:x[arm]["nonidentical_score_values"] for arm in models} for b,x in board.items()},flush=True)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",required=True,type=Path)
    args = cli.parse_args()
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    args.out.mkdir(parents=True,exist_ok=False)
    run(args.out)
