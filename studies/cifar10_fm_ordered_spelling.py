"""Fit ordered and bag-invariant spelling heads on frozen BPE-80 hidden states."""

from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter

import numpy as np
import psutil
import torch
from torch import nn
from torch.nn import functional as F

import cifar10_fm_spelling_transfer as prior


ROOT = Path("tmp/2026-12-10-cifar-bpe-ordered-head")
PHASES, SEEDS = prior.inputs.PHASES, tuple(prior.inputs.CHECKPOINTS)
RANK, BLOCK, EPOCHS = 8, 256, 4
ARMS = ("ordered", "bag")
METRICS = ("dense", "frequency", "ordered", "bag")
SUBSETS = ("multi", "low", "high", "absent_in_fit", "collision")
read, save, sha = prior.read, prior.save, prior.sha


class Readout(nn.Module):
    def __init__(self, maximum):
        super().__init__()
        self.project = nn.Linear(24, RANK)
        self.letters = nn.Parameter(torch.randn(256, RANK) * .05)
        self.positions = nn.Parameter(torch.ones(maximum, RANK))

    def words(self, spelling):
        return (self.letters[spelling] * self.positions[:spelling.shape[1]]).mean(1)

    def forward(self, hidden, spelling, frequency):
        return self.project(hidden) @ self.words(spelling).T + frequency


def grammar(words, code):
    groups = prior.partition(code)
    for n, group in groups.items():
        raw = torch.tensor([list(words[i]) for i in group["id"].tolist()])
        assert raw.shape == (len(group["id"]), n)
        group["ordered"] = raw
        group["bag"] = raw.sort(dim=1).values
    return groups


def load_head(seed, maximum):
    torch.manual_seed(seed + 291210500)
    return Readout(maximum)


def fit_frequency(rows, count):
    ids = range(80) if count == 80 else range(0, 80, 2)
    frequency = np.bincount(np.concatenate([rows[i] for i in ids]), minlength=1280)
    return torch.from_numpy(frequency), list(ids)


@torch.no_grad()
def capture(model, rows, groups, widths):
    records = {n: [] for n in groups}
    shapes = []
    for phase in range(len(PHASES)):
        for b, x, t, y, active in prior.inputs.panels.noisy_pairs(rows, 0, phase):
            hidden = model.hidden(x, t, active).transpose(1, 2)
            assert hidden.shape == (*y.shape, 24)
            shapes.append({"t": PHASES[phase], "b": b, "hidden": list(hidden.shape), "active": int(active.sum())})
            for n, group in groups.items():
                select = active & (widths[y.masked_fill(~active, 0)] == n)
                if select.any():
                    images = torch.arange(2*b, 2*b+2)[:, None].expand_as(y)
                    records[n].append((hidden[select], torch.searchsorted(group["id"], y[select]), images[select]))
    return {n: tuple(torch.cat(key).clone() for key in zip(*rows, strict=True))
            for n, rows in records.items() if rows}, shapes


@torch.no_grad()
def fit_loss(model, data, spelling, frequency):
    sums, total = 0., 0
    for h, y, n in data:
        logits = model(h, spelling[n], frequency[n])
        sums += F.cross_entropy(logits, y, reduction="sum").item()
        total += len(y)
    return sums / total


def fit_head(seed, count, mode, cache, groups, words, out):
    model = load_head(seed, max(groups))
    opt = torch.optim.AdamW(model.parameters(), lr=.01)
    freq, images = fit_frequency(words, count)
    freq_by_width = {n: (freq[g["id"]].float() + .5).log() for n, g in groups.items()}
    spelling = {n: group[mode] for n, group in groups.items()}
    data = []
    for n, (h, y, image) in cache.items():
        take = torch.isin(image, torch.as_tensor(images))
        if take.any():
            data.append((h[take], y[take], n))
    start = fit_loss(model, data, spelling, freq_by_width)
    rng = torch.Generator().manual_seed(seed + 291210501)
    decomp = {"project_matmul_train": 0, "conditional_matmul_train": 0, "assembly_elements_forward": 0,
              "bias_and_normalization_cells": 0, "updates": 0, "active_targets": 0}
    ends = []
    for _ in range(EPOCHS):
        for h, y, n in data:
            for ix in torch.randperm(len(y), generator=rng).split(BLOCK):
                z = model(h[ix], spelling[n], freq_by_width[n])
                b, k = z.shape
                assert (b, k) == (len(ix), len(spelling[n]))
                loss = F.cross_entropy(z, y[ix])
                assert torch.isfinite(loss)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                decomp["project_matmul_train"] += 4*b*24*RANK
                decomp["conditional_matmul_train"] += 6*b*k*RANK
                decomp["assembly_elements_forward"] += k*n*RANK
                decomp["bias_and_normalization_cells"] += b*k
                decomp["updates"] += 1
                decomp["active_targets"] += b
        ends.append(fit_loss(model, data, spelling, freq_by_width))
    path = out / f"{seed}-{count}-{mode}.pt"
    torch.save(model.state_dict(), path)
    return {"checkpoint_sha": sha(path), "count_frequency": freq.tolist(), "fit_loss_start": start,
            "fit_loss_end": ends, "learned_parameters": sum(p.numel() for p in model.parameters()),
            "actual_work": decomp}


def fit(out):
    started = perf_counter()
    meta, words, rows, _, code, collisions, digest = prior.read_inputs()
    groups = grammar(words, code)
    source = prior.ROOT / "run-r01" / "fit-lock.json"
    previous = read(source)
    assert previous["fit"] == meta["fit_identities"] and previous["dev"] == meta["dev_identities"]
    assert previous["dictionary_sha"] == digest and not previous["formal_data_read"]
    assert all(sha(Path(p)) == h for p, h in previous["sources"].items())
    out.mkdir(parents=True, exist_ok=False)
    states = out / "heads"
    states.mkdir()
    receipts, paid = {}, {}
    for seed in SEEDS:
        model, d = prior.model_at(seed, meta, digest)
        assert d == previous["checkpoint_sha"][str(seed)]
        cache, paid[seed] = capture(model, rows, groups, torch.as_tensor(code["width"]))
        receipts[seed] = {}
        for count in (80, 40):
            results = {arm: fit_head(seed, count, arm, cache, groups, rows, states) for arm in ARMS}
            assert results["ordered"]["learned_parameters"] == results["bag"]["learned_parameters"]
            assert results["ordered"]["actual_work"] == results["bag"]["actual_work"]
            receipts[seed][count] = results
            learned = all(v["fit_loss_start"] - v["fit_loss_end"][-1] >= .02 for v in results.values())
            print(seed, count, {k: (v["fit_loss_start"], v["fit_loss_end"][-1]) for k, v in results.items()}, flush=True)
            if seed == SEEDS[0] and count == 80 and not learned:
                save(out / "fit-stopped.json", {"fit": receipts, "learned": False, "formal_data_read": False})
                return
    save(out / "fit-lock.json", {"sources": {str(p): sha(p) for p in (source, Path(__file__), ROOT / "protocol.md")},
         "fit_roles": meta["fit_identities"], "dev_roles": meta["dev_identities"], "fits": receipts,
         "frozen_dense": previous["checkpoint_sha"], "cache_shapes": paid, "collision_groups": collisions,
         "rank": RANK, "formal_data_read": False, "seconds": perf_counter() - started})


def summarize(values, denominators):
    pick = np.random.default_rng(291210512).integers(20, size=(1999,20))
    table = {}
    for j, name in enumerate(SUBSETS):
        table[name] = {}
        for k, unit in enumerate(("per_token", "per_byte")):
            n, s = denominators[:, j, k], values[:, j]
            if n.sum() == 0:
                table[name][unit] = None
                continue
            point = s.sum(0) / n.sum()
            diff = s[:, 2:3] - s[:, [0, 1, 3]]
            d = n[pick].sum(1)
            draws = diff[pick][d > 0].sum(1) / d[d > 0, None]
            table[name][unit] = {"support": int(n.sum()), "scores": dict(zip(METRICS, point.tolist(), strict=True)),
                "ordered_minus": {key: {"point": float(point[2] - point[index]),
                    "ci95": np.quantile(draws[:, g], [.025, .975]).tolist()}
                    for g, (index, key) in enumerate(((0,"dense"), (1,"frequency"), (3,"bag")))}}
    return table


def accounting(groups):
    multi = sum(len(g["id"]) for g in groups.values())
    rank = RANK
    assert multi == 1024
    return {"learned_contents_dense": multi*25, "learned_full_dense": 1280*25,
            "replacement_madd_flop_per_position": 2*(24*rank+rank*multi),
            "dense_multi_madd_flop_per_position": 2*24*multi,
            "frozen_dense_still_paid_flop_per_position": 2*24*1280,
            "word_vector_cache_fp32_bytes": multi*rank*4,
            "assemble_word_vectors_forward_elements": rank*sum(n*len(g["id"]) for n,g in groups.items())}


@torch.inference_mode()
def evaluate(out):
    started = perf_counter()
    lock = read(out / "fit-lock.json")
    assert not lock["formal_data_read"] and all(sha(Path(p)) == h for p, h in lock["sources"].items())
    meta, words, fit_rows, dev, code, bags, dictionary = prior.read_inputs()
    assert lock["fit_roles"] == meta["fit_identities"] and lock["dev_roles"] == meta["dev_identities"]
    groups = grammar(words, code)
    assert bags == lock["collision_groups"]
    lengths = torch.from_numpy(code["width"])
    results, matrices, geometry = {}, {}, {}
    for seed in SEEDS:
        model, dense_sha = prior.model_at(seed, meta, dictionary)
        assert dense_sha == lock["frozen_dense"][str(seed)]
        heads, fitted = {}, {}
        for count in (80,40):
            fitted[count], _ = fit_frequency(fit_rows, count)
            for arm in ARMS:
                current = load_head(seed, max(groups))
                path = out / "heads" / f"{seed}-{count}-{arm}.pt"
                receipt = lock["fits"][str(seed)][str(count)][arm]
                assert fitted[count].tolist() == receipt["count_frequency"] and sha(path) == receipt["checkpoint_sha"]
                current.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
                heads[count,arm] = current.eval()
        results[seed] = {40: [],80: []}
        geometry[seed] = []
        for phase in range(len(PHASES)):
            values = {k: np.zeros((20,len(SUBSETS),len(METRICS))) for k in (40,80)}
            den = {k: np.zeros((20,len(SUBSETS),2), dtype=np.int64) for k in (40,80)}
            bag_stats = {k: {"targets":0, "correct":[0]*4, "nll":[0.]*4, "pred_order_changed":0,
                             "max_bag_odds":0., "max_ordered_odds":0.} for k in (40,80)}
            max_error = 0.
            full_positions = []
            for batch, x, t, y, active in prior.inputs.panels.noisy_pairs(dev, 1, phase):
                h_all = model.hidden(x,t,active)
                z_all = model.head(h_all).transpose(1,2)
                h_all = h_all.transpose(1,2)
                full_positions.append(int(x.numel()))
                if batch == 0:
                    take = h_all[0,:64]
                    dense = z_all[0,:64].double()
                    for count in (40,80):
                        for arm in ARMS:
                            merged = dense.clone()
                            for n, g in groups.items():
                                bias = (fitted[count][g["id"]].float()+.5).log()
                                alt = heads[count,arm](take,g[arm],bias).double()
                                merged[:,g["id"]], err = prior.preserve_mass(dense[:,g["id"]],alt)
                                max_error = max(max_error, err)
                            assert torch.equal(merged[:,:256], dense[:,:256])
                            torch.testing.assert_close(merged.logsumexp(1),dense.logsumexp(1),atol=1e-11,rtol=0.)
                for j in range(2):
                    yy = y[j,active[j]]
                    for n, g in groups.items():
                        good = lengths[yy] == n
                        if not good.any():
                            continue
                        truth = yy[good]
                        local = torch.searchsorted(g["id"], truth)
                        z = z_all[j,active[j]][good][:,g["id"]].double()
                        h = h_all[j,active[j]][good]
                        for count in (40,80):
                            freq = fitted[count]
                            bias = (freq[g["id"]].float()+.5).log()
                            scores = [z, bias.double()[None,:].expand(len(h),-1)]
                            for arm in ARMS:
                                score, err = prior.preserve_mass(z, heads[count,arm](h,g[arm],bias).double())
                                max_error = max(max_error, err)
                                scores.append(score)
                            loss = torch.stack([prior.content(v,local) for v in scores],dim=1).numpy()
                            subsets = (torch.ones_like(local,dtype=torch.bool), g["count"][local]<=32,
                                       g["count"][local]>32, freq[truth]==0, g["collision"][local])
                            for k, mask in enumerate(subsets):
                                num = int(mask.sum())
                                values[count][2*batch+j,k] += loss[mask.numpy()].sum(0)
                                den[count][2*batch+j,k] += [num,n*num]
                            for bag in bags:
                                if code["width"][bag[0]] != n:
                                    continue
                                members = torch.searchsorted(g["id"], torch.tensor(bag))
                                select = torch.isin(local,members)
                                if not select.any():
                                    continue
                                target = torch.searchsorted(members,local[select])
                                restricted = [v[select][:,members] for v in scores]
                                section = bag_stats[count]
                                section["targets"] += len(target)
                                for k, v in enumerate(restricted):
                                    section["correct"][k] += int((v.argmax(1)==target).sum())
                                    section["nll"][k] += prior.content(v,target).sum().item()
                                section["pred_order_changed"] += int((restricted[2].argmax(1)!=restricted[3].argmax(1)).sum())
                                odds = [v[:,0]-v[:,1] for v in restricted]
                                section["max_bag_odds"] = max(section["max_bag_odds"],float((odds[3]-odds[1]).abs().max()))
                                section["max_ordered_odds"] = max(section["max_ordered_odds"],float((odds[2]-odds[1]).abs().max()))
            for count in (40,80):
                row = summarize(values[count],den[count])
                assert bag_stats[count]["max_bag_odds"] < 2e-6
                results[seed][count].append({"score": row,"same_bag":bag_stats[count]})
                matrices[f"values_{seed}_{count}_{phase}"] = values[count]
                matrices[f"den_{seed}_{count}_{phase}"] = den[count]
            geometry[seed].append({"paid":sum(full_positions),"batches":full_positions,"max_log_mass_drift":max_error})
        print(seed,{n: results[seed][n][-1]["score"]["low"]["per_byte"]["ordered_minus"] for n in (40,80)},flush=True)
    target = [r[80][-1]["score"]["low"]["per_byte"]["ordered_minus"] for r in results.values()]
    gate = all(r["bag"]["point"] <= -.002 and r["bag"]["ci95"][1] < 0 and r["dense"]["ci95"][1] <= .01 for r in target)
    np.savez_compressed(out / "per-image.npz", **matrices)
    save(out / "report.json", {"lock_sha256":sha(out/"fit-lock.json"),"per_image_sha256":sha(out/"per-image.npz"),
         "score":results,"actual_dev_shapes":geometry,"accounting":accounting(groups),"gate":gate,
         "formal_data_read":False,"seconds":perf_counter()-started})
    print("Retention gate",gate,flush=True)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--phase", choices=("fit", "evaluate"), required=True)
    args = cli.parse_args()
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    torch.set_num_threads(1)
    assert psutil.virtual_memory().available >= 4*2**30
    {"fit":fit,"evaluate":evaluate}[args.phase](args.out)
