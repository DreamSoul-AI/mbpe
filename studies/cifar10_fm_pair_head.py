"""Train independent and first-word-conditional BPE flow heads at matched cost."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import psutil
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.flop_counter import FlopCounterMode

from cifar10_bpe_discrete_fm import BATCH, EMBED, WIDTH, Endpoint
from cifar10_fm_cost_ledger import FROZEN, cost, read, sha
from cifar10_fm_endpoint24 import save_json, save_object
from cifar10_fm_neighbor_train import PAD, ROOT, SEED, V, VOCAB, digest, input_batches, prepare_streams
from cifar10_fm_refresh_oracle import masks_from_noise


PRIOR = ROOT / "2026-12-04-cifar-neighbor-train/final-bound/manifest.json"
ARMS = ("independent", "conditional")
K = 8


def second_context(first_source, active):
    prefix = torch.full_like(first_source, PAD)
    paired = active[:, 1::2] & active[:, :first_source.shape[1] - 1:2]
    prefix[:, 1::2] = torch.where(paired, first_source[:, :first_source.shape[1] - 1:2], PAD)
    return prefix


class PairEndpoint(Endpoint):
    def __init__(self):
        super().__init__(V)
        self.pair_projection = nn.Conv1d(EMBED, WIDTH, 1, bias=False)
        nn.init.zeros_(self.pair_projection.weight)

    def train_logits(self, hidden, prefix):
        residual = self.pair_projection(self.embedding(prefix).transpose(1, 2))
        return self.head(hidden + residual)

    def second_logits(self, hidden, first_ids):
        additions = F.linear(self.embedding(first_ids), self.pair_projection.weight[:, :, 0])
        return F.linear(hidden[:, None, :] + additions, self.head.weight[:, :, 0], self.head.bias)

    def joint_labels_logits(self, x, time, active, y, conditional):
        hidden = self.hidden(x, time, active)
        return self.train_logits(hidden, second_context(y if conditional else x, active))

    def search(self, x, hidden, start, conditional, k):
        first_hidden = hidden[0, :, start].T
        next_hidden = hidden[0, :, start + 1].T
        first_log = F.linear(first_hidden, self.head.weight[:, :, 0], self.head.bias).log_softmax(-1)
        order = descending(first_log, k + 1)
        first_ids = order[:, :k]
        inference_keys = first_ids if conditional else x[0, start, None].expand_as(first_ids)
        second_log = self.second_logits(next_hidden, inference_keys).log_softmax(-1)
        ids, values = candidate_product(first_ids, first_log.gather(1, first_ids), second_log, k)
        return first_ids, ids, values, first_log.gather(1, order[:, k:]).squeeze(1)


def descending(scores, k):
    return scores.argsort(dim=-1, descending=True, stable=True)[..., :k]


def candidate_product(first_ids, first_log, second_log, k):
    inner = descending(second_log, k)
    joint = (second_log.gather(-1, inner) + first_log[:, :, None]).flatten(1)
    ids = (first_ids[:, :, None] * second_log.shape[-1] + inner).flatten(1)
    by_id = ids.argsort(dim=-1, stable=True)
    sorted_scores = joint.gather(-1, by_id)
    by_score = descending(sorted_scores, ids.shape[1])
    indices = by_id.gather(-1, by_score)
    return ids.gather(-1, indices), joint.gather(-1, indices)


def self_test():
    # Exhaust over all second IDs, including tied scores, for the allowed first branches.
    first = torch.tensor([[2, 0]])
    first_log = torch.tensor([[-.7, -.9]])
    lp = torch.tensor([[[.0, .0, -1., -2.], [.1, .3, .7, -.1]]]).log_softmax(-1)
    actual, _ = candidate_product(first, first_log, lp, 2)
    expected = sorted(((float((first_log[0, i] + lp[0, i, j])), int(first[0, i]) * 4 + j)
                       for i in range(2) for j in range(4)), key=lambda item: (-item[0], item[1]))
    assert actual[0, :2].tolist() == [i for _, i in expected[:2]]
    torch.testing.assert_close(lp.exp().sum(-1), torch.ones((1, 2)))
    x = torch.tensor([[1, 2, 3, 4, 5], [6, 7, 8, -100, -100]])
    assert second_context(x, x >= 0).tolist() == [[PAD, 1, PAD, 3, PAD], [PAD, 6, PAD, PAD, PAD]]


def freeze(out):
    source = read(PRIOR)
    assert sha(VOCAB) == source["vocab_sha256"] and sha(FROZEN) == source["roles_sha256"]
    assert not source["formal_reference_loaded"]
    plan = source["train"]
    for row in plan:
        width = row["width"]
        _, standard = cost("bpe", width)
        row["flop"] = {name: sum(part.values()) for name, part in standard.items()}
        row["flop"]["pair_projection"] = 6 * BATCH * width * EMBED * WIDTH
    work = sum(sum(r["flop"].values()) for r in plan)
    assert len(plan) == 60 and abs(work - 2**36) / 2**36 < .01
    save_json(out / "manifest.json", {"prior_path": str(PRIOR), "prior_sha256": sha(PRIOR),
              "source_sha256": sha(Path(__file__)), "checkpoint": source["checkpoint"],
              "roles_sha256": source["roles_sha256"], "vocab_sha256": source["vocab_sha256"],
              "fit": source["fit"], "dev": source["dev"], "train": plan, "dev_panel": source["dev_panel"],
              "arms": ARMS, "beam": [K, K, K], "conv_flop_each": work, "budget": 2**36,
              "gates": {"support": .005, "joint_top8": .001, "nll_ci_high": .01}, "seed": SEED,
              "bootstrap": source["bootstrap"], "formal_reference_loaded": False})
    print("frozen", len(plan), work, sha(out / "manifest.json"), flush=True)


def init_model(manifest, device):
    model = PairEndpoint()
    path = Path(manifest["checkpoint"]["path"])
    assert sha(path) == manifest["checkpoint"]["sha256"]
    saved = torch.load(path, map_location="cpu", weights_only=True)
    bind = saved["binding"]
    assert saved["power"] == 38 and bind["arm"] == "bpe80"
    assert bind["training_seed"] == SEED and bind["fit_sha256"] == manifest["fit"]
    assert bind["vocabulary_sha256"] == manifest["vocab_sha256"] and bind["frozen_protocol_sha256"] == manifest["roles_sha256"]
    outcome = model.load_state_dict(saved["state"]["model"], strict=False)
    assert outcome.missing_keys == ["pair_projection.weight"] and not outcome.unexpected_keys
    return model.to(device)


@torch.inference_mode()
def probe(model, x, times, active, y, out, arm):
    h = model.hidden(x, times, active)
    first = torch.arange(0, int(active[0].sum()) - 1, 2, device=x.device)[:8]
    p = second_context(y, active)
    target_logits = model.train_logits(h, p)
    flip = (y + 17) % V
    changed = model.train_logits(h, second_context(flip, active))
    torch.testing.assert_close(target_logits[:, :, ::2], changed[:, :, ::2], atol=0., rtol=0.)
    assert (target_logits[:, :, 1::2] != changed[:, :, 1::2]).any()
    gold = model.second_logits(h[0, :, first + 1].T, y[0, first, None])[:, 0]
    torch.testing.assert_close(gold, target_logits[0, :, first + 1].T, rtol=2e-5, atol=2e-5)
    probability = gold.log_softmax(-1).exp().sum(-1)
    torch.testing.assert_close(probability, torch.ones_like(probability), atol=1e-6, rtol=1e-6)
    raw = model.search(x, h, first, arm, K)
    threat = y.clone()
    threat[:, :2] = (threat[:, :2] + 21) % V
    _ = model.train_logits(h, second_context(threat, active))
    repeated = model.search(x, h, first, arm, K)
    for a, b in zip(raw, repeated, strict=True):
        torch.testing.assert_close(a, b, atol=0., rtol=0.)
    file = out / f"probe-{ARMS[arm]}.npz"
    save_object(file, {"arm": ARMS[arm]}, x=x.cpu().numpy(), time=times.cpu().numpy(),
                active=active.cpu().numpy(), target=y.cpu().numpy(), starts=first.cpu().numpy(),
                training_prefix=second_context(y if arm else x, active).cpu().numpy(),
                anchors=raw[0].cpu().numpy(), paths=raw[1].cpu().numpy())
    return sha(file)


def train(model, plan, fit, arm, out, device):
    optim = torch.optim.AdamW(model.parameters(), lr=.001)
    rows = []
    begin = perf_counter()
    for index, data in enumerate(input_batches(fit, plan)):
        x, time, active, y = [part.to(device) for part in data]
        optim.zero_grad(set_to_none=True)
        if index == 0:
            with FlopCounterMode(display=False) as counted:
                z = model.joint_labels_logits(x, time, active, y, arm)
                loss = F.cross_entropy(z, y)
                loss.backward()
            assert counted.get_total_flops() == sum(plan[0]["flop"].values())
            assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
            assert model.pair_projection.weight.grad.abs().sum() > 0
            assert model.embedding.weight.grad[PAD].abs().sum() == 0
        else:
            loss = F.cross_entropy(model.joint_labels_logits(x, time, active, y, arm), y)
            loss.backward()
        optim.step()
        if index == 0:
            probe_sha = probe(model, x, time, active, y, out, arm)
        rows.append({"ids_sha256": [digest(a.numpy()) for a in data],
                     "loss": float(loss.detach()), "active": int(data[2].sum()), "width": x.shape[1],
                     "conv_flop": sum(plan[index]["flop"].values())})
    assert np.isfinite([row["loss"] for row in rows]).all()
    path = out / f"{ARMS[arm]}.pt"
    torch.save({k: v.cpu() for k, v in model.state_dict().items()}, path)
    return {"checkpoint_sha256": sha(path), "probe_sha256": probe_sha, "ledger": rows,
            "profile_flop": counted.get_total_flops(), "elapsed_seconds": perf_counter() - begin,
            "parameters": sum(a.numel() for a in model.parameters())}


@torch.inference_mode()
def evaluate(models, dev, manifest, device, out):
    scores = out / "scores"
    scores.mkdir()
    records = []
    for item in manifest["dev_panel"]:
        image, time, draw = [item[k] for k in ("image", "time", "draw")]
        target = dev[image]
        seen, attempted, collision, changed = masks_from_noise(target, item["seed"], time, V)
        assert all(digest(a) == item[k + "_sha256"] for k, a in
                   (("seen", seen), ("attempted", attempted), ("changed", changed)))
        starts = np.asarray([p for p, w in item["windows"] if w == 2], dtype=np.int64)
        assert (starts % 2 == 0).all() and changed[starts].all() and changed[starts + 1].all()
        start = torch.from_numpy(starts).to(device)
        x = torch.as_tensor(seen, device=device)[None]
        y = torch.as_tensor(target, device=device)[None]
        tick = torch.tensor([time], device=device)
        active = torch.ones_like(x, dtype=torch.bool)
        nll, anchors, beam, beam_log, omitted, oracle_rank = [], [], [], [], [], []
        for arm, model in enumerate(models):
            hidden = model.hidden(x, tick, active)
            z = model.train_logits(hidden, second_context(y if arm else x, active))
            nll.append(F.cross_entropy(z, y, reduction="none")[0].cpu().numpy())
            a, ids, values, upper = model.search(x, hidden, start, arm, K)
            anchors.append(a.cpu().numpy())
            beam.append(ids.cpu().numpy())
            beam_log.append(values.cpu().numpy())
            omitted.append(upper.cpu().numpy())
            oracle = model.second_logits(hidden[0, :, start + 1].T, (y if arm else x)[0, start, None])[:, 0]
            gold = y[0, start + 1]
            true_val = oracle.gather(1, gold[:, None])
            tied_lower = (oracle == true_val) & (torch.arange(V, device=device)[None, :] < gold[:, None])
            oracle_rank.append((1 + ((oracle > true_val) | tied_lower).sum(dim=1)).cpu().numpy())
        file = scores / f"{image:02d}-{time}-{draw}.npz"
        data = {key: np.stack(array) for key, array in
                (("nll", nll), ("anchors", anchors), ("beam", beam), ("beam_log", beam_log),
                 ("omitted_first_log_upper", omitted), ("oracle_rank", oracle_rank))}
        info = {"image": image, "time": time, "draw": draw, "width": len(y[0]), "windows": len(starts), "seed": item["seed"]}
        save_object(file, info, **data, starts=starts, target=target, observed=seen, changed=changed,
                    attempted=attempted, collision=collision)
        records.append({**info, "path": str(file), "sha256": sha(file)})
    return records


def summarize(records, manifest):
    metrics = {}
    for time in sorted({r["time"] for r in records}):
        # All entries are image x arm. Noise repeats only increase within-image precision.
        names = ("windows", "first_hit", "support", "joint_top8", "joint_top1", "oracle_top8", "certified",
                 "tokens", "nll", "joint_nll_sum", "changed_second_nll", "unchanged_first_count",
                 "unchanged_first_second_nll")
        totals = {name: np.zeros((20, 2)) for name in names}
        for row in records:
            if row["time"] != time:
                continue
            i = row["image"]
            with np.load(row["path"], allow_pickle=False) as a:
                y, x, st, beam, nll = [a[k] for k in ("target", "observed", "starts", "beam", "nll")]
                pair = y[st] * V + y[st + 1]
                hit = beam == pair[None, :, None]
                first_hit = (a["anchors"] == y[st, None]).any(axis=-1)
                oracle = a["oracle_rank"] <= K
                assert np.array_equal(first_hit & oracle, hit.any(axis=2))
                totals["first_hit"][i] += first_hit.sum(axis=1)
                totals["oracle_top8"][i] += oracle.sum(axis=1)
                totals["certified"][i] += (a["beam_log"][:, :, K - 1] > a["omitted_first_log_upper"]).sum(axis=1)
            totals["windows"][i] += len(st)
            totals["support"][i] += hit.any(axis=2).sum(axis=1)
            totals["joint_top8"][i] += hit[:, :, :K].any(axis=2).sum(axis=1)
            totals["joint_top1"][i] += hit[:, :, 0].sum(axis=1)
            totals["tokens"][i] += len(y)
            totals["nll"][i] += nll.sum(axis=1, dtype=np.float64)
            totals["joint_nll_sum"][i] += nll[:, st].sum(axis=1, dtype=np.float64) + nll[:, st + 1].sum(axis=1, dtype=np.float64)
            totals["changed_second_nll"][i] += nll[:, st + 1].sum(axis=1, dtype=np.float64)
            valid = np.arange(0, len(y) - 1, 2)
            same = valid[x[valid] == y[valid]]
            totals["unchanged_first_count"][i] += len(same)
            totals["unchanged_first_second_nll"][i] += nll[:, same + 1].sum(axis=1, dtype=np.float64)
        result = {"totals_by_image": {key: value.tolist() for key, value in totals.items()}}
        for numerator, denom in (("first_hit", "windows"), ("support", "windows"), ("joint_top8", "windows"),
                                 ("joint_top1", "windows"), ("oracle_top8", "windows"), ("certified", "windows"),
                                 ("nll", "tokens"), ("joint_nll_sum", "windows"), ("changed_second_nll", "windows"),
                                 ("unchanged_first_second_nll", "unchanged_first_count")):
            index = totals[denom][:, 0] > 0
            rates = totals[numerator][index] / totals[denom][index]
            delta = rates[:, 1] - rates[:, 0]
            cfg = manifest["bootstrap"]
            draws = np.random.default_rng(cfg["seed"]).integers(0, len(delta), (cfg["repeats"], len(delta)))
            result[numerator] = {"values": rates.mean(axis=0).tolist(), "delta": float(delta.mean()),
                "ci95": np.quantile(delta[draws].mean(axis=1), [.025, .975]).tolist(),
                "numerator": totals[numerator].sum(axis=0).tolist(), "denominator": int(totals[denom][:, 0].sum())}
        total, first, support, top = (totals[key].sum(axis=0) for key in ("windows", "first_hit", "support", "joint_top8"))
        result["failure_reasons"] = {"first_omitted": (total - first).tolist(), "second_omitted": (first - support).tolist(),
                                     "joint_rank_above_8": (support - top).tolist(), "joint_top8": top.tolist()}
        metrics[str(time)] = result
    return metrics


def complete_report(report, records, manifest):
    metrics = summarize(records, manifest)
    p, g = metrics["0.75"], manifest["gates"]
    gates = {name: p[name]["delta"] >= g[name] and p[name]["ci95"][0] > 0 for name in ("support", "joint_top8")}
    gates["nll"] = p["nll"]["ci95"][1] <= g["nll_ci_high"]
    windows = sum(r["windows"] for r in records)
    branch_row_flops = 2 * (EMBED * WIDTH + WIDTH * V)
    report.update({"metrics": metrics, "records": records, "gates": gates, "nominate": all(gates.values()),
          "inference": {"windows": windows, "first_head_rows_each": windows, "second_full_rows_each": K * windows,
            "second_dense_flop_each": K * windows * branch_row_flops,
            "independent_caching_minimum_second_rows": windows, "candidate_paths_each": K * K * windows,
            "oracle_rows_excluded_from_search_cost": windows}})
    print("main", {k: p[k] for k in ("first_hit", "support", "joint_top8", "joint_top1", "nll")}, gates, flush=True)


def run(out, frozen, phase, device):
    manifest = read(frozen / "manifest.json")
    assert sha(Path(__file__)) == manifest["source_sha256"] and sha(PRIOR) == manifest["prior_sha256"]
    assert not manifest["formal_reference_loaded"]
    assert sha(FROZEN) == manifest["roles_sha256"] and sha(VOCAB) == manifest["vocab_sha256"]
    roles, fit, dev = prepare_streams()
    assert roles["fit"] == manifest["fit"] and roles["seen_diagnostic"] == manifest["dev"]
    if device.type == "cuda":
        torch.cuda.init()
        torch.cuda.reset_peak_memory_stats(device)
    plan = manifest["train"] if phase == "full" else manifest["train"][:4]
    models = [init_model(manifest, device) for _ in ARMS]
    for p, q in zip(models[0].parameters(), models[1].parameters(), strict=True):
        torch.testing.assert_close(p, q, atol=0, rtol=0)
    training = [train(model, plan, fit, arm, out, device) for arm, model in enumerate(models)]
    for a, b in zip(*(r["ledger"] for r in training), strict=True):
        assert {k: value for k, value in a.items() if k != "loss"} == {k: value for k, value in b.items() if k != "loss"}
    actual = sum(item["conv_flop"] for item in training[0]["ledger"])
    report = {"phase": phase, "device": str(device), "manifest_sha256": sha(frozen / "manifest.json"),
              "training": training, "conv_flop_each": actual, "updates_per_arm": len(plan),
              "allocated_cuda_training_peak": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None}
    if phase == "full":
        assert actual == manifest["conv_flop_each"]
        save_json(out / "training-receipt.json", report)
        records = evaluate(models, dev, manifest, device, out)
        complete_report(report, records, manifest)
    save_json(out / "report.json", report)
    print(phase, str(device), actual, sha(out / "report.json"), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("freeze", "smoke", "full"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--frozen", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda:0"), default="cpu")
    args = parser.parse_args()
    process = psutil.Process()
    process.nice(psutil.IDLE_PRIORITY_CLASS)
    process.cpu_affinity([26])
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    self_test()
    if args.phase == "freeze":
        freeze(args.out)
    else:
        assert args.phase == "full" or args.device == "cpu"
        run(args.out, args.frozen, args.phase, torch.device(args.device))
