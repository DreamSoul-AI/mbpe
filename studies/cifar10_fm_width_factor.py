"""Cross frozen teacher and student BPE width and conditional word laws."""

from argparse import ArgumentParser
from datetime import datetime
from io import BytesIO
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np
import psutil
import torch
from PIL import Image
from scipy.special import logsumexp

import cifar10_fm_frequency_bands as bands
import cifar10_fm_width_distill_seed2 as replica

W, PAIR, FM = replica.W, replica.PAIR, replica.W.FM
PANEL = replica.panel
ROOT = Path("tmp/2026-12-11-cifar-width-factor")
PRIMARY = replica.ROOT / "run-r01"
SECOND = PANEL.ROOT / "run-r01"
ARMS = ("DD", "DS", "SD", "SS")
PROBE = (0, 7, 15)
DRAWS = 1999
WIDTH_SALT, MEMBER_SALT = 0x7FA36BD90C2E8023, 0x1EC6419AA987C44D
EFFECTS = {
    "length_at_D_content": (-1, 0, 1, 0),
    "length_at_S_content": (0, -1, 0, 1),
    "content_at_D_length": (-1, 1, 0, 0),
    "content_at_S_length": (0, 0, -1, 1),
    "interaction": (1, -1, -1, 1),
    "SS_minus_DD": (-1, 0, 0, 1),
}


def now():
    return datetime.now().astimezone().isoformat()


def groups_numpy(layout):
    return tuple(ids.numpy() for ids in layout.groups)


def normalized(x):
    x = np.asarray(x, dtype=np.float64)
    if np.isnan(x).any() or np.isposinf(x).any() or not np.isfinite(x).any(axis=1).all():
        raise ValueError("Invalid categorical row")
    return x - logsumexp(x, axis=1, keepdims=True)


def decompose(logits, groups):
    logp = normalized(logits)
    root = np.column_stack([logsumexp(logp[:, ids], axis=1) for ids in groups])
    return root, [logp[:, ids] - root[:, j, None] for j, ids in enumerate(groups)], logp


def inverse_cdf(logp, u):
    if len(logp) != len(u):
        raise ValueError("Random uniforms and rows differ")
    if not len(u):
        empty = np.empty(0)
        return empty.astype(np.int64), empty, empty
    if (u < 0).any() or (u >= 1).any() or not np.isfinite(u).all():
        raise ValueError("Invalid inverse CDF uniform")
    cdf = np.exp(logp - logp.max(axis=1, keepdims=True)).cumsum(axis=1)
    cdf /= cdf[:, -1:]
    index = (cdf <= u[:, None]).sum(axis=1)
    hi = cdf[np.arange(len(cdf)), index]
    lo = np.where(index > 0, cdf[np.arange(len(cdf)), np.maximum(index - 1, 0)], 0)
    if not ((lo <= u) & (u < hi) & (hi > lo)).all():
        raise ValueError("Zero or invalid CDF interval")
    return index, lo, hi


def length_draw(logp, lengths, u, target=3072):
    offsets = lengths - lengths[0]
    extra = int(target - len(logp) * lengths[0])
    dp = W.exact.suffix(logp, offsets, extra)
    left = extra
    choice = np.empty(len(u), dtype=np.int64)
    for i, uniform in enumerate(u):
        remaining = left - offsets
        weight = logp[i] + np.where(remaining >= 0, dp[i+1, remaining.clip(min=0)], -np.inf)
        index, _, _ = inverse_cdf(weight[None], u[i:i+1])
        choice[i] = index[0]
        left = int(remaining[index[0]])
    assert len(choice) == len(logp) and left == 0 and lengths[choice].sum() == target
    return choice, float(dp[0, extra]), dp.nbytes


def self_check():
    # Non-contiguous widths, multiple members at one width and two singleton groups.
    groups = (np.array([0, 2]), np.array([1]), np.array([3]))
    lens = np.array([1, 3, 8])
    logits = np.array([[0, -2, .5, -350], [-5, .2, 2, -350], [.1, 3, 0, -350]])
    dr, dc, dense = decompose(logits, groups)
    sr = normalized(dr + np.array([.2, -2, .5]))
    sc = [normalized(x[:, ::-1]) for x in dc]
    widths = lens[[0, 1, 0, 2]]
    paths = np.asarray(list(product(range(4), repeat=3)))
    comparisons = {}
    for arm in ARMS:
        root, child = (dr if arm[0] == "D" else sr), (dc if arm[1] == "D" else sc)
        joint = np.empty_like(dense)
        for j, ids in enumerate(groups):
            joint[:, ids] = root[:, j, None] + child[j]
        np.testing.assert_allclose(np.exp(joint).sum(1), 1, atol=2e-14, rtol=0)
        expected = logsumexp(joint[np.arange(3), paths[widths[paths].sum(1) == 24]].sum(1))
        selected, value, _ = length_draw(root, lens, np.array([0., .4, .999999]), 24)
        np.testing.assert_allclose(value, expected, atol=1e-10, rtol=0)
        assert (selected == 2).all()
        comparisons[arm] = value
        if arm == "DD":
            np.testing.assert_allclose(joint, dense, atol=1e-12, rtol=0)
    try:
        length_draw(sr, lens, np.array([.1]*3), 4)
    except ValueError:
        pass
    else:
        raise AssertionError("Unreachable interior total was accepted")
    index, _, _ = inverse_cdf(np.array([[-np.inf, 0., -np.inf]]), np.zeros(1))
    assert index.tolist() == [1] and comparisons["DD"] < -1000
    return {"four_enumerations": 4, "tiny_log_mass": comparisons, "interior_rejected": True, "zero_prefix_rejected": True}


def freeze(out):
    W.memory()
    first, second = replica.lock_at(PRIMARY), PANEL.load_lock(SECOND)
    assert first["fit"] == second["fit"] and first["dev"] == second["dev"]
    assert first["feature_assets"] == second["feature_assets"]
    tr = PAIR.read(PRIMARY / "training-binding.json")
    a = PAIR.read(PRIMARY / "stage-a/training.json")
    checkpoint = {
        "291204": {"dense": str(PRIMARY / "stage-a/dense.pt"), "distill": str(PRIMARY / "stage-b/distill.pt")},
        "291203": {key: second["checkpoints"][key]["path"] for key in PANEL.ARM},
    }
    assert PAIR.sha(Path(checkpoint["291204"]["dense"])) == a["checkpoints"]["dense"]
    assert PAIR.sha(Path(checkpoint["291204"]["distill"])) == tr["students"]["distill"]["sha256"]
    identities = {"291204": first["identities"], "291203": second["identities"][:12]}
    assert all([i["slot"] for i in keys] == list(range(len(keys))) for keys in identities.values())
    keys = identities["291204"] + identities["291203"]
    for field in ("identity", "flow_seed", "constraint_seed"):
        assert len({k[field] for k in keys}) == 48
    for i in identities["291204"]:
        assert i["bpe_length"] == first["fit_lengths"][i["fit_length_index"]]
    for i in identities["291203"]:
        assert i["bpe_length"] == second["prior_lengths"][i["fit_length_index"]]
    sources = [Path(__file__), Path(W.__file__), Path(W.exact.__file__), Path(bands.__file__),
               ROOT / "protocol.md", PAIR.WORDS, PRIMARY / "frozen.json", SECOND / "frozen.json",
               PRIMARY / "training-binding.json", PRIMARY / "stage-a/training.json", PRIMARY / "features.npz",
               PAIR.LOW / "inputs.npz", PAIR.LOW / "protocol.json"]
    sources.extend(Path(p) for model in checkpoint.values() for p in model.values())
    out.mkdir(exist_ok=False)
    PAIR.save(out / "frozen.json", {
        "created": now(), "assets": {str(p): PAIR.sha(p) for p in sources},
        "checkpoints": checkpoint, "identities": identities, "arms": ARMS,
        "feature_assets": first["feature_assets"], "fit": first["fit"], "dev": first["dev"],
        "labels": first["label_order"], "active_steps": 16, "bootstrap_draws": DRAWS,
        "self_check": self_check(), "formal_or_sealed_read": False,
    })


def manifest(out):
    binding = PAIR.read(out / "frozen.json")
    assert binding["arms"] == list(ARMS) and binding["active_steps"] == 16 and not binding["formal_or_sealed_read"]
    assert all(PAIR.sha(Path(p)) == h for p, h in binding["assets"].items())
    return binding


def load_heads(lock, seed, words):
    dense, distill = (PAIR.NATIVE_ENDPOINT(len(words)) for _ in range(2))
    layout = W.WidthLayout(words)
    distill.head = W.WidthProjection(dense.head, layout)
    for name, model, field in (("dense", dense, "model"), ("distill", distill, "state")):
        state = torch.load(lock["checkpoints"][seed][name], map_location="cpu", weights_only=True)
        model.load_state_dict(state[field], strict=True)
        model.eval()
    assert W.trunk_hash(dense) == W.trunk_hash(distill)
    return dense, distill, layout


def fixed_probe(dense_root, dense_member, dense_logp, student, rows, layout, step):
    groups = groups_numpy(layout)
    student_root = normalized(student.root(rows).numpy())
    root_kl = np.sum(np.exp(dense_root) * (dense_root - student_root), axis=1)
    group_kl = np.empty_like(dense_root)
    student_joint = np.empty_like(dense_logp)
    rebuilt_error = 0.
    for j, ids in enumerate(groups):
        cond = normalized(student.members[str(j)](rows).numpy()) if len(ids) > 1 else np.zeros((len(rows), 1))
        student_joint[:, ids] = student_root[:, j, None] + cond
        teacher_rebuilt = dense_root[:, j, None] + dense_member[j]
        rebuilt_error = max(rebuilt_error, float(np.max(np.abs(np.exp(teacher_rebuilt) - np.exp(dense_logp[:, ids])))))
        group_kl[:, j] = np.sum(np.exp(dense_member[j]) * (dense_member[j] - cond), axis=1)
        np.testing.assert_allclose(
            logsumexp(student_joint[:, ids], axis=1), student_root[:, j], atol=1e-12, rtol=0,
        )
    content_kl = np.sum(np.exp(dense_root) * group_kl, axis=1)
    full_kl = np.sum(np.exp(dense_logp) * (dense_logp - student_joint), axis=1)
    np.testing.assert_allclose(root_kl + content_kl, full_kl, atol=1e-12, rtol=0)
    result = {
        "step": step + 1, "rows": len(rows), "teacher_reconstruction_max_abs_probability": rebuilt_error,
        "teacher_to_student_root_kl": float(root_kl.mean()),
        "teacher_weighted_content_kl": float(content_kl.mean()), "joint_kl": float(full_kl.mean()),
    }
    if step == 15:
        offsets = layout.lengths - layout.lengths[0]
        extra = int(3072 - len(rows) * layout.lengths[0])
        result["matched_state_exact_log_p"] = {
            name: float(W.exact.suffix(root, offsets, extra)[0, extra])
            for name, root in (("D", dense_root), ("S", student_root))
        }
    return result


def choose_members(student, rows, groups, chosen, u, teacher=None):
    word = np.empty(len(u), dtype=np.int64)
    lo, hi = np.zeros(len(u)), np.ones(len(u))
    paid = 0
    for j, ids in enumerate(groups):
        at = np.flatnonzero(chosen == j)
        if not len(at):
            continue
        if len(ids) == 1:
            word[at] = ids[0]
            continue
        if teacher is None:
            cond = normalized(student.members[str(j)](rows[at]).numpy())
            paid += len(at)*len(ids)
        else:
            cond = teacher[j][at]
        picked, lo[at], hi[at] = inverse_cdf(cond, u[at])
        word[at] = ids[picked]
    return word, lo, hi, paid


@torch.inference_mode()
def generate_image(dense, student, layout, words, codec, key, arm, base):
    start = perf_counter()
    flow, n = key["flow_seed"], key["bpe_length"]
    state = torch.randint(len(words), (1, n), generator=torch.Generator().manual_seed(flow))
    refresh_rng = torch.Generator().manual_seed(flow ^ W.REFRESH_SALT)
    width_u = np.random.default_rng(flow ^ WIDTH_SALT).random((16, n))
    width_u[-1] = np.random.default_rng(key["constraint_seed"]).random(n)
    member_u = np.random.default_rng(flow ^ MEMBER_SALT).random((16, n))
    active = torch.ones((1, n), dtype=torch.bool)
    groups = groups_numpy(layout)
    states, refreshes, probes, path, stage_cost = [], [], [], [], []
    probe_s = 0.
    for step in range(16):
        states.append(state[0].numpy().copy())
        tick = perf_counter()
        h = dense.hidden(state, torch.tensor([step / 16]), active)
        trunk_s = perf_counter() - tick
        mask = torch.rand(n, generator=refresh_rng) < 1/(16 - step)
        refreshes.append(mask.numpy())
        selected = np.flatnonzero(mask.numpy())
        rows = h[0].T[selected]
        tick = perf_counter()
        teacher_root = teacher_cond = None
        if "D" in arm:
            teacher_root, teacher_cond, _ = decompose(dense.head(h)[0].T[selected].numpy(), groups)
        teacher_s = perf_counter() - tick if "D" in arm else 0.
        tick = perf_counter()
        root = teacher_root if arm[0] == "D" else normalized(student.head.root(rows).numpy())
        if step < 15:
            chosen, _, _ = inverse_cdf(root, width_u[step, selected])
        else:
            assert len(selected) == n
            chosen, log_mass, dp_bytes = length_draw(root, layout.lengths, width_u[step])
        width_and_dp_s = perf_counter() - tick
        tick = perf_counter()
        teacher = teacher_cond if arm[1] == "D" else None
        ids, lo, hi, member_paid = choose_members(student.head, rows, groups, chosen, member_u[step, selected], teacher)
        member_s = perf_counter() - tick
        path_step = np.full(n, -1, dtype=np.int16)
        path_step[selected] = ids
        path.append(path_step)
        stage_cost.append((trunk_s, teacher_s, width_and_dp_s, member_s, n*len(words) if "D" in arm else 0,
                           len(selected)*len(groups) if arm[0] == "S" else 0, member_paid))
        if arm in ("DD", "SS") and step in PROBE:
            tick = perf_counter()
            parts = decompose(dense.head(h)[0].T.numpy(), groups)
            probes.append(fixed_probe(*parts, student.head, h[0].T, layout, step))
            probe_s += perf_counter() - tick
        state[0, mask] = torch.as_tensor(ids)
    clock = perf_counter()
    scan = FM.pixel_rows(words, ids)
    rgb = FM.pixels(scan)
    np.testing.assert_array_equal(FM.baseline.roles.vq.scan(rgb.transpose(2, 0, 1)[None])[0], scan)
    np.testing.assert_array_equal(W.decode_rows(codec[0], [codec[2][ids]], 3072, 256)[0], scan)
    buffer = BytesIO()
    Image.fromarray(rgb).save(buffer, format="PNG")
    png = buffer.getvalue()
    with Image.open(BytesIO(png)) as decoded:
        np.testing.assert_array_equal(np.asarray(decoded), rgb)
    decode_s = perf_counter() - clock
    diagnostic_chain_s = perf_counter() - start - probe_s
    unrestricted, _, _ = inverse_cdf(root, width_u[-1])
    free, _, _, _ = choose_members(student.head, rows, groups, unrestricted, member_u[-1], teacher)
    base.with_suffix(".png").write_bytes(png)
    np.savez_compressed(base.with_suffix(".npz"), ids=ids, groups=chosen, rgb=rgb, scan=scan, refresh=refreshes,
                        states=states, path=path, terminal_width_logp=root, terminal_hidden=rows.numpy(),
                        width_u=width_u, member_u=member_u, terminal_free_ids=free, member_lo=lo, member_hi=hi)
    cost = np.asarray(stage_cost).sum(0)
    return key | {
        "failure": None, "rgb_sha256": W.digest_tensor(torch.from_numpy(rgb)), "steps": 16, "decoded_bytes": len(scan),
        "terminal_log_mass": log_mass, "terminal_dp_bytes": dp_bytes,
        "free_bytes": int(layout.widths[free].sum()), "fixed_state_probes": probes,
        "initial_sha256": PANEL.digest(states[0]), "refresh_sha256": PANEL.digest(np.stack(refreshes)),
        "width_u_sha256": PANEL.digest(width_u), "member_u_sha256": PANEL.digest(member_u),
        "sample_sha256": PAIR.sha(base.with_suffix(".npz")), "png_sha256": PAIR.sha(base.with_suffix(".png")),
        "diagnostic_chain_s": diagnostic_chain_s, "extra_fixed_state_probe_s": probe_s, "rgb_readback_s": decode_s,
        "trunk_s": float(cost[0]), "teacher_query_and_grouping_s": float(cost[1]),
        "width_selection_and_dp_s": float(cost[2]), "conditional_member_s": float(cost[3]),
        "paid_dense_outputs": int(cost[4]), "paid_student_root_outputs": int(cost[5]), "paid_student_member_outputs": int(cost[6]),
    }


def generate(out):
    lock = manifest(out)
    codec = PAIR.med.baseline.table(PAIR.WORDS)
    words = codec[1]
    folder = out / "samples"
    folder.mkdir()
    started = now()
    result = {}
    for seed, keys in lock["identities"].items():
        dense, student, layout = load_heads(lock, seed, words)
        pictures = []
        for i, key in enumerate(keys):
            if i % 6 == 0:
                W.memory()
            order = ARMS[i % 4:] + ARMS[:i % 4]
            if (i // 4) % 2:
                order = order[::-1]
            rows = {}
            for arm in order:
                tick = perf_counter()
                try:
                    base = folder / f"{seed}-{arm}-{i:02}"
                    rows[arm] = generate_image(dense, student, layout, words, codec, key, arm, base)
                except (AssertionError, RuntimeError, ValueError) as exc:
                    rows[arm] = key | {"failure": f"{type(exc).__name__}: {exc}", "failed_wall_s": perf_counter() - tick}
            for field in ("initial_sha256", "refresh_sha256", "width_u_sha256", "member_u_sha256"):
                assert len({r[field] for r in rows.values() if r["failure"] is None}) <= 1
            pictures.append({"identity": key, "order": order, "arms": rows})
            print(seed, i, [rows[a]["failure"] for a in ARMS], flush=True)
        result[seed] = pictures
        PAIR.save(out / f"generation-{seed}.json", {"rows": pictures, "started": started, "finished": now()})
    PAIR.save(out / "generation.json", {"panels": result, "started": started, "finished": now(),
              "frozen_sha256": PAIR.sha(out / "frozen.json")})


def statistic(metric, gen, ref, gw, rw, name):
    if name == "full":
        gg, gr, rr = metric.kernel(gen, gen), metric.kernel(gen, ref), metric.kernel(ref, ref)
    else:
        gg, gr, rr = -bands.dist(gen, gen), -bands.dist(gen, ref), -bands.dist(ref, ref)
    return (metric.weighted(gg, gw, gw, paired_diagonal=True)
            - 2 * metric.weighted(gr, gw, rw)
            + metric.weighted(rr, rw, rw, paired_diagonal=True))


def metric_panel(metric, arm_features, ref, gw, rw, name):
    n, r = gw.shape[1], rw.shape[1]
    point_g, point_r = np.ones((1, n)), np.ones((1, r))
    point = np.array([statistic(metric, arm_features[a], ref, point_g, point_r, name)[0] for a in ARMS])
    draws = np.column_stack([statistic(metric, arm_features[a], ref, gw, rw, name) for a in ARMS])
    return {"scores": dict(zip(ARMS, map(float, point), strict=True)),
            "contrasts": {label: PAIR.base.summarize(float(point @ w), draws @ w)
                          for label, w in EFFECTS.items()}}, draws


def generation_summary(rows):
    result = {}
    for a in ARMS:
        good = [r["arms"][a] for r in rows if r["arms"][a]["failure"] is None]
        out = {"attempted": len(rows), "legal": len(good), "failed": len(rows)-len(good),
               "free_exact_3072": sum(r["free_bytes"] == 3072 for r in good)}
        if good:
            for k in ("terminal_log_mass", "free_bytes", "teacher_query_and_grouping_s", "diagnostic_chain_s",
                      "extra_fixed_state_probe_s", "width_selection_and_dp_s", "conditional_member_s",
                      "rgb_readback_s", "terminal_dp_bytes"):
                out["median_" + k] = float(np.median([r[k] for r in good]))
            for k in ("paid_dense_outputs", "paid_student_root_outputs", "paid_student_member_outputs"):
                out["sum_" + k] = sum(r[k] for r in good)
        result[a] = out
    return result


def score(out):
    W.memory()
    lock = manifest(out)
    generated = PAIR.read(out / "generation.json")
    assert generated["frozen_sha256"] == PAIR.sha(out / "frozen.json")
    metric = PAIR.base.metric
    asset = metric.cover.ASSET
    assert all(PAIR.sha(asset / f) == h for f, h in lock["feature_assets"].items())
    roles = PAIR.read(PAIR.LOW / "protocol.json")
    source = PAIR.LOW / "inputs.npz"
    assert roles["reference"] == lock["dev"] and roles["fit"] == lock["fit"] and roles["labels"] == lock["labels"]
    assert not roles["formal_data_read"] and PAIR.sha(source) == roles["sources"][str(source)]
    with np.load(source, allow_pickle=False) as data:
        ref = data["reference"]
    assert list(map(PAIR.med.hash_array, ref)) == lock["dev"]
    with np.load(PRIMARY / "features.npz", allow_pickle=False) as saved:
        reference = saved["reference"]
    assert reference.shape == (20, 192)
    result = {"started": now(), "panels": {}, "arms": ARMS, "contrasts": EFFECTS,
              "reference_n": 20, "diagnostic_only": True, "formal_or_sealed_read": False}
    model = metric.ViTForImageClassification.from_pretrained(str(asset), local_files_only=True).eval()
    processor = metric.ViTImageProcessor.from_pretrained(str(asset), local_files_only=True)
    labels = np.asarray(lock["labels"])
    ref_bands = bands.describe(ref.astype(np.float64)/255)
    feature_arrays = {"reference": reference, "labels": labels, **{k: ref_bands[k] for k in ("low", "high")}}
    bootstrap_arrays = {}
    for seed, rows in generated["panels"].items():
        assert [r["identity"] for r in rows] == lock["identities"][seed]
        runtime = generation_summary(rows)
        report = {"generation": runtime, "paired_n": len(rows),
                  "valid": all(c["failed"] == 0 for c in runtime.values())}
        result["panels"][seed] = report
        if not report["valid"]:
            continue
        images = {}
        for a in ARMS:
            readback = []
            for i, r in enumerate(rows):
                path = out / "samples" / f"{seed}-{a}-{i:02}"
                row = r["arms"][a]
                assert row["png_sha256"] == PAIR.sha(path.with_suffix(".png"))
                assert row["sample_sha256"] == PAIR.sha(path.with_suffix(".npz"))
                with Image.open(path.with_suffix(".png")) as decoded:
                    rgb = np.asarray(decoded).copy()
                assert rgb.shape == (32,32,3) and rgb.dtype == np.uint8 and PANEL.digest(rgb) == row["rgb_sha256"]
                readback.append(rgb)
            images[a] = np.stack(readback)
        vectors = {a:metric.cover.features(p, model, processor) for a, p in images.items()}
        geometry = {a:bands.describe(p.astype(np.float64)/255) for a, p in images.items()}
        rng = np.random.default_rng(PAIR.base.CALIBRATION)
        gw = metric.frequencies(rng, np.zeros(len(rows), dtype=np.uint8), DRAWS)
        rw = metric.frequencies(rng, labels, DRAWS)
        bootstrap_arrays.update({f"{seed}_gen": gw, f"{seed}_ref": rw})
        for name, arm_features, target in (("full", vectors, reference),
                                          ("low", {a:geometry[a]["low"] for a in ARMS}, ref_bands["low"]),
                                          ("high", {a:geometry[a]["high"] for a in ARMS}, ref_bands["high"])):
            report[name], draw = metric_panel(metric, arm_features, target, gw, rw, name)
            bootstrap_arrays[f"{seed}_{name}"] = draw
            feature_arrays.update({f"{seed}_{name}_{a}": x for a,x in arm_features.items()})
        deletion = np.ones((len(rows), len(rows))) - np.eye(len(rows))
        delete_score = np.column_stack([statistic(metric, vectors[a], reference, deletion, np.ones((len(rows),20)), "full") for a in ARMS])
        report["leave_one_generated_identity"] = {
            name: [float(np.min(delete_score @ w)), float(np.max(delete_score @ w))]
            for name, w in EFFECTS.items()
        }
        report["fixed_state"] = fixed_summary(rows)
    np.savez_compressed(out / "features.npz", **feature_arrays)
    np.savez_compressed(out / "bootstrap.npz", **bootstrap_arrays)
    PAIR.save(out / "report.json", result | {"finished": now()})
    print({s: {k: v["scores"] for k,v in panel.items() if k in ("full", "low", "high")}
           for s,panel in result["panels"].items()}, flush=True)


def fixed_summary(rows):
    summary = {}
    fields = ("teacher_reconstruction_max_abs_probability", "teacher_to_student_root_kl",
              "teacher_weighted_content_kl", "joint_kl")
    for arm in ("DD", "SS"):
        cases = [r["arms"][arm]["fixed_state_probes"] for r in rows]
        stages = []
        for step, pair in zip(PROBE, zip(*cases, strict=True), strict=True):
            stage = {"step": step + 1, "identities": len(pair)}
            for field in fields:
                values = np.asarray([p[field] for p in pair])
                stage[field] = float(values.max() if field == fields[0] else values.mean())
            if step == 15:
                d = [p["matched_state_exact_log_p"]["S"] - p["matched_state_exact_log_p"]["D"] for p in pair]
                stage["median_matched_log_mass_S_minus_D"] = float(np.median(d))
            stages.append(stage)
        summary[arm] = stages
    return summary


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("freeze", "generate", "score"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    assert not torch.cuda.is_initialized()
    {"freeze":freeze, "generate":generate, "score":score}[args.phase](args.out)
