"""Measure input-side Rust BPE on a fixed correlated RGB8 noise path."""

import argparse
from pathlib import Path

import numpy as np
import psutil
import torch

from cifar10_fm_input_only import (
    ARCHIVE, BYTE_HEAD, PLAN, REPEATS, SEED, SIZE, TIMES, TRUNK, VOCAB,
    Reader, draw, make_batch, raw_hash, read, read_rows, save, sha,
)


BASELINE = Path("tmp/2026-12-07-cifar-input-only/run")
MODE_OFFSET = 7_100_000
BOOTSTRAP_SEED = 291207670
ARMS = ("iid", "correlated")
FIELDS = ("words", "cross_block_words", "keep_bytes", "keep_rgb", "equal_rgb", "coincident_bytes",
          "source_within_agreement", "source_cross_agreement", "state_within_agreement", "state_cross_agreement")


def correlated_source(noise, mode_seed):
    """Mix independent blocks of shared RGB and full-support uniform bytes."""
    blocks = noise.reshape(-1, 256, 4, 3)
    rng = torch.Generator().manual_seed(mode_seed)
    shared = torch.rand((*blocks.shape[:2], 1, 1), generator=rng) < .875
    return torch.where(shared, blocks[:, :, :1, :], blocks).reshape_as(noise), shared[..., 0, 0]


def states(clean, time, rng, mode_seed):
    twin = torch.Generator().set_state(rng.get_state())
    iid_noise = torch.randint(256, clean.shape, generator=twin)
    iid_state, keep = draw(clean, time, 256, rng)
    corr_noise, shared = correlated_source(iid_noise, mode_seed)
    corr_state = np.where(keep, clean.numpy(), corr_noise.numpy())
    np.testing.assert_array_equal(iid_state[keep], corr_state[keep])
    base = iid_noise.reshape(-1, 256, 4, 3).numpy()
    corr = corr_noise.reshape_as(iid_noise).reshape(-1, 256, 4, 3).numpy()
    flag = shared.numpy()
    np.testing.assert_array_equal(corr[~flag], base[~flag])
    np.testing.assert_array_equal(corr[flag], np.repeat(base[flag, :1, :], 4, axis=1))
    return (iid_state, corr_state), (iid_noise.numpy(), corr_noise.numpy()), keep, flag


def self_check(reader):
    coords = reader.coords.reshape(3, 16, 16, 4, 3)
    row, col = np.indices((16, 16)) * 2
    spatial = np.broadcast_to(np.arange(3), (16, 16, 4, 3))
    np.testing.assert_array_equal(coords[2], spatial)
    np.testing.assert_array_equal(coords[0, ..., 0], row[..., None] + [0, 0, 1, 1])
    np.testing.assert_array_equal(coords[1, ..., 0], col[..., None] + [0, 1, 0, 1])
    clean = torch.arange(SIZE, dtype=torch.long).repeat(2, 1) % 256
    for t in (0., .5, 1.):
        a = states(clean, torch.full((2,), t), torch.Generator().manual_seed(20), 30)
        b = states(255-clean, torch.full((2,), t), torch.Generator().manual_seed(20), 30)
        np.testing.assert_array_equal(a[1], b[1])
        np.testing.assert_array_equal(a[2], b[2])
        np.testing.assert_array_equal(a[3], b[3])
        np.testing.assert_array_equal(np.asarray(a[0])[:, ~a[2]], np.asarray(b[0])[:, ~a[2]])


def agreements(row):
    block = row.reshape(16, 16, 4, 3)
    # Match upper-left and upper-right within block, then upper-right and adjacent upper-left.
    return ((block[:, :, 0] == block[:, :, 1]).mean(),
            (block[:, :-1, 1] == block[:, 1:, 0]).mean())


def metrics(rows, noise, clean, keep, reader):
    parsed, clock = reader.parse(rows)
    values = []
    for row, source, target, mask, item in zip(rows, noise, clean.numpy(), keep, parsed, strict=True):
        ids, starts, ends, *_ = item
        equal = row == target
        values.append([len(ids), np.count_nonzero(starts//12 != (ends-1)//12), np.count_nonzero(mask),
                       mask.reshape(-1, 3).all(1).sum(), equal.reshape(-1, 3).all(1).sum(),
                       np.count_nonzero(equal & ~mask), *agreements(source), *agreements(row)])
    return np.asarray(values), parsed, clock


def evaluate(clean, time, rng, mode_seed, reader, trace, tag):
    pair, sources, keep, mode = states(clean, time, rng, mode_seed)
    by_arm, timing = [], []
    for arm, rows, noise in zip(ARMS, pair, sources, strict=True):
        value, parsed, clock = metrics(rows, noise, clean, keep, reader)
        by_arm.append(value)
        timing.append(clock)
        if tag is not None:
            trace[f"{tag}_{arm}"] = rows.astype(np.uint8)
            trace[f"{tag}_{arm}_ids"] = np.concatenate([v[0] for v in parsed]).astype(np.uint16)
    if tag is not None:
        trace[f"{tag}_clean"] = clean.numpy().astype(np.uint8)
        trace[f"{tag}_iid_source"] = sources[0].astype(np.uint8)
        trace[f"{tag}_keep"] = np.packbits(keep, axis=1)
        trace[f"{tag}_mode"] = np.packbits(mode, axis=1)
        trace[f"{tag}_time"] = time.numpy()
    assert np.array_equal(by_arm[0][:, 2:4], by_arm[1][:, 2:4])
    return np.asarray(by_arm), np.asarray(timing), pair[0]


def counted(paid):
    return 1 - (TRUNK*paid + BYTE_HEAD*(2*SIZE)) / ((TRUNK+BYTE_HEAD)*(2*SIZE))


def paired_summary(data, with_interval=False):
    # Input axes are repeat, disjoint B2 batch, noise arm, image, field.
    words = data[..., 0]
    paid = words.max(axis=-1)*2
    effective = words.sum(axis=-1)
    summary = {}
    for i, arm in enumerate(ARMS):
        avg = data[:, :, i].mean(axis=(0, 1, 2))
        width = float(paid[..., i].mean())
        summary[arm] = dict(zip(FIELDS, avg.tolist(), strict=True)) | {
            "paid_b2": width, "pad_b2": width-float(effective[..., i].mean()),
            "paid_slots_saved": 1-width/(2*SIZE), "maximum_conv_saved": counted(width),
            "zero_padding_bound": counted(float(effective[..., i].mean())),
            "batches_at_5pct": int(np.count_nonzero(counted(paid[..., i]) >= .05)),
        }
    diff = (counted(paid[..., 1])-counted(paid[..., 0])).mean(axis=0)
    summary["paired_conv_difference"] = float(diff.mean())
    if with_interval:
        rng = np.random.default_rng(BOOTSTRAP_SEED)
        draws = rng.integers(len(diff), size=(3999, len(diff)))
        summary["conditional_b2_interval"] = np.quantile(diff[draws].mean(1), [.025, .975]).tolist()
    return summary


def run(out):
    prior = read(BASELINE/"protocol.json")
    checkpoint = ARCHIVE/"trajectory.npz"
    assert prior["archive"] == sha(checkpoint) and prior["vocab"] == sha(VOCAB)
    assert not prior["formal_or_sealed_read"] and len(set(prior["roles"]["fit"]+prior["roles"]["dev"])) == 100
    groups = {role: prior[f"{role}_groups"] for role in ("fit", "dev")}
    with np.load(checkpoint, allow_pickle=False) as old:
        panels = {role: read_rows(old, role, "raw", "clean") for role in groups}
        actual_raw = read_rows(old, "actual", "raw", "noisy")
        actual_time = old["actual_raw_time"]
        np.testing.assert_array_equal(groups["fit"], old["actual_batches"])
    for role, rows in panels.items():
        assert list(map(raw_hash, rows)) == prior["roles"][role]
    reader = Reader()
    self_check(reader)
    frozen = out/"frozen-plan.md"
    frozen.write_bytes(PLAN.read_bytes())
    save(out/"protocol.json", {"roles": prior["roles"], "groups": groups, "times": TIMES, "repeats": REPEATS,
        "seed": SEED, "mode_offset": MODE_OFFSET, "shared_probability": .875, "bootstrap_seed": BOOTSTRAP_SEED,
        "fields": FIELDS, "arms": ARMS, "source": sha(Path(__file__)), "baseline_protocol": sha(BASELINE/"protocol.json"),
        "baseline_metrics": sha(BASELINE/"width-metrics.npz"), "archive": sha(checkpoint), "vocab": sha(VOCAB),
        "frozen_plan": sha(frozen), "formal_or_sealed_read": False})
    output, timing, trace, summary = {}, {}, {}, {}
    for role_index, (role, batches) in enumerate(groups.items()):
        result = np.empty((len(TIMES), REPEATS, len(batches), 2, 2, len(FIELDS)))
        times = np.empty((len(TIMES), REPEATS, len(batches), 2, 3))
        for ib, pair in enumerate(batches):
            clean = make_batch(panels[role], pair)
            for rep in range(REPEATS):
                seed = SEED+role_index*10_000+ib*REPEATS+rep
                for j, t in enumerate(TIMES):
                    value, clock, _ = evaluate(clean, torch.full((2,), t), torch.Generator().manual_seed(seed),
                        seed+MODE_OFFSET, reader, trace, f"{role}_{j}_{ib}" if rep == 0 else None)
                    result[j, rep, ib] = value
                    times[j, rep, ib] = clock
        output[role], timing[role] = result, times
        summary[role] = {str(t): paired_summary(result[j], with_interval=role == "dev") for j, t in enumerate(TIMES)}

    rng = torch.Generator().manual_seed(291204)
    actual, actual_timing = [], []
    for ib, pair in enumerate(groups["fit"]):
        time = torch.rand(2, generator=rng)
        value, clock, iid = evaluate(make_batch(panels["fit"], pair), time, rng, 291204+MODE_OFFSET+ib,
                                     reader, trace, f"actual_{ib}")
        np.testing.assert_array_equal(iid, np.stack([actual_raw[index] for index in pair]))
        np.testing.assert_array_equal(time.numpy(), actual_time[pair])
        actual.append(value)
        actual_timing.append(clock)
    output["actual"] = np.asarray(actual)[None]
    timing["actual"] = np.asarray(actual_timing)[None]
    with np.load(BASELINE/"width-metrics.npz", allow_pickle=False) as reference:
        for role, result in output.items():
            words = result[..., 0, :, 0]
            np.testing.assert_array_equal(words.sum(-1).reshape(reference[role].shape[:-1]), reference[role][..., 0])
            np.testing.assert_array_equal((words.max(-1)*2).reshape(reference[role].shape[:-1]), reference[role][..., 1])
    for role in ("fit", "dev"):
        np.testing.assert_array_equal(output[role][-1, ..., 0, :, :6], output[role][-1, ..., 1, :, :6])
    summary["actual"] = paired_summary(output["actual"])
    summary["dev_nonclean"] = paired_summary(output["dev"][:-1].reshape(-1, len(groups["dev"]), 2, 2, len(FIELDS)), True)
    gates = {key: value["correlated"]["maximum_conv_saved"] >= .05 for key, value in (
        ("dev_half", summary["dev"]["0.5"]), ("dev_nonclean", summary["dev_nonclean"]), ("fit_actual", summary["actual"]),
    )}
    np.savez_compressed(out/"measurements.npz", **output, **{f"timing_{k}": v for k, v in timing.items()})
    np.savez_compressed(out/"states.npz", **trace)
    save(out/"report.json", {"summary": summary, "gates": gates, "promotion": all(gates.values()),
        "raw_paid": 2*SIZE, "raw_conv": (TRUNK+BYTE_HEAD)*2*SIZE, "output_conv_floor": BYTE_HEAD*2*SIZE,
        "output_values_per_image": SIZE*256, "training_updates": 0, "formal_or_sealed_read": False})
    print("local correlated source", gates, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    args.out.mkdir(parents=True, exist_ok=False)
    run(args.out)
