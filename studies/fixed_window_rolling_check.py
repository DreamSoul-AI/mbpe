"""Qualify the causal byte stream on the same frozen cuts as the timing run."""

import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch

import fixed_window_rolling as study


def inverse(program, expanded, windows, cuts):
    routes = program.tables
    restored = study.work.rgb_study.codecs.restore(
        np.asarray(expanded, dtype=np.uint8), routes["styles"][cuts], routes["left"], routes["green"])
    np.testing.assert_array_equal(restored, np.asarray(windows, dtype=np.uint8)[:, :study.OLD])


def future_probe(program, model, values):
    cut = study.WINDOW + 9
    other = values.copy()
    other[cut:] ^= 255
    results = []
    for source in (values, other):
        stream = study.Stream(program, "rolling")
        for target in range(cut + 2):
            if target == cut:
                ids, index = stream.render()
                model.block_taps = stream.taps
                results.append((ids.clone(), stream.taps.clone(), model(ids, index).clone()))
            stream.feed(int(source[target]))
        ids, _ = stream.render()
        if int(ids[0, -2]) != int(source[cut]) or int(ids[0, -1]) != int(source[cut + 1]):
            raise ValueError("The observed target did not reappear in the shared tail")
        if stream.stats()["gaps"] != 1:
            raise ValueError("A skipped prediction did not trigger a full rebuild")
    if any(not torch.equal(x, y) for x, y in zip(*results, strict=True)):
        raise ValueError("Changing the unseen suffix changed a prediction")


def qualify(panel, run, *, first_image=False):
    groups = study.chronological(panel)
    if first_image:
        groups = groups[:1]
    kernel, model, _, _ = panel.setup("native", False)
    program = study.StreamProgram(run / "fixed_window_rolling_native.dll", panel.images.shape[1],
                                  kernel, rolling=True)
    cold, rolling, rebuilt, raw = [study.Stream(program, arm) for arm in ("cold", "rolling", "same-emitter-cold", "raw")]
    streams = (cold, rolling, rebuilt, raw)
    rules = program.tables
    words = {int(token): bytes(word[:width]) for token, word, width
             in zip(rules["token_ids"], rules["words"], rules["widths"], strict=True)}
    taps, truth = sha256(), sha256()
    positions = dict.fromkeys(("raw", "cold", "rolling", "same-emitter-cold"), 0)
    stats = dict.fromkeys(study.STAT_KEYS, 0)
    largest, targets, loss_error = 0., 0, 0.
    with torch.no_grad():
        future_probe(program, model, panel.images[groups[0][0]])
        for row, cuts, indices in groups:
            for stream in streams:
                stream.reset()
            values = panel.images[row]
            expanded, windows, cursor = [], [], 0
            for cut, index in zip(cuts, indices, strict=True):
                cut = int(cut)
                while cursor < cut:
                    byte = int(values[cursor])
                    for stream in streams:
                        stream.feed(byte)
                    cursor += 1
                (a, sa), (b, sb), (c, sc), (r, sr) = [stream.render() for stream in streams]
                if (int(sa) != cut or int(sb) != cut or int(sc) != cut or int(sr) != cut
                        or not torch.equal(a, b) or not torch.equal(a, c)
                        or not torch.equal(cold.taps, rolling.taps) or not torch.equal(cold.taps, rebuilt.taps)):
                    raise ValueError(f"Encoding or coordinates disagree at image {row}, cut {cut}")
                original = values[cut - study.WINDOW:cut]
                packed = b.numpy()[0]
                if not np.array_equal(r.numpy()[0], original) or not np.array_equal(packed[-study.OLD:], original[-study.OLD:]):
                    raise ValueError("The observed raw window or shared raw tail changed")
                expanded.append(np.frombuffer(b"".join(words[int(t)] for t in packed[:-study.OLD]), dtype=np.uint8))
                windows.append(original)
                if targets % 193 == 0:
                    old_ids, lengths, old_taps = kernel.block(rolling.snapshot()[None, :], np.asarray([cut]))
                    np.testing.assert_array_equal(packed, old_ids[0, :lengths[0]])
                    np.testing.assert_array_equal(rolling.taps.numpy(), old_taps)
                model.block_taps = cold.taps
                previous = model(a, sa)
                model.block_taps = rolling.taps
                current = model(b, sb)
                if not torch.equal(previous, current):
                    largest = max(largest, float((previous - current).abs().max()))
                    if largest > 1e-5:
                        raise ValueError("Rolling logits differ from the cold model")
                target = int(values[cut])
                if int(panel.metadata["labels"][index]) != target:
                    raise ValueError("The chronological replay changed the registered raw target")
                loss_error = max(loss_error, abs(float(-current[0, target]) - panel.anchors["native"][index]))
                for stream in streams:
                    stream.feed(target)
                cursor += 1
                truth.update(bytes([target]))
                taps.update(rolling.taps.numpy().tobytes())
                for arm, ids in zip(positions, (r, a, b, c), strict=True):
                    positions[arm] += ids.numel()
                targets += 1
            inverse(program, expanded, windows, cuts)
            for name, value in rolling.stats().items():
                stats[name] += value
    if loss_error > 1e-5 or stats["retained"] + stats["residuals"] != study.OLD * targets:
        raise ValueError("Frozen target NLL or number of residual bytes changed")
    return dict(targets=targets, images=len(groups), positions=positions, exact_inverse=targets,
                max_logit_delta=largest, max_archived_nll_delta=float(loss_error), future_probe=True,
                raw_targets_sha256=truth.hexdigest(), taps_sha256=taps.hexdigest(), stats=stats,
                metadata_sha256=panel.edge["metadata_sha256"], order_sha256=study.board_hash(groups))


def main():
    parse = argparse.ArgumentParser(description=__doc__)
    parse.add_argument("--run", default=study.RUN, type=Path)
    parse.add_argument("--smoke", action="store_true")
    args = parse.parse_args()
    study.history.configure_cpu()
    receipt = {"sources": study.source_hashes(args.run), "panels": {}, "start_utc": study.bench.now()}
    for name in study.work.DATASETS:
        receipt["panels"][name] = qualify(study.work.load(name), args.run, first_image=args.smoke)
        print(name, receipt["panels"][name], flush=True)
    receipt["end_utc"] = study.bench.now()
    study.history.save_json(args.run / ("smoke.json" if args.smoke else "gate.json"), receipt)


if __name__ == "__main__":
    main()
