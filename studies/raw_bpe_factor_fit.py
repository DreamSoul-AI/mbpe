"""Fit the original-byte BPE cell with the archived generic causal head."""

import argparse
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

import generic_window_data as earlier
import generic_window_head as model
import raw_bpe_factor_data as inputs


DATA = inputs.DATA


def target(run, name, seed):
    return run / f"{name}-{seed}-direct"


def check_initial(old, ctx, previous_ctx, name, seed, manifest):
    path = model.state_path(old, name, seed)
    key = path.resolve().relative_to(Path.cwd()).as_posix()
    archived = torch.load(DATA.check_path(path, manifest[key]), weights_only=True)
    historical = model.initialized(previous_ctx, seed)
    fresh = model.initialized(ctx, seed)
    for key, value in historical.state_dict().items():
        torch.testing.assert_close(value, archived[key], rtol=0, atol=0)
    newer = fresh.state_dict()
    shared_keys = [key for key in archived if key != "token.weight"]
    for key in shared_keys:
        torch.testing.assert_close(newer[key], archived[key], rtol=0, atol=0)

    shared_rows = torch.ones(newer["token.weight"].shape[0], dtype=torch.bool)
    old_words = {word: token for token, word in previous_ctx.dictionary.words.items() if len(word) > 1}
    base = archived["token.weight"][:256]
    norm = base.norm(dim=1).mean()
    shared_expansions = 0
    for token, word in ctx.dictionary.words.items():
        if len(word) == 1:
            continue
        index = fresh.lookup[token]
        shared_rows[index] = False
        formula = F.normalize(base[list(word)].mean(0), dim=0) * norm
        torch.testing.assert_close(newer["token.weight"][index], formula, rtol=0, atol=0)
        if word in old_words:
            old_slot = historical.lookup[old_words[word]]
            torch.testing.assert_close(newer["token.weight"][index], archived["token.weight"][old_slot], rtol=0, atol=0)
            shared_expansions += 1
    torch.testing.assert_close(newer["token.weight"][shared_rows], archived["token.weight"][shared_rows], rtol=0, atol=0)
    assert shared_rows.sum().item() == 513 and shared_rows[:256].all()
    assert sum(v.numel() for v in newer.values()) == 124096
    return fresh, historical, dict(old_initial_sha256=DATA.digest(path), shared_parameter_tensors=len(shared_keys),
                                    shared_embedding_rows=shared_rows.sum().item(), shared_word_expansions=shared_expansions,
                                    expansion_initialized_rows=int((~shared_rows).sum().item()), trainable=124096)


@torch.no_grad()
def qualify(run):
    gate, old, previous = inputs.checked(run)
    _, manifest = inputs.prior_manifest(old)
    result = {}
    for name in DATA.DATASETS:
        packet = inputs.case(run, name, "dev", gate)
        meta, baseline, _ = earlier.panel(previous, name, "dev")
        for key in earlier.META:
            np.testing.assert_array_equal(packet[key], meta[key])
        ctx = inputs.context(run, name, gate)
        old_ctx = earlier.prior.context(name)
        group_width = packet["lengths"].reshape(-1, inputs.BATCH).max(1)
        starts = np.unique(group_width, return_index=True)[1] * inputs.BATCH
        # A whole-case axis where some examples have no actual merge gives a direct same-input test.
        unmerged = np.flatnonzero(packet["lengths"] == inputs.WINDOW)
        if len(unmerged):
            starts = np.unique(np.concatenate((starts, np.unique(unmerged // inputs.BATCH)[:64] * inputs.BATCH)))
        result[name] = {}
        for seed in DATA.SEEDS:
            direct, raw, proof = check_initial(old, ctx, old_ctx, name, seed, manifest)
            direct.eval()
            raw.eval()
            traced = []
            hook = direct.kv.register_forward_pre_hook(lambda _, args: traced.append(tuple(args[0].shape)))
            max_mask_error, max_identity_error, identity_checked = 0., 0., 0
            for offset in starts:
                offset = int(offset)
                data = packet["ids"]
                cuts, labels = packet["cuts"], packet["labels"]
                ids, cut, _, paid = model.batch(data, cuts, labels, offset)
                masked = model.batch(data, cuts, labels, offset, mask_old=True)[0]
                candidate = direct(ids, cut)
                tail = model.batch(baseline["tail"], cuts, labels, offset)[0]
                no_old = direct(masked, cut)
                cropped = direct(tail, cut)
                torch.testing.assert_close(no_old, cropped, rtol=0, atol=2e-5)
                max_mask_error = max(max_mask_error, float((no_old - cropped).abs().max()))
                assert traced == [(inputs.BATCH, ids.shape[1], 48)] * 2 + [(inputs.BATCH, inputs.TAIL, 48)]
                assert paid == inputs.BATCH * (ids.shape[1] + 1)
                traced.clear()
                keep = torch.from_numpy(packet["lengths"][offset:offset + inputs.BATCH] == inputs.WINDOW)
                if keep.any():
                    original = model.batch(baseline["raw"], cuts, labels, offset)[0]
                    torch.testing.assert_close(ids[keep], original[keep], rtol=0, atol=0)
                    same = raw(original, cut)[keep]
                    torch.testing.assert_close(candidate[keep], same, rtol=0, atol=0)
                    max_identity_error = max(max_identity_error, float((candidate[keep] - same).abs().max()))
                    identity_checked += int(keep.sum().item())
            hook.remove()
            destination = model.state_path(run, name, seed)
            if destination.exists():
                raise FileExistsError(destination)
            torch.save(direct.state_dict(), destination)
            proof.update(initial_sha256=DATA.digest(destination), max_mask_vs_tail=max_mask_error,
                         identical_unmerged_targets=identity_checked, identical_unmerged_max_logit_error=max_identity_error,
                         model_shape_target_count=len(starts) * inputs.BATCH)
            result[name][str(seed)] = proof
        print(name, result[name], flush=True)
    DATA.files.save(run / "qualified.json", dict(inputs_sha256=DATA.digest(run / "inputs.json"), qualified=result))


def fit(run):
    gate, old, previous = inputs.checked(run)
    qualification = DATA.files.read(run / "qualified.json")
    DATA.check_path(run / "inputs.json", qualification["inputs_sha256"])
    old_inputs = DATA.files.read(old / "inputs.json")
    for name, seed, _ in model.ORDER:
        role = f"train-{seed}"
        packet = inputs.case(run, name, role, gate)
        old_receipt = old_inputs["roles"][f"{name}-{role}"]
        record = gate["boards"][f"{name}-{role}"]
        assert record["previous_packet_sha256"] == old_receipt["archive_sha256"]
        meta, _, _ = earlier.panel(previous, name, role)
        for key in DATA.KEYS:
            np.testing.assert_array_equal(packet[key], meta[key])
        steps = len(meta["rows"]) // inputs.BATCH
        assert steps == model.TOTAL_STEPS[name]
        directory = target(run, name, seed)
        directory.mkdir()
        qualified = qualification["qualified"][name][str(seed)]
        initial_sha = qualified["initial_sha256"]
        initial = DATA.check_path(model.state_path(run, name, seed), initial_sha)
        head = model.initialized(inputs.context(run, name, gate), seed)
        head.load_state_dict(torch.load(initial, weights_only=True))
        optimizer = torch.optim.AdamW(head.parameters(), lr=0.001)
        assert not optimizer.state
        losses, positions = [], []
        start, timer = DATA.files.utc(), time.perf_counter()
        for step in range(1, steps + 1):
            ids, cut, y, cost = model.batch(packet["ids"], meta["cuts"], meta["labels"], (step - 1) * inputs.BATCH)
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(head(ids, cut), y)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"{directory.name}: nonfinite loss at update {step}")
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
            positions.append(cost)
            if step == steps // 2:
                torch.save(head.state_dict(), directory / "half.pt")
        seconds = time.perf_counter() - timer
        updates = sorted({int(item["step"].item()) for item in optimizer.state.values()})
        assert updates == [steps] and sum(positions) == record["cost"]["paid"]
        torch.save(head.state_dict(), directory / "model.pt")
        DATA.write_arrays(directory / "trace.npz", loss=np.asarray(losses), paid=np.asarray(positions, dtype=np.int32))
        DATA.files.save(directory / "fit.json", dict(initial_sha256=initial_sha, old_initial_sha256=qualified["old_initial_sha256"],
                        model_sha256=DATA.digest(directory / "model.pt"), half_sha256=DATA.digest(directory / "half.pt"),
                        trace_sha256=DATA.digest(directory / "trace.npz"), role_sha256=record["sha256"],
                        previous_role_sha256=record["previous_packet_sha256"], steps=steps, adamw_steps=updates,
                        targets=len(meta["rows"]), paid=sum(positions), seconds=seconds, start_utc=start, at_utc=DATA.files.utc()))
        print(directory.name, steps, seconds, sum(positions), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("qualify", "fit"))
    parser.add_argument("--run", type=Path, default=inputs.RUN)
    args = parser.parse_args()
    earlier.prior.HISTORY.configure_cpu()
    torch.use_deterministic_algorithms(True)
    (qualify if args.phase == "qualify" else fit)(args.run)
