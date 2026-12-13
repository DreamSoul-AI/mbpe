"""Fit the same generic query with a fixed low-cost logit hint on an existing BPE key."""

import argparse
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

import generic_window_data as generic
import generic_window_head as base
import raw_bpe_factor_data as direct
import raw_bpe_factor_eval as archive
import span_hint_data as inputs


DATA = inputs.DATA
GAIN = math.log(2.0)


class SpanHintQuery(base.TokenQuery):
    def __init__(self, ctx, positions, gain=GAIN):
        super().__init__(ctx)
        self.register_buffer("hint_address", torch.as_tensor(positions, dtype=torch.int16), persistent=False)
        self.hint_gain = gain

    def hint_mask(self, span, endpoint, open_slot, cut):
        address = self.hint_address[cut, None]
        return open_slot & (address >= 0) & (endpoint >= address) & (endpoint - span < address)

    def forward(self, ids, cut):
        open_slot = ids != inputs.PAD
        spans = self.span[ids]
        lag = spans.sum(1, keepdim=True) - spans.cumsum(1)
        endpoint = (cut[:, None] - lag - 1).clamp_min(0)
        row, col, channel = self.rows[cut], self.cols[cut], self.channels[cut]
        value = self.token(self.lookup[ids])
        position = (self.lag(lag.clamp(0, inputs.WINDOW - 1))
                    + self.row_delta(row[:, None] - self.rows[endpoint] + 31)
                    + self.col_delta(col[:, None] - self.cols[endpoint] + 31)
                    + self.channel_delta(channel[:, None] - self.channels[endpoint] + 2))
        last = torch.where(open_slot, torch.arange(ids.shape[1]), 0).amax(1)
        query_source = value[torch.arange(len(cut)), last] + self.target_row(row) + self.target_col(col) + self.target_channel(channel)
        query_source = self.query_norm(query_source)
        keys, values = self.kv(self.key_norm(value + position * 0.5)).chunk(2, dim=-1)
        keys = keys.unflatten(-1, (base.HEADS, base.WIDTH // base.HEADS)).transpose(1, 2).contiguous()
        values = values.unflatten(-1, (base.HEADS, base.WIDTH // base.HEADS)).transpose(1, 2).contiguous()
        query = self.query(query_source).reshape(len(cut), base.HEADS, 1, base.WIDTH // base.HEADS)
        # Only change the existing key score. Values, key count, and the original pad mask are retained.
        marked = self.hint_mask(spans, endpoint, open_slot, cut)
        mask = (marked.to(keys.dtype) * self.hint_gain).masked_fill(~open_slot, -torch.inf)
        memory = F.scaled_dot_product_attention(query, keys, values, attn_mask=mask[:, None, None, :])
        combined = query_source + self.project(memory.reshape(len(cut), base.WIDTH))
        return self.output(combined + self.ff(self.ff_norm(combined)))


def make(ctx, arm, seed, *, gain=GAIN):
    torch.manual_seed(seed)
    return SpanHintQuery(ctx, inputs.public_coordinates(ctx)[arm], gain)


def folder(run, name, seed, arm):
    return run / f"{name}-{seed}-{arm}"


def initial(source, manifest, name, seed):
    return archive.owned(base.state_path(source, name, seed), manifest)


@torch.no_grad()
def qualify(run):
    gate, source, old_gate, _, _, manifest = inputs.checked(run)
    result = {}
    for name in DATA.DATASETS:
        ctx = direct.context(source, name, old_gate)
        packet, marks = inputs.read_case(run, name, "dev", gate, source, old_gate)
        shape = packet["lengths"].reshape(-1, inputs.BATCH).max(1)
        offsets = np.unique(shape, return_index=True)[1] * inputs.BATCH
        same_word = (marks["above"] >= 0) & (marks["above"] == marks["foil"])
        offsets = np.unique(np.concatenate((offsets, np.flatnonzero(same_word)[:128] // inputs.BATCH * inputs.BATCH)))
        result[name] = {}
        for seed in DATA.SEEDS:
            src = initial(source, manifest, name, seed)
            state = torch.load(src, weights_only=True)
            ordinary = base.initialized(ctx, seed).eval()
            ordinary.load_state_dict(state)
            heads = {arm: make(ctx, arm, seed).eval() for arm in inputs.ARMS}
            no_hint = make(ctx, "above", seed, gain=0.).eval()
            no_hint.load_state_dict(state)
            for current in heads.values():
                current.load_state_dict(state)
                assert sum(param.numel() for param in current.parameters()) == 124096
                assert list(current.state_dict()) == list(state)
                for k, t in current.state_dict().items():
                    torch.testing.assert_close(t, state[k], rtol=0, atol=0)
            examined, no_hint_error, coincident_error, coincident_targets = 0, 0., 0., 0
            for start in offsets:
                start = int(start)
                ids, cut, _, cost = base.batch(packet["ids"], packet["cuts"], packet["labels"], start)
                open_slots = ids != inputs.PAD
                spans = heads["above"].span[ids]
                ending = (cut[:, None] - (spans.sum(1, keepdim=True) - spans.cumsum(1)) - 1).clamp_min(0)
                expected = ordinary(ids, cut)
                zero = no_hint(ids, cut)
                torch.testing.assert_close(expected, zero, rtol=0, atol=2e-5)
                no_hint_error = max(no_hint_error, float((expected - zero).abs().max()))
                evaluated = {}
                for arm, head in heads.items():
                    mask = head.hint_mask(spans, ending, open_slots, cut)
                    wanted = marks[arm][start:start + inputs.BATCH]
                    actual = np.where(mask.any(1).numpy(), mask.to(torch.uint8).argmax(1).numpy(), -1)
                    np.testing.assert_array_equal(wanted, actual)
                    assert not (mask & ~open_slots).any()
                    evaluated[arm] = head(ids, cut)
                keep = marks["above"][start:start + inputs.BATCH] == marks["foil"][start:start + inputs.BATCH]
                if keep.any():
                    left, right = (evaluated[arm][keep] for arm in inputs.ARMS)
                    torch.testing.assert_close(left, right, rtol=0, atol=0)
                    coincident_error = max(coincident_error, float((left - right).abs().max()))
                assert cost == ids.numel() + cut.numel()
                examined += inputs.BATCH
                coincident_targets += int(same_word[start:start + inputs.BATCH].sum())
            result[name][str(seed)] = dict(initial_sha256=DATA.digest(src), trainable=124096, maximum_zero_hint_logit_error=no_hint_error,
                                           same_word_max_difference=coincident_error, same_word_targets=coincident_targets,
                                           targets=examined,
                                           coordinate_bytes=int(heads["above"].hint_address.numel() * heads["above"].hint_address.element_size()))
            print(name, seed, result[name][str(seed)], flush=True)
    DATA.files.save(run / "qualified.json", dict(qualified=result, input_sha256=DATA.digest(run / "inputs.json")))


def fit(run):
    gate, source, old_gate, _, _, manifest = inputs.checked(run)
    qualification = DATA.files.read(run / "qualified.json")
    DATA.check_path(run / "inputs.json", qualification["input_sha256"])
    for name, seed, _ in base.ORDER:
        role = f"train-{seed}"
        packet, _ = inputs.read_case(run, name, role, gate, source, old_gate)
        n = len(packet["rows"])
        steps = n // inputs.BATCH
        assert steps == base.TOTAL_STEPS[name]
        costs = gate["boards"][f"{name}-{role}"]
        ctx = direct.context(source, name, old_gate)
        checkpoint = initial(source, manifest, name, seed)
        original = torch.load(checkpoint, weights_only=True)
        info = qualification["qualified"][name][str(seed)]
        assert info["initial_sha256"] == DATA.digest(checkpoint)
        order = inputs.ARMS if seed == DATA.SEEDS[0] else inputs.ARMS[::-1]
        for arm in order:
            loc = folder(run, name, seed, arm)
            loc.mkdir()
            head = make(ctx, arm, seed)
            head.load_state_dict(original)
            optimizer = torch.optim.AdamW(head.parameters(), lr=0.001)
            assert not optimizer.state
            losses, physical = [], []
            at, start = DATA.files.utc(), time.perf_counter()
            for step in range(1, steps + 1):
                ids, cut, y, paid = base.batch(packet["ids"], packet["cuts"], packet["labels"], (step - 1) * inputs.BATCH)
                optimizer.zero_grad(set_to_none=True)
                loss = F.cross_entropy(head(ids, cut), y)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"{loc.name} emitted a nonfinite NLL at update {step}")
                loss.backward()
                optimizer.step()
                losses.append(loss.item())
                physical.append(paid)
                if step == steps // 2:
                    torch.save(head.state_dict(), loc / "half.pt")
            elapsed = time.perf_counter() - start
            observed = sorted({int(state["step"].item()) for state in optimizer.state.values()})
            assert observed == [steps] and sum(physical) == costs["positions"]["paid"]
            torch.save(head.state_dict(), loc / "model.pt")
            DATA.write_arrays(loc / "trace.npz", loss=np.asarray(losses), paid=np.asarray(physical, dtype=np.int32))
            DATA.files.save(loc / "fit.json", dict(initial_sha256=info["initial_sha256"], model_sha256=DATA.digest(loc / "model.pt"),
                            half_sha256=DATA.digest(loc / "half.pt"), trace_sha256=DATA.digest(loc / "trace.npz"),
                            bpe_packet_sha256=costs["bpe_packet_sha256"], witness_sha256=costs["file_sha256"],
                            steps=steps, adamw_steps=observed, paid=sum(physical), targets=n, parameters=124096,
                            gain=GAIN, seconds=elapsed, start_utc=at, at_utc=DATA.files.utc()))
            print(loc.name, steps, sum(physical), round(elapsed, 3), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("qualify", "fit"))
    parser.add_argument("--run", type=Path, default=inputs.RUN)
    args = parser.parse_args()
    generic.prior.HISTORY.configure_cpu()
    torch.use_deterministic_algorithms(True)
    (qualify if args.phase == "qualify" else fit)(args.run)
