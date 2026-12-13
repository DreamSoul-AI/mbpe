"""Fit the unchanged generic byte head with one paid raw-byte key/value slot."""

import argparse
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

import generic_window_data as generic
import generic_window_head as base
import paid_anchor_data as inputs
import raw_bpe_factor_data as direct
import raw_bpe_factor_eval as archive


DATA, BATCH, PAD = inputs.DATA, inputs.BATCH, inputs.PAD


class AnchorQuery(base.TokenQuery):
    def __init__(self, ctx, endpoint):
        super().__init__(ctx)
        self.register_buffer("aux_endpoint", torch.as_tensor(endpoint, dtype=torch.int64), persistent=False)

    def forward(self, ids, cut):
        prefix = ids[:, :-1]
        open_slot = ids != PAD
        spans = self.span[prefix]
        # The auxiliary slot provides one value at an existing address without advancing the original-byte cursor.
        old_lag = spans.sum(1, keepdim=True) - spans.cumsum(1)
        old_endpoint = (cut[:, None] - old_lag - 1).clamp_min(0)
        aux = self.aux_endpoint[cut]
        aux = torch.where(aux >= 0, aux, cut - 1)
        endpoint = torch.cat((old_endpoint, aux[:, None]), dim=1)
        lag = cut[:, None] - endpoint - 1
        row, col, channel = self.rows[cut], self.cols[cut], self.channels[cut]
        value = self.token(self.lookup[ids])
        position = (self.lag(lag.clamp(0, inputs.WINDOW - 1))
                    + self.row_delta(row[:, None] - self.rows[endpoint] + 31)
                    + self.col_delta(col[:, None] - self.cols[endpoint] + 31)
                    + self.channel_delta(channel[:, None] - self.channels[endpoint] + 2))
        last = torch.where(open_slot[:, :-1], torch.arange(prefix.shape[1]), 0).amax(1)
        query_source = value[torch.arange(len(cut)), last] + self.target_row(row) + self.target_col(col) + self.target_channel(channel)
        query_source = self.query_norm(query_source)
        keys, values = self.kv(self.key_norm(value + position * 0.5)).chunk(2, dim=-1)
        keys = keys.unflatten(-1, (base.HEADS, base.WIDTH // base.HEADS)).transpose(1, 2).contiguous()
        values = values.unflatten(-1, (base.HEADS, base.WIDTH // base.HEADS)).transpose(1, 2).contiguous()
        query = self.query(query_source).reshape(len(cut), base.HEADS, 1, base.WIDTH // base.HEADS)
        memory = F.scaled_dot_product_attention(query, keys, values, attn_mask=open_slot[:, None, None, :])
        combined = query_source + self.project(memory.reshape(len(cut), base.WIDTH))
        return self.output(combined + self.ff(self.ff_norm(combined)))


def batch(packet, side_value, offset, *, width=None):
    ids, cut, y, base_price = base.batch(packet["ids"], packet["cuts"], packet["labels"], offset, padded_width=width)
    value = side_value[offset:offset + BATCH]
    if np.any((value != PAD) & ((value < 0) | (value >= 256))):
        raise ValueError("The auxiliary input must be a literal byte or the common masked pad")
    anchor = torch.as_tensor(value[:, None], dtype=torch.int64)
    result = torch.cat((ids, anchor), dim=1)
    price = result.numel() + cut.numel()
    assert price == base_price + BATCH
    return result, cut, y, price


def initial(source, manifest, name, seed):
    return archive.owned(base.state_path(source, name, seed), manifest)


def make(ctx, arm, seed):
    torch.manual_seed(seed)
    return AnchorQuery(ctx, inputs.public_addresses(ctx)[arm])


def folder(run, name, seed, arm):
    return run / f"{name}-{seed}-{arm}"


@torch.no_grad()
def qualify(run):
    gate, source, old_gate, _, _, manifest = inputs.checked(run)
    detail = {}
    for name in DATA.DATASETS:
        packet, side = inputs.read_case(run, name, "dev", gate, source, old_gate)
        widths = packet["lengths"].reshape(-1, BATCH).max(1)
        offsets = np.unique(widths, return_index=True)[1] * BATCH
        null = np.full(len(packet["rows"]), PAD, dtype=np.uint16)
        ctx = direct.context(source, name, old_gate)
        detail[name] = {}
        for seed in DATA.SEEDS:
            reference = initial(source, manifest, name, seed)
            state = torch.load(reference, weights_only=True)
            normal = base.initialized(ctx, seed).eval()
            normal.load_state_dict(state)
            for arm in inputs.ARMS:
                head = make(ctx, arm, seed).eval()
                head.load_state_dict(state)
                assert sum(param.numel() for param in head.parameters()) == 124096
                for key, values in head.state_dict().items():
                    torch.testing.assert_close(values, state[key], rtol=0, atol=0)
                shapes = []
                hook = head.kv.register_forward_pre_hook(lambda _, args: shapes.append(tuple(args[0].shape)))
                worst = 0.
                for index in offsets:
                    index = int(index)
                    ids, cut, _, paid = batch(packet, null, index)
                    live, physical_cut, _, live_paid = batch(packet, side[arm], index)
                    torch.testing.assert_close(live[:, :-1], ids[:, :-1], rtol=0, atol=0)
                    assert live_paid == paid and torch.equal(cut, physical_cut)
                    score = head(ids, cut)
                    filled = head(live, cut)
                    assert torch.isfinite(filled).all()
                    expected = normal(ids[:, :-1], cut)
                    torch.testing.assert_close(score, expected, atol=2e-5, rtol=0)
                    worst = max(worst, float((score - expected).abs().max()))
                    assert shapes == [(BATCH, ids.shape[1], base.WIDTH)] * 2
                    shapes.clear()
                hook.remove()
                detail[name][f"{seed}-{arm}"] = dict(initial_sha256=DATA.digest(reference), trainable=124096,
                                                      checked_targets=len(offsets) * BATCH, max_masked_extension_error=worst)
            print(name, seed, detail[name][f"{seed}-above"], flush=True)
    DATA.files.save(run / "qualified.json", dict(input_sha256=DATA.digest(run / "inputs.json"), models=detail))


def fit(run):
    gate, source, old_gate, _, _, manifest = inputs.checked(run)
    qualification = DATA.files.read(run / "qualified.json")
    DATA.check_path(run / "inputs.json", qualification["input_sha256"])
    for name, seed, _ in base.ORDER:
        role = f"train-{seed}"
        packet, side = inputs.read_case(run, name, role, gate, source, old_gate)
        steps = len(packet["rows"]) // BATCH
        assert steps == base.TOTAL_STEPS[name]
        ctx = direct.context(source, name, old_gate)
        selected = gate["boards"][f"{name}-{role}"]
        shared = initial(source, manifest, name, seed)
        state = torch.load(shared, weights_only=True)
        ordering = inputs.ARMS if seed == DATA.SEEDS[0] else inputs.ARMS[::-1]
        for arm in ordering:
            loc = folder(run, name, seed, arm)
            loc.mkdir()
            head = make(ctx, arm, seed)
            head.load_state_dict(state)
            assert DATA.digest(shared) == qualification["models"][name][f"{seed}-{arm}"]["initial_sha256"]
            optimizer = torch.optim.AdamW(head.parameters(), lr=0.001)
            assert not optimizer.state
            losses, positions = [], []
            begun, start = DATA.files.utc(), time.perf_counter()
            for step in range(1, steps + 1):
                ids, cut, y, paid = batch(packet, side[arm], (step - 1) * BATCH)
                optimizer.zero_grad(set_to_none=True)
                loss = F.cross_entropy(head(ids, cut), y)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"{loc.name} step {step} emitted a nonfinite byte NLL")
                loss.backward()
                optimizer.step()
                losses.append(loss.item())
                positions.append(paid)
                if step == steps // 2:
                    torch.save(head.state_dict(), loc / "half.pt")
            elapsed = time.perf_counter() - start
            observed_steps = sorted({int(item["step"].item()) for item in optimizer.state.values()})
            assert observed_steps == [steps] and sum(positions) == selected["positions"]["with_anchor"]
            torch.save(head.state_dict(), loc / "model.pt")
            DATA.write_arrays(loc / "trace.npz", loss=np.asarray(losses), paid=np.asarray(positions, dtype=np.int32))
            DATA.files.save(loc / "fit.json", dict(initial_sha256=DATA.digest(shared), model_sha256=DATA.digest(loc / "model.pt"),
                            half_sha256=DATA.digest(loc / "half.pt"), trace_sha256=DATA.digest(loc / "trace.npz"),
                            base_packet_sha256=selected["direct_packet_sha256"], side_packet_sha256=selected["file_sha256"],
                            steps=steps, adamw_steps=observed_steps, paid=sum(positions), targets=steps * BATCH,
                            seconds=elapsed, start_utc=begun, at_utc=DATA.files.utc()))
            print(loc.name, steps, sum(positions), round(elapsed, 3), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("qualify", "fit"))
    parser.add_argument("--run", type=Path, default=inputs.RUN)
    args = parser.parse_args()
    generic.prior.HISTORY.configure_cpu()
    torch.use_deterministic_algorithms(True)
    (qualify if args.phase == "qualify" else fit)(args.run)
