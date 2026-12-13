"""Train a matched causal byte head that queries the actual token sequence."""

import argparse
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import generic_window_data as inputs


DATA = inputs.DATA
WIDTH, HEADS, FF = 48, 4, 96
TOTAL_STEPS = {"cifar": 4000, "mnist": 8000}
ORDER = (("cifar", 291171, ("raw", "bpe", "tail")), ("mnist", 291171, ("bpe", "raw", "tail")),
         ("mnist", 291172, ("raw", "bpe", "tail")), ("cifar", 291172, ("bpe", "raw", "tail")))


class TokenQuery(nn.Module):
    def __init__(self, ctx):
        super().__init__()
        pad = inputs.PAD
        words = sorted(ctx.dictionary.words)
        lookup = torch.full((pad + 1,), -1, dtype=torch.int64)
        permitted = [*range(256), *words, pad]
        lookup[permitted] = torch.arange(len(permitted))
        self.register_buffer("lookup", lookup, persistent=False)
        self.register_buffer("span", torch.as_tensor(ctx.widths(), dtype=torch.int64), persistent=False)
        self.register_buffer("rows", torch.as_tensor(ctx.rows, dtype=torch.int64), persistent=False)
        self.register_buffer("cols", torch.as_tensor(ctx.cols, dtype=torch.int64), persistent=False)
        self.register_buffer("channels", torch.as_tensor(ctx.channels, dtype=torch.int64), persistent=False)
        self.token = nn.Embedding(len(permitted), WIDTH, padding_idx=len(permitted) - 1)
        self.lag = nn.Embedding(inputs.WINDOW, WIDTH)
        self.row_delta = nn.Embedding(63, WIDTH)
        self.col_delta = nn.Embedding(63, WIDTH)
        self.channel_delta = nn.Embedding(5, WIDTH)
        self.target_row = nn.Embedding(32, WIDTH)
        self.target_col = nn.Embedding(32, WIDTH)
        self.target_channel = nn.Embedding(3, WIDTH)
        self.key_norm = nn.LayerNorm(WIDTH)
        self.query_norm = nn.LayerNorm(WIDTH)
        self.kv = nn.Linear(WIDTH, WIDTH * 2)
        self.query = nn.Linear(WIDTH, WIDTH)
        self.project = nn.Linear(WIDTH, WIDTH)
        self.ff_norm = nn.LayerNorm(WIDTH)
        self.ff = nn.Sequential(nn.Linear(WIDTH, FF), nn.GELU(), nn.Linear(FF, WIDTH))
        self.output = nn.Linear(WIDTH, 256)
        with torch.no_grad():
            base = self.token.weight[:256]
            scale = base.norm(dim=1).mean()
            for slot, token in enumerate(words, start=256):
                expansion = ctx.dictionary.words[token]
                weights = base[list(expansion)]
                vector = weights[0] if len(expansion) == 1 else F.normalize(weights.mean(0), dim=0) * scale
                self.token.weight[slot].copy_(vector)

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
        anchor = (value[torch.arange(len(cut)), last] + self.target_row(row)
                  + self.target_col(col) + self.target_channel(channel))
        anchor = self.query_norm(anchor)
        keys, values = self.kv(self.key_norm(value + position * 0.5)).chunk(2, dim=-1)
        keys = keys.unflatten(-1, (HEADS, WIDTH // HEADS)).transpose(1, 2).contiguous()
        values = values.unflatten(-1, (HEADS, WIDTH // HEADS)).transpose(1, 2).contiguous()
        query = self.query(anchor).reshape(len(cut), HEADS, 1, WIDTH // HEADS)
        memory = F.scaled_dot_product_attention(query, keys, values, attn_mask=open_slot[:, None, None, :])
        combined = anchor + self.project(memory.reshape(len(cut), WIDTH))
        return self.output(combined + self.ff(self.ff_norm(combined)))


def batch(stream, cuts, labels, offset, *, mask_old=False, padded_width=None):
    whole = stream[offset:offset + inputs.BATCH]
    counts = (whole != inputs.PAD).sum(1)
    width = int(counts.max())
    if len(whole) != inputs.BATCH or np.any(counts < inputs.TAIL):
        raise ValueError("Every fixed batch must contain eight original targets with a complete causal tail")
    packed = whole[:, :width].astype(np.int64)
    if mask_old:
        packed[np.arange(width)[None, :] < (counts - inputs.TAIL)[:, None]] = inputs.PAD
    if padded_width is not None:
        if not width <= padded_width <= inputs.WINDOW:
            raise ValueError("A paired width may only append pure padding to the current batch")
        if padded_width > width:
            packed = np.pad(packed, ((0, 0), (0, padded_width - width)), constant_values=inputs.PAD)
    selected_cuts = cuts[offset:offset + inputs.BATCH]
    selected_labels = labels[offset:offset + inputs.BATCH]
    ids, cut, target = (torch.as_tensor(v, dtype=torch.int64) for v in (packed, selected_cuts, selected_labels))
    return ids, cut, target, ids.numel() + cut.numel()


def initialized(ctx, seed):
    torch.manual_seed(seed)
    return TokenQuery(ctx)


def state_path(run, name, seed):
    return run / f"initial-{name}-{seed}.pt"


@torch.no_grad()
def qualify(run):
    previous, gate = inputs.qualified(run)
    summary = {}
    for name in DATA.DATASETS:
        meta, streams, lengths = inputs.panel(previous, name, "dev")
        ctx = inputs.prior.context(name)
        group_widths = lengths.reshape(-1, inputs.BATCH).max(1)
        offsets = np.unique(group_widths, return_index=True)[1] * inputs.BATCH
        receipts = {}
        for seed in DATA.SEEDS:
            head = initialized(ctx, seed).eval()
            original = state_path(run, name, seed)
            if original.exists():
                raise FileExistsError(original)
            torch.save(head.state_dict(), original)
            seen_shapes = []
            hook = head.kv.register_forward_pre_hook(lambda _, args: seen_shapes.append(list(args[0].shape)))
            worst = 0.0
            count = 0
            for offset in offsets:
                cut, y = meta["cuts"], meta["labels"]
                variants = [batch(streams[arm], cut, y, int(offset)) for arm in inputs.BASE_ARMS]
                raw_masked, bpe_masked = (batch(streams[arm], cut, y, int(offset), mask_old=True)
                                          for arm in ("raw", "bpe"))
                tests = [*variants, raw_masked, bpe_masked]
                logits = [head(ids, chosen_cut) for ids, chosen_cut, _, _ in tests]
                expected = [[inputs.BATCH, sample[0].shape[1], WIDTH] for sample in tests]
                assert seen_shapes == expected
                assert variants[1][3] < variants[0][3] and variants[2][0].shape[1] == inputs.TAIL
                assert variants[0][3] == raw_masked[3] and variants[1][3] == bpe_masked[3]
                for value in logits[-2:]:
                    torch.testing.assert_close(value, logits[2], rtol=0, atol=2e-5)
                    worst = max(worst, float((value - logits[2]).abs().max()))
                seen_shapes.clear()
                count += inputs.BATCH
            hook.remove()
            receipts[str(seed)] = dict(initial_sha256=DATA.digest(original),
                                       trainable=sum(p.numel() for p in head.parameters()),
                                       targets=count, max_mask_vs_tail_logit_error=worst, key_shape_checked=True)
        summary[name] = receipts
        print(name, receipts, flush=True)
    DATA.files.save(run / "qualified.json", dict(inputs_sha256=DATA.digest(run / "inputs.json"),
                    roles=summary, order=ORDER, at_utc=DATA.files.utc()))


def fit(run, *, dataset=None, delta=False):
    previous, gate = inputs.qualified(run)
    admission = DATA.files.read(run / "qualified.json")
    DATA.check_path(run / "inputs.json", admission["inputs_sha256"])
    for name, seed, order in ORDER:
        if dataset is not None and dataset != name:
            continue
        role = f"train-{seed}"
        meta, streams, _ = inputs.panel(previous, name, role)
        steps = len(meta["rows"]) // inputs.BATCH
        if steps != TOTAL_STEPS[name]:
            raise ValueError("The frozen update budget changed")
        ctx = inputs.prior.context(name)
        if delta:
            streams = {"delta": inputs.unmerged(ctx, streams["raw"], meta["cuts"], streams["bpe"])}
            order = ("delta",)
        initial_sha = admission["roles"][name][str(seed)]["initial_sha256"]
        initial = DATA.check_path(state_path(run, name, seed), initial_sha)
        shared = torch.load(initial, weights_only=True)
        for arm in order:
            target = run / f"{name}-{seed}-{arm}"
            target.mkdir()
            head = initialized(ctx, seed)
            head.load_state_dict(shared)
            optimizer = torch.optim.AdamW(head.parameters(), lr=0.001)
            assert not optimizer.state
            losses, bills = [], []
            started, stamp = DATA.files.utc(), time.perf_counter()
            for step in range(1, steps + 1):
                offset = (step - 1) * inputs.BATCH
                ids, cut, y, paid = batch(streams[arm], meta["cuts"], meta["labels"], offset)
                optimizer.zero_grad(set_to_none=True)
                value = F.cross_entropy(head(ids, cut), y)
                if not torch.isfinite(value):
                    raise FloatingPointError(f"{target.name} step {step} has nonfinite NLL")
                value.backward()
                optimizer.step()
                losses.append(value.item())
                bills.append(paid)
                if step == steps // 2:
                    torch.save(head.state_dict(), target / "half.pt")
            duration = time.perf_counter() - stamp
            expected = gate["roles"][f"{name}-{role}"]["costs"]["raw" if delta else arm]["paid"]
            updates = {int(item["step"].item()) for item in optimizer.state.values()}
            assert sum(bills) == expected and updates == {steps}
            torch.save(head.state_dict(), target / "model.pt")
            DATA.write_arrays(target / "trace.npz", loss=np.asarray(losses), paid=np.asarray(bills, dtype=np.int32))
            DATA.files.save(target / "fit.json", dict(initial_sha256=initial_sha, model_sha256=DATA.digest(target / "model.pt"),
                            half_sha256=DATA.digest(target / "half.pt"), trace_sha256=DATA.digest(target / "trace.npz"),
                            role_sha256=gate["roles"][f"{name}-{role}"]["archive_sha256"],
                            steps=steps, adamw_steps=sorted(updates), paid=sum(bills), seconds=duration, start_utc=started,
                            targets=steps * inputs.BATCH, at_utc=DATA.files.utc()))
            print(target.name, steps, round(duration, 2), sum(bills), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("qualify", "fit"))
    parser.add_argument("--run", type=Path, default=inputs.RUN)
    parser.add_argument("--dataset", choices=DATA.DATASETS)
    parser.add_argument("--delta", action="store_true")
    args = parser.parse_args()
    inputs.prior.HISTORY.configure_cpu()
    torch.use_deterministic_algorithms(True)
    if args.phase == "qualify":
        qualify(args.run)
    else:
        fit(args.run, dataset=args.dataset, delta=args.delta)


if __name__ == "__main__":
    main()
