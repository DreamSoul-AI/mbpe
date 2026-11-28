"""Frozen PyTorch inference for OpenAI distribution_augmentation c10_15m."""
from hashlib import sha256
from math import log
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


WEIGHT_SHA = "c7e5a06c643ee4ea8b366a07271fe41882718dfe302148990e8670722af30e69"
BLOCK = 96


def original_attention_masks(endpoints, include_first_byte=True, preserve_key_count=False):
    """Map native edges from each query endpoint to the observed key spans."""
    coordinates = endpoints[0]
    delta = coordinates[:, None] - coordinates
    causal = delta >= 0
    local = causal & (delta < BLOCK)
    strided = causal & (delta.remainder(BLOCK) == 0)
    merged = coordinates.diff(prepend=coordinates[:1]) == 2
    if include_first_byte:
        # A two-byte token owns its endpoint and the immediately preceding coordinate.
        strided |= causal & merged & ((delta + 1).remainder(BLOCK) == 0)
    if preserve_key_count:
        # Two visible native keys with tied K/V have the mass of one logit plus log(2).
        doubled = local & merged & (delta + 1 < BLOCK)
        local = (doubled.to(torch.float32) * log(2)).masked_fill(~local, -torch.inf)
    return local, strided


def attention(q, k, v, strided, reference):
    length = q.shape[-2]
    if reference:
        positions = torch.arange(length, device=q.device)
        delta = positions[:, None] - positions
        spacing = delta.remainder(BLOCK) == 0 if strided else delta < BLOCK
        return F.scaled_dot_product_attention(q, k, v, (delta >= 0) & spacing)

    padding = (-length) % BLOCK
    # Equal Q/K/V head widths let CUDA use fused attention when supported.
    q, k = (F.pad(x, (0, 64, 0, padding)) for x in (q, k))
    v = F.pad(v, (0, 0, 0, padding))
    if strided:
        group = lambda x: x.unflatten(-2, (-1, BLOCK)).transpose(-3, -2)
        q, k, v = (group(x).flatten(0, 2) for x in (q, k, v))
        result = F.scaled_dot_product_attention(q[:, None], k[:, None], v[:, None],
                                               is_causal=True, scale=0.125)
        return result.reshape(1, 2, BLOCK, -1, 128).transpose(2, 3).flatten(2, 3)[..., :length, :]

    q, k, v = (x.unflatten(-2, (-1, BLOCK)) for x in (q, k, v))
    k, v = (torch.cat((F.pad(x[:, :, :-1], (0, 0, 0, 0, 1, 0)), x), dim=-2) for x in (k, v))
    positions = torch.arange(BLOCK, device=q.device)
    delta = BLOCK + positions[:, None] - torch.arange(2 * BLOCK, device=q.device)
    prior = (delta >= 0) & (delta < BLOCK)
    first = F.scaled_dot_product_attention(q[:, :, 0], k[:, :, 0, BLOCK:], v[:, :, 0, BLOCK:],
                                          is_causal=True, scale=0.125)
    if q.shape[2] == 1:
        return first[..., :length, :]
    rest = F.scaled_dot_product_attention(q[:, :, 1:].flatten(0, 2)[:, None],
                                         k[:, :, 1:].flatten(0, 2)[:, None],
                                         v[:, :, 1:].flatten(0, 2)[:, None], prior, scale=0.125)
    return torch.cat((first[:, :, None], rest.reshape(1, 2, -1, BLOCK, 128)),
                     dim=2).flatten(2, 3)[..., :length, :]


class SparseCifar(nn.Module):
    def __init__(self, checkpoint, device):
        super().__init__()
        self.weights = {}
        with np.load(checkpoint, allow_pickle=False) as archive:
            shapes = {"we": (256, 256), "sos_token/sos": (1, 1, 256),
                      "gen_logits/logits_proj": (256, 256)}
            shapes.update({f"pos_emb_{axis}": (size, 256) for axis, size in enumerate((32, 32, 3))})
            for name in ["final_norm", *(f"h{i}/{norm}" for i in range(32) for norm in ("attn_input", "mlp"))]:
                shapes.update({f"{name}/{suffix}": (256,) for suffix in ("g", "b")})
            for index in range(32):
                for name, width_in, width_out in (
                    ("q_proj", 256, 128), ("k_proj", 256, 128), ("v_proj", 256, 256),
                    ("post_proj", 256, 256), ("mlp_proj1", 256, 512), ("mlp_proj2", 512, 256),
                ):
                    shapes[f"h{index}/{name}/w"] = (width_in, width_out)
                    shapes[f"h{index}/{name}/b"] = (width_out,)
            for name, shape in shapes.items():
                values = archive[f"model/{name}/Ema/ema:0"]
                if values.shape != shape or not np.isfinite(values).all():
                    raise ValueError(f"Unexpected checkpoint tensor {name}")
                self.weights[name] = torch.from_numpy(values).to(device=device, dtype=torch.float32)
            self.checkpoint_validation_nats = float(archive["best_val_loss:0"])

    def positions(self, indices):
        row, column, channel = indices // 96, indices // 3 % 32, indices % 3
        return sum(self.weights[f"pos_emb_{axis}"][coord]
                   for axis, coord in enumerate((row, column, channel)))

    def backbone(self, h, reference=False, masks=(None, None), coordinate_shift=None):
        def linear(name, x):
            return x @ self.weights[f"{name}/w"] + self.weights[f"{name}/b"]

        def norm(name, x, eps=1e-5):
            return F.layer_norm(x, (256,), self.weights[f"{name}/g"], self.weights[f"{name}/b"], eps)

        for index in range(32):
            prefix = f"h{index}/"
            state = norm(prefix + "attn_input", h)
            strided = index % 4 == 0
            kv_state = state
            if coordinate_shift is not None and index < 8 and not strided:
                merged, position_delta = coordinate_shift
                source = norm(prefix + "attn_input", h[:, merged] + position_delta)
                # Averaging before the affine projections keeps just one K/V slot.
                kv_state = state.clone()
                kv_state[:, merged] = (state[:, merged] + source) / 2
            q, k, v = (linear(prefix + name, inputs).unflatten(-1, (2, -1)).transpose(1, 2)
                       for name, inputs in (("q_proj", state), ("k_proj", kv_state), ("v_proj", kv_state)))
            mask = masks[strided]
            attended = (attention(q, k, v, strided, reference) if mask is None
                        else F.scaled_dot_product_attention(q, k, v, mask))
            h = h + linear(prefix + "post_proj", attended.transpose(1, 2).flatten(2))
            inner = linear(prefix + "mlp_proj1", norm(prefix + "mlp", h))
            h = h + linear(prefix + "mlp_proj2", inner * torch.sigmoid(1.702 * inner))
        return norm("final_norm", h, 1e-6) @ self.weights["gen_logits/logits_proj"]

    def native(self, raw, reference=False):
        ids = torch.from_numpy(np.frombuffer(raw, dtype=np.uint8).copy()).long().to(self.weights["we"].device)
        h = self.weights["we"][ids[:-1]] + self.positions(torch.arange(len(ids) - 1, device=ids.device))
        return self.backbone(torch.cat((self.weights["sos_token/sos"], h[None]), dim=1), reference)[0]

    def forward(self, embeddings, endpoints, topology="compressed"):
        h = embeddings[:, 1:] + self.positions(endpoints[:, 1:] - 1)
        masks = (None, None)
        coordinate_shift = None
        if topology != "compressed":
            local, strided = original_attention_masks(
                endpoints, topology != "original-endpoint", topology == "original-key-count")
            masks = (None if topology == "original-strided" else local,
                     None if topology == "original-local" else strided)
        if topology == "original-coordinate-pair":
            coordinates = endpoints[0]
            merged = torch.where(coordinates.diff(prepend=coordinates[:1]) == 2)[0]
            if merged.numel():
                end = coordinates[merged]
                coordinate_shift = merged, self.positions(end - 2) - self.positions(end - 1)
        return self.backbone(torch.cat((embeddings[:, :1], h), dim=1), masks=masks,
                             coordinate_shift=coordinate_shift)


def load(checkpoint, device):
    with Path(checkpoint).open("rb") as source:
        if sha256_file(source) != WEIGHT_SHA:
            raise ValueError("Checkpoint does not match the recorded OpenAI release")
    model = SparseCifar(checkpoint, device)
    provenance = {
        "checkpoint_sha256": WEIGHT_SHA,
        "official_code_commit": "eb3a14b974318eeb4535641fcbeae485bb27c128",
        "checkpoint_best_validation_nats": model.checkpoint_validation_nats,
        "weight_variant": "EMA",
        "device": device,
        "dtype": "float32",
        "sparse_mask": "local 96 / stride 96 on model positions",
    }
    return (model, model.native, model, model.weights["we"],
            model.weights["sos_token/sos"][0, 0], provenance)


def sha256_file(source):
    digest = sha256()
    for block in iter(lambda: source.read(1024 * 1024), b""):
        digest.update(block)
    return digest.hexdigest()
