"""Read one visible byte from a real BPE word and enrich that existing word."""

import numpy as np
import torch
from torch.nn import functional as F

import generic_window_head as base
import raw_bpe_factor_data as direct
import span_hint_data as span


class WordTapQuery(base.TokenQuery):
    def __init__(self, ctx, arm, *, inject=True):
        super().__init__(ctx)
        addresses = span.public_coordinates(ctx)[arm]
        words = direct.exact_words(ctx.dictionary)
        table = np.zeros((self.token.num_embeddings, max(map(len, words.values()))), dtype=np.uint8)
        for token, word in words.items():
            assert int(self.span[token]) == len(word)
            table[int(self.lookup[token]), :len(word)] = np.frombuffer(word, dtype=np.uint8)
        self.register_buffer("read_address", torch.from_numpy(addresses), persistent=False)
        self.register_buffer("expansion", torch.from_numpy(table), persistent=False)
        self.inject = inject

    def read_byte(self, symbols, widths, endpoint, live, cut):
        starts = endpoint + 1 - widths
        address = self.read_address[cut, None]
        covers = live & (address >= 0) & (starts <= address) & (address <= endpoint)
        rows = torch.arange(len(cut))
        owner = covers.to(torch.uint8).argmax(1)
        available = covers[rows, owner]
        offset = (address[:, 0] - starts[rows, owner]).masked_fill(~available, 0)
        literal = self.expansion[symbols[rows, owner], offset].long()
        return rows, owner, offset, literal, available

    def forward(self, ids, cut):
        opened = ids != direct.PAD
        spans = self.span[ids]
        lag = spans.sum(1, keepdim=True) - spans.cumsum(1)
        endpoint = (cut[:, None] - lag - 1).clamp_min(0)
        row, col, channel = self.rows[cut], self.cols[cut], self.channels[cut]
        ordinals = self.lookup[ids]
        value = self.token(ordinals)
        if self.inject:
            at, owner, _, literal, active = self.read_byte(ordinals, spans, endpoint, opened, cut)
            # Reuse the literal rows of the same embedding table. Only the selected early word changes.
            addition = self.token(literal).masked_fill(~active[:, None], 0.)
            value.index_put_((at, owner), value[at, owner] + addition)
        position = (self.lag(lag.clamp(0, direct.WINDOW - 1))
                    + self.row_delta(row[:, None] - self.rows[endpoint] + 31)
                    + self.col_delta(col[:, None] - self.cols[endpoint] + 31)
                    + self.channel_delta(channel[:, None] - self.channels[endpoint] + 2))
        last = torch.where(opened, torch.arange(ids.shape[1]), 0).amax(1)
        anchor = self.query_norm(value[torch.arange(len(cut)), last] + self.target_row(row)
                                 + self.target_col(col) + self.target_channel(channel))
        keys, values = self.kv(self.key_norm(value + position * 0.5)).chunk(2, dim=-1)
        keys = keys.unflatten(-1, (base.HEADS, base.WIDTH // base.HEADS)).transpose(1, 2).contiguous()
        values = values.unflatten(-1, (base.HEADS, base.WIDTH // base.HEADS)).transpose(1, 2).contiguous()
        query = self.query(anchor).reshape(len(cut), base.HEADS, 1, base.WIDTH // base.HEADS)
        memory = F.scaled_dot_product_attention(query, keys, values, attn_mask=opened[:, None, None, :])
        combined = anchor + self.project(memory.reshape(len(cut), base.WIDTH))
        return self.output(combined + self.ff(self.ff_norm(combined)))


def make(ctx, arm, seed, *, inject=True):
    torch.manual_seed(seed)
    return WordTapQuery(ctx, arm, inject=inject)
