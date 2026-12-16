# Copyright 2025 Xiangzhuang Shen
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
# Copyright 2023-2024 Sebastian Raschka

import torch
from torch import Tensor

from toyllm.models.gpt2 import GPTModel, MultiHeadAttention, TransformerBlock

from .generate import validate_prompt
from .sampling import GenerationConfig, sample


class KVCache:
    """One layer's keys and values for a single generation request."""

    def __init__(self, capacity: int) -> None:
        self.capacity = capacity
        self.size = 0
        self.keys: Tensor
        self.values: Tensor

    def update(self, keys: Tensor, values: Tensor) -> tuple[Tensor, Tensor]:
        end = self.size + keys.size(2)
        if end > self.capacity:
            raise ValueError("KV cache capacity exceeded")
        if self.size == 0:
            batch, heads, _, dim = keys.shape
            shape = (batch, heads, self.capacity, dim)
            self.keys = keys.new_empty(shape)
            self.values = values.new_empty(shape)
        self.keys[:, :, self.size : end] = keys
        self.values[:, :, self.size : end] = values
        self.size = end
        return self.keys[:, :, :end], self.values[:, :, :end]


def cached_attention(att: MultiHeadAttention, x: Tensor, cache: KVCache) -> Tensor:
    batch, length, dim = x.shape
    shape = (batch, length, att.n_heads, att.head_dim)
    queries = att.W_query(x).view(shape).transpose(1, 2)
    keys = att.W_key(x).view(shape).transpose(1, 2)
    values = att.W_value(x).view(shape).transpose(1, 2)

    # Only new tokens issue queries. Each query can see the entire earlier prefix.
    start = cache.size
    keys, values = cache.update(keys, values)
    scores = queries @ keys.transpose(-2, -1)
    mask = att.mask[start : cache.size, : cache.size].bool()
    scores.masked_fill_(mask, -torch.inf)
    weights = torch.softmax(scores / att.head_dim**0.5, dim=-1)
    context = (weights @ values).transpose(1, 2).reshape(batch, length, dim)
    return att.out_proj(context)


@torch.inference_mode()
def cached_forward(model: GPTModel, input_ids: Tensor, caches: list[KVCache]) -> Tensor:
    """Run GPT-2 in eval mode on just the new part of the sequence."""
    start = caches[0].size
    positions = torch.arange(start, start + input_ids.size(1), device=input_ids.device)
    x = model.tok_emb(input_ids) + model.pos_emb(positions)
    for block, cache in zip(model.trf_blocks, caches, strict=True):
        if not isinstance(block, TransformerBlock):
            raise TypeError("Expected a GPT-2 transformer block")
        x = x + cached_attention(block.att, block.norm1(x), cache)
        x = x + block.ff(block.norm2(x))
    return model.out_head(model.final_norm(x))


@torch.inference_mode()
def generate_with_kv_cache(model: GPTModel, input_ids: Tensor, config: GenerationConfig = GenerationConfig()) -> Tensor:
    """Prefill the prompt once, then process one token per step."""
    validate_prompt(input_ids)
    capacity = model.config.ctx_len
    caches = [KVCache(capacity) for _ in model.trf_blocks]
    new_ids = input_ids[:, -capacity:]
    for _ in range(config.max_new_tokens):
        # GPT-2 uses absolute positions. Recompute the window when positions shift.
        if caches[0].size == capacity:
            caches = [KVCache(capacity) for _ in model.trf_blocks]
            new_ids = input_ids[:, -capacity:]
        logits = cached_forward(model, new_ids, caches)
        new_ids = sample(logits[:, -1], config)
        input_ids = torch.cat((input_ids, new_ids), dim=1)
    return input_ids
