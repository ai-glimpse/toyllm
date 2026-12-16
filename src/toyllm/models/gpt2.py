# Copyright 2024 Xiangzhuang Shen
# Copyright 2023-2024 Sebastian Raschka
# SPDX-License-Identifier: Apache-2.0


from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Self

import jaxtyping
import tiktoken
import torch
from torch import nn


def get_gpt2_tokenizer() -> tiktoken.Encoding:
    return tiktoken.get_encoding("gpt2")


class GPTModelSize(StrEnum):
    SMALL = "124M"
    MEDIUM = "355M"
    LARGE = "774M"
    XLARGE = "1558M"


@dataclass(frozen=True)
class GPTModelConfig:
    name: str
    emb_dim: int
    n_heads: int
    n_layers: int
    vocab_size: int = 50257
    ctx_len: int = 1024
    drop_rate: float = 0.0
    qkv_bias: bool = True


CONFIGS = {
    GPTModelSize.SMALL: GPTModelConfig("gpt_124m", 768, 12, 12),
    GPTModelSize.MEDIUM: GPTModelConfig("gpt_355m", 1024, 16, 24),
    GPTModelSize.LARGE: GPTModelConfig("gpt_774m", 1280, 20, 36),
    GPTModelSize.XLARGE: GPTModelConfig("gpt_1558m", 1600, 25, 48),
}


type GPTInputType = jaxtyping.Int[torch.Tensor, "batch_size num_tokens"]
type GPTInnerType = jaxtyping.Float[torch.Tensor, "batch_size num_tokens emb_dim"]
type GPTOutputType = jaxtyping.Float[torch.Tensor, "batch_size num_tokens vocab_size"]


class MultiHeadAttention(nn.Module):
    def __init__(
        self,
        d_in: int,
        d_out: int,
        ctx_len: int,
        dropout_rate: float,
        n_heads: int,
        qkv_bias: bool = False,
    ) -> None:
        super().__init__()
        if d_out % n_heads != 0:
            error_message = "d_out must be divisible by num_heads"
            raise ValueError(error_message)

        self.d_out = d_out
        self.n_heads = n_heads
        self.head_dim = d_out // n_heads  # Reduce the projection dim to match desired output dim

        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)  # Query Weight
        self.W_key = nn.Linear(d_in, d_out, bias=qkv_bias)  # Key Weight
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)  # Value Weight
        self.out_proj = nn.Linear(d_out, d_out)  # Linear layer to combine head outputs
        self.dropout = nn.Dropout(dropout_rate)
        self.mask: torch.Tensor
        self.register_buffer("mask", torch.triu(torch.ones(ctx_len, ctx_len), diagonal=1))

    def forward(self, x: GPTInnerType) -> GPTInnerType:
        batch_size, num_tokens, _d_in = x.shape

        # (batch_size, num_tokens, d_in) -> (batch_size, num_tokens, d_out)
        keys = self.W_key(x)
        queries = self.W_query(x)
        values = self.W_value(x)

        # We implicitly split the matrix by adding a `num_heads` dimension
        # Unroll last dim: (batch_size, num_tokens, d_out) -> (batch_size, num_tokens, num_heads, head_dim)
        keys = keys.view(batch_size, num_tokens, self.n_heads, self.head_dim)
        values = values.view(batch_size, num_tokens, self.n_heads, self.head_dim)
        queries = queries.view(batch_size, num_tokens, self.n_heads, self.head_dim)

        # Transpose: (batch_size, num_tokens, num_heads, head_dim) -> (batch_size, num_heads, num_tokens, head_dim)
        keys = keys.transpose(1, 2)
        queries = queries.transpose(1, 2)
        values = values.transpose(1, 2)

        # Compute scaled dot-product attention (aka self-attention) with a causal mask
        # attn_scores shape: (batch_size, num_heads, num_tokens, num_tokens)
        attn_scores = queries @ keys.transpose(2, 3)  # Dot product for each head

        # Original mask truncated to the number of tokens and converted to boolean
        mask_bool = self.mask[:num_tokens, :num_tokens].bool()

        # Use the mask to fill attention scores
        attn_scores.masked_fill_(mask_bool, -torch.inf)

        attn_weights = torch.softmax(attn_scores / keys.shape[-1] ** 0.5, dim=-1)
        attn_weights = self.dropout(attn_weights)

        # Move heads next to their features before flattening them.
        context_vec = (attn_weights @ values).transpose(1, 2)

        # Combine heads, where self.d_out = self.num_heads * self.head_dim
        context_vec = context_vec.contiguous().view(batch_size, num_tokens, self.d_out)
        return self.out_proj(context_vec)


class LayerNorm(nn.Module):
    def __init__(self, emb_dim: int) -> None:
        super().__init__()
        self.eps = 1e-5
        self.scale = nn.Parameter(torch.ones(emb_dim))
        self.shift = nn.Parameter(torch.zeros(emb_dim))

    def forward(self, x: GPTInnerType) -> GPTInnerType:
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, keepdim=True, unbiased=False)
        norm_x = (x - mean) / torch.sqrt(var + self.eps)
        return self.scale * norm_x + self.shift


class GELU(nn.Module):
    def __init__(self) -> None:
        super().__init__()

    def forward(self, x: GPTInnerType) -> GPTInnerType:
        return 0.5 * x * (1 + torch.tanh(torch.sqrt(torch.tensor(2.0 / torch.pi)) * (x + 0.044715 * torch.pow(x, 3))))


class FeedForward(nn.Module):
    def __init__(self, cfg: GPTModelConfig) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(cfg.emb_dim, 4 * cfg.emb_dim),
            GELU(),
            nn.Linear(4 * cfg.emb_dim, cfg.emb_dim),
        )

    def forward(self, x: GPTInnerType) -> GPTInnerType:
        return self.layers(x)


class TransformerBlock(nn.Module):
    def __init__(self, cfg: GPTModelConfig) -> None:
        super().__init__()
        self.att = MultiHeadAttention(
            d_in=cfg.emb_dim,
            d_out=cfg.emb_dim,
            ctx_len=cfg.ctx_len,
            n_heads=cfg.n_heads,
            dropout_rate=cfg.drop_rate,
            qkv_bias=cfg.qkv_bias,
        )
        self.ff = FeedForward(cfg)
        self.norm1 = LayerNorm(cfg.emb_dim)
        self.norm2 = LayerNorm(cfg.emb_dim)
        self.drop_resid = nn.Dropout(cfg.drop_rate)

    def forward(self, x: GPTInnerType) -> GPTInnerType:
        x = x + self.drop_resid(self.att(self.norm1(x)))
        return x + self.drop_resid(self.ff(self.norm2(x)))


class GPTModel(nn.Module):
    def __init__(self, config: GPTModelConfig | GPTModelSize = GPTModelSize.SMALL) -> None:
        super().__init__()
        self.config = config if isinstance(config, GPTModelConfig) else CONFIGS[config]
        self.tok_emb = nn.Embedding(self.config.vocab_size, self.config.emb_dim)
        self.pos_emb = nn.Embedding(self.config.ctx_len, self.config.emb_dim)
        self.drop_emb = nn.Dropout(self.config.drop_rate)

        self.trf_blocks = nn.Sequential(*[TransformerBlock(self.config) for _ in range(self.config.n_layers)])

        self.final_norm = LayerNorm(self.config.emb_dim)
        self.out_head = nn.Linear(self.config.emb_dim, self.config.vocab_size, bias=False)

    def forward(self, input_vocab_indexes: GPTInputType) -> GPTOutputType:
        positions = torch.arange(input_vocab_indexes.size(1), device=input_vocab_indexes.device)
        # Each sequence in the batch shares the same absolute positions.
        x = self.tok_emb(input_vocab_indexes) + self.pos_emb(positions)
        x = self.drop_emb(x)
        x = self.trf_blocks(x)
        return self.out_head(self.final_norm(x))

    @property
    def context_length(self) -> int:
        return self.config.ctx_len

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    def checkpoint(self, path: str | Path | None) -> Path:
        return Path(path) if path is not None else Path("models") / f"{self.config.name}.pt"

    def save(self, path: str | Path | None = None) -> None:
        checkpoint = self.checkpoint(path)
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.state_dict(), checkpoint)

    def load(self, path: str | Path | None = None) -> Self:
        self.load_state_dict(torch.load(self.checkpoint(path), weights_only=True, map_location=self.device))
        return self
