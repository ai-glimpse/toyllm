# Copyright 2024 Xiangzhuang Shen
# Copyright 2023-2024 Sebastian Raschka
# SPDX-License-Identifier: Apache-2.0


from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Self

import tiktoken
import torch
from torch import Tensor, nn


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


class MultiHeadAttention(nn.Module):
    def __init__(self, cfg: GPTModelConfig) -> None:
        super().__init__()
        if cfg.n_heads <= 0 or cfg.emb_dim % cfg.n_heads:
            raise ValueError("emb_dim must be divisible by a positive n_heads")

        self.n_heads = cfg.n_heads
        self.head_dim = cfg.emb_dim // cfg.n_heads
        self.W_query = nn.Linear(cfg.emb_dim, cfg.emb_dim, bias=cfg.qkv_bias)
        self.W_key = nn.Linear(cfg.emb_dim, cfg.emb_dim, bias=cfg.qkv_bias)
        self.W_value = nn.Linear(cfg.emb_dim, cfg.emb_dim, bias=cfg.qkv_bias)
        self.out_proj = nn.Linear(cfg.emb_dim, cfg.emb_dim)
        self.dropout = nn.Dropout(cfg.drop_rate)
        self.mask: Tensor
        self.register_buffer("mask", torch.triu(torch.ones(cfg.ctx_len, cfg.ctx_len), diagonal=1))

    def forward(self, x: Tensor) -> Tensor:
        batch, seq_len, dim = x.shape
        # Split each projection into (batch, heads, tokens, head_dim).
        shape = (batch, seq_len, self.n_heads, self.head_dim)
        q = self.W_query(x).view(shape).transpose(1, 2)
        k = self.W_key(x).view(shape).transpose(1, 2)
        v = self.W_value(x).view(shape).transpose(1, 2)

        # Row i can only attend to positions 0 through i.
        scores = q @ k.transpose(-2, -1)
        scores.masked_fill_(self.mask[:seq_len, :seq_len].bool(), -torch.inf)
        weights = torch.softmax(scores / self.head_dim**0.5, dim=-1)
        context = (self.dropout(weights) @ v).transpose(1, 2).reshape(batch, seq_len, dim)
        return self.out_proj(context)


class LayerNorm(nn.Module):
    def __init__(self, emb_dim: int) -> None:
        super().__init__()
        self.eps = 1e-5
        self.scale = nn.Parameter(torch.ones(emb_dim))
        self.shift = nn.Parameter(torch.zeros(emb_dim))

    def forward(self, x: Tensor) -> Tensor:
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, keepdim=True, unbiased=False)
        norm_x = (x - mean) / torch.sqrt(var + self.eps)
        return self.scale * norm_x + self.shift


class GELU(nn.Module):
    def forward(self, x: Tensor) -> Tensor:
        return 0.5 * x * (1 + torch.tanh(torch.sqrt(torch.tensor(2.0 / torch.pi)) * (x + 0.044715 * torch.pow(x, 3))))


class FeedForward(nn.Module):
    def __init__(self, cfg: GPTModelConfig) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(cfg.emb_dim, 4 * cfg.emb_dim),
            GELU(),
            nn.Linear(4 * cfg.emb_dim, cfg.emb_dim),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.layers(x)


class TransformerBlock(nn.Module):
    def __init__(self, cfg: GPTModelConfig) -> None:
        super().__init__()
        self.att = MultiHeadAttention(cfg)
        self.ff = FeedForward(cfg)
        self.norm1 = LayerNorm(cfg.emb_dim)
        self.norm2 = LayerNorm(cfg.emb_dim)
        self.drop_resid = nn.Dropout(cfg.drop_rate)

    def forward(self, x: Tensor) -> Tensor:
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

    def forward(self, input_ids: Tensor) -> Tensor:
        """Map (batch, tokens) to logits of shape (batch, tokens, vocabulary)."""
        positions = torch.arange(input_ids.size(1), device=input_ids.device)
        # Each sequence in the batch shares the same absolute positions.
        x = self.tok_emb(input_ids) + self.pos_emb(positions)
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
