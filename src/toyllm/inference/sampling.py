from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(frozen=True)
class GenerationConfig:
    max_new_tokens: int = 40
    top_k: int | None = None
    temperature: float = 0.0

    def __post_init__(self) -> None:
        if self.max_new_tokens <= 0:
            raise ValueError("max_new_tokens must be positive")
        if self.top_k is not None and self.top_k <= 0:
            raise ValueError("top_k must be positive")
        if not 0 <= self.temperature < float("inf"):
            raise ValueError("temperature must be finite and nonnegative")


def top_k_filter(logits: Tensor, top_k: int) -> Tensor:
    """Keep the k largest logits per row, including ties at the cutoff."""
    cutoff = logits.topk(min(top_k, logits.size(-1))).values[..., -1:]
    return logits.masked_fill(logits < cutoff, -torch.inf)


def probabilities(logits: Tensor, config: GenerationConfig) -> Tensor:
    if config.temperature == 0:
        return torch.zeros_like(logits).scatter_(-1, logits.argmax(-1, keepdim=True), 1)
    if config.top_k is not None:
        logits = top_k_filter(logits, config.top_k)
    # Center before division so even a very cold distribution has a finite maximum.
    if logits.dtype in (torch.float16, torch.bfloat16):
        logits = logits.float()
    centered = logits - logits.amax(dim=-1, keepdim=True)
    temperature = max(config.temperature, torch.finfo(logits.dtype).tiny)
    return torch.softmax(centered / temperature, dim=-1)


def sample(logits: Tensor, config: GenerationConfig) -> Tensor:
    if config.temperature == 0:
        return logits.argmax(dim=-1, keepdim=True)
    return torch.multinomial(probabilities(logits, config), num_samples=1)
