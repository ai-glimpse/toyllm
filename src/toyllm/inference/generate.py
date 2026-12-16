from typing import Protocol

import torch
from torch import Tensor

from .sampling import GenerationConfig, sample


class LanguageModel(Protocol):
    @property
    def context_length(self) -> int: ...

    def __call__(self, input_ids: Tensor) -> Tensor:
        """Return logits shaped (batch, tokens, vocabulary)."""
        ...


def validate_prompt(input_ids: Tensor) -> None:
    if input_ids.ndim != 2 or input_ids.numel() == 0:  # noqa: PLR2004
        raise ValueError("Expected nonempty input_ids of shape (batch, length)")


@torch.inference_mode()
def generate(model: LanguageModel, input_ids: Tensor, config: GenerationConfig = GenerationConfig()) -> Tensor:
    """Append tokens to a batch of prompts using a sliding context window."""
    validate_prompt(input_ids)
    for _ in range(config.max_new_tokens):
        context = input_ids[:, -model.context_length :]
        logits = model(context)
        next_token = sample(logits[:, -1], config)
        input_ids = torch.cat((input_ids, next_token), dim=1)
    return input_ids
