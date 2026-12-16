import torch
from torch import Tensor

from .generate import LanguageModel, validate_prompt
from .sampling import GenerationConfig, probabilities, sample


@torch.inference_mode()
def speculative_sampling(
    target: LanguageModel,
    draft: LanguageModel,
    input_ids: Tensor,
    config: GenerationConfig = GenerationConfig(),
    lookahead: int = 4,
) -> Tensor:
    """Decode one prompt with two eval-mode models sharing a vocabulary and device."""
    validate_prompt(input_ids)
    if input_ids.size(0) != 1:
        raise ValueError("Expected one nonempty prompt of shape (1, length)")
    if lookahead < 1:
        raise ValueError("lookahead must be positive")

    end = input_ids.size(1) + config.max_new_tokens
    while input_ids.size(1) < end:
        prefix = input_ids[:, -target.context_length :]
        # Reserve one output for the target. Never verify across a context shift.
        count = min(lookahead, end - input_ids.size(1) - 1, target.context_length - prefix.size(1))
        proposals = input_ids
        draft_probs = []
        for _ in range(count):
            logits = draft(proposals[:, -draft.context_length :])
            p = probabilities(logits[0, -1], config)
            draft_probs.append(p)
            token = torch.multinomial(p, 1)
            proposals = torch.cat((proposals, token.view(1, 1)), dim=1)

        # Verify all proposals and compute the bonus prediction in one target pass.
        logits = target(proposals[:, -target.context_length :])[0, -count - 1 :]
        for i, p in enumerate(draft_probs):
            token = proposals[0, -count + i]
            q = probabilities(logits[i], config)
            if torch.rand((), device=p.device) * p[token] < q[token]:
                input_ids = torch.cat((input_ids, token.view(1, 1)), dim=1)
            else:
                # Multinomial normalizes the positive residual for us.
                replacement = torch.multinomial((q - p).clamp_min(0), 1)
                input_ids = torch.cat((input_ids, replacement.view(1, 1)), dim=1)
                break
        else:
            bonus = sample(logits[-1:], config)
            input_ids = torch.cat((input_ids, bonus), dim=1)
    return input_ids
