import pytest
import torch
from torch import Tensor

from toyllm.inference.generate import generate
from toyllm.inference.sampling import GenerationConfig
from toyllm.inference.speculative import speculative_sampling
from toyllm.models.gpt2 import GPTModel


@pytest.mark.parametrize("count", [1, 3, 5, 12])
def test_all_accept(model: GPTModel, count: int) -> None:
    ids = torch.tensor([[1, 2]])
    config = GenerationConfig(count)
    assert torch.equal(speculative_sampling(model, model, ids, config), generate(model, ids, config))


class FixedModel:
    context_length = 16

    def __init__(self, token: int) -> None:
        self.token = token

    def __call__(self, input_ids: Tensor) -> Tensor:
        logits = torch.full((*input_ids.shape, 4), -torch.inf)
        logits[..., self.token] = 0
        return logits


def test_reject_and_resample() -> None:
    config = GenerationConfig(6, temperature=1)
    ids = speculative_sampling(FixedModel(1), FixedModel(2), torch.tensor([[0]]), config)
    assert ids.tolist() == [[0, 1, 1, 1, 1, 1, 1]]


class TransitionModel:
    context_length = 16

    def __init__(self, transitions: Tensor) -> None:
        self.logits = transitions.log()

    def __call__(self, input_ids: Tensor) -> Tensor:
        return self.logits[input_ids]


def test_accept_prefix_then_reject() -> None:
    # Both predict 1 first. The draft repeats 1 but the target then alternates 2 and 1.
    target = TransitionModel(torch.tensor([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]]))
    draft = TransitionModel(torch.tensor([[0.0, 1.0, 0.0]]).expand(3, -1))
    ids = speculative_sampling(target, draft, torch.tensor([[0]]), GenerationConfig(5, temperature=1))
    assert ids.tolist() == [[0, 1, 2, 1, 2, 1]]


def test_speculative_distribution() -> None:
    torch.manual_seed(42)
    expected = torch.tensor([0.1, 0.3, 0.6])
    target = TransitionModel(expected.expand(3, -1))
    draft = TransitionModel(torch.tensor([0.7, 0.2, 0.1]).expand(3, -1))
    prompt = torch.tensor([[0]])
    config = GenerationConfig(2, temperature=1)
    # Only count the first prediction, which always goes through verification.
    draws = torch.stack([speculative_sampling(target, draft, prompt, config)[0, 1] for _ in range(4096)])
    frequencies = torch.bincount(draws, minlength=3) / draws.numel()
    torch.testing.assert_close(frequencies, expected, atol=0.04, rtol=0)
