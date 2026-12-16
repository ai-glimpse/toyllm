import pytest
import torch

from toyllm.models.gpt2 import GPTModel, GPTModelConfig


@pytest.fixture
def model() -> GPTModel:
    torch.manual_seed(42)
    return GPTModel(GPTModelConfig("tiny", 16, 2, 2, vocab_size=32, ctx_len=8)).eval()
