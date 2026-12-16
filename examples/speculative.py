import argparse
from time import perf_counter

import torch

from toyllm.inference.sampling import GenerationConfig
from toyllm.inference.speculative import speculative_sampling
from toyllm.models.gpt2 import GPTModel, GPTModelSize, get_gpt2_tokenizer


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompt", default="Alan Turing theorized that computers would one day become")
    parser.add_argument("--model-size", type=GPTModelSize, choices=list(GPTModelSize), default=GPTModelSize.XLARGE)
    parser.add_argument("--max-new-tokens", type=int, default=40)
    parser.add_argument("--top-k", type=int)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--draft-size", type=GPTModelSize, choices=list(GPTModelSize), default=GPTModelSize.SMALL)
    parser.add_argument("--lookahead", type=int, default=4)
    args = parser.parse_args()
    torch.manual_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = get_gpt2_tokenizer()
    ids = torch.tensor([tokenizer.encode(args.prompt)], device=device)
    config = GenerationConfig(args.max_new_tokens, args.top_k, args.temperature)
    model = GPTModel(args.model_size).load().to(device).eval()
    draft = GPTModel(args.draft_size).load().to(device).eval()

    start = perf_counter()
    output = speculative_sampling(model, draft, ids, config, args.lookahead)
    print(tokenizer.decode(output[0].tolist()))
    print(f"Elapsed {perf_counter() - start:.2f}s")


if __name__ == "__main__":
    main()
