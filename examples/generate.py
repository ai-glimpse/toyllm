import argparse
from time import perf_counter

import torch

from toyllm.inference.generate import generate
from toyllm.inference.kv_cache import generate_with_kv_cache
from toyllm.inference.sampling import GenerationConfig
from toyllm.models.gpt2 import GPTModel, GPTModelSize, get_gpt2_tokenizer


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompt", default="Alan Turing theorized that computers would one day become")
    parser.add_argument("--model-size", type=GPTModelSize, choices=list(GPTModelSize), default=GPTModelSize.SMALL)
    parser.add_argument("--max-new-tokens", type=int, default=40)
    parser.add_argument("--top-k", type=int)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--kv-cache", action="store_true", help="Reuse cached attention keys and values")
    args = parser.parse_args()
    torch.manual_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = get_gpt2_tokenizer()
    ids = torch.tensor([tokenizer.encode(args.prompt)], device=device)
    config = GenerationConfig(args.max_new_tokens, args.top_k, args.temperature)
    model = GPTModel(args.model_size).load().to(device).eval()

    decode = generate_with_kv_cache if args.kv_cache else generate
    start = perf_counter()
    output = decode(model, ids, config)
    print(tokenizer.decode(output[0].tolist()))
    print(f"Elapsed {perf_counter() - start:.2f}s")


if __name__ == "__main__":
    main()
