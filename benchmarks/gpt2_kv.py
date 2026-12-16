"""Compare full-context and incremental decoding with identical GPT-2 weights."""

import argparse
import csv
from pathlib import Path
from time import perf_counter

import torch

from toyllm.inference.generate import generate
from toyllm.inference.kv_cache import generate_with_kv_cache
from toyllm.inference.sampling import GenerationConfig
from toyllm.models.gpt2 import GPTModel, GPTModelSize, get_gpt2_tokenizer


def plot_results(path: Path) -> None:
    import matplotlib.pyplot as plt

    with path.open(encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    for name, columns, label in [
        ("time_comparison", ["naive_time_seconds", "kv_time_seconds"], "Time (s)"),
        ("speedup", ["speedup"], "Speedup (×)"),
    ]:
        for size in sorted({row["model_size"] for row in rows}):
            data = sorted((row for row in rows if row["model_size"] == size), key=lambda row: int(row["tokens"]))
            for column in columns:
                plt.plot(
                    [int(row["tokens"]) for row in data],
                    [float(row[column]) for row in data],
                    marker="o",
                    label=f"{size} {column.split('_')[0]}",
                )
        plt.xlabel("Generated tokens")
        plt.ylabel(label)
        plt.legend()
        plt.savefig(path.with_name(f"benchmark_{name}.png"))
        plt.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-sizes", nargs="+", type=GPTModelSize, default=[GPTModelSize.SMALL])
    parser.add_argument("--tokens", nargs="+", type=int, default=[10, 50, 100])
    parser.add_argument("--output", type=Path, default=Path("benchmark_results.csv"))
    parser.add_argument("--plot", action="store_true")
    parser.add_argument("--plot-only", type=Path)
    args = parser.parse_args()
    if args.plot_only:
        plot_results(args.plot_only)
        return

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = get_gpt2_tokenizer()
    ids = torch.tensor([tokenizer.encode("Alan Turing theorized that computers would one day become")], device=device)
    with args.output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["model_size", "tokens", "naive_time_seconds", "kv_time_seconds", "speedup"])
        for size in args.model_sizes:
            model = GPTModel(size).load().to(device).eval()
            for decode in (generate, generate_with_kv_cache):
                decode(model, ids, GenerationConfig(2))
            for count in args.tokens:
                config = GenerationConfig(count)
                times = []
                for decode in (generate, generate_with_kv_cache):
                    if device == "cuda":
                        torch.cuda.synchronize()
                    start = perf_counter()
                    decode(model, ids, config)
                    if device == "cuda":
                        torch.cuda.synchronize()
                    times.append(perf_counter() - start)
                naive, cached = times
                writer.writerow([size.name, count, naive, cached, naive / cached])
                print(f"{size.name} {count} tokens: {naive / cached:.2f}x")
            del model
    if args.plot:
        plot_results(args.output)


if __name__ == "__main__":
    main()
