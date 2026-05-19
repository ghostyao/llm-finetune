"""
Side-by-side comparison of the base model vs. fine-tuned model.

Usage:
    python -m src.compare \
        --base_model meta-llama/Meta-Llama-3.1-8B-Instruct \
        --finetuned_path outputs/llama3-lora-finetuned \
        --config configs/train_config.yaml
    # or:
    compare --base_model ... --finetuned_path ...
"""

import argparse
import json
import time
from pathlib import Path

import torch
from rich.console import Console
from rich.table import Table
from rich import box

from src.evaluate import load_model, compute_perplexity, generate_responses, compute_rouge_bleu
from src.utils import get_logger, get_formatter, load_config
from datasets import load_dataset

logger = get_logger(__name__)
console = Console()


def get_param_count(model) -> int:
    return sum(p.numel() for p in model.parameters())


def get_disk_size_mb(path: str) -> float | None:
    p = Path(path)
    if not p.exists():
        return None
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) / (1024 ** 2)


def benchmark_tokens_per_sec(model, tokenizer, prompt: str, num_new_tokens: int = 50, runs: int = 3) -> float:
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        model.generate(**inputs, max_new_tokens=10)  # warmup
    times = []
    for _ in range(runs):
        start = time.perf_counter()
        with torch.no_grad():
            model.generate(**inputs, max_new_tokens=num_new_tokens)
        times.append(time.perf_counter() - start)
    return num_new_tokens / (sum(times) / runs)


def get_adapter_param_count(finetuned_path: str) -> int | None:
    """Count LoRA adapter params from saved weights without loading the full model."""
    import safetensors.torch as st
    adapter_file = Path(finetuned_path) / "adapter_model.safetensors"
    bin_file = Path(finetuned_path) / "adapter_model.bin"
    if adapter_file.exists():
        weights = st.load_file(adapter_file)
        return sum(t.numel() for t in weights.values())
    if bin_file.exists():
        weights = torch.load(bin_file, map_location="cpu")
        return sum(t.numel() for t in weights.values())
    return None


def print_size_speed_table(
    base_model, base_tokenizer, ft_model, ft_tokenizer,
    finetuned_path: str, benchmark_prompt: str,
):
    base_total = get_param_count(base_model)
    ft_total = get_param_count(ft_model)
    ft_disk = get_disk_size_mb(finetuned_path)
    adapter_params = get_adapter_param_count(finetuned_path)

    console.print("\n[bold]Benchmarking inference speed...[/bold]")
    base_tps = benchmark_tokens_per_sec(base_model, base_tokenizer, benchmark_prompt)
    ft_tps = benchmark_tokens_per_sec(ft_model, ft_tokenizer, benchmark_prompt)

    table = Table(title="Size & Speed Comparison", box=box.ROUNDED, show_lines=True)
    table.add_column("Metric", style="cyan", no_wrap=True)
    table.add_column("Base Model", style="yellow", justify="right")
    table.add_column("Fine-tuned", style="green", justify="right")

    table.add_row("Total params", f"{base_total / 1e9:.2f}B", f"{ft_total / 1e9:.2f}B")
    table.add_row(
        "LoRA adapter params",
        "N/A",
        f"{adapter_params / 1e6:.1f}M" if adapter_params is not None else "N/A",
    )
    table.add_row(
        "Adapter disk size",
        "N/A",
        f"{ft_disk:.1f} MB" if ft_disk is not None else "N/A",
    )
    table.add_row("Inference speed", f"{base_tps:.1f} tok/s", f"{ft_tps:.1f} tok/s")

    console.print(table)
    return {
        "base_total_params": base_total,
        "ft_total_params": ft_total,
        "ft_adapter_params": adapter_params,
        "ft_adapter_disk_mb": ft_disk,
        "base_tokens_per_sec": round(base_tps, 2),
        "ft_tokens_per_sec": round(ft_tps, 2),
    }


def print_comparison_table(base_scores: dict, ft_scores: dict):
    table = Table(title="Model Comparison", box=box.ROUNDED, show_lines=True)
    table.add_column("Metric", style="cyan", no_wrap=True)
    table.add_column("Base Model", style="yellow", justify="right")
    table.add_column("Fine-tuned", style="green", justify="right")
    table.add_column("Delta", justify="right")

    for metric in base_scores:
        base_val = base_scores[metric]
        ft_val = ft_scores[metric]
        delta = ft_val - base_val

        # For perplexity: lower is better (negative delta = improvement)
        if metric == "perplexity":
            delta_str = f"[green]{delta:+.4f}[/green]" if delta < 0 else f"[red]{delta:+.4f}[/red]"
        else:
            delta_str = f"[green]{delta:+.4f}[/green]" if delta > 0 else f"[red]{delta:+.4f}[/red]"

        table.add_row(metric, f"{base_val:.4f}", f"{ft_val:.4f}", delta_str)

    console.print(table)


def print_response_comparison(prompts, base_responses, ft_responses, n: int = 5):
    console.print("\n[bold cyan]Sample Response Comparison[/bold cyan]\n")
    for i, (prompt, base_r, ft_r) in enumerate(
        zip(prompts[:n], base_responses[:n], ft_responses[:n])
    ):
        console.rule(f"[bold]Sample {i + 1}[/bold]")
        console.print(f"[bold yellow]Prompt:[/bold yellow]\n{prompt}\n")
        console.print(f"[bold red]Base Model:[/bold red]\n{base_r}\n")
        console.print(f"[bold green]Fine-tuned:[/bold green]\n{ft_r}\n")


def main():
    parser = argparse.ArgumentParser(description="Compare base vs fine-tuned model")
    parser.add_argument("--base_model", required=True, help="HuggingFace base model name")
    parser.add_argument("--finetuned_path", required=True, help="Path to fine-tuned model/adapters")
    parser.add_argument("--config", default="configs/train_config.yaml")
    parser.add_argument("--output", default="outputs/comparison_results.json")
    parser.add_argument("--show_samples", type=int, default=5, help="Number of sample responses to print")
    args = parser.parse_args()

    cfg = load_config(args.config)

    # ── Load both models ─────────────────────────────────────────────────────
    logger.info("Loading base model...")
    base_model, base_tokenizer = load_model(args.base_model)

    logger.info("Loading fine-tuned model...")
    ft_model, ft_tokenizer = load_model(args.finetuned_path, args.base_model)

    # ── Load eval data ───────────────────────────────────────────────────────
    logger.info(f"Loading dataset: {cfg.dataset.name}")
    raw = load_dataset(cfg.dataset.name)
    formatter = get_formatter(cfg.dataset.name)

    eval_split = raw.get("validation") or raw.get("test") or raw["train"]
    n = cfg.evaluation.num_samples
    eval_split = eval_split.select(range(min(n, len(eval_split))))
    formatted = [formatter(ex)["text"] for ex in eval_split]

    prompts, references = [], []
    for text in formatted:
        if "### Response:\n" in text:
            parts = text.split("### Response:\n", 1)
            prompts.append(parts[0] + "### Response:\n")
            references.append(parts[1].strip())
        else:
            prompts.append(text)
            references.append("")

    # ── Perplexity ───────────────────────────────────────────────────────────
    logger.info("Computing base model perplexity...")
    base_ppl = compute_perplexity(base_model, base_tokenizer, formatted)

    logger.info("Computing fine-tuned model perplexity...")
    ft_ppl = compute_perplexity(ft_model, ft_tokenizer, formatted)

    # ── Generate responses ───────────────────────────────────────────────────
    logger.info("Generating base model responses...")
    base_responses = generate_responses(base_model, base_tokenizer, prompts, cfg)

    logger.info("Generating fine-tuned model responses...")
    ft_responses = generate_responses(ft_model, ft_tokenizer, prompts, cfg)

    # ── ROUGE / BLEU ─────────────────────────────────────────────────────────
    logger.info("Computing ROUGE/BLEU for base model...")
    base_scores = compute_rouge_bleu(base_responses, references)
    base_scores["perplexity"] = round(base_ppl, 4)

    logger.info("Computing ROUGE/BLEU for fine-tuned model...")
    ft_scores = compute_rouge_bleu(ft_responses, references)
    ft_scores["perplexity"] = round(ft_ppl, 4)

    # ── Print results ─────────────────────────────────────────────────────────
    size_speed = print_size_speed_table(
        base_model, base_tokenizer, ft_model, ft_tokenizer,
        args.finetuned_path, prompts[0],
    )
    print_comparison_table(base_scores, ft_scores)
    print_response_comparison(prompts, base_responses, ft_responses, args.show_samples)

    # ── Save results ──────────────────────────────────────────────────────────
    results = {
        "base_model": args.base_model,
        "finetuned_model": args.finetuned_path,
        "dataset": cfg.dataset.name,
        "num_samples": n,
        "size_and_speed": size_speed,
        "base_scores": base_scores,
        "finetuned_scores": ft_scores,
        "sample_responses": [
            {"prompt": p, "base": b, "finetuned": f}
            for p, b, f in zip(prompts[:args.show_samples], base_responses[:args.show_samples], ft_responses[:args.show_samples])
        ],
    }

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(results, f, indent=2)

    logger.info(f"Full comparison saved to {args.output}")


if __name__ == "__main__":
    main()
