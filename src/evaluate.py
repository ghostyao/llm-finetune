"""
Evaluate a model (base or fine-tuned) on standard metrics.

Usage:
    python -m src.evaluate --model_path outputs/llama3-lora-finetuned --config configs/train_config.yaml
    # or:
    evaluate --model_path outputs/llama3-lora-finetuned
"""

import argparse
import json
import math
from pathlib import Path

import torch
from datasets import load_dataset
from evaluate import load as load_metric
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
from tqdm import tqdm

from src.utils import get_logger, get_formatter, load_config

logger = get_logger(__name__)


def load_model(model_path: str, base_model_name: str | None = None, device: str = "auto"):
    """Load a model — detects LoRA adapters automatically."""
    adapter_config = Path(model_path) / "adapter_config.json"

    if adapter_config.exists() and base_model_name:
        logger.info(f"Loading base model: {base_model_name}")
        base = AutoModelForCausalLM.from_pretrained(
            base_model_name,
            torch_dtype=torch.bfloat16,
            device_map=device,
        )
        logger.info(f"Loading LoRA adapters from: {model_path}")
        model = PeftModel.from_pretrained(base, model_path)
        model = model.merge_and_unload()   # merge for faster inference
    else:
        logger.info(f"Loading model from: {model_path}")
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.bfloat16,
            device_map=device,
        )

    tokenizer = AutoTokenizer.from_pretrained(model_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model.eval()
    return model, tokenizer


def compute_perplexity(model, tokenizer, texts: list[str], max_length: int = 512) -> float:
    """Compute average perplexity over a list of texts."""
    total_loss = 0.0
    count = 0

    with torch.no_grad():
        for text in tqdm(texts, desc="Perplexity"):
            inputs = tokenizer(
                text,
                return_tensors="pt",
                truncation=True,
                max_length=max_length,
            ).to(model.device)

            outputs = model(**inputs, labels=inputs["input_ids"])
            total_loss += outputs.loss.item()
            count += 1

    avg_loss = total_loss / count
    return math.exp(avg_loss)


def generate_responses(model, tokenizer, prompts: list[str], cfg) -> list[str]:
    """Generate responses for a list of prompts."""
    responses = []
    ev = cfg.evaluation

    with torch.no_grad():
        for prompt in tqdm(prompts, desc="Generating"):
            inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
            output = model.generate(
                **inputs,
                max_new_tokens=ev.max_new_tokens,
                temperature=ev.temperature,
                do_sample=ev.do_sample,
                pad_token_id=tokenizer.eos_token_id,
            )
            decoded = tokenizer.decode(
                output[0][inputs["input_ids"].shape[1]:],
                skip_special_tokens=True,
            )
            responses.append(decoded)

    return responses


def compute_rouge_bleu(predictions: list[str], references: list[str]) -> dict:
    rouge = load_metric("rouge")
    bleu = load_metric("sacrebleu")

    rouge_result = rouge.compute(predictions=predictions, references=references)
    bleu_result = bleu.compute(
        predictions=predictions,
        references=[[r] for r in references],
    )

    return {
        "rouge1": round(rouge_result["rouge1"], 4),
        "rouge2": round(rouge_result["rouge2"], 4),
        "rougeL": round(rouge_result["rougeL"], 4),
        "bleu": round(bleu_result["score"], 4),
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate a model")
    parser.add_argument("--model_path", required=True, help="Path to model or fine-tuned adapters")
    parser.add_argument("--base_model", default=None, help="Base model name (needed if loading LoRA adapters)")
    parser.add_argument("--config", default="configs/train_config.yaml")
    parser.add_argument("--output", default="outputs/eval_results.json")
    args = parser.parse_args()

    cfg = load_config(args.config)
    model, tokenizer = load_model(args.model_path, args.base_model)

    # Load eval data
    logger.info(f"Loading dataset: {cfg.dataset.name}")
    raw = load_dataset(cfg.dataset.name)
    formatter = get_formatter(cfg.dataset.name)

    eval_split = raw.get("validation") or raw.get("test") or raw["train"]
    n = cfg.evaluation.num_samples
    eval_split = eval_split.select(range(min(n, len(eval_split))))
    formatted = [formatter(ex)["text"] for ex in eval_split]

    # Split prompt / reference at "### Response:\n"
    prompts, references = [], []
    for text in formatted:
        if "### Response:\n" in text:
            parts = text.split("### Response:\n", 1)
            prompts.append(parts[0] + "### Response:\n")
            references.append(parts[1].strip())
        else:
            prompts.append(text)
            references.append("")

    # Metrics
    logger.info("Computing perplexity...")
    ppl = compute_perplexity(model, tokenizer, formatted)

    logger.info("Generating responses for ROUGE/BLEU...")
    predictions = generate_responses(model, tokenizer, prompts, cfg)

    logger.info("Computing ROUGE / BLEU...")
    scores = compute_rouge_bleu(predictions, references)
    scores["perplexity"] = round(ppl, 4)

    logger.info(f"Results: {scores}")
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(scores, f, indent=2)

    logger.info(f"Results saved to {args.output}")


if __name__ == "__main__":
    main()
