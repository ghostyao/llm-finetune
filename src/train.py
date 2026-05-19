"""
LoRA / QLoRA fine-tuning entry point.

Usage:
    python -m src.train --config configs/train_config.yaml
    # or via the installed script:
    finetune --config configs/train_config.yaml
"""

import argparse
from pathlib import Path

import torch
from datasets import load_dataset, DatasetDict
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)
from trl import SFTConfig, SFTTrainer

from src.utils import get_logger, get_formatter, load_config

logger = get_logger(__name__)


def build_bnb_config(cfg) -> BitsAndBytesConfig | None:
    """Build a BitsAndBytesConfig for QLoRA (4-bit) or return None for LoRA."""
    if not cfg.qlora.use_4bit:
        return None
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type=cfg.qlora.bnb_4bit_quant_type,
        bnb_4bit_compute_dtype=getattr(torch, cfg.qlora.bnb_4bit_compute_dtype),
        bnb_4bit_use_double_quant=cfg.qlora.use_nested_quant,
    )


def load_model_and_tokenizer(cfg):
    model_name = cfg.model.name
    torch_dtype = getattr(torch, cfg.model.torch_dtype)
    bnb_config = build_bnb_config(cfg)

    logger.info(f"Loading model: {model_name}")

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=bnb_config,
        dtype=torch_dtype if bnb_config is None else None,
        device_map="auto",
        trust_remote_code=cfg.model.trust_remote_code,
    )

    if bnb_config is not None:
        model = prepare_model_for_kbit_training(model)

    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        trust_remote_code=cfg.model.trust_remote_code,
    )
    # Llama models may not have a pad token — use eos
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    return model, tokenizer


def apply_lora(model, cfg):
    lora_cfg = cfg.lora
    peft_config = LoraConfig(
        r=lora_cfg.r,
        lora_alpha=lora_cfg.lora_alpha,
        lora_dropout=lora_cfg.lora_dropout,
        bias=lora_cfg.bias,
        task_type=lora_cfg.task_type,
        target_modules=list(lora_cfg.target_modules),
    )
    model = get_peft_model(model, peft_config)
    model.print_trainable_parameters()
    return model, peft_config


def load_and_prepare_dataset(cfg, tokenizer) -> DatasetDict:
    dataset_name = cfg.dataset.name
    logger.info(f"Loading dataset: {dataset_name}")

    raw = load_dataset(dataset_name)
    formatter = get_formatter(dataset_name)

    def apply_format(batch):
        return formatter(batch)

    formatted = raw.map(apply_format, batched=False, remove_columns=raw["train"].column_names)

    # Optionally cap dataset size for quick experiments
    max_samples = cfg.dataset.max_samples
    if max_samples:
        for split in formatted:
            formatted[split] = formatted[split].select(range(min(max_samples, len(formatted[split]))))

    return formatted


def main():
    parser = argparse.ArgumentParser(description="LoRA/QLoRA fine-tuning")
    parser.add_argument("--config", type=str, default="configs/train_config.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)

    # ── Model + tokenizer ────────────────────────────────────────────────────
    model, tokenizer = load_model_and_tokenizer(cfg)
    model, _ = apply_lora(model, cfg)

    # ── Dataset ──────────────────────────────────────────────────────────────
    dataset = load_and_prepare_dataset(cfg, tokenizer)
    train_ds = dataset["train"]
    eval_ds = dataset.get(cfg.dataset.split_eval) or dataset.get("test")

    # ── Training arguments ───────────────────────────────────────────────────
    t = cfg.training
    has_eval = eval_ds is not None
    eval_strategy = t.eval_strategy if has_eval else "no"
    training_args = SFTConfig(
        output_dir=t.output_dir,
        num_train_epochs=t.num_train_epochs,
        per_device_train_batch_size=t.per_device_train_batch_size,
        per_device_eval_batch_size=t.per_device_eval_batch_size,
        gradient_accumulation_steps=t.gradient_accumulation_steps,
        learning_rate=t.learning_rate,
        lr_scheduler_type=t.lr_scheduler_type,
        warmup_ratio=t.warmup_ratio,
        weight_decay=t.weight_decay,
        max_grad_norm=t.max_grad_norm,
        fp16=t.fp16,
        bf16=t.bf16,
        logging_steps=t.logging_steps,
        eval_strategy=eval_strategy,
        eval_steps=t.eval_steps,
        save_strategy=t.save_strategy,
        save_steps=t.save_steps,
        save_total_limit=t.save_total_limit,
        load_best_model_at_end=t.load_best_model_at_end and has_eval,
        metric_for_best_model=t.metric_for_best_model,
        report_to=t.report_to,
        dataloader_num_workers=t.dataloader_num_workers,
        seed=t.seed,
        dataset_text_field=cfg.dataset.text_column,
        max_length=cfg.dataset.max_seq_length,
    )

    # ── Trainer ──────────────────────────────────────────────────────────────
    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        processing_class=tokenizer,
    )

    logger.info("Starting training...")
    trainer.train()

    logger.info(f"Saving fine-tuned model to {t.output_dir}")
    trainer.save_model(t.output_dir)
    tokenizer.save_pretrained(t.output_dir)
    logger.info("Training complete.")


if __name__ == "__main__":
    main()
