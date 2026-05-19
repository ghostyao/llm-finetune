"""Shared utilities: config loading, prompt formatting, logging."""

import logging
import os
import yaml
from pathlib import Path
from types import SimpleNamespace

import torch
from dotenv import load_dotenv

load_dotenv(Path(__file__).parent.parent / ".env")


def load_config(path: str) -> SimpleNamespace:
    """Load a YAML config file and return it as a nested namespace."""
    with open(path) as f:
        raw = yaml.safe_load(f)

    def to_ns(d):
        if isinstance(d, dict):
            return SimpleNamespace(**{k: to_ns(v) for k, v in d.items()})
        return d

    return to_ns(raw)


def get_logger(name: str) -> logging.Logger:
    logging.basicConfig(
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        level=logging.INFO,
    )
    return logging.getLogger(name)


def get_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


# ── Prompt templates ──────────────────────────────────────────────────────────

ALPACA_TEMPLATE = (
    "### Instruction:\n{instruction}\n\n"
    "### Input:\n{input}\n\n"
    "### Response:\n{output}"
)

ALPACA_TEMPLATE_NO_INPUT = (
    "### Instruction:\n{instruction}\n\n"
    "### Response:\n{output}"
)

CHAT_TEMPLATE = "<|user|>\n{instruction}\n<|assistant|>\n{output}"


def format_alpaca(example: dict) -> dict:
    """Format an Alpaca-style example into a single text string."""
    if example.get("input", "").strip():
        text = ALPACA_TEMPLATE.format(
            instruction=example["instruction"],
            input=example["input"],
            output=example.get("output", ""),
        )
    else:
        text = ALPACA_TEMPLATE_NO_INPUT.format(
            instruction=example["instruction"],
            output=example.get("output", ""),
        )
    return {"text": text}


def format_dolly(example: dict) -> dict:
    """Format a Dolly-style example."""
    ctx = f"\nContext: {example['context']}" if example.get("context", "").strip() else ""
    text = (
        f"### Instruction:\n{example['instruction']}{ctx}\n\n"
        f"### Response:\n{example['response']}"
    )
    return {"text": text}


def format_oasst(example: dict) -> dict:
    """Format OpenAssistant (oasst2) example — keep human/assistant turns."""
    text = f"<|user|>\n{example.get('text', '')}\n<|assistant|>\n"
    return {"text": text}


DATASET_FORMATTERS = {
    "tatsu-lab/alpaca": format_alpaca,
    "databricks/databricks-dolly-15k": format_dolly,
    "OpenAssistant/oasst2": format_oasst,
}


def get_formatter(dataset_name: str):
    return DATASET_FORMATTERS.get(dataset_name, format_alpaca)
