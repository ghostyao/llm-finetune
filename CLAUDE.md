# llm-finetune

LoRA/QLoRA fine-tuning of open-source LLMs (Llama 3.1, Mistral, Qwen, Gemma) on instruction-following datasets. Designed for NVIDIA DGX Spark (128 GB unified memory, Blackwell GB10 GPU).

## Project layout

```
llm-finetune/
├── configs/
│   └── train_config.yaml   # Single config file controlling everything
├── src/
│   ├── train.py            # Entry point: loads model, applies LoRA, runs SFTTrainer
│   ├── evaluate.py         # Compute perplexity, ROUGE, BLEU on a saved model
│   ├── compare.py          # Side-by-side metrics + sample outputs: base vs fine-tuned
│   └── utils.py            # Config loader, logger, prompt formatters per dataset
├── .env.example            # Template for HF_TOKEN / WANDB_API_KEY
└── pyproject.toml          # Dependencies + three CLI entry points
```

## Setup

```bash
cd llm-finetune

# Install (uv recommended, pip also works)
uv sync                      # or: pip install -e ".[dev]"

# Set secrets
cp .env.example .env
# Edit .env: set HF_TOKEN (required for Llama 3.1 — gated model)
# Optionally set WANDB_API_KEY + WANDB_PROJECT for W&B tracking
```

## How to run

### 1. Fine-tune

```bash
# Default: QLoRA 4-bit on meta-llama/Meta-Llama-3.1-8B-Instruct, tatsu-lab/alpaca dataset
python -m src.train --config configs/train_config.yaml
# or via installed script:
finetune --config configs/train_config.yaml
```

Output saved to `outputs/llama3-lora-finetuned/` (configurable via `training.output_dir`).

### 2. Evaluate

```bash
python -m src.evaluate \
    --model_path outputs/llama3-lora-finetuned \
    --base_model meta-llama/Meta-Llama-3.1-8B-Instruct \
    --config configs/train_config.yaml \
    --output outputs/eval_results.json
# or:
evaluate --model_path outputs/llama3-lora-finetuned
```

### 3. Compare base vs fine-tuned (side-by-side)

```bash
python -m src.compare \
    --base_model meta-llama/Meta-Llama-3.1-8B-Instruct \
    --finetuned_path outputs/llama3-lora-finetuned \
    --config configs/train_config.yaml \
    --show_samples 5
# or:
compare --base_model meta-llama/Meta-Llama-3.1-8B-Instruct \
        --finetuned_path outputs/llama3-lora-finetuned
```

Prints a rich table (Metric / Base / Fine-tuned / Delta) and sample prompt/response pairs.

## Key config knobs (`configs/train_config.yaml`)

| Section | Key field | Default | Notes |
|---|---|---|---|
| `model` | `name` | `meta-llama/Meta-Llama-3.1-8B-Instruct` | Swap for Mistral/Qwen/Gemma by editing |
| `qlora` | `use_4bit` | `true` | Set `false` for standard LoRA (fp16/bf16) |
| `lora` | `r` | `16` | Higher rank = more trainable params |
| `dataset` | `name` | `tatsu-lab/alpaca` | Also supports dolly-15k, oasst2 |
| `dataset` | `max_samples` | `null` | Set e.g. `500` for a quick smoke test |
| `training` | `num_train_epochs` | `3` | |
| `training` | `report_to` | `tensorboard` | Change to `wandb` if using W&B |

## Supported datasets & formatters

`src/utils.py` ships formatters for three datasets:

- `tatsu-lab/alpaca` — 52K instruction-following (default)
- `databricks/databricks-dolly-15k` — 15K diverse instructions
- `OpenAssistant/oasst2` — multi-turn conversations

Any other dataset falls back to the Alpaca formatter (expects `instruction`, `input`, `output` columns).

## Experiment tracking

- **TensorBoard** (default): `tensorboard --logdir outputs/`
- **Weights & Biases**: set `WANDB_API_KEY` in `.env` and change `training.report_to: wandb`

## Hardware notes

- QLoRA 4-bit uses ~6 GB VRAM for the 8B model, leaving ample room for large batches on the DGX Spark.
- `bf16: true` — Blackwell GB10 natively supports BF16; do not switch to `fp16` on this GPU.
- Effective batch size = `per_device_train_batch_size (4)` × `gradient_accumulation_steps (4)` = 16.
