# I.BA_NLP.ART2

Abductive reasoning (ART / αNLI) with Transformers. Given two observations, the
model picks the more plausible of two hypotheses.

- Dataset: [`amarfurt/art-nlp-hs26`](https://huggingface.co/datasets/amarfurt/art-nlp-hs26) (Hugging Face)
- Models: [`FacebookAI/roberta-base`](https://huggingface.co/FacebookAI/roberta-base), finetuned from pretrained weights and trained from a random initialization with the same config
- Tracking: Weights & Biases

## Setup

Requires Python 3.13 and [uv](https://docs.astral.sh/uv/).

```sh
uv sync                     # install dependencies (incl. dev group) into .venv
uv run pre-commit install   # optional: ruff, yamllint hooks
```

### Environment

Create a `.env` file in the project root:

```sh
HF_TOKEN=...         # Hugging Face token for downloading the dataset and models
WANDB_ENTITY=...     # W&B user or team
WANDB_PROJECT=...    # W&B project name
```

Log in to W&B once with `uv run wandb login` (or set `WANDB_API_KEY`).

Training uses mixed precision on CUDA: bf16 where supported (Ampere and newer),
otherwise fp16 with gradient scaling.

## Usage

Run all scripts from the project root. Configs live in [configs/](configs/).

### Train

```sh
uv run scripts/train_transformer.py --config configs/roberta.yaml           # pretrained
uv run scripts/train_transformer.py --config configs/roberta_scratch.yaml   # random init
uv run scripts/train_transformer.py --config configs/roberta_hyp_only.yaml  # hypothesis-only baseline
```

Each hypothesis is scored as one sequence; `input_format` in the config selects the
segment layout:

| `input_format` | Sequence for hypothesis *h* |
|---|---|
| `chronological` | `<s> O1 h </s></s> O2 </s>` |
| `observations_first` | `<s> O1 O2 </s></s> h </s>` |
| `hypothesis_only` | `<s> h </s>` (baseline for annotation artifacts) |

`head_lr_factor` scales the learning rate of the classification head (pooler and
classifier) relative to the encoder.

The best checkpoint (by validation accuracy) is saved to
`models/checkpoints/{run_name}-{run_id}.pt`.

### Hyperparameter sweep

The sweep file defines the search space; the `--config` file supplies the
remaining fixed values.

```sh
uv run scripts/train_transformer.py --config configs/roberta.yaml --sweep configs/sweep_lr.yaml --count 8
uv run scripts/train_transformer.py --config configs/roberta_scratch.yaml --sweep configs/sweep_lr_scratch.yaml --count 3
uv run scripts/train_transformer.py --config configs/roberta.yaml --sweep configs/sweep_seeds.yaml --count 3
```

### Evaluate

Evaluates a finished run on the test split and logs `test_loss`,
`test_accuracy`, a confusion matrix and a table of all test predictions to the
run. Pass either the W&B run ID or the checkpoint path.

```sh
uv run scripts/evaluate_transformer.py --run-id <run_id>
uv run scripts/evaluate_transformer.py --checkpoint models/checkpoints/<name>-<run_id>.pt
```

### Tests

```sh
uv run pytest
```

## Project layout

```
configs/     training and sweep configs (YAML)
scripts/     train / evaluate entry points
src/art/     package: data loading and tokenization, models, training loop, evaluation
tests/       tests for input formatting and batching
```
