# I.BA_NLP.ART2

Abductive reasoning (ART / αNLI) with Transformers. Given two observations, the
model picks the more plausible of two hypotheses.

- Dataset: [`amarfurt/art-nlp-hs26`](https://huggingface.co/datasets/amarfurt/art-nlp-hs26) (Hugging Face)
- Models: [`FacebookAI/roberta-base`](https://huggingface.co/FacebookAI/roberta-base), finetuned from pretrained weights and trained from a random initialization with the same config
- LLM: [`Qwen/Qwen3.5-9B`](https://huggingface.co/Qwen/Qwen3.5-9B), prompted without finetuning (instruct and reasoning mode)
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

Training uses bf16 mixed precision (autocast) on CUDA. bf16 has the exponent
range of fp32, so no gradient scaling is needed.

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

### Prompt the LLM

Runs Qwen3.5-9B on the validation split and logs `val_accuracy`, a confusion
matrix and a table of all predictions. The model needs about 20 GB of GPU memory
(bf16).

```sh
uv run scripts/prompt_llm.py --config configs/qwen_instruct.yaml               # no thinking
uv run scripts/prompt_llm.py --config configs/qwen_reasoning.yaml              # thinking
uv run scripts/prompt_llm.py --config configs/qwen_instruct.yaml --sweep configs/sweep_prompts.yaml --count 4
uv run scripts/prompt_llm.py --config configs/qwen_reasoning.yaml --limit 32   # smoke test on 32 examples
uv run scripts/prompt_llm.py --config configs/qwen_reasoning.yaml --sweep-id <sweep_id>  # extra agent for an existing sweep, e.g. on another GPU
uv run scripts/prompt_llm.py --run-id <run_id>                                 # test split, once per final prompt
```

`prompt` selects a system prompt from `PROMPTS` in
[src/art/prompting.py](src/art/prompting.py); `few_shot` adds k examples from
the train split as earlier chat turns. The answer is the more likely of the
tokens `1` and `2` at the answer position, so every example gets a valid
prediction. In reasoning mode the model first generates its thinking (sampled,
up to `generate.max_new_tokens`), which is then closed with `</think>` before the
answer is scored. `answer_mass` (p(`1`) + p(`2`) over the full vocabulary) shows
how much probability the model puts on the two answers.

### Tests

```sh
uv run pytest
```

## Project layout

```
configs/     training and sweep configs (YAML)
scripts/     train / evaluate / prompt entry points
src/art/     package: data loading and tokenization, models, training loop, prompting, evaluation
tests/       tests for input formatting, batching and prompts
```
