# I.BA_NLP.ART2

Abductive reasoning (ART / αNLI) with Transformers: given two observations, the
model picks the more plausible of two hypotheses. Project 2 of the NLP course
(HS26) at HSLU. It compares three model types on the same data and splits:

1. [`FacebookAI/roberta-base`](https://huggingface.co/FacebookAI/roberta-base) architecture, **randomly initialized** and finetuned
2. [`FacebookAI/roberta-base`](https://huggingface.co/FacebookAI/roberta-base), **pretrained** and finetuned, with the same config, tokenizer, input format, head and training loop as model 1
3. [`Qwen/Qwen3.5-9B`](https://huggingface.co/Qwen/Qwen3.5-9B), **prompted** without finetuning, in instruct and in reasoning (thinking) mode

- Dataset: [`amarfurt/art-nlp-hs26`](https://huggingface.co/datasets/amarfurt/art-nlp-hs26) (train 16,801 / validation 1,000 / test 1,532)
- Experiment tracking: [W&B workspace view](https://forge.coreweave.com/wandb/nlp_hslu_hawkes/nlp_art2/workspace?nw=ow09a8yns2)
- Project 1 (word2vec + MLP, LSTM/GRU): [jaybrandon/I.BA_NLP.ART](https://github.com/jaybrandon/I.BA_NLP.ART)

## Results

Accuracy in %, mean ± standard deviation over seeds. Validation was used for
tuning and model selection; test was evaluated once per final run.

| Model | Seeds | Val | Test |
|---|---|---|---|
| RoBERTa, random init | 5 | 65.5 ± 0.8 | 53.7 ± 1.4 |
| RoBERTa, pretrained | 5 | 90.5 ± 0.4 | 66.7 ± 1.8 |
| RoBERTa, pretrained, hypothesis only (baseline) | 1 | 79.4 | 59.8 |
| Qwen3.5-9B, instruct, 10-shot | 5 | 93.3 ± 0.6 | 82.7 ± 0.4 |
| Qwen3.5-9B, reasoning, 0-shot | 4 | 95.5 ± 0.4 | 85.0 ± 0.1 |
| Project 1 best (BiGRU, max pooling) | 1 | 75.5 | 54.4 |

Error analysis (surface heuristics, hypothesis-only baseline, position bias,
confusion matrices, LLM calibration, truncated reasoning, examples of errors):
[notebooks/error_analysis.ipynb](notebooks/error_analysis.ipynb).

## Setup

Requires Python 3.13 and [uv](https://docs.astral.sh/uv/).

```sh
uv sync                     # install dependencies (incl. dev group) into .venv
uv run pre-commit install   # optional: ruff, yamllint hooks
```

`flash-linear-attention` is not imported directly: transformers uses it for
the linear-attention layers of Qwen3.5 and otherwise falls back to a much
slower PyTorch implementation.

### Environment

Create a `.env` file in the project root:

```sh
HF_TOKEN=...         # Hugging Face token for downloading the dataset and models
WANDB_ENTITY=...     # W&B user or team
WANDB_PROJECT=...    # W&B project name
```

Log in to W&B once with `uv run wandb login` (or set `WANDB_API_KEY`).

## Usage

Run all scripts from the project root. Configs live in [configs/](configs/);
they contain the selected final values, and the full config of every run is
logged to W&B.

### Train RoBERTa

```sh
uv run scripts/train_transformer.py --config configs/roberta.yaml           # pretrained
uv run scripts/train_transformer.py --config configs/roberta_scratch.yaml   # random init
uv run scripts/train_transformer.py --config configs/roberta_hyp_only.yaml  # hypothesis-only baseline
```

Each hypothesis is scored as one sequence (`AutoModelForMultipleChoice`);
`input_format` in the config selects the segment layout:

| `input_format` | Sequence for hypothesis *h* |
|---|---|
| `chronological` | `<s> O1 h </s></s> O2 </s>` |
| `observations_first` | `<s> O1 O2 </s></s> h </s>` |
| `hypothesis_only` | `<s> h </s>` |

Training uses AdamW with a linear warmup/decay schedule and bf16 autocast on
CUDA (no gradient scaling needed for bf16). `head_lr_factor` scales the learning
rate of the classification head (pooler and classifier) relative to the
encoder. Early stopping is on validation accuracy (validation loss breaks
ties); the best checkpoint is saved to `models/checkpoints/{run_name}-{run_id}.pt`
and reloaded at the end of training.

### Prompt the LLM

Runs Qwen3.5-9B on the validation split and logs `val_accuracy`, a confusion
matrix and a table of all predictions. The model needs about 20 GB of GPU memory
(bf16).

```sh
uv run scripts/prompt_llm.py --config configs/qwen_instruct.yaml               # no thinking
uv run scripts/prompt_llm.py --config configs/qwen_reasoning.yaml              # thinking
uv run scripts/prompt_llm.py --config configs/qwen_reasoning.yaml --limit 32   # smoke test on 32 examples
```

`prompt` selects a system prompt from `PROMPTS` in
[src/art/prompting.py](src/art/prompting.py); `few_shot` adds k examples from
the train split as earlier chat turns, drawn with the run's `seed`. The answer
is the more likely of the tokens `1` and `2` at the answer position, so every
example gets a valid prediction. In reasoning mode the model first generates
its thinking (sampled, up to `generate.max_new_tokens`), which is then closed
with `</think>` before the answer is scored. `answer_mass` (p(`1`) + p(`2`) over
the full vocabulary) shows how much probability the model puts on the two
answers.

### Sweeps

The sweep file defines the search space; the `--config` file supplies the
remaining values. For the LLM, `--sweep-id` starts an additional agent for an
existing sweep, e.g. one agent per GPU.

```sh
uv run scripts/train_transformer.py --config configs/roberta.yaml --sweep configs/sweep_lr.yaml --count 8
uv run scripts/prompt_llm.py --config configs/qwen_instruct.yaml --sweep configs/sweep_prompts.yaml --count 10
uv run scripts/prompt_llm.py --config configs/qwen_reasoning.yaml --sweep-id <sweep_id>
```

Experiments (W&B run groups) and the config + sweep they ran with:

| W&B group | Config | Sweep |
|---|---|---|
| `roberta-finetuned-lr-sweep` | `roberta.yaml` | `sweep_lr.yaml`, `sweep_lr_low.yaml` |
| `roberta-scratch-lr-sweep` | `roberta_scratch.yaml` | `sweep_lr_scratch.yaml`, `sweep_lr_scratch_low.yaml` |
| `roberta-finetuned-seeds` | `roberta.yaml` | `sweep_seeds.yaml` |
| `roberta-scratch-seeds` | `roberta_scratch.yaml` | `sweep_seeds.yaml` |
| `roberta-finetuned-hyp-only` | `roberta_hyp_only.yaml` | none |
| `qwen-instruct-prompt-sweep` | `qwen_instruct.yaml` | `sweep_prompts.yaml` |
| `qwen-instruct-k10-seeds` | `qwen_instruct.yaml` | `sweep_seeds.yaml` |
| `qwen-reasoning-k0-seeds`, `qwen-reasoning-k10-seeds` | `qwen_reasoning.yaml` | `sweep_reasoning.yaml` |

The run groups were assigned in the W&B UI after the runs finished.

### Evaluate on test

```sh
uv run scripts/evaluate_transformer.py --run-id <run_id>      # RoBERTa run (needs its local checkpoint)
uv run scripts/evaluate_transformer.py --checkpoint models/checkpoints/<name>-<run_id>.pt
uv run scripts/prompt_llm.py --run-id <run_id>                # LLM run, with the run's config
uv run scripts/eval_sweep.py --sweep-id <sweep_id> [--llm]    # every finished run of a sweep
```

Each logs `test_accuracy`, a confusion matrix and a table of all test
predictions to the existing run. `eval_sweep.py` skips runs that already have
test results unless `--force` is given.

### Tests

```sh
uv run pytest
```

The tests cover the input formats and batching, swapping h1 and h2, the prompt
construction, and that the random-init and pretrained models share the same
config.

### Notebooks

Notebooks are committed with outputs.

- [error_analysis.ipynb](notebooks/error_analysis.ipynb): error analysis of the final runs, loaded from the W&B prediction tables
- [seed_noise.ipynb](notebooks/seed_noise.ipynb): mean ± standard deviation over seeds per sweep

## Project layout

```
configs/     training, prompting and sweep configs (YAML)
notebooks/   error analysis and seed statistics
scripts/     train / prompt / evaluate entry points
src/art/     package: data loading and tokenization, models, training loop, prompting, evaluation
tests/       tests for input formatting, batching, prompts and model configs
```

## Reproducibility

- Seeds are fixed with `util.set_seeds()` (Python, NumPy, PyTorch) from the
  config's `seed`. The final configs were run with several seeds (`sweep_seeds.yaml`,
  `sweep_reasoning.yaml`); for the LLM the seed also selects the few-shot examples
  and drives the sampled thinking.
- Hardware: RoBERTa runs on one RTX 3080 Ti (12 GB), Qwen3.5-9B runs on RTX 4090s
  (24 GB, one sweep agent per GPU), both in bf16.

## Acknowledgments

### External sources

- Code from Project 1 ([jaybrandon/I.BA_NLP.ART](https://github.com/jaybrandon/I.BA_NLP.ART)),
  adapted for this project: dataset loading and filtering of empty fields
  ([src/art/data.py](src/art/data.py) `get_dataset`), the training loop with early
  stopping and checkpointing ([src/art/training.py](src/art/training.py)), seeding
  and environment helpers ([src/art/util.py](src/art/util.py)), paths
  ([src/art/config.py](src/art/config.py)).
- ART dataset: Bhagavatula et al., [Abductive Commonsense Reasoning](https://arxiv.org/abs/1908.05739), ICLR 2020.
  The course version is [`amarfurt/art-nlp-hs26`](https://huggingface.co/datasets/amarfurt/art-nlp-hs26).
- RoBERTa: Liu et al., [RoBERTa: A Robustly Optimized BERT Pretraining Approach](https://arxiv.org/abs/1907.11692), 2019.
  The finetuning hyperparameters (weight decay 0.1, Adam β₂ 0.98, ε 1e-6, 6% linear warmup)
  follow this paper.
- Qwen3.5: the sampling parameters for reasoning mode (temperature 1.0, top-p 0.95,
  top-k 20, min-p 0) are the thinking-mode settings recommended on the
  [Qwen3.5-9B model card](https://huggingface.co/Qwen/Qwen3.5-9B).

### AI tools

- **Claude Code** (Anthropic) wrote or co-wrote all code that was not taken over from
  Project 1: the Project 2 changes to the modules listed above (input formats and
  `tokenize_choices`, LR scheduling, bf16 autocast, head learning rate),
  [src/art/models.py](src/art/models.py), [src/art/prompting.py](src/art/prompting.py),
  [src/art/evaluation.py](src/art/evaluation.py), all [scripts](scripts/),
  [configs](configs/), [tests](tests/) and [notebooks](notebooks/), and this README.

## Author

Jay Hawkes, HSLU, NLP HS26.

## License

[MIT](LICENSE)
