import argparse
from pathlib import Path
from statistics import mean

import yaml
from dotenv import load_dotenv
from transformers import AutoModelForCausalLM, AutoTokenizer

import wandb
from art.data import get_dataset
from art.evaluation import COLUMNS, log_predictions
from art.prompting import predict
from art.util import get_device, get_env, set_seeds

parser = argparse.ArgumentParser()
target = parser.add_mutually_exclusive_group(required=True)
target.add_argument("--config", type=Path, help="new run on the validation split")
target.add_argument("--run-id", help="evaluate an existing run on the test split")
parser.add_argument("--sweep", type=Path, help="create a sweep and run an agent")
parser.add_argument("--sweep-id", help="run an agent for an existing sweep")
parser.add_argument("--count", type=int, default=20)
parser.add_argument("--limit", type=int, help="only use the first N examples")
args = parser.parse_args()
if (args.sweep or args.sweep_id) and not args.config:
    parser.error("--sweep and --sweep-id require --config")

load_dotenv()
entity, project = get_env("WANDB_ENTITY"), get_env("WANDB_PROJECT")

if args.run_id:
    test_run = wandb.init(entity=entity, project=project, id=args.run_id, resume="must")
    cfg = dict(test_run.config)
else:
    with args.config.open() as f:
        cfg = yaml.safe_load(f)

device = get_device()
print(f"Using {device} device")

print("Loading dataset...")
ds = get_dataset()

print(f"Loading {cfg['model_name']}...")
tokenizer = AutoTokenizer.from_pretrained(cfg["model_name"], padding_side="left")
model = AutoModelForCausalLM.from_pretrained(cfg["model_name"], dtype="auto")
model.to(device).eval()


def evaluate(run: wandb.Run, split: str):
    config = run.config
    set_seeds(config.seed)

    shots = list(ds["train"].shuffle(seed=config.seed).select(range(config.few_shot)))
    data = ds[split]
    if args.limit:
        data = data.select(range(args.limit))

    out = predict(
        model,
        tokenizer,
        data,
        config.prompt,
        shots,
        config.batch_size,
        config.thinking,
        config.get("generate"),
    )

    prefix = "val" if split == "validation" else split
    if shots:
        rows = [[shot[c] for c in COLUMNS] for shot in shots]
        run.log({"few_shot_examples": wandb.Table(columns=COLUMNS, data=rows)})

    run.summary[f"{prefix}_answer_mass"] = mean(out["answer_mass"])

    extra = {k: out[k] for k in ("p_h2", "answer_mass")}
    if config.thinking:
        run.summary[f"{prefix}_thinking_tokens"] = mean(out["thinking_tokens"])
        run.summary[f"{prefix}_truncated"] = mean(out["truncated"])
        extra |= {k: out[k] for k in ("thinking_tokens", "truncated", "thoughts")}

    log_predictions(run, out["preds"], data, prefix, extra)
    if split == "validation":
        # same key as the early-stopped RoBERTa runs, so all runs sort together
        run.summary["best_val_accuracy"] = run.summary["val_accuracy"]

    print(f"{prefix}_accuracy: {run.summary[f'{prefix}_accuracy']:.2f}")


def main():
    with wandb.init(entity=entity, project=project, config=cfg) as run:
        config = run.config
        mode = "reasoning" if config.thinking else "instruct"
        run.name = (
            f"{config.model_name.split('/')[-1]}-{mode}-{config.prompt}"
            f"-k{config.few_shot}-s{config.seed}"
        )
        run.tags = (config.model_name, mode, config.prompt)
        evaluate(run, "validation")


if args.run_id:
    with test_run:
        evaluate(test_run, "test")
        print(f"Logged test results to {test_run.url}")
elif args.sweep or args.sweep_id:
    if args.sweep:
        sweep_cfg = yaml.safe_load(args.sweep.open())
        sweep_cfg["name"] = args.config.stem
        args.sweep_id = wandb.sweep(sweep_cfg, entity=entity, project=project)
    wandb.agent(args.sweep_id, main, entity=entity, project=project, count=args.count)
else:
    main()
