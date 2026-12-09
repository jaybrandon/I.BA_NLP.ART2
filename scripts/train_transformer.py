import argparse
from pathlib import Path

import wandb
import yaml
from dotenv import load_dotenv
from torch.optim import AdamW
from torch.utils.data import DataLoader
from transformers import (
    AutoTokenizer,
    DataCollatorForMultipleChoice,
    get_linear_schedule_with_warmup,
)

from art.config import CHECKPOINTS_DIR, ROOT
from art.data import get_dataset, tokenize_choices
from art.models import load_model
from art.training import fit
from art.util import get_amp_dtype, get_device, get_env, set_seeds

parser = argparse.ArgumentParser()
parser.add_argument("--config", type=Path, required=True)
parser.add_argument("--sweep", type=Path)
parser.add_argument("--count", type=int, default=20)
args = parser.parse_args()

with args.config.open() as f:
    cfg = yaml.safe_load(f)

load_dotenv()

device = get_device()
amp_dtype = get_amp_dtype(device)
print(f"Using {device} device, amp dtype {amp_dtype}")

print("Loading dataset...")
ds = get_dataset()
tokenizer = AutoTokenizer.from_pretrained(cfg["model_name"])
collate_fn = DataCollatorForMultipleChoice(tokenizer)


def is_head(param_name: str) -> bool:
    return param_name.startswith("classifier") or ".pooler." in param_name


def main():
    with wandb.init(
        entity=get_env("WANDB_ENTITY"),
        project=get_env("WANDB_PROJECT"),
        config=cfg,
    ) as run:
        config = run.config

        run.define_metric("epoch")
        run.define_metric("train_*", step_metric="epoch")
        run.define_metric("val_*", step_metric="epoch")
        run.define_metric("val_accuracy", step_metric="epoch", summary="max")

        init = "pretrained" if config.pretrained else "scratch"
        run.name = (
            f"{config.model_name.split('/')[-1]}-{init}-{config.input_format}"
            f"-lr{config.learning_rate:g}-hlr{config.head_lr_factor:g}"
            f"-bs{config.batch_size}-s{config.seed}"
        )
        run.tags = (config.model_name, init, config.input_format)

        set_seeds(config.seed)

        tokenized = tokenize_choices(ds, tokenizer, config.input_format)

        model = load_model(config.model_name, config.pretrained)
        model.to(device)
        run.summary["n_params"] = sum(p.numel() for p in model.parameters())

        train_loader = DataLoader(
            tokenized["train"],
            batch_size=config.batch_size,
            shuffle=True,
            collate_fn=collate_fn,
        )
        val_loader = DataLoader(
            tokenized["validation"],
            batch_size=config.batch_size,
            shuffle=False,
            collate_fn=collate_fn,
        )

        params = list(model.named_parameters())
        optimizer = AdamW(
            [
                {"params": [p for n, p in params if not is_head(n)]},
                {
                    "params": [p for n, p in params if is_head(n)],
                    "lr": config.learning_rate * config.head_lr_factor,
                },
            ],
            lr=config.learning_rate,
            betas=(0.9, config.adam_beta2),
            eps=config.adam_eps,
            weight_decay=config.weight_decay,
        )

        total_steps = config.epochs * len(train_loader)
        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=int(config.warmup_ratio * total_steps),
            num_training_steps=total_steps,
        )

        checkpoint = CHECKPOINTS_DIR / f"{run.name}-{run.id}.pt"
        best_metrics = fit(
            model,
            train_loader,
            val_loader,
            optimizer,
            scheduler,
            config.epochs,
            config.patience,
            checkpoint,
            run.log,
            device,
            amp_dtype,
        )

        run.summary.update({f"best_{k}": v for k, v in best_metrics.items()})
        run.summary.update({"checkpoint": str(checkpoint.relative_to(ROOT))})


if args.sweep:
    sweep_cfg = yaml.safe_load(args.sweep.open())
    sweep_cfg["name"] = args.config.stem
    sweep_id = wandb.sweep(
        sweep_cfg, entity=get_env("WANDB_ENTITY"), project=get_env("WANDB_PROJECT")
    )
    wandb.agent(sweep_id, function=main, count=args.count)
else:
    main()
