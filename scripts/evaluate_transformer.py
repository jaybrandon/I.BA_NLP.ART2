import argparse
from pathlib import Path

import torch
import wandb
from dotenv import load_dotenv
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, DataCollatorForMultipleChoice

from art.config import CHECKPOINTS_DIR
from art.data import get_dataset, tokenize_choices
from art.evaluation import log_predictions
from art.models import load_model
from art.training import evaluate
from art.util import get_amp_dtype, get_device, get_env

parser = argparse.ArgumentParser()
target = parser.add_mutually_exclusive_group(required=True)
target.add_argument("--run-id")
target.add_argument("--checkpoint", type=Path)
args = parser.parse_args()

# checkpoints are saved as {run.name}-{run.id}.pt
if args.checkpoint:
    checkpoint = args.checkpoint
    run_id = checkpoint.stem.rsplit("-", 1)[-1]
else:
    run_id = args.run_id
    matches = list(CHECKPOINTS_DIR.glob(f"*-{run_id}.pt"))
    if len(matches) != 1:
        raise FileNotFoundError(
            f"Expected one checkpoint for run {run_id}, found {len(matches)}"
        )
    checkpoint = matches[0]

load_dotenv()

device = get_device()
amp_dtype = get_amp_dtype(device)
print(f"Using {device} device, amp dtype {amp_dtype}")
print(f"Evaluating {checkpoint.name}")

with wandb.init(
    entity=get_env("WANDB_ENTITY"),
    project=get_env("WANDB_PROJECT"),
    id=run_id,
    resume="must",
) as run:
    config = run.config

    tokenizer = AutoTokenizer.from_pretrained(config.model_name)
    ds_test = get_dataset()["test"]
    test_loader = DataLoader(
        tokenize_choices(ds_test, tokenizer, config.input_format),
        batch_size=config.batch_size,
        shuffle=False,
        collate_fn=DataCollatorForMultipleChoice(tokenizer),
    )

    model = load_model(config.model_name, pretrained=False)
    model.load_state_dict(torch.load(checkpoint, map_location=device))
    model.to(device)

    test_loss, test_accuracy, preds = evaluate(test_loader, model, device, amp_dtype)
    print(f"test_loss: {test_loss:.4f}, test_accuracy: {test_accuracy:.2f}")

    run.summary["test_loss"] = test_loss
    log_predictions(run, preds.tolist(), ds_test, "test")
    print(f"Logged test results to {run.url}")
