from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm, trange


def fit(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None,
    epochs: int,
    early_stopping: int,
    checkpoint_path: Path,
    log_fn,
    device: str,
    amp_dtype: torch.dtype | None = None,
) -> dict:

    best_metrics = {"val_accuracy": -np.inf, "val_loss": np.inf}
    patience = early_stopping
    scaler = torch.amp.GradScaler(device, enabled=amp_dtype == torch.float16)

    for i in trange(epochs, desc="epochs"):
        train_loss, train_accuracy = train(
            train_loader,
            model,
            optimizer,
            scheduler,
            scaler,
            log_fn,
            device,
            amp_dtype,
        )

        val_loss, val_accuracy, _ = evaluate(val_loader, model, device, amp_dtype)

        metrics = {
            "epoch": i + 1,
            "val_loss": val_loss,
            "val_accuracy": val_accuracy,
            "train_loss": train_loss,
            "train_accuracy": train_accuracy,
        }

        log_fn(metrics)

        if val_accuracy > best_metrics["val_accuracy"] or (
            val_accuracy == best_metrics["val_accuracy"]
            and val_loss < best_metrics["val_loss"]
        ):
            best_metrics = metrics
            checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), checkpoint_path)
            patience = early_stopping
        else:
            patience -= 1

        if patience <= 0:
            break

    model.load_state_dict(torch.load(checkpoint_path, weights_only=True))
    return best_metrics


def to_device(x, device):
    if isinstance(x, torch.Tensor):
        return x.to(device)
    if isinstance(x, dict):
        return {k: to_device(v, device) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return type(x)(to_device(v, device) for v in x)
    return x


def train(dataloader, model, optimizer, scheduler, scaler, log_fn, device, amp_dtype):
    size = len(dataloader.dataset)
    num_batches = len(dataloader)
    optimizer.zero_grad()

    model.train()

    train_loss, correct = 0, 0

    prog = tqdm(dataloader, "train", num_batches, leave=False)

    for batch in prog:
        batch = to_device(batch, device)

        with torch.autocast(device, dtype=amp_dtype, enabled=amp_dtype is not None):
            out = model(**batch)

        scaler.scale(out.loss).backward()
        log_fn({"lr": optimizer.param_groups[0]["lr"]})
        scaler.step(optimizer)
        scaler.update()
        if scheduler is not None:
            scheduler.step()
        optimizer.zero_grad()

        train_loss += out.loss.item()
        correct += (out.logits.argmax(-1) == batch["labels"]).sum().item()

        prog.set_postfix(loss=f"{out.loss.item():.4f}")

    train_loss /= num_batches
    accuracy = 100 * correct / size

    return train_loss, accuracy


def evaluate(dataloader, model, device, amp_dtype=None):
    """Return mean loss, accuracy in % and the predicted labels."""
    size = len(dataloader.dataset)
    num_batches = len(dataloader)
    model.eval()

    val_loss, correct = 0, 0
    preds = []

    with torch.no_grad():
        for batch in tqdm(dataloader, "eval", num_batches, leave=False):
            batch = to_device(batch, device)

            with torch.autocast(device, dtype=amp_dtype, enabled=amp_dtype is not None):
                out = model(**batch)

            pred = out.logits.argmax(-1)
            val_loss += out.loss.item()
            correct += (pred == batch["labels"]).sum().item()
            preds.append(pred.cpu())

    val_loss /= num_batches
    accuracy = 100 * correct / size
    return val_loss, accuracy, torch.cat(preds)
