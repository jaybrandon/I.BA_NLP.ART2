import datasets
import wandb
from sklearn.metrics import accuracy_score

COLUMNS = ["observation_1", "hypothesis_1", "hypothesis_2", "observation_2", "label"]


def log_predictions(
    run: wandb.Run, preds: list[int], ds: datasets.Dataset, split: str = "test"
):
    """Log accuracy, confusion matrix and a table of all predictions for ``split``."""
    preds = [int(p) for p in preds]
    labels = ds["label"]

    run.summary[f"{split}_accuracy"] = 100 * accuracy_score(labels, preds)

    table = wandb.Table(columns=[*COLUMNS, "pred", "correct"])
    for x, pred in zip(ds, preds):
        table.add_data(*(x[c] for c in COLUMNS), pred, pred == x["label"])

    run.log(
        {
            f"{split}_confusion_matrix": wandb.plot.confusion_matrix(
                y_true=labels, preds=preds, class_names=["h1", "h2"]
            ),
            f"{split}_predictions": table,
        }
    )
