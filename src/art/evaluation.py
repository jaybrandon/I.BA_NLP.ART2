import datasets
import wandb
from sklearn.metrics import accuracy_score

COLUMNS = ["observation_1", "hypothesis_1", "hypothesis_2", "observation_2", "label"]


def log_predictions(
    run: wandb.Run,
    preds: list[int],
    ds: datasets.Dataset,
    split: str = "test",
    extra: dict[str, list] | None = None,
):
    """Log accuracy, confusion matrix and a table of all predictions for ``split``.

    ``extra`` adds one table column per key (one value per example).
    """
    preds = [int(p) for p in preds]
    labels = ds["label"]
    extra = extra or {}

    run.summary[f"{split}_accuracy"] = 100 * accuracy_score(labels, preds)

    table = wandb.Table(columns=[*COLUMNS, "pred", "correct", *extra])
    for i, (x, pred) in enumerate(zip(ds, preds)):
        table.add_data(
            *(x[c] for c in COLUMNS),
            pred,
            pred == x["label"],
            *(v[i] for v in extra.values()),
        )

    run.log(
        {
            f"{split}_confusion_matrix": wandb.plot.confusion_matrix(
                y_true=labels, preds=preds, class_names=["h1", "h2"]
            ),
            f"{split}_predictions": table,
        }
    )
