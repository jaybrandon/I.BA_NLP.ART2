import re

import datasets
from transformers import PreTrainedTokenizerBase

HYPOTHESES = ("hypothesis_1", "hypothesis_2")

INPUT_FORMATS = {
    "chronological": lambda x, h: (f"{x['observation_1']} {h}", x["observation_2"]),
    "observations_first": lambda x, h: (
        f"{x['observation_1']} {x['observation_2']}",
        h,
    ),
    "hypothesis_only": lambda x, h: (h,),
}


def get_dataset() -> datasets.DatasetDict:
    ds = datasets.load_dataset("amarfurt/art-nlp-hs26")

    cols = ["observation_1", "observation_2", *HYPOTHESES]

    def has_empty_field(x):
        return any(not re.search(r"\w", x[c]) for c in cols)

    # Train set contains empty hypotheses
    ds["train"] = ds["train"].filter(lambda x: not has_empty_field(x))

    ds = ds.map(lambda x: {"label": x["label"] - 1})

    return ds


def tokenize_choices(
    ds: datasets.DatasetDict | datasets.Dataset,
    tokenizer: PreTrainedTokenizerBase,
    input_format: str = "chronological",
):
    """Tokenize every example into one sequence per hypothesis (see ``INPUT_FORMATS``)."""
    if input_format not in INPUT_FORMATS:
        raise ValueError(f"Unknown input_format: {input_format}")
    to_segments = INPUT_FORMATS[input_format]

    def tokenize(x):
        segments = zip(*(to_segments(x, x[h]) for h in HYPOTHESES))
        return tokenizer(*map(list, segments))

    return ds.map(tokenize).select_columns(["input_ids", "attention_mask", "label"])
