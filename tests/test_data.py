import datasets
import pytest
from transformers import AutoTokenizer, DataCollatorForMultipleChoice

from art.data import INPUT_FORMATS, tokenize_choices

EXAMPLE = {
    "observation_1": "Jim went to the store.",
    "observation_2": "He had to drive back home.",
    "hypothesis_1": "He forgot his wallet.",
    "hypothesis_2": "He bought some milk.",
    "label": 0,
}

EXPECTED = {
    "chronological": "<s>Jim went to the store. {h}</s></s>He had to drive back home.</s>",
    "observations_first": (
        "<s>Jim went to the store. He had to drive back home.</s></s>{h}</s>"
    ),
    "hypothesis_only": "<s>{h}</s>",
}


@pytest.fixture(scope="module")
def tokenizer():
    return AutoTokenizer.from_pretrained("FacebookAI/roberta-base")


def collate(tokenizer, examples, input_format):
    ds = tokenize_choices(datasets.Dataset.from_list(examples), tokenizer, input_format)
    return DataCollatorForMultipleChoice(tokenizer)(list(ds))


@pytest.mark.parametrize("input_format", INPUT_FORMATS)
def test_batch_layout(tokenizer, input_format):
    other = {
        **EXAMPLE,
        "hypothesis_2": "He was very tired after a long day.",
        "label": 1,
    }
    batch = collate(tokenizer, [EXAMPLE, other], input_format)

    assert batch["input_ids"].shape == batch["attention_mask"].shape
    assert batch["input_ids"].shape[:2] == (2, 2)
    assert batch["labels"].tolist() == [0, 1]

    for i, h in enumerate(("hypothesis_1", "hypothesis_2")):
        decoded = tokenizer.decode(batch["input_ids"][0, i], skip_special_tokens=False)
        decoded = decoded.replace(tokenizer.pad_token, "")
        assert decoded == EXPECTED[input_format].format(h=EXAMPLE[h])


@pytest.mark.parametrize("input_format", INPUT_FORMATS)
def test_swapping_hypotheses_swaps_choices(tokenizer, input_format):
    swapped = {
        **EXAMPLE,
        "hypothesis_1": EXAMPLE["hypothesis_2"],
        "hypothesis_2": EXAMPLE["hypothesis_1"],
    }
    ids = collate(tokenizer, [EXAMPLE], input_format)["input_ids"][0]
    ids_swapped = collate(tokenizer, [swapped], input_format)["input_ids"][0]

    assert ids[0].tolist() == ids_swapped[1].tolist()
    assert ids[1].tolist() == ids_swapped[0].tolist()


def test_unknown_input_format(tokenizer):
    with pytest.raises(ValueError):
        collate(tokenizer, [EXAMPLE], "joint")
