import pytest
from transformers import AutoTokenizer

from art.prompting import PROMPTS, answer_token_ids, build_messages, render

EXAMPLE = {
    "observation_1": "Jim went to the store.",
    "observation_2": "He had to drive back home.",
    "hypothesis_1": "He forgot his wallet.",
    "hypothesis_2": "He bought some milk.",
    "label": 0,
}


@pytest.fixture(scope="module")
def tokenizer():
    return AutoTokenizer.from_pretrained("Qwen/Qwen3.5-9B")


def test_answers_are_distinct_single_tokens(tokenizer):
    ids = answer_token_ids(tokenizer)
    assert len(set(ids)) == 2


@pytest.mark.parametrize(
    "thinking, suffix", [(False, "<think>\n\n</think>\n\n"), (True, "<think>\n")]
)
def test_render_thinking_mode(tokenizer, thinking, suffix):
    text = render(tokenizer, build_messages(EXAMPLE, "basic", []), thinking)
    assert text.endswith(f"<|im_start|>assistant\n{suffix}")


@pytest.mark.parametrize("prompt", PROMPTS)
def test_few_shot_messages(prompt):
    shots = [{**EXAMPLE, "label": 1}, EXAMPLE]
    messages = build_messages(EXAMPLE, prompt, shots)

    assert len(messages) == 2 * len(shots) + 2
    assert messages[0] == {"role": "system", "content": PROMPTS[prompt]}
    assert [m["content"] for m in messages[2:-1:2]] == ["2", "1"]
    assert messages[-1]["role"] == "user"
    assert EXAMPLE["hypothesis_2"] in messages[-1]["content"]


def test_unknown_prompt():
    with pytest.raises(ValueError):
        build_messages(EXAMPLE, "unknown", [])
