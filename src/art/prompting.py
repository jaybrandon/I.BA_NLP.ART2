import datasets
import torch
from tqdm import tqdm
from transformers import PreTrainedTokenizerBase

PROMPTS = {
    "basic": "Choose the more plausible hypothesis. Answer with 1 or 2.",
    "abductive": (
        "Each example is a short story: Observation 1 happens first, one of the "
        "hypotheses happens next, and Observation 2 happens last. Choose the "
        "hypothesis that best explains how the story gets from Observation 1 to "
        "Observation 2. Answer with 1 or 2."
    ),
}

USER_TEMPLATE = (
    "Observation 1: {observation_1}\n"
    "Observation 2: {observation_2}\n"
    "Hypothesis 1: {hypothesis_1}\n"
    "Hypothesis 2: {hypothesis_2}"
)

THINK_END = "</think>"


def build_messages(x: dict, prompt: str, shots: list[dict]) -> list[dict]:
    """Chat with the system prompt, one user/assistant turn per few-shot example and the query."""
    if prompt not in PROMPTS:
        raise ValueError(f"Unknown prompt: {prompt}")

    messages = [{"role": "system", "content": PROMPTS[prompt]}]

    for shot in shots:
        messages.append({"role": "user", "content": USER_TEMPLATE.format(**shot)})
        messages.append({"role": "assistant", "content": str(shot["label"] + 1)})
    messages.append({"role": "user", "content": USER_TEMPLATE.format(**x)})

    return messages


def render(
    tokenizer: PreTrainedTokenizerBase, messages: list[dict], thinking: bool
) -> str:
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=thinking
    )


def answer_token_ids(tokenizer: PreTrainedTokenizerBase) -> list[int]:
    ids = [tokenizer.encode(a, add_special_tokens=False) for a in ("1", "2")]

    if any(len(i) != 1 for i in ids):
        raise ValueError(f"Answers must be single tokens, got {ids}")

    return [i[0] for i in ids]


def _encode(tokenizer, texts, device):
    return tokenizer(
        texts, padding=True, add_special_tokens=False, return_tensors="pt"
    ).to(device)


@torch.inference_mode()
def score(
    model,
    tokenizer: PreTrainedTokenizerBase,
    texts: list[str],
    batch_size: int,
) -> tuple[list[int], list[float], list[float]]:
    """Pick the answer from the next-token probabilities of "1" vs "2".

    Returns predictions (0/1), p(h2) renormalized over the two answers, and the
    answer mass p("1") + p("2") over the full vocabulary.
    """
    ids = answer_token_ids(tokenizer)

    preds, p_h2, mass = [], [], []

    for i in tqdm(range(0, len(texts), batch_size), desc="score"):
        enc = _encode(tokenizer, texts[i : i + batch_size], model.device)

        logits = model(**enc, logits_to_keep=1).logits[:, -1].float()

        p = logits.softmax(-1)[:, ids]
        preds += p.argmax(-1).tolist()
        p_h2 += (p[:, 1] / p.sum(-1)).tolist()
        mass += p.sum(-1).tolist()
    return preds, p_h2, mass


@torch.inference_mode()
def think(
    model,
    tokenizer: PreTrainedTokenizerBase,
    texts: list[str],
    batch_size: int,
    **generate_kwargs,
) -> tuple[list[str], list[int], list[bool]]:
    """Generate the thinking for each prompt until </think> or the token budget.

    Returns the thoughts, their lengths in tokens and whether they were truncated.
    """
    think_end = tokenizer.convert_tokens_to_ids(THINK_END)

    thoughts, n_tokens, truncated = [], [], []

    for i in tqdm(range(0, len(texts), batch_size), desc="think"):
        enc = _encode(tokenizer, texts[i : i + batch_size], model.device)

        out = model.generate(
            **enc,
            eos_token_id=[think_end, tokenizer.eos_token_id],
            pad_token_id=tokenizer.pad_token_id,
            **generate_kwargs,
        )

        for row in out[:, enc["input_ids"].shape[1] :]:
            text = tokenizer.decode(row, skip_special_tokens=True)

            thoughts.append(text.split(THINK_END)[0].strip())
            n_tokens.append(int((row != tokenizer.pad_token_id).sum()))
            truncated.append(think_end not in row)

    return thoughts, n_tokens, truncated


def predict(
    model,
    tokenizer: PreTrainedTokenizerBase,
    ds: datasets.Dataset,
    prompt: str,
    shots: list[dict],
    batch_size: int,
    thinking: bool = False,
    generate_kwargs: dict | None = None,
) -> dict[str, list]:
    texts = [render(tokenizer, build_messages(x, prompt, shots), thinking) for x in ds]
    out = {}

    if thinking:
        thoughts, out["thinking_tokens"], out["truncated"] = think(
            model, tokenizer, texts, batch_size, **(generate_kwargs or {})
        )

        texts = [f"{t}{th}\n{THINK_END}\n\n" for t, th in zip(texts, thoughts)]
        out["thoughts"] = thoughts

    out["preds"], out["p_h2"], out["answer_mass"] = score(
        model, tokenizer, texts, batch_size
    )
    return out
