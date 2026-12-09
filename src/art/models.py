from transformers import AutoConfig, AutoModelForMultipleChoice, PreTrainedModel


def load_model(name: str, pretrained: bool) -> PreTrainedModel:
    """Multiple-choice model with pretrained weights or random init from the same config."""
    if pretrained:
        return AutoModelForMultipleChoice.from_pretrained(name)
    return AutoModelForMultipleChoice.from_config(AutoConfig.from_pretrained(name))
