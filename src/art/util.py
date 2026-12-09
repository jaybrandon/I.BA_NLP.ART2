import os
import random

import numpy as np
import torch

SEED = 42


def set_seeds(seed: int = SEED):
    """
    Set seed for various random generators.

    RandomGenerators affected: ``HASHSEED``, ``random``, ``torch``, ``torch.cuda``,
    ``numpy.random``
    :param seed: Integer seed to set random generators to
    :raises ValueError: If the seed is not an integer
    """
    if not isinstance(seed, int):
        raise ValueError(f"Expect seed to be an integer, but got {type(seed)}")
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)


def get_env(key: str, default=None) -> str:
    env = os.environ.get(key)
    if not env:
        if default:
            return default
        raise ValueError(f"{key} environment variable is not set")
    return env


def get_device() -> str:
    if torch.accelerator.is_available():
        return torch.accelerator.current_accelerator().type
    return "cpu"


def get_amp_dtype(device: str) -> torch.dtype | None:
    """Mixed-precision dtype for ``device``: bf16 if supported, else fp16, None on CPU."""
    if device != "cuda":
        return None
    return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
