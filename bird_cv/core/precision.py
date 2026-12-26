"""Inference precision, picked by a model's ``infer_options.precision``."""

import torch


def autocast(precision: str) -> torch.autocast:
    """CUDA autocast to ``"fp16"`` or ``"bf16"``; ``"fp32"`` leaves it off."""
    dtypes = {"fp32": None, "fp16": torch.float16, "bf16": torch.bfloat16}
    if precision not in dtypes:
        raise ValueError(f"precision {precision!r} must be one of {list(dtypes)}")
    dtype = dtypes[precision]
    return torch.autocast("cuda", dtype=dtype, enabled=dtype is not None)
