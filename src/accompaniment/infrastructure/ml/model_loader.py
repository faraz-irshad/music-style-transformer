"""Lazy adapters around the existing model-loading safeguards."""
from typing import Any


def load_clean_base(
    model_name: str,
    device: str,
    torch_dtype: Any | None = None,
) -> Any:
    """Load a clean pretrained base model using the established loader."""
    from model.generation.generate import load_clean_base as legacy_load_clean_base

    return legacy_load_clean_base(model_name, device, torch_dtype)


def assert_no_lora(model: Any, label: str) -> None:
    """Reject a model containing LoRA modules where the base is required."""
    from model.generation.generate import _assert_no_lora

    _assert_no_lora(model, label)
