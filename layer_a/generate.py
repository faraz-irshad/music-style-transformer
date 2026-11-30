"""Compatibility access to the established Layer A implementation."""
from importlib import import_module
from typing import Any


def __getattr__(name: str) -> Any:
    """Resolve Layer A attributes lazily."""
    return getattr(import_module("model.layer_a.generate"), name)
