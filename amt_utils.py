"""Compatibility access to the established AMT utility module."""
from importlib import import_module
from typing import Any


def __getattr__(name: str) -> Any:
    """Resolve legacy utility attributes lazily."""
    return getattr(import_module("model.amt_utils"), name)
