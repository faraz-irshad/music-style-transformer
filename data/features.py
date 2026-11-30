"""Compatibility access to research feature extraction."""
from importlib import import_module
from typing import Any


def __getattr__(name: str) -> Any:
    """Resolve feature attributes from the layered research package."""
    return getattr(import_module("accompaniment.research.data.features"), name)
