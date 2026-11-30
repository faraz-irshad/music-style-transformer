"""Compatibility access to research skyline extraction."""
from importlib import import_module
from typing import Any


def __getattr__(name: str) -> Any:
    """Resolve skyline attributes from the layered research package."""
    return getattr(import_module("accompaniment.research.data.skyline"), name)
