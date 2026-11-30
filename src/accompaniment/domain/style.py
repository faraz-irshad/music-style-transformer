"""Supported accompaniment styles."""
from enum import Enum


class Style(str, Enum):
    """A style supported by the accompaniment generators."""

    BAROQUE = "baroque"
    ROMANTIC = "romantic"
