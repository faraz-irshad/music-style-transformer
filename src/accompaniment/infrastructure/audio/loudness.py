"""Compatibility adapter for melody/accompaniment velocity balancing."""
from typing import Any


def balance_melody_accompaniment(
    midi: Any,
    melody_notes: list[tuple[float, float, int]],
    melody_velocity: int = 80,
    accompaniment_gain: float = 0.55,
    onset_tolerance_sec: float = 0.03,
    duration_tolerance_sec: float = 0.05,
) -> tuple[Any, dict[str, object]]:
    """Return a balanced copy using the existing implementation."""
    from model.amt_utils import balance_melody_accompaniment as legacy_balance

    return legacy_balance(
        midi,
        melody_notes,
        melody_velocity,
        accompaniment_gain,
        onset_tolerance_sec,
        duration_tolerance_sec,
    )
