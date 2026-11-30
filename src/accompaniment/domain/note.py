"""Musical note value object."""
from dataclasses import dataclass


@dataclass
class Note:
    """A MIDI note represented by its onset, offset, pitch, and velocity."""

    start: float
    end: float
    pitch: int
    velocity: int = 64
