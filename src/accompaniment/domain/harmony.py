"""Harmonic planning value objects."""
from dataclasses import dataclass
from typing import Literal

_PITCH_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")


@dataclass(frozen=True)
class PlannedChord:
    """A chord assigned to a time range in a harmonic plan."""

    bar_index: int
    start: float
    end: float
    degree: int
    root_pc: int
    quality: str
    pitch_classes: tuple[int, ...]


@dataclass(frozen=True)
class HarmonicPlan:
    """A key and a sequence of planned chords."""

    tonic: int
    mode: Literal["major", "minor"]
    chords: tuple[PlannedChord, ...]

    @property
    def key(self) -> str:
        """Return a display name for the plan's key."""
        return f"{_PITCH_NAMES[self.tonic]} {self.mode}"

    def as_dict(self) -> dict[str, object]:
        """Return the plan using the established report representation."""
        return {
            "key": self.key,
            "tonic": self.tonic,
            "mode": self.mode,
            "chords": [
                {
                    "bar_index": chord.bar_index,
                    "start_sec": chord.start,
                    "end_sec": chord.end,
                    "degree": chord.degree,
                    "root": _PITCH_NAMES[chord.root_pc],
                    "quality": chord.quality,
                    "pitch_classes": list(chord.pitch_classes),
                }
                for chord in self.chords
            ],
        }
