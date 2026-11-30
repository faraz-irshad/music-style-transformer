"""Generated accompaniment and result models."""
from dataclasses import dataclass, field

from accompaniment.domain.melody import Melody
from accompaniment.domain.note import Note
from accompaniment.domain.style import Style
from accompaniment.domain.validation import ValidationReport


@dataclass
class Accompaniment:
    """Generated accompaniment notes."""

    notes: list[Note] = field(default_factory=list)


@dataclass
class GenerationResult:
    """The output of generating and validating an accompaniment."""

    melody: Melody
    style: Style
    accompaniment: Accompaniment
    validation: ValidationReport
    midi_data: bytes
    audio_data: bytes | None = None
    audio_error: str | None = None
    render_backend: str = ""
    soundfont: str = ""
