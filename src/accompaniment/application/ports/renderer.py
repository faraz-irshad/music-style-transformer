"""Port for rendering generated audio."""
from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class AudioRenderOutcome:
    """Structured outcome returned by audio renderer adapters."""

    success: bool
    backend: str
    soundfont: str
    error: str
    audio_data: bytes | None


class AudioRenderer(Protocol):
    """Render a MIDI file to an audio file."""

    def render(self, midi_data: bytes) -> AudioRenderOutcome:
        """Render MIDI bytes and return audio bytes or an explicit failure."""
