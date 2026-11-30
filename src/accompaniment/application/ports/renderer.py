"""Port for rendering generated audio."""
from pathlib import Path
from typing import Protocol


class AudioRenderOutcome(Protocol):
    """Structured outcome returned by audio renderer adapters."""

    success: bool
    backend: str
    soundfont: str
    path: str
    error: str


class AudioRenderer(Protocol):
    """Render a MIDI file to an audio file."""

    def render(self, midi_path: Path, output_path: Path) -> AudioRenderOutcome:
        """Render MIDI and return the renderer's explicit result."""
