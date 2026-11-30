"""Explicit NumPy audio renderer adapter."""
from pathlib import Path

from accompaniment.infrastructure.audio.result import WavRenderResult


class NumpyRenderer:
    """Render MIDI with the existing additive-sine fallback."""

    def __init__(self, sample_rate: int = 22050) -> None:
        """Store the sample rate without allocating audio resources."""
        self.sample_rate = sample_rate

    def render(self, midi_path: Path, output_path: Path) -> WavRenderResult:
        """Render a MIDI file to WAV using the NumPy backend."""
        import pretty_midi
        from model.amt_utils import render_wav

        midi = pretty_midi.PrettyMIDI(str(midi_path))
        return render_wav(
            midi,
            str(output_path),
            sr=self.sample_rate,
            backend="numpy",
        )
