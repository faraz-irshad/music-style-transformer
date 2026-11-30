"""FluidSynth audio renderer adapter."""
from pathlib import Path

from accompaniment.infrastructure.audio.result import WavRenderResult


class FluidSynthRenderer:
    """Render MIDI using the existing FluidSynth backend."""

    def __init__(self, sample_rate: int = 44100, soundfont_path: str | None = None) -> None:
        """Store renderer options without initializing FluidSynth."""
        self.sample_rate = sample_rate
        self.soundfont_path = soundfont_path

    def render(self, midi_path: Path, output_path: Path) -> WavRenderResult:
        """Render a MIDI file to WAV and return its explicit result."""
        import pretty_midi
        from model.amt_utils import render_wav

        midi = pretty_midi.PrettyMIDI(str(midi_path))
        return render_wav(
            midi,
            str(output_path),
            sr=self.sample_rate,
            soundfont_path=self.soundfont_path,
            backend="fluidsynth",
        )
