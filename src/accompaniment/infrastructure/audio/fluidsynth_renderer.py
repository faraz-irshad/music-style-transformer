"""FluidSynth audio renderer adapter."""
from pathlib import Path
from tempfile import TemporaryDirectory

from accompaniment.application.ports.renderer import AudioRenderOutcome


class FluidSynthRenderer:
    """Render MIDI using the existing FluidSynth backend."""

    def __init__(self, sample_rate: int = 44100, soundfont_path: str | None = None) -> None:
        """Store renderer options without initializing FluidSynth."""
        self.sample_rate = sample_rate
        self.soundfont_path = soundfont_path

    def render(self, midi_data: bytes) -> AudioRenderOutcome:
        """Render MIDI bytes and return WAV bytes with explicit status."""
        import pretty_midi
        from model.amt_utils import render_wav

        with TemporaryDirectory(prefix="accompaniment-audio-") as directory:
            midi_path = Path(directory) / "input.mid"
            wav_path = Path(directory) / "output.wav"
            midi_path.write_bytes(midi_data)
            midi = pretty_midi.PrettyMIDI(str(midi_path))
            result = render_wav(
                midi,
                str(wav_path),
                sr=self.sample_rate,
                soundfont_path=self.soundfont_path,
                backend="fluidsynth",
            )
            if not result.success:
                return AudioRenderOutcome(
                    False, result.backend, result.soundfont, result.error, None
                )
            if not wav_path.is_file() or wav_path.stat().st_size == 0:
                return AudioRenderOutcome(
                    False,
                    result.backend,
                    result.soundfont,
                    "Audio renderer returned success without a WAV file.",
                    None,
                )
            return AudioRenderOutcome(
                True,
                result.backend,
                result.soundfont,
                "",
                wav_path.read_bytes(),
            )
