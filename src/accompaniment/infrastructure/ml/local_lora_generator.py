"""CPU-compatible adapter for explicit style-specific local inference."""
from pathlib import Path
from tempfile import TemporaryDirectory

from accompaniment.domain.errors import GenerationError
from accompaniment.domain.melody import Melody
from accompaniment.domain.note import Note
from accompaniment.domain.style import Style
from accompaniment.infrastructure.config import Settings
from accompaniment.infrastructure.midi.pretty_midi_codec import PrettyMidiCodec


class LocalLoraGenerator:
    """Run the established local inference workflow for a selected adapter."""

    def __init__(self, settings: Settings) -> None:
        """Store typed settings without loading a model or adapter."""
        self.settings = settings
        self.codec = PrettyMidiCodec()

    def generate(self, melody: Melody, style: Style) -> list[Note]:
        """Generate MIDI with the selected style adapter on the configured device."""
        adapter_path = self.settings.adapter_paths[style.value]
        if not adapter_path.is_dir():
            raise GenerationError(
                f"The {style.value} adapter does not exist: {adapter_path}"
            )
        from model.generation.local_inference import generate_local

        with TemporaryDirectory(prefix="accompaniment-generation-") as directory:
            input_path = Path(directory) / "input.mid"
            output_path = Path(directory) / "output.mid"
            input_path.write_bytes(self.codec.encode(melody))
            generate_local(
                input_path,
                adapter_path,
                output_path,
                config_path=self.settings.config_path,
            )
            return self.codec.decode(output_path.read_bytes()).notes
