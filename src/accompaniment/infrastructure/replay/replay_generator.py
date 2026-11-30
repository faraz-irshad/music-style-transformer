"""Adapter that replays saved real generation outputs."""
import json
from pathlib import Path

from accompaniment.domain.errors import GenerationError
from accompaniment.domain.melody import Melody
from accompaniment.domain.note import Note
from accompaniment.domain.style import Style


class ReplayGenerator:
    """Replay only outputs explicitly indexed for a known melody and style."""

    def __init__(self, demo_root: str | Path) -> None:
        """Set the demo fixture directory without loading files."""
        self.demo_root = Path(demo_root)

    def generate(self, melody: Melody, style: Style) -> list[Note]:
        """Load a known saved MIDI result or raise a clear error."""
        manifest_path = self.demo_root / "manifest.json"
        if not manifest_path.is_file():
            raise GenerationError(
                f"No saved demo outputs are indexed in {self.demo_root}."
            )
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            melody_key = _melody_key(melody)
            relative_path = manifest[melody_key][style.value]
        except (KeyError, TypeError, ValueError) as error:
            raise GenerationError(
                "No saved real output exists for this melody and style."
            ) from error
        output_path = (self.demo_root / relative_path).resolve()
        if self.demo_root.resolve() not in output_path.parents:
            raise GenerationError("Demo manifest points outside its fixture directory.")
        if not output_path.is_file():
            raise GenerationError(f"Saved demo MIDI is missing: {output_path}")
        from accompaniment.infrastructure.midi.pretty_midi_codec import PrettyMidiCodec

        return PrettyMidiCodec().decode(output_path.read_bytes()).notes


def _melody_key(melody: Melody) -> str:
    """Return a stable exact-match key for a melody."""
    return json.dumps(
        [
            [note.start, note.end, note.pitch]
            for note in sorted(melody.notes, key=lambda item: (item.start, item.pitch))
        ],
        separators=(",", ":"),
    )
