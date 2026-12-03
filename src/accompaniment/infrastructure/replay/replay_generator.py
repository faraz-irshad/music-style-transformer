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

    @property
    def has_examples(self) -> bool:
        """Return True when at least one demo example is indexed."""
        manifest_path = self.demo_root / "manifest.json"
        if not manifest_path.is_file():
            return False
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            return bool(manifest)
        except (ValueError, OSError):
            return False

    def generate(self, melody: Melody, style: Style) -> list[Note]:
        """Load a known saved MIDI result or raise a clear error."""
        manifest_path = self.demo_root / "manifest.json"
        if not manifest_path.is_file() or not self.has_examples:
            raise GenerationError(
                "No demo examples yet. "
                "Run scripts/add_demo_example.py to add real outputs."
            )
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            melody_key = _melody_key(melody)
            entry = manifest[melody_key][style.value]
        except (KeyError, TypeError, ValueError) as error:
            raise GenerationError(
                "No saved real output exists for this melody and style."
            ) from error
        relative_path = (
            entry.get("output_midi") if isinstance(entry, dict) else entry
        )
        if not isinstance(relative_path, str) or not relative_path:
            raise GenerationError("Demo manifest has no valid output MIDI path.")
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
