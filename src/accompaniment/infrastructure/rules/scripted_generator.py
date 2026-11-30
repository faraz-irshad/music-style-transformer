"""Adapter for the deterministic rule-based generator."""
from accompaniment.domain.melody import Melody
from accompaniment.domain.note import Note
from accompaniment.domain.style import Style


class ScriptedGenerator:
    """Generate a complete MIDI note sequence using Layer A rules."""

    def __init__(self, seed: int = 42) -> None:
        """Create the scripted generator without external side effects."""
        self.seed = seed

    def generate(self, melody: Melody, style: Style) -> list[Note]:
        """Generate scripted accompaniment while preserving melody notes."""
        from model.generation.generate import generate_layer_a

        melody_values = [
            (note.start, note.end, note.pitch) for note in melody.notes
        ]
        midi = generate_layer_a(melody_values, style.value, self.seed)
        return [
            Note(note.start, note.end, note.pitch, note.velocity)
            for instrument in midi.instruments
            if not instrument.is_drum
            for note in instrument.notes
        ]
