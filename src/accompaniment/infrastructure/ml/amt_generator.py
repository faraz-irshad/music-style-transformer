"""Adapter for pretrained base Anticipatory Music Transformer generation."""
from accompaniment.domain.melody import Melody
from accompaniment.domain.note import Note
from accompaniment.domain.style import Style


class AmtGenerator:
    """Run the established base-AMT generation function with injected state."""

    def __init__(
        self,
        model: object,
        control_offset: int,
        top_p: float,
        seed: int,
        max_events: int = 100_000,
    ) -> None:
        """Create a generator without loading models or other resources."""
        self.model = model
        self.control_offset = control_offset
        self.top_p = top_p
        self.seed = seed
        self.max_events = max_events

    def generate(self, melody: Melody, style: Style) -> list[Note]:
        """Generate a complete note sequence conditioned on the melody."""
        del style
        from model.amt_utils import events_to_pretty_midi
        from model.generation.generate import generate_base_amt

        melody_values = [
            (note.start, note.end, note.pitch) for note in melody.notes
        ]
        events = generate_base_amt(
            self.model,
            melody_values,
            self.control_offset,
            melody.endpoint,
            self.top_p,
            self.seed,
            self.max_events,
        )
        midi = events_to_pretty_midi(events)
        return [
            Note(note.start, note.end, note.pitch, note.velocity)
            for instrument in midi.instruments
            if not instrument.is_drum
            for note in instrument.notes
        ]
