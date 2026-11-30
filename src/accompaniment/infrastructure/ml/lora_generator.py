"""Adapter for style-specific LoRA-conditioned generation."""
from accompaniment.domain.errors import UnsupportedStyleError
from accompaniment.domain.melody import Melody
from accompaniment.domain.note import Note
from accompaniment.domain.style import Style


class LoraGenerator:
    """Run existing LoRA generation using an already prepared style model."""

    def __init__(
        self,
        model: object,
        adapter_style: Style,
        control_offset: int,
        top_p: float,
        seed: int,
        max_events: int = 100_000,
    ) -> None:
        """Create an adapter around a preloaded LoRA model."""
        self.model = model
        self.adapter_style = adapter_style
        self.control_offset = control_offset
        self.top_p = top_p
        self.seed = seed
        self.max_events = max_events

    def generate(self, melody: Melody, style: Style) -> list[Note]:
        """Generate notes with the configured style adapter."""
        if style != self.adapter_style:
            raise UnsupportedStyleError(
                f"generator has the {self.adapter_style.value} adapter, "
                f"not {style.value}"
            )
        from model.amt_utils import events_to_pretty_midi
        from model.generation.generate import generate_layer_c

        melody_values = [
            (note.start, note.end, note.pitch) for note in melody.notes
        ]
        events = generate_layer_c(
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
