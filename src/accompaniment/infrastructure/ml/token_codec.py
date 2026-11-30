"""Anticipation token conversion adapter."""
from accompaniment.domain.note import Note


class TokenCodec:
    """Convert melody notes and Anticipation event tokens."""

    def __init__(self, control_offset: int) -> None:
        """Create a codec for the configured control-token offset."""
        self.control_offset = control_offset

    def melody_notes_to_controls(self, notes: list[Note]) -> list[int]:
        """Convert domain notes to Anticipation melody controls."""
        from model.amt_utils import melody_notes_to_controls

        values = [(note.start, note.end, note.pitch) for note in notes]
        return melody_notes_to_controls(values, self.control_offset)

    def notes_to_events(self, notes: list[Note]) -> list[int]:
        """Encode notes as Anticipation event tokens."""
        from model.amt_utils import notes_to_events

        return notes_to_events(notes)

    def events_to_pretty_midi(self, events: list[int]):
        """Decode Anticipation event tokens to a PrettyMIDI object."""
        from model.amt_utils import events_to_pretty_midi

        return events_to_pretty_midi(events)
