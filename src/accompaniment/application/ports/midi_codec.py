"""Port for MIDI input and output."""
from typing import Protocol

from accompaniment.domain.melody import Melody


class MidiCodec(Protocol):
    """Convert between MIDI bytes and domain melodies."""

    def decode(self, payload: bytes) -> Melody:
        """Decode MIDI bytes into a melody."""

    def encode(self, melody: Melody) -> bytes:
        """Encode a melody into MIDI bytes."""
