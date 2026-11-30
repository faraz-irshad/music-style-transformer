"""Port for accompaniment generation."""
from typing import Protocol

from accompaniment.domain.melody import Melody
from accompaniment.domain.note import Note
from accompaniment.domain.style import Style


class AccompanimentGenerator(Protocol):
    """Generate a complete note sequence for a melody and style."""

    def generate(self, melody: Melody, style: Style) -> list[Note]:
        """Return generated notes, including the melody controls."""
