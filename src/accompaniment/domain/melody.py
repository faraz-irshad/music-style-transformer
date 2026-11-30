"""Input melody model."""
from dataclasses import dataclass

from accompaniment.domain.note import Note


@dataclass
class Melody:
    """A melody consisting of ordered or unordered musical notes."""

    notes: list[Note]

    @property
    def endpoint(self) -> float:
        """Return the latest note ending, or zero for an empty melody."""
        return max((note.end for note in self.notes), default=0.0)

    @property
    def duration(self) -> float:
        """Return the melody endpoint in seconds."""
        return self.endpoint
