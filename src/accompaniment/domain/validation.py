"""Generation validation report."""
from dataclasses import dataclass, field


@dataclass
class ValidationReport:
    """Summarize melody preservation and accompaniment validation."""

    melody_notes_expected: int
    melody_notes_preserved: int
    added_note_count: int
    is_valid: bool
    reasons: list[str] = field(default_factory=list)
