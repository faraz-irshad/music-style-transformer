"""Outcome value for audio rendering."""
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class WavRenderResult:
    """Report whether a WAV render succeeded and where it was written."""

    success: bool
    backend: str
    soundfont: str
    path: str
    error: str = ""

    def __bool__(self) -> bool:
        """Return the success flag for legacy boolean checks."""
        return self.success

    def as_dict(self) -> dict[str, object]:
        """Return the result fields as a plain mapping."""
        return asdict(self)
