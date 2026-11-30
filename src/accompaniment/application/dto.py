"""Transport-neutral application data transfer objects."""
from dataclasses import dataclass

from accompaniment.domain.accompaniment import GenerationResult
from accompaniment.domain.melody import Melody
from accompaniment.domain.style import Style


@dataclass
class JobStatus:
    """Current state and optional result for a generation job."""

    job_id: str
    filename: str
    style: Style
    status: str
    message: str
    input_note_count: int
    input_duration_seconds: float
    stage: str | None = None
    result: GenerationResult | None = None
    error: str | None = None


@dataclass
class InputPreview:
    """Validated input melody and metadata for a preview request."""

    preview_id: str
    filename: str
    melody: Melody
    input_note_count: int
    input_duration_seconds: float
    status: str = "queued"
    error: str | None = None
