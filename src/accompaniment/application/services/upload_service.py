"""MIDI upload validation and input preview construction."""
import math
from pathlib import Path
import uuid

from accompaniment.application.dto import InputPreview
from accompaniment.application.ports.midi_codec import MidiCodec
from accompaniment.domain.errors import UploadValidationError
from accompaniment.domain.melody import Melody

MAX_UPLOAD_BYTES = 20 * 1024 * 1024
MAX_MELODY_SECONDS = 90.0
MAX_MELODY_NOTES = 20_000


class UploadService:
    """Validate uploaded MIDI data using the established local-server limits."""

    def __init__(self, midi_codec: MidiCodec) -> None:
        """Set the MIDI decoder without performing I/O."""
        self.midi_codec = midi_codec

    def validate(self, payload: bytes, filename: str) -> InputPreview:
        """Validate MIDI content and return a normalized input preview."""
        if not payload:
            raise UploadValidationError("The uploaded MIDI file is empty.")
        if len(payload) > MAX_UPLOAD_BYTES:
            raise UploadValidationError("MIDI uploads must be 20 MiB or smaller.")
        safe_filename = Path(filename.replace("\\", "/")).name
        if not safe_filename or safe_filename in (".", ".."):
            safe_filename = "melody.mid"
        if Path(safe_filename).suffix.lower() not in (".mid", ".midi"):
            raise UploadValidationError(
                "Upload a MIDI file ending in .mid or .midi."
            )
        try:
            melody = self.midi_codec.decode(payload)
        except Exception as error:
            raise UploadValidationError(
                "The upload could not be parsed as a valid MIDI file."
            ) from error
        if not melody.notes:
            raise UploadValidationError("The MIDI file has no non-drum melody notes.")
        if len(melody.notes) > MAX_MELODY_NOTES:
            raise UploadValidationError(
                f"MIDI melodies are limited to {MAX_MELODY_NOTES:,} notes."
            )
        duration = melody.endpoint
        if not math.isfinite(duration) or duration > MAX_MELODY_SECONDS:
            raise UploadValidationError(
                f"MIDI melodies must be no longer than {MAX_MELODY_SECONDS:g} seconds."
            )
        return InputPreview(
            preview_id=uuid.uuid4().hex,
            filename=safe_filename,
            melody=melody,
            input_note_count=len(melody.notes),
            input_duration_seconds=duration,
        )
