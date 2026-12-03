"""MODEL: MIDI parsing, validation, and audio rendering."""

from dataclasses import asdict, dataclass
from dataclasses import dataclass
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from typing import Protocol
import io
import os
import math
import pretty_midi
import uuid


# Source: src/accompaniment/domain/note.py
@dataclass
class Note:
    """A MIDI note represented by its onset, offset, pitch, and velocity."""

    start: float
    end: float
    pitch: int
    velocity: int = 64


# Source: src/accompaniment/domain/style.py
class Style(str, Enum):
    """A style supported by the accompaniment generators."""

    BAROQUE = "baroque"
    ROMANTIC = "romantic"


# Source: src/accompaniment/domain/melody.py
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


# Source: src/accompaniment/domain/validation.py
@dataclass
class ValidationReport:
    """Summarize melody preservation and accompaniment validation."""

    melody_notes_expected: int
    melody_notes_preserved: int
    added_note_count: int
    is_valid: bool
    reasons: list[str] = field(default_factory=list)


# Source: src/accompaniment/domain/errors.py
class DomainError(Exception):
    """Base class for invalid domain operations."""


class InvalidMelodyError(DomainError, ValueError):
    """Raised when a melody does not meet domain requirements."""


class UnsupportedStyleError(DomainError, ValueError):
    """Raised when a style is not supported."""


class GenerationError(DomainError, RuntimeError):
    """Raised when accompaniment generation cannot complete."""


class UploadValidationError(DomainError, ValueError):
    """Raised when an uploaded melody is invalid or outside documented limits."""


class GenerationQueueFullError(DomainError, RuntimeError):
    """Raised when the bounded generation queue has no available slot."""


# Source: src/accompaniment/domain/accompaniment.py
@dataclass
class Accompaniment:
    """Generated accompaniment notes."""

    notes: list[Note] = field(default_factory=list)


@dataclass
class GenerationResult:
    """The output of generating and validating an accompaniment."""

    melody: Melody
    style: Style
    accompaniment: Accompaniment
    validation: ValidationReport
    midi_data: bytes
    audio_data: bytes | None = None
    audio_error: str | None = None
    render_backend: str = ""
    soundfont: str = ""


# Source: src/accompaniment/application/ports/midi_codec.py
class MidiCodec(Protocol):
    """Convert between MIDI bytes and domain melodies."""

    def decode(self, payload: bytes) -> Melody:
        """Decode MIDI bytes into a melody."""

    def encode(self, melody: Melody) -> bytes:
        """Encode a melody into MIDI bytes."""


# Source: src/accompaniment/application/ports/renderer.py
@dataclass(frozen=True)
class AudioRenderOutcome:
    """Structured outcome returned by audio renderer adapters."""

    success: bool
    backend: str
    soundfont: str
    error: str
    audio_data: bytes | None


class AudioRenderer(Protocol):
    """Render a MIDI file to an audio file."""

    def render(self, midi_data: bytes) -> AudioRenderOutcome:
        """Render MIDI bytes and return audio bytes or an explicit failure."""


# Source: src/accompaniment/infrastructure/audio/result.py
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


# Source: src/accompaniment/infrastructure/midi/pretty_midi_codec.py
class PrettyMidiCodec:
    """Decode and encode MIDI files using PrettyMIDI."""

    def decode(self, payload: bytes) -> Melody:
        """Decode non-drum notes from MIDI bytes."""
        midi = pretty_midi.PrettyMIDI(midi_file=io.BytesIO(payload))
        notes = [
            Note(note.start, note.end, note.pitch, note.velocity)
            for instrument in midi.instruments
            if not instrument.is_drum
            for note in instrument.notes
        ]
        return Melody(sorted(notes, key=lambda item: (item.start, item.pitch)))

    def encode(self, melody: Melody) -> bytes:
        """Encode melody notes as a single-track MIDI file."""
        midi = pretty_midi.PrettyMIDI()
        instrument = pretty_midi.Instrument(program=0)
        instrument.notes = [
            pretty_midi.Note(
                velocity=note.velocity,
                pitch=note.pitch,
                start=note.start,
                end=note.end,
            )
            for note in melody.notes
        ]
        midi.instruments.append(instrument)
        buffer = io.BytesIO()
        midi.write(buffer)
        return buffer.getvalue()


# Source: src/accompaniment/infrastructure/audio/loudness.py
def _balance_melody_accompaniment(
    midi: Any,
    melody_notes: list[tuple[float, float, int]],
    melody_velocity: int = 80,
    accompaniment_gain: float = 0.55,
    onset_tolerance_sec: float = 0.03,
    duration_tolerance_sec: float = 0.05,
) -> tuple[Any, dict[str, object]]:
    """Return a balanced copy using the existing implementation."""
    return balance_melody_accompaniment(
        midi,
        melody_notes,
        melody_velocity,
        accompaniment_gain,
        onset_tolerance_sec,
        duration_tolerance_sec,
    )


# Source: src/accompaniment/infrastructure/audio/numpy_renderer.py
class NumpyRenderer:
    """Render MIDI with the existing additive-sine fallback."""

    def __init__(self, sample_rate: int = 22050) -> None:
        """Store the sample rate without allocating audio resources."""
        self.sample_rate = sample_rate

    def render(self, midi_data: bytes) -> AudioRenderOutcome:
        """Render MIDI bytes to WAV bytes using the NumPy backend."""
        import pretty_midi

        with TemporaryDirectory(prefix="accompaniment-audio-") as directory:
            midi_path = Path(directory) / "input.mid"
            wav_path = Path(directory) / "output.wav"
            midi_path.write_bytes(midi_data)
            midi = pretty_midi.PrettyMIDI(str(midi_path))
            result = render_wav(
                midi,
                str(wav_path),
                sr=self.sample_rate,
                backend="numpy",
            )
            if not result.success:
                return AudioRenderOutcome(
                    False, result.backend, result.soundfont, result.error, None
                )
            if not wav_path.is_file() or wav_path.stat().st_size == 0:
                return AudioRenderOutcome(
                    False,
                    result.backend,
                    result.soundfont,
                    "Audio renderer returned success without a WAV file.",
                    None,
                )
            return AudioRenderOutcome(
                True,
                result.backend,
                result.soundfont,
                "",
                wav_path.read_bytes(),
            )


# Source: src/accompaniment/infrastructure/audio/fluidsynth_renderer.py
class FluidSynthRenderer:
    """Render MIDI using the existing FluidSynth backend."""

    def __init__(self, sample_rate: int = 44100, soundfont_path: str | None = None) -> None:
        """Store renderer options without initializing FluidSynth."""
        self.sample_rate = sample_rate
        self.soundfont_path = soundfont_path

    def render(self, midi_data: bytes) -> AudioRenderOutcome:
        """Render MIDI bytes and return WAV bytes with explicit status."""
        import pretty_midi

        with TemporaryDirectory(prefix="accompaniment-audio-") as directory:
            midi_path = Path(directory) / "input.mid"
            wav_path = Path(directory) / "output.wav"
            midi_path.write_bytes(midi_data)
            midi = pretty_midi.PrettyMIDI(str(midi_path))
            result = render_wav(
                midi,
                str(wav_path),
                sr=self.sample_rate,
                soundfont_path=self.soundfont_path,
                backend="fluidsynth",
            )
            if not result.success:
                return AudioRenderOutcome(
                    False, result.backend, result.soundfont, result.error, None
                )
            if not wav_path.is_file() or wav_path.stat().st_size == 0:
                return AudioRenderOutcome(
                    False,
                    result.backend,
                    result.soundfont,
                    "Audio renderer returned success without a WAV file.",
                    None,
                )
            return AudioRenderOutcome(
                True,
                result.backend,
                result.soundfont,
                "",
                wav_path.read_bytes(),
            )


# Source: src/accompaniment/application/services/validation_service.py
ONSET_TOLERANCE_SECONDS = 0.025
DURATION_TOLERANCE_SECONDS = 0.05


class ValidationService:
    """Validate a generated note sequence against its input melody."""

    def validate(
        self,
        melody: Melody,
        generated_notes: list[Note],
    ) -> ValidationReport:
        """Return melody-preservation and added-accompaniment findings."""
        report, _accompaniment = self.validate_and_partition(
            melody, generated_notes
        )
        return report

    def validate_and_partition(
        self,
        melody: Melody,
        generated_notes: list[Note],
    ) -> tuple[ValidationReport, Accompaniment]:
        """Validate output once and separate unmatched notes as accompaniment."""
        unmatched = set(range(len(generated_notes)))
        matched_count = 0
        for expected in sorted(melody.notes, key=lambda note: (note.start, note.pitch)):
            candidates = [
                index
                for index in unmatched
                if generated_notes[index].pitch == expected.pitch
                and abs(generated_notes[index].start - expected.start)
                <= ONSET_TOLERANCE_SECONDS
                and abs(
                    (generated_notes[index].end - generated_notes[index].start)
                    - (expected.end - expected.start)
                )
                <= DURATION_TOLERANCE_SECONDS
            ]
            if not candidates:
                continue
            selected = min(
                candidates,
                key=lambda index: (
                    abs(generated_notes[index].start - expected.start)
                    + abs(
                        (generated_notes[index].end - generated_notes[index].start)
                        - (expected.end - expected.start)
                    ),
                    index,
                ),
            )
            unmatched.remove(selected)
            matched_count += 1

        added_notes = [
            note for index, note in enumerate(generated_notes) if index in unmatched
        ]
        reasons: list[str] = []
        if matched_count != len(melody.notes):
            reasons.append(
                f"Only {matched_count} of {len(melody.notes)} melody notes were preserved."
            )
        if not added_notes:
            reasons.append("No additional accompaniment notes were produced.")
        report = ValidationReport(
            melody_notes_expected=len(melody.notes),
            melody_notes_preserved=matched_count,
            added_note_count=len(added_notes),
            is_valid=matched_count == len(melody.notes) and bool(added_notes),
            reasons=reasons,
        )
        return report, Accompaniment(added_notes)


# Source: src/accompaniment/application/services/upload_service.py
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


# Source: model/amt_utils.py (WAV rendering helpers)
def _synthesise_audio_numpy(pm, sr: int):
    """Return additive-sine audio for an explicitly selected fallback backend."""
    import numpy as np

    duration = pm.get_end_time()
    if duration <= 0:
        duration = 1.0
    n_samples = int(duration * sr) + sr  # +1 s tail
    audio = np.zeros(n_samples, dtype=np.float32)

    for inst in pm.instruments:
        if inst.is_drum:
            continue
        for note in inst.notes:
            freq = 440.0 * (2.0 ** ((note.pitch - 69) / 12.0))
            start = int(note.start * sr)
            end = int(note.end * sr)
            end = min(end, n_samples)
            if start >= end:
                continue
            t = np.arange(end - start, dtype=np.float32) / sr
            # Sine with simple ADSR envelope
            env = np.ones_like(t)
            attack = int(0.01 * sr)
            release = int(0.05 * sr)
            if attack > 0:
                env[:min(attack, len(t))] = np.linspace(0, 1, min(attack, len(t)))
            if release > 0 and len(t) > release:
                env[-release:] = np.linspace(1, 0, release)
            vel = (note.velocity / 127.0) * 0.15
            audio[start:end] += np.sin(2 * np.pi * freq * t) * env * vel

    return audio

def _write_wav(audio, path: str, sr: int) -> None:
    import numpy as np
    import scipy.io.wavfile as wf
    import uuid

    samples = np.asarray(audio, dtype=np.float64).reshape(-1)
    if samples.size == 0:
        raise ValueError("renderer produced empty audio")
    if not np.isfinite(samples).all():
        raise ValueError("renderer produced non-finite audio")
    peak = float(np.max(np.abs(samples)))
    if peak <= 1e-8:
        raise ValueError("renderer produced silent audio")
    if peak > 1.0:
        samples = samples / peak
    pcm = np.rint(samples * 32767).clip(-32768, 32767).astype(np.int16)
    if not np.any(pcm):
        raise ValueError("renderer produced silent int16 audio")
    destination = Path(path)
    temporary = destination.with_name(
        f".{destination.name}.{uuid.uuid4().hex}.tmp.wav"
    )
    try:
        wf.write(str(temporary), sr, pcm)
        os.replace(temporary, destination)
    finally:
        if temporary.exists():
            temporary.unlink()

def synthesise_wav_numpy(pm, path: str, sr: int = 22050) -> None:
    """Render additive-sine WAV; callers must explicitly select this backend."""
    _write_wav(_synthesise_audio_numpy(pm, sr), path, sr)

def render_wav(
    pm,
    path: str,
    sr: int = 44100,
    soundfont_path: str | None = None,
    backend: str = "fluidsynth",
) -> WavRenderResult:
    """Render with the selected backend and return its explicit outcome."""
    if backend not in ("fluidsynth", "numpy"):
        raise ValueError("backend must be 'fluidsynth' or 'numpy'")
    if sr <= 0:
        raise ValueError("sample rate must be positive")
    if backend == "numpy" and soundfont_path is not None:
        raise ValueError("SoundFont selection applies only to the fluidsynth backend")
    if soundfont_path is not None and not Path(soundfont_path).is_file():
        raise FileNotFoundError(f"SoundFont does not exist: {soundfont_path}")
    if soundfont_path:
        soundfont = str(Path(soundfont_path).resolve())
    elif backend == "fluidsynth":
        try:
            import pretty_midi.fluidsynth as fluidsynth
            soundfont = f"library-default:{fluidsynth.DEFAULT_SF2}"
        except Exception:
            soundfont = "library-default:unresolved"
    else:
        soundfont = "not-used"
    try:
        if backend == "fluidsynth":
            audio = pm.fluidsynth(fs=sr, sf2_path=soundfont_path)
        else:
            audio = _synthesise_audio_numpy(pm, sr)
        _write_wav(audio, path, sr)
        return WavRenderResult(True, backend, soundfont, str(path))
    except Exception as exc:
        return WavRenderResult(
            False, backend, soundfont, str(path),
            f"{type(exc).__name__}: {exc}",
        )

def balance_melody_accompaniment(
    pm,
    melody_notes: list[tuple[float, float, int]],
    melody_velocity: int = 80,
    accompaniment_gain: float = 0.55,
    onset_tolerance_sec: float = 0.03,
    duration_tolerance_sec: float = 0.05,
) -> tuple[object, dict[str, object]]:
    """Return a velocity-balanced copy; source timing and pitches are untouched."""
    import copy
    import math

    if not 1 <= melody_velocity <= 127:
        raise ValueError("melody_velocity must be in [1, 127]")
    if not math.isfinite(accompaniment_gain) or not 0 <= accompaniment_gain <= 1:
        raise ValueError("accompaniment_gain must be finite and in [0, 1]")
    if (
        not math.isfinite(onset_tolerance_sec)
        or not math.isfinite(duration_tolerance_sec)
        or onset_tolerance_sec < 0
        or duration_tolerance_sec < 0
    ):
        raise ValueError("matching tolerances must be finite and non-negative")

    balanced = copy.deepcopy(pm)
    generated = [
        note
        for instrument in balanced.instruments
        if not instrument.is_drum
        for note in instrument.notes
    ]
    unmatched = set(range(len(generated)))
    matched = 0
    for start, end, pitch in sorted(melody_notes):
        candidates = [
            index for index in unmatched
            if generated[index].pitch == pitch
            and abs(generated[index].start - start) <= onset_tolerance_sec
            and abs(generated[index].end - end) <= duration_tolerance_sec
        ]
        if not candidates:
            continue
        index = min(
            candidates,
            key=lambda i: (
                abs(generated[i].start - start)
                + abs(generated[i].end - end),
                i,
            ),
        )
        generated[index].velocity = melody_velocity
        unmatched.remove(index)
        matched += 1
    for index in unmatched:
        generated[index].velocity = max(
            0, min(127, round(generated[index].velocity * accompaniment_gain))
        )
    return balanced, {
        "enabled": True,
        "melody_notes_expected": len(melody_notes),
        "melody_notes_matched": matched,
        "melody_velocity": melody_velocity,
        "accompaniment_gain": accompaniment_gain,
        "onset_tolerance_sec": onset_tolerance_sec,
        "duration_tolerance_sec": duration_tolerance_sec,
        "transformed_fields": ["velocity"],
    }
