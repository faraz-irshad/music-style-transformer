import time
import threading

import pretty_midi
import pytest

from accompaniment.application.ports.renderer import AudioRenderOutcome
from accompaniment.application.services.generation_service import GenerationService
from accompaniment.application.services.job_service import JobService
from accompaniment.application.services.upload_service import UploadService
from accompaniment.application.services.validation_service import ValidationService
from accompaniment.domain.accompaniment import Accompaniment, GenerationResult
from accompaniment.domain.errors import GenerationQueueFullError, UploadValidationError
from accompaniment.domain.melody import Melody
from accompaniment.domain.note import Note
from accompaniment.domain.style import Style
from accompaniment.domain.validation import ValidationReport
from accompaniment.infrastructure.midi.pretty_midi_codec import PrettyMidiCodec


class FakeGenerator:
    def __init__(self, notes=None, started=None, release=None):
        self.notes = notes
        self.started = started
        self.release = release

    def generate(self, melody, style):
        if self.started is not None:
            self.started.set()
            self.release.wait(timeout=2)
        return self.notes or [*melody.notes, Note(0.0, 0.5, 48, 80)]


class FakeRenderer:
    def __init__(self, outcome=None):
        self.payload = None
        self.outcome = outcome or AudioRenderOutcome(
            True, "fake", "", "", b"fake-wav"
        )

    def render(self, midi_data):
        self.payload = midi_data
        return self.outcome


def sample_melody():
    return Melody([Note(0.0, 0.5, 60), Note(0.5, 1.0, 62)])


def make_service(generator=None, renderer=None):
    return GenerationService(
        generator or FakeGenerator(),
        ValidationService(),
        PrettyMidiCodec(),
        renderer or FakeRenderer(),
    )


def midi_payload(notes):
    midi = pretty_midi.PrettyMIDI()
    instrument = pretty_midi.Instrument(program=0)
    instrument.notes = [
        pretty_midi.Note(velocity=80, pitch=pitch, start=start, end=end)
        for start, end, pitch in notes
    ]
    midi.instruments.append(instrument)
    return PrettyMidiCodec().encode(Melody([
        Note(note.start, note.end, note.pitch, note.velocity)
        for note in instrument.notes
    ]))


def test_validation_preserves_one_to_one_matching_and_reports_added_notes():
    melody = Melody([Note(0.0, 0.5, 60), Note(1.0, 1.5, 64)])
    output = [
        Note(0.02, 0.54, 60),
        Note(1.0, 1.5, 64),
        Note(0.02, 0.4, 48),
    ]

    report, accompaniment = ValidationService().validate_and_partition(
        melody, output
    )

    assert report.melody_notes_expected == 2
    assert report.melody_notes_preserved == 2
    assert report.added_note_count == 1
    assert report.is_valid
    assert accompaniment.notes == [output[2]]


def test_validation_marks_missing_melody_and_zero_added_notes_invalid():
    melody = Melody([Note(0.0, 0.5, 60), Note(0.5, 1.0, 62)])
    report = ValidationService().validate(
        melody, [Note(0.0, 0.5, 60)]
    )
    assert not report.is_valid
    assert report.melody_notes_preserved == 1
    assert report.added_note_count == 0
    assert "Only 1 of 2 melody notes were preserved." in report.reasons
    assert "No additional accompaniment notes were produced." in report.reasons


def test_validation_accepts_documented_25ms_onset_and_50ms_duration_tolerance():
    melody = Melody([Note(0.0, 0.5, 60)])
    report = ValidationService().validate(
        melody,
        [Note(0.025, 0.575, 60), Note(0.0, 0.25, 48)],
    )
    assert report.melody_notes_preserved == 1
    assert report.is_valid


def test_generation_service_runs_generator_validation_codec_and_renderer():
    renderer = FakeRenderer()
    result = make_service(renderer=renderer).run(sample_melody(), Style.BAROQUE)

    assert result.validation.is_valid
    assert result.accompaniment.notes == [Note(0.0, 0.5, 48, 80)]
    assert result.midi_data.startswith(b"MThd")
    assert result.audio_data == b"fake-wav"
    assert renderer.payload == result.midi_data


def test_generation_service_keeps_midi_when_optional_audio_render_fails():
    renderer = FakeRenderer(
        AudioRenderOutcome(False, "fake", "", "renderer unavailable", None)
    )

    result = make_service(renderer=renderer).run(sample_melody(), Style.BAROQUE)

    assert result.midi_data.startswith(b"MThd")
    assert result.audio_data is None
    assert result.audio_error == "renderer unavailable"


def test_job_service_marks_zero_accompaniment_as_failed():
    melody = sample_melody()
    service = make_service(generator=FakeGenerator(notes=melody.notes.copy()))
    jobs = JobService(service)
    try:
        submitted = jobs.submit(melody, Style.BAROQUE, "melody.mid")
        status = _wait_for_job(jobs, submitted.job_id)
        assert status.status == "failed"
        assert "No additional accompaniment notes" in status.error
    finally:
        jobs.close()


def test_job_service_enforces_bounded_queue():
    started = threading.Event()
    release = threading.Event()
    service = make_service(
        generator=FakeGenerator(started=started, release=release)
    )
    jobs = JobService(service, queue_size=1)
    try:
        first = jobs.submit(sample_melody(), Style.BAROQUE, "first.mid")
        assert started.wait(timeout=2)
        jobs.submit(sample_melody(), Style.BAROQUE, "second.mid")
        with pytest.raises(GenerationQueueFullError):
            jobs.submit(sample_melody(), Style.BAROQUE, "third.mid")
        assert jobs.get(first.job_id).status == "running"
    finally:
        release.set()
        jobs.close()


def test_upload_service_preserves_upload_limits_and_safe_filename():
    service = UploadService(PrettyMidiCodec())
    payload = midi_payload([(0.0, 0.5, 60)])

    preview = service.validate(payload, "../../melody.MIDI")
    assert preview.filename == "melody.MIDI"
    assert preview.input_note_count == 1
    assert preview.input_duration_seconds == pytest.approx(0.5)

    with pytest.raises(UploadValidationError, match="ending in .mid or .midi"):
        service.validate(payload, "melody.wav")
    with pytest.raises(UploadValidationError, match="empty"):
        service.validate(b"", "melody.mid")
    with pytest.raises(UploadValidationError, match="20 MiB"):
        service.validate(b"x" * (20 * 1024 * 1024 + 1), "melody.mid")


def test_upload_service_rejects_empty_or_overlong_melodies():
    service = UploadService(PrettyMidiCodec())
    with pytest.raises(UploadValidationError, match="no non-drum"):
        service.validate(PrettyMidiCodec().encode(Melody([])), "empty.mid")
    with pytest.raises(UploadValidationError, match="90 seconds"):
        service.validate(
            midi_payload([(0.0, 90.1, 60)]),
            "long.mid",
        )


def _wait_for_job(job_service, job_id):
    deadline = time.monotonic() + 2
    while time.monotonic() < deadline:
        job = job_service.get(job_id)
        if job.status in ("completed", "failed"):
            return job
        time.sleep(0.01)
    raise AssertionError(f"job {job_id} did not finish")
