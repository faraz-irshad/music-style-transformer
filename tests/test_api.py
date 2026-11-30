import time

import pretty_midi
from fastapi.testclient import TestClient

from accompaniment.application.ports.renderer import AudioRenderOutcome
from accompaniment.application.services.generation_service import GenerationService
from accompaniment.application.services.job_service import JobService
from accompaniment.application.services.upload_service import UploadService
from accompaniment.application.services.validation_service import ValidationService
from accompaniment.domain.melody import Melody
from accompaniment.domain.note import Note
from accompaniment.domain.style import Style
from accompaniment.infrastructure.midi.pretty_midi_codec import PrettyMidiCodec
from accompaniment.interface.api.dependencies import ApiServices
from accompaniment.interface.api.main import create_app


class ApiGenerator:
    def generate(self, melody, style):
        return [*melody.notes, Note(0.0, 0.5, 48, 80)]


class ApiRenderer:
    def render(self, midi_data):
        return AudioRenderOutcome(True, "test", "", "", b"0123456789")


class FailingGenerator:
    def generate(self, melody, style):
        raise RuntimeError("model failed")


def _services(generator=None, renderer=None):
    codec = PrettyMidiCodec()
    generation = GenerationService(
        generator or ApiGenerator(),
        ValidationService(),
        codec,
        renderer or ApiRenderer(),
    )
    return ApiServices(
        mode="demo",
        jobs=JobService(generation),
        uploads=UploadService(codec),
    )


def _midi_bytes():
    midi = pretty_midi.PrettyMIDI()
    instrument = pretty_midi.Instrument(program=0)
    instrument.notes = [
        pretty_midi.Note(80, 60, 0.0, 0.5),
        pretty_midi.Note(80, 62, 0.5, 1.0),
    ]
    midi.instruments.append(instrument)
    return PrettyMidiCodec().encode(
        Melody([Note(note.start, note.end, note.pitch, note.velocity)
                for note in instrument.notes])
    )


def _wait_for_status(client, path, status):
    deadline = time.monotonic() + 2
    while time.monotonic() < deadline:
        response = client.get(path)
        if response.json()["status"] == status:
            return response
        time.sleep(0.01)
    raise AssertionError(f"{path} did not reach status {status}")


def test_health_and_fastapi_docs_are_available():
    with TestClient(create_app(_services())) as client:
        assert client.get("/api/health").json() == {"status": "ok"}
        assert client.get("/docs").status_code == 200


def test_generation_route_preserves_json_fields_and_serves_midi_ranges():
    with TestClient(create_app(_services())) as client:
        response = client.post(
            "/api/jobs?style=baroque",
            content=_midi_bytes(),
            headers={
                "Content-Type": "application/octet-stream",
                "X-Upload-Filename": "input%20melody.mid",
            },
        )
        assert response.status_code == 202
        queued = response.json()
        assert queued["filename"] == "input melody.mid"
        assert queued["status"] == "queued"
        result = _wait_for_status(client, f"/api/jobs/{queued['id']}", "completed")
        body = result.json()
        assert body["style"] == "baroque"
        assert body["input_note_count"] == 2
        assert body["melody_notes_matched"] == 2
        assert body["accompaniment_notes"] == 1
        assert body["audio_status"] == "ready"
        assert body["midi_url"] == f"/api/jobs/{queued['id']}/midi"
        assert body["wav_url"] == f"/api/jobs/{queued['id']}/wav"

        midi_response = client.get(body["midi_url"])
        assert midi_response.status_code == 200
        assert midi_response.headers["content-type"] == "audio/midi"
        assert "attachment" in midi_response.headers["content-disposition"]
        ranged = client.get(body["midi_url"], headers={"Range": "bytes=0-3"})
        assert ranged.status_code == 206
        assert ranged.content == midi_response.content[:4]
        unsatisfiable = client.get(
            body["midi_url"], headers={"Range": "bytes=99999-"}
        )
        assert unsatisfiable.status_code == 416
        audio = client.get(body["wav_url"], headers={"Range": "bytes=0-2"})
        assert audio.status_code == 206
        assert audio.content == b"012"
        assert "inline" in audio.headers["content-disposition"]


def test_preview_route_renders_input_and_supports_audio_byte_ranges():
    with TestClient(create_app(_services())) as client:
        response = client.post(
            "/api/previews",
            content=_midi_bytes(),
            headers={"X-Upload-Filename": "preview.mid"},
        )
        assert response.status_code == 202
        queued = response.json()
        ready = _wait_for_status(
            client, f"/api/previews/{queued['id']}", "ready"
        ).json()
        assert ready["input_note_count"] == 2
        assert ready["wav_url"] == f"/api/previews/{queued['id']}/wav"
        audio = client.get(ready["wav_url"], headers={"Range": "bytes=2-5"})
        assert audio.status_code == 206
        assert audio.content == b"2345"
        assert audio.headers["content-range"] == "bytes 2-5/10"


def test_api_keeps_upload_and_not_found_status_codes():
    with TestClient(create_app(_services())) as client:
        assert client.get("/api/jobs/unknown").status_code == 404
        assert client.get("/api/previews/unknown").status_code == 404
        bad_style = client.post(
            "/api/jobs?style=classical",
            content=_midi_bytes(),
            headers={"X-Upload-Filename": "melody.mid"},
        )
        assert bad_style.status_code == 400
        assert bad_style.json()["error"] == "Choose either Baroque or Romantic style."
        bad_extension = client.post(
            "/api/previews",
            content=_midi_bytes(),
            headers={"X-Upload-Filename": "melody.wav"},
        )
        assert bad_extension.status_code == 400
        assert "ending in .mid or .midi" in bad_extension.json()["error"]
        invalid_length = client.post(
            "/api/previews",
            content=_midi_bytes(),
            headers={"X-Upload-Filename": "melody.mid", "Content-Length": "abc"},
        )
        assert invalid_length.status_code == 400


def test_job_midi_survives_optional_audio_render_failure():
    renderer = ApiRenderer()
    renderer.render = lambda midi_data: AudioRenderOutcome(
        False, "test", "", "audio unavailable", None
    )
    with TestClient(create_app(_services(renderer=renderer))) as client:
        response = client.post(
            "/api/jobs?style=romantic",
            content=_midi_bytes(),
            headers={"X-Upload-Filename": "melody.mid"},
        )
        queued = response.json()
        job = _wait_for_status(client, f"/api/jobs/{queued['id']}", "completed")
        assert job.json()["audio_status"] == "failed"
        assert job.json()["audio_error"] == "audio unavailable"
        assert client.get(job.json()["midi_url"]).status_code == 200
        wav = client.get(f"/api/jobs/{queued['id']}/wav")
        assert wav.status_code == 404
        assert wav.json()["error"] == "WAV rendering is not available for this job."


def test_generation_exception_is_reported_as_failed_job():
    with TestClient(create_app(_services(generator=FailingGenerator()))) as client:
        response = client.post(
            "/api/jobs?style=baroque",
            content=_midi_bytes(),
            headers={"X-Upload-Filename": "melody.mid"},
        )
        queued = response.json()
        failed = _wait_for_status(client, f"/api/jobs/{queued['id']}", "failed")
        assert failed.json()["error"] == "RuntimeError: model failed"
        assert client.get(f"/api/jobs/{queued['id']}/midi").status_code == 409


def test_preview_render_failure_is_reported_without_generation():
    renderer = ApiRenderer()
    renderer.render = lambda midi_data: AudioRenderOutcome(
        False, "test", "", "preview failed", None
    )
    with TestClient(create_app(_services(renderer=renderer))) as client:
        response = client.post(
            "/api/previews",
            content=_midi_bytes(),
            headers={"X-Upload-Filename": "melody.mid"},
        )
        queued = response.json()
        failed = _wait_for_status(client, f"/api/previews/{queued['id']}", "failed")
        assert failed.json()["error"] == "preview failed"
        assert "wav_url" not in failed.json()
        assert client.get(f"/api/previews/{queued['id']}/wav").status_code == 409


def test_api_output_counting_is_one_to_one_with_timing_tolerances():
    class DuplicateMelodyGenerator:
        def generate(self, melody, style):
            return [
                Note(0.0, 0.5, 60),
                Note(0.0, 0.5, 60),
                Note(0.5, 1.0, 62),
            ]

    with TestClient(create_app(_services(generator=DuplicateMelodyGenerator()))) as client:
        response = client.post(
            "/api/jobs?style=baroque",
            content=_midi_bytes(),
            headers={"X-Upload-Filename": "melody.mid"},
        )
        queued = response.json()
        completed = _wait_for_status(
            client, f"/api/jobs/{queued['id']}", "completed"
        ).json()
        assert completed["melody_notes_matched"] == 2
        assert completed["accompaniment_notes"] == 1
