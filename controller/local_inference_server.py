"""Local HTTP controller for single-melody accompaniment generation."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import math
from pathlib import Path
import queue
import re
import threading
from typing import Callable
from urllib.parse import parse_qs, unquote, urlsplit
import uuid

import pretty_midi
import yaml

from model.amt_utils import render_wav
from model.generation.local_inference import (
    generate_local,
    load_melody,
    validate_adapter,
)


ROOT = Path(__file__).resolve().parents[1]
MAX_UPLOAD_BYTES = 20 * 1024 * 1024
MAX_MELODY_SECONDS = 90.0
MAX_MELODY_NOTES = 20_000
JOB_ID_PATTERN = re.compile(r"^[0-9a-f]{32}$")
STYLES = ("baroque", "romantic")


class UploadValidationError(ValueError):
    """Raised when an uploaded melody is invalid or outside documented limits."""


class GenerationQueueFullError(RuntimeError):
    """Raised when the bounded local generation queue has no available slot."""


def validate_midi_upload(
    payload: bytes,
    filename: str,
) -> tuple[str, list[tuple[float, float, int]], float]:
    """Validate MIDI content, note count, duration, and safe display filename."""
    if not payload:
        raise UploadValidationError("The uploaded MIDI file is empty.")
    if len(payload) > MAX_UPLOAD_BYTES:
        raise UploadValidationError("MIDI uploads must be 20 MiB or smaller.")

    safe_filename = Path(filename.replace("\\", "/")).name
    if not safe_filename or safe_filename in (".", ".."):
        safe_filename = "melody.mid"
    if Path(safe_filename).suffix.lower() not in (".mid", ".midi"):
        raise UploadValidationError("Upload a MIDI file ending in .mid or .midi.")

    try:
        midi = pretty_midi.PrettyMIDI(midi_file=io.BytesIO(payload))
    except Exception as error:
        raise UploadValidationError(
            "The upload could not be parsed as a valid MIDI file."
        ) from error

    melody = [
        (float(note.start), float(note.end), int(note.pitch))
        for instrument in midi.instruments
        if not instrument.is_drum
        for note in instrument.notes
    ]
    if not melody:
        raise UploadValidationError("The MIDI file has no non-drum melody notes.")
    if len(melody) > MAX_MELODY_NOTES:
        raise UploadValidationError(
            f"MIDI melodies are limited to {MAX_MELODY_NOTES:,} notes."
        )
    duration = max(end for _start, end, _pitch in melody)
    if not math.isfinite(duration) or duration > MAX_MELODY_SECONDS:
        raise UploadValidationError(
            f"MIDI melodies must be no longer than {MAX_MELODY_SECONDS:g} seconds."
        )
    return safe_filename, sorted(melody), duration


@dataclass
class GenerationJob:
    job_id: str
    filename: str
    style: str
    input_path: Path
    output_path: Path
    note_count: int
    duration: float
    status: str = "queued"
    message: str = "Queued for local CPU generation."
    error: str | None = None
    audio_status: str = "pending"
    audio_error: str | None = None
    total_output_notes: int | None = None
    melody_notes_matched: int | None = None
    accompaniment_notes: int | None = None


@dataclass
class InputPreview:
    preview_id: str
    filename: str
    input_path: Path
    wav_path: Path
    note_count: int
    duration: float
    status: str = "queued"
    error: str | None = None


class GenerationJobs:
    """In-memory job queue with one worker for generation and audio rendering."""

    def __init__(
        self,
        config_path: str | Path = ROOT / "config.yaml",
        adapter_paths: dict[str, str | Path] | None = None,
        output_root: str | Path = ROOT / "results" / "local_inference",
        generator: Callable = generate_local,
        renderer: Callable = render_wav,
    ) -> None:
        self.config_path = Path(config_path).resolve()
        if not self.config_path.is_file():
            raise FileNotFoundError(f"model configuration does not exist: {self.config_path}")
        with self.config_path.open(encoding="utf-8") as source:
            config = yaml.safe_load(source)
        try:
            model_name = config["model"]["name"]
        except (TypeError, KeyError) as error:
            raise ValueError(f"configuration has no model.name: {self.config_path}") from error
        self.adapters = adapter_paths or {
            "baroque": ROOT / "artifacts" / "adapter_baroque" / "final",
            "romantic": ROOT / "artifacts" / "adapter_romantic" / "final",
        }
        self.adapters = {
            style: validate_adapter(path, model_name)
            for style, path in self.adapters.items()
        }
        if set(self.adapters) != set(STYLES):
            raise ValueError("Both explicit Baroque and Romantic local adapters are required.")

        self.output_root = Path(output_root).resolve()
        self.output_root.mkdir(parents=True, exist_ok=True)
        self.rendering = config.get("rendering", {})
        self.generator = generator
        self.renderer = renderer
        self._jobs: dict[str, GenerationJob] = {}
        self._lock = threading.Lock()
        self._previews: dict[str, InputPreview] = {}
        self._queue: queue.Queue[tuple[str, str] | None] = queue.Queue(maxsize=3)
        self._worker = threading.Thread(
            target=self._work, name="local-inference-worker", daemon=True
        )
        self._worker.start()

    def close(self) -> None:
        self._queue.put(None)
        self._worker.join(timeout=2)

    def submit(self, style: str, filename: str, payload: bytes) -> dict:
        if style not in STYLES:
            raise UploadValidationError("Choose either Baroque or Romantic style.")
        safe_filename, melody, duration = validate_midi_upload(payload, filename)
        job_id = uuid.uuid4().hex
        job_dir = self.output_root / job_id
        job_dir.mkdir(mode=0o700, parents=False, exist_ok=False)
        input_path = job_dir / "input.mid"
        output_path = job_dir / f"{style}.mid"
        with input_path.open("xb") as destination:
            destination.write(payload)
        job = GenerationJob(
            job_id=job_id,
            filename=safe_filename,
            style=style,
            input_path=input_path,
            output_path=output_path,
            note_count=len(melody),
            duration=duration,
        )
        with self._lock:
            self._jobs[job_id] = job
        try:
            self._queue.put_nowait(("generation", job_id))
        except queue.Full as error:
            with self._lock:
                self._jobs.pop(job_id, None)
            input_path.unlink(missing_ok=True)
            job_dir.rmdir()
            raise GenerationQueueFullError(
                "The local generation queue is full. Wait for the current jobs to finish."
            ) from error
        return self.get(job_id)

    def submit_preview(self, filename: str, payload: bytes) -> dict:
        safe_filename, melody, duration = validate_midi_upload(payload, filename)
        preview_id = uuid.uuid4().hex
        preview_dir = self.output_root / "previews"
        preview_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        preview_dir = preview_dir / preview_id
        preview_dir.mkdir(mode=0o700, exist_ok=False)
        input_path = preview_dir / "input.mid"
        wav_path = preview_dir / "input.wav"
        with input_path.open("xb") as destination:
            destination.write(payload)
        preview = InputPreview(
            preview_id=preview_id,
            filename=safe_filename,
            input_path=input_path,
            wav_path=wav_path,
            note_count=len(melody),
            duration=duration,
        )
        with self._lock:
            self._previews[preview_id] = preview
        try:
            self._queue.put_nowait(("preview", preview_id))
        except queue.Full as error:
            with self._lock:
                self._previews.pop(preview_id, None)
            input_path.unlink(missing_ok=True)
            preview_dir.rmdir()
            raise GenerationQueueFullError(
                "The local rendering queue is full. Wait for the current jobs to finish."
            ) from error
        return self.get_preview(preview_id)

    def get(self, job_id: str) -> dict | None:
        if not JOB_ID_PATTERN.fullmatch(job_id):
            return None
        with self._lock:
            job = self._jobs.get(job_id)
            return None if job is None else self._serialize(job)

    def get_preview(self, preview_id: str) -> dict | None:
        if not JOB_ID_PATTERN.fullmatch(preview_id):
            return None
        with self._lock:
            preview = self._previews.get(preview_id)
            return None if preview is None else self._serialize_preview(preview)

    @staticmethod
    def _serialize_preview(preview: InputPreview) -> dict:
        result = {
            "id": preview.preview_id,
            "filename": preview.filename,
            "status": preview.status,
            "input_note_count": preview.note_count,
            "input_duration_seconds": preview.duration,
            "error": preview.error,
        }
        if preview.status == "ready":
            result["wav_url"] = f"/api/previews/{preview.preview_id}/wav"
        return result

    @staticmethod
    def _serialize(job: GenerationJob) -> dict:
        result = {
            "id": job.job_id,
            "filename": job.filename,
            "style": job.style,
            "status": job.status,
            "message": job.message,
            "input_note_count": job.note_count,
            "input_duration_seconds": job.duration,
            "audio_status": job.audio_status,
            "audio_error": job.audio_error,
            "total_output_notes": job.total_output_notes,
            "melody_notes_matched": job.melody_notes_matched,
            "accompaniment_notes": job.accompaniment_notes,
            "error": job.error,
        }
        if job.status == "completed":
            result["midi_url"] = f"/api/jobs/{job.job_id}/midi"
            if job.audio_status == "ready":
                result["wav_url"] = f"/api/jobs/{job.job_id}/wav"
        return result

    def _set(self, job_id: str, **values) -> None:
        with self._lock:
            job = self._jobs[job_id]
            for key, value in values.items():
                setattr(job, key, value)

    def _work(self) -> None:
        while True:
            task = self._queue.get()
            try:
                if task is None:
                    return
                task_kind, task_id = task
                if task_kind == "preview":
                    self._run_preview(task_id)
                else:
                    self._run_job(task_id)
            finally:
                self._queue.task_done()

    def _render_midi_to_wav(self, midi_path: Path, wav_path: Path):
        midi = pretty_midi.PrettyMIDI(str(midi_path))
        return self.renderer(
            midi,
            str(wav_path),
            sr=int(self.rendering.get("sample_rate", 44100)),
            soundfont_path=self.rendering.get("soundfont_path"),
            backend=self.rendering.get("backend", "fluidsynth"),
        )

    def _run_preview(self, preview_id: str) -> None:
        with self._lock:
            preview = self._previews[preview_id]
            input_path = preview.input_path
            wav_path = preview.wav_path
        self._set_preview(preview_id, status="rendering", error=None)
        try:
            result = self._render_midi_to_wav(input_path, wav_path)
            if not result.success:
                raise RuntimeError(result.error or "Audio renderer failed.")
            if not wav_path.is_file() or wav_path.stat().st_size == 0:
                raise RuntimeError("Audio renderer returned success without a WAV file.")
            self._set_preview(preview_id, status="ready", error=None)
        except Exception as error:
            self._set_preview(
                preview_id,
                status="failed",
                error=f"{type(error).__name__}: {error}",
            )

    def _set_preview(self, preview_id: str, **values) -> None:
        with self._lock:
            preview = self._previews[preview_id]
            for key, value in values.items():
                setattr(preview, key, value)

    def _run_job(self, job_id: str) -> None:
        with self._lock:
            job = self._jobs[job_id]
            input_path = job.input_path
            output_path = job.output_path
            style = job.style
        try:
            self._set(
                job_id,
                status="generating",
                message=f"Generating with the trained {style.title()} adapter on CPU.",
            )
            self.generator(
                input_path,
                self.adapters[style],
                output_path,
                config_path=self.config_path,
            )
            self._set(
                job_id,
                status="rendering",
                message="MIDI is ready. Attempting optional WAV rendering.",
            )
            self._render_and_count(job_id, input_path, output_path)
            with self._lock:
                job = self._jobs[job_id]
                audio_status = job.audio_status
                accompaniment_notes = job.accompaniment_notes
            if audio_status == "ready":
                message = "Generation and audio rendering completed."
            else:
                message = "MIDI ready; audio rendering unavailable or failed."
            if accompaniment_notes == 0:
                message += " No additional accompaniment notes were produced."
            self._set(job_id, status="completed", message=message)
        except Exception as error:
            self._set(
                job_id,
                status="failed",
                message="Generation failed.",
                error=f"{type(error).__name__}: {error}",
            )

    def _render_and_count(self, job_id: str, input_path: Path, midi_path: Path) -> None:
        wav_path = midi_path.with_suffix(".wav")
        try:
            render_result = self._render_midi_to_wav(midi_path, wav_path)
            if (
                render_result.success
                and wav_path.is_file()
                and wav_path.stat().st_size > 0
            ):
                audio_status, audio_error = "ready", None
            elif render_result.success:
                audio_status = "failed"
                audio_error = "Audio renderer returned success without a WAV file."
            else:
                audio_status, audio_error = "failed", render_result.error
        except Exception as error:
            audio_status, audio_error = "failed", f"{type(error).__name__}: {error}"

        try:
            input_notes = load_melody(input_path)
            output_midi = pretty_midi.PrettyMIDI(str(midi_path))
            output_notes = [
                (float(note.start), float(note.end), int(note.pitch))
                for instrument in output_midi.instruments
                if not instrument.is_drum
                for note in instrument.notes
            ]
            matched, accompaniment = _subtract_melody(input_notes, output_notes)
            self._set(
                job_id,
                audio_status=audio_status,
                audio_error=audio_error,
                total_output_notes=len(output_notes),
                melody_notes_matched=matched,
                accompaniment_notes=accompaniment,
            )
        except Exception as error:
            self._set(
                job_id,
                audio_status=audio_status,
                audio_error=audio_error,
                total_output_notes=None,
                melody_notes_matched=None,
                accompaniment_notes=None,
                error=f"Could not inspect generated MIDI note counts: {error}",
            )


def _subtract_melody(
    melody: list[tuple[float, float, int]],
    output: list[tuple[float, float, int]],
) -> tuple[int, int]:
    """One-to-one pitch/onset/duration matching at the generation tolerances."""
    from anticipation.config import TIME_RESOLUTION

    onset_tolerance = max(1, round(0.025 * TIME_RESOLUTION)) / TIME_RESOLUTION
    duration_tolerance = max(1, round(0.05 * TIME_RESOLUTION)) / TIME_RESOLUTION
    unmatched = set(range(len(output)))
    matched_count = 0
    for start, end, pitch in sorted(melody):
        candidates = [
            index
            for index in unmatched
            if output[index][2] == pitch
            and abs(output[index][0] - start) <= onset_tolerance
            and abs((output[index][1] - output[index][0]) - (end - start))
            <= duration_tolerance
        ]
        if not candidates:
            continue
        selected = min(
            candidates,
            key=lambda index: (
                abs(output[index][0] - start)
                + abs((output[index][1] - output[index][0]) - (end - start)),
                index,
            ),
        )
        unmatched.remove(selected)
        matched_count += 1
    return matched_count, len(unmatched)


class LocalInferenceHandler(BaseHTTPRequestHandler):
    server: "LocalInferenceHTTPServer"

    def _json(self, status: int, value: dict) -> None:
        payload = json.dumps(value).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(payload)

    def _serve_file(self, path: Path, content_type: str, filename: str) -> None:
        if not path.is_file():
            self._json(404, {"error": "Audio file is unavailable."})
            return
        size = path.stat().st_size
        start, end = 0, size - 1
        range_header = self.headers.get("Range")
        status = 200
        if range_header:
            match = re.fullmatch(r"bytes=(\d*)-(\d*)", range_header.strip())
            if not match or size == 0:
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{size}")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            first, last = match.groups()
            if first:
                start = int(first)
                end = min(int(last), size - 1) if last else size - 1
            elif last:
                suffix_length = int(last)
                start = max(0, size - suffix_length)
            if start >= size or end < start:
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{size}")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            status = 206
        length = end - start + 1
        with path.open("rb") as audio_file:
            audio_file.seek(start)
            payload = audio_file.read(length)
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        disposition = "inline" if content_type == "audio/wav" else "attachment"
        self.send_header(
            "Content-Disposition", f'{disposition}; filename="{filename}"'
        )
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Accept-Ranges", "bytes")
        if status == 206:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(payload)

    def do_GET(self) -> None:
        parsed = urlsplit(self.path)
        if parsed.path == "/api/health":
            self._json(200, {"status": "ok"})
            return
        preview_match = re.fullmatch(
            r"/api/previews/([0-9a-f]{32})(?:/(wav))?", parsed.path
        )
        if preview_match:
            preview_id, artifact = preview_match.groups()
            preview = self.server.jobs.get_preview(preview_id)
            if preview is None:
                self._json(404, {"error": "Input preview not found."})
                return
            if artifact is None:
                self._json(200, preview)
                return
            if preview["status"] != "ready":
                self._json(409, {"error": "Input audio preview is not ready."})
                return
            path = self.server.jobs.output_root / "previews" / preview_id / "input.wav"
            self._serve_file(path, "audio/wav", f"{preview_id}-input.wav")
            return
        match = re.fullmatch(r"/api/jobs/([0-9a-f]{32})(?:/(midi|wav))?", parsed.path)
        if not match:
            self._json(404, {"error": "Not found."})
            return
        job_id, artifact = match.groups()
        job = self.server.jobs.get(job_id)
        if job is None:
            self._json(404, {"error": "Generation job not found."})
            return
        if artifact is None:
            self._json(200, job)
            return

        if job["status"] != "completed":
            self._json(409, {"error": "The generation result is not ready yet."})
            return
        path = self.server.jobs.output_root / job_id / (
            f"{job['style']}.mid" if artifact == "midi" else f"{job['style']}.wav"
        )
        if artifact == "wav" and job["audio_status"] != "ready":
            self._json(404, {"error": "WAV rendering is not available for this job."})
            return
        if not path.is_file():
            self._json(404, {"error": "Result file is unavailable."})
            return
        if artifact == "wav":
            self._serve_file(path, "audio/wav", f"{job_id}-{job['style']}.wav")
        else:
            self._serve_file(path, "audio/midi", f"{job_id}-{job['style']}.mid")

    def do_POST(self) -> None:
        parsed = urlsplit(self.path)
        if parsed.path not in ("/api/jobs", "/api/previews"):
            self._json(404, {"error": "Not found."})
            return
        style = parse_qs(parsed.query).get("style", [""])[0]
        try:
            content_length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self._json(400, {"error": "Invalid Content-Length."})
            return
        if content_length <= 0 or content_length > MAX_UPLOAD_BYTES:
            self._json(
                413 if content_length > MAX_UPLOAD_BYTES else 400,
                {"error": "Upload must be non-empty and no larger than 20 MiB."},
            )
            return
        try:
            payload = self.rfile.read(content_length)
            if len(payload) != content_length:
                raise UploadValidationError("Upload ended before all bytes arrived.")
            filename = unquote(
                self.headers.get("X-Upload-Filename", "melody.mid")
            )
            if parsed.path == "/api/previews":
                job = self.server.jobs.submit_preview(filename, payload)
            else:
                job = self.server.jobs.submit(style, filename, payload)
        except UploadValidationError as error:
            self._json(400, {"error": str(error)})
            return
        except GenerationQueueFullError as error:
            self._json(429, {"error": str(error)})
            return
        except Exception as error:
            self._json(500, {"error": f"Could not queue generation: {error}"})
            return
        self._json(202, job)

    def log_message(self, format: str, *args) -> None:
        print(f"[http] {self.address_string()} {format % args}")


class LocalInferenceHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, address: tuple[str, int], jobs: GenerationJobs) -> None:
        self.jobs = jobs
        super().__init__(address, LocalInferenceHandler)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args(argv)
    if args.host not in ("127.0.0.1", "localhost", "::1"):
        parser.error("The local inference server must bind to localhost.")

    jobs = GenerationJobs()
    server = LocalInferenceHTTPServer((args.host, args.port), jobs)
    print(f"Local inference API listening at http://{args.host}:{args.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping local inference API.")
    finally:
        server.server_close()
        jobs.close()


if __name__ == "__main__":
    main()
