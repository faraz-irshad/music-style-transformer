"""CONTROLLER: HTTP API, queue, and demo replay wiring."""

from .config import Settings
from .midi import FluidSynthRenderer
from .midi import GenerationQueueFullError
from .midi import GenerationQueueFullError, UploadValidationError
from .midi import InputPreview
from .midi import GenerationResult
from .midi import MAX_UPLOAD_BYTES
from .midi import Melody
from .midi import NumpyRenderer
from .midi import PrettyMidiCodec
from .midi import Style
from .midi import UploadService
from .midi import ValidationService
from .neural import GenerationService
from .neural import LocalLoraGenerator
from .neural import ReplayGenerator
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from copy import copy
from dataclasses import dataclass
from fastapi import APIRouter, Depends, Header
from fastapi import APIRouter, Depends, Request
from fastapi import APIRouter, Request
from fastapi import FastAPI
from fastapi import Request
from fastapi.responses import JSONResponse
from fastapi.responses import JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pathlib import Path
from pydantic import BaseModel
from queue import Full, Queue
from urllib.parse import unquote
import os
import re
import threading
import uuid


# Source: src/accompaniment/application/dto.py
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


# Source: src/accompaniment/application/services/job_service.py
class JobService:
    """Run generation jobs on one worker with a bounded pending queue."""

    def __init__(
        self,
        generation_service: GenerationService,
        queue_size: int = 3,
    ) -> None:
        """Start the worker and create an in-memory job table."""
        self.generation_service = generation_service
        self._queue: Queue[tuple[str, str, Melody, Style | None] | None] = Queue(
            maxsize=queue_size
        )
        self._jobs: dict[str, JobStatus] = {}
        self._previews: dict[str, InputPreview] = {}
        self._preview_audio: dict[str, bytes] = {}
        self._lock = threading.Lock()
        self._worker = threading.Thread(
            target=self._work,
            name="accompaniment-job-worker",
            daemon=True,
        )
        self._worker.start()

    def submit(
        self,
        melody: Melody,
        style: Style,
        filename: str,
    ) -> JobStatus:
        """Queue a unique generation job or raise when the queue is full."""
        job_id = uuid.uuid4().hex
        job = JobStatus(
            job_id=job_id,
            filename=filename,
            style=style,
            status="queued",
            message="Queued for generation.",
            input_note_count=len(melody.notes),
            input_duration_seconds=melody.endpoint,
        )
        with self._lock:
            self._jobs[job_id] = job
        try:
            self._queue.put_nowait(("job", job_id, melody, style))
        except Full as error:
            with self._lock:
                self._jobs.pop(job_id, None)
            raise GenerationQueueFullError(
                "The local generation queue is full. Wait for the current jobs to finish."
            ) from error
        return copy(job)

    def submit_preview(self, preview: InputPreview) -> InputPreview:
        """Queue audio rendering for a validated input melody."""
        with self._lock:
            self._previews[preview.preview_id] = copy(preview)
        try:
            self._queue.put_nowait(
                ("preview", preview.preview_id, preview.melody, None)
            )
        except Full as error:
            with self._lock:
                self._previews.pop(preview.preview_id, None)
            raise GenerationQueueFullError(
                "The local rendering queue is full. Wait for the current jobs to finish."
            ) from error
        return copy(preview)

    def get(self, job_id: str) -> JobStatus | None:
        """Return a snapshot of a known job, or ``None`` if it is unknown."""
        with self._lock:
            job = self._jobs.get(job_id)
            return None if job is None else copy(job)

    def get_preview(self, preview_id: str) -> InputPreview | None:
        """Return a snapshot of a known preview request."""
        with self._lock:
            preview = self._previews.get(preview_id)
            return None if preview is None else copy(preview)

    def get_preview_audio(self, preview_id: str) -> bytes | None:
        """Return completed preview audio bytes."""
        with self._lock:
            return self._preview_audio.get(preview_id)

    def close(self) -> None:
        """Stop the worker after already-queued jobs are processed."""
        self._queue.put(None)
        self._worker.join(timeout=2)

    def _work(self) -> None:
        """Process queue entries and update their job states."""
        while True:
            task = self._queue.get()
            try:
                if task is None:
                    return
                task_kind, task_id, melody, style = task
                if task_kind == "preview":
                    self._run_preview(task_id, melody)
                else:
                    self._run_job(task_id, melody, style)
            finally:
                self._queue.task_done()

    def _run_job(
        self,
        job_id: str,
        melody: Melody,
        style: Style | None,
    ) -> None:
        """Run one generation job and publish its result or failure."""
        if style is None:
            self._set(job_id, status="failed", message="Generation failed.", error="Missing style.")
            return
        self._set(job_id, status="running", message="Generation is running.")
        try:
            result = self.generation_service.run(
                melody,
                style,
                on_stage=lambda stage: self._set(
                    job_id,
                    stage=stage,
                    message=(
                        "Generating accompaniment."
                        if stage == "generating"
                        else "Rendering output audio."
                    ),
                ),
            )
            if result.validation.is_valid:
                self._set(
                    job_id,
                    status="completed",
                    message="Generation completed.",
                    result=result,
                    stage=None,
                )
            else:
                self._set(
                    job_id,
                    status="failed",
                    message="Generation validation failed.",
                    result=result,
                    stage=None,
                    error=" ".join(result.validation.reasons),
                )
        except Exception as error:
            self._set(
                job_id,
                status="failed",
                message="Generation failed.",
                error=f"{type(error).__name__}: {error}",
                stage=None,
            )

    def _run_preview(self, preview_id: str, melody: Melody) -> None:
        """Render and store audio for one validated input preview."""
        with self._lock:
            preview = self._previews[preview_id]
            preview.status = "rendering"
        try:
            midi_data = self.generation_service.midi_codec.encode(melody)
            rendered = self.generation_service.renderer.render(midi_data)
            if not rendered.success or rendered.audio_data is None:
                error = rendered.error or "Audio renderer did not return WAV data."
                self._set_preview(preview_id, status="failed", error=error)
                return
            with self._lock:
                self._preview_audio[preview_id] = rendered.audio_data
                self._previews[preview_id].status = "ready"
        except Exception as error:
            self._set_preview(
                preview_id,
                status="failed",
                error=f"{type(error).__name__}: {error}",
            )

    def _set_preview(self, preview_id: str, **values: object) -> None:
        """Update a preview while holding the table lock."""
        with self._lock:
            preview = self._previews[preview_id]
            for key, value in values.items():
                setattr(preview, key, value)

    def _set(self, job_id: str, **values: object) -> None:
        """Update a job while holding the table lock."""
        with self._lock:
            job = self._jobs[job_id]
            for key, value in values.items():
                setattr(job, key, value)


# Source: src/accompaniment/interface/api/dependencies.py
PROJECT_ROOT = Path(__file__).resolve().parents[4]


@dataclass
class ApiServices:
    """Application services attached to a FastAPI application."""

    mode: str
    jobs: JobService
    uploads: UploadService
    demo_ready: bool | None = None

    def close(self) -> None:
        """Stop background workers."""
        self.jobs.close()


def build_api_services(
    mode: str | None = None,
    config_path: str | Path | None = None,
) -> ApiServices:
    """Wire application ports to the configured real or demo adapters."""
    selected_mode = mode or os.environ.get("ACCOMPANIMENT_MODE", "real")
    if selected_mode not in ("real", "demo"):
        raise ValueError("ACCOMPANIMENT_MODE must be 'real' or 'demo'.")
    settings = Settings.from_yaml(config_path or PROJECT_ROOT / "config.yaml")
    codec = PrettyMidiCodec()
    if selected_mode == "demo":
        generator = ReplayGenerator(PROJECT_ROOT / "data" / "demo")
    else:
        generator = LocalLoraGenerator(settings)
    if settings.rendering.backend == "fluidsynth":
        renderer = FluidSynthRenderer(
            sample_rate=settings.rendering.sample_rate,
            soundfont_path=settings.rendering.soundfont_path,
        )
    elif settings.rendering.backend == "numpy":
        renderer = NumpyRenderer(sample_rate=settings.rendering.sample_rate)
    else:
        raise ValueError(
            f"unsupported rendering backend: {settings.rendering.backend}"
        )
    generation = GenerationService(
        generator=generator,
        validator=ValidationService(),
        midi_codec=codec,
        renderer=renderer,
    )
    demo_ready: bool | None = None
    if selected_mode == "demo" and isinstance(generator, ReplayGenerator):
        demo_ready = generator.has_examples
    return ApiServices(
        mode=selected_mode,
        jobs=JobService(generation),
        uploads=UploadService(codec),
        demo_ready=demo_ready,
    )


def get_api_services(request: Request) -> ApiServices:
    """Return the service container attached to the active application."""
    return request.app.state.services


# Source: src/accompaniment/interface/api/main.py
WEB_DIST = Path(__file__).resolve().parents[4] / "web" / "dist"

def create_app(services: ApiServices | None = None) -> FastAPI:
    """Create the local accompaniment API application."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.services = services or build_api_services()
        yield
        app.state.services.close()

    app = FastAPI(
        title="Style-conditioned piano accompaniment",
        lifespan=lifespan,
    )
    app.include_router(health_router, prefix="/api")
    app.include_router(jobs_router, prefix="/api")
    app.include_router(results_router, prefix="/api")

    if WEB_DIST.is_dir():
        app.mount("/", StaticFiles(directory=WEB_DIST, html=True), name="web")
    return app
    
# Source: src/accompaniment/interface/api/schemas.py
class HealthResponse(BaseModel):
    """Health endpoint response."""

    status: str


class ErrorResponse(BaseModel):
    """Error response shared by API routes."""

    error: str


# Source: src/accompaniment/interface/api/routes/health.py
health_router = APIRouter()


@health_router.get("/health")
def health(request: Request) -> dict[str, object]:
    """Return mode, demo availability, and a healthy status."""
    services = get_api_services(request)
    return {
        "status": "ok",
        "mode": services.mode,
        "demo_ready": services.demo_ready,
    }


# Source: src/accompaniment/interface/api/routes/jobs.py
jobs_router = APIRouter()


@jobs_router.post("/jobs")
async def submit_job(
    request: Request,
    style: str = "",
    services: ApiServices = Depends(get_api_services),
) -> JSONResponse:
    """Validate and enqueue a raw MIDI generation request."""
    content_length, error_response = _content_length(request)
    if error_response is not None:
        return error_response
    if content_length <= 0 or content_length > MAX_UPLOAD_BYTES:
        return JSONResponse(
            status_code=413 if content_length > MAX_UPLOAD_BYTES else 400,
            content={"error": "Upload must be non-empty and no larger than 20 MiB."},
        )
    payload = await request.body()
    if len(payload) != content_length:
        return JSONResponse(
            status_code=400,
            content={"error": "Upload ended before all bytes arrived."},
        )
    if style not in (Style.BAROQUE.value, Style.ROMANTIC.value):
        return JSONResponse(
            status_code=400,
            content={"error": "Choose either Baroque or Romantic style."},
        )
    filename = unquote(request.headers.get("X-Upload-Filename", "melody.mid"))
    try:
        preview = services.uploads.validate(payload, filename)
        job = services.jobs.submit(preview.melody, Style(style), preview.filename)
    except UploadValidationError as error:
        return JSONResponse(status_code=400, content={"error": str(error)})
    except GenerationQueueFullError as error:
        return JSONResponse(status_code=429, content={"error": str(error)})
    except Exception as error:
        return JSONResponse(
            status_code=500,
            content={"error": f"Could not queue generation: {error}"},
        )
    return JSONResponse(status_code=202, content=serialize_job(job))


@jobs_router.post("/previews")
async def submit_preview(
    request: Request,
    services: ApiServices = Depends(get_api_services),
) -> JSONResponse:
    """Validate and enqueue input melody audio rendering."""
    content_length, error_response = _content_length(request)
    if error_response is not None:
        return error_response
    if content_length <= 0 or content_length > MAX_UPLOAD_BYTES:
        return JSONResponse(
            status_code=413 if content_length > MAX_UPLOAD_BYTES else 400,
            content={"error": "Upload must be non-empty and no larger than 20 MiB."},
        )
    payload = await request.body()
    if len(payload) != content_length:
        return JSONResponse(
            status_code=400,
            content={"error": "Upload ended before all bytes arrived."},
        )
    filename = unquote(request.headers.get("X-Upload-Filename", "melody.mid"))
    try:
        preview = services.uploads.validate(payload, filename)
        queued = services.jobs.submit_preview(preview)
    except UploadValidationError as error:
        return JSONResponse(status_code=400, content={"error": str(error)})
    except GenerationQueueFullError as error:
        return JSONResponse(status_code=429, content={"error": str(error)})
    except Exception as error:
        return JSONResponse(
            status_code=500,
            content={"error": f"Could not queue generation: {error}"},
        )
    return JSONResponse(status_code=202, content=serialize_preview(queued))


@jobs_router.get("/jobs/{job_id}")
def get_job(
    job_id: str,
    services: ApiServices = Depends(get_api_services),
) -> JSONResponse:
    """Return the current generation job status."""
    job = services.jobs.get(job_id)
    if job is None:
        return JSONResponse(
            status_code=404, content={"error": "Generation job not found."}
        )
    return JSONResponse(status_code=200, content=serialize_job(job))


@jobs_router.get("/previews/{preview_id}")
def get_preview(
    preview_id: str,
    services: ApiServices = Depends(get_api_services),
) -> JSONResponse:
    """Return the current input-preview status."""
    preview = services.jobs.get_preview(preview_id)
    if preview is None:
        return JSONResponse(
            status_code=404, content={"error": "Input preview not found."}
        )
    return JSONResponse(status_code=200, content=serialize_preview(preview))


def _content_length(request: Request) -> tuple[int, JSONResponse | None]:
    """Parse Content-Length and return a compatible error response."""
    try:
        length = int(request.headers.get("Content-Length", "0"))
    except ValueError:
        return 0, JSONResponse(
            status_code=400, content={"error": "Invalid Content-Length."}
        )
    return length, None


def serialize_job(job: JobStatus) -> dict[str, object]:
    """Convert application job state into the established JSON contract."""
    result = job.result
    if job.status == "queued":
        status = "queued"
    elif job.status == "running":
        status = job.stage or "generating"
    else:
        status = job.status
    audio_ready = result is not None and result.audio_data is not None
    value: dict[str, object] = {
        "id": job.job_id,
        "filename": job.filename,
        "style": job.style.value,
        "status": status,
        "message": job.message,
        "input_note_count": job.input_note_count,
        "input_duration_seconds": job.input_duration_seconds,
        "audio_status": "ready" if audio_ready else (
            "failed" if result is not None and result.audio_error else "pending"
        ),
        "audio_error": None if result is None else result.audio_error,
        "total_output_notes": None if result is None else (
            result.validation.melody_notes_preserved
            + result.validation.added_note_count
        ),
        "melody_notes_matched": None if result is None else (
            result.validation.melody_notes_preserved
        ),
        "accompaniment_notes": None if result is None else (
            result.validation.added_note_count
        ),
        "error": job.error,
    }
    if job.status == "completed" and result is not None:
        value["midi_url"] = f"/api/jobs/{job.job_id}/midi"
        if audio_ready:
            value["wav_url"] = f"/api/jobs/{job.job_id}/wav"
    return value


def serialize_preview(preview: InputPreview) -> dict[str, object]:
    """Convert an input preview into the established JSON contract."""
    value: dict[str, object] = {
        "id": preview.preview_id,
        "filename": preview.filename,
        "status": preview.status,
        "input_note_count": preview.input_note_count,
        "input_duration_seconds": preview.input_duration_seconds,
        "error": preview.error,
    }
    if preview.status == "ready":
        value["wav_url"] = f"/api/previews/{preview.preview_id}/wav"
    return value


# Source: src/accompaniment/interface/api/routes/results.py
results_router = APIRouter()
RANGE_PATTERN = re.compile(r"bytes=(\d*)-(\d*)")


@results_router.get("/jobs/{job_id}/midi")
def get_midi(
    job_id: str,
    range_header: str | None = Header(default=None, alias="Range"),
    services: ApiServices = Depends(get_api_services),
) -> Response:
    """Download a completed MIDI result."""
    job = services.jobs.get(job_id)
    if job is None:
        return JSONResponse(
            status_code=404, content={"error": "Generation job not found."}
        )
    if job.status != "completed" or job.result is None:
        return JSONResponse(
            status_code=409,
            content={"error": "The generation result is not ready yet."},
        )
    return _serve_bytes(
        job.result.midi_data,
        "audio/midi",
        f"{job.job_id}-{job.style.value}.mid",
        range_header,
        inline=False,
    )


@results_router.get("/jobs/{job_id}/wav")
def get_wav(
    job_id: str,
    range_header: str | None = Header(default=None, alias="Range"),
    services: ApiServices = Depends(get_api_services),
) -> Response:
    """Download or stream a completed job's WAV result."""
    job = services.jobs.get(job_id)
    if job is None:
        return JSONResponse(
            status_code=404, content={"error": "Generation job not found."}
        )
    if job.status != "completed" or job.result is None:
        return JSONResponse(
            status_code=409,
            content={"error": "The generation result is not ready yet."},
        )
    if job.result.audio_data is None:
        return JSONResponse(
            status_code=404,
            content={"error": "WAV rendering is not available for this job."},
        )
    return _serve_bytes(
        job.result.audio_data,
        "audio/wav",
        f"{job.job_id}-{job.style.value}.wav",
        range_header,
        inline=True,
    )


@results_router.get("/previews/{preview_id}/wav")
def get_preview_wav(
    preview_id: str,
    range_header: str | None = Header(default=None, alias="Range"),
    services: ApiServices = Depends(get_api_services),
) -> Response:
    """Stream a completed input preview."""
    preview = services.jobs.get_preview(preview_id)
    if preview is None:
        return JSONResponse(
            status_code=404, content={"error": "Input preview not found."}
        )
    if preview.status != "ready":
        return JSONResponse(
            status_code=409,
            content={"error": "Input audio preview is not ready."},
        )
    audio_data = services.jobs.get_preview_audio(preview_id)
    if audio_data is None:
        return JSONResponse(status_code=404, content={"error": "Audio file is unavailable."})
    return _serve_bytes(
        audio_data,
        "audio/wav",
        f"{preview_id}-input.wav",
        range_header,
        inline=True,
    )


def _serve_bytes(
    payload: bytes,
    content_type: str,
    filename: str,
    range_header: str | None,
    inline: bool,
) -> Response:
    """Serve full content or a single byte range as the old server did."""
    size = len(payload)
    start, end = 0, size - 1
    status = 200
    headers = {
        "Content-Type": content_type,
        "Content-Disposition": f'{"inline" if inline else "attachment"}; filename="{filename}"',
        "Accept-Ranges": "bytes",
        "Cache-Control": "no-store",
    }
    if range_header:
        match = RANGE_PATTERN.fullmatch(range_header.strip())
        if not match or size == 0:
            return Response(
                status_code=416,
                headers={"Content-Range": f"bytes */{size}", "Content-Length": "0"},
            )
        first, last = match.groups()
        if first:
            start = int(first)
            end = min(int(last), size - 1) if last else size - 1
        elif last:
            start = max(0, size - int(last))
        if start >= size or end < start:
            return Response(
                status_code=416,
                headers={"Content-Range": f"bytes */{size}", "Content-Length": "0"},
            )
        status = 206
        headers["Content-Range"] = f"bytes {start}-{end}/{size}"
    body = payload[start : end + 1]
    headers["Content-Length"] = str(len(body))
    return Response(content=body, status_code=status, headers=headers)


app = create_app()
