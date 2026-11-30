"""Generation and input-preview submission and status routes."""
from urllib.parse import unquote

from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse

from accompaniment.application.dto import InputPreview, JobStatus
from accompaniment.application.services.job_service import JobService
from accompaniment.application.services.upload_service import MAX_UPLOAD_BYTES
from accompaniment.domain.errors import (
    GenerationQueueFullError,
    UploadValidationError,
)
from accompaniment.domain.style import Style
from accompaniment.interface.api.dependencies import ApiServices, get_api_services

router = APIRouter()


@router.post("/jobs")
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


@router.post("/previews")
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


@router.get("/jobs/{job_id}")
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


@router.get("/previews/{preview_id}")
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
