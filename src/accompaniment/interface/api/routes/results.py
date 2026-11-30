"""MIDI and WAV result routes with byte-range support."""
import re

from fastapi import APIRouter, Depends, Header
from fastapi.responses import JSONResponse, Response

from accompaniment.interface.api.dependencies import ApiServices, get_api_services

router = APIRouter()
RANGE_PATTERN = re.compile(r"bytes=(\d*)-(\d*)")


@router.get("/jobs/{job_id}/midi")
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


@router.get("/jobs/{job_id}/wav")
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


@router.get("/previews/{preview_id}/wav")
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
