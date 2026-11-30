"""Bounded in-memory generation job service."""
from copy import copy
from queue import Full, Queue
import threading
import uuid

from accompaniment.application.dto import JobStatus
from accompaniment.application.dto import InputPreview
from accompaniment.application.services.generation_service import GenerationService
from accompaniment.domain.errors import GenerationQueueFullError
from accompaniment.domain.melody import Melody
from accompaniment.domain.style import Style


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
