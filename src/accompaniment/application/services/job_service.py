"""Bounded in-memory generation job service."""
from copy import copy
from queue import Full, Queue
import threading
import uuid

from accompaniment.application.dto import JobStatus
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
        self._queue: Queue[tuple[str, Melody, Style] | None] = Queue(
            maxsize=queue_size
        )
        self._jobs: dict[str, JobStatus] = {}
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
            self._queue.put_nowait((job_id, melody, style))
        except Full as error:
            with self._lock:
                self._jobs.pop(job_id, None)
            raise GenerationQueueFullError(
                "The local generation queue is full. Wait for the current jobs to finish."
            ) from error
        return copy(job)

    def get(self, job_id: str) -> JobStatus | None:
        """Return a snapshot of a known job, or ``None`` if it is unknown."""
        with self._lock:
            job = self._jobs.get(job_id)
            return None if job is None else copy(job)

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
                job_id, melody, style = task
                self._set(job_id, status="running", message="Generation is running.")
                try:
                    result = self.generation_service.run(melody, style)
                    if result.validation.is_valid:
                        self._set(
                            job_id,
                            status="completed",
                            message="Generation completed.",
                            result=result,
                        )
                    else:
                        self._set(
                            job_id,
                            status="failed",
                            message="Generation validation failed.",
                            result=result,
                            error=" ".join(result.validation.reasons),
                        )
                except Exception as error:
                    self._set(
                        job_id,
                        status="failed",
                        message="Generation failed.",
                        error=f"{type(error).__name__}: {error}",
                    )
            finally:
                self._queue.task_done()

    def _set(self, job_id: str, **values: object) -> None:
        """Update a job while holding the table lock."""
        with self._lock:
            job = self._jobs[job_id]
            for key, value in values.items():
                setattr(job, key, value)
