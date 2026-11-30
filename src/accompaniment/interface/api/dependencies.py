"""The single composition root for application ports and infrastructure."""
from dataclasses import dataclass
import os
from pathlib import Path

from fastapi import Request

from accompaniment.application.services.generation_service import GenerationService
from accompaniment.application.services.job_service import JobService
from accompaniment.application.services.upload_service import UploadService
from accompaniment.application.services.validation_service import ValidationService
from accompaniment.infrastructure.audio.fluidsynth_renderer import FluidSynthRenderer
from accompaniment.infrastructure.audio.numpy_renderer import NumpyRenderer
from accompaniment.infrastructure.config import Settings
from accompaniment.infrastructure.ml.local_lora_generator import LocalLoraGenerator
from accompaniment.infrastructure.midi.pretty_midi_codec import PrettyMidiCodec
from accompaniment.infrastructure.replay.replay_generator import ReplayGenerator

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
