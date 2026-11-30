"""Application orchestration for generation, validation, and rendering."""
from collections.abc import Callable

from accompaniment.application.ports.generator import AccompanimentGenerator
from accompaniment.application.ports.midi_codec import MidiCodec
from accompaniment.application.ports.renderer import AudioRenderer
from accompaniment.application.services.validation_service import ValidationService
from accompaniment.domain.accompaniment import GenerationResult
from accompaniment.domain.melody import Melody
from accompaniment.domain.style import Style


class GenerationService:
    """Run one generator through shared validation and audio rendering."""

    def __init__(
        self,
        generator: AccompanimentGenerator,
        validator: ValidationService,
        midi_codec: MidiCodec,
        renderer: AudioRenderer,
    ) -> None:
        """Set the application ports without loading infrastructure."""
        self.generator = generator
        self.validator = validator
        self.midi_codec = midi_codec
        self.renderer = renderer

    def run(
        self,
        melody: Melody,
        style: Style,
        on_stage: Callable[[str], None] | None = None,
    ) -> GenerationResult:
        """Generate notes, validate melody preservation, and render audio."""
        if on_stage is not None:
            on_stage("generating")
        generated_notes = self.generator.generate(melody, style)
        report, accompaniment = self.validator.validate_and_partition(
            melody, generated_notes
        )
        midi_data = self.midi_codec.encode(Melody(generated_notes))
        audio_data: bytes | None = None
        audio_error: str | None = None
        render_backend = ""
        soundfont = ""
        if on_stage is not None:
            on_stage("rendering")
        try:
            render_result = self.renderer.render(midi_data)
            render_backend = render_result.backend
            soundfont = render_result.soundfont
            if render_result.success and render_result.audio_data is not None:
                audio_data = render_result.audio_data
            elif render_result.success:
                audio_error = "Audio renderer returned success without WAV data."
            else:
                audio_error = render_result.error or "Audio renderer failed."
        except Exception as error:
            audio_error = f"{type(error).__name__}: {error}"
        return GenerationResult(
            melody=melody,
            style=style,
            accompaniment=accompaniment,
            validation=report,
            midi_data=midi_data,
            audio_data=audio_data,
            audio_error=audio_error,
            render_backend=render_backend,
            soundfont=soundfont,
        )
