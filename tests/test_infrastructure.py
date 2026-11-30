import pytest

from accompaniment.domain.errors import GenerationError
from accompaniment.domain.melody import Melody
from accompaniment.domain.note import Note
from accompaniment.domain.style import Style
from accompaniment.infrastructure.audio.fluidsynth_renderer import (
    FluidSynthRenderer,
)
from accompaniment.infrastructure.audio.numpy_renderer import NumpyRenderer
from accompaniment.infrastructure.audio.result import WavRenderResult
from accompaniment.infrastructure.config import Settings
from accompaniment.infrastructure.midi.pretty_midi_codec import PrettyMidiCodec
from accompaniment.infrastructure.replay.replay_generator import ReplayGenerator


def test_settings_load_typed_values_without_mutating_config():
    settings = Settings.from_yaml("config.yaml")

    assert settings.model_name == "stanford-crfm/music-medium-800k"
    assert settings.top_p == 0.95
    assert settings.max_events == 100_000
    assert settings.rendering.sample_rate == 44100
    assert settings.adapter_paths["baroque"].name == "final"


def test_pretty_midi_codec_round_trips_melody_notes():
    codec = PrettyMidiCodec()
    source = Melody([Note(0.0, 0.5, 60, 82), Note(0.5, 0.9, 64, 91)])

    restored = codec.decode(codec.encode(source))

    assert len(restored.notes) == len(source.notes)
    for actual, expected in zip(restored.notes, source.notes):
        assert actual.start == pytest.approx(expected.start)
        assert actual.end == pytest.approx(expected.end)
        assert actual.pitch == expected.pitch
        assert actual.velocity == expected.velocity


def test_replay_generator_reports_missing_saved_outputs(tmp_path):
    with pytest.raises(GenerationError, match="No saved demo outputs"):
        ReplayGenerator(tmp_path).generate(
            Melody([Note(0.0, 0.5, 60)]),
            Style.BAROQUE,
        )


def test_renderers_and_render_result_are_constructible_without_rendering():
    assert FluidSynthRenderer().sample_rate == 44100
    assert NumpyRenderer().sample_rate == 22050
    result = WavRenderResult(True, "numpy", "", "sample.wav")
    assert result
    assert result.as_dict()["backend"] == "numpy"
