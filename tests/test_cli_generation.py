import csv

from accompaniment.domain.accompaniment import Accompaniment, GenerationResult
from accompaniment.domain.melody import Melody
from accompaniment.domain.note import Note
from accompaniment.domain.style import Style
from accompaniment.domain.validation import ValidationReport
from accompaniment.interface.cli.generate import _run_entry
from model.generation.generate import GenerationLog


class FakeGenerator:
    seed = 12


class FakeGenerationService:
    generator = FakeGenerator()

    def run(self, melody: Melody, style: Style) -> GenerationResult:
        return GenerationResult(
            melody=melody,
            style=style,
            accompaniment=Accompaniment([Note(0.5, 1.0, 65)]),
            validation=ValidationReport(1, 1, 1, True),
            midi_data=b"midi",
            audio_data=b"wav",
            render_backend="test",
            soundfont="test.sf2",
        )


def test_generation_cli_preserves_output_names_and_log_fields(tmp_path):
    midi_dir = tmp_path / "midi"
    wav_dir = tmp_path / "wav"
    midi_dir.mkdir()
    wav_dir.mkdir()
    melody = Melody([Note(0.0, 0.5, 60)])
    log = GenerationLog(str(tmp_path / "generation_log.csv"))
    stem = "layer_a_scripted_melody_1_baroque"

    wav_count = _run_entry(
        FakeGenerationService(),
        melody,
        Style.BAROQUE,
        stem=stem,
        layer="layer_a_scripted",
        melody_id="melody_1",
        style_label="baroque",
        adapter="none",
        output_dirs=(midi_dir, wav_dir),
        log=log,
        balance_enabled=False,
        rendering={},
        melody_values=[(0.0, 0.5, 60)],
    )
    log.save()

    with (tmp_path / "generation_log.csv").open(newline="", encoding="utf-8") as source:
        rows = list(csv.DictReader(source))
    assert (midi_dir / f"{stem}.mid").read_bytes() == b"midi"
    assert (wav_dir / f"{stem}.wav").read_bytes() == b"wav"
    assert wav_count == 1
    assert list(rows[0]) == GenerationLog.FIELDS
    assert rows[0]["melody_id"] == "melody_1"
    assert rows[0]["generated_groups"] == "1"
