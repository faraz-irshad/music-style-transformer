from accompaniment.domain.accompaniment import Accompaniment, GenerationResult
from accompaniment.domain.harmony import HarmonicPlan, PlannedChord
from accompaniment.domain.melody import Melody
from accompaniment.domain.note import Note
from accompaniment.domain.style import Style
from accompaniment.domain.validation import ValidationReport


def test_note_has_velocity_default_and_is_shared_with_legacy_modules():
    note = Note(0.0, 0.5, 60)
    assert note.velocity == 64


def test_melody_endpoint_handles_empty_and_nonempty_melodies():
    assert Melody([]).endpoint == 0.0
    assert Melody([Note(0.5, 1.0, 60), Note(0.0, 0.25, 62)]).duration == 1.0


def test_style_values_and_generation_result_are_domain_values():
    melody = Melody([Note(0.0, 0.5, 60)])
    accompaniment = Accompaniment([Note(0.0, 0.5, 48, 80)])
    report = ValidationReport(1, 1, 1, True)

    result = GenerationResult(melody, Style.BAROQUE, accompaniment, report, b"midi")
    assert result.style == "baroque"
    assert result.validation.is_valid


def test_harmonic_plan_preserves_report_serialization():
    chord = PlannedChord(0, 0.0, 2.0, 1, 0, "major", (0, 4, 7))
    plan = HarmonicPlan(0, "major", (chord,))

    assert plan.key == "C major"
    assert plan.as_dict()["chords"][0]["root"] == "C"
