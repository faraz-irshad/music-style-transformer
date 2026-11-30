"""Melody-preservation and accompaniment validation."""
from accompaniment.domain.accompaniment import Accompaniment
from accompaniment.domain.melody import Melody
from accompaniment.domain.note import Note
from accompaniment.domain.validation import ValidationReport

ONSET_TOLERANCE_SECONDS = 0.025
DURATION_TOLERANCE_SECONDS = 0.05


class ValidationService:
    """Validate a generated note sequence against its input melody."""

    def validate(
        self,
        melody: Melody,
        generated_notes: list[Note],
    ) -> ValidationReport:
        """Return melody-preservation and added-accompaniment findings."""
        report, _accompaniment = self.validate_and_partition(
            melody, generated_notes
        )
        return report

    def validate_and_partition(
        self,
        melody: Melody,
        generated_notes: list[Note],
    ) -> tuple[ValidationReport, Accompaniment]:
        """Validate output once and separate unmatched notes as accompaniment."""
        unmatched = set(range(len(generated_notes)))
        matched_count = 0
        for expected in sorted(melody.notes, key=lambda note: (note.start, note.pitch)):
            candidates = [
                index
                for index in unmatched
                if generated_notes[index].pitch == expected.pitch
                and abs(generated_notes[index].start - expected.start)
                <= ONSET_TOLERANCE_SECONDS
                and abs(
                    (generated_notes[index].end - generated_notes[index].start)
                    - (expected.end - expected.start)
                )
                <= DURATION_TOLERANCE_SECONDS
            ]
            if not candidates:
                continue
            selected = min(
                candidates,
                key=lambda index: (
                    abs(generated_notes[index].start - expected.start)
                    + abs(
                        (generated_notes[index].end - generated_notes[index].start)
                        - (expected.end - expected.start)
                    ),
                    index,
                ),
            )
            unmatched.remove(selected)
            matched_count += 1

        added_notes = [
            note for index, note in enumerate(generated_notes) if index in unmatched
        ]
        reasons: list[str] = []
        if matched_count != len(melody.notes):
            reasons.append(
                f"Only {matched_count} of {len(melody.notes)} melody notes were preserved."
            )
        if not added_notes:
            reasons.append("No additional accompaniment notes were produced.")
        report = ValidationReport(
            melody_notes_expected=len(melody.notes),
            melody_notes_preserved=matched_count,
            added_note_count=len(added_notes),
            is_valid=matched_count == len(melody.notes) and bool(added_notes),
            reasons=reasons,
        )
        return report, Accompaniment(added_notes)
