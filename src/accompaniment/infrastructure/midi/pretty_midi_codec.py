"""PrettyMIDI implementation of the MIDI codec port."""
import io

import pretty_midi

from accompaniment.domain.melody import Melody
from accompaniment.domain.note import Note


class PrettyMidiCodec:
    """Decode and encode MIDI files using PrettyMIDI."""

    def decode(self, payload: bytes) -> Melody:
        """Decode non-drum notes from MIDI bytes."""
        midi = pretty_midi.PrettyMIDI(midi_file=io.BytesIO(payload))
        notes = [
            Note(note.start, note.end, note.pitch, note.velocity)
            for instrument in midi.instruments
            if not instrument.is_drum
            for note in instrument.notes
        ]
        return Melody(sorted(notes, key=lambda item: (item.start, item.pitch)))

    def encode(self, melody: Melody) -> bytes:
        """Encode melody notes as a single-track MIDI file."""
        midi = pretty_midi.PrettyMIDI()
        instrument = pretty_midi.Instrument(program=0)
        instrument.notes = [
            pretty_midi.Note(
                velocity=note.velocity,
                pitch=note.pitch,
                start=note.start,
                end=note.end,
            )
            for note in melody.notes
        ]
        midi.instruments.append(instrument)
        buffer = io.BytesIO()
        midi.write(buffer)
        return buffer.getvalue()
