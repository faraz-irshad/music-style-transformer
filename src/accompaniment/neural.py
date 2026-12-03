"""MODEL: Anticipation and adapter-based neural inference."""

from __future__ import annotations
from .config import Settings
from .midi import AudioRenderer
from .midi import GenerationError
from .midi import GenerationResult
from .midi import Melody
from .midi import MidiCodec
from .midi import Note
from .midi import PrettyMidiCodec
from .midi import Style
from .midi import UnsupportedStyleError
from .midi import ValidationService
from .midi import WavRenderResult
from collections import Counter
from collections.abc import Callable
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from typing import Iterator
from typing import Protocol
from typing import TYPE_CHECKING
import argparse
import csv
import inspect
import json
import math
import os
import tempfile
import yaml


# Source: src/accompaniment/application/ports/generator.py
class AccompanimentGenerator(Protocol):
    """Generate a complete note sequence for a melody and style."""

    def generate(self, melody: Melody, style: Style) -> list[Note]:
        """Return generated notes, including the melody controls."""


class ScriptedGenerator:
    """Generate a complete MIDI note sequence using Layer A rules."""

    def __init__(self, seed: int = 42) -> None:
        """Create the scripted generator without external side effects."""
        self.seed = seed

    def generate(self, melody: Melody, style: Style) -> list[Note]:
        """Generate scripted accompaniment while preserving melody notes."""
        melody_values = [
            (note.start, note.end, note.pitch) for note in melody.notes
        ]
        midi = generate_layer_a(melody_values, style.value, self.seed)
        return [
            Note(note.start, note.end, note.pitch, note.velocity)
            for instrument in midi.instruments
            if not instrument.is_drum
            for note in instrument.notes
        ]


# Source: src/accompaniment/application/services/generation_service.py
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


# Source: src/accompaniment/infrastructure/ml/adapter_paths.py
def _resolve_adapter_path(
    drive_dir: str | Path,
    experiment_root: str | Path,
    style: str,
) -> Path:
    """Resolve the preferred experiment adapter with legacy fallback."""
    return _resolve_adapter_path(drive_dir, experiment_root, style)


# Source: src/accompaniment/infrastructure/ml/amt_generator.py
class AmtGenerator:
    """Run the established base-AMT generation function with injected state."""

    def __init__(
        self,
        model: object,
        control_offset: int,
        top_p: float,
        seed: int,
        max_events: int = 100_000,
    ) -> None:
        """Create a generator without loading models or other resources."""
        self.model = model
        self.control_offset = control_offset
        self.top_p = top_p
        self.seed = seed
        self.max_events = max_events

    def generate(self, melody: Melody, style: Style) -> list[Note]:
        """Generate a complete note sequence conditioned on the melody."""
        del style
        melody_values = [
            (note.start, note.end, note.pitch) for note in melody.notes
        ]
        events = generate_base_amt(
            self.model,
            melody_values,
            self.control_offset,
            melody.endpoint,
            self.top_p,
            self.seed,
            self.max_events,
        )
        midi = events_to_pretty_midi(events)
        return [
            Note(note.start, note.end, note.pitch, note.velocity)
            for instrument in midi.instruments
            if not instrument.is_drum
            for note in instrument.notes
        ]


# Source: src/accompaniment/infrastructure/ml/anticipation_compat.py
__all__ = ["generate_conditioned"]


# Source: src/accompaniment/infrastructure/ml/local_lora_generator.py
class LocalLoraGenerator:
    """Run the established local inference workflow for a selected adapter."""

    def __init__(self, settings: Settings) -> None:
        """Store typed settings without loading a model or adapter."""
        self.settings = settings
        self.codec = PrettyMidiCodec()

    def generate(self, melody: Melody, style: Style) -> list[Note]:
        """Generate MIDI with the selected style adapter on the configured device."""
        adapter_path = self.settings.adapter_paths[style.value]
        if not adapter_path.is_dir():
            raise GenerationError(
                f"The {style.value} adapter does not exist: {adapter_path}"
            )
        with TemporaryDirectory(prefix="accompaniment-generation-") as directory:
            input_path = Path(directory) / "input.mid"
            output_path = Path(directory) / "output.mid"
            input_path.write_bytes(self.codec.encode(melody))
            generate_local(
                input_path,
                adapter_path,
                output_path,
                config_path=self.settings.config_path,
            )
            return self.codec.decode(output_path.read_bytes()).notes


# Source: src/accompaniment/infrastructure/ml/lora_generator.py
class LoraGenerator:
    """Run existing LoRA generation using an already prepared style model."""

    def __init__(
        self,
        model: object,
        adapter_style: Style,
        control_offset: int,
        top_p: float,
        seed: int,
        max_events: int = 100_000,
    ) -> None:
        """Create an adapter around a preloaded LoRA model."""
        self.model = model
        self.adapter_style = adapter_style
        self.control_offset = control_offset
        self.top_p = top_p
        self.seed = seed
        self.max_events = max_events

    def generate(self, melody: Melody, style: Style) -> list[Note]:
        """Generate notes with the configured style adapter."""
        if style != self.adapter_style:
            raise UnsupportedStyleError(
                f"generator has the {self.adapter_style.value} adapter, "
                f"not {style.value}"
            )
        melody_values = [
            (note.start, note.end, note.pitch) for note in melody.notes
        ]
        events = generate_layer_c(
            self.model,
            melody_values,
            self.control_offset,
            melody.endpoint,
            self.top_p,
            self.seed,
            self.max_events,
        )
        midi = events_to_pretty_midi(events)
        return [
            Note(note.start, note.end, note.pitch, note.velocity)
            for instrument in midi.instruments
            if not instrument.is_drum
            for note in instrument.notes
        ]


# Source: src/accompaniment/infrastructure/ml/model_loader.py
def assert_no_lora(model: Any, label: str) -> None:
    """Reject a model containing LoRA modules where the base is required."""
    _assert_no_lora(model, label)


# Source: src/accompaniment/infrastructure/ml/sampling.py
__all__ = ["constrained_sampling"]


# Source: src/accompaniment/infrastructure/ml/token_codec.py
class TokenCodec:
    """Convert melody notes and Anticipation event tokens."""

    def __init__(self, control_offset: int) -> None:
        """Create a codec for the configured control-token offset."""
        self.control_offset = control_offset

    def melody_notes_to_controls(self, notes: list[Note]) -> list[int]:
        """Convert domain notes to Anticipation melody controls."""
        values = [(note.start, note.end, note.pitch) for note in notes]
        return melody_notes_to_controls(values, self.control_offset)

    def notes_to_events(self, notes: list[Note]) -> list[int]:
        """Encode notes as Anticipation event tokens."""
        return notes_to_events(notes)

    def events_to_pretty_midi(self, events: list[int]):
        """Decode Anticipation event tokens to a PrettyMIDI object."""
        return events_to_pretty_midi(events)


# Source: src/accompaniment/infrastructure/replay/replay_generator.py
class ReplayGenerator:
    """Replay only outputs explicitly indexed for a known melody and style."""

    def __init__(self, demo_root: str | Path) -> None:
        """Set the demo fixture directory without loading files."""
        self.demo_root = Path(demo_root)

    @property
    def has_examples(self) -> bool:
        """Return True when at least one demo example is indexed."""
        manifest_path = self.demo_root / "manifest.json"
        if not manifest_path.is_file():
            return False
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            return bool(manifest)
        except (ValueError, OSError):
            return False

    def generate(self, melody: Melody, style: Style) -> list[Note]:
        """Load a known saved MIDI result or raise a clear error."""
        manifest_path = self.demo_root / "manifest.json"
        if not manifest_path.is_file() or not self.has_examples:
            raise GenerationError(
                "No demo examples yet. "
                "Run scripts/add_demo_example.py to add real outputs."
            )
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            melody_key = _melody_key(melody)
            entry = manifest[melody_key][style.value]
        except (KeyError, TypeError, ValueError) as error:
            raise GenerationError(
                "No saved real output exists for this melody and style."
            ) from error
        relative_path = (
            entry.get("output_midi") if isinstance(entry, dict) else entry
        )
        if not isinstance(relative_path, str) or not relative_path:
            raise GenerationError("Demo manifest has no valid output MIDI path.")
        output_path = (self.demo_root / relative_path).resolve()
        if self.demo_root.resolve() not in output_path.parents:
            raise GenerationError("Demo manifest points outside its fixture directory.")
        if not output_path.is_file():
            raise GenerationError(f"Saved demo MIDI is missing: {output_path}")
        from .midi import PrettyMidiCodec

        return PrettyMidiCodec().decode(output_path.read_bytes()).notes


def _melody_key(melody: Melody) -> str:
    """Return a stable exact-match key for a melody."""
    return json.dumps(
        [
            [note.start, note.end, note.pitch]
            for note in sorted(melody.notes, key=lambda item: (item.start, item.pitch))
        ],
        separators=(",", ":"),
    )


# Source: model/amt_utils.py
if TYPE_CHECKING:
    from .midi import Note as SNote


# ---------------------------------------------------------------------------
# MIDI ↔ anticipation event token helpers
# ---------------------------------------------------------------------------

def write_notes_to_midi(notes: list, path: str, tempo: float = 100.0) -> None:
    """
    Write a list of Note-like objects (with .start, .end, .pitch) to a MIDI file.
    Uses mido directly so there is no dependency on pretty_midi here.
    """
    import mido
    mid = mido.MidiFile(ticks_per_beat=480)
    track = mido.MidiTrack()
    mid.tracks.append(track)
    tempo_us = int(60_000_000 / tempo)
    track.append(mido.MetaMessage("set_tempo", tempo=tempo_us, time=0))
    events: list[tuple[int, str, int]] = []
    for n in notes:
        tpb = 480
        tick_s = int(n.start * tempo / 60.0 * tpb)
        tick_e = int(n.end * tempo / 60.0 * tpb)
        p = max(0, min(127, n.pitch))
        events.append((tick_s, "on", p))
        events.append((tick_e, "off", p))
    events.sort(key=lambda x: x[0])
    prev = 0
    for tick, kind, pitch in events:
        delta = tick - prev
        if kind == "on":
            track.append(mido.Message("note_on", note=pitch, velocity=80, time=delta))
        else:
            track.append(mido.Message("note_off", note=pitch, velocity=0, time=delta))
        prev = tick
    mid.save(path)


def notes_to_events(notes: list) -> list[int]:
    """
    Convert a list of Note-like objects to anticipation integer event tokens
    by writing a temp MIDI file and calling midi_to_events.

    UNVERIFIED: midi_to_events exact signature and return format.
    """
    from anticipation.convert import midi_to_events
    tmp = tempfile.NamedTemporaryFile(suffix=".mid", delete=False)
    tmp.close()
    try:
        write_notes_to_midi(notes, tmp.name)
        return midi_to_events(tmp.name)
    finally:
        os.unlink(tmp.name)


def melody_notes_to_controls(melody_notes: list, control_offset: int) -> list[int]:
    """
    Convert melody notes (list of (start, end, pitch) tuples or Note objects)
    to anticipation control tokens by adding control_offset to each event token.
    """
    from .midi import Note as SNote
    if melody_notes and isinstance(melody_notes[0], tuple):
        snotes = [SNote(s, e, p) for s, e, p in melody_notes]
    else:
        snotes = melody_notes
    events = notes_to_events(snotes)
    return [t + control_offset for t in events]


# ---------------------------------------------------------------------------
# events_to_midi return-type normalisation
# UNVERIFIED: anticipation.convert.events_to_midi may return mido.MidiFile
# or pretty_midi.PrettyMIDI depending on library version.
# We normalise to pretty_midi.PrettyMIDI here.
# ---------------------------------------------------------------------------

def events_to_pretty_midi(events: list):
    """
    Call anticipation.convert.events_to_midi and normalise the result to
    a pretty_midi.PrettyMIDI object regardless of what the library returns.

    UNVERIFIED: return type of events_to_midi.
    """
    import pretty_midi
    from anticipation.convert import events_to_midi
    result = events_to_midi(events)
    # If it's already a PrettyMIDI object, return directly
    if isinstance(result, pretty_midi.PrettyMIDI):
        return result
    # If it's a mido.MidiFile, save to temp and reload as PrettyMIDI
    import mido
    if isinstance(result, mido.MidiFile):
        tmp = tempfile.NamedTemporaryFile(suffix=".mid", delete=False)
        tmp.close()
        try:
            result.save(tmp.name)
            return pretty_midi.PrettyMIDI(tmp.name)
        finally:
            os.unlink(tmp.name)
    # Unknown type — try saving with .save() then .write()
    tmp = tempfile.NamedTemporaryFile(suffix=".mid", delete=False)
    tmp.close()
    try:
        if hasattr(result, "save"):
            result.save(tmp.name)
        elif hasattr(result, "write"):
            result.write(tmp.name)
        else:
            raise TypeError(f"events_to_midi returned unknown type: {type(result)}")
        return pretty_midi.PrettyMIDI(tmp.name)
    finally:
        os.unlink(tmp.name)


def save_midi_file(pm_or_mido, path: str) -> None:
    """
    Save a pretty_midi.PrettyMIDI or mido.MidiFile to disk.
    Uses .write() for PrettyMIDI and .save() for mido.
    """
    import pretty_midi, mido
    if isinstance(pm_or_mido, pretty_midi.PrettyMIDI):
        pm_or_mido.write(path)
    elif isinstance(pm_or_mido, mido.MidiFile):
        pm_or_mido.save(path)
    else:
        raise TypeError(f"Cannot save object of type {type(pm_or_mido)}")


# ---------------------------------------------------------------------------
# WAV rendering
# ---------------------------------------------------------------------------











# Source: model/generation/adapter_paths.py
def resolve_adapter_path(drive_dir: str | Path, experiment_root: str | Path, style: str) -> Path:
    new_path = Path(experiment_root) / f"adapter_{style}" / "final"
    legacy_path = Path(drive_dir) / f"adapter_{style}" / "final"
    return new_path if new_path.exists() else legacy_path


# Source: model/generation/anticipation_compat.py
def generate_conditioned(
    model,
    start_time: float,
    end_time: float,
    inputs: list[int] | None = None,
    controls: list[int] | None = None,
    top_p: float = 1.0,
    debug: bool = False,
    delta: int | None = None,
    max_events: int = 100_000,
) -> list[int]:
    """Generate while retaining time-zero and other nonnegative controls.

    The installed upstream ``generate`` clips controls with ``DELTA`` in
    seconds even though controls contain ticks. That excludes the time-zero
    note. This local copy keeps upstream's token order and anticipation loop,
    but does not apply that erroneous clip.
    """
    from anticipation import ops
    from anticipation.config import DELTA, TIME_RESOLUTION
    from anticipation.vocab import (
        ANTICIPATE,
        ATIME_OFFSET,
        AUTOREGRESS,
        CONTROL_OFFSET,
        DUR_OFFSET,
        NOTE_OFFSET,
        TIME_OFFSET,
    )
    from anticipation.sample import add_token

    inputs = [] if inputs is None else list(inputs)
    controls = [] if controls is None else list(controls)
    if len(inputs) % 3 or len(controls) % 3:
        raise ValueError("inputs and controls must contain complete three-token groups")
    if delta is None:
        delta = DELTA * TIME_RESOLUTION
    if delta < 0:
        raise ValueError("anticipation delta must be non-negative")
    if isinstance(max_events, bool) or not isinstance(max_events, int) or max_events <= 0:
        raise ValueError("max_events must be a positive integer")

    start_tick = int(TIME_RESOLUTION * start_time)
    end_tick = int(TIME_RESOLUTION * end_time)
    if start_tick < 0 or end_tick < start_tick:
        raise ValueError("generation interval must satisfy 0 <= start <= end")

    prompt = ops.pad(
        ops.clip(inputs, 0, start_tick, clip_duration=False, seconds=False),
        start_tick,
    )
    future = ops.clip(
        inputs,
        start_tick + 1,
        ops.max_time(inputs, seconds=False),
        clip_duration=False,
        seconds=False,
    )
    control_groups = [
        tuple(controls[index:index + 3])
        for index in range(0, len(controls), 3)
    ]
    if any(group[2] < CONTROL_OFFSET for group in control_groups):
        raise ValueError("controls must use Anticipation's control-token vocabulary")
    sorted_controls = [
        token
        for group in sorted(control_groups, key=lambda group: group[0])
        for token in group
    ]
    mode = (
        [ANTICIPATE]
        if sorted_controls or future
        else [AUTOREGRESS]
    )
    tokens, remaining = ops.anticipate(
        prompt,
        ops.sort(sorted_controls + [CONTROL_OFFSET + token for token in future]),
        delta=delta,
    )
    current_time = ops.max_time(prompt, seconds=False)

    if remaining:
        atime, adur, anote = remaining[:3]
        anticipated_tokens = remaining[3:]
        anticipated_time = atime - ATIME_OFFSET
    else:
        anticipated_time = math.inf
        atime = adur = anote = 0
        anticipated_tokens = []

    event_count = 0
    while current_time < end_tick:
        while current_time >= anticipated_time - delta:
            tokens.extend((atime, adur, anote))
            if anticipated_tokens:
                atime, adur, anote = anticipated_tokens[:3]
                anticipated_tokens = anticipated_tokens[3:]
                anticipated_time = atime - ATIME_OFFSET
            else:
                anticipated_time = math.inf

        if event_count >= max_events:
            raise RuntimeError(
                f"generation event budget exhausted after {event_count} events "
                f"at time {current_time} ticks before requested endpoint "
                f"{end_tick} ticks"
            )
        generated = add_token(
            model, mode, tokens, top_p, max(start_tick, current_time), debug
        )
        event_count += 1
        if len(generated) != 3:
            raise ValueError("Anticipation sampler must return one three-token event")
        generated_time = generated[0] - TIME_OFFSET
        if generated_time >= end_tick:
            break
        if generated_time < current_time:
            raise ValueError(
                f"sampler moved backwards in time: {generated_time} < {current_time}"
            )
        tokens.extend(generated)
        current_time = generated_time

    events, _controls = ops.split(tokens)
    return ops.sort(ops.unpad(events) + future)


# Source: model/generation/generate.py
STYLES = ("baroque", "romantic")


# ---------------------------------------------------------------------------
# Melody loading
# ---------------------------------------------------------------------------

def load_melody_notes(midi_path: str) -> list[tuple[float, float, int]]:
    import pretty_midi
    pm = pretty_midi.PrettyMIDI(midi_path)
    notes = []
    for inst in pm.instruments:
        if inst.is_drum:
            continue
        for n in inst.notes:
            notes.append((n.start, n.end, n.pitch))
    return sorted(notes)


def melody_endpoint(melody_notes: list[tuple[float, float, int]]) -> float:
    """Return the last melody note's endpoint for generation-bound selection."""
    return max((end for _, end, _ in melody_notes), default=0.0)


def save_melody_midi(melody_notes: list[tuple[float, float, int]], path: str) -> None:
    """Save the input melody as a separate MIDI file for evaluation."""
    import pretty_midi
    pm = pretty_midi.PrettyMIDI()
    inst = pretty_midi.Instrument(program=0, name="melody")
    for s, e, p in melody_notes:
        inst.notes.append(pretty_midi.Note(velocity=80, pitch=p, start=s, end=e))
    pm.instruments.append(inst)
    pm.write(path)


# ---------------------------------------------------------------------------
# Base model loader with LoRA contamination guard
# ---------------------------------------------------------------------------

def load_clean_base(model_name: str, device: str, torch_dtype=None):
    """Load a fresh base model with no LoRA modules."""
    import traceback
    import torch

    if torch_dtype is None:
        torch_dtype = torch.float16

    try:
        from transformers import AutoModelForCausalLM
        m = AutoModelForCausalLM.from_pretrained(
            model_name, torch_dtype=torch_dtype
        ).to(device)
    except Exception:
        auto_error = traceback.format_exc()
        print("AutoModelForCausalLM failed; trying GPT2LMHeadModel:\n" + auto_error)
        from transformers import GPT2LMHeadModel
        try:
            m = GPT2LMHeadModel.from_pretrained(
                model_name, torch_dtype=torch_dtype
            ).to(device)
        except Exception as fallback_error:
            raise RuntimeError(
                "base-model loading failed in both AutoModelForCausalLM and "
                f"GPT2LMHeadModel fallback.\nAutoModel traceback:\n{auto_error}"
            ) from fallback_error
    m.eval()
    return m


def _assert_no_lora(model, label: str) -> None:
    """Fail loudly if the model has any LoRA modules injected."""
    lora_modules = [n for n, _ in model.named_modules() if "lora_" in n.lower()]
    if lora_modules:
        raise RuntimeError(
            f"{label}: model has LoRA modules — do not reuse a base model "
            f"after wrapping with PEFT. Found: {lora_modules[:5]}"
        )


# ---------------------------------------------------------------------------
# Generation helpers
# ---------------------------------------------------------------------------

def _melody_to_controls(
    melody_notes: list[tuple[float, float, int]], control_offset: int
) -> list[int]:
    return melody_notes_to_controls(melody_notes, control_offset)


def _combine_and_slice(
    generated_events: list[int],
    controls: list[int],
    duration: float,
) -> list[int]:
    """Clip accompaniment and verify merged melody at 25/50 ms onset/duration tolerances."""
    from anticipation import ops
    from anticipation import vocab
    from anticipation.config import TIME_RESOLUTION

    clipped_events = ops.clip(generated_events, 0, duration, seconds=True)
    combined = ops.combine(clipped_events, controls)
    time_tolerance = max(1, round(0.025 * TIME_RESOLUTION))
    duration_tolerance = max(1, round(0.05 * TIME_RESOLUTION))
    candidates = [
        tuple(combined[index:index + 3])
        for index in range(0, len(combined), 3)
    ]
    unmatched = set(range(len(candidates)))
    matched = 0
    for index in range(0, len(controls), 3):
        expected = tuple(
            token - vocab.CONTROL_OFFSET for token in controls[index:index + 3]
        )
        matches = [
            candidate_index for candidate_index in unmatched
            if candidates[candidate_index][2] == expected[2]
            and abs(candidates[candidate_index][0] - expected[0]) <= time_tolerance
            and abs(candidates[candidate_index][1] - expected[1])
            <= duration_tolerance
        ]
        if matches:
            best = min(
                matches,
                key=lambda candidate_index: (
                    abs(candidates[candidate_index][0] - expected[0])
                    + abs(candidates[candidate_index][1] - expected[1]),
                    candidate_index,
                ),
            )
            unmatched.remove(best)
            matched += 1
    print(f"  melody notes present after merge: {matched}/{len(controls) // 3}")
    if matched != len(controls) // 3:
        raise RuntimeError(
            f"merged stream contains {matched}/{len(controls) // 3} melody notes "
            f"within {time_tolerance} onset ticks and {duration_tolerance} "
            "duration ticks"
        )
    return combined


def _generated_group_count(
    events: list[int],
    melody_notes: list[tuple[float, float, int]],
    control_offset: int,
) -> int:
    """Count event groups after subtracting the melody controls."""
    controls = _melody_to_controls(melody_notes, control_offset)
    remaining = Counter(
        (time, pitch)
        for time, _duration, pitch in zip(
            events[0::3], events[1::3], events[2::3]
        )
    )
    for time, _duration, pitch in zip(
        controls[0::3], controls[1::3], controls[2::3]
    ):
        pair = (time - control_offset, pitch - control_offset)
        if remaining[pair]:
            remaining[pair] -= 1
    return sum(remaining.values())


def _layer_a_group_count(pm, melody_notes: list[tuple[float, float, int]]) -> int:
    remaining = Counter(
        (round(note.start, 3), note.pitch)
        for instrument in pm.instruments
        for note in instrument.notes
    )
    for start, _end, pitch in melody_notes:
        pair = (round(start, 3), pitch)
        if remaining[pair]:
            remaining[pair] -= 1
    return sum(remaining.values())


def _warn_if_sparse(stem: str, generated_groups: int) -> None:
    if generated_groups < 10:
        print(
            f"  WARNING: {stem} generated only {generated_groups} "
            "accompaniment event groups (<10)"
        )


def generate_base_amt(
    model,
    melody_notes: list[tuple[float, float, int]],
    control_offset: int,
    duration: float,
    top_p: float,
    seed: int,
    max_events: int = 100_000,
) -> list[int]:
    """Base AMT: melody as controls, no style adapter. Generated ONCE per melody."""
    import torch
    _assert_no_lora(model, "base_amt")
    controls = _melody_to_controls(melody_notes, control_offset)
    torch.manual_seed(seed)
    with constrained_sampling(), torch.no_grad():
        output = generate_conditioned(
            model, start_time=0, end_time=duration,
            inputs=[], controls=controls, top_p=top_p, max_events=max_events
        )
    return _combine_and_slice(output, controls, duration)


def generate_layer_a(
    melody_notes: list[tuple[float, float, int]],
    style: str,
    seed: int,
) -> "pretty_midi.PrettyMIDI":
    """Layer A scripted: rule-based, NOT a learned model."""
    from .layer_a import generate_accompaniment, notes_to_midi
    import tempfile, pretty_midi, os
    acc = generate_accompaniment(melody_notes, style, seed=seed)
    tmp = tempfile.NamedTemporaryFile(suffix=".mid", delete=False)
    tmp.close()
    try:
        notes_to_midi(melody_notes, acc, style, tmp.name)
        return pretty_midi.PrettyMIDI(tmp.name)
    finally:
        os.unlink(tmp.name)


def generate_layer_c(
    model,
    melody_notes: list[tuple[float, float, int]],
    control_offset: int,
    duration: float,
    top_p: float,
    seed: int,
    max_events: int = 100_000,
) -> list[int]:
    """Generate Layer C output with a style adapter loaded by the caller."""
    import torch
    controls = _melody_to_controls(melody_notes, control_offset)
    torch.manual_seed(seed)
    with constrained_sampling(), torch.no_grad():
        output = generate_conditioned(
            model, start_time=0, end_time=duration,
            inputs=[], controls=controls, top_p=top_p, max_events=max_events
        )
    result = _combine_and_slice(output, controls, duration)
    return result


# ---------------------------------------------------------------------------
# Save helpers
# ---------------------------------------------------------------------------

def events_to_pm(events: list[int]):
    return events_to_pretty_midi(events)


def save_midi(pm, path: str) -> None:
    save_midi_file(pm, path)


def do_render_wav(pm, path: str, rendering: dict | None = None):
    from .midi import render_wav
    rendering = rendering or {}
    return render_wav(
        pm,
        path,
        sr=int(rendering.get("sample_rate", 44100)),
        soundfont_path=rendering.get("soundfont_path"),
        backend=rendering.get("backend", "fluidsynth"),
    )


# ---------------------------------------------------------------------------
# Generation log / manifest
# ---------------------------------------------------------------------------

class GenerationLog:
    """Collect and write the established generation CSV records."""

    FIELDS: list[str] = [
        "file",
        "layer",
        "melody_id",
        "style",
        "seed",
        "adapter",
        "duration",
        "generated_groups",
        "status",
        "audio_status",
        "failure_stage",
        "render_backend",
        "soundfont",
        "balance",
        "error",
    ]

    def __init__(self, path: str) -> None:
        """Create a log targeting the supplied CSV path."""
        self.path = path
        self.rows: list[dict[str, object]] = []

    def record(self, **kwargs: object) -> None:
        """Append one record, leaving unspecified fields empty."""
        self.rows.append({f: kwargs.get(f, "") for f in self.FIELDS})

    def save(self) -> None:
        """Write all records with the established field order."""
        with open(self.path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=self.FIELDS)
            w.writeheader()
            w.writerows(self.rows)

    @property
    def n_failed(self) -> int:
        """Return the number of failed generation records."""
        return sum(1 for r in self.rows if r["status"] == "failed")

    @property
    def n_audio_failed(self) -> int:
        """Return the number of records with failed audio renders."""
        return sum(1 for r in self.rows if r["audio_status"] == "failed")

    @property
    def n_total(self) -> int:
        """Return the number of recorded generation attempts."""
        return len(self.rows)


# Source: model/generation/local_inference.py
def load_json_melody(path: str | Path) -> list[tuple[float, float, int]]:
    """Load JSON note triples as validated (start, end, pitch) tuples."""
    with Path(path).open(encoding="utf-8") as source:
        raw_notes = json.load(source)
    if not isinstance(raw_notes, list) or not raw_notes:
        raise ValueError("JSON melody must be a non-empty list of note triples")

    notes: list[tuple[float, float, int]] = []
    for index, note in enumerate(raw_notes):
        if not isinstance(note, list) or len(note) != 3:
            raise ValueError(f"JSON melody note {index} must be [start, end, pitch]")
        start, end, pitch = note
        if (
            isinstance(start, bool)
            or not isinstance(start, (int, float))
            or isinstance(end, bool)
            or not isinstance(end, (int, float))
            or not math.isfinite(start)
            or not math.isfinite(end)
            or start < 0
            or end <= start
        ):
            raise ValueError(
                f"JSON melody note {index} must have finite times with "
                "0 <= start < end"
            )
        if (
            isinstance(pitch, bool)
            or not isinstance(pitch, int)
            or not 0 <= pitch <= 127
        ):
            raise ValueError(
                f"JSON melody note {index} pitch must be an integer in [0, 127]"
            )
        notes.append((float(start), float(end), pitch))
    return sorted(notes)


def load_melody(path: str | Path) -> list[tuple[float, float, int]]:
    """Load one melody from JSON note triples or a MIDI file."""
    path = Path(path)
    if path.suffix.lower() == ".json":
        return load_json_melody(path)
    if path.suffix.lower() in (".mid", ".midi"):
        notes = [
            tuple(note)
            for note in load_melody_notes(str(path))
        ]
        if not notes:
            raise ValueError(f"MIDI melody contains no notes: {path}")
        return notes
    raise ValueError("melody input must have a .json, .mid, or .midi extension")


def validate_adapter(adapter_path: str | Path, model_name: str) -> Path:
    """Require a complete local LoRA adapter for the selected base model."""
    path = Path(adapter_path).expanduser().resolve()
    if not path.is_dir():
        raise FileNotFoundError(f"local adapter directory does not exist: {path}")

    config_path = path / "adapter_config.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"adapter configuration is missing: {config_path}")
    with config_path.open(encoding="utf-8") as source:
        adapter_config = json.load(source)
    if not isinstance(adapter_config, dict):
        raise ValueError(f"adapter configuration must be a JSON object: {config_path}")
    if adapter_config.get("peft_type") != "LORA":
        raise ValueError(f"adapter is not a LoRA adapter: {config_path}")
    if adapter_config.get("base_model_name_or_path") != model_name:
        raise ValueError(
            "adapter base model does not match the requested base model: "
            f"{adapter_config.get('base_model_name_or_path')!r} != {model_name!r}"
        )
    weight_files = ("adapter_model.safetensors", "adapter_model.bin")
    if not any(
        (path / weight_name).is_file() and (path / weight_name).stat().st_size > 0
        for weight_name in weight_files
    ):
        raise FileNotFoundError(
            f"adapter weights are missing from local adapter directory: {path}"
        )
    return path


def validate_output_path(output_path: str | Path) -> Path:
    """Reject output collisions before loading any model weights."""
    path = Path(os.path.abspath(os.path.expanduser(os.fspath(output_path))))
    if path.suffix.lower() != ".mid":
        raise ValueError("output must use the .mid extension")
    if path.exists() or path.is_symlink():
        raise FileExistsError(f"refusing to overwrite existing output: {path}")
    if not path.parent.is_dir():
        raise FileNotFoundError(f"output directory does not exist: {path.parent}")
    return path


def _save_midi_without_overwrite(pm, output_path: Path) -> None:
    """Write beside the destination, then atomically claim its name."""
    temporary_name: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            prefix=f".{output_path.stem}.",
            suffix=".mid",
            dir=output_path.parent,
            delete=False,
        ) as temporary:
            temporary_name = temporary.name
        save_midi(pm, temporary_name)
        os.link(temporary_name, output_path)
    finally:
        if temporary_name is not None:
            Path(temporary_name).unlink(missing_ok=True)


def generate_local(
    melody_path: str | Path,
    adapter_path: str | Path,
    output_path: str | Path,
    config_path: str | Path = "config.yaml",
    seed: int = 42,
    top_p: float = 0.95,
    max_events: int = 100_000,
) -> Path:
    """Generate one CPU float32 arrangement with one explicitly selected adapter."""
    melody_file = Path(melody_path).expanduser().resolve()
    if not melody_file.is_file():
        raise FileNotFoundError(f"melody input does not exist: {melody_file}")
    melody = load_melody(melody_file)
    duration = melody_endpoint(melody)
    if duration <= 0:
        raise ValueError("melody must have a positive endpoint")

    config_file = Path(config_path).expanduser().resolve()
    if not config_file.is_file():
        raise FileNotFoundError(f"configuration file does not exist: {config_file}")
    with config_file.open(encoding="utf-8") as source:
        config = yaml.safe_load(source)
    try:
        model_name = config["model"]["name"]
    except (TypeError, KeyError) as error:
        raise ValueError(f"configuration has no model.name: {config_file}") from error
    if not isinstance(model_name, str) or not model_name.strip():
        raise ValueError(
            f"configuration model.name must be a non-empty string: {config_file}"
        )

    adapter = validate_adapter(adapter_path, model_name)
    output = validate_output_path(output_path)
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer")
    if not math.isfinite(top_p) or not 0 < top_p <= 1:
        raise ValueError("top_p must be in (0, 1]")
    if isinstance(max_events, bool) or not isinstance(max_events, int) or max_events <= 0:
        raise ValueError("max_events must be a positive integer")

    import torch
    from anticipation import vocab
    from peft import PeftModel

    base_model = load_clean_base(
        model_name,
        device="cpu",
        torch_dtype=torch.float32,
    )
    try:
        model = PeftModel.from_pretrained(base_model, str(adapter))
        model.eval()
        events = generate_layer_c(
            model,
            melody,
            vocab.CONTROL_OFFSET,
            duration,
            top_p,
            seed,
            max_events=max_events,
        )
        midi = events_to_pm(events)
        _save_midi_without_overwrite(midi, output)
    finally:
        del base_model

    return output


def _local_inference_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Generate one MIDI accompaniment using a local LoRA adapter on CPU."
    )
    parser.add_argument(
        "--melody", required=True, help="Input .json note triples or .mid"
    )
    parser.add_argument(
        "--adapter", required=True, help="Explicit local adapter directory"
    )
    parser.add_argument(
        "--output", required=True, help="New .mid output path (must not exist)"
    )
    parser.add_argument("--config", default="config.yaml", help="Base-model config")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--max-events", type=int, default=100_000)
    args = parser.parse_args(argv)
    result = generate_local(
        args.melody,
        args.adapter,
        args.output,
        config_path=args.config,
        seed=args.seed,
        top_p=args.top_p,
        max_events=args.max_events,
    )
    print(f"Generated MIDI: {result}")


if __name__ == "__main__":
    _local_inference_main()


# Source: model/generation/sampling.py
def _argument(
    function, args: tuple, kwargs: dict, name: str, position: int
):
    bound = inspect.signature(function).bind_partial(*args, **kwargs)
    if name in bound.arguments:
        return bound.arguments[name]
    if position < len(args):
        return args[position]
    raise TypeError(
        f"Cannot locate {name!r} in {function.__module__}.{function.__name__}"
    )


def _mask_range(logits, start: int, end: int) -> None:
    if end <= start:
        return
    if isinstance(logits, list):
        logits[start:end] = [float("-inf")] * (end - start)
    else:
        logits[..., start:end] = float("-inf")


@contextmanager
def constrained_sampling(max_gap_ticks: int | None = None) -> Iterator[None]:
    """Constrain sampled notes to piano and bound gaps between event times."""
    from anticipation import vocab
    sample = __import__("anticipation.sample", fromlist=["sample"])

    max_gap = vocab.TIME_RESOLUTION if max_gap_ticks is None else max_gap_ticks
    if max_gap < 0:
        raise ValueError("max_gap_ticks must be non-negative")

    original_safe_logits = sample.safe_logits
    original_future_logits = sample.future_logits

    def safe_logits(*args, **kwargs):
        logits = _argument(original_safe_logits, args, kwargs, "logits", 0)
        idx = _argument(original_safe_logits, args, kwargs, "idx", 1)
        result = original_safe_logits(*args, **kwargs)
        if int(idx) % 3 == 2:
            _mask_range(
                logits,
                vocab.NOTE_OFFSET + 128,
                vocab.NOTE_OFFSET + vocab.MAX_NOTE,
            )
        return result

    def future_logits(*args, **kwargs):
        logits = _argument(original_future_logits, args, kwargs, "logits", 0)
        curtime = _argument(original_future_logits, args, kwargs, "curtime", 1)
        result = original_future_logits(*args, **kwargs)
        start = (
            vocab.TIME_OFFSET + max(int(curtime), 0) + max_gap + 1
        )
        _mask_range(logits, start, vocab.TIME_OFFSET + vocab.MAX_TIME)
        return result

    sample.safe_logits = safe_logits
    sample.future_logits = future_logits
    try:
        yield
    finally:
        sample.safe_logits = original_safe_logits
        sample.future_logits = original_future_logits
