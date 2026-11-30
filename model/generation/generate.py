"""
generate.py

For each test melody, generates Baroque and Romantic accompaniments using:
  - Base AMT  (layer: base_amt)         -- generated ONCE per melody, style=none
  - Layer A   (layer: layer_a_scripted) -- rule-based, NOT a learned model
  - Layer C   (layer: layer_c_lora)     -- base + LoRA adapter

Run on Colab GPU via colab/06_generate.ipynb.

Output filenames:
  base_amt_{mel_id}_none.mid/.wav
  layer_a_scripted_{mel_id}_{style}.mid/.wav
  layer_c_lora_{mel_id}_{style}.mid/.wav
  melody_{mel_id}.mid   -- input melody saved separately for evaluation

UNVERIFIED (require Colab run):
  - anticipation.ops combine/clip routine name and signature
  - events_to_midi return type (normalised in amt_utils.events_to_pretty_midi)
"""
from __future__ import annotations
import argparse
import csv
from collections import Counter
from pathlib import Path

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
    from model.amt_utils import melody_notes_to_controls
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
    from model.generation.sampling import constrained_sampling
    from model.generation.anticipation_compat import generate_conditioned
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
    from model.layer_a.generate import generate_accompaniment, notes_to_midi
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
    from model.generation.sampling import constrained_sampling
    from model.generation.anticipation_compat import generate_conditioned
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
    from model.amt_utils import events_to_pretty_midi
    return events_to_pretty_midi(events)


def save_midi(pm, path: str) -> None:
    from model.amt_utils import save_midi_file
    save_midi_file(pm, path)


def do_render_wav(pm, path: str, rendering: dict | None = None):
    from model.amt_utils import render_wav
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


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(config_path: str = "config.yaml") -> None:
    """Run batch generation through the shared CLI service."""
    from accompaniment.interface.cli.generate import run_batch

    run_batch(config_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    main(parser.parse_args().config)
