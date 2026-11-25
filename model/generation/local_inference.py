"""Single-melody, local-adapter CPU inference entry point."""
from __future__ import annotations

import argparse
import json
import math
import os
import tempfile
from pathlib import Path

import yaml

from model.generation.generate import (
    events_to_pm,
    generate_layer_c,
    load_clean_base,
    load_melody_notes,
    melody_endpoint,
    save_midi,
)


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


def main(argv: list[str] | None = None) -> None:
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
    main()
