"""Add a real generated output to data/demo/ with validation and manifest entry.

Usage::

    .venv-inference/bin/python scripts/add_demo_example.py \\
        --melody  /path/to/melody.mid \\
        --output  /path/to/generated.mid \\
        --style   baroque \\
        --note    "Generated 2025-01-01, seed 42, adapter_baroque/final, RTX 3090"

The output MIDI must contain accompaniment notes beyond the melody notes
(added_note_count > 0). The script rejects outputs that fail this check.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from accompaniment.application.services.validation_service import ValidationService
from accompaniment.infrastructure.midi.pretty_midi_codec import PrettyMidiCodec
from accompaniment.domain.melody import Melody
from accompaniment.domain.style import Style


def _melody_key(melody: Melody) -> str:
    return json.dumps(
        [[n.start, n.end, n.pitch] for n in sorted(melody.notes, key=lambda n: (n.start, n.pitch))],
        separators=(",", ":"),
    )


def _file_hash(path: Path) -> str:
    return hashlib.sha1(path.read_bytes()).hexdigest()[:8]


def add_demo_example(
    melody_path: str | Path,
    output_path: str | Path,
    style: Style,
    provenance: str,
    demo_dir: str | Path,
    wav_path: str | Path | None = None,
) -> dict[str, Any]:
    """Validate and copy one genuine accompaniment into a demo directory."""
    melody_source = Path(melody_path).resolve()
    output_source = Path(output_path).resolve()
    wav_source = Path(wav_path).resolve() if wav_path is not None else None

    for source in (melody_source, output_source, wav_source):
        if source is not None and not source.is_file():
            raise FileNotFoundError(f"File not found: {source}")

    codec = PrettyMidiCodec()
    melody = Melody(codec.decode(melody_source.read_bytes()).notes)
    generated_notes = codec.decode(output_source.read_bytes()).notes

    report, _ = ValidationService().validate_and_partition(melody, generated_notes)
    if report.added_note_count == 0:
        raise ValueError(
            "Rejected: output has 0 accompaniment notes "
            f"(melody_preserved={report.melody_notes_preserved}/"
            f"{report.melody_notes_expected}). Only add real generated outputs."
        )

    target_dir = Path(demo_dir).resolve()
    target_dir.mkdir(parents=True, exist_ok=True)
    tag = _file_hash(output_source)
    melody_name = f"melody_{tag}.mid"
    output_name = f"{style.value}_{tag}.mid"
    wav_name = f"{style.value}_{tag}.wav" if wav_source else None
    destinations = [target_dir / melody_name, target_dir / output_name]
    if wav_name is not None:
        destinations.append(target_dir / wav_name)
    existing = [path for path in destinations if path.exists()]
    if existing:
        raise FileExistsError(
            "Destination already exists: "
            + ", ".join(str(path) for path in existing)
        )

    manifest_path = target_dir / "manifest.json"
    manifest: dict[str, Any] = {}
    if manifest_path.is_file():
        loaded: Any = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not isinstance(loaded, dict):
            raise ValueError(f"Demo manifest must be a JSON object: {manifest_path}")
        manifest = loaded

    key = _melody_key(melody)
    if key not in manifest:
        manifest[key] = {}
    if not isinstance(manifest[key], dict):
        raise ValueError(f"Demo manifest melody entry must be an object: {key}")
    entry: dict[str, Any] = {
        "melody_file": melody_name,
        "output_midi": output_name,
        "output_wav": wav_name,
        "provenance": provenance,
        "added_note_count": report.added_note_count,
        "melody_notes_preserved": report.melody_notes_preserved,
    }
    manifest[key][style.value] = entry

    shutil.copy2(melody_source, destinations[0])
    shutil.copy2(output_source, destinations[1])
    if wav_source is not None and wav_name is not None:
        shutil.copy2(wav_source, target_dir / wav_name)
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return entry


def main() -> None:
    """Parse arguments and add a real output to the repository demo directory."""
    parser = argparse.ArgumentParser(description="Add a real demo example to data/demo/.")
    parser.add_argument("--melody", required=True, help="Melody MIDI file")
    parser.add_argument("--output", required=True, help="Generated output MIDI file")
    parser.add_argument("--style", required=True, choices=["baroque", "romantic"])
    parser.add_argument("--wav", default=None, help="Optional rendered WAV file")
    parser.add_argument("--note", required=True, help="Provenance note (date, seed, adapter, hardware)")
    args = parser.parse_args()

    try:
        entry = add_demo_example(
            args.melody,
            args.output,
            Style(args.style),
            args.note,
            REPO_ROOT / "data" / "demo",
            args.wav,
        )
    except (FileNotFoundError, FileExistsError, ValueError) as error:
        parser.exit(1, f"{error}\n")

    print("Added {} example to data/demo/".format(args.style))
    print(f"  melody:  {entry['melody_file']}")
    print(f"  output:  {entry['output_midi']}")
    if entry["output_wav"]:
        print(f"  wav:     {entry['output_wav']}")
    print(f"  added_note_count: {entry['added_note_count']}")


if __name__ == "__main__":
    main()
