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

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from accompaniment.application.services.validation_service import ValidationService
from accompaniment.infrastructure.midi.pretty_midi_codec import PrettyMidiCodec
from accompaniment.domain.melody import Melody


def _melody_key(melody: Melody) -> str:
    return json.dumps(
        [[n.start, n.end, n.pitch] for n in sorted(melody.notes, key=lambda n: (n.start, n.pitch))],
        separators=(",", ":"),
    )


def _file_hash(path: Path) -> str:
    return hashlib.sha1(path.read_bytes()).hexdigest()[:8]


def main() -> None:
    parser = argparse.ArgumentParser(description="Add a real demo example to data/demo/.")
    parser.add_argument("--melody", required=True, help="Melody MIDI file")
    parser.add_argument("--output", required=True, help="Generated output MIDI file")
    parser.add_argument("--style", required=True, choices=["baroque", "romantic"])
    parser.add_argument("--wav", default=None, help="Optional rendered WAV file")
    parser.add_argument("--note", required=True, help="Provenance note (date, seed, adapter, hardware)")
    args = parser.parse_args()

    melody_path = Path(args.melody).resolve()
    output_path = Path(args.output).resolve()
    wav_path = Path(args.wav).resolve() if args.wav else None

    for p in [melody_path, output_path]:
        if not p.is_file():
            sys.exit(f"File not found: {p}")
    if wav_path and not wav_path.is_file():
        sys.exit(f"WAV file not found: {wav_path}")

    codec = PrettyMidiCodec()
    melody = Melody(codec.decode(melody_path.read_bytes()).notes)
    generated_notes = codec.decode(output_path.read_bytes()).notes

    report, _ = ValidationService().validate_and_partition(melody, generated_notes)
    if report.added_note_count == 0:
        sys.exit(
            f"Rejected: output has 0 accompaniment notes "
            f"(melody_preserved={report.melody_notes_preserved}/{report.melody_notes_expected}). "
            "Only add real generated outputs."
        )

    demo_dir = REPO_ROOT / "data" / "demo"
    demo_dir.mkdir(parents=True, exist_ok=True)

    tag = _file_hash(output_path)
    dest_melody = demo_dir / f"melody_{tag}.mid"
    dest_output = demo_dir / f"{args.style}_{tag}.mid"
    dest_wav: Path | None = None

    for src, dst in [(melody_path, dest_melody), (output_path, dest_output)]:
        if dst.exists():
            sys.exit(f"Destination already exists: {dst}. Remove it first.")
    shutil.copy2(melody_path, dest_melody)
    shutil.copy2(output_path, dest_output)
    if wav_path:
        dest_wav = demo_dir / f"{args.style}_{tag}.wav"
        if dest_wav.exists():
            sys.exit(f"Destination already exists: {dest_wav}. Remove it first.")
        shutil.copy2(wav_path, dest_wav)

    manifest_path = demo_dir / "manifest.json"
    manifest: dict = {}
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    key = _melody_key(melody)
    if key not in manifest:
        manifest[key] = {}
    manifest[key][args.style] = {
        "melody_file": dest_melody.name,
        "output_midi": dest_output.name,
        "output_wav": dest_wav.name if dest_wav else None,
        "provenance": args.note,
        "added_note_count": report.added_note_count,
        "melody_notes_preserved": report.melody_notes_preserved,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print(f"Added {args.style} example to data/demo/")
    print(f"  melody:  {dest_melody.name}")
    print(f"  output:  {dest_output.name}")
    if dest_wav:
        print(f"  wav:     {dest_wav.name}")
    print(f"  added_note_count: {report.added_note_count}")
    print(f"  manifest entries: {sum(len(v) for v in manifest.values())}")


if __name__ == "__main__":
    main()
