# data/demo — Saved Accompaniment Examples

Real generated outputs go here. Each entry is a melody MIDI, an output MIDI,
an optional WAV, and a manifest entry recording provenance.

## Adding an example

Use `scripts/add_demo_example.py` after running real generation:

```bash
.venv-inference/bin/python scripts/add_demo_example.py \
    --melody  /path/to/melody.mid \
    --output  /path/to/generated.mid \
    --style   baroque \
    --note    "Generated 2025-01-01, seed 42, adapter_baroque/final, RTX 3090"
```

The script validates that the output contains accompaniment notes (added_note_count > 0)
and rejects it otherwise. On success it copies the files here and appends to manifest.json.

## manifest.json format

```json
{
  "[[0,0.25,60],[0.25,0.5,62]]": {
    "baroque": {
      "melody_file": "melody_abc123.mid",
      "output_midi": "baroque_abc123.mid",
      "output_wav":  "baroque_abc123.wav",
      "provenance":  "Generated 2025-01-01, seed 42, adapter_baroque/final, RTX 3090"
    }
  }
}
```

The top-level key is the JSON-serialised melody (sorted by onset then pitch,
`[start, end, pitch]` triples, no spaces) — the same key used by `ReplayGenerator`.

## Current status

No examples have been added yet. `make demo` will start the API and UI with a
"No demo examples yet" message. Add real outputs with the script above.
