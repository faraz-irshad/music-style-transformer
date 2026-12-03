# Style-Conditioned Piano Accompaniment

This project takes a melody MIDI, preserves its notes, and generates a new
piano accompaniment in Baroque or Romantic style. Real inference uses the
pretrained Anticipatory Music Transformer and the matching style-specific LoRA
adapter. Successful results are downloadable as MIDI and, when rendering is
available, WAV. This is accompaniment generation, not full style transfer.

> Screenshot placeholder — add a screenshot of the live generation and saved
> example pages after a real browser run.

## Architecture

```text
React/TypeScript web/
        │ HTTP (/api)
        ▼
FastAPI interface ── application services ── domain models
        │                     │
        └──────── infrastructure adapters ───┘
                                  │
                    research/training/evaluation
```

The domain defines notes, melodies, styles, accompaniment, and validation
results. Application services coordinate generation and upload/job workflows
through generator, MIDI-codec, and renderer ports. Infrastructure supplies
local-model, replay, MIDI, and audio adapters. Research data, training, and
evaluation code is kept separate from runtime layers.

## Main commands

```bash
make setup    # install the Python package and web dependencies
make doctor   # report required and optional tools, config, and adapters
make demo     # start demo-mode API and web UI; uses only real saved examples
make run      # start real local generation and web UI
```


The demo is intentionally empty until a genuine output is added. Do not
fabricate demo audio. To add a validated result, use
[`scripts/add_demo_example.py`](scripts/add_demo_example.py) with the melody,
generated MIDI, style, and provenance.

## Repository map

```text
src/accompaniment/domain/          Pure music-domain values and errors
src/accompaniment/application/     Services and ports
src/accompaniment/infrastructure/  Model, replay, MIDI, and audio adapters
src/accompaniment/interface/       FastAPI and command-line entry points
src/accompaniment/research/        Data preparation, training, evaluation
web/                               React/Vite user interface
notebooks/                         Colab notebooks (not run as part of setup)
data/demo/                         Optional real saved examples and manifest
```

## Behavior and limits

Uploads accept `.mid` and `.midi`, up to 20 MiB, 90 seconds, and 20,000
non-drum notes. Generation jobs use a bounded queue of three. Melody
preservation is matched one-to-one by pitch, onset (25 ms), and duration
(50 ms). Zero added accompaniment notes is invalid; fewer than 10 generated
groups remains a warning.

The demo adapter replays only explicitly indexed real outputs. If
`data/demo/manifest.json` is absent or empty, the API stays available and
reports “No demo examples yet”; it does not synthesize sample results.

## License and data notes

MAESTRO-derived MIDI and adapters retain their applicable non-commercial
license conditions. The pretrained base model was trained on Lakh MIDI; data
memorization cannot be ruled out. Consult the dataset and model licenses before
redistribution.
