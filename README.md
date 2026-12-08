# Music Style Transformer

Generate a Baroque or Romantic piano accompaniment for a melody MIDI while
preserving the input melody.

## Setup and run

Requires Python 3.10+ and Node.js (for the web UI).

```bash
./run.sh demo   # replay saved demo outputs — no model weights needed
./run.sh real   # local neural inference — requires model weights and adapters
```

`run.sh` creates `.venv-inference`, installs the package (`pip install -e .`),
builds the React frontend when sources are newer than `web/dist/`, and opens
`http://127.0.0.1:8000` once the server is healthy.

### Real inference prerequisites

- Base model configured in `config.yaml` under `model.name`
  (default: `stanford-crfm/music-medium-800k`)
- LoRA adapters at `artifacts/adapter_baroque/final/` and
  `artifacts/adapter_romantic/final/`

### ML dependencies

The core package installs only the inference stack. Training and evaluation
require the `ml` extras:

```bash
pip install -e ".[ml]"
```

## CLI entry points

| Command | Module |
|---|---|
| `accompaniment-generate` | `accompaniment.generate` |
| `accompaniment-train` | `accompaniment.train` |
| `accompaniment-evaluate` | `accompaniment.evaluate` |

## Colab and reproducibility

Open [notebooks/colab.ipynb](./notebooks/colab.ipynb) in Colab and run the
Setup, Train, and Generate sections in order. The `thesis-v1` tag is the
pre-refactor reference for reproducing the thesis results; use the same
`config.yaml`, data, caches, and model artifacts.

## Architecture

The application follows MVC: the React frontend is the View,
[api.py](./src/accompaniment/api.py) is the Controller, and
[midi.py](./src/accompaniment/midi.py),
[layer_a.py](./src/accompaniment/layer_a.py), and
[neural.py](./src/accompaniment/neural.py) form the Model. The thesis pipeline
is separate (`data → train → generate → evaluate`), reuses the Model, and does
not depend on the Controller.

```text
src/accompaniment/     Flat application and thesis pipeline modules
web/                   React/Vite frontend
notebooks/colab.ipynb  Colab setup, training, and generation
data/demo/             Saved demo MIDI examples and manifest
artifacts/             LoRA adapter weights (adapter_baroque/, adapter_romantic/)
results/               Generation and evaluation outputs
tests/                 Smoke and architecture checks
config.yaml            Single configuration file for all pipeline stages
```

### Where is what

- `midi.py` — domain types (`Note`, `Melody`, `Style`), `PrettyMidiCodec`,
  `ValidationService`, `UploadService`, `FluidSynthRenderer`, `NumpyRenderer`
- `layer_a.py` — deterministic rule-based accompaniment: key detection,
  Viterbi harmonic planning, Baroque/Romantic beat patterns
- `neural.py` — Anticipation-based neural inference: token codec,
  `generate_conditioned`, `constrained_sampling`, `LocalLoraGenerator`,
  `LoraGenerator`, `ReplayGenerator`, `GenerationService`
- `api.py` — FastAPI HTTP controller, `JobService` worker queue, demo replay
  wiring; exposes `POST /api/jobs`, `GET /api/jobs/{id}`, MIDI/WAV download,
  and input-preview endpoints
- `config.py` — typed `Settings` loaded from `config.yaml`
- `data.py`, `train.py`, `generate.py`, `evaluate.py` — thesis pipeline

## Generation pipeline

```
MIDI upload (≤ 20 MiB, ≤ 90 s, ≤ 20 000 notes)
  → PrettyMidiCodec.decode        parse to Note list
  → UploadService.validate        domain limit checks
  → [demo]  ReplayGenerator       load saved output from data/demo/
    [real]  LocalLoraGenerator    generate_local → generate_layer_c
              melody → control tokens → generate_conditioned (LoRA LM)
              → constrained_sampling  (piano-only, gap-bounded logits)
              → events_to_pretty_midi
  → ValidationService             melody-preservation check (25 ms / 50 ms)
  → PrettyMidiCodec.encode        MIDI bytes
  → FluidSynthRenderer            44 100 Hz WAV via FluidSynth
    NumpyRenderer                 22 050 Hz additive-sine fallback
  → balance_melody_accompaniment  melody vel = 80, accompaniment gain = 0.55
```

### Rule-based generator (Layer A)

`layer_a.generate_accompaniment` is deterministic and requires no model:

1. Duration-weighted Krumhansl–Kessler key detection
2. Viterbi harmonic planning — one diatonic chord per bar, transition penalty
   for non-fifth/fourth root motion
3. Per-beat note generation:
   - **Baroque** — bass every beat, two inner voices on odd beats
   - **Romantic** — bass on downbeats, arpeggiated triplet on every beat
4. Sine-curve phrase velocity shaping

### Neural generator (Layer C)

`neural.generate_layer_c` uses the
[Anticipation](https://github.com/jthickstun/anticipation) framework
(GPT-2-based causal LM) with a style-specific LoRA adapter:

1. Melody notes → Anticipation control tokens (shifted by `CONTROL_OFFSET`)
2. Autoregressive sampling conditioned on melody controls
3. `constrained_sampling` patches Anticipation's logit functions at runtime to
   restrict output to piano range and cap inter-event time gaps
4. Merge + verify: all melody notes must survive within 25 ms onset /
   50 ms duration tolerance

## Configuration

All pipeline stages share `config.yaml`. Key sections:

| Section | Purpose |
|---|---|
| `model.name` | HuggingFace base model identifier |
| `lora` | LoRA rank, alpha, dropout, target modules |
| `training` | Batch size, learning rate, steps, data limits |
| `generation` | `top_p`, `max_events`, output directory |
| `rendering` | Backend (`fluidsynth`/`numpy`), soundfont, sample rate |

## API endpoints

| Method | Path | Description |
|---|---|---|
| `GET` | `/api/health` | Mode, demo availability, server status |
| `POST` | `/api/previews` | Validate and render input melody audio |
| `GET` | `/api/previews/{id}` | Preview status |
| `GET` | `/api/previews/{id}/wav` | Input melody WAV |
| `POST` | `/api/jobs` | Submit a generation job |
| `GET` | `/api/jobs/{id}` | Job status |
| `GET` | `/api/jobs/{id}/midi` | Download result MIDI |
| `GET` | `/api/jobs/{id}/wav` | Stream result WAV |
