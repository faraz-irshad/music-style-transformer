# Local Piano Accompaniment App

The app accepts a melody MIDI, selects one of the trained Baroque/Romantic LoRA
adapters, and generates a new MIDI arrangement using the existing Anticipation
sampling, melody controls, preservation checks, and MIDI conversion. WAV
rendering is optional: a rendering failure leaves the generated MIDI available.
Preserved melody notes are counted separately from additional accompaniment.

## Requirements

- Repository-local `.venv-inference/` with the verified CPU PyTorch,
  Transformers, PEFT, Anticipation, MIDI, and YAML dependencies.
- Existing local adapters:
  `artifacts/adapter_baroque/final` and
  `artifacts/adapter_romantic/final`.
- The configured base model (`model.name` in `config.yaml`) available in the
  Hugging Face cache or downloadable when generation is explicitly requested.
- Node.js/npm and the existing dependencies in `web/node_modules`.
- Optional audio: a working fluidsynth backend/soundfont, or change
  `rendering.backend` to the existing `numpy` fallback in `config.yaml`.

The backend is a FastAPI application. The existing React/Vite/Mantine frontend
is retained.

## Start locally

Open two terminals, both from the repository root.

**Terminal 1 — FastAPI backend**

```bash
cd /home/the_coder/Code/Thesis_n_Docs/Thesis
ACCOMPANIMENT_MODE=real .venv-inference/bin/uvicorn \
  accompaniment.interface.api.main:app --host 127.0.0.1 --port 8000
```

**Terminal 2 — frontend**

```bash
cd /home/the_coder/Code/Thesis_n_Docs/Thesis
cd web
npm run dev -- --host 127.0.0.1
```

Open <http://127.0.0.1:5173>. Vite proxies `/api` requests to the local
controller at `http://127.0.0.1:8000`. Both servers bind to localhost.

## Workflow

1. Upload a MIDI melody and choose Baroque or Romantic.
2. Generate accompaniment; the app submits the job.
3. Follow the Job status screen while generation runs.
4. View the Result when generation succeeds, or Error if it fails.
5. From Result or Error, start another upload or close the app.

## Architecture

- `src/accompaniment/application`: generation, validation, upload, and job
  services, with ports for generators, MIDI codecs, and audio renderers.
- `src/accompaniment/infrastructure`: adapters for local inference, replay,
  MIDI, and audio rendering.
- `src/accompaniment/interface/api`: FastAPI application, dependency wiring,
  and `/api` routes.
- `web/src`: existing React/Vite/TypeScript/Mantine app, updated for upload,
  style selection, asynchronous job status, and MIDI/WAV results.

The browser sends MIDI bytes to the controller; no user-controlled shell
commands are constructed. Jobs are held in memory and results are stored under
`results/local_inference/<generated-id>/`. Restarting the backend loses the
in-memory job status. Do not bind the backend to a non-localhost address.

## Checks

From the repository root:

```bash
env -u PYTHONPATH -u PYTHONHOME PYTHONNOUSERSITE=1 \
  .venv-inference/bin/python -m pytest \
  tests/test_api.py tests/test_local_inference.py -v
cd web && npm run build
```

These are lightweight validation/build checks; they do not load the base model
or run actual inference.
