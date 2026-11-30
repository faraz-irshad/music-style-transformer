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
- Node.js/npm and the existing dependencies in `view/node_modules`.
- Optional audio: a working fluidsynth backend/soundfont, or change
  `rendering.backend` to the existing `numpy` fallback in `config.yaml`.

No separate Python web framework is required. The web controller uses the
Python standard library; the existing React/Vite/Mantine frontend is retained.

## Start locally

Open two terminals, both from the repository root.

**Terminal 1 — backend/controller**

```bash
cd /home/the_coder/Code/Thesis_n_Docs/Thesis
env -u PYTHONPATH -u PYTHONHOME PYTHONNOUSERSITE=1 \
  .venv-inference/bin/python -m controller.local_inference_server
```

**Terminal 2 — frontend**

```bash
cd /home/the_coder/Code/Thesis_n_Docs/Thesis
cd view
npm run dev -- --host 127.0.0.1
```

Open <http://127.0.0.1:5173>. Vite proxies `/api` requests to the local
controller at `http://127.0.0.1:8000`. Both servers bind to localhost.

## Workflow and honest result states

1. Select one `.mid`/`.midi` melody file (maximum 20 MiB, 90 seconds, and
   20,000 non-drum notes). The input MIDI is validated and rendered to an audio
   preview asynchronously; previewing does not load the model or create a
   generation job. Its WAV is rendered once and reused for playback/download
   while its preview remains available.
2. Select Baroque or Romantic. Each style maps directly to its corresponding
   repository-local trained adapter; there is no historical-adapter or
   rule-based fallback.
3. Generate explicitly. Upload parsing/validation happens before queueing.
   Preview work and generation share a single background worker, so only one
   base model is loaded for inference at a time and neither rendering task
   occupies the HTTP request path. The UI reports queued, generating,
   rendering, completed, or failed; there is no fabricated percentage progress.
4. On completion, download the MIDI. If WAV rendering succeeded, play/download
   its WAV. If rendering failed, the MIDI remains available and the UI explains
   that audio is unavailable.
5. The input and result use separate labelled players. Starting one pauses the
   other; neither plays automatically. Changing the selected file resets its
   player and clears the previous result so it cannot be confused with the new
   input. WAV playback endpoints support byte ranges for browser seeking.
6. The result reports total MIDI notes, matched melody notes, and remaining
   accompaniment notes. Matching is one-to-one by pitch, onset (25 ms), and
   duration (50 ms). If no additional notes remain, the UI explicitly reports
   that accompaniment was not produced.

## Architecture

- `model/generation/local_inference.py`: shared local inference path used by
  the CLI and controller. Loads the selected local adapter and calls the
  existing generation and MIDI helpers.
- `controller/local_inference_server.py`: validates MIDI and limits, queues
  safe per-job paths, executes one background generation/render worker,
  renders input previews without inference, computes output note counts, and
  serves byte-range audio/job/artifact routes.
- `view/src`: existing React/Vite/TypeScript/Mantine app, updated for upload,
  style selection, asynchronous job status, and MIDI/WAV results.

The browser sends MIDI bytes to the controller; no user-controlled shell
commands are constructed. Jobs are held in memory and results are stored under
`results/local_inference/<generated-id>/`. Restarting the backend loses the
in-memory job status. Do not bind the backend to a non-localhost address.

## Checks

From the repository root:

```bash
env -u PYTHONPATH -u PYTHONHOME PYTHONNOUSERSITE=1 \
  .venv-inference/bin/python -m unittest \
  tests.test_local_inference_server tests.test_local_inference -v
cd view && npm run build
```

These are lightweight validation/build checks; they do not load the base model
or run actual inference.
