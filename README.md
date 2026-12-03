# Music Style Transformer

Generate a Baroque or Romantic piano accompaniment for a melody MIDI while
preserving the input melody.

## Setup and run

From the repository root, run `./run.sh demo` to start the replay demo or
`./run.sh real` to use local model inference. The script creates
`.venv-inference`, installs the package, builds the web app when needed, and
opens the local app. Real inference requires the configured base model and
matching LoRA adapters.

## Colab and reproducibility

Open [notebooks/colab.ipynb](./notebooks/colab.ipynb) in Colab and run the
Setup, Train, and Generate sections in order. The `thesis-v1` tag is the
pre-refactor reference for reproducing the thesis results; use the same
configuration, data, caches, and model artifacts.

## Architecture

The application follows MVC: the React frontend is the View, [api.py](./src/accompaniment/api.py)
is the Controller, and [midi.py](./src/accompaniment/midi.py),
[layer_a.py](./src/accompaniment/layer_a.py), and
[neural.py](./src/accompaniment/neural.py) form the Model. The thesis pipeline
is separate: `data -> train -> generate -> evaluate`; it reuses the Model and
does not depend on the Controller.

```text
src/accompaniment/    Flat application and thesis pipeline modules
web/                  React/Vite frontend
notebooks/colab.ipynb  Colab setup, training, and generation
data/demo/            Saved demo MIDI examples
tests/                Smoke and architecture checks
```

**Where is what**
- `src/accompaniment/midi.py`, `layer_a.py`, `neural.py`: Model.
- `src/accompaniment/api.py`: HTTP Controller and demo replay.
- `src/accompaniment/data.py`, `train.py`, `generate.py`, `evaluate.py`: thesis pipeline.
- `web/`, `notebooks/`, `data/demo/`, `tests/`: interface, experiments, examples, and checks.
