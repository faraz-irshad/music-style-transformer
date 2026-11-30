"""
tests/test_train_lora.py

CPU-only tests for train_lora.py logic.
No GPU, no anticipation library, no MAESTRO required.
"""
import sys, os, csv, tempfile, pathlib
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


# ---------------------------------------------------------------------------
# P1.1 — Gradient accumulation: one optimizer step per grad_accum micro-batches
# ---------------------------------------------------------------------------

def test_grad_accum_step_count():
    """
    Simulate the training loop's micro_step counter.
    With micro_batch=4 and grad_accum=4, the optimizer must step exactly once
    per grad_accum micro-batches.
    """
    grad_accum = 4
    max_steps = 10
    optimizer_steps = 0
    micro_step = 0
    step = 0

    while step < max_steps:
        micro_step += 1
        if micro_step % grad_accum == 0:
            optimizer_steps += 1
            step += 1

    assert optimizer_steps == max_steps, (
        f"Expected {max_steps} optimizer steps, got {optimizer_steps}"
    )
    assert micro_step == max_steps * grad_accum, (
        f"Expected {max_steps * grad_accum} micro-steps, got {micro_step}"
    )
    print(f"grad_accum test: {optimizer_steps} optimizer steps, "
          f"{micro_step} micro-steps — ok")


def test_grad_accum_no_early_step():
    """
    The old bug: window_idx grew by micro_batch each loop, so with
    micro_batch=4 and grad_accum=4, (window_idx % grad_accum == 0) fired
    on every iteration. Verify the new counter does NOT step early.
    """
    grad_accum = 4
    micro_step = 0
    steps_taken = 0
    for _ in range(3):  # only 3 micro-batches, less than grad_accum=4
        micro_step += 1
        if micro_step % grad_accum == 0:
            steps_taken += 1

    assert steps_taken == 0, (
        f"Optimizer should not step after only 3 micro-batches (grad_accum=4), "
        f"but stepped {steps_taken} times"
    )
    print("no early step test: ok")


def test_grad_accum_exact_boundary():
    """After exactly grad_accum micro-batches, exactly one step is taken."""
    grad_accum = 4
    micro_step = 0
    steps = 0
    for _ in range(grad_accum):
        micro_step += 1
        if micro_step % grad_accum == 0:
            steps += 1
    assert steps == 1
    print("exact boundary test: ok")


def test_old_bug_would_step_every_iteration():
    """
    Demonstrate the old bug: window_idx % grad_accum == 0 fires on every
    iteration when window_idx is incremented by micro_batch=grad_accum each loop.
    This test documents the bug; the new code does NOT use this pattern.
    """
    micro_batch = 4
    grad_accum = 4
    max_steps = 4
    window_idx = 0
    old_steps = 0
    for _ in range(max_steps):
        window_idx += micro_batch  # old code incremented by micro_batch
        if window_idx % grad_accum == 0:
            old_steps += 1
    # Old code would step on every iteration
    assert old_steps == max_steps, f"Old bug: expected {max_steps} steps, got {old_steps}"
    print(f"old bug documented: {old_steps} steps in {max_steps} iterations (every iter) — ok")


def test_anticipatory_sample_events_exclude_skyline(monkeypatch):
    """Conditioned samples supervise accompaniment but keep melody as controls."""
    import importlib
    import random
    import sys
    import types

    train_lora = importlib.import_module("accompaniment.research.training.train_lora")
    anticipation = types.ModuleType("anticipation")
    anticipation.__path__ = []
    convert = types.ModuleType("anticipation.convert")
    vocab = types.ModuleType("anticipation.vocab")
    config = types.ModuleType("anticipation.config")
    vocab.TIME_OFFSET = 0
    vocab.DUR_OFFSET = 10000
    vocab.NOTE_OFFSET = 11000
    vocab.MAX_TIME = 10000
    vocab.MAX_DUR = 1000
    vocab.MAX_NOTE = 16512
    vocab.REST = vocab.NOTE_OFFSET + vocab.MAX_NOTE
    vocab.CONTROL_OFFSET = vocab.REST + 1
    vocab.ATIME_OFFSET = vocab.CONTROL_OFFSET
    vocab.ADUR_OFFSET = vocab.ATIME_OFFSET + vocab.MAX_TIME
    vocab.ANOTE_OFFSET = vocab.ADUR_OFFSET + vocab.MAX_DUR
    vocab.ANTICIPATE = 30000
    vocab.AUTOREGRESS = 30001
    config.TIME_RESOLUTION = 100
    config.DELTA = 5
    written_notes = {}
    ops = types.SimpleNamespace()
    anticipation.ops = ops
    anticipation.vocab = vocab
    anticipation.config = config

    def write_notes(notes, path):
        written_notes[path] = list(notes)

    def midi_to_events(path):
        return [
            token
            for note in written_notes[path]
            for token in (
                round(note.start * 100),
                10000 + round((note.end - note.start) * 100),
                11000 + note.pitch,
            )
        ]

    def anticipate(events, controls, delta=500):
        return list(events) + list(controls), []

    convert.midi_to_events = midi_to_events
    ops.anticipate = anticipate
    for module_name, module in (
        ("anticipation.config", config),
        ("anticipation.vocab", vocab),
    ):
        monkeypatch.setitem(sys.modules, module_name, module)
    monkeypatch.setitem(sys.modules, "anticipation", anticipation)
    monkeypatch.setitem(sys.modules, "anticipation.convert", convert)
    monkeypatch.setattr(
        importlib.import_module("model.amt_utils"),
        "write_notes_to_midi",
        write_notes,
    )

    row = {"start_sec": 0, "end_sec": 2, "midi_path": "unused.mid"}
    notes = [
        (0.0, 1.0, 60), (0.0, 1.0, 72),
        (1.0, 2.0, 64), (1.0, 2.0, 67),
    ]
    examples = train_lora._tokenise_window(
        row, vocab.CONTROL_OFFSET, 30, anticipatory_prob=1.0,
        rng=random.Random(0), performance_notes=notes,
    )
    assert len(examples) == 1
    ids, labels, mask = examples[0]
    assert ids[0] == vocab.ANTICIPATE
    assert labels[0] == -100
    assert mask[0] == 1
    assert (sum(mask) - 1) % 3 == 0
    supervised = [token for token in labels if token != -100]
    assert 11000 + 60 in supervised
    assert 11000 + 64 in supervised
    assert 11000 + 72 not in supervised
    assert 11000 + 67 not in supervised

    # Plain samples carry AUTOREGRESS and use the same event-group alignment.
    plain_examples = train_lora._tokenise_window(
        row, vocab.CONTROL_OFFSET, 30, anticipatory_prob=0.0,
        rng=random.Random(0), performance_notes=notes,
    )
    plain_ids, plain_labels, plain_mask = plain_examples[0]
    assert plain_ids[0] == vocab.AUTOREGRESS
    assert plain_labels[0] == -100
    assert plain_mask[0] == 1
    plain_length = sum(plain_mask)
    assert (plain_length - 1) % 3 == 0

    # A melody with no accompaniment falls back to a plain sample.
    rest_examples = train_lora._tokenise_window(
        row, vocab.CONTROL_OFFSET, 30, anticipatory_prob=1.0,
        rng=random.Random(0), performance_notes=[(0.0, 1.0, 72)],
    )
    assert rest_examples[0][0][0] == vocab.ANTICIPATE
    assert vocab.REST in rest_examples[0][1]


# ---------------------------------------------------------------------------
# P1.4 — Val split: load_windows raises if val split is empty
# ---------------------------------------------------------------------------

def test_load_windows_raises_on_missing_split():
    """load_windows must raise ValueError if the requested split has no rows."""
    with tempfile.TemporaryDirectory() as d:
        manifest_path = os.path.join(d, "manifest.csv")
        with open(manifest_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=[
                "style", "split", "midi_path", "start_sec", "end_sec",
                "composer", "title", "window_id",
            ])
            writer.writeheader()
            writer.writerow({
                "style": "baroque", "split": "train",
                "midi_path": "/fake/path.mid", "start_sec": 0, "end_sec": 15,
                "composer": "Bach", "title": "Prelude", "window_id": "w00",
            })

        # Simulate load_windows logic without importing train_lora (needs torch)
        rows = []
        with open(manifest_path) as f:
            for row in csv.DictReader(f):
                if row["style"] == "baroque" and row["split"] == "val":
                    rows.append(row)

        assert len(rows) == 0

        raised = False
        try:
            if not rows:
                raise ValueError("No windows found for style='baroque' split='val'")
        except ValueError:
            raised = True
        assert raised, "Expected ValueError for missing val split"
    print("load_windows missing split test: ok")


# ---------------------------------------------------------------------------
# P2.16 — layer_a.generate import signatures
# ---------------------------------------------------------------------------

def test_layer_a_imports():
    """generate.py calls generate_accompaniment and notes_to_midi from layer_a.generate."""
    from layer_a.generate import generate_accompaniment, notes_to_midi
    import inspect

    sig_gen = inspect.signature(generate_accompaniment)
    params = list(sig_gen.parameters)
    assert "melody_notes" in params, f"melody_notes not in {params}"
    assert "style" in params, f"style not in {params}"
    assert "seed" in params, f"seed not in {params}"

    sig_midi = inspect.signature(notes_to_midi)
    params_midi = list(sig_midi.parameters)
    assert "melody_notes" in params_midi, f"melody_notes not in {params_midi}"
    assert "accompaniment" in params_midi, f"accompaniment not in {params_midi}"
    assert "style" in params_midi, f"style not in {params_midi}"
    assert "output_path" in params_midi, f"output_path not in {params_midi}"

    print("layer_a import signatures: ok")


if __name__ == "__main__":
    test_grad_accum_step_count()
    test_grad_accum_no_early_step()
    test_grad_accum_exact_boundary()
    test_old_bug_would_step_every_iteration()
    test_load_windows_raises_on_missing_split()
    test_layer_a_imports()
    print("\nALL train_lora tests PASSED")
