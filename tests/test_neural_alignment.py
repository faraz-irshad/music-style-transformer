"""CPU tests for token alignment, chunking, generation, and safe experiment paths."""
from __future__ import annotations

import importlib
import math
import sys
import tempfile
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from accompaniment.research.training.sequence import (
    ContextOverflowError,
    SequenceSettings,
    UnconsumedControlsError,
    chunk_sequence,
    example_counts,
    interleave_anticipated_controls,
    pad_event_groups,
    token_weighted_loss_weights,
)


@pytest.fixture
def amt_settings():
    time_resolution = 100
    max_time = 10000
    max_duration = 1000
    max_note = 16512
    time_offset = 0
    duration_offset = max_time
    note_offset = duration_offset + max_duration
    rest = note_offset + max_note
    control_offset = rest + 1
    atime_offset = control_offset
    aduration_offset = atime_offset + max_time
    return SequenceSettings(
        control_offset=control_offset,
        rest_token=rest,
        time_offset=time_offset,
        duration_offset=duration_offset,
        anticipate_time_offset=atime_offset,
        anticipate_duration_offset=aduration_offset,
        time_resolution=time_resolution,
        anticipation_delta=5 * time_resolution,
        padding_density=time_resolution,
    )


def _upstream_anticipate(events, controls, delta, settings):
    remaining = [tuple(controls[i:i + 3]) for i in range(0, len(controls), 3)]
    output = []
    event_time = 0
    for group in (events[i:i + 3] for i in range(0, len(events), 3)):
        while remaining:
            control_time = remaining[0][0] - settings.anticipate_time_offset
            if event_time < control_time - delta:
                break
            output.extend(remaining.pop(0))
        event_time = group[0] - settings.time_offset
        output.extend(group)
    return output, [token for group in remaining for token in group]


def test_rest_padding_matches_upstream_density_and_includes_sparse_end(amt_settings):
    events = [0, 10020, 11060, 350, 10030, 11064]
    padded = pad_event_groups(events, 600, amt_settings)
    assert len(padded) % 3 == 0
    groups = [padded[i:i + 3] for i in range(0, len(padded), 3)]
    assert groups[:3] == [
        [0, 10020, 11060],
        [100, 10000, amt_settings.rest_token],
        [200, 10000, amt_settings.rest_token],
    ]
    assert groups[-1] == [550, 10000, amt_settings.rest_token]


def test_interleave_matches_upstream_order_at_anticipation_boundaries(amt_settings):
    events = [
        0, 10020, 11060,
        600, 10020, 11064,
        700, 10020, 11067,
    ]
    event_times = (0, 500, 501, 1000, 2000)
    controls = [
        token
        for onset in event_times
        for token in (
            amt_settings.anticipate_time_offset + onset,
            amt_settings.anticipate_duration_offset + 100,
            amt_settings.control_offset + 11000 + 60,
        )
    ]
    actual, remaining = interleave_anticipated_controls(
        events, controls, amt_settings
    )
    expected, expected_remaining = _upstream_anticipate(
        events, controls, amt_settings.anticipation_delta, amt_settings
    )
    assert actual == expected
    assert remaining == expected_remaining
    assert [g[0] for g in (
        tuple(actual[i:i + 3]) for i in range(0, len(actual), 3)
    ) if g[2] >= amt_settings.control_offset][:2] == [
        amt_settings.anticipate_time_offset,
        amt_settings.anticipate_time_offset + 500,
    ]
    assert len(remaining) == 3


def test_rest_padding_consumes_every_control_or_reports_leftovers(amt_settings):
    control = [
        amt_settings.anticipate_time_offset,
        amt_settings.anticipate_duration_offset + 100,
        amt_settings.control_offset + 11060,
    ]
    padded = pad_event_groups([], 1000, amt_settings)
    stream, remaining = interleave_anticipated_controls(
        padded, control, amt_settings
    )
    assert not remaining
    assert control[2] in stream
    delayed = [
        amt_settings.anticipate_time_offset + 1000,
        amt_settings.anticipate_duration_offset + 100,
        amt_settings.control_offset + 11060,
    ]
    _stream, remaining = interleave_anticipated_controls(
        [0, 10020, 11060], delayed, amt_settings
    )
    assert remaining == delayed
    with pytest.raises(UnconsumedControlsError, match="1 melody control"):
        raise UnconsumedControlsError(len(remaining) // 3)


def test_training_control_order_matches_generation_sampler_history(amt_settings):
    events = [
        0, 10020, 11060,
        600, 10020, 11064,
        700, 10020, 11065,
    ]
    control = [
        amt_settings.anticipate_time_offset + 700,
        amt_settings.anticipate_duration_offset + 100,
        amt_settings.control_offset + 11070,
    ]
    upstream, _ = interleave_anticipated_controls(events, control, amt_settings)
    training, remaining = interleave_anticipated_controls(
        events, control, amt_settings
    )
    assert not remaining
    assert training == upstream
    assert training.index(control[0]) < training.index(700)


def test_chunking_masks_context_and_controls_and_supervises_every_target_once(amt_settings):
    groups = []
    for index in range(27):
        onset = index * 100
        if index % 4 == 0:
            groups.append((
                amt_settings.anticipate_time_offset + onset,
                amt_settings.anticipate_duration_offset + 100,
                amt_settings.control_offset + 11000 + 70,
            ))
        pitch = amt_settings.rest_token if index % 3 == 0 else 11000 + 60 + index % 12
        groups.append((onset, 10000 + 50, pitch))
    stream = [token for group in groups for token in group]
    examples = chunk_sequence(
        stream, mode_token=40000, sequence_length=25,
        settings=amt_settings, context_groups=4,
    )
    assert len(examples) > 1
    supervised_tokens = 0
    for ids, labels, attention in examples:
        assert len(ids) == len(labels) == len(attention) == 25
        assert ids[0] == 40000 and labels[0] == -100 and attention[0] == 1
        active_length = sum(attention)
        assert (active_length - 1) % 3 == 0
        assert all(mask == 0 and label == -100
                   for mask, label in zip(attention[active_length:], labels[active_length:]))
        for idx in range(1, active_length, 3):
            is_control = ids[idx + 2] >= amt_settings.control_offset
            if is_control:
                assert labels[idx + 2] == -100
            elif labels[idx + 2] != -100:
                assert labels[idx + 2] == ids[idx + 2]
        supervised_tokens += sum(label != -100 for label in labels)
    expected_target_groups = sum(
        group[2] < amt_settings.control_offset for group in groups
    )
    assert supervised_tokens == expected_target_groups * 3
    assert example_counts(examples, amt_settings)["all_masked_examples"] == 0


def test_later_chunk_retains_controls_inside_anticipation_context(amt_settings):
    groups = []
    for index in range(35):
        onset = index * 100
        if index in (0, 5, 8, 15, 23, 30):
            groups.append((
                amt_settings.anticipate_time_offset + onset,
                amt_settings.anticipate_duration_offset + 200,
                amt_settings.control_offset + 11100 + index,
            ))
        groups.append((onset, 10010, 11060 + index % 10))
    stream = [token for group in groups for token in group]
    examples = chunk_sequence(stream, 40000, 25, amt_settings, context_groups=3)
    assert len(examples) > 2
    second_ids, second_labels, _ = examples[2]
    relevant_control = amt_settings.control_offset + 11100 + 5
    assert relevant_control in second_ids
    assert all(
        label == -100
        for token, label in zip(second_ids, second_labels)
        if token >= amt_settings.control_offset
    )


@pytest.mark.parametrize("control_stride", [1, 4, 13])
def test_dense_sparse_chunks_preserve_conditioning_order_and_targets_once(
    amt_settings, control_stride
):
    events = []
    controls = []
    target_keys = set()
    for index in range(45):
        onset = index * 100
        if index % control_stride == 0:
            controls.extend((
                amt_settings.anticipate_time_offset + onset,
                amt_settings.anticipate_duration_offset + 80,
                amt_settings.control_offset + 12000 + index,
            ))
        target_note = 11000 + 60 + index
        events.extend((onset, 10020, target_note))
        target_keys.add((onset, target_note))

    stream, remaining = interleave_anticipated_controls(
        events, controls, amt_settings
    )
    assert not remaining
    source_groups = [
        tuple(stream[index:index + 3])
        for index in range(0, len(stream), 3)
    ]
    stream = [token for group in source_groups for token in group]
    chunks = chunk_sequence(
        stream, 40000, 70, amt_settings, context_groups=6
    )
    seen_targets = []
    source_time_by_note = {
        group[2]: group[0] - (
            amt_settings.anticipate_time_offset
            if group[2] >= amt_settings.control_offset
            else amt_settings.time_offset
        )
        for group in source_groups
    }
    source_index_by_note = {
        group[2]: index for index, group in enumerate(source_groups)
    }
    source_controls = [
        (index, source_time_by_note[group[2]], group[2])
        for index, group in enumerate(source_groups)
        if group[2] >= amt_settings.control_offset
    ]

    for ids, labels, attention in chunks:
        active_length = sum(attention)
        active_groups = [
            tuple(ids[position:position + 3])
            for position in range(1, active_length, 3)
        ]
        active_labels = [
            labels[position:position + 3]
            for position in range(1, active_length, 3)
        ]
        assert active_length <= 70
        assert (active_length - 1) % 3 == 0
        supervised_positions = [
            index for index, group_labels in enumerate(active_labels)
            if any(label != -100 for label in group_labels)
        ]
        assert supervised_positions
        first_target = supervised_positions[0]
        assert all(
            all(label == -100 for label in group_labels)
            for group_labels in active_labels[:first_target]
        )
        for group, group_labels in zip(active_groups, active_labels):
            is_control = group[2] >= amt_settings.control_offset
            if is_control or group_labels == [-100, -100, -100]:
                assert group_labels == [-100, -100, -100]
            else:
                assert group_labels == list(group)
                seen_targets.append((
                    source_time_by_note[group[2]], group[2]
                ))

        decoded = [
            group[0] - (
                amt_settings.anticipate_time_offset
                if group[2] >= amt_settings.control_offset
                else amt_settings.time_offset
            )
            for group in active_groups
        ]
        source_min = min(source_time_by_note[group[2]] for group in active_groups)
        for group, translated_time in zip(active_groups, decoded):
            assert translated_time == source_time_by_note[group[2]] - source_min

        for target_position in supervised_positions:
            target_group = active_groups[target_position]
            target_time = source_time_by_note[target_group[2]]
            target_source_index = source_index_by_note[target_group[2]]
            previous_targets = [
                source_index
                for source_index, group in enumerate(source_groups[:target_source_index])
                if group[2] < amt_settings.control_offset
            ]
            generation_current_time = (
                source_time_by_note[source_groups[previous_targets[-1]][2]]
                if previous_targets else 0
            )
            visible_control_notes = {
                group[2] for group in active_groups[:target_position]
                if group[2] >= amt_settings.control_offset
            }
            required_controls = {
                note
                for source_index, control_time, note in source_controls
                if control_time >= target_time - amt_settings.anticipation_delta
                and control_time <= (
                    generation_current_time + amt_settings.anticipation_delta
                )
                and source_index < target_source_index
            }
            assert required_controls <= visible_control_notes

    assert len(seen_targets) == len(target_keys)
    assert set(seen_targets) == target_keys


def test_chunk_overflow_is_explicit(amt_settings):
    groups = [
        (amt_settings.control_offset + i, 0, amt_settings.control_offset + 200 + i)
        for i in range(10)
    ]
    groups.append((0, 10000, 11060))
    stream = [token for group in groups for token in group]
    with pytest.raises(ContextOverflowError):
        chunk_sequence(stream, 40000, 10, amt_settings, context_groups=4)


def test_empty_target_stream_has_no_fake_supervision(amt_settings):
    assert chunk_sequence([], 40000, 1024, amt_settings) == []


def test_gradient_accumulation_weights_mean_losses_by_supervised_tokens():
    weights = token_weighted_loss_weights([2, 6])
    assert weights == [0.25, 0.75]
    assert sum(weights) == 1.0
    assert sum(loss * weight for loss, weight in zip((1.0, 3.0), weights)) == 2.5


@pytest.mark.parametrize("counts", [[], [0, 0], [1, -1]])
def test_gradient_accumulation_rejects_invalid_token_counts(counts):
    with pytest.raises(ValueError, match="supervised tokens"):
        token_weighted_loss_weights(counts)


def _install_fake_anticipation(monkeypatch, settings):
    anticipation = types.ModuleType("anticipation")
    anticipation.__path__ = []
    ops = types.ModuleType("anticipation.ops")
    sample = types.ModuleType("anticipation.sample")
    vocab = types.ModuleType("anticipation.vocab")
    config = types.ModuleType("anticipation.config")
    for name, value in {
        "TIME_OFFSET": settings.time_offset,
        "DUR_OFFSET": settings.duration_offset,
        "NOTE_OFFSET": 11000,
        "CONTROL_OFFSET": settings.control_offset,
        "ATIME_OFFSET": settings.anticipate_time_offset,
        "ADUR_OFFSET": settings.anticipate_duration_offset,
        "ANOTE_OFFSET": settings.anticipate_duration_offset + 1000,
        "ANTICIPATE": 40000,
        "AUTOREGRESS": 40001,
    }.items():
        setattr(vocab, name, value)
    config.DELTA = 5
    config.TIME_RESOLUTION = 100

    def groups(tokens):
        return [tuple(tokens[i:i + 3]) for i in range(0, len(tokens), 3)]

    def max_time(tokens, seconds=True):
        values = []
        for group in groups(tokens):
            offset = (
                settings.anticipate_time_offset
                if group[2] >= settings.control_offset else settings.time_offset
            )
            values.append(group[0] - offset)
        result = max(values, default=0)
        return result / 100 if seconds else result

    def clip(tokens, start, end, clip_duration=True, seconds=True):
        if seconds:
            start, end = int(start * 100), int(end * 100)
        output = []
        for time, duration, note in groups(tokens):
            offset = settings.anticipate_time_offset if note >= settings.control_offset else 0
            onset = time - offset
            if start <= onset <= end:
                output.extend((time, duration, note))
        return output

    def sort(tokens):
        return [t for group in sorted(groups(tokens), key=lambda g: g[0]) for t in group]

    def pad(tokens, end_time):
        return list(tokens)

    def anticipate(events, controls, delta=500):
        remaining = groups(controls)
        output = []
        event_time = 0
        for event in groups(events):
            while remaining and event_time >= remaining[0][0] - settings.anticipate_time_offset - delta:
                output.extend(remaining.pop(0))
            event_time = event[0] - settings.time_offset
            output.extend(event)
        return output, [token for group in remaining for token in group]

    def split(tokens):
        event_tokens, control_tokens = [], []
        for group in groups(tokens):
            target = control_tokens if group[2] >= settings.control_offset else event_tokens
            target.extend(group)
        return event_tokens, control_tokens

    ops.clip = clip
    ops.max_time = max_time
    ops.sort = sort
    ops.pad = pad
    ops.anticipate = anticipate
    ops.split = split
    ops.unpad = lambda tokens: list(tokens)
    seen = []

    def add_token(model, mode, tokens, top_p, current_time, debug=False):
        seen.append((mode, list(tokens), current_time))
        return [settings.time_offset + 101, settings.duration_offset, 11060]

    sample.add_token = add_token
    anticipation.ops = ops
    anticipation.sample = sample
    anticipation.vocab = vocab
    anticipation.config = config
    for name, module in (
        ("anticipation", anticipation), ("anticipation.ops", ops),
        ("anticipation.sample", sample), ("anticipation.vocab", vocab),
        ("anticipation.config", config),
    ):
        monkeypatch.setitem(sys.modules, name, module)
    return seen, settings


def test_generation_passes_time_zero_controls_to_actual_sampler(monkeypatch, amt_settings):
    seen, settings = _install_fake_anticipation(monkeypatch, amt_settings)
    module = importlib.import_module("model.generation.anticipation_compat")
    control = [
        settings.anticipate_time_offset,
        settings.anticipate_duration_offset + 100,
        settings.control_offset + settings.anticipate_duration_offset + 1060,
    ]
    module.generate_conditioned(
        model=object(), start_time=0, end_time=1,
        controls=control, top_p=0.9,
    )
    assert seen
    assert control[0] in seen[0][1]
    assert seen[0][0] == [40000]


def test_generation_budget_terminates_sampler_that_never_advances(monkeypatch, amt_settings):
    _seen, settings = _install_fake_anticipation(monkeypatch, amt_settings)
    sample = sys.modules["anticipation.sample"]
    calls = []

    def sample_same_time(*args, **kwargs):
        calls.append(True)
        return [settings.time_offset, settings.duration_offset + 10, 11060]

    sample.add_token = sample_same_time
    module = importlib.import_module("model.generation.anticipation_compat")
    with pytest.raises(
        RuntimeError,
        match=r"after 2 events at time 0 ticks.*endpoint 100 ticks",
    ):
        module.generate_conditioned(
            model=object(), start_time=0, end_time=1, max_events=2
        )
    assert len(calls) == 2


@pytest.mark.parametrize("budget", [0, -1, 1.5, True])
def test_generation_budget_requires_positive_integer(budget, monkeypatch, amt_settings):
    _install_fake_anticipation(monkeypatch, amt_settings)
    module = importlib.import_module("model.generation.anticipation_compat")
    with pytest.raises(ValueError, match="positive integer"):
        module.generate_conditioned(
            model=object(), start_time=0, end_time=1, max_events=budget
        )


def test_rest_is_not_removed_by_piano_sampling_mask(monkeypatch):
    from model.generation.sampling import constrained_sampling

    anticipation = types.ModuleType("anticipation")
    sample = types.ModuleType("anticipation.sample")
    vocab = types.ModuleType("anticipation.vocab")
    vocab.NOTE_OFFSET = 100
    vocab.MAX_NOTE = 160
    vocab.MAX_PITCH = 128
    vocab.REST = vocab.NOTE_OFFSET + vocab.MAX_NOTE
    vocab.TIME_OFFSET = 400
    vocab.MAX_TIME = 1000
    vocab.TIME_RESOLUTION = 10
    anticipation.sample = sample
    anticipation.vocab = vocab
    sample.safe_logits = lambda logits, idx: logits
    sample.future_logits = lambda logits, curtime: logits
    monkeypatch.setitem(sys.modules, "anticipation", anticipation)
    monkeypatch.setitem(sys.modules, "anticipation.sample", sample)
    monkeypatch.setitem(sys.modules, "anticipation.vocab", vocab)
    with constrained_sampling():
        logits = [0.0] * 400
        sample.safe_logits(logits, 2)
        assert logits[vocab.NOTE_OFFSET + 127] == 0.0
        assert logits[vocab.NOTE_OFFSET + 128] == float("-inf")
        assert logits[vocab.REST] == 0.0


def test_explicit_shorter_generation_interval_preserves_full_melody(monkeypatch):
    torch_stub = types.ModuleType("torch")
    monkeypatch.setitem(sys.modules, "torch", torch_stub)
    generation = importlib.import_module("model.generation.generate")
    anticipation = types.ModuleType("anticipation")
    anticipation.__path__ = []
    ops = types.ModuleType("anticipation.ops")
    vocab = types.ModuleType("anticipation.vocab")
    config = types.ModuleType("anticipation.config")
    vocab.CONTROL_OFFSET = 10000
    config.TIME_RESOLUTION = 100
    ops.clip = lambda tokens, start, end, seconds=True: [
        token for group in (
            tokens[i:i + 3] for i in range(0, len(tokens), 3)
        )
        if start * 100 <= group[0] <= end * 100
        for token in group
    ]
    def combine(events, controls):
        control_groups = [
            tuple(token - vocab.CONTROL_OFFSET for token in controls[i:i + 3])
            for i in range(0, len(controls), 3)
        ]
        event_groups = [
            tuple(events[i:i + 3]) for i in range(0, len(events), 3)
        ]
        return [
            token
            for group in sorted(event_groups + control_groups, key=lambda g: g[0])
            for token in group
        ]

    ops.combine = combine
    anticipation.ops = ops
    anticipation.vocab = vocab
    anticipation.config = config
    monkeypatch.setitem(sys.modules, "anticipation", anticipation)
    monkeypatch.setitem(sys.modules, "anticipation.ops", ops)
    monkeypatch.setitem(sys.modules, "anticipation.vocab", vocab)
    monkeypatch.setitem(sys.modules, "anticipation.config", config)
    full_melody = [
        0, 100, 60,
        900, 200, 64,
    ]
    controls = [token + vocab.CONTROL_OFFSET for token in full_melody]
    result = generation._combine_and_slice(
        generated_events=[100, 50, 67, 700, 50, 69],
        controls=controls,
        duration=5.0,
    )
    assert 900 in result
    assert 700 not in result
    ops.combine = lambda events, _controls: list(events)
    with pytest.raises(RuntimeError, match="merged stream contains"):
        generation._combine_and_slice(
            generated_events=[],
            controls=controls,
            duration=5.0,
        )


def test_saved_melody_round_trip_preserves_notes_within_midi_tick(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", types.ModuleType("torch"))
    generation = importlib.import_module("model.generation.generate")
    pretty_midi = pytest.importorskip("pretty_midi")
    melody = [(0.1234, 0.5678, 60), (2.0, 2.4, 72)]
    path = tmp_path / "source.mid"

    generation.save_melody_midi(melody, str(path))

    exported = pretty_midi.PrettyMIDI(str(path))
    notes = sorted(
        (note.start, note.end, note.pitch)
        for instrument in exported.instruments
        for note in instrument.notes
    )
    assert len(notes) == len(melody)
    tick_seconds = 60 / (120 * exported.resolution)
    for (start, end, pitch), (source_start, source_end, source_pitch) in zip(
        notes, melody
    ):
        assert pitch == source_pitch
        assert abs(start - source_start) <= tick_seconds
        assert abs(end - source_end) <= tick_seconds


def test_default_generation_endpoint_uses_last_melody_note(monkeypatch):
    torch_stub = types.ModuleType("torch")
    monkeypatch.setitem(sys.modules, "torch", torch_stub)
    generation = importlib.import_module("model.generation.generate")
    assert generation.melody_endpoint([(0.0, 0.6, 60), (3.0, 9.6, 64)]) == 9.6
    assert generation.melody_endpoint([]) == 0.0


def test_nll_aggregation_is_weighted_by_supervised_token_count(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", types.ModuleType("torch"))
    module = importlib.import_module("accompaniment.research.evaluation.nll_eval")
    result = module.mean_scores([
        {
            "total": 2.0, "valid_tokens": 1,
            "time": 2.0, "time_tokens": 1,
            "duration": 2.0, "duration_tokens": 1,
            "note": 2.0, "note_tokens": 1,
        },
        {
            "total": 10.0, "valid_tokens": 9,
            "time": 10.0, "time_tokens": 9,
            "duration": 10.0, "duration_tokens": 9,
            "note": 10.0, "note_tokens": 9,
        },
    ])
    assert result["total"] == pytest.approx(9.2)
    assert result["valid_tokens"] == 10


def test_cache_signature_changes_with_objective_or_settings(monkeypatch, amt_settings):
    import accompaniment.research.training.train_lora as training

    anticipation = types.ModuleType("anticipation")
    anticipation.__path__ = []
    config = types.ModuleType("anticipation.config")
    vocab = types.ModuleType("anticipation.vocab")
    for name in (
        "control_offset", "rest_token", "time_offset", "duration_offset",
        "anticipate_time_offset", "anticipate_duration_offset",
    ):
        setattr(vocab, {
            "control_offset": "CONTROL_OFFSET",
            "rest_token": "REST",
            "time_offset": "TIME_OFFSET",
            "duration_offset": "DUR_OFFSET",
            "anticipate_time_offset": "ATIME_OFFSET",
            "anticipate_duration_offset": "ADUR_OFFSET",
        }[name], getattr(amt_settings, name))
    config.TIME_RESOLUTION = 100
    config.DELTA = 5
    anticipation.config = config
    anticipation.vocab = vocab
    monkeypatch.setitem(sys.modules, "anticipation", anticipation)
    monkeypatch.setitem(sys.modules, "anticipation.config", config)
    monkeypatch.setitem(sys.modules, "anticipation.vocab", vocab)
    with tempfile.NamedTemporaryFile() as midi:
        windows = [{
            "midi_path": midi.name, "start_sec": 0.0,
            "end_sec": 15.0, "window_id": "w0",
        }]
        unconditional = training._cache_path(
            Path("cache"), "baroque", "val", 42, windows,
            amt_settings.control_offset, 1024, mode="unconditional",
        )
        conditioned = training._cache_path(
            Path("cache"), "baroque", "val", 42, windows,
            amt_settings.control_offset, 1024, mode="conditioned",
        )
        different_length = training._cache_path(
            Path("cache"), "baroque", "val", 42, windows,
            amt_settings.control_offset, 512, mode="unconditional",
        )
        different_context = training._cache_path(
            Path("cache"), "baroque", "val", 42, windows,
            amt_settings.control_offset, 1024, mode="unconditional",
            context_groups=80,
        )
    assert len({
        unconditional, conditioned, different_length, different_context,
    }) == 4


def test_cache_identity_tracks_source_contents(monkeypatch, tmp_path, amt_settings):
    import accompaniment.research.training.train_lora as training

    monkeypatch.setattr(training, "_sequence_settings", lambda _offset: amt_settings)
    source = tmp_path / "same.mid"
    source.write_bytes(b"first MIDI content")
    windows = [{
        "midi_path": str(source), "start_sec": 0.0,
        "end_sec": 15.0, "window_id": "w0",
    }]
    first = training._cache_path(
        tmp_path, "baroque", "train", 42, windows,
        amt_settings.control_offset, 1024,
    )
    source.write_bytes(b"edited MIDI content")
    second = training._cache_path(
        tmp_path, "baroque", "train", 42, windows,
        amt_settings.control_offset, 1024,
    )
    assert first != second


def test_build_cache_reports_and_rejects_broken_window(
    monkeypatch, tmp_path, amt_settings
):
    import accompaniment.research.training.train_lora as training

    monkeypatch.setattr(training, "_sequence_settings", lambda _offset: amt_settings)
    source = tmp_path / "source.mid"
    source.write_bytes(b"test MIDI")
    windows = [
        {
            "midi_path": str(source), "start_sec": 0.0,
            "end_sec": 2.0, "window_id": "ok-window",
        },
        {
            "midi_path": str(source), "start_sec": 2.0,
            "end_sec": 4.0, "window_id": "broken-window",
        },
    ]

    def tokenize(row, *_args, **_kwargs):
        if row["window_id"] == "broken-window":
            raise ValueError("synthetic malformed MIDI")
        return (
            [([1, 2, 3, 4], [-100, 2, 3, 4], [1, 1, 1, 1])],
            {
                "mode": "unconditional",
                "produced_examples": 1,
                "empty": False,
                "all_masked_examples": 0,
            },
        )

    monkeypatch.setattr(training, "_load_performance_notes", lambda _path: [])
    monkeypatch.setattr(training, "_tokenise_window_with_stats", tokenize)
    with pytest.raises(training.PreprocessingRejectedError, match="broken-window"):
        training.build_cache(
            windows,
            "baroque",
            "train",
            amt_settings.control_offset,
            4,
            tmp_path / "cache",
            42,
            mode="unconditional",
        )
    reports = list((tmp_path / "cache").glob("*.diagnostics.json"))
    assert len(reports) == 1
    import json
    report = json.loads(reports[0].read_text())
    assert report["invalid_windows"] == 1
    assert report["failures_by_style_objective_reason"] == {
        "baroque|unconditional|ValueError: synthetic malformed MIDI": 1
    }
    assert report["invalid_examples"][0]["window_id"] == "broken-window"
    assert report["invalid_window_policy"] == training.INVALID_WINDOW_POLICY
    assert not list((tmp_path / "cache").glob("*.pkl"))


def test_preprocessing_summary_counts_empty_masked_and_overflow_failures():
    from accompaniment.research.training.train_lora import summarize_preprocessing

    report = summarize_preprocessing(
        [],
        [
            {
                "style": "baroque", "objective": "conditioned",
                "category": "empty", "empty_windows": 1,
            },
            {
                "style": "baroque", "objective": "conditioned",
                "category": "all_masked", "all_masked_examples": 2,
            },
            {
                "style": "baroque",
                "objective": "conditioned",
                "category": "context_overflow",
            },
        ],
        source_windows=3,
        mode="conditioned",
    )
    assert report["empty_windows"] == 1
    assert report["all_masked_examples"] == 2
    assert report["context_overflows"] == 1
    assert report["invalid_windows"] == 3


def test_load_cached_enforces_preprocessing_policy(monkeypatch, tmp_path, amt_settings):
    import pickle
    import accompaniment.research.training.train_lora as training

    monkeypatch.setattr(training, "_sequence_settings", lambda _offset: amt_settings)
    source = tmp_path / "source.mid"
    source.write_bytes(b"test MIDI")
    windows = [{
        "midi_path": str(source), "start_sec": 0.0,
        "end_sec": 2.0, "window_id": "excluded-window",
    }]
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    cache_path = training._cache_path(
        cache_dir, "baroque", "train", 42, windows,
        amt_settings.control_offset, 4,
    )
    with cache_path.open("wb") as cache_file:
        pickle.dump({
            "schema": training.CACHE_SCHEMA,
            "settings": {
                "invalid_window_policy": training.INVALID_WINDOW_POLICY,
            },
            "diagnostics": {
                "invalid_windows": 1,
                "empty_windows": 0,
                "all_masked_examples": 0,
                "invalid_examples": [{
                    "window_id": "excluded-window",
                    "reason": "malformed MIDI",
                }],
            },
            "samples": [("would-be-silent-partial-cache",)],
        }, cache_file)

    with pytest.raises(training.PreprocessingRejectedError, match="rejected windows"):
        training.load_cached(
            cache_dir,
            "baroque",
            "train",
            42,
            windows,
            amt_settings.control_offset,
            4,
        )
    report_path = cache_path.with_suffix(".diagnostics.json")
    assert report_path.is_file()
    assert "excluded-window" in report_path.read_text()


def _write_explicit_cache(cache_dir, style, split, mode, seed=42, seq_len=7,
                          anticipatory_prob=0.0, context_groups=2,
                          variant=""):
    import pickle
    import accompaniment.research.training.train_lora as training

    cache_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{style}_{split}_{mode}{variant}_{training.CACHE_SCHEMA}"
    cache_path = cache_dir / f"{stem}.pkl"
    ids = [40000, 1, 2, 3, 4, 5, 1005]
    labels = [-100, 1, 2, 3, -100, -100, -100]
    attention = [1] * seq_len
    payload = {
        "schema": training.CACHE_SCHEMA,
        "settings": {
            "mode": mode,
            "anticipatory_prob": anticipatory_prob,
            "context_groups": context_groups,
            "sequence_length": seq_len,
            "seed": seed,
            "invalid_window_policy": training.INVALID_WINDOW_POLICY,
        },
        "diagnostics": {
            "cache_identity": cache_path.stem,
            "style": style,
            "objective": mode,
            "mode": mode,
            "source_windows": 1,
            "valid_windows": 1,
            "produced_examples": 1,
            "invalid_windows": 0,
            "empty_windows": 0,
            "all_masked_examples": 0,
            "invalid_window_policy": training.INVALID_WINDOW_POLICY,
        },
        "samples": [(ids, labels, attention)],
    }
    with cache_path.open("wb") as handle:
        pickle.dump(payload, handle)
    return cache_path


def test_explicit_cache_load_is_manifest_and_source_independent(
    monkeypatch, tmp_path
):
    import accompaniment.research.training.train_lora as training

    cache_path = _write_explicit_cache(
        tmp_path, "baroque", "train", "mixed", anticipatory_prob=0.5
    )
    monkeypatch.setattr(
        training, "_source_fingerprints",
        lambda _windows: (_ for _ in ()).throw(AssertionError("source read")),
    )
    samples = training.load_explicit_cache(
        cache_path, "baroque", "train", "mixed", 42, 7, 0.5, 2, 1000
    )
    assert len(samples) == 1
    assert samples[0][1] == [-100, 1, 2, 3, -100, -100, -100]


def test_training_entry_point_cache_only_does_not_require_data_config(
    monkeypatch, tmp_path
):
    import yaml
    import accompaniment.research.training.train_lora as training

    config_path = tmp_path / "saved-config.yaml"
    config_path.write_text(yaml.safe_dump({
        "training": {
            "drive_dir": str(tmp_path),
            "experiment_name": "neural_alignment_v1",
        },
    }))
    selection_path = tmp_path / "selection.json"
    selection_path.write_text("{}")
    selected = {"schema": training.CACHE_SELECTION_SCHEMA}
    calls = {}
    monkeypatch.setattr(training, "_load_cache_selection", lambda *_args: selected)
    monkeypatch.setattr(
        training,
        "train",
        lambda style, manifest, drive, cfg, **kwargs: calls.update({
            "style": style, "manifest": manifest, "drive": drive,
            "cfg": cfg, **kwargs,
        }),
    )
    monkeypatch.setattr(
        sys, "argv",
        [
            "train_lora.py", "--config", str(config_path), "--style", "baroque",
            "--cache-only", "--cache-selection", str(selection_path),
        ],
    )
    training.main()
    assert calls["manifest"] is None
    assert calls["cache_only"] is True
    assert calls["cache_selection"] is selected


def test_explicit_cache_rejects_bad_settings_or_supervision(tmp_path):
    import pickle
    import accompaniment.research.training.train_lora as training

    cache_path = _write_explicit_cache(
        tmp_path, "baroque", "train", "mixed", anticipatory_prob=0.5
    )
    with pytest.raises(ValueError, match="incompatible cache settings"):
        training.load_explicit_cache(
            cache_path, "baroque", "train", "mixed", 42, 8, 0.5, 2, 1000
        )

    with cache_path.open("rb") as handle:
        payload = pickle.load(handle)
    ids, labels, attention = payload["samples"][0]
    payload["samples"][0] = (
        ids, labels[:-1] + [1005], attention,
    )
    with cache_path.open("wb") as handle:
        pickle.dump(payload, handle)
    with pytest.raises(ValueError, match="control token"):
        training.load_explicit_cache(
            cache_path, "baroque", "train", "mixed", 42, 7, 0.5, 2, 1000
        )


def test_cache_discovery_requires_one_matching_cache_for_each_role(
    monkeypatch, tmp_path
):
    import accompaniment.research.training.train_lora as training

    anticipation = types.ModuleType("anticipation")
    anticipation.__path__ = []
    vocab = types.ModuleType("anticipation.vocab")
    vocab.CONTROL_OFFSET = 1000
    monkeypatch.setitem(sys.modules, "anticipation", anticipation)
    monkeypatch.setitem(sys.modules, "anticipation.vocab", vocab)
    cfg = {
        "training": {
            "random_seed": 42, "seq_len": 7, "context_groups": 2,
            "anticipatory_prob": 0.5,
            "invalid_window_policy": training.INVALID_WINDOW_POLICY,
            "experiment_name": "neural_alignment_v1",
        }
    }
    for style in ("baroque", "romantic"):
        _write_explicit_cache(
            tmp_path, style, "train", "mixed", anticipatory_prob=0.5
        )
        _write_explicit_cache(tmp_path, style, "val", "unconditional")
        _write_explicit_cache(tmp_path, style, "val", "conditioned")
    selection = training.discover_cache_selection(tmp_path, cfg)
    assert selection["schema"] == training.CACHE_SELECTION_SCHEMA
    assert set(selection["entries"]) == {"baroque", "romantic"}
    assert set(selection["entries"]["baroque"]) == {
        "train_mixed", "val_unconditional", "val_conditioned",
    }
    _, validation_samples, validation_diagnostics = (
        training.load_selected_cache_set(
            selection,
            tmp_path,
            "baroque",
            42,
            7,
            0.5,
            2,
            1000,
        )
    )
    assert set(validation_samples) == {"unconditional", "conditioned"}
    assert set(validation_diagnostics) == {"unconditional", "conditioned"}
    assert {
        mode: report["objective"]
        for mode, report in validation_diagnostics.items()
    } == {"unconditional": "unconditional", "conditioned": "conditioned"}
    _write_explicit_cache(
        tmp_path, "baroque", "train", "mixed", anticipatory_prob=0.5,
        variant="_duplicate",
    )
    with pytest.raises(ValueError, match="expected exactly one"):
        training.discover_cache_selection(tmp_path, cfg)


def test_cache_only_training_reports_both_validation_diagnostics_before_model_load(
    monkeypatch, tmp_path, capsys
):
    import accompaniment.research.training.train_lora as training

    torch = types.ModuleType("torch")
    torch.cuda = types.ModuleType("torch.cuda")
    torch.cuda.is_available = lambda: False
    torch.manual_seed = lambda _seed: None
    torch.nn = types.SimpleNamespace(Dropout=type("Dropout", (), {}))
    amp = types.ModuleType("torch.cuda.amp")
    amp.GradScaler = lambda **_kwargs: None
    amp.autocast = lambda **_kwargs: None
    peft = types.ModuleType("peft")
    peft.LoraConfig = object
    peft.get_peft_model = lambda *_args: None
    anticipation = types.ModuleType("anticipation")
    anticipation.__path__ = []
    vocab = types.ModuleType("anticipation.vocab")
    vocab.CONTROL_OFFSET = 1000
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "torch.cuda", torch.cuda)
    monkeypatch.setitem(sys.modules, "torch.cuda.amp", amp)
    monkeypatch.setitem(sys.modules, "peft", peft)
    monkeypatch.setitem(sys.modules, "anticipation", anticipation)
    monkeypatch.setitem(sys.modules, "anticipation.vocab", vocab)

    sample = ([1, 2, 3], [-100, 2, 3], [1, 1, 1])
    diagnostics = {
        mode: {
            "mode": mode,
            "objective": mode,
            "style": "baroque",
            "cache_identity": f"baroque_val_{mode}",
            "produced_examples": 1,
        }
        for mode in ("unconditional", "conditioned")
    }
    monkeypatch.setattr(
        training,
        "load_selected_cache_set",
        lambda *_args: (
            [sample],
            {"unconditional": [sample], "conditioned": [sample]},
            diagnostics,
        ),
    )

    class ModelLoadReached(Exception):
        pass

    model_load = []

    def fail_if_model_load_starts(*_args):
        model_load.append(True)
        raise ModelLoadReached

    monkeypatch.setattr(training, "load_base_model", fail_if_model_load_starts)
    cfg = {
        "training": {
            "random_seed": 42,
            "seq_len": 3,
            "context_groups": 1,
            "anticipatory_prob": 0.5,
            "invalid_window_policy": training.INVALID_WINDOW_POLICY,
            "experiment_name": "neural_alignment_v1",
            "max_steps": 1,
            "micro_batch": 1,
            "grad_accum": 1,
            "save_every": 1,
        },
        "model": {"name": "mock-model"},
    }
    selection = {
        "schema": training.CACHE_SELECTION_SCHEMA,
        "cache_dir": str((tmp_path / "experiments/neural_alignment_v1/token_cache").resolve()),
    }
    with pytest.raises(ModelLoadReached):
        training.train(
            "baroque",
            None,
            str(tmp_path),
            cfg,
            cache_selection=selection,
            cache_only=True,
        )
    output = capsys.readouterr().out
    assert "Validation unconditional:" in output
    assert "Validation conditioned:" in output
    assert '"cache_identity": "baroque_val_unconditional"' in output
    assert '"cache_identity": "baroque_val_conditioned"' in output
    assert model_load == [True]

    model_load.clear()
    monkeypatch.setattr(
        training,
        "load_selected_cache_set",
        lambda *_args: (
            [sample],
            {"unconditional": [sample], "conditioned": [sample]},
            {"unconditional": diagnostics["unconditional"]},
        ),
    )
    with pytest.raises(ValueError, match="diagnostics must contain exactly"):
        training.train(
            "baroque",
            None,
            str(tmp_path),
            cfg,
            cache_selection=selection,
            cache_only=True,
        )
    assert model_load == []


def test_validation_cache_mapping_rejects_missing_diagnostics_before_model(
):
    import accompaniment.research.training.train_lora as training

    sample = ([1], [-100], [1])
    samples = {"unconditional": [sample], "conditioned": [sample]}
    diagnostics = {
        "unconditional": {
            "mode": "unconditional",
            "objective": "unconditional",
            "style": "baroque",
        }
    }
    with pytest.raises(ValueError, match="diagnostics must contain exactly"):
        training._validate_validation_cache_mappings(
            samples, diagnostics, "baroque"
        )


class _RetryTestOptimizer:
    def __init__(self):
        self.updates = 0
        self.clears = 0

    def zero_grad(self):
        self.clears += 1


class _RetryTestScaler:
    def __init__(self, scales):
        self.scales = list(scales)
        self.current_scale = self.scales[0]
        self.skip_update = False
        self.update_skips = []

    def get_scale(self):
        return self.current_scale

    def step(self, optimizer):
        if not self.skip_update:
            optimizer.updates += 1

    def update(self):
        self.update_skips.append(self.skip_update)
        if self.skip_update:
            self.scales.pop(0)
            self.current_scale = self.scales[0]
        self.skip_update = False


class _RetryTestScheduler:
    def __init__(self):
        self.steps = 0

    def step(self):
        self.steps += 1


def _retry_test_outcome(scaler, *, loss=1.0, nonfinite=(), skip=False):
    scaler.skip_update = bool(nonfinite) or skip
    return {
        "loss": loss,
        "nonfinite_gradients": list(nonfinite),
        "amp_enabled": True,
    }


def test_optimizer_overflow_backs_off_and_retries_same_accumulated_batch(
    capsys,
):
    import accompaniment.research.training.train_lora as training

    optimizer = _RetryTestOptimizer()
    scheduler = _RetryTestScheduler()
    scaler = _RetryTestScaler([8.0, 4.0, 4.0])
    attempts = []

    def attempt(retry, scale):
        attempts.append(("selected-batch", retry, scale))
        if retry == 0:
            return _retry_test_outcome(
                scaler, nonfinite=("lora_A.weight",)
            )
        return _retry_test_outcome(scaler)

    loss, retries = training._run_optimizer_update_with_retries(
        attempt, scaler, optimizer, scheduler, step=1
    )
    assert loss == 1.0
    assert retries == 1
    assert [entry[0] for entry in attempts] == [
        "selected-batch", "selected-batch",
    ]
    assert [entry[1] for entry in attempts] == [0, 1]
    assert optimizer.updates == 1
    assert scheduler.steps == 1
    assert scaler.update_skips == [True, False]
    assert "lora_A.weight" in capsys.readouterr().out


def test_amp_retry_exhaustion_never_advances_optimizer_or_scheduler():
    import accompaniment.research.training.train_lora as training

    optimizer = _RetryTestOptimizer()
    scheduler = _RetryTestScheduler()
    scaler = _RetryTestScaler([16.0, 8.0, 4.0, 2.0, 1.0])
    attempts = []

    def attempt(retry, _scale):
        attempts.append(retry)
        return _retry_test_outcome(
            scaler, nonfinite=("lora_B.weight",)
        )

    with pytest.raises(RuntimeError, match="AMP retries exhausted"):
        training._run_optimizer_update_with_retries(
            attempt, scaler, optimizer, scheduler, step=3, max_retries=2
        )
    assert attempts == [0, 1, 2]
    assert optimizer.updates == 0
    assert scheduler.steps == 0


def test_grad_scaler_skip_does_not_count_step_or_advance_scheduler():
    import accompaniment.research.training.train_lora as training

    optimizer = _RetryTestOptimizer()
    scheduler = _RetryTestScheduler()
    scaler = _RetryTestScaler([8.0, 4.0, 4.0])
    attempts = []

    def attempt(retry, _scale):
        attempts.append(retry)
        return _retry_test_outcome(scaler, skip=(retry == 0))

    _, retries = training._run_optimizer_update_with_retries(
        attempt, scaler, optimizer, scheduler, step=1
    )
    assert retries == 1
    assert attempts == [0, 1]
    assert optimizer.updates == 1
    assert scheduler.steps == 1


def test_nonfinite_forward_loss_fails_before_backward():
    import accompaniment.research.training.train_lora as training

    for loss in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(RuntimeError, match="non-finite forward loss"):
            training._require_finite_loss(loss, scale=128.0, step=1)


class _GradientTestTensor:
    def __init__(self, values):
        self.values = list(values)
        self.dtype = "float32"
        self.mul_calls = []

    def all(self):
        return _GradientTestScalar(all(math.isfinite(value) for value in self.values))

    def item(self):
        return self.values[0]

    def detach(self):
        return self

    def to(self, dtype):
        assert dtype == "float64"
        return self

    def mul_(self, coefficient):
        self.mul_calls.append(coefficient)
        self.values = [value * coefficient for value in self.values]


class _GradientTestScalar:
    def __init__(self, value):
        self.value = value

    def item(self):
        return self.value


class _GradientTestLinalg:
    def __init__(self, norm_override=None):
        self.norm_override = norm_override

    def vector_norm(self, tensor, ord):
        assert ord == 2
        value = (
            self.norm_override if self.norm_override is not None
            else math.hypot(*tensor.values)
        )
        return _GradientTestScalar(value)


class _GradientTestTorch:
    float64 = "float64"

    def __init__(self, norm_override=None):
        self.linalg = _GradientTestLinalg(norm_override)

    def isfinite(self, tensor):
        return tensor


class _GradientTestParameter:
    requires_grad = True

    def __init__(self, values):
        self.grad = _GradientTestTensor(values)


def test_gradient_element_overflow_reports_parameter_without_clipping():
    import accompaniment.research.training.train_lora as training

    parameter = _GradientTestParameter([float("inf"), 1.0])
    norm, bad_names = training._inspect_and_clip_gradients(
        [("lora_A.weight", parameter)],
        _GradientTestTorch(),
        scale=64.0,
        step=1,
    )
    assert norm is None
    assert bad_names == ["lora_A.weight"]
    assert parameter.grad.mul_calls == []


def test_finite_gradient_elements_with_nonfinite_norm_reduction_fail_distinctly():
    import accompaniment.research.training.train_lora as training

    parameter = _GradientTestParameter([1.0, 2.0])
    with pytest.raises(
        RuntimeError,
        match="non-finite gradient norm reduction despite finite gradient elements",
    ):
        training._inspect_and_clip_gradients(
            [("lora_B.weight", parameter)],
            _GradientTestTorch(norm_override=float("inf")),
            scale=32.0,
            step=2,
        )
    assert parameter.grad.mul_calls == []


def test_smoke_lr_lambda_offsets_only_the_smoke_test():
    import accompaniment.research.training.train_lora as training

    def warmup(index):
        return index / 10

    smoke = training._smoke_test_lr_lambda(warmup, True)
    full = training._smoke_test_lr_lambda(warmup, False)
    assert smoke(0) == pytest.approx(0.1)
    assert full(0) == 0.0
    assert smoke(4) == full(5)


def test_smoke_lr_and_parameter_change_with_cpu_torch_tensors():
    torch = pytest.importorskip("torch")
    import accompaniment.research.training.train_lora as training

    def warmup(index):
        return index / 10

    smoke_optimizer = torch.optim.SGD(
        [torch.nn.Parameter(torch.tensor([2.0]))], lr=0.1
    )
    smoke_scheduler = torch.optim.lr_scheduler.LambdaLR(
        smoke_optimizer, training._smoke_test_lr_lambda(warmup, True)
    )
    assert smoke_optimizer.param_groups[0]["lr"] == pytest.approx(0.01)

    full_optimizer = torch.optim.SGD(
        [torch.nn.Parameter(torch.tensor([2.0]))], lr=0.1
    )
    torch.optim.lr_scheduler.LambdaLR(
        full_optimizer, training._smoke_test_lr_lambda(warmup, False)
    )
    assert full_optimizer.param_groups[0]["lr"] == 0.0

    parameter = torch.nn.Parameter(torch.tensor([2.0]))
    optimizer = torch.optim.SGD([parameter], lr=0.01)
    before = [parameter.detach().clone()]
    optimizer.zero_grad()
    parameter.square().sum().backward()
    optimizer.step()
    assert training._training_parameters_changed(
        before, [parameter], torch
    )


def test_optimizer_skip_and_causal_attention_count_are_explicit():
    import accompaniment.research.training.train_lora as training

    assert training._causal_supervised_token_count(
        [-100, 1, 2, 3], [1, 1, 0, 1]
    ) == 2


def test_nll_preparation_uses_configured_context_and_stable_chunk_ids(
    monkeypatch, tmp_path
):
    monkeypatch.setitem(sys.modules, "torch", types.ModuleType("torch"))
    module = importlib.import_module("accompaniment.research.evaluation.nll_eval")
    training = importlib.import_module("accompaniment.research.training.train_lora")
    midi = tmp_path / "midi.mid"
    midi.write_bytes(b"not parsed by this unit test")
    called = {}

    def tokenize(_row, *_args, **kwargs):
        called["context_groups"] = kwargs["context_groups"]
        return [
            ([1, 2, 3, 4], [-100, 2, 3, 4], [1, 1, 1, 1]),
            ([1, 5, 6, 7], [-100, 5, 6, 7], [1, 1, 1, 1]),
        ]

    monkeypatch.setattr(training, "_load_performance_notes", lambda _path: [])
    monkeypatch.setattr(training, "_tokenise_window", tokenize)
    prepared = module.prepare_examples(
        [{
            "midi_path": str(midi), "start_sec": 0.0,
            "end_sec": 1.0, "window_id": "window-17",
        }],
        control_offset=100,
        seq_len=4,
        mode="conditioned",
        context_groups=7,
    )
    assert called["context_groups"] == 7
    assert all(
        row["example_id"].startswith("window-17::")
        for row in prepared
    )
    assert [row["example_id"].rsplit("::", 1)[-1] for row in prepared] == [
        "chunk-00000",
        "chunk-00001",
    ]
    assert [row["chunk_id"] for row in prepared] == [0, 1]
    repeated = module.prepare_examples(
        [{
            "midi_path": str(midi), "start_sec": 0.0,
            "end_sec": 1.0, "window_id": "window-17",
        }],
        control_offset=100,
        seq_len=4,
        mode="conditioned",
        context_groups=7,
    )
    assert [row["example_id"] for row in repeated] == [
        row["example_id"] for row in prepared
    ]


def test_nll_model_failure_rejects_incomplete_paired_comparison(monkeypatch):
    torch_stub = types.ModuleType("torch")
    torch_stub.tensor = lambda value, **_kwargs: value
    monkeypatch.setitem(sys.modules, "torch", torch_stub)
    module = importlib.import_module("accompaniment.research.evaluation.nll_eval")

    def fail_model(*_args, **_kwargs):
        raise RuntimeError("model forward failed")

    monkeypatch.setattr(module, "_nll_decomposed", fail_model)
    example = {
        "example_id": "window-2::chunk-00001",
        "window_id": "window-2",
        "chunk_id": 1,
        "ids": [1, 2, 3, 4],
        "labels": [-100, 2, 3, 4],
        "attention": [1, 1, 1, 1],
        "valid_tokens": 3,
    }
    with pytest.raises(
        module.IncompleteComparisonError,
        match=r"model-A failed on window-2::chunk-00001; comparison incomplete",
    ):
        module.score_prepared_examples(object(), [example], "cpu", "model-A")


def test_nll_pairing_rejects_different_example_ids():
    module = importlib.import_module("accompaniment.research.evaluation.nll_eval")
    with pytest.raises(module.IncompleteComparisonError, match="identical ordered IDs"):
        module.require_matching_examples(
            [{"example_id": "w1::chunk-0"}],
            [{"example_id": "w2::chunk-0"}],
            "adapter",
        )


def test_renderer_uses_selected_soundfont_and_preserves_safe_level(tmp_path):
    import numpy as np
    from scipy.io import wavfile
    from model.amt_utils import render_wav

    soundfont = tmp_path / "chosen.sf2"
    soundfont.write_bytes(b"soundfont fixture")
    calls = {}

    class FakeMidi:
        def fluidsynth(self, fs, sf2_path):
            calls.update(sample_rate=fs, soundfont=sf2_path)
            return np.array([0.0, 0.25, -0.25], dtype=np.float32)

    output = tmp_path / "selected.wav"
    result = render_wav(
        FakeMidi(),
        str(output),
        sr=22050,
        soundfont_path=str(soundfont),
        backend="fluidsynth",
    )
    assert result.success
    assert result.backend == "fluidsynth"
    assert result.soundfont == str(soundfont.resolve())
    assert calls == {"sample_rate": 22050, "soundfont": str(soundfont)}
    rate, pcm = wavfile.read(output)
    assert rate == 22050
    assert pcm.dtype == np.int16
    assert np.max(np.abs(pcm)) == pytest.approx(round(0.25 * 32767), abs=1)


def test_renderer_failure_is_visible_and_never_falls_back_to_numpy(tmp_path):
    from model.amt_utils import render_wav

    class BrokenMidi:
        def fluidsynth(self, **_kwargs):
            raise RuntimeError("fluidsynth unavailable")

    output = tmp_path / "must-not-exist.wav"
    result = render_wav(BrokenMidi(), str(output), backend="fluidsynth")
    assert not result.success
    assert result.backend == "fluidsynth"
    assert "fluidsynth unavailable" in result.error
    assert not output.exists()


@pytest.mark.parametrize(
    "audio, message",
    [
        ([], "empty audio"),
        ([0.0, 0.0], "silent audio"),
        ([float("nan")], "non-finite audio"),
    ],
)
def test_renderer_rejects_invalid_audio(tmp_path, audio, message):
    from model.amt_utils import render_wav

    class FakeMidi:
        def fluidsynth(self, **_kwargs):
            return audio

    result = render_wav(FakeMidi(), str(tmp_path / "invalid.wav"))
    assert not result.success
    assert message in result.error


def test_explicit_numpy_renderer_is_labeled_and_non_silent(tmp_path):
    import pretty_midi
    import numpy as np
    from scipy.io import wavfile
    from model.amt_utils import render_wav

    pm = pretty_midi.PrettyMIDI()
    instrument = pretty_midi.Instrument(program=0)
    instrument.notes.append(
        pretty_midi.Note(velocity=70, pitch=60, start=0, end=0.1)
    )
    pm.instruments.append(instrument)
    path = tmp_path / "fallback.wav"
    result = render_wav(pm, str(path), sr=8000, backend="numpy")
    rate, audio = wavfile.read(path)
    assert result.success and result.backend == "numpy"
    assert result.soundfont == "not-used"
    assert rate == 8000 and np.any(audio)


def test_melody_balance_is_one_to_one_and_preserves_raw_midi():
    import pretty_midi
    from model.amt_utils import balance_melody_accompaniment

    pm = pretty_midi.PrettyMIDI()
    instrument = pretty_midi.Instrument(program=0)
    instrument.notes.extend([
        pretty_midi.Note(velocity=40, pitch=60, start=0, end=0.5),
        pretty_midi.Note(velocity=50, pitch=60, start=0.001, end=0.501),
        pretty_midi.Note(velocity=100, pitch=48, start=0, end=0.5),
    ])
    pm.instruments.append(instrument)
    source_before = [
        (n.start, n.end, n.pitch, n.velocity)
        for n in instrument.notes
    ]

    balanced, info = balance_melody_accompaniment(
        pm,
        [(0, 0.5, 60), (0, 0.5, 60)],
        melody_velocity=80,
        accompaniment_gain=0.5,
    )

    assert info["melody_notes_expected"] == info["melody_notes_matched"] == 2
    assert info["transformed_fields"] == ["velocity"]
    assert [n.velocity for n in balanced.instruments[0].notes] == [80, 80, 50]
    assert [
        (n.start, n.end, n.pitch, n.velocity)
        for n in instrument.notes
    ] == source_before
    assert [
        (n.start, n.end, n.pitch)
        for n in balanced.instruments[0].notes
    ] == [(n.start, n.end, n.pitch) for n in instrument.notes]


def test_generation_log_distinguishes_partial_audio_failure(tmp_path):
    import csv
    from model.generation.generate import GenerationLog

    log_path = tmp_path / "generation_log.csv"
    log = GenerationLog(str(log_path))
    log.record(
        file="layer_c_melody_baroque",
        layer="layer_c_lora",
        melody_id="melody",
        style="baroque",
        status="partial",
        audio_status="failed",
        failure_stage="rendering",
        render_backend="fluidsynth",
        soundfont="library-default:TimGM6mb.sf2",
        error="RuntimeError: missing FluidSynth",
    )
    log.save()
    with log_path.open(newline="") as source:
        row = next(csv.DictReader(source))
    assert row["status"] == "partial"
    assert row["audio_status"] == "failed"
    assert row["failure_stage"] == "rendering"
    assert "FluidSynth" in row["error"]
    assert log.n_failed == 0
    assert log.n_audio_failed == 1


def test_new_training_refuses_to_overwrite_and_legacy_adapter_is_resolvable():
    from model.generation.adapter_paths import resolve_adapter_path
    from accompaniment.research.training.experiment import new_experiment_root, prepare_new_adapter_dir

    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        experiment = new_experiment_root(
            {"experiment_name": "new_run"}, str(root / "drive")
        )
        adapter = prepare_new_adapter_dir(experiment, "baroque")
        assert adapter.is_dir()
        marker = adapter / "resume_step.txt"
        marker.write_text("30")
        with pytest.raises(FileExistsError, match="Incomplete optimizer state"):
            prepare_new_adapter_dir(experiment, "baroque")
        assert marker.read_text() == "30"

        legacy = root / "drive" / "adapter_romantic" / "final"
        legacy.mkdir(parents=True)
        assert resolve_adapter_path(
            root / "drive", experiment, "romantic"
        ) == legacy
        revised = experiment / "adapter_romantic" / "final"
        revised.mkdir(parents=True)
        assert resolve_adapter_path(
            root / "drive", experiment, "romantic"
        ) == revised
