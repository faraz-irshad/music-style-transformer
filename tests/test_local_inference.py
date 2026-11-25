"""Lightweight tests for local single-melody inference validation."""
import json
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

from model.generation import local_inference


class LocalInferenceTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.tmp_path = Path(self.temp_dir.name)

    def test_json_melody_loads_note_triples_as_tuples(self):
        melody_path = self.tmp_path / "melody.json"
        melody_path.write_text(
            json.dumps([[1, 1.5, 64], [0, 0.5, 60]]),
            encoding="utf-8",
        )

        notes = local_inference.load_json_melody(melody_path)

        self.assertEqual(notes, [(0.0, 0.5, 60), (1.0, 1.5, 64)])
        self.assertTrue(all(isinstance(note, tuple) for note in notes))

    def test_json_melody_rejects_invalid_note_triples(self):
        invalid_notes = (
            [0, 0, 60],
            [-1, 1, 60],
            [0, float("inf"), 60],
            [0, 1, 128],
            [0, 1, 60.0],
            [0, 1],
        )
        for note in invalid_notes:
            with self.subTest(note=note):
                melody_path = self.tmp_path / "melody.json"
                melody_path.write_text(json.dumps([note]), encoding="utf-8")
                with self.assertRaises(ValueError):
                    local_inference.load_json_melody(melody_path)

    def test_adapter_validation_requires_matching_local_lora(self):
        adapter = self.tmp_path / "adapter"
        adapter.mkdir()
        (adapter / "adapter_config.json").write_text(
            json.dumps({
                "peft_type": "LORA",
                "base_model_name_or_path": "base/model",
            }),
            encoding="utf-8",
        )
        (adapter / "adapter_model.safetensors").write_bytes(b"weights")

        self.assertEqual(
            local_inference.validate_adapter(adapter, "base/model"),
            adapter.resolve(),
        )
        with self.assertRaisesRegex(ValueError, "base model does not match"):
            local_inference.validate_adapter(adapter, "other/model")

    def test_generation_preflight_fails_before_loading_base_model(self):
        melody = self.tmp_path / "melody.json"
        melody.write_text(json.dumps([[0, 0.2, 60]]), encoding="utf-8")
        config = self.tmp_path / "config.yaml"
        config.write_text("model:\n  name: base/model\n", encoding="utf-8")
        adapter = self.tmp_path / "adapter"
        adapter.mkdir()
        (adapter / "adapter_config.json").write_text(
            json.dumps({
                "peft_type": "LORA",
                "base_model_name_or_path": "base/model",
            }),
            encoding="utf-8",
        )
        (adapter / "adapter_model.safetensors").write_bytes(b"weights")
        output = self.tmp_path / "exists.mid"
        output.write_bytes(b"existing")

        with mock.patch.object(local_inference, "load_clean_base") as load_base:
            with self.assertRaisesRegex(FileExistsError, "refusing to overwrite"):
                local_inference.generate_local(melody, adapter, output, config)

        self.assertEqual(output.read_bytes(), b"existing")
        load_base.assert_not_called()

    def test_invalid_adapter_fails_before_loading_base_model(self):
        melody = self.tmp_path / "melody.json"
        melody.write_text(json.dumps([[0, 0.2, 60]]), encoding="utf-8")
        config = self.tmp_path / "config.yaml"
        config.write_text("model:\n  name: base/model\n", encoding="utf-8")
        adapter = self.tmp_path / "adapter"
        adapter.mkdir()
        (adapter / "adapter_config.json").write_text(
            json.dumps({
                "peft_type": "LORA",
                "base_model_name_or_path": "different/model",
            }),
            encoding="utf-8",
        )
        (adapter / "adapter_model.safetensors").write_bytes(b"weights")
        output = self.tmp_path / "new.mid"

        with mock.patch.object(local_inference, "load_clean_base") as load_base:
            with self.assertRaisesRegex(ValueError, "base model does not match"):
                local_inference.generate_local(melody, adapter, output, config)

        self.assertFalse(output.exists())
        load_base.assert_not_called()

    def test_existing_symlink_output_is_refused(self):
        destination = self.tmp_path / "linked.mid"
        destination.symlink_to(self.tmp_path / "not-created.mid")

        with self.assertRaises(FileExistsError):
            local_inference.validate_output_path(destination)

    def test_local_generation_uses_cpu_float32_and_does_not_render(self):
        import torch
        import peft

        melody_path = self.tmp_path / "melody.json"
        melody_path.write_text(json.dumps([[0, 0.2, 60]]), encoding="utf-8")
        config_path = self.tmp_path / "config.yaml"
        config_path.write_text("model:\n  name: base/model\n", encoding="utf-8")
        adapter_path = self.tmp_path / "adapter"
        adapter_path.mkdir()
        (adapter_path / "adapter_config.json").write_text(
            json.dumps({
                "peft_type": "LORA",
                "base_model_name_or_path": "base/model",
            }),
            encoding="utf-8",
        )
        (adapter_path / "adapter_model.safetensors").write_bytes(b"weights")
        output_path = self.tmp_path / "new.mid"

        class FakeModel:
            def eval(self):
                return self

        class FakePeftModel:
            @staticmethod
            def from_pretrained(base, adapter):
                if adapter != str(adapter_path.resolve()):
                    raise AssertionError("selected adapter path changed")
                return FakeModel()

        with (
            mock.patch.object(peft, "PeftModel", FakePeftModel),
            mock.patch.object(
                local_inference, "load_clean_base", return_value=object()
            ) as load_base,
            mock.patch.object(
                local_inference, "generate_layer_c", return_value=[1, 2, 3]
            ),
            mock.patch.object(local_inference, "events_to_pm", return_value="midi"),
            mock.patch.object(
                local_inference,
                "save_midi",
                side_effect=lambda _pm, path: Path(path).write_bytes(b"midi"),
            ) as midi_writer,
            mock.patch.object(local_inference, "do_render_wav", create=True) as render,
        ):
            result = local_inference.generate_local(
                melody_path, adapter_path, output_path, config_path
            )

        self.assertEqual(result, output_path.resolve())
        load_base.assert_called_once_with(
            "base/model",
            device="cpu",
            torch_dtype=torch.float32,
        )
        self.assertEqual(output_path.read_bytes(), b"midi")
        midi_writer.assert_called_once()
        render.assert_not_called()

    def test_existing_sampler_preserves_melody_controls(self):
        import torch
        from anticipation import config, vocab
        from model.amt_utils import melody_notes_to_controls
        from model.generation.generate import generate_layer_c

        melody = [(0.0, 0.2, 60)]
        controls = melody_notes_to_controls(melody, vocab.CONTROL_OFFSET)
        endpoint_tick = int(config.TIME_RESOLUTION * 0.2)
        vocab_size = max(
            vocab.SPECIAL_OFFSET,
            vocab.ANOTE_OFFSET + vocab.MAX_NOTE,
            vocab.AUTOREGRESS,
            vocab.ANTICIPATE,
        ) + 1

        class FixedLogitsModel:
            device = "cpu"

            def __call__(self, input_ids):
                logits = torch.full(
                    (input_ids.shape[0], input_ids.shape[1], vocab_size),
                    -100.0,
                )
                step = input_ids.shape[1] - 1
                if step % 3 == 0:
                    token = vocab.TIME_OFFSET + endpoint_tick
                elif step % 3 == 1:
                    token = vocab.DUR_OFFSET + 20
                else:
                    token = vocab.NOTE_OFFSET + 60
                logits[:, -1, token] = 100.0
                return SimpleNamespace(logits=logits)

        events = generate_layer_c(
            FixedLogitsModel(),
            melody,
            vocab.CONTROL_OFFSET,
            0.2,
            1.0,
            42,
            max_events=3,
        )

        groups = [events[index:index + 3] for index in range(0, len(events), 3)]
        for index in range(0, len(controls), 3):
            expected = [
                token - vocab.CONTROL_OFFSET for token in controls[index:index + 3]
            ]
            self.assertIn(expected, groups)
