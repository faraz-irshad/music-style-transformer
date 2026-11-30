"""Focused tests for local upload validation and serialized generation jobs."""
import io
import json
from pathlib import Path
import tempfile
import threading
import unittest
import time
import urllib.error
import urllib.request
from unittest import mock

import pretty_midi

from controller.local_inference_server import (
    GenerationJobs,
    LocalInferenceHTTPServer,
    UploadValidationError,
    _subtract_melody,
    validate_midi_upload,
)


def midi_bytes(notes: list[tuple[float, float, int]]) -> bytes:
    midi = pretty_midi.PrettyMIDI()
    instrument = pretty_midi.Instrument(program=0)
    for start, end, pitch in notes:
        instrument.notes.append(
            pretty_midi.Note(velocity=80, pitch=pitch, start=start, end=end)
        )
    midi.instruments.append(instrument)
    buffer = io.BytesIO()
    midi.write(buffer)
    return buffer.getvalue()


class LocalInferenceServerTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.root = Path(self.temp_dir.name)

    def test_validates_midi_and_returns_note_details(self):
        content = midi_bytes([(0, 0.25, 60), (0.25, 0.5, 62)])

        name, notes, duration = validate_midi_upload(content, "../../melody.mid")

        self.assertEqual(name, "melody.mid")
        self.assertEqual(notes, [(0.0, 0.25, 60), (0.25, 0.5, 62)])
        self.assertAlmostEqual(duration, 0.5)

    def test_rejects_non_midi_and_wrong_extension(self):
        with self.assertRaises(UploadValidationError):
            validate_midi_upload(b"not midi", "song.mid")
        with self.assertRaises(UploadValidationError):
            validate_midi_upload(midi_bytes([(0, 0.5, 60)]), "song.wav")

    def test_subtraction_is_one_to_one_and_uses_onset_and_duration_tolerances(self):
        melody = [(0.0, 0.25, 60), (0.25, 0.5, 62)]
        output = [
            (0.01, 0.26, 60),
            (0.25, 0.5, 62),
            (0.7, 0.9, 48),
        ]

        self.assertEqual(_subtract_melody(melody, output), (2, 1))
        self.assertEqual(_subtract_melody([(0, 0.25, 60)], [(0, 0.4, 60)]), (0, 1))

    def _make_manager(self, generator, renderer):
        model_name = "base/model"
        config = self.root / "config.yaml"
        config.write_text(
            "model:\n  name: base/model\nrendering:\n  backend: numpy\n",
            encoding="utf-8",
        )
        adapters = {}
        for style in ("baroque", "romantic"):
            adapter = self.root / style
            adapter.mkdir()
            (adapter / "adapter_config.json").write_text(
                json.dumps({
                    "peft_type": "LORA",
                    "base_model_name_or_path": model_name,
                }),
                encoding="utf-8",
            )
            (adapter / "adapter_model.safetensors").write_bytes(b"weights")
            adapters[style] = adapter
        manager = GenerationJobs(
            config_path=config,
            adapter_paths=adapters,
            output_root=self.root / "outputs",
            generator=generator,
            renderer=renderer,
        )
        self.addCleanup(manager.close)
        return manager

    def test_job_runs_in_background_and_midi_survives_render_failure(self):
        def fake_generate(input_path, adapter, output_path, config_path):
            Path(output_path).write_bytes(
                midi_bytes([(0, 0.25, 60), (0.25, 0.5, 48)])
            )

        def failed_renderer(*args, **kwargs):
            return mock.Mock(success=False, error="No audio backend.")

        manager = self._make_manager(fake_generate, failed_renderer)
        created = manager.submit(
            "baroque",
            "uploaded.mid",
            midi_bytes([(0, 0.25, 60)]),
        )
        self.assertIn(created["status"], ("queued", "generating"))

        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            result = manager.get(created["id"])
            if result["status"] in ("completed", "failed"):
                break
            time.sleep(0.02)

        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["audio_status"], "failed")
        self.assertEqual(result["total_output_notes"], 2)
        self.assertEqual(result["melody_notes_matched"], 1)
        self.assertEqual(result["accompaniment_notes"], 1)
        self.assertTrue(Path(manager.output_root / created["id"] / "baroque.mid").is_file())
        self.assertIn("MIDI ready", result["message"])

    def test_generation_exception_is_reported_as_failed_job(self):
        def failed_generate(*args, **kwargs):
            raise RuntimeError("model load failed")

        renderer = mock.Mock()
        manager = self._make_manager(failed_generate, renderer)
        created = manager.submit(
            "romantic",
            "uploaded.mid",
            midi_bytes([(0, 0.25, 60)]),
        )

        deadline = time.monotonic() + 10
        result = created
        while time.monotonic() < deadline:
            result = manager.get(created["id"])
            if result["status"] in ("completed", "failed"):
                break
            time.sleep(0.02)

        self.assertEqual(result["status"], "failed")
        self.assertIn("model load failed", result["error"])
        renderer.assert_not_called()

    def test_preview_render_failure_is_reported_without_generation(self):
        generator = mock.Mock()
        renderer = mock.Mock(return_value=mock.Mock(success=False, error="No audio backend."))
        manager = self._make_manager(generator, renderer)
        preview = manager.submit_preview(
            "uploaded.mid",
            midi_bytes([(0, 0.25, 60)]),
        )

        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            result = manager.get_preview(preview["id"])
            if result["status"] in ("ready", "failed"):
                break
            time.sleep(0.02)

        self.assertEqual(result["status"], "failed")
        self.assertIn("No audio backend", result["error"])
        generator.assert_not_called()
        renderer.assert_called_once()

    def test_preview_and_output_audio_routes_support_range_and_download(self):
        source_midi = midi_bytes([(0, 0.25, 60)])
        output_midi = midi_bytes([(0, 0.25, 60), (0.25, 0.5, 48)])
        wav_payload = b"RIFF" + bytes(range(124))
        generation_calls = []
        render_calls = []

        def fake_generate(input_path, adapter, output_path, config_path):
            generation_calls.append((input_path, adapter, config_path))
            Path(output_path).write_bytes(output_midi)

        def fake_renderer(midi, path, **kwargs):
            render_calls.append((path, kwargs))
            Path(path).write_bytes(wav_payload)
            return mock.Mock(success=True, error="")

        manager = self._make_manager(fake_generate, fake_renderer)
        server = LocalInferenceHTTPServer(("127.0.0.1", 0), manager)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()

        def stop_server():
            server.shutdown()
            server.server_close()
            thread.join(2)

        self.addCleanup(stop_server)
        base_url = f"http://127.0.0.1:{server.server_address[1]}"

        preview_request = urllib.request.Request(
            f"{base_url}/api/previews",
            data=source_midi,
            headers={
                "Content-Type": "application/octet-stream",
                "X-Upload-Filename": "input.mid",
            },
            method="POST",
        )
        with urllib.request.urlopen(preview_request) as response:
            preview = json.loads(response.read())
            self.assertEqual(response.status, 202)
        self.assertEqual(generation_calls, [])

        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            with urllib.request.urlopen(
                f"{base_url}/api/previews/{preview['id']}"
            ) as response:
                preview = json.loads(response.read())
            if preview["status"] in ("ready", "failed"):
                break
            time.sleep(0.02)
        self.assertEqual(preview["status"], "ready")
        self.assertEqual(generation_calls, [])
        self.assertEqual(len(render_calls), 1)

        range_request = urllib.request.Request(
            f"{base_url}{preview['wav_url']}", headers={"Range": "bytes=4-11"}
        )
        with urllib.request.urlopen(range_request) as response:
            self.assertEqual(response.status, 206)
            self.assertEqual(response.headers["Content-Range"], "bytes 4-11/128")
            self.assertEqual(response.headers["Accept-Ranges"], "bytes")
            self.assertEqual(response.headers["Content-Disposition"].split(";")[0], "inline")
            self.assertEqual(response.read(), wav_payload[4:12])
        with self.assertRaises(urllib.error.HTTPError) as invalid_range:
            urllib.request.urlopen(
                urllib.request.Request(
                    f"{base_url}{preview['wav_url']}",
                    headers={"Range": "bytes=128-"},
                )
            )
        self.assertEqual(invalid_range.exception.code, 416)
        self.assertEqual(invalid_range.exception.headers["Content-Range"], "bytes */128")
        self.assertEqual(len(render_calls), 1)

        job_request = urllib.request.Request(
            f"{base_url}/api/jobs?style=baroque",
            data=source_midi,
            headers={
                "Content-Type": "application/octet-stream",
                "X-Upload-Filename": "input.mid",
            },
            method="POST",
        )
        with urllib.request.urlopen(job_request) as response:
            job = json.loads(response.read())
            self.assertEqual(response.status, 202)

        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            with urllib.request.urlopen(f"{base_url}/api/jobs/{job['id']}") as response:
                job = json.loads(response.read())
            if job["status"] in ("completed", "failed"):
                break
            time.sleep(0.02)
        self.assertEqual(job["status"], "completed")
        self.assertEqual(job["accompaniment_notes"], 1)
        self.assertEqual(len(generation_calls), 1)
        self.assertEqual(len(render_calls), 2)

        output_range_request = urllib.request.Request(
            f"{base_url}{job['wav_url']}", headers={"Range": "bytes=0-3"}
        )
        with urllib.request.urlopen(output_range_request) as response:
            self.assertEqual(response.status, 206)
            self.assertEqual(response.read(), wav_payload[:4])

        with urllib.request.urlopen(f"{base_url}{job['midi_url']}") as response:
            self.assertEqual(response.headers["Content-Disposition"].split(";")[0], "attachment")
            self.assertTrue(response.read().startswith(b"MThd"))

        with urllib.request.urlopen(f"{base_url}{job['wav_url']}") as response:
            self.assertEqual(response.read(), wav_payload)


if __name__ == "__main__":
    unittest.main()
