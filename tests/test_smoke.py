import importlib
import json
import shutil
import time
from pathlib import Path

import yaml
from fastapi.testclient import TestClient

from accompaniment import api
from accompaniment.midi import Melody, Note, PrettyMidiCodec

MODULES = (
    "config",
    "midi",
    "layer_a",
    "neural",
    "api",
    "data",
    "train",
    "generate",
    "evaluate",
)


def _melody_key(notes: list[Note]) -> str:
    return json.dumps(
        [
            [note.start, note.end, note.pitch]
            for note in sorted(notes, key=lambda item: (item.start, item.pitch))
        ],
        separators=(",", ":"),
    )


def test_flat_modules_import_without_torch_or_cuda():
    for module_name in MODULES:
        importlib.import_module(f"accompaniment.{module_name}")


def test_demo_api_uploads_and_returns_generation_results(tmp_path, monkeypatch):
    repository = Path(__file__).resolve().parents[1]
    source_demo = repository / "data" / "demo"
    demo_dir = tmp_path / "data" / "demo"
    demo_dir.mkdir(parents=True)

    codec = PrettyMidiCodec()
    source_melody = codec.decode((source_demo / "melody_70e1704b.mid").read_bytes())
    payload = codec.encode(Melody(source_melody.notes))
    melody = codec.decode(payload)
    manifest = {
        _melody_key(melody.notes): {
            "baroque": {"output_midi": "baroque_70e1704b.mid"},
            "romantic": {"output_midi": "romantic_1cfb6dfe.mid"},
        },
    }
    shutil.copyfile(source_demo / "baroque_70e1704b.mid", demo_dir / "baroque_70e1704b.mid")
    shutil.copyfile(source_demo / "romantic_1cfb6dfe.mid", demo_dir / "romantic_1cfb6dfe.mid")
    (demo_dir / "manifest.json").write_text(
        json.dumps(manifest), encoding="utf-8"
    )

    config = yaml.safe_load((repository / "config.yaml").read_text(encoding="utf-8"))
    config["rendering"]["backend"] = "numpy"
    (tmp_path / "config.yaml").write_text(
        yaml.safe_dump(config), encoding="utf-8"
    )
    monkeypatch.setattr(api, "PROJECT_ROOT", tmp_path)
    monkeypatch.setenv("ACCOMPANIMENT_MODE", "demo")

    with TestClient(api.app) as client:
        health = client.get("/api/health")
        assert health.status_code == 200
        assert health.json() == {
            "status": "ok",
            "mode": "demo",
            "demo_ready": True,
        }

        for style in ("baroque", "romantic"):
            submitted = client.post(
                f"/api/jobs?style={style}",
                content=payload,
                headers={
                    "Content-Type": "application/octet-stream",
                    "X-Upload-Filename": "smoke.mid",
                },
            )
            assert submitted.status_code == 202, f"{style}: {submitted.json()}"
            job_id = submitted.json()["id"]

            deadline = time.monotonic() + 10
            job = submitted.json()
            while time.monotonic() < deadline:
                response = client.get(f"/api/jobs/{job_id}")
                assert response.status_code == 200
                job = response.json()
                if job["status"] in ("completed", "failed"):
                    break
                time.sleep(0.02)

            assert job["status"] == "completed", f"{style}: {job}"
            assert job["accompaniment_notes"] > 0, style
            assert job["audio_status"] == "ready", style

            midi_result = client.get(job["midi_url"])
            wav_result = client.get(job["wav_url"])
            assert midi_result.status_code == 200, style
            assert midi_result.content, style
            assert wav_result.status_code == 200, style
            assert wav_result.content, style
