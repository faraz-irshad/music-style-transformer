"""PIPELINE: Batch generation and demo fixture utilities."""

from __future__ import annotations
from .config import Settings
from .midi import AudioRenderer
from .midi import FluidSynthRenderer
from .midi import Melody
from .midi import Note
from .midi import NumpyRenderer
from .midi import PrettyMidiCodec
from .midi import Style
from .midi import ValidationService
from .neural import AccompanimentGenerator, ScriptedGenerator
from .neural import AmtGenerator
from .neural import GenerationLog, _warn_if_sparse, load_clean_base, load_melody_notes, save_melody_midi
from .neural import GenerationService
from .neural import LoraGenerator
from pathlib import Path
from typing import Any
import argparse
import gc
import hashlib
import io
import json
import pretty_midi
import shutil
import sys
import traceback
import yaml


STYLES = (Style.BAROQUE, Style.ROMANTIC)


def main(argv: list[str] | None = None) -> None:
    """Run the batch generation CLI."""
    arguments = list(sys.argv[1:] if argv is None else argv)
    if arguments[:1] == ["add-demo-example"]:
        _add_demo_example_main(arguments[1:])
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args(arguments)
    run_batch(args.config)


def run_batch(config_path: str | Path) -> None:
    """Generate Base AMT, scripted, and LoRA outputs for each test melody."""
    with Path(config_path).open(encoding="utf-8") as source:
        config: Any = yaml.safe_load(source)
    settings = Settings.from_yaml(config_path)
    generation_dir = Path(
        config["generation"].get(
            "output_dir",
            Path(config["evaluation"]["results_dir"]) / "neural_alignment_v1",
        )
    )
    if generation_dir.exists() and any(generation_dir.iterdir()):
        raise FileExistsError(
            f"refusing to overwrite generation output directory {generation_dir}"
        )
    generation_dir.mkdir(parents=True, exist_ok=True)
    midi_dir = generation_dir / "midi"
    wav_dir = generation_dir / "wav"
    midi_dir.mkdir(parents=True, exist_ok=True)
    wav_dir.mkdir(parents=True, exist_ok=True)

    melody_dir = Path(config["data"]["output_dir"]) / "test_melodies"
    melody_files = sorted(melody_dir.glob("*.mid"))
    if not melody_files:
        print(f"No melody files found in {melody_dir}")
        sys.exit(1)
    print(f"Found {len(melody_files)} test melodies")

    rendering = config.get("rendering", {})
    balance_enabled = bool(rendering.get("balance_melody_accompaniment", False))
    codec = PrettyMidiCodec()
    renderer = _renderer(settings)
    log = GenerationLog(str(generation_dir / "generation_log.csv"))
    wav_count = 0
    seed = settings.random_seed

    control_offset = _control_offset()
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    try:
        base_model = load_clean_base(settings.model_name, device)
    except Exception as error:
        raise RuntimeError("pipeline stage base-model load failed") from error
    base_service = _generation_service(
        AmtGenerator(
            base_model,
            control_offset,
            settings.top_p,
            seed,
            settings.max_events,
        ),
        codec,
        renderer,
    )
    for melody_path in melody_files:
        melody_values = load_melody_notes(str(melody_path))
        melody = _domain_melody(melody_values)
        save_melody_midi(
            melody_values,
            str(midi_dir / f"melody_{melody_path.stem}.mid"),
        )
        wav_count += _run_entry(
            base_service,
            melody,
            Style.BAROQUE,
            stem=f"base_amt_{melody_path.stem}_none",
            layer="base_amt",
            melody_id=melody_path.stem,
            style_label="none",
            adapter="none",
            output_dirs=(midi_dir, wav_dir),
            log=log,
            balance_enabled=balance_enabled,
            rendering=rendering,
            melody_values=melody_values,
        )
    del base_model

    scripted_service = _generation_service(
        ScriptedGenerator(seed), codec, renderer
    )
    for melody_path in melody_files:
        melody_values = load_melody_notes(str(melody_path))
        melody = _domain_melody(melody_values)
        for style in STYLES:
            wav_count += _run_entry(
                scripted_service,
                melody,
                style,
                stem=f"layer_a_scripted_{melody_path.stem}_{style.value}",
                layer="layer_a_scripted",
                melody_id=melody_path.stem,
                style_label=style.value,
                adapter="none",
                output_dirs=(midi_dir, wav_dir),
                log=log,
                balance_enabled=balance_enabled,
                rendering=rendering,
                melody_values=melody_values,
            )

    wav_count += _run_lora_adapters(
        config,
        settings,
        melody_files,
        codec,
        renderer,
        log,
        midi_dir,
        wav_dir,
        rendering,
        balance_enabled,
        seed,
        control_offset,
        device,
    )
    log.save()
    print(
        f"\nGeneration complete.\n  Total: {log.n_total}  "
        f"Failed MIDI/metrics: {log.n_failed}  "
        f"Failed audio renders: {log.n_audio_failed}  WAVs: {wav_count}"
    )
    print(f"  Log: {log.path}")
    fail_rate = log.n_failed / max(log.n_total, 1)
    if fail_rate > 0.20:
        print(f"ERROR: failure rate {fail_rate:.1%} > 20% threshold.")
        sys.exit(1)


def _renderer(settings: Settings) -> AudioRenderer:
    """Construct the audio adapter selected by rendering settings."""
    if settings.rendering.backend == "fluidsynth":
        return FluidSynthRenderer(
            settings.rendering.sample_rate,
            settings.rendering.soundfont_path,
        )
    if settings.rendering.backend == "numpy":
        return NumpyRenderer(settings.rendering.sample_rate)
    raise ValueError(f"unsupported rendering backend: {settings.rendering.backend}")


def _control_offset() -> int:
    """Read the pinned Anticipation control-token offset."""
    from anticipation.vocab import CONTROL_OFFSET

    return int(CONTROL_OFFSET)


def _generation_service(
    generator: AccompanimentGenerator,
    codec: PrettyMidiCodec,
    renderer: AudioRenderer,
) -> GenerationService:
    """Construct the shared service around an injected generator."""
    return GenerationService(generator, ValidationService(), codec, renderer)


def _domain_melody(values: list[tuple[float, float, int]]) -> Melody:
    """Convert established melody triples into domain notes."""
    return Melody([Note(start, end, pitch) for start, end, pitch in values])


def _run_entry(
    service: GenerationService,
    melody: Melody,
    style: Style,
    stem: str,
    layer: str,
    melody_id: str,
    style_label: str,
    adapter: str,
    output_dirs: tuple[Path, Path],
    log: GenerationLog,
    balance_enabled: bool,
    rendering: dict[str, Any],
    melody_values: list[tuple[float, float, int]],
) -> int:
    """Run one entry through GenerationService and write the established outputs."""
    midi_dir, wav_dir = output_dirs
    duration = melody.endpoint
    balance_info: dict[str, object] = {"enabled": False}
    try:
        result = service.run(melody, style)
        (midi_dir / f"{stem}.mid").write_bytes(result.midi_data)
        if result.audio_data is not None:
            (wav_dir / f"{stem}.wav").write_bytes(result.audio_data)
        audio_status = "ok" if result.audio_data is not None else "failed"
        error = result.audio_error or ""
        wav_count = int(result.audio_data is not None)
        if balance_enabled:
            from .midi import balance_melody_accompaniment, render_wav

            source_midi = pretty_midi.PrettyMIDI(
                midi_file=io.BytesIO(result.midi_data)
            )
            balanced_midi, balance_info = balance_melody_accompaniment(
                source_midi,
                melody_values,
                melody_velocity=int(rendering.get("melody_velocity", 80)),
                accompaniment_gain=float(rendering.get("accompaniment_gain", 0.55)),
                onset_tolerance_sec=float(
                    rendering.get("onset_tolerance_sec", 0.03)
                ),
                duration_tolerance_sec=float(
                    rendering.get("duration_tolerance_sec", 0.05)
                ),
            )
            balanced_path = wav_dir / f"{stem}_balanced.wav"
            balanced = render_wav(
                balanced_midi,
                str(balanced_path),
                sr=int(rendering.get("sample_rate", 44100)),
                soundfont_path=rendering.get("soundfont_path"),
                backend=rendering.get("backend", "fluidsynth"),
            )
            balance_info["render"] = balanced.as_dict()
            if balanced.success:
                wav_count += 1
            else:
                audio_status = "failed"
                error = "; ".join(filter(None, (error, balanced.error)))
        groups = result.validation.added_note_count
        _warn_if_sparse(stem, groups)
        is_valid = result.validation.is_valid
        status = "failed" if not is_valid else (
            "ok" if audio_status == "ok" else "partial"
        )
        failure_stage = (
            "validation" if not is_valid else (
                "rendering" if audio_status == "failed" else ""
            )
        )
        if not is_valid:
            error = "; ".join(
                filter(None, (error, *result.validation.reasons))
            )
        log.record(
            file=stem,
            layer=layer,
            melody_id=melody_id,
            style=style_label,
            seed=service.generator.seed if hasattr(service.generator, "seed") else "",
            adapter=adapter,
            duration=duration,
            generated_groups=groups,
            status=status,
            audio_status=audio_status,
            failure_stage=failure_stage,
            render_backend=result.render_backend,
            soundfont=result.soundfont,
            balance=json.dumps(balance_info, sort_keys=True),
            error=error,
        )
        return wav_count
    except Exception as error:
        failure = f"sampling:\n{traceback.format_exc()}"
        log.record(
            file=stem,
            layer=layer,
            melody_id=melody_id,
            style=style_label,
            seed=service.generator.seed if hasattr(service.generator, "seed") else "",
            adapter=adapter,
            duration=duration,
            status="failed",
            audio_status="not_attempted",
            failure_stage="sampling",
            balance=json.dumps(balance_info, sort_keys=True),
            error=f"{type(error).__name__}: {error}\n{failure}",
        )
        print(f"  {stem}: FAILED\n{failure}")
        return 0


def _run_lora_adapters(
    config: dict[str, Any],
    settings: Settings,
    melody_files: list[Path],
    codec: PrettyMidiCodec,
    renderer: Any,
    log: GenerationLog,
    midi_dir: Path,
    wav_dir: Path,
    rendering: dict[str, Any],
    balance_enabled: bool,
    seed: int,
    control_offset: int,
    device: str,
) -> int:
    """Load each LoRA adapter once and use the shared generation service."""
    wav_count = 0
    import torch
    from peft import PeftModel

    from .neural import resolve_adapter_path

    drive_dir = config["training"]["drive_dir"]
    experiment_root = Path(
        config["training"].get("experiment_dir")
        or Path(drive_dir)
        / "experiments"
        / config["training"].get("experiment_name", "neural_alignment_v1")
    )
    for style in STYLES:
        adapter_path = str(
            resolve_adapter_path(drive_dir, experiment_root, style.value)
        )
        if not Path(adapter_path).exists():
            for melody_path in melody_files:
                melody = load_melody_notes(str(melody_path))
                log.record(
                    file=f"layer_c_lora_{melody_path.stem}_{style.value}",
                    layer="layer_c_lora",
                    melody_id=melody_path.stem,
                    style=style.value,
                    seed=seed,
                    adapter=adapter_path,
                    duration=max((end for _, end, _ in melody), default=0.0),
                    status="skipped",
                    failure_stage="adapter loading",
                    error="adapter not found",
                )
            continue
        try:
            base_model = load_clean_base(settings.model_name, device)
            adapter_model = PeftModel.from_pretrained(base_model, adapter_path)
            adapter_model.eval()
        except Exception as error:
            details = f"{type(error).__name__}: {error}\n{traceback.format_exc()}"
            for melody_path in melody_files:
                melody_values = load_melody_notes(str(melody_path))
                log.record(
                    file=f"layer_c_lora_{melody_path.stem}_{style.value}",
                    layer="layer_c_lora",
                    melody_id=melody_path.stem,
                    style=style.value,
                    seed=seed,
                    adapter=adapter_path,
                    duration=max((end for _, end, _ in melody_values), default=0.0),
                    status="failed",
                    failure_stage="adapter loading",
                    error=details,
                )
            continue
        try:
            service = _generation_service(
                LoraGenerator(
                    adapter_model,
                    style,
                    control_offset,
                    settings.top_p,
                    seed,
                    settings.max_events,
                ),
                codec,
                renderer,
            )
            for melody_path in melody_files:
                melody_values = load_melody_notes(str(melody_path))
                wav_count += _run_entry(
                    service,
                    _domain_melody(melody_values),
                    style,
                    stem=f"layer_c_lora_{melody_path.stem}_{style.value}",
                    layer="layer_c_lora",
                    melody_id=melody_path.stem,
                    style_label=style.value,
                    adapter=adapter_path,
                    output_dirs=(midi_dir, wav_dir),
                    log=log,
                    balance_enabled=balance_enabled,
                    rendering=rendering,
                    melody_values=melody_values,
                )
        finally:
            del adapter_model, base_model
            gc.collect()
            if device == "cuda":
                torch.cuda.empty_cache()
    return wav_count


REPO_ROOT = Path(__file__).resolve().parents[2]

def _melody_key(melody: Melody) -> str:
    return json.dumps(
        [[n.start, n.end, n.pitch] for n in sorted(melody.notes, key=lambda n: (n.start, n.pitch))],
        separators=(",", ":"),
    )


def _file_hash(path: Path) -> str:
    return hashlib.sha1(path.read_bytes()).hexdigest()[:8]


def add_demo_example(
    melody_path: str | Path,
    output_path: str | Path,
    style: Style,
    provenance: str,
    demo_dir: str | Path,
    wav_path: str | Path | None = None,
) -> dict[str, Any]:
    """Validate and copy one genuine accompaniment into a demo directory."""
    melody_source = Path(melody_path).resolve()
    output_source = Path(output_path).resolve()
    wav_source = Path(wav_path).resolve() if wav_path is not None else None

    for source in (melody_source, output_source, wav_source):
        if source is not None and not source.is_file():
            raise FileNotFoundError(f"File not found: {source}")

    codec = PrettyMidiCodec()
    melody = Melody(codec.decode(melody_source.read_bytes()).notes)
    generated_notes = codec.decode(output_source.read_bytes()).notes

    report, _ = ValidationService().validate_and_partition(melody, generated_notes)
    if report.added_note_count == 0:
        raise ValueError(
            "Rejected: output has 0 accompaniment notes "
            f"(melody_preserved={report.melody_notes_preserved}/"
            f"{report.melody_notes_expected}). Only add real generated outputs."
        )

    target_dir = Path(demo_dir).resolve()
    target_dir.mkdir(parents=True, exist_ok=True)
    tag = _file_hash(output_source)
    melody_name = f"melody_{tag}.mid"
    output_name = f"{style.value}_{tag}.mid"
    wav_name = f"{style.value}_{tag}.wav" if wav_source else None
    destinations = [target_dir / melody_name, target_dir / output_name]
    if wav_name is not None:
        destinations.append(target_dir / wav_name)
    existing = [path for path in destinations if path.exists()]
    if existing:
        raise FileExistsError(
            "Destination already exists: "
            + ", ".join(str(path) for path in existing)
        )

    manifest_path = target_dir / "manifest.json"
    manifest: dict[str, Any] = {}
    if manifest_path.is_file():
        loaded: Any = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not isinstance(loaded, dict):
            raise ValueError(f"Demo manifest must be a JSON object: {manifest_path}")
        manifest = loaded

    key = _melody_key(melody)
    if key not in manifest:
        manifest[key] = {}
    if not isinstance(manifest[key], dict):
        raise ValueError(f"Demo manifest melody entry must be an object: {key}")
    entry: dict[str, Any] = {
        "melody_file": melody_name,
        "output_midi": output_name,
        "output_wav": wav_name,
        "provenance": provenance,
        "added_note_count": report.added_note_count,
        "melody_notes_preserved": report.melody_notes_preserved,
    }
    manifest[key][style.value] = entry

    shutil.copy2(melody_source, destinations[0])
    shutil.copy2(output_source, destinations[1])
    if wav_source is not None and wav_name is not None:
        shutil.copy2(wav_source, target_dir / wav_name)
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return entry


def _add_demo_example_main(argv: list[str] | None = None) -> None:
    """Parse arguments and add a real output to the repository demo directory."""
    parser = argparse.ArgumentParser(description="Add a real demo example to data/demo/.")
    parser.add_argument("--melody", required=True, help="Melody MIDI file")
    parser.add_argument("--output", required=True, help="Generated output MIDI file")
    parser.add_argument("--style", required=True, choices=["baroque", "romantic"])
    parser.add_argument("--wav", default=None, help="Optional rendered WAV file")
    parser.add_argument("--note", required=True, help="Provenance note (date, seed, adapter, hardware)")
    args = parser.parse_args(argv)

    try:
        entry = add_demo_example(
            args.melody,
            args.output,
            Style(args.style),
            args.note,
            REPO_ROOT / "data" / "demo",
            args.wav,
        )
    except (FileNotFoundError, FileExistsError, ValueError) as error:
        parser.exit(1, f"{error}\n")

    print("Added {} example to data/demo/".format(args.style))
    print(f"  melody:  {entry['melody_file']}")
    print(f"  output:  {entry['output_midi']}")
    if entry["output_wav"]:
        print(f"  wav:     {entry['output_wav']}")
    print(f"  added_note_count: {entry['added_note_count']}")
