"""CONFIG: Load typed application configuration."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any
import yaml


# Source: src/accompaniment/infrastructure/config.py
@dataclass(frozen=True)
class RenderingSettings:
    """Audio-rendering options from the project configuration."""

    backend: str
    soundfont_path: str | None
    sample_rate: int


@dataclass(frozen=True)
class Settings:
    """Relevant, validated settings for application adapters."""

    config_path: Path
    model_name: str
    model_dtype: str
    top_p: float
    max_events: int
    random_seed: int
    output_dir: Path
    adapter_paths: dict[str, Path]
    rendering: RenderingSettings

    @classmethod
    def from_yaml(cls, path: str | Path) -> "Settings":
        """Load settings from a project configuration file."""
        config_path = Path(path).resolve()
        if not config_path.is_file():
            raise FileNotFoundError(f"configuration file does not exist: {config_path}")
        with config_path.open(encoding="utf-8") as source:
            config: Any = yaml.safe_load(source)
        if not isinstance(config, dict):
            raise ValueError(f"configuration must be a mapping: {config_path}")
        try:
            model = config["model"]
            generation = config["generation"]
            rendering = config["rendering"]
        except (KeyError, TypeError) as error:
            raise ValueError(
                f"configuration is missing a required section: {config_path}"
            ) from error
        if not all(isinstance(section, dict) for section in (model, generation, rendering)):
            raise ValueError(f"configuration sections must be mappings: {config_path}")

        root = config_path.parent
        adapter_paths = {
            "baroque": root / "artifacts" / "adapter_baroque" / "final",
            "romantic": root / "artifacts" / "adapter_romantic" / "final",
        }
        soundfont = rendering.get("soundfont_path")
        return cls(
            config_path=config_path,
            model_name=str(model["name"]),
            model_dtype=str(model.get("dtype", "float32")),
            top_p=float(generation["top_p"]),
            max_events=int(generation["max_events"]),
            random_seed=int(generation["random_seed"]),
            output_dir=root / str(generation["output_dir"]),
            adapter_paths=adapter_paths,
            rendering=RenderingSettings(
                backend=str(rendering.get("backend", "fluidsynth")),
                soundfont_path=None if soundfont is None else str(soundfont),
                sample_rate=int(rendering.get("sample_rate", 44100)),
            ),
        )
