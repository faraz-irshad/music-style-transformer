"""Compatibility export for adapter directory resolution."""
from pathlib import Path

from model.generation.adapter_paths import resolve_adapter_path as _resolve_adapter_path


def resolve_adapter_path(
    drive_dir: str | Path,
    experiment_root: str | Path,
    style: str,
) -> Path:
    """Resolve the preferred experiment adapter with legacy fallback."""
    return _resolve_adapter_path(drive_dir, experiment_root, style)
