"""Central config loader. Every module reads settings through this, never hard-coded."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = REPO_ROOT / "config.yaml"


def load_config(path: str | Path = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    with open(path, "r") as f:
        return yaml.safe_load(f)


def resolve_path(relative_path: str | Path) -> Path:
    """Resolve a config-declared path relative to the repo root."""
    p = Path(relative_path)
    return p if p.is_absolute() else REPO_ROOT / p
