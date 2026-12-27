"""Configuration loader and shared constants."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "settings.yaml"

CLASS_NAMES = ["bottle", "bag", "wrapper", "thermocol"]

# Default BGR colors (high contrast over muddy/blue-green river water)
DEFAULT_CLASS_COLORS_BGR = {
    "bottle": (255, 190, 0),      # Cyan-blue
    "bag": (60, 220, 90),         # Bright green
    "wrapper": (0, 200, 255),     # Amber-yellow
    "thermocol": (235, 110, 240), # Magenta-violet
}

SEVERITY_COLORS_BGR = {
    "Clean": (100, 210, 100),     # Green
    "Low": (0, 215, 255),         # Yellow-amber
    "Moderate": (0, 140, 255),    # Orange
    "Severe": (50, 50, 255),      # Red
}

SEVERITY_HEX = {
    "Clean": "#22c55e",
    "Low": "#eab308",
    "Moderate": "#f97316",
    "Severe": "#ef4444",
}


def load_settings(config_path: Path | str | None = None) -> Dict[str, Any]:
    """Load YAML runtime settings, falling back to default settings.yaml."""
    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_project_path(rel_or_abs: str | Path) -> Path:
    """Resolve a path relative to the project root if it is not already absolute."""
    p = Path(rel_or_abs)
    return p if p.is_absolute() else PROJECT_ROOT / p
