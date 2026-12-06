from pathlib import Path

import yaml

# Project root = two levels up from this file (src/attrition/config.py).
PROJECT_ROOT = Path(__file__).resolve().parents[2]


def load_config(path: Path | None = None) -> dict:
    """Read config/config.yaml and return it as a dictionary."""
    path = path or PROJECT_ROOT / "config" / "config.yaml"
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)
