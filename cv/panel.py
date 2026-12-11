from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = Path(os.environ.get("PU13_PANEL_CONFIG", ROOT / "config" / "panel_pu13.json"))

DEFAULT_SIZE = (779, 323)
DEFAULT_QUAD = [[132, 50], [582, 50], [582, 176], [132, 176]]


def load_config(path: str | Path | None = None) -> dict:
    config_path = Path(path) if path is not None else CONFIG_PATH
    if not config_path.exists():
        return {"canonical_size": DEFAULT_SIZE, "indicator_quad": DEFAULT_QUAD}
    return json.loads(config_path.read_text(encoding="utf-8"))


CONFIG = load_config()
PANEL_SIZE = tuple(int(value) for value in CONFIG.get("canonical_size", DEFAULT_SIZE))
DISPLAY_QUAD = np.float32(CONFIG.get("indicator_quad", DEFAULT_QUAD))
