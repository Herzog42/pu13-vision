from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def imread(path: str | Path, flags: int = cv2.IMREAD_COLOR) -> np.ndarray | None:
    data = np.fromfile(str(path), dtype=np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, flags)


def imwrite(path: str | Path, image: np.ndarray, params: list[int] | None = None) -> bool:
    suffix = Path(path).suffix or ".jpg"
    ok, buffer = cv2.imencode(suffix, image, params or [])
    if not ok:
        return False
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    buffer.tofile(str(path))
    return True
