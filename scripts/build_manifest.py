from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cv.io_utils import imread  # noqa: E402

RAW = ROOT / "data" / "raw" / "pdf"
OUT = ROOT / "data" / "manifest.json"

MANUAL = {
    "image001.jpg": {"kind": "panel", "note": "фото панели ПУ-13"},
    "image002.jpg": {"kind": "screen", "note": "информационные поля, рисунок с номерами"},
    "image013.jpg": {"kind": "screen", "note": "экран ввода географических координат"},
    "image014.jpg": {"kind": "screen", "note": "экран калибровки системы"},
}


def classify(name: str, width: int, height: int) -> str:
    if name in MANUAL:
        return MANUAL[name]["kind"]
    if width < 120 or height < 60:
        return "icon"
    if height > 600:
        return "composite"
    if height <= 320 and width >= 480:
        return "screen"
    return "other"


def main() -> None:
    items = []
    for path in sorted(RAW.iterdir()):
        if path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".gif", ".bmp"}:
            continue
        image = imread(path)
        if image is None:
            continue
        height, width = image.shape[:2]
        item = {
            "file": path.name,
            "width": width,
            "height": height,
            "bytes": path.stat().st_size,
            "kind": classify(path.name, width, height),
        }
        if path.name in MANUAL:
            item["note"] = MANUAL[path.name]["note"]
        items.append(item)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"count": len(items), "items": items}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"manifest: {OUT} ({len(items)} files)")


if __name__ == "__main__":
    main()
