from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cv.io_utils import imread, imwrite  # noqa: E402
from cv.synthetic import PANEL_SIZE, DISPLAY_QUAD, make_frame, save_frame  # noqa: E402

RAW = ROOT / "data" / "raw" / "pdf"
OUT = ROOT / "data" / "synthetic"


def load_screen(path: Path) -> np.ndarray | None:
    if path.suffix.lower() == ".gif":
        capture = cv2.VideoCapture(str(path))
        frames = []
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            frames.append(frame)
        capture.release()
        if not frames:
            return None
        return frames[len(frames) // 2]
    return imread(path)


def screen_files(manifest_path: Path) -> list[Path]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    selected = [item["file"] for item in manifest["items"] if item["kind"] == "screen"]
    return [RAW / name for name in selected]


def fit_screen_panel(screen: np.ndarray, background: np.ndarray) -> np.ndarray:
    target_w, target_h = PANEL_SIZE
    h, w = screen.shape[:2]
    scale = min(target_w / w, target_h / h)
    resized = cv2.resize(screen, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((target_h, target_w, 3), dtype=np.uint8)
    y0 = (target_h - resized.shape[0]) // 2
    x0 = (target_w - resized.shape[1]) // 2
    canvas[y0:y0 + resized.shape[0], x0:x0 + resized.shape[1]] = resized
    return canvas


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=30, help="frames per screen")
    parser.add_argument("--seed", type=int, default=13)
    args = parser.parse_args()

    panel = imread(RAW / "image001.jpg")
    if panel is None:
        raise SystemExit("panel image not found")

    screens = screen_files(ROOT / "data" / "manifest.json")
    rng = np.random.default_rng(args.seed)

    frames_dir = OUT / "frames"
    labels_dir = OUT / "labels"
    screens_dir = OUT / "screens"
    for directory in (frames_dir, labels_dir, screens_dir):
        directory.mkdir(parents=True, exist_ok=True)

    index = []
    total = 0
    for screen_path in screens:
        screen_raw = load_screen(screen_path)
        if screen_raw is None:
            print(f"skip {screen_path.name}")
            continue
        screen_canvas = fit_screen_panel(screen_raw, panel)
        imwrite(screens_dir / f"{screen_path.stem}.png", screen_canvas)

        for n in range(args.count):
            item = make_frame(panel, screen_canvas, screen_path.name, rng)
            name = f"{screen_path.stem}_{n:03d}"
            save_frame(item, frames_dir / f"{name}.jpg", labels_dir / f"{name}.json")
            index.append({
                "frame": f"frames/{name}.jpg",
                "label": f"labels/{name}.json",
                "screen": screen_path.name,
                "screen_canvas": f"screens/{screen_path.stem}.png",
            })
            total += 1
        print(f"{screen_path.name}: {args.count} frames")

    (OUT / "index.json").write_text(
        json.dumps({"count": total, "items": index}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"done: {total} frames -> {frames_dir}")


if __name__ == "__main__":
    main()
