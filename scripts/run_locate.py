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
from cv.locate import DISPLAY_QUAD, PanelLocator  # noqa: E402

REFERENCE = ROOT / "data" / "raw" / "pdf" / "image001.jpg"


def draw_overlay(frame: np.ndarray, homography: np.ndarray, ok: bool, confidence: float) -> np.ndarray:
    result = frame.copy()
    inverse = np.linalg.inv(homography)
    panel = cv2.perspectiveTransform(
        np.float32([[0, 0], [779, 0], [779, 323], [0, 323]]).reshape(-1, 1, 2), inverse
    ).reshape(-1, 2)
    display = cv2.perspectiveTransform(DISPLAY_QUAD.reshape(-1, 1, 2), inverse).reshape(-1, 2)
    color = (90, 220, 140) if ok else (80, 80, 255)
    cv2.polylines(result, [panel.astype(np.int32)], True, color, 2, cv2.LINE_AA)
    cv2.polylines(result, [display.astype(np.int32)], True, (60, 200, 220), 1, cv2.LINE_AA)
    label = f"conf {confidence:.2f}"
    origin = (int(panel[0][0]) + 4, max(14, int(panel[0][1]) - 8))
    cv2.putText(result, label, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Найти панель ПУ-13 на изображении.")
    parser.add_argument("image", type=Path)
    parser.add_argument("--out", type=Path, default=ROOT / "data" / "out")
    parser.add_argument("--display-size", default="450x126")
    args = parser.parse_args()

    frame = imread(args.image)
    if frame is None:
        raise SystemExit(f"cannot read {args.image}")

    locator = PanelLocator(REFERENCE)
    result = locator.locate(frame)
    args.out.mkdir(parents=True, exist_ok=True)

    stem = args.image.stem
    annotated = draw_overlay(frame, result.homography, result.ok, result.confidence) if result.homography is not None else frame
    imwrite(args.out / f"{stem}_overlay.jpg", annotated)

    payload = {
        "image": str(args.image),
        "located": result.ok,
        "inliers": result.inliers,
        "matches": result.matches,
        "confidence": round(result.confidence, 3),
        "deskewed": result.deskewed,
        "skew_angle": result.skew_angle,
    }
    if result.homography is not None:
        width, height = (int(v) for v in args.display_size.lower().split("x"))
        display = locator.warp_display(frame, result.homography, (width, height))
        imwrite(args.out / f"{stem}_aligned.jpg", display)
        panel = locator.warp_panel(frame, result.homography)
        imwrite(args.out / f"{stem}_panel.jpg", panel)
        payload["display"] = str(args.out / f"{stem}_aligned.jpg")

    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
