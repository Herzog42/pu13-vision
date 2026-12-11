from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cv.io_utils import imread  # noqa: E402
from cv.locate import PanelLocator  # noqa: E402

SYNTH = ROOT / "data" / "synthetic"
REFERENCE = ROOT / "data" / "raw" / "pdf" / "image001.jpg"


def corner_error(predicted: np.ndarray, expected: np.ndarray) -> float:
    return float(np.mean(np.linalg.norm(predicted - expected, axis=1)))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--save", type=Path, default=None)
    parser.add_argument("--report", type=Path, default=ROOT / "data" / "reports" / "locate.json")
    args = parser.parse_args()

    index = json.loads((SYNTH / "index.json").read_text(encoding="utf-8"))
    items = index["items"]
    if args.limit:
        items = items[: args.limit]

    locator = PanelLocator(REFERENCE)
    errors: list[float] = []
    times: list[float] = []
    failures: list[dict] = []
    inliers: list[int] = []
    deskewed = 0

    for item in items:
        frame_path = SYNTH / item["frame"]
        label = json.loads((SYNTH / item["label"]).read_text(encoding="utf-8"))
        frame = imread(frame_path)
        started = time.perf_counter()
        result = locator.locate(frame)
        elapsed = (time.perf_counter() - started) * 1000
        times.append(elapsed)

        if not result.ok or result.homography is None:
            failures.append({"frame": item["frame"], "reason": result.notes.get("reason", "low_inliers"), "inliers": result.inliers})
            continue

        expected = np.float32(label["indicator_quad"])
        predicted = locator_homography_corners(result.homography)
        error = corner_error(predicted, expected)
        errors.append(error)
        inliers.append(result.inliers)
        if result.deskewed:
            deskewed += 1
        if error > 6.0:
            failures.append({"frame": item["frame"], "reason": "corner_error", "error": round(error, 2), "inliers": result.inliers})

        if args.save is not None and len(errors) <= 12:
            args.save.mkdir(parents=True, exist_ok=True)
            display = locator.warp_display(frame, result.homography)
            from cv.io_utils import imwrite
            imwrite(args.save / Path(item["frame"]).name, display)

    total = len(items)
    success = len(errors)
    summary = {
        "frames": total,
        "located": success,
        "success_rate": round(success / total * 100, 2) if total else 0.0,
        "corner_error_px_mean": round(float(np.mean(errors)), 3) if errors else None,
        "corner_error_px_p95": round(float(np.percentile(errors, 95)), 3) if errors else None,
        "corner_error_px_max": round(float(np.max(errors)), 3) if errors else None,
        "time_ms_mean": round(float(np.mean(times)), 2),
        "time_ms_p95": round(float(np.percentile(times, 95)), 2),
        "inliers_mean": round(float(np.mean(inliers)), 1) if inliers else None,
        "deskewed": deskewed,
        "failures": failures[:20],
        "failure_count": len(failures),
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def locator_homography_corners(homography: np.ndarray) -> np.ndarray:
    import cv2
    from cv.locate import DISPLAY_QUAD

    # H переводит кадр в эталон, поэтому углы возвращаются обратной матрицей.
    inverse = np.linalg.inv(homography)
    return cv2.perspectiveTransform(DISPLAY_QUAD.reshape(-1, 1, 2), inverse).reshape(-1, 2)


if __name__ == "__main__":
    main()
