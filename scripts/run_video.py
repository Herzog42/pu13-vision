from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cv.io_utils import imwrite  # noqa: E402
from cv.locate import PanelLocator  # noqa: E402
from run_locate import draw_overlay  # noqa: E402

REFERENCE = ROOT / "data" / "raw" / "pdf" / "image001.jpg"


def open_capture(source: str) -> tuple[cv2.VideoCapture, str]:
    if source.isdigit():
        index = int(source)
        if sys.platform.startswith("win"):
            capture = cv2.VideoCapture(index, cv2.CAP_DSHOW)
        else:
            capture = cv2.VideoCapture(index)
        return capture, f"камера {index}"

    path = Path(source)
    if not path.exists():
        raise SystemExit(f"нет файла: {path}")
    return cv2.VideoCapture(str(path)), str(path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Разобрать видеофайл или камеру.")
    parser.add_argument("source", help="0 для камеры или путь к видеофайлу")
    parser.add_argument("--limit", type=int, default=0, help="сколько кадров обработать, 0 значит все")
    parser.add_argument("--every", type=int, default=1, help="брать каждый N-й кадр")
    parser.add_argument("--out", type=Path, default=ROOT / "data" / "out" / "video")
    parser.add_argument("--report", type=Path, default=ROOT / "data" / "reports" / "video.json")
    args = parser.parse_args()

    capture, name = open_capture(args.source)
    if not capture.isOpened():
        raise SystemExit(f"не удалось открыть источник: {args.source}")

    fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
    locator = PanelLocator(REFERENCE)
    args.out.mkdir(parents=True, exist_ok=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)

    processed = 0
    found = 0
    deskewed = 0
    saved = 0
    frame_no = 0
    times: list[float] = []

    while True:
        ok, frame = capture.read()
        if not ok:
            break
        if frame_no % max(1, args.every) != 0:
            frame_no += 1
            continue

        started = time.perf_counter()
        result = locator.locate(frame)
        times.append((time.perf_counter() - started) * 1000)
        processed += 1

        if result.ok and result.homography is not None:
            found += 1
            if result.deskewed:
                deskewed += 1
            if saved < 30:
                annotated = draw_overlay(frame, result.homography, result.ok, result.confidence)
                imwrite(args.out / f"frame_{frame_no:06d}.jpg", annotated)
                saved += 1

        frame_no += 1
        if args.limit and processed >= args.limit:
            break

    capture.release()

    if processed == 0:
        raise SystemExit("источник не дал ни одного кадра")

    summary = {
        "source": name,
        "fps": round(float(fps), 2),
        "frames": processed,
        "located": found,
        "success_rate": round(found / processed * 100, 2),
        "deskewed": deskewed,
        "time_ms_mean": round(sum(times) / len(times), 2),
        "saved_frames": saved,
        "out": str(args.out),
    }
    args.report.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
