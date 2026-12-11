from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cv.io_utils import imread  # noqa: E402

SYNTH = ROOT / "data" / "synthetic"
DEFAULT_OUT = ROOT / "data" / "out" / "demo_pu13.mp4"


def main() -> None:
    parser = argparse.ArgumentParser(description="Собрать видео из синтетических кадров.")
    parser.add_argument("--limit", type=int, default=80, help="сколько кадров взять")
    parser.add_argument("--fps", type=float, default=10.0)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    index_path = SYNTH / "index.json"
    if not index_path.exists():
        raise SystemExit("нет data/synthetic/index.json, сначала запусти main.py synthetic")
    items = json.loads(index_path.read_text(encoding="utf-8"))["items"][: args.limit]
    if not items:
        raise SystemExit("в индексе нет кадров")

    first = None
    for item in items:
        first = imread(SYNTH / item["frame"])
        if first is not None:
            break
    if first is None:
        raise SystemExit("не читается ни один кадр")
    height, width = first.shape[:2]

    args.out.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(args.out), cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (width, height))
    written = 0
    for item in items:
        frame = imread(SYNTH / item["frame"])
        if frame is None:
            continue
        if frame.shape[:2] != (height, width):
            frame = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
        writer.write(frame)
        written += 1
    writer.release()
    if written == 0:
        raise SystemExit("не удалось записать ни один кадр")

    print(json.dumps({
        "out": str(args.out),
        "frames": written,
        "fps": args.fps,
        "size": [width, height],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
