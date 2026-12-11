"""Запуск этапов проекта."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PY = sys.executable
DATA = ROOT / "data"
REPORTS = DATA / "reports"

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
os.environ.setdefault("PYTHONUTF8", "1")


def line(title: str) -> None:
    print()
    print("=" * 64)
    print(title)
    print("=" * 64)


def run(script: str, *args: str) -> int:
    command = [PY, str(ROOT / script), *args]
    print("$", " ".join(str(part) for part in command))
    completed = subprocess.run(command, cwd=ROOT)
    if completed.returncode != 0:
        print(f"Этап завершился с кодом {completed.returncode}")
    return completed.returncode


def check() -> int:
    line("Проверка окружения")
    print(f"Python: {sys.version.split()[0]}")
    print(f"Интерпретатор: {PY}")
    print(f"Корень проекта: {ROOT}")

    problems = 0
    try:
        import cv2
        import numpy
    except Exception as error:  # noqa: BLE001
        print(f"Зависимости не установлены: {error}")
        print("Запусти: python -m pip install -r requirements.txt")
        problems += 1
    else:
        print(f"OpenCV: {cv2.__version__}")
        print(f"NumPy: {numpy.__version__}")

    required = [
        ROOT / "data" / "raw" / "pdf" / "image001.jpg",
        ROOT / "config" / "panel_pu13.json",
        ROOT / "config" / "program_gk8.json",
        ROOT / "ui" / "prototype.html",
    ]
    for path in required:
        mark = "ok" if path.exists() else "нет"
        print(f"[{mark}] {path.relative_to(ROOT)}")
        if not path.exists():
            problems += 1

    if (ROOT / "data" / "manifest.json").exists():
        manifest = json.loads((ROOT / "data" / "manifest.json").read_text(encoding="utf-8"))
        print(f"manifest: {manifest['count']} изображений")
    else:
        print("manifest: ещё не собран")

    index_path = DATA / "synthetic" / "index.json"
    if index_path.exists():
        index = json.loads(index_path.read_text(encoding="utf-8"))
        print(f"синтетика: {index['count']} кадров")
    else:
        print("синтетика: ещё не сгенерирована")

    return 1 if problems else 0


def prepare() -> int:
    line("Этап 1. Список изображений")
    return run("scripts/build_manifest.py")


def synthetic(count: int, seed: int) -> int:
    line("Этап 2. Синтетические кадры")
    return run("scripts/make_synthetic.py", "--count", str(count), "--seed", str(seed))


def evaluate() -> int:
    line("Этап 3. Оценка поиска панели")
    code = run("scripts/eval_locate.py")
    report = REPORTS / "locate.json"
    if code == 0 and report.exists():
        summary = json.loads(report.read_text(encoding="utf-8"))
        print()
        print(f"Кадров: {summary['frames']}")
        print(f"Панель найдена: {summary['located']} ({summary['success_rate']}%)")
        print(f"Ошибка углов: {summary['corner_error_px_mean']} px в среднем, "
              f"{summary['corner_error_px_p95']} px на 95-м процентиле")
        print(f"Время кадра: {summary['time_ms_mean']} мс")
        print(f"Поворот перед повторным поиском: {summary.get('deskewed', 0)} кадров")
    return code


def locate(image: Path) -> int:
    line(f"Разбор кадра: {image.name}")
    return run("scripts/run_locate.py", str(image), "--out", str(ROOT / "data" / "out"))


def video(source: str, limit: int, every: int) -> int:
    line(f"Разбор видео: {source}")
    return run("scripts/run_video.py", source, "--limit", str(limit), "--every", str(every))


def demo(limit: int, fps: float) -> int:
    line("Сборка демонстрационного видео")
    return run("scripts/make_demo_video.py", "--limit", str(limit), "--fps", str(fps))


def all_stages(count: int, seed: int) -> int:
    steps = [
        ("prepare", lambda: prepare()),
        ("synthetic", lambda: synthetic(count, seed)),
        ("evaluate", lambda: evaluate()),
        ("demo", lambda: demo(80, 10.0)),
    ]
    for name, step in steps:
        code = step()
        if code != 0:
            print(f"Остановились на этапе {name}.")
            return code
    line("Готово")
    print("Отчёт: data/reports/locate.json")
    print("Результаты разбора: data/out")
    print("Видео для проверки: data/out/demo_pu13.mp4")
    return 0


def main() -> int:
    os.chdir(ROOT)
    parser = argparse.ArgumentParser(description="ПУ-13: последовательный запуск этапов")
    sub = parser.add_subparsers(dest="command")

    sub.add_parser("check", help="проверить окружение и файлы")
    sub.add_parser("prepare", help="собрать manifest из data/raw/pdf")

    p_syn = sub.add_parser("synthetic", help="сгенерировать синтетические кадры")
    p_syn.add_argument("--count", type=int, default=10, help="кадров на каждый экран")
    p_syn.add_argument("--seed", type=int, default=13)

    sub.add_parser("evaluate", help="оценить точность поиска панели")

    p_loc = sub.add_parser("locate", help="разобрать один кадр")
    p_loc.add_argument("image", type=Path)

    p_vid = sub.add_parser("video", help="разобрать видеофайл или камеру")
    p_vid.add_argument("source", help="0 для камеры или путь к видео")
    p_vid.add_argument("--limit", type=int, default=0)
    p_vid.add_argument("--every", type=int, default=1)

    p_demo = sub.add_parser("demo", help="собрать видео из синтетических кадров")
    p_demo.add_argument("--limit", type=int, default=80)
    p_demo.add_argument("--fps", type=float, default=10.0)

    p_all = sub.add_parser("all", help="пройти все этапы подряд")
    p_all.add_argument("--count", type=int, default=10)
    p_all.add_argument("--seed", type=int, default=13)

    args = parser.parse_args()
    if args.command == "check":
        return check()
    if args.command == "prepare":
        return prepare()
    if args.command == "synthetic":
        return synthetic(args.count, args.seed)
    if args.command == "evaluate":
        return evaluate()
    if args.command == "locate":
        return locate(args.image)
    if args.command == "video":
        return video(args.source, args.limit, args.every)
    if args.command == "demo":
        return demo(args.limit, args.fps)
    if args.command == "all":
        return all_stages(args.count, args.seed)

    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
