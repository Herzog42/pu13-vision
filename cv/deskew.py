from __future__ import annotations

import cv2
import numpy as np


def estimate_skew(image: np.ndarray, max_angle: float = 20.0) -> tuple[float, int]:
    """Оценка наклона по длинным прямым краям.

    Возвращает угол в градусах и число линий, на которых он посчитан.
    Ноль линий означает, что оценка ненадёжна.
    """
    if image is None:
        return 0.0, 0
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 50, 150, apertureSize=3)

    height, width = gray.shape[:2]
    scale = max(height, width) / 960.0
    min_length = max(20, int(round(100 * scale)))
    threshold = max(25, int(round(100 * scale)))
    max_gap = max(4, int(round(10 * scale)))

    lines = cv2.HoughLinesP(
        edges,
        1,
        np.pi / 180,
        threshold=threshold,
        minLineLength=min_length,
        maxLineGap=max_gap,
    )
    if lines is None:
        return 0.0, 0

    angles = []
    for x1, y1, x2, y2 in lines.reshape(-1, 4):
        angle = float(np.degrees(np.arctan2(y2 - y1, x2 - x1)))
        if abs(angle) <= max_angle:
            angles.append(angle)

    if not angles:
        return 0.0, 0
    return float(np.median(angles)), len(angles)


def rotate(image: np.ndarray, angle: float) -> tuple[np.ndarray, np.ndarray]:
    """Поворот без обрезки. Возвращает кадр и матрицу 3x3 для пересчёта координат."""
    height, width = image.shape[:2]
    center = (width / 2, height / 2)
    matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
    cos = abs(matrix[0, 0])
    sin = abs(matrix[0, 1])

    new_width = int(height * sin + width * cos)
    new_height = int(height * cos + width * sin)

    matrix[0, 2] += new_width / 2 - center[0]
    matrix[1, 2] += new_height / 2 - center[1]

    rotated = cv2.warpAffine(
        image,
        matrix,
        (new_width, new_height),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )
    full = np.vstack([matrix, [0.0, 0.0, 1.0]])
    return rotated, full
