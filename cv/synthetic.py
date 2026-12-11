from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from cv.io_utils import imread, imwrite

PANEL_SIZE = (779, 323)
DISPLAY_QUAD = np.float32([[132, 50], [582, 50], [582, 176], [132, 176]])
FRAME_SIZE = (960, 540)


@dataclass
class SyntheticFrame:
    image: np.ndarray
    panel_quad: np.ndarray
    indicator_quad: np.ndarray
    homography: np.ndarray
    screen: str
    params: dict


def compose_panel(panel: np.ndarray, screen: np.ndarray) -> np.ndarray:
    src = np.float32([[0, 0], [screen.shape[1], 0], [screen.shape[1], screen.shape[0]], [0, screen.shape[0]]])
    matrix = cv2.getPerspectiveTransform(src, DISPLAY_QUAD)
    warped = cv2.warpPerspective(screen, matrix, PANEL_SIZE, flags=cv2.INTER_LINEAR)
    mask = np.zeros((PANEL_SIZE[1], PANEL_SIZE[0]), dtype=np.uint8)
    cv2.fillConvexPoly(mask, DISPLAY_QUAD.astype(np.int32), 255)
    mask = cv2.erode(mask, np.ones((3, 3), np.uint8), iterations=1)
    mask = cv2.GaussianBlur(mask, (5, 5), 0).astype(np.float32) / 255.0
    mask = mask[..., None]
    return (warped * mask + panel * (1.0 - mask)).astype(np.uint8)


def _background(rng: np.random.Generator, size: tuple[int, int]) -> np.ndarray:
    width, height = size
    base = rng.integers(18, 45)
    gradient = np.linspace(0.55, 1.0, height)[:, None, None]
    image = np.ones((height, width, 3), dtype=np.float32) * base * gradient
    for _ in range(7):
        color = tuple(int(c) for c in rng.integers(15, 60, size=3))
        x1, x2 = sorted(rng.integers(0, width, size=2))
        y1, y2 = sorted(rng.integers(0, height, size=2))
        overlay = image.copy()
        cv2.rectangle(overlay, (int(x1), int(y1)), (int(x2), int(y2)), color, -1)
        alpha = float(rng.uniform(0.08, 0.22))
        image = image * (1 - alpha) + overlay * alpha
    noise = rng.normal(0, 5, image.shape)
    return np.clip(image + noise, 0, 255).astype(np.uint8)


def _dest_corners(rng: np.random.Generator, frame_size: tuple[int, int]) -> np.ndarray:
    width, height = frame_size
    panel_w, panel_h = PANEL_SIZE
    for _ in range(50):
        scale = float(rng.uniform(0.58, 0.86))
        angle = float(rng.uniform(-15, 15))
        center = (panel_w / 2, panel_h / 2)
        rotation = cv2.getRotationMatrix2D(center, angle, scale)
        corners = np.float32([[0, 0], [panel_w, 0], [panel_w, panel_h], [0, panel_h]])
        transformed = cv2.transform(corners.reshape(1, -1, 2), rotation).reshape(-1, 2)
        min_xy = transformed.min(axis=0)
        max_xy = transformed.max(axis=0)
        span = max_xy - min_xy
        if span[0] > width - 80 or span[1] > height - 80:
            continue
        tx = float(rng.uniform(40, width - 40 - span[0])) - min_xy[0]
        ty = float(rng.uniform(40, height - 40 - span[1])) - min_xy[1]
        transformed += np.float32([tx, ty])
        jitter = rng.normal(0, 6.0, size=(4, 2)).astype(np.float32)
        transformed += jitter
        if transformed.min() < 8 or transformed[:, 0].max() > width - 8 or transformed[:, 1].max() > height - 8:
            continue
        return transformed
    raise RuntimeError("failed to place panel")


def _apply_lighting(image: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    height, width = image.shape[:2]
    x = np.linspace(-1, 1, width)[None, :]
    y = np.linspace(-1, 1, height)[:, None]
    cx, cy = rng.uniform(-0.5, 0.5, size=2)
    radius = rng.uniform(1.0, 1.8)
    light = 1.0 + 0.18 * np.exp(-(((x - cx) ** 2 + (y - cy) ** 2) / (2 * radius**2)))
    image = np.clip(image.astype(np.float32) * light[..., None], 0, 255).astype(np.uint8)

    if rng.random() < 0.55:
        overlay = image.copy()
        center = (int(rng.integers(0, width)), int(rng.integers(0, height)))
        axes = (int(rng.integers(40, 140)), int(rng.integers(20, 80)))
        angle = float(rng.uniform(0, 180))
        cv2.ellipse(overlay, center, axes, angle, 0, 360, (235, 245, 240), -1)
        overlay = cv2.GaussianBlur(overlay, (0, 0), 18)
        image = cv2.addWeighted(image, 0.82, overlay, 0.18, 0)
    return image


def _scanlines(image: np.ndarray) -> np.ndarray:
    result = image.astype(np.float32)
    result[::3] *= 0.97
    return np.clip(result, 0, 255).astype(np.uint8)


def make_frame(panel: np.ndarray, screen: np.ndarray, screen_name: str, rng: np.random.Generator) -> SyntheticFrame:
    composed = compose_panel(panel, screen)
    dest = _dest_corners(rng, FRAME_SIZE)
    src = np.float32([[0, 0], [PANEL_SIZE[0], 0], [PANEL_SIZE[0], PANEL_SIZE[1]], [0, PANEL_SIZE[1]]])
    matrix = cv2.getPerspectiveTransform(src, dest)

    background = _background(rng, FRAME_SIZE)
    warped = cv2.warpPerspective(composed, matrix, FRAME_SIZE, flags=cv2.INTER_LINEAR)
    mask = np.zeros((FRAME_SIZE[1], FRAME_SIZE[0]), dtype=np.uint8)
    cv2.fillConvexPoly(mask, dest.astype(np.int32), 255)
    mask = cv2.GaussianBlur(mask, (5, 5), 0).astype(np.float32) / 255.0
    frame = (warped * mask[..., None] + background * (1 - mask[..., None])).astype(np.uint8)

    frame = _apply_lighting(frame, rng)
    frame = _scanlines(frame)

    sigma = float(rng.uniform(0.0, 1.1))
    if sigma > 0.05:
        frame = cv2.GaussianBlur(frame, (0, 0), sigma)
    noise = rng.normal(0, rng.uniform(1.5, 6.0), frame.shape)
    frame = np.clip(frame.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    indicator = cv2.perspectiveTransform(DISPLAY_QUAD.reshape(1, -1, 2), matrix).reshape(-1, 2)
    return SyntheticFrame(
        image=frame,
        panel_quad=dest,
        indicator_quad=indicator,
        homography=matrix,
        screen=screen_name,
        params={"blur": sigma, "angle_hint": None},
    )


def save_frame(item: SyntheticFrame, frame_path: Path, label_path: Path, quality: int = 88) -> None:
    imwrite(frame_path, item.image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    import json

    label = {
        "frame": frame_path.name,
        "screen": item.screen,
        "frame_size": list(FRAME_SIZE),
        "panel_quad": item.panel_quad.round(2).tolist(),
        "indicator_quad": item.indicator_quad.round(2).tolist(),
        "homography": item.homography.round(6).tolist(),
        "params": item.params,
    }
    label_path.write_text(json.dumps(label, ensure_ascii=False, indent=2), encoding="utf-8")
