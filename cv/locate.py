from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from cv.deskew import estimate_skew, rotate
from cv.io_utils import imread

PANEL_SIZE = (779, 323)
DISPLAY_QUAD = np.float32([[132, 50], [582, 50], [582, 176], [132, 176]])


@dataclass
class PanelLocation:
    homography: np.ndarray | None
    inliers: int = 0
    matches: int = 0
    confidence: float = 0.0
    ok: bool = False
    corners: np.ndarray | None = None
    notes: dict = field(default_factory=dict)
    deskewed: bool = False
    skew_angle: float = 0.0


class PanelLocator:
    def __init__(self, reference: str | Path, max_features: int = 4000) -> None:
        image = imread(reference)
        if image is None:
            raise FileNotFoundError(reference)
        if (image.shape[1], image.shape[0]) != PANEL_SIZE:
            image = cv2.resize(image, PANEL_SIZE, interpolation=cv2.INTER_AREA)
        self.reference = image
        self.orb = cv2.ORB_create(nfeatures=max_features, fastThreshold=12)
        self.keypoints, self.descriptors = self.orb.detectAndCompute(self._gray(image), None)
        if self.descriptors is None:
            raise RuntimeError("reference has no features")
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)

    @staticmethod
    def _gray(image: np.ndarray) -> np.ndarray:
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    def locate(self, frame: np.ndarray, min_inliers: int = 18, ratio: float = 0.78) -> PanelLocation:
        primary = self._locate_raw(frame, min_inliers, ratio)
        if primary.ok:
            return primary

        angle, lines = estimate_skew(frame)
        primary.notes["skew_angle"] = round(angle, 2)
        primary.notes["skew_lines"] = lines
        if lines < 6 or abs(angle) < 1.0:
            return primary

        rotated, matrix = rotate(frame, angle)
        retry = self._locate_raw(rotated, min_inliers, ratio)
        retry.notes.update({"skew_angle": round(angle, 2), "skew_lines": lines, "deskew_retry": True})
        if not retry.ok or retry.homography is None:
            primary.notes["deskew_retry"] = "failed"
            return primary

        # H переводит повёрнутый кадр в эталон. Умножение на матрицу поворота
        # возвращает гомографию в координаты исходного кадра.
        retry.homography = retry.homography @ matrix
        retry.corners = self._panel_corners(retry.homography)
        retry.deskewed = True
        retry.skew_angle = round(angle, 2)
        return retry

    def _locate_raw(self, frame: np.ndarray, min_inliers: int, ratio: float) -> PanelLocation:
        gray = self._gray(frame)
        keypoints, descriptors = self.orb.detectAndCompute(gray, None)
        if descriptors is None or len(descriptors) < 8:
            return PanelLocation(homography=None, notes={"reason": "no_features"})

        raw = self.matcher.knnMatch(descriptors, self.descriptors, k=2)
        good = []
        for pair in raw:
            if len(pair) < 2:
                continue
            first, second = pair
            if first.distance < ratio * second.distance:
                good.append(first)
        if len(good) < 4:
            return PanelLocation(homography=None, matches=len(good), notes={"reason": "few_matches"})

        src = np.float32([keypoints[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
        dst = np.float32([self.keypoints[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
        homography, mask = cv2.findHomography(src, dst, cv2.USAC_MAGSAC, 3.0, maxIters=3000, confidence=0.999)
        if homography is None:
            return PanelLocation(homography=None, matches=len(good), notes={"reason": "no_homography"})

        inliers = int(mask.sum()) if mask is not None else 0
        confidence = min(1.0, inliers / max(1, len(good)) * 0.6 + min(inliers, 60) / 60 * 0.4)
        corners = self._panel_corners(homography)
        return PanelLocation(
            homography=homography,
            inliers=inliers,
            matches=len(good),
            confidence=confidence,
            ok=inliers >= min_inliers,
            corners=corners,
            notes={"ratio": ratio},
        )

    @staticmethod
    def _panel_corners(homography: np.ndarray) -> np.ndarray:
        inverse = np.linalg.inv(homography)
        return cv2.perspectiveTransform(
            np.float32([[0, 0], [PANEL_SIZE[0], 0], [PANEL_SIZE[0], PANEL_SIZE[1]], [0, PANEL_SIZE[1]]]).reshape(-1, 1, 2),
            inverse,
        ).reshape(-1, 2)

    def warp_panel(self, frame: np.ndarray, homography: np.ndarray) -> np.ndarray:
        return cv2.warpPerspective(frame, homography, PANEL_SIZE, flags=cv2.INTER_LINEAR)

    def warp_display(self, frame: np.ndarray, homography: np.ndarray, size: tuple[int, int] = (450, 126)) -> np.ndarray:
        matrix = cv2.getPerspectiveTransform(DISPLAY_QUAD, np.float32([[0, 0], [size[0], 0], [size[0], size[1]], [0, size[1]]]))
        return cv2.warpPerspective(frame, matrix @ homography, size, flags=cv2.INTER_CUBIC)


def locate_in_file(reference: str | Path, frame_path: str | Path) -> tuple[PanelLocation, np.ndarray]:
    locator = PanelLocator(reference)
    frame = imread(frame_path)
    if frame is None:
        raise FileNotFoundError(frame_path)
    result = locator.locate(frame)
    return result, frame
