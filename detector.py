"""Copy-move manipulation detection for ImageGuard."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass
class DetectionResult:
    manipulated: bool
    confidence: float
    match_count: int
    shift: tuple[int, int] | None
    message: str
    annotated: np.ndarray
    mask: np.ndarray


class CopyMoveDetector:
    """Detect regions copied and moved within one image using local features."""

    def __init__(self, max_features: int = 5000, ratio: float = 0.72,
                 min_matches: int = 8, min_separation: float = 18.0) -> None:
        self.max_features = max_features
        self.ratio = ratio
        self.min_matches = min_matches
        self.min_separation = min_separation

    def analyze(self, image: np.ndarray) -> DetectionResult:
        if image is None or image.size == 0:
            raise ValueError("The selected file is not a readable image.")
        if image.ndim == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        orb = cv2.ORB_create(nfeatures=self.max_features, fastThreshold=7)
        keypoints, descriptors = orb.detectAndCompute(gray, None)
        empty = np.zeros(gray.shape, dtype=np.uint8)
        if descriptors is None or len(keypoints) < self.min_matches * 2:
            return self._clean_result(image, empty, "Not enough visual detail to examine reliably.")

        matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
        pairs = matcher.knnMatch(descriptors, descriptors, k=3)
        candidates: list[tuple[int, int, float]] = []
        for neighbors in pairs:
            valid = [m for m in neighbors if m.queryIdx != m.trainIdx]
            if len(valid) < 2:
                continue
            first, second = valid[0], valid[1]
            p1 = np.array(keypoints[first.queryIdx].pt)
            p2 = np.array(keypoints[first.trainIdx].pt)
            if first.distance < self.ratio * second.distance and np.linalg.norm(p1 - p2) >= self.min_separation:
                candidates.append((first.queryIdx, first.trainIdx, first.distance))

        if not candidates:
            return self._clean_result(image, empty, "No convincing duplicated region was found.")

        # Similar copy operations share nearly the same displacement. Quantize the
        # displacement so small feature-location errors fall into the same group.
        clusters: dict[tuple[int, int], list[tuple[int, int, float]]] = {}
        for query, train, distance in candidates:
            a = np.array(keypoints[query].pt)
            b = np.array(keypoints[train].pt)
            shift = b - a
            if shift[0] < 0 or (abs(shift[0]) < 1 and shift[1] < 0):
                shift = -shift
                query, train = train, query
            bucket = tuple(np.round(shift / 6.0).astype(int))
            clusters.setdefault(bucket, []).append((query, train, distance))

        _, best = max(clusters.items(), key=lambda item: len(item[1]))
        # Deduplicate reciprocal/near-identical feature pairs.
        unique: list[tuple[int, int, float]] = []
        seen: set[tuple[int, int]] = set()
        for q, t, d in sorted(best, key=lambda item: item[2]):
            key = tuple(np.round(np.r_[keypoints[q].pt, keypoints[t].pt] / 4).astype(int))
            if key not in seen:
                seen.add(key)
                unique.append((q, t, d))

        count = len(unique)
        manipulated = count >= self.min_matches
        if not manipulated:
            return self._clean_result(image, empty, "No convincing duplicated region was found.", count)

        mask = np.zeros(gray.shape, dtype=np.uint8)
        sizes = []
        displacements = []
        for q, t, _ in unique:
            for index in (q, t):
                point = tuple(np.round(keypoints[index].pt).astype(int))
                radius = max(10, int(keypoints[index].size * 1.5))
                sizes.append(radius)
                cv2.circle(mask, point, radius, 255, -1)
            displacements.append(np.array(keypoints[t].pt) - np.array(keypoints[q].pt))
        kernel = np.ones((9, 9), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
        mask = cv2.dilate(mask, kernel, iterations=1)

        annotated = image.copy()
        overlay = annotated.copy()
        overlay[mask > 0] = (0, 0, 255)
        annotated = cv2.addWeighted(annotated, 0.65, overlay, 0.35, 0)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            if cv2.contourArea(contour) > 40:
                x, y, w, h = cv2.boundingRect(contour)
                cv2.rectangle(annotated, (x, y), (x + w, y + h), (0, 255, 255), 2)

        median_shift = np.median(np.vstack(displacements), axis=0).astype(int)
        confidence = float(min(99.0, 45.0 + count * 3.5))
        message = f"Possible copy-move manipulation detected ({count} consistent matches)."
        return DetectionResult(True, confidence, count, tuple(median_shift), message, annotated, mask)

    @staticmethod
    def _clean_result(image: np.ndarray, mask: np.ndarray, message: str,
                      count: int = 0) -> DetectionResult:
        return DetectionResult(False, 0.0, count, None, message, image.copy(), mask)


def analyze_file(input_path: str | Path, output_path: str | Path) -> DetectionResult:
    image = cv2.imread(str(input_path))
    result = CopyMoveDetector().analyze(image)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output_path), result.annotated):
        raise OSError(f"Could not save the result to {output_path}")
    return result
