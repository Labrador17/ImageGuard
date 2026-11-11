import cv2
import numpy as np

from detector import CopyMoveDetector


def textured_image(seed=7):
    rng = np.random.default_rng(seed)
    image = rng.integers(0, 256, (360, 480, 3), dtype=np.uint8)
    image = cv2.GaussianBlur(image, (3, 3), 0)
    cv2.putText(image, "IMAGEGUARD", (35, 100), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (250, 250, 250), 3)
    return image


def test_detects_copied_region():
    image = textured_image()
    image[210:310, 315:435] = image[35:135, 40:160]
    result = CopyMoveDetector(min_matches=6).analyze(image)
    assert result.manipulated
    assert result.match_count >= 6
    assert np.count_nonzero(result.mask) > 0


def test_handles_blank_image():
    image = np.full((300, 400, 3), 127, dtype=np.uint8)
    result = CopyMoveDetector().analyze(image)
    assert not result.manipulated
    assert result.match_count == 0
