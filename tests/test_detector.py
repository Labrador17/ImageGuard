import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

from detector import CopyMoveDetector, load_image, save_image

ROOT = Path(__file__).resolve().parent.parent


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


def test_detects_vertically_moved_region():
    # A copy moved straight down: the horizontal shift is close to 0, where a pair
    # and its reverse must still be grouped together.
    image = textured_image(seed=11)
    image[220:320, 182:302] = image[30:130, 180:300]
    result = CopyMoveDetector(min_matches=6).analyze(image)
    assert result.manipulated
    assert result.shift is not None and abs(result.shift[0]) <= 6


def test_untouched_image_is_clean():
    result = CopyMoveDetector().analyze(textured_image(seed=3))
    assert not result.manipulated


def test_transparent_background_is_ignored(tmp_path):
    rng = np.random.default_rng(5)
    rgba = np.zeros((360, 480, 4), dtype=np.uint8)
    rgba[100:260, 140:340, :3] = rng.integers(0, 256, (160, 200, 3), dtype=np.uint8)
    rgba[100:260, 140:340, 3] = 255
    path = tmp_path / "cutout.png"
    assert cv2.imwrite(str(path), rgba)

    image, valid_mask = load_image(path)
    assert image.shape == (360, 480, 3)
    assert valid_mask is not None
    assert valid_mask[0, 0] == 0 and valid_mask[150, 200] == 255
    assert (image[0, 0] == 255).all()  # transparent pixels become white
    assert not CopyMoveDetector().analyze(image, valid_mask).manipulated


def test_load_image_errors(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_image(tmp_path / "missing.png")
    bad = tmp_path / "not_an_image.png"
    bad.write_text("hello")
    with pytest.raises(ValueError):
        load_image(bad)


def test_cli_writes_marked_image(tmp_path):
    source = tmp_path / "input image.png"  # space in the name, output without extension
    image = textured_image()
    image[210:310, 315:435] = image[35:135, 40:160]
    save_image(source, image)
    output = tmp_path / "out" / "result"
    proc = subprocess.run([sys.executable, str(ROOT / "app.py"), str(source), "-o", str(output)],
                          capture_output=True, text=True, cwd=tmp_path)
    assert proc.returncode == 0, proc.stderr
    assert "Manipulation suspected: yes" in proc.stdout
    assert (tmp_path / "out" / "result.png").is_file()


def test_cli_reports_missing_file(tmp_path):
    proc = subprocess.run([sys.executable, str(ROOT / "app.py"), str(tmp_path / "nope.jpg")],
                          capture_output=True, text=True, cwd=tmp_path)
    assert proc.returncode == 1
    assert "File not found" in proc.stderr
    assert "Traceback" not in proc.stderr


def test_demo_image_is_flagged():
    image, valid_mask = load_image(ROOT / "demo_manipulated.png")
    assert CopyMoveDetector().analyze(image, valid_mask).manipulated


def copied_area_f1(mask, boxes):
    truth = np.zeros(mask.shape, bool)
    for y0, y1, x0, x1 in boxes:
        truth[y0:y1, x0:x1] = True
    found = mask > 0
    overlap = np.count_nonzero(found & truth)
    return 2 * overlap / (np.count_nonzero(found) + np.count_nonzero(truth))


def test_outline_follows_copied_area():
    image = textured_image()
    image[210:310, 315:435] = image[35:135, 40:160]
    result = CopyMoveDetector().analyze(image)
    assert result.manipulated
    assert copied_area_f1(result.mask, [(35, 135, 40, 160), (210, 310, 315, 435)]) > 0.85


def test_detects_mirrored_copy():
    image = textured_image(seed=21)
    image[220:320, 300:420] = cv2.flip(image[40:140, 60:180], 1)
    result = CopyMoveDetector().analyze(image)
    assert result.manipulated
    assert result.regions[0].mirrored


def test_detects_rotated_copy():
    image = textured_image(seed=22)
    image[220:330, 320:430] = cv2.rotate(image[30:140, 40:150], cv2.ROTATE_90_CLOCKWISE)
    result = CopyMoveDetector().analyze(image)
    assert result.manipulated
    assert abs(abs(result.regions[0].rotation) - 90) < 3
    assert not result.regions[0].mirrored


def test_detects_blurred_copy():
    image = textured_image(seed=23)
    image[220:320, 320:440] = cv2.GaussianBlur(image[40:140, 40:160], (5, 5), 1.0)
    assert CopyMoveDetector().analyze(image).manipulated


def test_reports_each_copied_region():
    image = textured_image(seed=24)
    image[230:310, 380:460] = image[20:100, 20:100]        # copy 1
    image[240:320, 150:230] = cv2.flip(image[20:100, 250:330], 1)  # copy 2, mirrored
    result = CopyMoveDetector().analyze(image)
    assert result.manipulated
    assert len(result.regions) == 2
    assert sorted(r.mirrored for r in result.regions) == [False, True]


def test_symmetric_object_is_not_flagged():
    # A mirror-symmetric object (like a face or a building front) maps onto
    # itself when mirrored; that is natural symmetry, not a pasted copy.
    image = textured_image(seed=25)
    image[100:260, 240:340] = cv2.flip(image[100:260, 140:240], 1)
    assert not CopyMoveDetector().analyze(image).manipulated


def test_describe_edits():
    from app import describe_edits
    from detector import CopyRegion

    plain = CopyRegion((0, 0, 1, 1), (5, 5, 1, 1), (5, 5), 0.0, 1.0, False, 10)
    edited = CopyRegion((0, 0, 1, 1), (5, 5, 1, 1), (5, 5), -15.2, 1.2, True, 10)
    assert describe_edits(plain) == "Moved only"
    assert describe_edits(edited) == "Mirrored, rotated 15°, scaled 1.20×"
