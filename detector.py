"""Copy-move manipulation detection for ImageGuard."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np


@dataclass
class CopyRegion:
    """One copied area. Coordinates are in pixels of the analyzed image.

    Which of the two areas is the original cannot be told from the pixels alone;
    ``source_box`` is simply the first of the pair.
    """

    source_box: tuple[int, int, int, int]  # x, y, width, height
    copy_box: tuple[int, int, int, int]
    shift: tuple[int, int]  # centre of copy minus centre of source
    rotation: float         # degrees
    scale: float
    mirrored: bool
    matches: int


@dataclass
class DetectionResult:
    manipulated: bool
    confidence: float
    match_count: int
    shift: tuple[int, int] | None
    message: str
    annotated: np.ndarray
    mask: np.ndarray
    regions: list[CopyRegion] = field(default_factory=list)


def load_image(path: str | Path) -> tuple[np.ndarray, np.ndarray | None]:
    """Read an image from disk as 8-bit BGR plus an optional opacity mask.

    The file is decoded from bytes so that paths containing non-ASCII characters
    work on Windows (``cv2.imread`` cannot open them). Transparent pixels are
    composited onto white and reported in the returned mask so the detector can
    ignore them; otherwise large transparent areas would all decode to the same
    colour and could be reported as duplicated content.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"File not found: {path}")
    data = np.fromfile(str(path), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_UNCHANGED) if data.size else None
    if image is None:
        raise ValueError(f"{path.name} could not be read as an image.")

    if image.dtype != np.uint8:
        # 16-bit or floating-point images: scale into the 8-bit range.
        image = cv2.normalize(image, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    alpha_mask = None
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    elif image.shape[2] == 4:
        alpha = image[:, :, 3].astype(np.float32) / 255.0
        bgr = image[:, :, :3].astype(np.float32)
        white = np.full_like(bgr, 255.0)
        image = (bgr * alpha[..., None] + white * (1.0 - alpha[..., None])).astype(np.uint8)
        if np.any(alpha < 1.0):
            alpha_mask = np.where(alpha > 0.5, 255, 0).astype(np.uint8)
    return image, alpha_mask


def save_image(path: str | Path, image: np.ndarray) -> Path:
    """Write an image (PNG if no extension is given) and return the saved path.

    Encoding to bytes first supports non-ASCII paths on Windows.
    """
    path = Path(path)
    if not path.suffix:
        path = path.with_suffix(".png")
    try:
        ok, encoded = cv2.imencode(path.suffix.lower(), image)
    except cv2.error:
        ok = False
    if not ok:
        raise OSError(f"Cannot save as '{path.suffix}'. Use .png, .jpg, .bmp or .tif.")
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded.tofile(str(path))
    return path


@dataclass
class _Candidate:
    """A geometrically verified copy: ``matrix`` maps source points onto the copy."""

    matrix: np.ndarray  # 2x3 affine, working-resolution coordinates
    src: np.ndarray     # inlier source points (N, 2)
    dst: np.ndarray     # matching copy points (N, 2)
    mirrored: bool


def _root_sift(descriptors: np.ndarray) -> np.ndarray:
    """RootSIFT: compare descriptors with the Hellinger kernel (more reliable matches)."""
    descriptors = descriptors.astype(np.float32)
    descriptors /= descriptors.sum(axis=1, keepdims=True) + 1e-7
    return np.sqrt(descriptors)


def _hull_mask(points: np.ndarray, shape: tuple[int, int], grow: int = 0) -> np.ndarray:
    mask = np.zeros(shape, dtype=np.uint8)
    hull = cv2.convexHull(np.round(points).astype(np.int32))
    cv2.fillConvexPoly(mask, hull, 255)
    if grow > 0:
        mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * grow + 1, 2 * grow + 1)))
    return mask


def _fill_holes(mask: np.ndarray) -> np.ndarray:
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(mask)
    cv2.drawContours(filled, contours, -1, 255, thickness=cv2.FILLED)
    return filled


class CopyMoveDetector:
    """Detect regions that were copied and pasted elsewhere in the same image.

    1. Keypoints are found with SIFT using a low contrast threshold on a
       contrast-stretched copy of the image, then spread over a grid so
       low-texture areas still get their share. The stretch is the same for the
       whole image, so a copy and its source still produce the same keypoints.
    2. Every keypoint is matched against all others (and against a mirrored copy
       of the image, to catch flipped pastes) with the generalized 2NN test.
    3. Matches are grouped by fitting a similarity transform (shift, rotation,
       uniform scale, optional mirror) with RANSAC. Each group with enough
       inliers that is not explained by natural symmetry becomes a region.
    4. The copy is aligned onto its source with that transform and compared
       pixel by pixel, which gives the outline of the copied area.
    """

    def __init__(self, max_features: int = 8000, ratio: float = 0.6, min_matches: int = 8,
                 min_separation: float = 18.0, max_side: int = 1600, max_regions: int = 5,
                 detect_mirrored: bool = True, contrast_threshold: float = 0.003) -> None:
        self.max_features = max_features
        self.ratio = ratio
        self.min_matches = min_matches
        self.min_separation = min_separation
        self.max_side = max_side
        self.max_regions = max_regions
        self.detect_mirrored = detect_mirrored
        self.contrast_threshold = contrast_threshold

    # ------------------------------------------------------------------ API
    def analyze(self, image: np.ndarray, valid_mask: np.ndarray | None = None) -> DetectionResult:
        """Analyze a BGR image.

        ``valid_mask`` (optional, same height/width, non-zero = analyze) limits
        the analysis, e.g. to the opaque part of a transparent PNG.
        """
        image = self._prepare(image)
        height, width = image.shape[:2]
        scale = min(1.0, self.max_side / max(height, width))
        work = image if scale == 1.0 else cv2.resize(image, None, fx=scale, fy=scale,
                                                     interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY)
        mask = None
        if valid_mask is not None:
            mask = cv2.resize(valid_mask, (gray.shape[1], gray.shape[0]), interpolation=cv2.INTER_NEAREST)
            mask = np.where(mask > 0, 255, 0).astype(np.uint8)

        points, descriptors, mirrored_descriptors = self._features(gray, mask)
        if len(points) < self.min_matches * 2:
            return self._clean(image, "Not enough visual detail to examine reliably.")

        pairs = self._match(points, descriptors, descriptors, same_image=True)
        mirror_pairs = (self._match(points, descriptors, mirrored_descriptors, same_image=False)
                        if mirrored_descriptors is not None else np.empty((0, 2), int))
        candidates, best_count = self._verify(points, pairs, mirror_pairs, gray.shape)
        if not candidates:
            return self._clean(image, "No convincing duplicated region was found.", best_count)

        regions, full_mask, outlines = [], np.zeros((height, width), np.uint8), []
        for candidate in candidates:
            src_mask, dst_mask = self._outline(gray, candidate, mask)
            if scale != 1.0:
                src_mask = self._upscale(src_mask, (width, height))
                dst_mask = self._upscale(dst_mask, (width, height))
            full_mask |= src_mask | dst_mask
            outlines.append((src_mask, dst_mask))
            regions.append(self._describe(candidate, src_mask, dst_mask, scale))

        annotated = self._annotate(image, full_mask, outlines)
        count = sum(region.matches for region in regions)
        strongest = max(region.matches for region in regions)
        confidence = float(min(99.0, 45.0 + strongest * 3.5))
        noun = "region" if len(regions) == 1 else "regions"
        message = (f"Possible copy-move manipulation detected: {len(regions)} copied {noun} "
                   f"({count} consistent matches).")
        return DetectionResult(True, confidence, count, regions[0].shift, message, annotated, full_mask,
                               regions)

    # ------------------------------------------------------------- stages
    @staticmethod
    def _prepare(image: np.ndarray) -> np.ndarray:
        if image is None or image.size == 0:
            raise ValueError("The selected file is not a readable image.")
        if image.dtype != np.uint8:
            image = cv2.normalize(image, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        if image.ndim == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        elif image.shape[2] == 4:
            image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
        return image

    def _features(self, gray: np.ndarray, mask: np.ndarray | None):
        # Stretch contrast over the full range and use a low SIFT contrast threshold
        # so faint structure in flat areas (sky, walls) still yields keypoints. A
        # local method such as CLAHE is avoided on purpose: it treats each tile
        # differently, so a copy would no longer look like its source.
        enhanced = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX)
        sift = cv2.SIFT_create(nfeatures=0, contrastThreshold=self.contrast_threshold, edgeThreshold=12)
        keypoints = self._spread(sift.detect(enhanced, mask), gray.shape)
        if len(keypoints) < 2:
            return np.empty((0, 2), np.float32), None, None
        keypoints, descriptors = sift.compute(enhanced, keypoints)
        if descriptors is None:
            return np.empty((0, 2), np.float32), None, None
        points = np.float32([kp.pt for kp in keypoints])

        mirrored = None
        if self.detect_mirrored:
            # Describe each keypoint's mirror image: flip the picture and mirror the
            # keypoint's position and orientation to match.
            flipped = cv2.flip(enhanced, 1)
            width = gray.shape[1]
            mirror_kps = [cv2.KeyPoint(width - 1 - kp.pt[0], kp.pt[1], kp.size, (180.0 - kp.angle) % 360.0,
                                       kp.response, kp.octave, kp.class_id) for kp in keypoints]
            mirror_kps, mirror_desc = sift.compute(flipped, mirror_kps)
            if mirror_desc is not None and len(mirror_kps) == len(keypoints):
                mirrored = _root_sift(mirror_desc)
        return points, _root_sift(descriptors), mirrored

    def _spread(self, keypoints, shape: tuple[int, int]):
        """Keep the strongest keypoints per grid cell so detail is sampled everywhere."""
        if len(keypoints) <= self.max_features:
            return list(keypoints)
        height, width = shape
        cell = max(24, int(np.sqrt(height * width / 64)))
        columns = (width + cell - 1) // cell
        cells: dict[int, list] = {}
        for kp in keypoints:
            cells.setdefault(int(kp.pt[1] // cell) * columns + int(kp.pt[0] // cell), []).append(kp)
        per_cell = max(4, self.max_features // max(len(cells), 1))
        kept = []
        for members in cells.values():
            members.sort(key=lambda kp: kp.response, reverse=True)
            kept.extend(members[:per_cell])
        kept.sort(key=lambda kp: kp.response, reverse=True)
        return kept[: self.max_features]

    def _match(self, points, query, train, same_image: bool) -> np.ndarray:
        """Generalized 2NN matching: accept neighbours while each is clearly closer
        than the next, so a region copied several times yields several matches."""
        k = min(8, len(train))
        if k < 3:
            return np.empty((0, 2), int)
        knn = cv2.BFMatcher(cv2.NORM_L2).knnMatch(query, train, k=k)
        pairs = []
        min_sep_sq = self.min_separation ** 2
        for row in knn:
            if not row:
                continue
            origin = points[row[0].queryIdx]
            # Ignore the point itself and neighbours at (nearly) the same place.
            row = [m for m in row if float(((points[m.trainIdx] - origin) ** 2).sum()) >= min_sep_sq]
            for current, following in zip(row, row[1:]):
                if current.distance >= self.ratio * following.distance:
                    break
                pairs.append((current.queryIdx, current.trainIdx))
        if not pairs:
            return np.empty((0, 2), int)
        pairs = np.array(pairs, dtype=int)
        if same_image:  # (a, b) and (b, a) are the same evidence
            pairs = np.unique(np.sort(pairs, axis=1), axis=0)
        else:
            pairs = np.unique(pairs, axis=0)
        return pairs

    def _verify(self, points, pairs, mirror_pairs, shape) -> tuple[list[_Candidate], int]:
        """Fit transforms with RANSAC and keep the groups that look like real copies."""
        groups = []
        for pair_set, mirrored in ((pairs, False), (mirror_pairs, True)):
            if len(pair_set):
                # Use both directions; RANSAC picks the one consistent with a copy.
                src = np.vstack([points[pair_set[:, 0]], points[pair_set[:, 1]]])
                dst = np.vstack([points[pair_set[:, 1]], points[pair_set[:, 0]]])
                ids = np.concatenate([np.arange(len(pair_set))] * 2)
                groups.append({"src": src, "dst": dst, "ids": ids, "alive": np.ones(len(pair_set), bool),
                               "mirrored": mirrored})

        found: list[_Candidate] = []
        best_count = 0
        threshold = max(3.0, 0.004 * max(shape))
        for _ in range(self.max_regions * 4):
            if len(found) >= self.max_regions:
                break
            best = None
            for group in groups:
                active = group["alive"][group["ids"]]
                if active.sum() < 2 * self.min_matches:
                    continue
                result = self._fit(group["src"][active], group["dst"][active], group["mirrored"], threshold)
                if result is None:
                    continue
                matrix, inliers = result
                index = np.flatnonzero(active)[inliers]
                count = self._unique_count(group["src"][index], group["dst"][index])
                if best is None or count > best[1]:
                    best = (group, count, matrix, index)
            if best is None:
                break
            group, count, matrix, index = best
            group["alive"][group["ids"][index]] = False  # retire these matches either way
            best_count = max(best_count, count)
            needed = self.min_matches + (4 if group["mirrored"] else 0)
            if count < needed:
                break  # the strongest remaining group is too weak; the rest are weaker
            candidate = _Candidate(matrix, group["src"][index], group["dst"][index], group["mirrored"])
            if self._plausible(candidate, shape):
                found.append(candidate)
        return found, best_count

    @staticmethod
    def _fit(src, dst, mirrored: bool, threshold: float):
        # A similarity transform cannot represent a mirror image, so fit against
        # x-flipped copy positions and flip the result back.
        flip = np.array([[-1.0, 0.0], [0.0, 1.0]])
        target = dst * np.array([-1.0, 1.0]) if mirrored else dst
        matrix, inliers = cv2.estimateAffinePartial2D(
            src.astype(np.float32), target.astype(np.float32), method=cv2.RANSAC,
            ransacReprojThreshold=threshold, maxIters=4000, confidence=0.995, refineIters=10)
        if matrix is None or inliers is None:
            return None
        if mirrored:
            matrix = flip @ matrix  # dst = flip(similarity(src))
        return matrix, inliers.ravel().astype(bool)

    @staticmethod
    def _unique_count(src, dst) -> int:
        keys = np.round(np.hstack([src, dst]) / 4).astype(int)
        return len(np.unique(keys, axis=0))

    def _plausible(self, candidate: _Candidate, shape) -> bool:
        """Reject transforms that describe natural structure rather than a paste."""
        linear = candidate.matrix[:, :2]
        scale = float(np.sqrt(abs(np.linalg.det(linear))))
        if not 0.5 <= scale <= 2.0:
            return False
        moved = np.linalg.norm(candidate.dst - candidate.src, axis=1)
        if np.median(moved) < 1.5 * self.min_separation:
            return False
        # Copy and source must be separate. Symmetric objects (faces, wheels,
        # building fronts) and periodic textures map onto themselves or onto an
        # adjacent area, which a real copy-move edit does not.
        src_area = cv2.contourArea(cv2.convexHull(candidate.src.astype(np.float32)))
        size = max(np.sqrt(max(src_area, 1.0)), 8.0)
        margin = int(round(size * (0.25 if candidate.mirrored else 0.1)))
        src_zone = _hull_mask(candidate.src, shape, grow=margin)
        dst_zone = _hull_mask(candidate.dst, shape)
        overlap = np.count_nonzero(src_zone & dst_zone)
        return overlap <= 0.05 * max(np.count_nonzero(dst_zone), 1)

    def _outline(self, gray, candidate: _Candidate, valid_mask):
        """Find the copied area by aligning the copy onto its source pixel by pixel."""
        height, width = gray.shape
        matrix = candidate.matrix.astype(np.float64)
        g = gray.astype(np.float32)
        # aligned(x) = gray(matrix @ x): the copy's pixel for each source pixel.
        aligned = cv2.warpAffine(g, matrix, (width, height), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                 borderMode=cv2.BORDER_CONSTANT, borderValue=-1)
        inside = aligned >= 0
        window = (9, 9)
        mu1, mu2 = cv2.blur(g, window), cv2.blur(aligned, window)
        var1 = cv2.blur(g * g, window) - mu1 * mu1
        var2 = cv2.blur(aligned * aligned, window) - mu2 * mu2
        cov = cv2.blur(g * aligned, window) - mu1 * mu2
        zncc = cov / np.sqrt(np.maximum(var1 * var2, 1e-6))
        mean_diff = cv2.blur(np.abs(g - aligned), window)
        textured = np.minimum(var1, var2) > 36.0
        similar = np.where(textured, zncc > 0.75, mean_diff < 10.0) & inside
        if valid_mask is not None:
            similar &= valid_mask > 0

        # Only keep similar pixels near the matched keypoints.
        src_area = cv2.contourArea(cv2.convexHull(candidate.src.astype(np.float32)))
        grow = int(max(12, 0.35 * np.sqrt(max(src_area, 1.0))))
        zone = _hull_mask(candidate.src, (height, width), grow=grow) > 0
        region = (similar & zone).astype(np.uint8) * 255
        region = cv2.morphologyEx(region, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        region = cv2.morphologyEx(region, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8), iterations=2)

        count, labels = cv2.connectedComponents(region)
        seeds = np.clip(np.round(candidate.src).astype(int), 0, [width - 1, height - 1])
        keep = set(labels[seeds[:, 1], seeds[:, 0]].tolist()) - {0}
        src_mask = np.isin(labels, list(keep)).astype(np.uint8) * 255 if keep else np.zeros_like(region)
        src_mask = _fill_holes(src_mask)

        hull = _hull_mask(candidate.src, (height, width), grow=8)
        if np.count_nonzero(src_mask) < 0.3 * np.count_nonzero(hull):
            src_mask = hull  # pixel comparison was inconclusive; fall back to the matched area
        dst_mask = cv2.warpAffine(src_mask, matrix, (width, height), flags=cv2.INTER_NEAREST)
        return src_mask, dst_mask

    @staticmethod
    def _upscale(mask: np.ndarray, size: tuple[int, int]) -> np.ndarray:
        resized = cv2.resize(mask, size, interpolation=cv2.INTER_LINEAR)
        return np.where(resized >= 128, 255, 0).astype(np.uint8)

    def _describe(self, candidate: _Candidate, src_mask, dst_mask, scale: float) -> CopyRegion:
        def box(mask):
            x, y, w, h = cv2.boundingRect(mask)
            return int(x), int(y), int(w), int(h)

        def centre(mask):
            ys, xs = np.nonzero(mask)
            return np.array([xs.mean(), ys.mean()]) if len(xs) else np.zeros(2)

        shift = centre(dst_mask) - centre(src_mask)
        linear = candidate.matrix[:, :2]
        if candidate.mirrored:  # remove the mirror to read off the rotation
            linear = np.array([[-1.0, 0.0], [0.0, 1.0]]) @ linear
        rotation = float(np.degrees(np.arctan2(linear[1, 0], linear[0, 0])))
        size = float(np.sqrt(abs(np.linalg.det(candidate.matrix[:, :2]))))
        return CopyRegion(
            source_box=box(src_mask), copy_box=box(dst_mask),
            shift=(int(round(shift[0])), int(round(shift[1]))),
            rotation=round(((rotation + 180.0) % 360.0) - 180.0, 1), scale=round(size, 2),
            mirrored=candidate.mirrored,
            matches=self._unique_count(candidate.src, candidate.dst))

    @staticmethod
    def _annotate(image, full_mask, outlines) -> np.ndarray:
        overlay = image.copy()
        overlay[full_mask > 0] = (0, 0, 255)
        annotated = cv2.addWeighted(image, 0.65, overlay, 0.35, 0)
        thickness = max(2, round(max(image.shape[:2]) / 400))
        font_scale = max(0.5, max(image.shape[:2]) / 1200)
        for number, (src_mask, dst_mask) in enumerate(outlines, start=1):
            for mask in (src_mask, dst_mask):
                contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(annotated, contours, -1, (0, 255, 255), thickness, cv2.LINE_AA)
                if len(outlines) > 1 and contours:
                    x, y, _, _ = cv2.boundingRect(np.vstack(contours))
                    label = str(number)
                    (tw, th), base = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
                    cv2.rectangle(annotated, (x, y), (x + tw + 8, y + th + base + 6), (0, 255, 255), -1)
                    cv2.putText(annotated, label, (x + 4, y + th + 3), cv2.FONT_HERSHEY_SIMPLEX, font_scale,
                                (0, 0, 0), thickness, cv2.LINE_AA)
        return annotated

    @staticmethod
    def _clean(image: np.ndarray, message: str, count: int = 0) -> DetectionResult:
        empty = np.zeros(image.shape[:2], dtype=np.uint8)
        return DetectionResult(False, 0.0, count, None, message, image.copy(), empty)


def analyze_file(input_path: str | Path, output_path: str | Path) -> DetectionResult:
    image, valid_mask = load_image(input_path)
    result = CopyMoveDetector().analyze(image, valid_mask)
    save_image(output_path, result.annotated)
    return result
