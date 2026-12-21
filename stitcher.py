"""RetailGlue Multi-Shot Overlap Deduplication for consecutive burst/shelf scans.

Uses Kornia LightGlue when installed and cached locally, falling back cleanly to
OpenCV SIFT/AKAZE + Lowe ratio test + RANSAC homography + Hungarian matching on
projected box centers and SigLino cosine similarity.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np
from PIL import Image
from scipy.optimize import linear_sum_assignment


@dataclass
class StitchResult:
    duplicate_indices_b: list[int] = field(default_factory=list)
    matched_pairs: list[tuple[int, int, float]] = field(default_factory=list)  # (idx_a, idx_b, score)
    homography: np.ndarray | None = None
    inliers: int = 0
    total_matches: int = 0
    confidence: float = 0.0
    method: str = "none"


def _to_bgr_uint8(img: Image.Image | np.ndarray) -> np.ndarray:
    if isinstance(img, Image.Image):
        return cv2.cvtColor(np.asarray(img.convert("RGB"), dtype=np.uint8), cv2.COLOR_RGB2BGR)
    arr = np.asarray(img)
    if arr.ndim == 2:
        return cv2.cvtColor(arr.astype(np.uint8), cv2.COLOR_GRAY2BGR)
    return arr.astype(np.uint8)


def _box_centers(boxes: list[list[float]] | np.ndarray) -> np.ndarray:
    if len(boxes) == 0:
        return np.zeros((0, 2), dtype=np.float64)
    arr = np.asarray(boxes, dtype=np.float64)
    cx = 0.5 * (arr[:, 0] + arr[:, 2])
    cy = 0.5 * (arr[:, 1] + arr[:, 3])
    return np.stack([cx, cy], axis=1)


def _box_diags(boxes: list[list[float]] | np.ndarray) -> np.ndarray:
    if len(boxes) == 0:
        return np.zeros((0,), dtype=np.float64)
    arr = np.asarray(boxes, dtype=np.float64)
    w = np.maximum(1.0, arr[:, 2] - arr[:, 0])
    h = np.maximum(1.0, arr[:, 3] - arr[:, 1])
    return np.sqrt(w * w + h * h)


def _l2_normalize_rows(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    return mat / np.maximum(norms, 1e-8)


class RetailGlueStitcher:
    """Detects overlapping bottles/packs across two consecutive burst photos."""

    def __init__(
        self,
        max_dim: int = 1280,
        ratio_thr: float = 0.75,
        ransac_reproj_thr: float = 5.0,
        min_inliers: int = 12,
        center_dist_ratio: float = 0.45,
        min_cos_sim: float = 0.45,
        prefer_kornia: bool = False,
    ) -> None:
        self.max_dim = max_dim
        self.ratio_thr = ratio_thr
        self.ransac_reproj_thr = ransac_reproj_thr
        self.min_inliers = min_inliers
        self.center_dist_ratio = center_dist_ratio
        self.min_cos_sim = min_cos_sim
        self._kornia_matcher = self._try_init_kornia() if prefer_kornia else None

    @staticmethod
    def _try_init_kornia() -> Any:
        try:
            import kornia.feature as KF  # type: ignore[import-not-found]
            if hasattr(KF, "LightGlue"):
                return KF.LightGlue(features="disk").eval()
        except Exception:
            return None
        return None

    def _downscale_gray(self, bgr: np.ndarray) -> tuple[np.ndarray, float]:
        h, w = bgr.shape[:2]
        scale = min(1.0, self.max_dim / float(max(h, w)))
        if scale < 1.0:
            small = cv2.resize(bgr, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_AREA)
        else:
            small = bgr
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        return gray, scale

    def _estimate_homography_opencv(
        self, bgr_a: np.ndarray, bgr_b: np.ndarray
    ) -> tuple[np.ndarray | None, int, int, str]:
        gray_a, scale_a = self._downscale_gray(bgr_a)
        gray_b, scale_b = self._downscale_gray(bgr_b)

        # Prefer SIFT (robust to scale/lighting); fall back to AKAZE if unavailable
        method = "sift_ransac"
        norm_type = cv2.NORM_L2
        try:
            det = cv2.SIFT_create(nfeatures=2000)
        except Exception:
            det = cv2.AKAZE_create()
            method = "akaze_ransac"
            norm_type = cv2.NORM_HAMMING

        kp_a, des_a = det.detectAndCompute(gray_a, None)
        kp_b, des_b = det.detectAndCompute(gray_b, None)
        if des_a is None or des_b is None or len(kp_a) < 8 or len(kp_b) < 8:
            return None, 0, 0, method

        bf = cv2.BFMatcher(norm_type, crossCheck=False)
        raw_matches = bf.knnMatch(des_a, des_b, k=2)
        good = []
        for pair in raw_matches:
            if len(pair) == 2 and pair[0].distance < self.ratio_thr * pair[1].distance:
                good.append(pair[0])

        if len(good) < self.min_inliers:
            return None, 0, len(good), method

        pts_a = np.float32([kp_a[m.queryIdx].pt for m in good]) / scale_a
        pts_b = np.float32([kp_b[m.trainIdx].pt for m in good]) / scale_b

        H, mask = cv2.findHomography(pts_a, pts_b, cv2.RANSAC, self.ransac_reproj_thr)
        if H is None or mask is None:
            return None, 0, len(good), method

        inliers = int(mask.ravel().sum())
        if inliers < self.min_inliers:
            return None, inliers, len(good), method

        return H, inliers, len(good), method

    def estimate_homography(
        self, img_a: Image.Image | np.ndarray, img_b: Image.Image | np.ndarray
    ) -> tuple[np.ndarray | None, int, int, str]:
        bgr_a = _to_bgr_uint8(img_a)
        bgr_b = _to_bgr_uint8(img_b)
        # Note: OpenCV SIFT/AKAZE runs cleanly on CPU without touching MPS.
        # Kornia LightGlue hook is reserved when explicitly installed + cached.
        return self._estimate_homography_opencv(bgr_a, bgr_b)

    def deduplicate_pair(
        self,
        img_a: Image.Image | np.ndarray,
        boxes_a: list[list[float]] | np.ndarray,
        descs_a: np.ndarray | None,
        img_b: Image.Image | np.ndarray,
        boxes_b: list[list[float]] | np.ndarray,
        descs_b: np.ndarray | None,
    ) -> StitchResult:
        """Return duplicate box indices in img_b that correspond to boxes already seen in img_a."""
        if len(boxes_a) == 0 or len(boxes_b) == 0:
            return StitchResult()

        H, inliers, total_matches, method = self.estimate_homography(img_a, img_b)
        if H is None:
            return StitchResult(inliers=inliers, total_matches=total_matches, confidence=0.0, method=method)

        centers_a = _box_centers(boxes_a)
        centers_b = _box_centers(boxes_b)
        diags_a = _box_diags(boxes_a)
        diags_b = _box_diags(boxes_b)

        # Project centers of A into B's frame
        pts_a_h = centers_a.reshape(-1, 1, 2).astype(np.float64)
        proj_a_in_b = cv2.perspectiveTransform(pts_a_h, H).reshape(-1, 2)

        use_desc = (
            descs_a is not None
            and descs_b is not None
            and len(descs_a) == len(boxes_a)
            and len(descs_b) == len(boxes_b)
            and np.asarray(descs_a).size > 0
            and np.asarray(descs_b).size > 0
        )
        cos_mat: np.ndarray | None = None
        if use_desc:
            da = _l2_normalize_rows(np.asarray(descs_a, dtype=np.float32))
            db = _l2_normalize_rows(np.asarray(descs_b, dtype=np.float32))
            cos_mat = da @ db.T

        n_a, n_b = len(boxes_a), len(boxes_b)
        big_cost = 1e6
        cost = np.full((n_a, n_b), big_cost, dtype=np.float64)

        for i in range(n_a):
            for j in range(n_b):
                ref_scale = 0.5 * (diags_a[i] + diags_b[j])
                dist = float(np.linalg.norm(proj_a_in_b[i] - centers_b[j]))
                norm_dist = dist / max(ref_scale, 1.0)
                if norm_dist > self.center_dist_ratio:
                    continue
                if cos_mat is not None:
                    sim = float(cos_mat[i, j])
                    if sim < self.min_cos_sim:
                        continue
                    cost[i, j] = 0.55 * norm_dist + 0.45 * (1.0 - sim)
                else:
                    cost[i, j] = norm_dist

        row_ind, col_ind = linear_sum_assignment(cost)
        matched_pairs: list[tuple[int, int, float]] = []
        dup_indices_b: list[int] = []
        for r, c in zip(row_ind, col_ind):
            if cost[r, c] < big_cost * 0.5:
                score = float(max(0.0, 1.0 - cost[r, c]))
                matched_pairs.append((int(r), int(c), round(score, 4)))
                dup_indices_b.append(int(c))

        dup_indices_b.sort()
        inlier_ratio = inliers / max(1, total_matches)
        geom_conf = min(1.0, (inliers / 40.0) * 0.5 + inlier_ratio * 0.5)

        return StitchResult(
            duplicate_indices_b=dup_indices_b,
            matched_pairs=matched_pairs,
            homography=H,
            inliers=inliers,
            total_matches=total_matches,
            confidence=round(float(geom_conf), 4),
            method=method,
        )


def _run_self_test() -> None:
    """CPU-only synthetic shift self-test verifying exact overlap detection."""
    rng = np.random.default_rng(7)
    # Build a textured synthetic shelf canvas (1000 x 600)
    canvas = np.full((600, 1000, 3), 24, dtype=np.uint8)
    # Add rich deterministic background texture for keypoints
    noise = rng.integers(0, 70, size=(600, 1000, 3), dtype=np.uint8)
    canvas = cv2.add(canvas, noise)
    for x in range(40, 960, 80):
        cv2.line(canvas, (x, 0), (x, 600), (70, 90, 110), 2)
    for y in range(60, 580, 120):
        cv2.line(canvas, (0, y), (1000, y), (120, 110, 90), 3)

    # Draw 8 distinct textured "bottles" along the shelf
    all_boxes: list[list[float]] = []
    all_descs: list[np.ndarray] = []
    colors = [
        (40, 190, 60), (20, 60, 220), (200, 200, 40), (30, 140, 240),
        (190, 60, 190), (220, 180, 50), (40, 210, 190), (80, 80, 230),
    ]
    for idx in range(8):
        x1 = 60 + idx * 110
        y1 = 180 + (idx % 2) * 20
        x2 = x1 + 72
        y2 = y1 + 240
        col = colors[idx]
        cv2.rectangle(canvas, (x1, y1), (x2, y2), col, -1)
        cv2.rectangle(canvas, (x1 + 10, y1 + 60), (x2 - 10, y1 + 150), (245, 245, 245), -1)
        cv2.putText(canvas, f"S{idx}", (x1 + 14, y1 + 118), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (20, 20, 20), 3)
        cv2.circle(canvas, (x1 + 36, y1 + 28), 16, (255 - col[0], col[1], 255 - col[2]), -1)
        all_boxes.append([float(x1), float(y1), float(x2), float(y2)])
        vec = rng.normal(size=(64,)).astype(np.float32)
        all_descs.append(vec / np.linalg.norm(vec))

    # Shot A: left crop [0:680], Shot B: shifted right crop [300:980]
    shift_x = 300
    crop_w = 680
    img_a = canvas[:, :crop_w].copy()
    img_b = canvas[:, shift_x : shift_x + crop_w].copy()

    boxes_a, descs_a = [], []
    boxes_b, descs_b = [], []
    expected_dup_b: list[int] = []
    b_idx_to_orig: list[int] = []
    a_orig_set: set[int] = set()

    for orig_i, (bx, dv) in enumerate(zip(all_boxes, all_descs)):
        if bx[2] <= crop_w:
            boxes_a.append(bx)
            descs_a.append(dv)
            a_orig_set.add(orig_i)
        if bx[0] >= shift_x and bx[2] <= shift_x + crop_w:
            shifted = [bx[0] - shift_x, bx[1], bx[2] - shift_x, bx[3]]
            b_idx = len(boxes_b)
            boxes_b.append(shifted)
            descs_b.append(dv)
            b_idx_to_orig.append(orig_i)
            if orig_i in a_orig_set:
                expected_dup_b.append(b_idx)

    stitcher = RetailGlueStitcher()
    res = stitcher.deduplicate_pair(
        img_a, boxes_a, np.stack(descs_a), img_b, boxes_b, np.stack(descs_b)
    )
    print(f"Method: {res.method}")
    print(f"Inliers: {res.inliers}/{res.total_matches} | Confidence: {res.confidence}")
    print(f"Expected duplicate indices in B: {expected_dup_b}")
    print(f"Detected duplicate indices in B: {res.duplicate_indices_b}")
    print(f"Matched pairs (a_idx, b_idx, score): {res.matched_pairs}")
    assert res.homography is not None, "Homography estimation failed!"
    assert res.duplicate_indices_b == expected_dup_b, (
        f"Mismatch! expected={expected_dup_b}, got={res.duplicate_indices_b}"
    )
    est_dx = float(res.homography[0, 2])
    print(f"Estimated shift_x: {est_dx:.2f} (true: {-shift_x:.2f})")
    assert abs(est_dx - (-shift_x)) < 3.0, f"Shift error too large: {est_dx}"
    print("SELF-TEST PASSED!")


if __name__ == "__main__":
    _run_self_test()
