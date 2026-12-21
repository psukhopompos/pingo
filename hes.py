import math
import statistics
from typing import Any
import numpy as np
from scipy.optimize import linear_sum_assignment


def box_center(b: list[float]) -> tuple[float, float]:
    return ((b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0)


def point_in_box(px: float, py: float, b: list[float], margin: float = 8.0) -> bool:
    return (b[0] - margin) <= px <= (b[2] + margin) and (b[1] - margin) <= py <= (b[3] + margin)


def box_iou(a: list[float], b: list[float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    aa = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    ab = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    u = aa + ab - inter
    return inter / u if u > 0 else 0.0


def match_frame(gt_boxes: list[list[float]], gt_pts: list[list[float]], pred_boxes: list[list[float]]) -> tuple[int, int, int]:
    """1-to-1 Hungarian matching by centroid-in-box or local bottle radius."""
    diags = [math.hypot(b[2] - b[0], b[3] - b[1]) for b in gt_boxes]
    radius = min(90.0, max(40.0, 0.38 * statistics.median(diags))) if diags else 55.0

    n_gt = len(gt_boxes) + len(gt_pts)
    n_pred = len(pred_boxes)
    if n_gt == 0 or n_pred == 0:
        return 0, n_pred, n_gt

    big = 1e6
    cost_mat = np.full((n_pred, n_gt), big, dtype=np.float64)

    for pi, pb in enumerate(pred_boxes):
        px, py = box_center(pb)
        for gi, gb in enumerate(gt_boxes):
            gx, gy = box_center(gb)
            if point_in_box(px, py, gb) or point_in_box(gx, gy, pb) or box_iou(pb, gb) >= 0.25:
                cost_mat[pi, gi] = math.hypot(px - gx, py - gy)
        for ki, gp in enumerate(gt_pts):
            gx, gy = gp[0], gp[1]
            dist = math.hypot(px - gx, py - gy)
            if point_in_box(gx, gy, pb, margin=6.0) or dist <= radius:
                cost_mat[pi, len(gt_boxes) + ki] = dist

    r_ind, c_ind = linear_sum_assignment(cost_mat)
    tp = sum(1 for r, c in zip(r_ind, c_ind) if cost_mat[r, c] < big * 0.5)
    return tp, n_pred - tp, n_gt - tp


def frame_hes_cost(tp: int, fp: int, fn: int, n_gt: int) -> tuple[float, bool]:
    """Asymmetric Human Effort Saved cost: 1.0*FP + 1.6*FN with catastrophe clamp."""
    catastrophe = fp > max(12, 0.5 * n_gt)
    if catastrophe:
        return 2.0 * n_gt + 10.0, True
    return 1.0 * fp + 1.6 * fn, False


def score_dataset(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Macro-averaged HES across scene buckets + tap/latency metrics.

    Each record: {bucket, gt_boxes, gt_pts, pred_boxes, latency_s}.
    """
    if not records:
        return {"hes": 0.0, "tp": 0, "fp": 0, "fn": 0, "gt": 0, "mean_taps": 0.0, "zero_edit_rate": 0.0, "catastrophes": 0, "p95": 0.0}

    buckets: dict[str, dict[str, float]] = {}
    tot_tp = tot_fp = tot_fn = tot_gt = zero_edits = catastrophes = 0
    lats: list[float] = []

    for rec in records:
        gt_b = rec.get("gt_boxes", [])
        gt_p = rec.get("gt_pts", [])
        pred_b = rec.get("pred_boxes", [])
        n_gt = len(gt_b) + len(gt_p)
        tp, fp, fn = match_frame(gt_b, gt_p, pred_b)
        cost, is_cat = frame_hes_cost(tp, fp, fn, n_gt)

        if is_cat:
            catastrophes += 1
        if fp + fn == 0:
            zero_edits += 1

        tot_tp += tp
        tot_fp += fp
        tot_fn += fn
        tot_gt += n_gt
        lats.append(float(rec.get("latency_s", 0.0)))

        bkt = buckets.setdefault(rec.get("bucket", "default"), {"cost": 0.0, "denom": 0.0})
        bkt["cost"] += cost
        bkt["denom"] += 1.6 * max(n_gt, 1)

    hes_per_bucket = {k: 1.0 - (v["cost"] / v["denom"]) for k, v in buckets.items()}
    macro_hes = sum(hes_per_bucket.values()) / len(hes_per_bucket)
    return {
        "hes": round(macro_hes, 4),
        "buckets": {k: round(v, 3) for k, v in hes_per_bucket.items()},
        "tp": tot_tp,
        "fp": tot_fp,
        "fn": tot_fn,
        "gt": tot_gt,
        "mean_taps": round((tot_fp + tot_fn) / len(records), 2),
        "zero_edit_rate": round(zero_edits / len(records), 3),
        "catastrophes": catastrophes,
        "p95": round(float(np.percentile(lats, 95)), 2) if lats else 0.0,
    }
