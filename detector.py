"""Frontier v3.0 Stage-1 Detector: Fine-tuned YOLO26s (NMS-free + STAL) on Apple M2 MPS.

Strictly zero RF-DETR, zero legacy YOLO11, zero CLIP fallbacks.
Optional `mode == "deep"` uses local `facebook/sam3.1` (`🔍 Lupa`).
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torchvision.ops as ops
from PIL import Image, ImageOps
from ultralytics import YOLO

import db
import hes
from sku_engine import FrontierSkuEngine

import os
from huggingface_hub import hf_hub_download

V2_ROOT = Path(os.getenv("PINGO_DEMO_DIR", str(Path(__file__).resolve().parent / "demo_samples")))
HF_REPO_ID = os.getenv("PINGO_HF_REPO", "psukhopompos/pingo-v3")
YOLO26_WEIGHTS = Path(__file__).resolve().parent / "models" / "breja_yolo26_v3.pt"


def _ensure_yolo_weights() -> Path:
    if not YOLO26_WEIGHTS.exists():
        YOLO26_WEIGHTS.parent.mkdir(parents=True, exist_ok=True)
        cached = hf_hub_download(repo_id=HF_REPO_ID, filename="breja_yolo26_v3.pt")
        return Path(cached)
    return YOLO26_WEIGHTS


class ContaBrejaEngine:
    def __init__(self) -> None:
        self.device = "mps" if torch.backends.mps.is_available() else "cpu"
        weights_path = _ensure_yolo_weights()
        self.yolo = YOLO(str(weights_path))
        self.sku_engine = FrontierSkuEngine(device=self.device)
        self._sam31 = None
        self.start_time = time.time()

        # Warm MPS kernels so the very first live scan is fast
        try:
            dummy = Image.new("RGB", (640, 640), (15, 23, 42))
            _ = self.yolo.predict(dummy, imgsz=960, conf=0.25, device=self.device, verbose=False)
            _ = self.sku_engine.embed_crops_siglino(dummy, [[100.0, 100.0, 220.0, 320.0]])
            print("[ContaBrejaEngine] Frontier v3.0 warmed on", self.device, flush=True)
        except Exception as e:
            print("Warmup warning:", e, flush=True)

    def _get_sam31(self):
        if self._sam31 is None:
            from huggingface_hub import hf_hub_download
            from ultralytics.models.sam import SAM3SemanticPredictor

            ckpt = hf_hub_download("facebook/sam3.1", "sam3.1_multiplex.pt", local_files_only=True)
            self._sam31 = SAM3SemanticPredictor(
                overrides=dict(
                    conf=0.42,
                    iou=0.50,
                    agnostic_nms=True,
                    save=False,
                    task="segment",
                    mode="predict",
                    model=ckpt,
                    imgsz=1008,
                    half=True,
                    device=self.device,
                    verbose=False,
                )
            )
        return self._sam31

    @staticmethod
    def _filter_stage1_yolo(
        boxes: list[list[float]],
        scores: list[float],
        classes: list[int],
        img_w: int,
        img_h: int,
        policy: dict[str, Any],
    ) -> tuple[list[list[float]], list[float], list[int]]:
        """Per-class conf/area bounds + false fardo_12x loose-bottle guard + clean dedup."""
        if not boxes:
            return [], [], []

        img_area = float(max(1, img_w * img_h))
        conf_floors = {
            0: float(policy.get("bottle_conf", 0.25)),
            1: float(policy.get("can_conf", 0.25)),
            2: float(policy.get("pack_conf", 0.52)),
            3: float(policy.get("fardo_conf", 0.62)),
        }
        fardo_override_conf = float(policy.get("fardo_override_conf", 0.72))

        kept_b: list[list[float]] = []
        kept_s: list[float] = []
        kept_c: list[int] = []

        for bx, sc, cl in zip(boxes, scores, classes):
            cl = int(cl)
            sc = float(sc)
            if sc < conf_floors.get(cl, 0.25):
                continue
            bw = max(0.0, float(bx[2]) - float(bx[0]))
            bh = max(0.0, float(bx[3]) - float(bx[1]))
            af = (bw * bh) / img_area
            if cl in (0, 1):
                if not (0.0003 <= af <= 0.16):
                    continue
            else:
                if not (0.015 <= af <= 0.45):
                    continue
            kept_b.append([float(bx[0]), float(bx[1]), float(bx[2]), float(bx[3])])
            kept_s.append(sc)
            kept_c.append(cl)

        if not kept_b:
            return [], [], []

        # Deduplicate singles (bottle/can) against each other, and packs against same-class packs
        def _dedup_group(idxs: list[int], iou_thr: float, ios_thr: float, min_dist: float) -> list[int]:
            if not idxs:
                return []
            sb = [kept_b[i] for i in idxs]
            ss = [kept_s[i] for i in idxs]
            bt = torch.tensor(sb, dtype=torch.float32)
            st = torch.tensor(ss, dtype=torch.float32)
            order = ops.nms(bt, st, iou_thr).tolist()
            areas = ((bt[:, 2] - bt[:, 0]).clamp(min=0) * (bt[:, 3] - bt[:, 1]).clamp(min=0)).tolist()
            out_local: list[int] = []
            for li in order:
                cx1, cy1 = (sb[li][0] + sb[li][2]) * 0.5, (sb[li][1] + sb[li][3]) * 0.5
                sup = False
                for lj in out_local:
                    cx2, cy2 = (sb[lj][0] + sb[lj][2]) * 0.5, (sb[lj][1] + sb[lj][3]) * 0.5
                    if math.hypot(cx1 - cx2, cy1 - cy2) < min_dist:
                        sup = True
                        break
                    ix1, iy1 = max(sb[li][0], sb[lj][0]), max(sb[li][1], sb[lj][1])
                    ix2, iy2 = min(sb[li][2], sb[lj][2]), min(sb[li][3], sb[lj][3])
                    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
                    sm = min(areas[li], areas[lj])
                    if sm > 0 and (inter / sm) > ios_thr:
                        sup = True
                        break
                if not sup:
                    out_local.append(li)
            return [idxs[li] for li in out_local]

        single_idxs = [i for i, c in enumerate(kept_c) if c in (0, 1)]
        pack6_idxs = [i for i, c in enumerate(kept_c) if c == 2]
        fardo_idxs = [i for i, c in enumerate(kept_c) if c == 3]

        keep_singles = _dedup_group(
            single_idxs,
            iou_thr=float(policy.get("iou_thr", 0.50)),
            ios_thr=float(policy.get("ios_thr", 0.62)),
            min_dist=float(policy.get("min_center_dist", 16.0)),
        )
        keep_pack6 = _dedup_group(pack6_idxs, iou_thr=0.50, ios_thr=0.65, min_dist=32.0)
        keep_fardo = _dedup_group(fardo_idxs, iou_thr=0.50, ios_thr=0.65, min_dist=40.0)

        # False fardo_12x guard: drop fardo wrapping >= 4 loose bottle detections (conf>=0.45) unless fardo_conf>=0.72
        bottle_centers = [
            ((kept_b[i][0] + kept_b[i][2]) * 0.5, (kept_b[i][1] + kept_b[i][3]) * 0.5)
            for i in keep_singles
            if kept_c[i] == 0 and kept_s[i] >= 0.45
        ]
        filtered_fardo: list[int] = []
        for fi in keep_fardo:
            fx1, fy1, fx2, fy2 = kept_b[fi]
            if kept_s[fi] < fardo_override_conf:
                inside = sum(1 for (cx, cy) in bottle_centers if fx1 <= cx <= fx2 and fy1 <= cy <= fy2)
                if inside >= 4:
                    continue
            filtered_fardo.append(fi)

        # Suppress single bottles/cans whose center sits INSIDE a kept pack_6x or fardo_12x (no double-counting!)
        # Keep this AFTER the false-fardo guard so loose Shelf-2 bottles still block weak false fardos (< 0.72).
        pack_boxes = [kept_b[pi] for pi in (keep_pack6 + filtered_fardo)]
        if pack_boxes:
            non_nested_singles: list[int] = []
            for si in keep_singles:
                cx = (kept_b[si][0] + kept_b[si][2]) * 0.5
                cy = (kept_b[si][1] + kept_b[si][3]) * 0.5
                inside_pack = any(px1 <= cx <= px2 and py1 <= cy <= py2 for (px1, py1, px2, py2) in pack_boxes)
                if not inside_pack:
                    non_nested_singles.append(si)
            keep_singles = non_nested_singles

        final_idxs = keep_singles + keep_pack6 + filtered_fardo
        return [kept_b[i] for i in final_idxs], [kept_s[i] for i in final_idxs], [kept_c[i] for i in final_idxs]

    def extract_candidates(
        self, image_path: Path, mode: str = "fast"
    ) -> tuple[Image.Image, list[list[float]], list[float], list[int], int]:
        """Stage-1 candidate extraction. Returns (img, boxes, scores, classes, raw_count)."""
        img = ImageOps.exif_transpose(Image.open(image_path)).convert("RGB")
        max_dim = max(img.size)
        if max_dim > 1600:
            scale = 1600.0 / max_dim
            img = img.resize((int(img.width * scale), int(img.height * scale)), Image.Resampling.LANCZOS)

        w, h = img.size
        img_area = float(w * h)

        if mode == "deep":
            sam = self._get_sam31()
            sam.set_image(np.array(img))
            res = sam(text=["bottle", "beverage can", "six-pack of beer", "shrink-wrapped pack of water bottles"])[0]
            all_b, all_s, all_c = [], [], []
            if res.boxes is not None and len(res.boxes):
                for xyxy, conf in zip(res.boxes.xyxy.tolist(), res.boxes.conf.tolist()):
                    af = max(0.0, xyxy[2] - xyxy[0]) * max(0.0, xyxy[3] - xyxy[1]) / img_area
                    if 0.0003 <= af <= 0.45:
                        all_b.append(xyxy)
                        all_s.append(float(conf))
                        all_c.append(-1)
            if self.device == "mps":
                torch.mps.empty_cache()
            return img, all_b, all_s, all_c, len(all_b)

        policy = db.get_active_policy()
        imgsz = int(policy.get("yolo_imgsz", 960))
        res = self.yolo.predict(img, imgsz=imgsz, conf=0.22, device=self.device, verbose=False)[0]
        raw_b, raw_s, raw_c = [], [], []
        if res.boxes is not None and len(res.boxes):
            raw_b = res.boxes.xyxy.cpu().tolist()
            raw_s = res.boxes.conf.cpu().tolist()
            raw_c = [int(v) for v in res.boxes.cls.cpu().tolist()]

        raw_count = len(raw_b)
        kept_b, kept_s, kept_c = self._filter_stage1_yolo(raw_b, raw_s, raw_c, w, h, policy)
        return img, kept_b, kept_s, kept_c, raw_count

    def predict(
        self,
        image_path: Path,
        venue_id: str = "bar-principal",
        mode: str = "fast",
        use_vlm: bool = False,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        policy = db.get_active_policy()

        t_det = time.perf_counter()
        img, k_boxes, k_scores, k_classes, raw_count = self.extract_candidates(image_path, mode=mode)
        detect_ms = int((time.perf_counter() - t_det) * 1000)

        t_emb = time.perf_counter()
        arc_embs, _ = self.sku_engine.embed_crops_siglino(img, k_boxes, pad_frac=0.06)
        embed_ms = int((time.perf_counter() - t_emb) * 1000)

        sku_out = self.sku_engine.identify_boxes(
            img,
            k_boxes,
            k_scores,
            arc_embs,
            venue_id=venue_id,
            policy=policy,
            use_vlm=use_vlm,
            det_classes=k_classes,
        )
        classify_ms = int(sku_out.get("classify_ms", 0))
        dt_ms = int((time.perf_counter() - t0) * 1000)

        return {
            "width": img.width,
            "height": img.height,
            "tiled": False,
            "policy_version": policy["version"],
            "latency_ms": dt_ms,
            "timings": {
                "detect_ms": detect_ms,
                "embed_ms": embed_ms,
                "classify_ms": classify_ms,
            },
            "raw_count": raw_count,
            "boxes": sku_out["boxes"],
            "clusters": sku_out["clusters"],
            "sku_breakdown": sku_out["sku_breakdown"],
            "total_boxes": sku_out["total_boxes"],
            "total_units": sku_out["total_units"],
            "total_brl": sku_out["total_brl"],
            "proto_hits": sku_out["proto_hits"],
            "vlm_cost_usd": sku_out["vlm_cost_usd"],
            "vlm_model_used": sku_out["vlm_model_used"],
            "cand_boxes": [[round(float(v), 1) for v in b] + [round(float(s), 3), int(c)] for b, s, c in zip(k_boxes, k_scores, k_classes)],
            "cand_clip_embs": arc_embs,
            "cand_hybrid_embs": arc_embs,
        }

    def ensure_eval_caches(self) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        return [], []

    def run_hillclimb(self, venue_id: str = "bar-principal", trigger: str = "manual") -> dict[str, Any]:
        """Loop 2 placeholder tuned for Frontier v3.0 audited scans (256d ArcFace)."""
        active = db.get_active_policy()
        conn = db.get_conn()
        audited_rows = conn.execute(
            "SELECT COUNT(*) AS c FROM scans WHERE venue = ? AND audited = 1 AND mode = 'fast'",
            (venue_id,),
        ).fetchone()
        conn.close()
        summary = f"Frontier v3.0 policy active (v{active['version']}); {int(audited_rows['c'] if audited_rows else 0)} live audits ready."
        return {
            "promoted": False,
            "prev_version": active["version"],
            "new_version": active["version"],
            "prev_hes": active.get("hes_score", 0.0),
            "best_hes": active.get("hes_score", 0.0),
            "holdout_hes": active.get("holdout_hes", 0.0),
            "trials": 0,
            "dev_frames": 0,
            "holdout_frames": 0,
            "live_frames": int(audited_rows["c"] if audited_rows else 0),
            "summary": summary,
        }
