"""Frontier v3.0 SKU Engine: SigLino (DINOv3 + SigLIP 2 NaFlex + Spatial LAB) + Sub-Center ArcFace (256d) + Local Gemma 4 VLM.

Strictly zero legacy DINOv2-small, zero CLIP, zero OpenRouter dependencies.
"""

from __future__ import annotations

import io
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

import catalog as cat_mod
import db
from local_vlm import LocalGemmaVerifier
from train_sku_frontier import (
    REJECT_LABEL,
    ArcFaceProjectionHead,
    SigLinoExtractor,
)

DEFAULT_ARCFACE_PT = Path(__file__).resolve().parent / "models" / "sku_arcface_v3.pt"

DET_CLS_TO_KIND: dict[int, str] = {
    0: "bottle",
    1: "can",
    2: "pack_6x",
    3: "fardo_12x",
}

CONTAINER_KIND_BY_SKU: dict[str, str] = {
    # Bottles (single)
    "heineken_330": "bottle",
    "heineken_ultimate": "bottle",
    "amstel_355": "bottle",
    "amstel_600": "bottle",
    "amstel_ultra": "bottle",
    "praya_355": "bottle",
    "agua_lebrinha": "bottle",
    "agua_roncador": "bottle",
    "aperol_750": "bottle",
    "outro_breja": "bottle",
    # Cans (single)
    "xeque_mate": "can",
    "fys_laranja": "can",
    "fys_limao_zero": "can",
    "fys_guarana": "can",
    "fys_guarana_zero": "can",
    "fys_tonica": "can",
    "fys_tonica_zero": "can",
    "coca_350": "can",
    "coca_zero": "can",
    "redbull_250": "can",
    "redbull_zero": "can",
    "redbull_melancia": "can",
    "redbull_pomelo": "can",
    "redbull_tropical": "can",
    # 6-packs
    "pack_heineken_6x": "pack_6x",
    "pack_amstel_6x": "pack_6x",
    "pack_amstel_ultra_6x": "pack_6x",
    "pack_praya_6x": "pack_6x",
    # 12x shrink-wrapped water fardos
    "fardo_agua_lebrinha_12x": "fardo_12x",
    "fardo_agua_roncador_12x": "fardo_12x",
}


class FrontierSkuEngine:
    """Frontier v3.0 Stage-2 SKU Identifier (SigLino + Sub-Center ArcFace + Loop-1 256d + Local Gemma 4)."""

    def __init__(
        self,
        checkpoint_path: Path = DEFAULT_ARCFACE_PT,
        device: str | None = None,
    ) -> None:
        self.device = device or ("mps" if torch.backends.mps.is_available() else "cpu")
        self.checkpoint_path = Path(checkpoint_path)
        if not self.checkpoint_path.exists():
            import os
            from huggingface_hub import hf_hub_download

            repo_id = os.getenv("PINGO_HF_REPO", "psukhopompos/pingo-v3")
            self.checkpoint_path = Path(
                hf_hub_download(repo_id=repo_id, filename="sku_arcface_v3.pt")
            )

        ckpt = torch.load(self.checkpoint_path, map_location="cpu", weights_only=False)
        cfg = ckpt.get("config", {})
        self.dino_model_id: str = cfg.get("dino_model_id", "facebook/dinov3-vits16-pretrain-lvd1689m")
        self.siglip_model_id: str = cfg.get("siglip_model_id", "google/siglip2-base-patch16-naflex")
        self.class_names: list[str] = [str(c) for c in ckpt["class_names"]]
        self.in_dim: int = int(ckpt["in_dim"])
        self.hidden_dim: int = int(ckpt["hidden_dim"])
        self.emb_dim: int = int(ckpt["emb_dim"])
        self.sub_centers_k: int = int(ckpt.get("sub_centers_k", 2))
        self.scale: float = float(cfg.get("scale", 24.0))
        self.eval_metrics: dict[str, Any] = ckpt.get("eval_metrics", {})

        self.siglip_max_patches: int = int(cfg.get("siglip_max_patches", 96))

        self.extractor = SigLinoExtractor(
            dino_model_id=self.dino_model_id,
            siglip_model_id=self.siglip_model_id,
            device=self.device,
            siglip_max_patches=self.siglip_max_patches,
        )

        self.head = ArcFaceProjectionHead(
            in_dim=self.in_dim,
            hidden_dim=self.hidden_dim,
            emb_dim=self.emb_dim,
            dropout=0.0,
        ).to(self.device).eval()
        self.head.load_state_dict(ckpt["head_state_dict"])

        w = ckpt["criterion_weight"].float()  # (C*K, emb_dim)
        w = F.normalize(w, dim=-1)
        self.subcenter_w = w.cpu().numpy().astype(np.float32)  # (C*K, D)
        self.num_classes = len(self.class_names)
        self.reject_idx = self.class_names.index(REJECT_LABEL) if REJECT_LABEL in self.class_names else -1

        # Precompute class masks per container kind for strict Stage-1 -> Stage-2 prior
        self.kind_masks: dict[str, np.ndarray] = {}
        for kind in ("bottle", "can", "pack_6x", "fardo_12x"):
            mask = np.zeros((self.num_classes,), dtype=np.bool_)
            for i, name in enumerate(self.class_names):
                if name == REJECT_LABEL:
                    continue
                if CONTAINER_KIND_BY_SKU.get(cat_mod.resolve_sku_id(name)) == kind:
                    mask[i] = True
            self.kind_masks[kind] = mask

        # Lazy local offline Gemma 4 verifier ($0, never loaded unless needed)
        self.local_vlm = LocalGemmaVerifier()

        try:
            self._font_sm = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 16)
        except Exception:
            self._font_sm = ImageFont.load_default()

        print(
            f"[FrontierSkuEngine] loaded {self.checkpoint_path.name} | "
            f"dino={self.dino_model_id.split('/')[-1]} | siglip={self.siglip_model_id.split('/')[-1]} | "
            f"in={self.in_dim}d -> arc={self.emb_dim}d | classes={self.num_classes} (K={self.sub_centers_k}) | "
            f"val_top1={self.eval_metrics.get('top1')}",
            flush=True,
        )

    @staticmethod
    def crop_padded(img: Image.Image, box: list[float], pad_frac: float = 0.06) -> Image.Image:
        w, h = img.size
        bw = max(8.0, float(box[2]) - float(box[0]))
        bh = max(8.0, float(box[3]) - float(box[1]))
        px, py = bw * pad_frac, bh * pad_frac
        x1 = max(0, int(round(box[0] - px)))
        y1 = max(0, int(round(box[1] - py)))
        x2 = min(w, int(round(box[2] + px)))
        y2 = min(h, int(round(box[3] + py)))
        if x2 <= x1 + 2 or y2 <= y1 + 2:
            return img.crop((0, 0, min(w, 32), min(h, 32)))
        return img.crop((x1, y1, x2, y2))

    @torch.no_grad()
    def embed_crops_siglino(
        self, img: Image.Image, boxes: list[list[float]], pad_frac: float = 0.06
    ) -> tuple[np.ndarray, np.ndarray]:
        """Returns (arc_embs [N, 256], siglino_embs [N, in_dim]) both L2-normalized float32."""
        if not boxes:
            return (
                np.zeros((0, self.emb_dim), dtype=np.float32),
                np.zeros((0, self.in_dim), dtype=np.float32),
            )
        crops = [self.crop_padded(img, bx, pad_frac=pad_frac) for bx in boxes]
        siglino = self.extractor.extract_batch(crops, batch_size=32)
        tx = torch.from_numpy(siglino).to(self.device)
        arc = self.head(tx).cpu().numpy().astype(np.float32)
        return arc, siglino

    def embed_crops_hybrid(
        self, img: Image.Image, boxes: list[list[float]], pad_frac: float = 0.06
    ) -> tuple[np.ndarray, np.ndarray]:
        """Backwards-compat wrapper used by /api/audit: returns (arc_embs 256d, arc_embs 256d)."""
        arc, _ = self.embed_crops_siglino(img, boxes, pad_frac=pad_frac)
        return arc, arc

    @staticmethod
    def _softmax(logits: np.ndarray) -> np.ndarray:
        x = logits - np.max(logits)
        e = np.exp(x)
        return e / np.maximum(np.sum(e), 1e-8)

    def _build_contact_sheet_pil(
        self, img: Image.Image, boxes: list[list[float]], clusters: list[dict[str, Any]], tile_size: int = 240
    ) -> Image.Image:
        k = len(clusters)
        cols = min(4, max(1, math.ceil(math.sqrt(k))))
        rows = math.ceil(k / cols)
        pad = 10
        header = 34
        canvas = Image.new(
            "RGB",
            (cols * (tile_size + pad) + pad, rows * (tile_size + pad) + pad + header),
            (11, 18, 32),
        )
        draw = ImageDraw.Draw(canvas)
        draw.text((12, 8), f"CONTATO {k} DESCONHECIDOS (GEMMA 4 LOCAL)", fill=(245, 158, 11), font=self._font_sm)
        for i, cl in enumerate(clusters):
            r, c = i // cols, i % cols
            x0 = pad + c * (tile_size + pad)
            y0 = header + pad + r * (tile_size + pad)
            crop = self.crop_padded(img, boxes[cl["medoid_idx"]], pad_frac=0.22)
            crop.thumbnail((tile_size, tile_size), Image.Resampling.LANCZOS)
            ox = x0 + (tile_size - crop.width) // 2
            oy = y0 + (tile_size - crop.height) // 2
            draw.rectangle([x0, y0, x0 + tile_size, y0 + tile_size], fill=(24, 34, 54), outline=(56, 189, 248), width=2)
            canvas.paste(crop, (ox, oy))
            badge = f"#{cl['cluster_id']} (x{cl['count']})"
            draw.rectangle([x0 + 4, y0 + 4, x0 + 114, y0 + 34], fill=(245, 158, 11))
            draw.text((x0 + 10, y0 + 8), badge, fill=(11, 18, 32), font=self._font_sm)
        return canvas

    def identify_boxes(
        self,
        img: Image.Image,
        boxes: list[list[float]],
        scores: list[float],
        arc_embs: np.ndarray,
        venue_id: str,
        policy: dict[str, Any],
        use_vlm: bool = False,
        det_classes: list[int] | None = None,
    ) -> dict[str, Any]:
        """Stage-2+3 cascade: Loop-1 venue prototypes (256d) -> Sub-Center ArcFace w/ container-kind prior -> optional local Gemma 4."""
        t_cls = time.perf_counter()
        catalog = db.get_catalog(venue_id)
        cat_map = {s["sku_id"]: s for s in catalog}
        fallback_sku = cat_map.get("outro_breja", catalog[-1])

        if not boxes or len(arc_embs) == 0:
            return {
                "boxes": [],
                "clusters": [],
                "sku_breakdown": [],
                "total_boxes": 0,
                "total_units": 0,
                "total_brl": 0.0,
                "proto_hits": 0,
                "vlm_cost_usd": 0.0,
                "vlm_model_used": "none",
                "classify_ms": 0,
            }

        proto_sku_thr = float(policy.get("proto_sku_thr", 0.72))
        proto_rej_thr = float(policy.get("proto_reject_thr", 0.78))
        arc_prob_thr = float(policy.get("arcface_prob_thr", 0.45))
        arc_proto_thr = float(policy.get("arcface_proto_thr", 0.62))
        arc_rej_thr = float(policy.get("arcface_reject_thr", 0.55))

        p_labels, p_vecs, p_is_local = db.get_sku_prototypes_with_scope(venue_id, dim=self.emb_dim)
        p_kinds = [CONTAINER_KIND_BY_SKU.get(cat_mod.resolve_sku_id(lbl), "") if lbl != REJECT_LABEL else REJECT_LABEL for lbl in p_labels]
        p_local_bool = np.asarray(p_is_local, dtype=np.bool_)

        # Vectorized Sub-Center ArcFace cosine similarity: (N, C*K) -> max over K -> (N, C)
        cos_all = arc_embs @ self.subcenter_w.T
        cos_max = cos_all.reshape(len(arc_embs), self.num_classes, self.sub_centers_k).max(axis=2)

        # Vectorized prototype cosine matrix: (N, P)
        proto_sims = (arc_embs @ p_vecs.T) if len(p_vecs) > 0 else None

        n = len(boxes)
        box_results: list[dict[str, Any]] = []
        unknown_indices: list[int] = []
        proto_hits = 0
        vlm_model_used = "siglino_arcface"

        for i in range(n):
            det_c = int(det_classes[i]) if det_classes is not None and i < len(det_classes) else -1
            kind = DET_CLS_TO_KIND.get(det_c, "")
            mask = self.kind_masks.get(kind)
            if mask is None or not mask.any():
                # Allow all non-reject classes if kind unknown
                mask = np.ones((self.num_classes,), dtype=np.bool_)
                if self.reject_idx >= 0:
                    mask[self.reject_idx] = False

            # --- Priority 1: Loop-1 venue memory (+0.06 priority over global seeds) ---
            assigned: dict[str, Any] | None = None
            global_best_by_sku: dict[str, float] = {}
            best_global_sku: str | None = None
            best_global_sim = -1.0

            if proto_sims is not None and proto_sims.shape[1] > 0:
                raw_s = proto_sims[i]
                # Check Loop-1 user rejects FIRST
                for p_i in range(len(p_labels)):
                    if p_labels[p_i] == REJECT_LABEL and p_local_bool[p_i] and raw_s[p_i] >= proto_rej_thr:
                        assigned = {
                            "sku_id": REJECT_LABEL,
                            "is_valid_drink": False,
                            "confidence": round(float(raw_s[p_i]), 3),
                            "source": "proto_local_reject",
                        }
                        proto_hits += 1
                        break

                if assigned is None:
                    best_local_sku, best_local_boost, best_local_raw = None, -1.0, -1.0
                    for p_i, lbl in enumerate(p_labels):
                        if lbl == REJECT_LABEL:
                            continue
                        if kind and p_kinds[p_i] and p_kinds[p_i] != kind:
                            continue
                        canon_lbl = cat_mod.resolve_sku_id(lbl)
                        if canon_lbl not in cat_map:
                            continue
                        sim_val = float(raw_s[p_i])
                        if p_local_bool[p_i]:
                            b_val = sim_val + 0.06
                            if b_val > best_local_boost:
                                best_local_boost = b_val
                                best_local_raw = sim_val
                                best_local_sku = canon_lbl
                        else:
                            if sim_val > global_best_by_sku.get(canon_lbl, -1.0):
                                global_best_by_sku[canon_lbl] = sim_val
                            if sim_val > best_global_sim:
                                best_global_sim = sim_val
                                best_global_sku = canon_lbl

                    if best_local_sku is not None and best_local_boost >= proto_sku_thr:
                        assigned = {
                            "sku_id": best_local_sku,
                            "is_valid_drink": True,
                            "confidence": round(min(1.0, best_local_raw), 3),
                            "source": "proto_local",
                        }
                        proto_hits += 1

            # --- Priority 2: Sub-Center ArcFace + container-kind prior + global hero prototype blend ---
            if assigned is None:
                c_row = cos_max[i]
                allowed_idxs = np.where(mask)[0]
                allowed_cos = c_row[allowed_idxs]
                allowed_probs = self._softmax(allowed_cos * self.scale)
                local_top = int(np.argmax(allowed_cos))
                top_cls_idx = int(allowed_idxs[local_top])
                top_sku = cat_mod.resolve_sku_id(self.class_names[top_cls_idx])
                top_cos = float(allowed_cos[local_top])
                top_prob = float(allowed_probs[local_top])

                # Blend with global real hero prototypes when ArcFace isn't sharply confident
                blended_sku = top_sku
                blended_score = top_cos
                if top_prob < 0.65 and global_best_by_sku:
                    best_comb = -9.0
                    for idx_c in allowed_idxs:
                        sid_c = cat_mod.resolve_sku_id(self.class_names[int(idx_c)])
                        if sid_c not in cat_map:
                            continue
                        ac = float(c_row[int(idx_c)])
                        gc = global_best_by_sku.get(sid_c, ac)
                        comb = 0.75 * ac + 0.25 * gc
                        if comb > best_comb:
                            best_comb = comb
                            blended_sku = sid_c
                            blended_score = comb

                if top_prob >= 0.65 and top_sku in cat_map:
                    assigned = {
                        "sku_id": top_sku,
                        "is_valid_drink": True,
                        "confidence": round(min(1.0, top_prob), 3),
                        "source": "arcface_v3",
                    }
                elif blended_sku in cat_map and (top_prob >= arc_prob_thr or blended_score >= 0.35):
                    assigned = {
                        "sku_id": blended_sku,
                        "is_valid_drink": True,
                        "confidence": round(min(1.0, max(top_prob, max(0.0, blended_score))), 3),
                        "source": "arcface_blend" if blended_sku != top_sku else "arcface_v3",
                    }
                elif best_global_sku is not None and best_global_sim >= arc_proto_thr:
                    assigned = {
                        "sku_id": best_global_sku,
                        "is_valid_drink": True,
                        "confidence": round(min(1.0, best_global_sim), 3),
                        "source": "proto_global",
                    }
                    proto_hits += 1
                else:
                    assigned = {
                        "sku_id": blended_sku if blended_sku in cat_map else fallback_sku["sku_id"],
                        "is_valid_drink": True,
                        "confidence": round(min(1.0, max(top_prob, max(0.0, blended_score))), 3),
                        "source": "arcface_low",
                    }
                    unknown_indices.append(i)

            box_results.append(assigned)

        # --- Priority 3: Optional lazy Local Gemma 4 VLM only for truly unknown clusters ---
        if use_vlm and len(unknown_indices) >= 2:
            # Group unknowns greedily by 256d ArcFace cosine so VLM runs on <= 6 clean medoids
            u_embs = arc_embs[unknown_indices]
            u_clusters: list[dict[str, Any]] = []
            u_centroids: list[np.ndarray] = []
            for local_pos, orig_idx in enumerate(unknown_indices):
                vec = u_embs[local_pos]
                if not u_centroids:
                    u_centroids.append(vec.copy())
                    u_clusters.append({"cluster_id": 1, "members": [orig_idx], "medoid_idx": orig_idx})
                    continue
                sims = [float(np.dot(vec, c)) for c in u_centroids]
                bc = int(np.argmax(sims))
                if sims[bc] >= 0.72 or len(u_centroids) >= 6:
                    u_clusters[bc]["members"].append(orig_idx)
                    u_clusters[bc]["count"] = len(u_clusters[bc]["members"])
                    mean_v = arc_embs[u_clusters[bc]["members"]].mean(axis=0)
                    u_centroids[bc] = mean_v / max(float(np.linalg.norm(mean_v)), 1e-8)
                else:
                    u_centroids.append(vec.copy())
                    u_clusters.append({
                        "cluster_id": len(u_clusters) + 1,
                        "members": [orig_idx],
                        "medoid_idx": orig_idx,
                        "count": 1,
                    })
            for uc in u_clusters:
                uc["count"] = len(uc["members"])

            sheet = self._build_contact_sheet_pil(img, boxes, u_clusters)
            vlm_res = self.local_vlm.classify_contact_sheet(
                sheet,
                [uc["cluster_id"] for uc in u_clusters],
                catalog,
            )
            if vlm_res:
                vlm_model_used = "gemma-4-e4b-local"
                for uc in u_clusters:
                    cid = uc["cluster_id"]
                    if cid not in vlm_res:
                        continue
                    v = vlm_res[cid]
                    for orig_idx in uc["members"]:
                        box_results[orig_idx] = {
                            "sku_id": v["sku_id"],
                            "is_valid_drink": v["is_valid_drink"],
                            "confidence": round(float(v["confidence"]), 3),
                            "source": "gemma4_local",
                        }

        # --- Aggregate final boxes, SKU breakdown, and UI clusters ---
        final_boxes: list[dict[str, Any]] = []
        sku_agg: dict[str, dict[str, Any]] = {}
        sku_members: dict[str, list[int]] = {}
        rejected_count = 0

        for i in range(n):
            info = box_results[i]
            if not info["is_valid_drink"] or info["sku_id"] == REJECT_LABEL:
                rejected_count += 1
                continue

            sku_meta = cat_map.get(info["sku_id"], fallback_sku)
            mult = max(1, int(sku_meta["default_multiplier"]))
            unit_cost = float(sku_meta["unit_cost_brl"])
            det_c = int(det_classes[i]) if det_classes is not None and i < len(det_classes) else -1
            # Safety: honor Stage-1 pack_6x / fardo_12x multiplier if SKU matches
            if det_c == 2 and mult == 1:
                mult = 6
            elif det_c == 3 and mult == 1:
                mult = 12

            sid = sku_meta["sku_id"]
            b_idx = len(final_boxes)
            sku_members.setdefault(sid, []).append(b_idx)

            final_boxes.append({
                "box_idx": b_idx,
                "xyxy": [round(float(v), 1) for v in boxes[i][:4]],
                "score": round(float(scores[i]), 3),
                "sku_conf": info["confidence"],
                "det_cls": det_c,
                "cluster_id": 0,  # filled below
                "sku_id": sid,
                "short_name": sku_meta["short_name"],
                "name": sku_meta["name"],
                "color": sku_meta["color"],
                "multiplier": mult,
                "unit_cost_brl": unit_cost,
                "source": info["source"],
            })

            agg = sku_agg.setdefault(
                sid,
                {
                    "sku_id": sid,
                    "name": sku_meta["name"],
                    "short_name": sku_meta["short_name"],
                    "color": sku_meta["color"],
                    "category": sku_meta["category"],
                    "count": 0,
                    "multiplier": mult,
                    "units": 0,
                    "unit_cost_brl": unit_cost,
                    "subtotal_brl": 0.0,
                },
            )
            agg["count"] += 1
            agg["units"] += mult
            agg["subtotal_brl"] = round(agg["subtotal_brl"] + unit_cost, 2)

        breakdown = sorted(sku_agg.values(), key=lambda x: x["subtotal_brl"], reverse=True)
        clusters: list[dict[str, Any]] = []
        for cid, agg in enumerate(breakdown, start=1):
            mems = sku_members.get(agg["sku_id"], [])
            for b_idx in mems:
                final_boxes[b_idx]["cluster_id"] = cid
            clusters.append({
                "cluster_id": cid,
                "sku_id": agg["sku_id"],
                "name": agg["name"],
                "short_name": agg["short_name"],
                "color": agg["color"],
                "count": agg["count"],
                "multiplier": agg["multiplier"],
                "units": agg["units"],
                "unit_cost_brl": agg["unit_cost_brl"],
                "subtotal_brl": agg["subtotal_brl"],
                "is_valid_drink": True,
                "source": "siglino_arcface",
                "member_indices": mems,
            })

        if rejected_count > 0:
            clusters.append({
                "cluster_id": len(clusters) + 1,
                "sku_id": REJECT_LABEL,
                "name": "Ignorado",
                "count": rejected_count,
                "is_valid_drink": False,
                "source": "arcface_reject",
                "reason": "hard negative filter",
            })

        total_units = sum(x["units"] for x in breakdown)
        total_brl = round(sum(x["subtotal_brl"] for x in breakdown), 2)
        classify_ms = int((time.perf_counter() - t_cls) * 1000)

        return {
            "boxes": final_boxes,
            "clusters": clusters,
            "sku_breakdown": breakdown,
            "total_boxes": len(final_boxes),
            "total_units": total_units,
            "total_brl": total_brl,
            "proto_hits": proto_hits,
            "vlm_cost_usd": 0.0,
            "vlm_model_used": vlm_model_used,
            "classify_ms": classify_ms,
        }


# Backwards-compat alias
HybridSkuEngine = FrontierSkuEngine
