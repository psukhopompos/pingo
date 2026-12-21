"""Frontier Stage-2 SigLino (DINOv3 + SigLIP2-NaFlex + Spatial LAB Color) + Sub-Center ArcFace Trainer.

Usage (Phase 3, once GPU/MPS is free):
    python3 train_sku_frontier.py \
        --data-dir ./dataset_v3 \
        --dino-model facebook/dinov3-vitl16-pretrain-lvd1689m \
        --siglip-model google/siglip2-base-patch16-naflex \
        --epochs 60
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageOps
from sklearn.metrics import f1_score
from transformers import AutoImageProcessor, AutoModel, AutoProcessor

import catalog
import db

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
DEFAULT_DATA_DIR = Path("./dataset_v3")
DEFAULT_DINO_ID = "facebook/dinov3-vitl16-pretrain-lvd1689m"
DEFAULT_SIGLIP_ID = "google/siglip2-base-patch16-naflex"
DEFAULT_OUT_PT = Path(__file__).resolve().parent / "models" / "sku_arcface_v3.pt"
PROTO_SOURCE = "siglino_real_v3"
REJECT_LABEL = "__reject__"


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_spatial_lab_hist(img: Image.Image) -> np.ndarray:
    """64-dim L2-normalized spatial LAB color histogram.

    - Upper cap / neck zone (top 35%): 32 bins (L:8, A:12, B:12)
    - Middle label zone (30%..75%):    32 bins (L:8, A:12, B:12)
    """
    rgb = np.asarray(img.convert("RGB"), dtype=np.uint8)
    if rgb.ndim != 3 or rgb.shape[0] < 4 or rgb.shape[1] < 4:
        return np.zeros((64,), dtype=np.float32)

    h = rgb.shape[0]
    top_end = max(2, int(round(h * 0.35)))
    mid_start = max(0, min(h - 2, int(round(h * 0.30))))
    mid_end = max(mid_start + 2, int(round(h * 0.75)))

    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    zones = [lab[:top_end, :, :], lab[mid_start:mid_end, :, :]]
    feats: list[np.ndarray] = []

    for zone in zones:
        l_h = cv2.calcHist([zone], [0], None, [8], [0, 256]).ravel()
        a_h = cv2.calcHist([zone], [1], None, [12], [0, 256]).ravel()
        b_h = cv2.calcHist([zone], [2], None, [12], [0, 256]).ravel()
        z_vec = np.concatenate([l_h, a_h, b_h]).astype(np.float32)
        z_norm = float(np.linalg.norm(z_vec))
        if z_norm > 1e-8:
            z_vec /= z_norm
        feats.append(z_vec)

    out = np.concatenate(feats).astype(np.float32)
    n = float(np.linalg.norm(out))
    if n > 1e-8:
        out /= n
    return out


def _unwrap_feature_tensor(out: Any) -> torch.Tensor:
    """Safely extract 2D feature tensor across transformers 4.x / 5.x outputs."""
    if isinstance(out, torch.Tensor):
        feat = out
    elif getattr(out, "pooler_output", None) is not None:
        feat = out.pooler_output
    elif getattr(out, "last_hidden_state", None) is not None:
        feat = out.last_hidden_state[:, 0]
    elif isinstance(out, (tuple, list)) and len(out) > 0:
        feat = out[0]
        if feat.ndim == 3:
            feat = feat[:, 0]
    else:
        raise TypeError(f"Unsupported model output type: {type(out)}")
    if feat.ndim == 3:
        feat = feat[:, 0]
    return feat


class SigLinoExtractor:
    """Offline-first Frontier SigLino + Spatial LAB Color descriptor extractor.

    Concatenates L2-normalized:
      - DINOv3 global features (vitl16=1024d, vits16=384d)
      - SigLIP2 NaFlex vision features (768d, native aspect ratio)
      - Spatial LAB color histogram (64d: cap/neck 32d + label 32d)
    Total: 1856d (with vitl16) or 1216d (with vits16).
    """

    def __init__(
        self,
        dino_model_id: str = DEFAULT_DINO_ID,
        siglip_model_id: str = DEFAULT_SIGLIP_ID,
        device: str | None = None,
        use_fp16: bool | None = None,
        siglip_max_patches: int = 96,
    ) -> None:
        self.dino_model_id = dino_model_id
        self.siglip_model_id = siglip_model_id
        self.siglip_max_patches = int(siglip_max_patches)
        if device is None:
            self.device = "mps" if torch.backends.mps.is_available() else "cpu"
        else:
            self.device = device
        self.use_fp16 = (self.device == "mps") if use_fp16 is None else use_fp16
        self.target_dtype = torch.float16 if self.use_fp16 else torch.float32

        self.dino_proc = AutoImageProcessor.from_pretrained(dino_model_id, local_files_only=True)
        self.dino_model = AutoModel.from_pretrained(dino_model_id, local_files_only=True).to(self.device).eval()
        if self.use_fp16:
            self.dino_model = self.dino_model.half()

        self.siglip_proc = AutoProcessor.from_pretrained(siglip_model_id, local_files_only=True)
        self.siglip_model = AutoModel.from_pretrained(siglip_model_id, local_files_only=True).to(self.device).eval()
        if self.use_fp16:
            self.siglip_model = self.siglip_model.half()

        self.dino_dim = int(getattr(self.dino_model.config, "hidden_size", 1024))
        self.siglip_dim = int(
            getattr(getattr(self.siglip_model.config, "vision_config", None), "hidden_size", 768)
        )
        self.color_dim = 64
        self.total_dim = self.dino_dim + self.siglip_dim + self.color_dim

    def _move_inputs(self, batch: dict[str, Any]) -> dict[str, Any]:
        moved: dict[str, Any] = {}
        for k, v in batch.items():
            if isinstance(v, torch.Tensor):
                if v.is_floating_point():
                    moved[k] = v.to(self.device, dtype=self.target_dtype)
                else:
                    moved[k] = v.to(self.device)
            else:
                moved[k] = v
        return moved

    @torch.no_grad()
    def extract_batch(self, images: list[Image.Image], batch_size: int = 16) -> np.ndarray:
        if not images:
            return np.zeros((0, self.total_dim), dtype=np.float32)

        all_chunks: list[np.ndarray] = []
        for i in range(0, len(images), batch_size):
            batch_imgs = [im.convert("RGB") for im in images[i : i + batch_size]]

            # 1) DINOv3 global features (pooler_output or CLS token fallback)
            d_inp = self._move_inputs(self.dino_proc(images=batch_imgs, return_tensors="pt"))
            d_out = self.dino_model(**d_inp)
            d_feat = F.normalize(_unwrap_feature_tensor(d_out).float(), dim=-1)

            # 2) SigLIP2 NaFlex native-aspect-ratio features (capped patches for fast mobile latency)
            s_inp = self._move_inputs(
                self.siglip_proc(
                    images=batch_imgs,
                    return_tensors="pt",
                    max_num_patches=self.siglip_max_patches,
                )
            )
            s_raw = self.siglip_model.get_image_features(**s_inp)
            s_feat = F.normalize(_unwrap_feature_tensor(s_raw).float(), dim=-1)

            # 3) 64-dim spatial LAB color histogram
            c_arr = np.stack([compute_spatial_lab_hist(im) for im in batch_imgs], axis=0)
            c_feat = torch.from_numpy(c_arr).to(device=d_feat.device, dtype=torch.float32)
            c_feat = F.normalize(c_feat, dim=-1)

            concat = torch.cat([d_feat, s_feat, c_feat], dim=-1)
            concat = F.normalize(concat, dim=-1)
            all_chunks.append(concat.cpu().numpy().astype(np.float32))

        return np.vstack(all_chunks)


class ArcFaceProjectionHead(nn.Module):
    """MLP projection head mapping SigLino-Color descriptor -> L2-normalized 256d hypersphere."""

    def __init__(self, in_dim: int = 1856, hidden_dim: int = 512, emb_dim: int = 256, dropout: float = 0.25) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, emb_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.net(x), dim=-1)


class SubCenterArcFaceLoss(nn.Module):
    """Sub-Center ArcFace with K sub-centers per class to absorb front/back/pack pose variance."""

    def __init__(
        self,
        in_features: int,
        num_classes: int,
        k: int = 2,
        s: float = 24.0,
        m: float = 0.35,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.num_classes = num_classes
        self.k = k
        self.s = s
        self.m = m

        self.weight = nn.Parameter(torch.empty(num_classes * k, in_features))
        nn.init.xavier_uniform_(self.weight)

        self.cos_m = math.cos(m)
        self.sin_m = math.sin(m)
        self.th = math.cos(math.pi - m)
        self.mm = math.sin(math.pi - m) * m

    def forward(
        self,
        embeddings: torch.Tensor,
        labels: torch.Tensor,
        sample_weights: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        emb_norm = F.normalize(embeddings, dim=-1)
        w_norm = F.normalize(self.weight, dim=-1)
        cos_all = F.linear(emb_norm, w_norm)  # (B, C*K)
        cos_max = cos_all.view(-1, self.num_classes, self.k).max(dim=2).values  # (B, C)
        cos_max = cos_max.clamp(-1.0 + 1e-6, 1.0 - 1e-6)

        sine = torch.sqrt((1.0 - cos_max.pow(2)).clamp(min=1e-7))
        phi = cos_max * self.cos_m - sine * self.sin_m
        phi = torch.where(cos_max > self.th, phi, cos_max - self.mm)

        one_hot = F.one_hot(labels, num_classes=self.num_classes).to(dtype=cos_max.dtype)
        logits = (one_hot * phi) + ((1.0 - one_hot) * cos_max)
        logits = logits * self.s

        per_sample = F.cross_entropy(logits, labels, reduction="none", label_smoothing=0.05)
        if sample_weights is not None:
            loss = (per_sample * sample_weights).sum() / sample_weights.sum().clamp(min=1e-6)
        else:
            loss = per_sample.mean()
        return loss, cos_max * self.s


@dataclass
class SampleRecord:
    path: Path
    label: str
    weight: float
    source: str  # real_hero | real_scene | aug_crop | hard_neg


def _iter_images(directory: Path) -> list[Path]:
    if not directory.exists():
        return []
    return sorted(p for p in directory.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS)


def _rgba_to_rgb(im: Image.Image, bg: tuple[int, int, int] = (145, 148, 152)) -> Image.Image:
    """Alpha-composite RGBA cutouts cleanly onto a neutral fridge-gray background."""
    if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
        rgba = im.convert("RGBA")
        canvas = Image.new("RGB", rgba.size, bg)
        canvas.paste(rgba, mask=rgba.split()[-1])
        return canvas
    return im.convert("RGB")


def _iter_real_hero_entries(hero_dir: Path) -> list[tuple[str, Path]]:
    """Support flat real_sku_bank/ with index.json AND legacy subdir layouts."""
    if not hero_dir.exists():
        return []
    entries: list[tuple[str, Path]] = []
    idx_path = hero_dir / "index.json"
    if idx_path.exists():
        try:
            meta = json.loads(idx_path.read_text())
            for item in meta:
                fname = item.get("file")
                sid = item.get("sku_id")
                if not fname or not sid:
                    continue
                p = hero_dir / fname
                if p.exists():
                    entries.append((catalog.resolve_sku_id(str(sid)), p))
            if entries:
                return entries
        except Exception as exc:
            print(f"[warn] failed parsing {idx_path}: {exc}")

    # Fallback: subdirectory layout real_sku_bank/<sku_id>/*.png
    for sku_dir in sorted(p for p in hero_dir.iterdir() if p.is_dir()):
        label = catalog.resolve_sku_id(sku_dir.name)
        for img_p in _iter_images(sku_dir):
            entries.append((label, img_p))
    return entries


def collect_samples(data_dir: Path, include_reject: bool = False) -> list[SampleRecord]:
    samples: list[SampleRecord] = []

    # 1) Real hero cutouts (5x weight) — supports flat index.json + subdir layouts
    hero_dir = data_dir / "real_sku_bank"
    for label, img_p in _iter_real_hero_entries(hero_dir):
        samples.append(SampleRecord(path=img_p, label=label, weight=5.0, source="real_hero"))

    # 2) Optional real scene crops (3x weight)
    for scene_folder in ("real_scene_crops", "scene_crops"):
        s_dir = data_dir / scene_folder
        if s_dir.exists():
            for sku_dir in sorted(p for p in s_dir.iterdir() if p.is_dir()):
                label = catalog.resolve_sku_id(sku_dir.name)
                for img_p in _iter_images(sku_dir):
                    samples.append(SampleRecord(path=img_p, label=label, weight=3.0, source="real_scene"))

    # 3) Augmented / training crops (1x weight; 3x if filename marks real/scene)
    aug_dir = data_dir / "sku_train_crops"
    if aug_dir.exists():
        for sku_dir in sorted(p for p in aug_dir.iterdir() if p.is_dir()):
            raw_name = sku_dir.name
            is_rej = raw_name in (REJECT_LABEL, "reject", "hard_neg")
            if is_rej and not include_reject:
                continue
            label = REJECT_LABEL if is_rej else catalog.resolve_sku_id(raw_name)
            for img_p in _iter_images(sku_dir):
                name_low = img_p.name.lower()
                if "real" in name_low or "scene" in name_low:
                    samples.append(SampleRecord(path=img_p, label=label, weight=3.0, source="real_scene"))
                else:
                    samples.append(SampleRecord(path=img_p, label=label, weight=1.0, source="aug_crop"))

    # 4) Hard negatives -> __reject__ (disabled by default to avoid real-vs-cutout domain shortcut)
    if include_reject:
        neg_dir = data_dir / "hard_neg_crops"
        if neg_dir.exists():
            for img_p in _iter_images(neg_dir):
                samples.append(SampleRecord(path=img_p, label=REJECT_LABEL, weight=2.5, source="hard_neg"))

    return samples


def stratified_split(
    samples: list[SampleRecord], val_frac: float = 0.2, seed: int = 42
) -> tuple[list[SampleRecord], list[SampleRecord]]:
    """Per-SKU split guaranteeing >=1 train sample and preferring >=1 real val sample when possible."""
    rng = random.Random(seed)
    by_label: dict[str, list[SampleRecord]] = {}
    for s in samples:
        by_label.setdefault(s.label, []).append(s)

    train: list[SampleRecord] = []
    val: list[SampleRecord] = []

    for label in sorted(by_label.keys()):
        items = list(by_label[label])
        rng.shuffle(items)
        if len(items) == 1:
            train.extend(items)
            continue

        # Ensure real hero cutouts are split cleanly when >= 2 exist
        real_items = [x for x in items if x.source == "real_hero"]
        other_items = [x for x in items if x.source != "real_hero"]
        n_val = max(1, int(round(len(items) * val_frac)))

        chosen_val: list[SampleRecord] = []
        if len(real_items) >= 2:
            chosen_val.append(real_items.pop())
        pool = real_items + other_items
        rng.shuffle(pool)
        while len(chosen_val) < n_val and len(pool) > 1:
            chosen_val.append(pool.pop())

        val.extend(chosen_val)
        train.extend(pool)

    return train, val


def load_images_safe(records: list[SampleRecord]) -> tuple[list[Image.Image], list[SampleRecord]]:
    imgs: list[Image.Image] = []
    kept: list[SampleRecord] = []
    for rec in records:
        try:
            with Image.open(rec.path) as im:
                imgs.append(_rgba_to_rgb(im).copy())
            kept.append(rec)
        except Exception as exc:
            print(f"[warn] skipping unreadable image {rec.path}: {exc}")
    return imgs, kept


def evaluate(
    head: ArcFaceProjectionHead,
    criterion: SubCenterArcFaceLoss,
    x_val: np.ndarray,
    y_val: np.ndarray,
    class_names: list[str],
    device: str,
) -> dict[str, Any]:
    if len(x_val) == 0:
        return {"top1": 0.0, "macro_f1": 0.0, "reject_recall": None, "val_count": 0}

    head.eval()
    criterion.eval()
    with torch.no_grad():
        tx = torch.from_numpy(x_val).to(device)
        z = head(tx)
        w_norm = F.normalize(criterion.weight, dim=-1)
        cos_all = F.linear(z, w_norm)
        cos_max = cos_all.view(-1, criterion.num_classes, criterion.k).max(dim=2).values
        preds = cos_max.argmax(dim=1).cpu().numpy()

    top1 = float((preds == y_val).mean())
    macro_f1 = float(f1_score(y_val, preds, average="macro", zero_division=0))

    reject_recall: float | None = None
    if REJECT_LABEL in class_names:
        r_idx = class_names.index(REJECT_LABEL)
        r_mask = y_val == r_idx
        if r_mask.any():
            reject_recall = float((preds[r_mask] == r_idx).mean())

    return {
        "top1": round(top1, 4),
        "macro_f1": round(macro_f1, 4),
        "reject_recall": round(reject_recall, 4) if reject_recall is not None else None,
        "val_count": int(len(y_val)),
    }


def seed_global_prototypes(
    extractor: SigLinoExtractor,
    head: ArcFaceProjectionHead,
    data_dir: Path,
    device: str,
    batch_size: int = 16,
) -> int:
    """Seed SQLite sku_prototypes (venue_id='global', source='siglino_real_v3') using 256d ArcFace embeddings."""
    db.init_db()
    conn = db.get_conn()
    conn.execute("DELETE FROM sku_prototypes WHERE venue_id = 'global' AND source IN ('sku_bank_v1', ?)", (PROTO_SOURCE,))
    conn.commit()
    conn.close()

    hero_dir = data_dir / "real_sku_bank"
    hero_entries = _iter_real_hero_entries(hero_dir)
    if not hero_entries:
        print(f"[warn] no hero cutouts found in {hero_dir}; skipping DB prototype seeding.")
        return 0

    by_sku: dict[str, list[Path]] = {}
    for sku_id, p in hero_entries:
        by_sku.setdefault(sku_id, []).append(p)

    head.eval()
    total = 0
    for sku_id, paths in sorted(by_sku.items()):
        variants: list[Image.Image] = []
        for p in paths:
            try:
                with Image.open(p) as im:
                    rgb = _rgba_to_rgb(im).copy()
                variants.append(rgb)
                # Exposure + tight-crop variants (preserve readable text — no horizontal mirror!)
                arr = np.asarray(rgb, dtype=np.float32)
                variants.append(Image.fromarray(np.clip(arr * 0.85, 0, 255).astype(np.uint8)))
                variants.append(Image.fromarray(np.clip(arr * 1.15, 0, 255).astype(np.uint8)))
                rw, rh = rgb.size
                if rw > 40 and rh > 40:
                    dx, dy = int(rw * 0.05), int(rh * 0.05)
                    variants.append(rgb.crop((dx, dy, rw - dx, rh - dy)))
                    # Occluded back-row top-45% cap/upper-label prototype
                    variants.append(rgb.crop((0, 0, rw, max(16, int(rh * 0.45)))))
            except Exception as exc:
                print(f"[warn] failed reading hero {p}: {exc}")
        if not variants:
            continue

        desc = extractor.extract_batch(variants, batch_size=batch_size)
        with torch.no_grad():
            z = head(torch.from_numpy(desc).to(device)).cpu().numpy().astype(np.float32)

        n = db.add_sku_prototypes("global", sku_id, PROTO_SOURCE, z, max_per_venue=1500)
        total += n
        print(f"  seeded {sku_id:24s}: {n} prototypes ({PROTO_SOURCE})")

    print(f"[seed] total global {PROTO_SOURCE} prototypes: {total}")
    return total


def main() -> None:
    ap = argparse.ArgumentParser(description="Train Frontier SigLino + Sub-Center ArcFace SKU head")
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    ap.add_argument("--dino-model", type=str, default=DEFAULT_DINO_ID)
    ap.add_argument("--siglip-model", type=str, default=DEFAULT_SIGLIP_ID)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT_PT)
    ap.add_argument("--epochs", type=int, default=28)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--extract-batch-size", type=int, default=16)
    ap.add_argument("--siglip-max-patches", type=int, default=96)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-2)
    ap.add_argument("--hidden-dim", type=int, default=512)
    ap.add_argument("--emb-dim", type=int, default=256)
    ap.add_argument("--sub-centers", type=int, default=2)
    ap.add_argument("--margin", type=float, default=0.35)
    ap.add_argument("--scale", type=float, default=24.0)
    ap.add_argument("--val-frac", type=float, default=0.20)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", type=str, default=None)
    ap.add_argument("--include-reject", action="store_true")
    ap.add_argument("--no-seed-db", action="store_true")
    args = ap.parse_args()

    set_seed(args.seed)
    t0 = time.time()

    all_samples = collect_samples(args.data_dir, include_reject=args.include_reject)
    if not all_samples:
        raise SystemExit(f"No training samples found under {args.data_dir}")

    class_names = sorted({s.label for s in all_samples})
    label_to_idx = {c: i for i, c in enumerate(class_names)}
    print(f"[data] found {len(all_samples)} samples across {len(class_names)} classes: {class_names}")

    train_recs, val_recs = stratified_split(all_samples, val_frac=args.val_frac, seed=args.seed)
    print(f"[split] train={len(train_recs)} val={len(val_recs)}")

    train_imgs, train_recs = load_images_safe(train_recs)
    val_imgs, val_recs = load_images_safe(val_recs)

    # Augment every real_hero cutout in train with top-45% & top-60% crops for occluded back rows
    extra_imgs: list[Image.Image] = []
    extra_recs: list[SampleRecord] = []
    for im, rec in zip(train_imgs, train_recs):
        if rec.source == "real_hero":
            rw, rh = im.size
            if rw > 24 and rh > 32:
                for frac in (0.45, 0.60):
                    extra_imgs.append(im.crop((0, 0, rw, max(16, int(rh * frac)))))
                    extra_recs.append(SampleRecord(path=rec.path, label=rec.label, weight=3.0, source="real_hero_top"))
    if extra_imgs:
        train_imgs.extend(extra_imgs)
        train_recs.extend(extra_recs)
        print(f"[aug] added {len(extra_imgs)} occluded top-crop hero samples (train={len(train_recs)})")

    extractor = SigLinoExtractor(
        dino_model_id=args.dino_model,
        siglip_model_id=args.siglip_model,
        device=args.device,
        siglip_max_patches=args.siglip_max_patches,
    )
    print(
        f"[siglino] device={extractor.device} dino={extractor.dino_dim}d "
        f"siglip={extractor.siglip_dim}d color={extractor.color_dim}d total={extractor.total_dim}d"
    )

    x_train = extractor.extract_batch(train_imgs, batch_size=args.extract_batch_size)
    y_train = np.array([label_to_idx[r.label] for r in train_recs], dtype=np.int64)
    w_train = np.array([r.weight for r in train_recs], dtype=np.float32)

    x_val = extractor.extract_batch(val_imgs, batch_size=args.extract_batch_size)
    y_val = np.array([label_to_idx[r.label] for r in val_recs], dtype=np.int64)

    device = extractor.device
    head = ArcFaceProjectionHead(
        in_dim=extractor.total_dim,
        hidden_dim=args.hidden_dim,
        emb_dim=args.emb_dim,
        dropout=0.35,
    ).to(device)
    criterion = SubCenterArcFaceLoss(
        in_features=args.emb_dim,
        num_classes=len(class_names),
        k=args.sub_centers,
        s=args.scale,
        m=args.margin,
    ).to(device)

    optimizer = torch.optim.AdamW(
        list(head.parameters()) + list(criterion.parameters()),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs))

    tx_all = torch.from_numpy(x_train).to(device)
    ty_all = torch.from_numpy(y_train).to(device)
    tw_all = torch.from_numpy(w_train).to(device)

    best_score = -1.0
    best_metrics: dict[str, Any] = {}
    best_head_state: dict[str, torch.Tensor] | None = None
    best_crit_state: dict[str, torch.Tensor] | None = None

    n_train = len(x_train)
    for epoch in range(1, args.epochs + 1):
        head.train()
        criterion.train()
        perm = torch.randperm(n_train, device=device)
        epoch_loss = 0.0
        steps = 0

        for start in range(0, n_train, args.batch_size):
            idx = perm[start : start + args.batch_size]
            bx, by, bw = tx_all[idx], ty_all[idx], tw_all[idx]

            # Regularized feature-space jitter to prevent cutout overfitting
            bx = F.normalize(bx + 0.03 * torch.randn_like(bx), dim=-1)

            optimizer.zero_grad(set_to_none=True)
            emb = head(bx)
            loss, _ = criterion(emb, by, sample_weights=bw)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(head.parameters()) + list(criterion.parameters()), 5.0)
            optimizer.step()

            epoch_loss += float(loss.item())
            steps += 1

        scheduler.step()

        if epoch == 1 or epoch % 5 == 0 or epoch == args.epochs:
            metrics = evaluate(head, criterion, x_val, y_val, class_names, device)
            score = (metrics["macro_f1"] + metrics["top1"]) * 0.5
            if score >= best_score:
                best_score = score
                best_metrics = metrics
                best_head_state = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
                best_crit_state = {k: v.detach().cpu().clone() for k, v in criterion.state_dict().items()}
            print(
                f"  epoch {epoch:03d}/{args.epochs} loss={epoch_loss / max(1, steps):.4f} "
                f"val_top1={metrics['top1']:.4f} macro_f1={metrics['macro_f1']:.4f} "
                f"reject_rec={metrics['reject_recall']}"
            )

    if best_head_state is not None:
        head.load_state_dict(best_head_state)
    if best_crit_state is not None:
        criterion.load_state_dict(best_crit_state)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    config = {
        "dino_model_id": args.dino_model,
        "siglip_model_id": args.siglip_model,
        "siglip_max_patches": args.siglip_max_patches,
        "include_reject": bool(args.include_reject),
        "dino_dim": extractor.dino_dim,
        "siglip_dim": extractor.siglip_dim,
        "color_dim": extractor.color_dim,
        "in_dim": extractor.total_dim,
        "hidden_dim": args.hidden_dim,
        "emb_dim": args.emb_dim,
        "sub_centers_k": args.sub_centers,
        "margin": args.margin,
        "scale": args.scale,
        "epochs": args.epochs,
        "lr": args.lr,
        "train_count": len(train_recs),
        "val_count": len(val_recs),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    checkpoint = {
        "head_state_dict": head.state_dict(),
        "criterion_weight": criterion.weight.detach().cpu(),
        "class_names": class_names,
        "in_dim": extractor.total_dim,
        "hidden_dim": args.hidden_dim,
        "emb_dim": args.emb_dim,
        "sub_centers_k": args.sub_centers,
        "eval_metrics": best_metrics,
        "config": config,
    }
    torch.save(checkpoint, args.out)
    metrics_path = args.out.with_name(args.out.stem + "_metrics.json")
    metrics_path.write_text(json.dumps({"eval_metrics": best_metrics, "class_names": class_names, "config": config}, indent=2))
    print(f"[saved] {args.out} & {metrics_path}")

    if not args.no_seed_db:
        seed_global_prototypes(extractor, head, args.data_dir, device=device, batch_size=args.extract_batch_size)


if __name__ == "__main__":
    main()
