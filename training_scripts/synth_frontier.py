#!/usr/bin/env python3
"""
CPU-only dense multi-row synthetic bar/fridge/cold-room dataset generator.
Generates:
  - 1,200 images + YOLO 4-class labels in synth_frontier/{images,labels}/
  - 45 augmented Stage-2 SKU crops per SKU (+ __reject__) in sku_train_crops/<sku_id>/
  - 6-image sanity preview in synth_frontier_preview.jpg

Class mapping (exact 4-class YOLO format):
  0: bottle
  1: can
  2: pack_6x
  3: fardo_12x

STRICTLY excludes Golden-12, Holdout-18, real_scenes_val, and 59ef30d93a83.jpg.
Zero GPU / PyTorch / MPS usage.
"""

from __future__ import annotations

import json
import math
import os
import random
import re
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter

ROOT = Path("./dataset_v3")
MANIFEST_PATH = ROOT / "manifest_v3.json"
RAW_DIR = ROOT / "raw"
SKU_BANK_DIR = ROOT / "real_sku_bank"
V2_SKU_BANK_DIR = Path("./dataset_v2/stress_suite/sku_bank")
HARD_NEG_DIR = ROOT / "hard_neg_crops"

OUT_DIR = ROOT / "synth_frontier"
OUT_IMAGES = OUT_DIR / "images"
OUT_LABELS = OUT_DIR / "labels"
CROPS_DIR = ROOT / "sku_train_crops"
PREVIEW_PATH = ROOT / "synth_frontier_preview.jpg"

CLASS_NAMES = {0: "bottle", 1: "can", 2: "pack_6x", 3: "fardo_12x"}
CLASS_COLORS_RGB = {
    0: (34, 197, 94),   # green: bottle
    1: (245, 158, 11),  # amber: can
    2: (168, 85, 247),  # purple: pack_6x
    3: (6, 182, 212),   # cyan: fardo_12x
}

NUM_IMAGES = 1200
CROPS_PER_SKU = 45
NUM_WORKERS = min(6, max(2, (os.cpu_count() or 4) - 2))
CANVAS_SIZES = [
    (960, 960),
    (960, 1280),
    (960, 1280),
    (1280, 960),
]

# Explicit exclusion guard
FORBIDDEN_FILENAMES = {
    "59ef30d93a83.jpg",
}


def kind_to_class_id(kind: str) -> int:
    if kind == "bottle":
        return 0
    if kind == "can":
        return 1
    if kind == "pack_6x":
        return 2
    if kind == "fardo_12x":
        return 3
    raise ValueError(f"Unknown container kind: {kind}")


def infer_sku_id_from_filename(name: str) -> str:
    stem = Path(name).stem
    m = re.match(r"^(.*?)_\d{2}$", stem)
    return m.group(1) if m else stem


def infer_kind_from_sku(sku_id: str, observed_skus: dict) -> str:
    if sku_id in observed_skus:
        return observed_skus[sku_id]["kind"]
    if sku_id.startswith("fardo_"):
        return "fardo_12x"
    if sku_id.startswith("pack_"):
        return "pack_6x"
    if any(sku_id.startswith(p) for p in ("fys_", "coca_", "redbull_", "xeque_mate")):
        return "can"
    return "bottle"


def trim_rgba(img: Image.Image, alpha_thresh: int = 16) -> Image.Image:
    rgba = img.convert("RGBA")
    arr = np.array(rgba)
    a = arr[..., 3]
    ys, xs = np.where(a > alpha_thresh)
    if len(ys) == 0:
        return rgba
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    pad = 2
    x0 = max(0, x0 - pad)
    y0 = max(0, y0 - pad)
    x1 = min(arr.shape[1], x1 + pad)
    y1 = min(arr.shape[0], y1 + pad)
    return Image.fromarray(arr[y0:y1, x0:x1], mode="RGBA")


def rgb_to_soft_rgba(img: Image.Image, corner_frac: float = 0.08, feather_px: int = 6) -> Image.Image:
    rgb = img.convert("RGB")
    w, h = rgb.size
    mask = Image.new("L", (w, h), 0)
    draw = ImageDraw.Draw(mask)
    r = max(4, int(min(w, h) * corner_frac))
    draw.rounded_rectangle([2, 2, w - 3, h - 3], radius=r, fill=255)
    mask = mask.filter(ImageFilter.GaussianBlur(radius=feather_px * 0.5))
    rgba = rgb.convert("RGBA")
    rgba.putalpha(mask)
    return rgba


def load_sku_catalog(manifest: dict) -> List[dict]:
    observed = manifest.get("observed_skus", {})
    by_sku: Dict[str, List[str]] = {}

    for p in sorted(SKU_BANK_DIR.glob("*.png")):
        sku_id = infer_sku_id_from_filename(p.name)
        by_sku.setdefault(sku_id, []).append(str(p))

    # Fallback to v2 sku_bank only for target SKUs completely missing from real_sku_bank
    v2_fallback_map = {
        "pack_amstel_6x": "*6-pack_amstel*.png",
    }
    for sku_id, pattern in v2_fallback_map.items():
        if sku_id not in by_sku and V2_SKU_BANK_DIR.exists():
            hits = sorted(V2_SKU_BANK_DIR.glob(pattern))
            if hits:
                by_sku[sku_id] = [str(h) for h in hits]

    catalog = []
    for sku_id in sorted(by_sku.keys()):
        kind = infer_kind_from_sku(sku_id, observed)
        cls_id = kind_to_class_id(kind)
        catalog.append({
            "sku_id": sku_id,
            "kind": kind,
            "cls_id": cls_id,
            "paths": by_sku[sku_id],
        })
    return catalog


def load_train_bg_paths(manifest: dict) -> List[str]:
    val_files = {x["file"] for x in manifest.get("real_scenes_val", [])}
    excluded = set(FORBIDDEN_FILENAMES) | val_files
    bg_paths = []
    for item in manifest.get("real_scenes_train", []):
        fn = item["file"]
        if fn in excluded:
            continue
        p = RAW_DIR / fn
        if p.exists():
            bg_paths.append(str(p))
    return bg_paths


def load_hard_neg_paths() -> List[str]:
    if not HARD_NEG_DIR.exists():
        return []
    return sorted(
        str(p) for p in HARD_NEG_DIR.iterdir()
        if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )


def make_procedural_background(w: int, h: int, rng: random.Random) -> Tuple[np.ndarray, np.ndarray, str]:
    """Generate realistic bar/fridge/cold-room interior background (BGR uint8) + ambient tint."""
    style = rng.choice(["white_fridge", "dark_coldroom", "amber_bar", "cyan_cooler", "steel_shelf"])
    yy = np.linspace(0, 1, h, dtype=np.float32)[:, None]
    xx = np.linspace(0, 1, w, dtype=np.float32)[None, :]

    if style == "white_fridge":
        base = np.array([218, 214, 206], dtype=np.float32)  # cool off-white BGR
        vign = 1.0 - 0.30 * (np.abs(xx - 0.5) * 1.8) ** 2 - 0.22 * (yy - 0.2) ** 2
        glow = 28.0 * np.exp(-((xx - rng.choice([0.05, 0.95])) ** 2) / 0.03)
        img = base[None, None, :] * vign[..., None] + glow[..., None]
        tint = np.array([1.03, 1.01, 0.96], dtype=np.float32)
    elif style == "dark_coldroom":
        base = np.array([rng.uniform(38, 68), rng.uniform(36, 66), rng.uniform(34, 64)], dtype=np.float32)
        stripes = 6.0 * np.sin(xx * math.pi * rng.randint(6, 14))
        vign = 1.0 - 0.25 * ((xx - 0.5) ** 2 + (yy - 0.4) ** 2)
        img = base[None, None, :] * vign[..., None] + stripes[..., None]
        tint = np.array([0.96, 0.93, 0.90], dtype=np.float32)
    elif style == "amber_bar":
        base = np.array([rng.uniform(28, 52), rng.uniform(48, 82), rng.uniform(76, 125)], dtype=np.float32)
        spot = np.exp(-((xx - rng.uniform(0.25, 0.75)) ** 2 + (yy - rng.uniform(0.1, 0.5)) ** 2) / 0.28)
        img = base[None, None, :] * (0.65 + 0.65 * spot[..., None])
        tint = np.array([0.84, 0.97, 1.12], dtype=np.float32)
    elif style == "cyan_cooler":
        base = np.array([rng.uniform(95, 145), rng.uniform(82, 122), rng.uniform(45, 78)], dtype=np.float32)
        led = 38.0 * np.exp(-((yy - 0.06) ** 2) / 0.012)
        img = base[None, None, :] + led[..., None] * np.array([1.1, 1.0, 0.75], dtype=np.float32)
        tint = np.array([1.12, 1.03, 0.86], dtype=np.float32)
    else:  # steel_shelf
        v = rng.uniform(75, 125)
        brushed = np.random.default_rng(rng.randint(0, 2**31 - 1)).normal(0, 4.5, (h, w)).astype(np.float32)
        brushed = cv2.GaussianBlur(brushed, (25, 3), 0)
        grad = 0.75 + 0.35 * (1.0 - yy)
        img = np.stack([v * 1.02 * grad + brushed, v * 1.00 * grad + brushed, v * 0.97 * grad + brushed], axis=-1)
        tint = np.array([1.02, 1.00, 0.98], dtype=np.float32)

    # Add mild low-frequency noise
    np_rng = np.random.default_rng(rng.randint(0, 2**31 - 1))
    noise = np_rng.normal(0, rng.uniform(2.0, 6.0), (h // 4, w // 4, 3)).astype(np.float32)
    noise = cv2.resize(noise, (w, h), interpolation=cv2.INTER_LINEAR)
    img = np.clip(img + noise, 0, 255).astype(np.uint8)
    return img, tint, style


def make_real_crop_background(w: int, h: int, bg_paths: List[str], rng: random.Random) -> Tuple[np.ndarray, np.ndarray, str]:
    p = rng.choice(bg_paths)
    im = cv2.imread(p, cv2.IMREAD_COLOR)
    if im is None:
        return make_procedural_background(w, h, rng)

    ih, iw = im.shape[:2]
    crop_frac = rng.uniform(0.45, 0.88)
    ch = max(120, int(ih * crop_frac))
    cw = max(120, int(iw * crop_frac))
    x0 = rng.randint(0, max(0, iw - cw))
    y0 = rng.randint(0, max(0, ih - ch))
    crop = im[y0:y0 + ch, x0:x0 + cw]
    if rng.random() < 0.5:
        crop = cv2.flip(crop, 1)

    resized = cv2.resize(crop, (w, h), interpolation=cv2.INTER_AREA)
    # Heavy defocus blur so background items never look like crisp unlabeled foreground objects
    ksize = rng.choice([21, 31, 41, 51])
    blurred = cv2.GaussianBlur(resized, (ksize, ksize), 0)
    # Slightly darken / desaturate so foreground objects pop naturally
    alpha = rng.uniform(0.45, 0.82)
    blurred = np.clip(blurred.astype(np.float32) * alpha, 0, 255).astype(np.uint8)

    # Estimate ambient tint from mean BGR of background
    mean_bgr = blurred.mean(axis=(0, 1)) + 1e-3
    norm_bgr = mean_bgr / (mean_bgr.mean() + 1e-3)
    tint = np.clip(0.65 + 0.35 * norm_bgr, 0.82, 1.18).astype(np.float32)
    return blurred, tint, "real_blur"


def draw_shelf_ledge(canvas: np.ndarray, y_shelf: int, style: str, rng: random.Random) -> None:
    h, w = canvas.shape[:2]
    if y_shelf <= 10 or y_shelf >= h - 4:
        return
    thickness = rng.randint(8, 22)
    y1 = min(h, y_shelf + thickness)
    if style in {"white_fridge", "cyan_cooler"}:
        col = np.array([rng.randint(185, 225), rng.randint(185, 225), rng.randint(185, 220)], dtype=np.float32)
    elif style == "amber_bar":
        col = np.array([rng.randint(35, 65), rng.randint(48, 78), rng.randint(68, 105)], dtype=np.float32)
    else:
        v = rng.randint(70, 130)
        col = np.array([v, v, v - 3], dtype=np.float32)

    band = np.empty((y1 - y_shelf, w, 3), dtype=np.float32)
    grad = np.linspace(1.18, 0.62, y1 - y_shelf, dtype=np.float32)[:, None, None]
    band[:] = col[None, None, :] * grad
    canvas[y_shelf:y1] = np.clip(band, 0, 255).astype(np.uint8)

    # Under-shelf dark shadow strip
    sh_h = rng.randint(10, 26)
    y2 = min(h, y1 + sh_h)
    if y2 > y1:
        sgrad = np.linspace(0.45, 1.0, y2 - y1, dtype=np.float32)[:, None, None]
        canvas[y1:y2] = np.clip(canvas[y1:y2].astype(np.float32) * sgrad, 0, 255).astype(np.uint8)


def draw_wire_rack_bar(canvas: np.ndarray, y_shelf: int, row_h: int, rng: random.Random) -> None:
    """Subtle horizontal wire-rack lip occluding bottom 5-11% of cans/bottles."""
    h, w = canvas.shape[:2]
    bar_y = int(y_shelf - row_h * rng.uniform(0.05, 0.11))
    bar_h = rng.randint(3, 7)
    if bar_y < 0 or bar_y + bar_h >= h:
        return
    wire_v = rng.randint(145, 225)
    wire_col = np.array([wire_v, wire_v, wire_v], dtype=np.float32)
    alpha = rng.uniform(0.70, 0.94)
    # Main horizontal bar
    for dy in range(bar_h):
        shade = 1.15 - 0.5 * (dy / max(1, bar_h - 1))
        y = bar_y + dy
        canvas[y] = np.clip(
            canvas[y].astype(np.float32) * (1.0 - alpha) + wire_col * shade * alpha,
            0, 255
        ).astype(np.uint8)
    # Second thinner wire below
    bar2_y = min(h - 3, bar_y + rng.randint(8, 16))
    for dy in range(2):
        y = bar2_y + dy
        canvas[y] = np.clip(
            canvas[y].astype(np.float32) * 0.35 + wire_col * 0.65,
            0, 255
        ).astype(np.uint8)
    # Thin vertical struts
    step = rng.randint(46, 92)
    for x in range(rng.randint(0, step), w, step):
        x2 = min(w, x + 2)
        y_top = max(0, bar_y)
        y_bot = min(h, bar2_y + 2)
        canvas[y_top:y_bot, x:x2] = np.clip(
            canvas[y_top:y_bot, x:x2].astype(np.float32) * 0.3 + wire_col * 0.7,
            0, 255
        ).astype(np.uint8)


def apply_item_augment_and_relight(
    rgba_pil: Image.Image,
    target_h: int,
    max_w: int,
    ambient_tint_bgr: np.ndarray,
    is_back_row: bool,
    rng: random.Random,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return (bgr_uint8, alpha_uint8) resized, perspective-squashed, tilted, and relit."""
    orig_w, orig_h = rgba_pil.size
    aspect_squash = rng.uniform(0.90, 1.08)
    scale = target_h / max(1.0, float(orig_h))
    new_h = max(16, int(round(orig_h * scale)))
    new_w = max(12, int(round(orig_w * scale * aspect_squash)))
    if new_w > max_w:
        shrink = max_w / float(new_w)
        new_w = max(12, int(round(new_w * shrink)))
        new_h = max(16, int(round(new_h * shrink)))

    img = rgba_pil.resize((new_w, new_h), Image.Resampling.LANCZOS)

    # Keep SKU brand labels upright and un-mirrored for realistic typography
    # Color / contrast jitter (mild so SKU identity stays true)
    r, g, b, a = img.split()
    rgb = Image.merge("RGB", (r, g, b))
    rgb = ImageEnhance.Brightness(rgb).enhance(rng.uniform(0.76, 1.22))
    rgb = ImageEnhance.Contrast(rgb).enhance(rng.uniform(0.84, 1.18))
    rgb = ImageEnhance.Color(rgb).enhance(rng.uniform(0.80, 1.20))
    rgba = Image.merge("RGBA", (*rgb.split(), a))

    # Gentle natural shelf tilt (±5° front, ±4° back)
    angle = rng.uniform(-5.0, 5.0) if not is_back_row else rng.uniform(-4.0, 4.0)
    if abs(angle) > 0.4:
        rgba = rgba.rotate(angle, resample=Image.Resampling.BICUBIC, expand=True)

    arr = np.array(rgba)
    bgr = arr[..., [2, 1, 0]].astype(np.float32)
    alpha = arr[..., 3]

    # Ambient shelf color-temperature tinting
    tint_strength = rng.uniform(0.35, 0.75)
    eff_tint = (1.0 - tint_strength) + tint_strength * ambient_tint_bgr
    bgr *= eff_tint[None, None, :]

    # Subtle side rim / specular LED reflection gradient
    hh, ww = bgr.shape[:2]
    xx = np.linspace(0.0, 1.0, ww, dtype=np.float32)[None, :]
    if rng.random() < 0.75:
        side = rng.choice(["left", "right", "center"])
        if side == "left":
            rim = np.exp(-((xx - 0.14) ** 2) / 0.015) * rng.uniform(14.0, 34.0)
            shadow = 1.0 - 0.18 * (xx ** 1.4)
        elif side == "right":
            rim = np.exp(-((xx - 0.86) ** 2) / 0.015) * rng.uniform(14.0, 34.0)
            shadow = 1.0 - 0.18 * ((1.0 - xx) ** 1.4)
        else:
            rim = np.exp(-((xx - 0.48) ** 2) / 0.010) * rng.uniform(10.0, 26.0)
            shadow = np.ones_like(xx)
        bgr = bgr * shadow[..., None] + rim[..., None]

    # Back-row darkening & slight defocus for realistic bar depth
    if is_back_row:
        dark = rng.uniform(0.54, 0.78)
        bgr *= dark
        if rng.random() < 0.6:
            bgr = cv2.GaussianBlur(bgr, (3, 3), 0)

    bgr = np.clip(bgr, 0, 255).astype(np.uint8)
    return bgr, alpha


def draw_contact_shadow(canvas: np.ndarray, cx: int, y_bottom: int, item_w: int, rng: random.Random) -> None:
    h, w = canvas.shape[:2]
    rx = max(6, int(item_w * rng.uniform(0.36, 0.56)))
    ry = max(3, int(item_w * rng.uniform(0.08, 0.16)))
    y0 = max(0, y_bottom - ry - 2)
    y1 = min(h, y_bottom + ry + 3)
    x0 = max(0, cx - rx - 3)
    x1 = min(w, cx + rx + 3)
    if x1 <= x0 or y1 <= y0:
        return
    yy, xx = np.ogrid[y0:y1, x0:x1]
    dist2 = ((xx - cx) / max(1.0, float(rx))) ** 2 + ((yy - (y_bottom - 1)) / max(1.0, float(ry))) ** 2
    mask = np.clip(1.0 - dist2, 0.0, 1.0) ** 1.6
    strength = rng.uniform(0.35, 0.62)
    factor = 1.0 - strength * mask[..., None]
    canvas[y0:y1, x0:x1] = np.clip(canvas[y0:y1, x0:x1].astype(np.float32) * factor, 0, 255).astype(np.uint8)


def composite_item(
    canvas: np.ndarray,
    id_map: np.ndarray | None,
    bgr: np.ndarray,
    alpha: np.ndarray,
    x0: int,
    y0: int,
    inst_id: int | None,
) -> Tuple[int, Tuple[int, int, int, int] | None]:
    """Alpha-blend item onto canvas; returns (# solid pixels inside canvas, placed ROI)."""
    ch, cw = canvas.shape[:2]
    ih, iw = bgr.shape[:2]

    sx0 = max(0, -x0)
    sy0 = max(0, -y0)
    sx1 = min(iw, cw - x0)
    sy1 = min(ih, ch - y0)
    if sx1 <= sx0 or sy1 <= sy0:
        return 0, None

    dx0, dy0 = x0 + sx0, y0 + sy0
    dx1, dy1 = x0 + sx1, y0 + sy1

    sub_bgr = bgr[sy0:sy1, sx0:sx1].astype(np.float32)
    sub_a = (alpha[sy0:sy1, sx0:sx1].astype(np.float32) / 255.0)[..., None]

    roi = canvas[dy0:dy1, dx0:dx1].astype(np.float32)
    canvas[dy0:dy1, dx0:dx1] = np.clip(roi * (1.0 - sub_a) + sub_bgr * sub_a, 0, 255).astype(np.uint8)

    solid = alpha[sy0:sy1, sx0:sx1] > 128
    if inst_id is not None and id_map is not None:
        id_map[dy0:dy1, dx0:dx1][solid] = inst_id
    return int(solid.sum()), (dx0, dy0, dx1, dy1)


def apply_global_effects(canvas: np.ndarray, rng: random.Random) -> np.ndarray:
    h, w = canvas.shape[:2]
    out = canvas.astype(np.float32)

    # Diagonal glass door glare / reflection
    if rng.random() < 0.36:
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        angle = rng.uniform(0.35, 1.15)
        pos = (xx * math.cos(angle) + yy * math.sin(angle)) / max(h, w)
        center = rng.uniform(0.2, 1.1)
        width = rng.uniform(0.06, 0.18)
        glare = np.exp(-((pos - center) ** 2) / (2 * width * width)) * rng.uniform(18.0, 44.0)
        out += glare[..., None]

    # Subtle condensation fog
    if rng.random() < 0.25:
        fog = rng.uniform(0.04, 0.12)
        out = out * (1.0 - fog) + 215.0 * fog

    # Occasional slight defocus or motion blur
    blur_r = rng.random()
    if blur_r < 0.14:
        out = cv2.GaussianBlur(out, (3, 3), 0)
    elif blur_r < 0.22:
        k = rng.choice([5, 7])
        kernel = np.zeros((k, k), dtype=np.float32)
        if rng.random() < 0.5:
            kernel[k // 2, :] = 1.0 / k
        else:
            kernel[:, k // 2] = 1.0 / k
        out = cv2.filter2D(out, -1, kernel)

    # Mild ISO noise / grain
    if rng.random() < 0.65:
        np_rng = np.random.default_rng(rng.randint(0, 2**31 - 1))
        sigma = rng.uniform(1.5, 5.5)
        out += np_rng.normal(0.0, sigma, out.shape).astype(np.float32)

    return np.clip(out, 0, 255).astype(np.uint8)


def place_hard_negatives(
    canvas: np.ndarray,
    neg_paths: List[str],
    rng: random.Random,
    max_count: int = 2,
) -> None:
    if not neg_paths or rng.random() > 0.45:
        return
    h, w = canvas.shape[:2]
    n = rng.randint(1, max_count)
    for _ in range(n):
        np_path = rng.choice(neg_paths)
        pil_im = Image.open(np_path).convert("RGB")
        rgba = rgb_to_soft_rgba(pil_im, corner_frac=0.14, feather_px=10)
        target_h = int(h * rng.uniform(0.14, 0.34))
        max_w = int(w * rng.uniform(0.18, 0.36))
        scale = min(target_h / max(1, rgba.height), max_w / max(1, rgba.width))
        nw = max(24, int(rgba.width * scale))
        nh = max(24, int(rgba.height * scale))
        rgba = rgba.resize((nw, nh), Image.Resampling.LANCZOS)
        if rng.random() < 0.5:
            rgba = rgba.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        arr = np.array(rgba)
        bgr = arr[..., [2, 1, 0]]
        alpha = arr[..., 3]
        # Place mostly on edges/corners/bottom so it doesn't obliterate the shelf
        zone = rng.choice(["left", "right", "bottom", "top"])
        if zone == "left":
            x0 = rng.randint(-nw // 4, max(0, int(w * 0.10)))
            y0 = rng.randint(0, max(0, h - nh))
        elif zone == "right":
            x0 = rng.randint(min(w - nw, int(w * 0.80)), w - int(nw * 0.6))
            y0 = rng.randint(0, max(0, h - nh))
        elif zone == "bottom":
            x0 = rng.randint(0, max(0, w - nw))
            y0 = rng.randint(max(0, int(h * 0.72)), max(0, h - int(nh * 0.6)))
        else:
            x0 = rng.randint(0, max(0, w - nw))
            y0 = rng.randint(-nh // 4, max(0, int(h * 0.08)))
        composite_item(canvas, None, bgr, alpha, x0, y0, inst_id=None)


# Worker global caches
_W_CATALOG: List[dict] = []
_W_CUTOUTS: Dict[str, Image.Image] = {}
_W_BG_PATHS: List[str] = []
_W_NEG_PATHS: List[str] = []
_W_BY_CLS: Dict[int, List[dict]] = {}


def _init_worker(catalog: List[dict], bg_paths: List[str], neg_paths: List[str]) -> None:
    global _W_CATALOG, _W_CUTOUTS, _W_BG_PATHS, _W_NEG_PATHS, _W_BY_CLS
    _W_CATALOG = catalog
    _W_BG_PATHS = bg_paths
    _W_NEG_PATHS = neg_paths
    _W_CUTOUTS = {}
    _W_BY_CLS = {0: [], 1: [], 2: [], 3: []}
    for entry in catalog:
        _W_BY_CLS[entry["cls_id"]].append(entry)
        for p in entry["paths"]:
            im = Image.open(p)
            if im.mode == "RGBA":
                _W_CUTOUTS[p] = trim_rgba(im)
            else:
                _W_CUTOUTS[p] = rgb_to_soft_rgba(im)


def pick_shelf_archetype(rng: random.Random) -> str:
    r = rng.random()
    if r < 0.28:
        return "cans"
    if r < 0.54:
        return "bottles"
    if r < 0.76:
        return "mixed"
    if r < 0.92:
        return "bulk"
    return "closeup"


def pick_sku_for_shelf(cls_pref: List[int], rng: random.Random) -> dict:
    choices = []
    for c in cls_pref:
        choices.extend(_W_BY_CLS.get(c, []))
    if not choices:
        choices = _W_CATALOG
    return rng.choice(choices)


def generate_one_image(args: Tuple[int, int]) -> Tuple[int, str, int, Dict[int, int]]:
    idx, seed = args
    rng = random.Random(seed)
    w, h = rng.choice(CANVAS_SIZES)

    # Background: 60% real blurred train scene, 40% procedural fridge/cold-room
    if _W_BG_PATHS and rng.random() < 0.60:
        canvas, tint_bgr, style = make_real_crop_background(w, h, _W_BG_PATHS, rng)
    else:
        canvas, tint_bgr, style = make_procedural_background(w, h, rng)

    id_map = np.zeros((h, w), dtype=np.int32)
    instances: Dict[int, dict] = {}
    next_id = 1

    archetype = pick_shelf_archetype(rng)
    if archetype == "closeup":
        n_shelves = rng.choice([1, 2])
    elif archetype == "bulk":
        n_shelves = rng.choice([1, 2])
    else:
        n_shelves = rng.choice([2, 3]) if h >= 960 else rng.choice([1, 2])

    # Compute shelf baselines
    top_margin = int(h * rng.uniform(0.06, 0.14))
    usable_h = h - top_margin - int(h * rng.uniform(0.04, 0.09))
    shelf_gap = usable_h / float(n_shelves)

    cls_counts = {0: 0, 1: 0, 2: 0, 3: 0}

    for s_idx in range(n_shelves):
        y_shelf = int(top_margin + (s_idx + 1) * shelf_gap)
        row_h = int(shelf_gap * rng.uniform(0.76, 0.96))

        if archetype == "cans":
            cls_pref = [1]
        elif archetype == "bottles":
            cls_pref = [0]
        elif archetype == "bulk":
            if s_idx == n_shelves - 1:
                cls_pref = [2, 3]
            else:
                cls_pref = [2, 3, 1, 0]
        elif archetype == "closeup":
            cls_pref = rng.choice([[1], [0], [2, 3], [0, 1]])
            row_h = int(row_h * rng.uniform(1.05, 1.28))
        else:
            cls_pref = rng.choice([[0], [1], [0, 1], [2], [3]])

        # Draw shelf ledge
        draw_shelf_ledge(canvas, y_shelf, style, rng)

        # Back row (peeking behind front row)
        has_back_row = (2 not in cls_pref and 3 not in cls_pref) and (rng.random() < 0.72)
        if has_back_row:
            x_cursor = rng.randint(-28, 12)
            # Pick a cohesive 1-2 SKU group for realism
            group_skus = [pick_sku_for_shelf(cls_pref, rng) for _ in range(rng.choice([1, 2]))]
            while x_cursor < w - 10:
                if rng.random() < 0.25:
                    sku = pick_sku_for_shelf(cls_pref, rng)
                else:
                    sku = rng.choice(group_skus)
                cut_path = rng.choice(sku["paths"])
                cut_pil = _W_CUTOUTS[cut_path]

                size_mul = 0.84 if sku["cls_id"] == 0 else 0.78
                target_h = int(row_h * rng.uniform(size_mul - 0.08, size_mul + 0.08))
                max_w = int(w * (0.45 if sku["cls_id"] >= 2 else 0.24))
                bgr, alpha = apply_item_augment_and_relight(cut_pil, target_h, max_w, tint_bgr, True, rng)
                ih, iw = bgr.shape[:2]

                # Raised behind front row so tops/labels peek out
                y_back = y_shelf - ih - int(row_h * rng.uniform(0.08, 0.20))
                orig_solid = int((alpha > 128).sum())
                inst_id = next_id
                next_id += 1
                placed, roi = composite_item(canvas, id_map, bgr, alpha, x_cursor, y_back, inst_id=inst_id)
                if placed > 0 and orig_solid > 0 and roi is not None:
                    instances[inst_id] = {
                        "cls_id": sku["cls_id"],
                        "orig_pixels": orig_solid,
                        "roi": roi,
                    }
                x_cursor += int(iw * rng.uniform(0.72, 1.05))

        # Front row
        x_cursor = rng.randint(-24, 18)
        # Cohesive blocks of the same SKU just like real bar fridges
        block_sku = pick_sku_for_shelf(cls_pref, rng)
        block_left = rng.randint(2, 5)
        while x_cursor < w - 8:
            if block_left <= 0:
                block_sku = pick_sku_for_shelf(cls_pref, rng)
                block_left = rng.randint(1, 5)
            sku = block_sku
            block_left -= 1

            cut_path = rng.choice(sku["paths"])
            cut_pil = _W_CUTOUTS[cut_path]

            if sku["cls_id"] == 1:  # can
                t_mul = rng.uniform(0.56, 0.80) if archetype != "closeup" else rng.uniform(0.68, 0.90)
                max_w = int(w * 0.26)
                step_lo, step_hi = 0.84, 1.12
            elif sku["cls_id"] == 0:  # bottle
                t_mul = rng.uniform(0.78, 0.98)
                max_w = int(w * 0.24)
                step_lo, step_hi = 0.82, 1.14
            elif sku["cls_id"] == 2:  # pack_6x
                t_mul = rng.uniform(0.72, 0.94)
                max_w = int(w * 0.44)
                step_lo, step_hi = 0.92, 1.12
            else:  # fardo_12x
                t_mul = rng.uniform(0.78, 0.98)
                max_w = int(w * 0.50)
                step_lo, step_hi = 0.94, 1.12

            target_h = int(row_h * t_mul)
            bgr, alpha = apply_item_augment_and_relight(cut_pil, target_h, max_w, tint_bgr, False, rng)
            ih, iw = bgr.shape[:2]

            y_front = y_shelf - ih + rng.randint(-3, 4)
            cx = x_cursor + iw // 2
            draw_contact_shadow(canvas, cx, y_shelf, iw, rng)

            orig_solid = int((alpha > 128).sum())
            inst_id = next_id
            next_id += 1
            placed, roi = composite_item(canvas, id_map, bgr, alpha, x_cursor, y_front, inst_id=inst_id)
            if placed > 0 and orig_solid > 0 and roi is not None:
                instances[inst_id] = {
                    "cls_id": sku["cls_id"],
                    "orig_pixels": orig_solid,
                    "roi": roi,
                }
            x_cursor += int(iw * rng.uniform(step_lo, step_hi))

        # Foreground wire-rack bar on ~45% of shelves (bottom 5-11% occlusion)
        if rng.random() < 0.45:
            draw_wire_rack_bar(canvas, y_shelf, row_h, rng)

    # Hard negatives (unlabeled edge clutter: hands, fans, racks, plastic bags, jugs)
    place_hard_negatives(canvas, _W_NEG_PATHS, rng, max_count=2)

    # Global camera / lighting / glass effects
    canvas = apply_global_effects(canvas, rng)

    # Visibility-filtered exact GT boxes (ROI-scoped for ~10x faster extraction)
    yolo_lines = []
    for inst_id, info in instances.items():
        rx0, ry0, rx1, ry1 = info["roi"]
        mask = (id_map[ry0:ry1, rx0:rx1] == inst_id)
        vis_pixels = int(mask.sum())
        if vis_pixels == 0:
            continue
        vis_ratio = vis_pixels / float(info["orig_pixels"])
        if vis_ratio < 0.25:
            continue
        ys, xs = np.where(mask)
        x1, x2 = rx0 + int(xs.min()), rx0 + int(xs.max()) + 1
        y1, y2 = ry0 + int(ys.min()), ry0 + int(ys.max()) + 1
        bw, bh = x2 - x1, y2 - y1
        if bw < 14 or bh < 14:
            continue
        cx_n = (x1 + x2) / (2.0 * w)
        cy_n = (y1 + y2) / (2.0 * h)
        bw_n = bw / float(w)
        bh_n = bh / float(h)
        cls_id = info["cls_id"]
        cls_counts[cls_id] += 1
        yolo_lines.append(f"{cls_id} {cx_n:.6f} {cy_n:.6f} {bw_n:.6f} {bh_n:.6f}")

    stem = f"synth_{idx:04d}"
    img_path = OUT_IMAGES / f"{stem}.jpg"
    lbl_path = OUT_LABELS / f"{stem}.txt"

    jpeg_q = rng.randint(70, 95)
    cv2.imwrite(str(img_path), canvas, [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_q])
    lbl_path.write_text("\n".join(yolo_lines) + ("\n" if yolo_lines else ""))
    return idx, stem, len(yolo_lines), cls_counts


def generate_sku_train_crops(
    catalog: List[dict],
    bg_paths: List[str],
    neg_paths: List[str],
    crops_per_sku: int = CROPS_PER_SKU,
) -> None:
    """Export 45 augmented RGB crops per SKU + __reject__ negatives for Stage-2 classifier."""
    CROPS_DIR.mkdir(parents=True, exist_ok=True)
    rng = random.Random(20261219)

    # Pre-load bg crops pool (small resized patches for speed)
    bg_imgs = []
    for p in bg_paths:
        im = cv2.imread(p, cv2.IMREAD_COLOR)
        if im is not None:
            bg_imgs.append(cv2.resize(im, (480, 480), interpolation=cv2.INTER_AREA))

    def random_bg_patch(pw: int, ph: int) -> Tuple[np.ndarray, np.ndarray]:
        if bg_imgs and rng.random() < 0.70:
            src = rng.choice(bg_imgs)
            x0 = rng.randint(0, max(0, src.shape[1] - 180))
            y0 = rng.randint(0, max(0, src.shape[0] - 180))
            patch = cv2.resize(src[y0:y0 + 180, x0:x0 + 180], (pw, ph), interpolation=cv2.INTER_LINEAR)
            patch = cv2.GaussianBlur(patch, (15, 15), 0)
            patch = np.clip(patch.astype(np.float32) * rng.uniform(0.45, 0.90), 0, 255).astype(np.uint8)
            mean_bgr = patch.mean(axis=(0, 1)) + 1e-3
            tint = np.clip(0.65 + 0.35 * (mean_bgr / mean_bgr.mean()), 0.82, 1.18).astype(np.float32)
            return patch, tint
        patch, tint, _ = make_procedural_background(pw, ph, rng)
        return patch, tint

    total_sku_crops = 0
    for entry in catalog:
        sku_dir = CROPS_DIR / entry["sku_id"]
        sku_dir.mkdir(parents=True, exist_ok=True)
        loaded = []
        for p in entry["paths"]:
            im = Image.open(p)
            loaded.append(trim_rgba(im) if im.mode == "RGBA" else rgb_to_soft_rgba(im))

        for k in range(crops_per_sku):
            cut = rng.choice(loaded)
            # Crop canvas size matching item aspect + margin
            cw = rng.randint(180, 260)
            ch = int(cw * max(0.75, min(2.6, cut.height / max(1.0, float(cut.width)))))
            ch = max(180, min(420, ch))
            bg, tint = random_bg_patch(cw, ch)
            target_h = int(ch * rng.uniform(0.76, 0.96))
            max_w = int(cw * rng.uniform(0.76, 0.96))
            bgr, alpha = apply_item_augment_and_relight(cut, target_h, max_w, tint, False, rng)
            ih, iw = bgr.shape[:2]
            x0 = (cw - iw) // 2 + rng.randint(-12, 12)
            y0 = (ch - ih) // 2 + rng.randint(-12, 12)
            composite_item(bg, None, bgr, alpha, x0, y0, inst_id=None)

            # Mild partial occlusion bar on ~30% of crops
            if rng.random() < 0.30:
                if rng.random() < 0.6:
                    # bottom shelf wire bar
                    by = int(ch * rng.uniform(0.82, 0.93))
                    bg[by:min(ch, by + rng.randint(4, 9)), :] = rng.randint(120, 210)
                else:
                    # side edge occluder
                    bw = rng.randint(12, int(cw * 0.18))
                    col = np.array([rng.randint(25, 80)] * 3, dtype=np.uint8)
                    if rng.random() < 0.5:
                        bg[:, :bw] = col
                    else:
                        bg[:, cw - bw:] = col

            bg = apply_global_effects(bg, rng)
            cv2.imwrite(str(sku_dir / f"crop_{k:02d}.jpg"), bg, [int(cv2.IMWRITE_JPEG_QUALITY), rng.randint(75, 95)])
            total_sku_crops += 1

    # Augmented __reject__ negatives
    rej_dir = CROPS_DIR / "__reject__"
    rej_dir.mkdir(parents=True, exist_ok=True)
    rej_count = 0
    if neg_paths:
        neg_imgs = [cv2.imread(p, cv2.IMREAD_COLOR) for p in neg_paths]
        neg_imgs = [im for im in neg_imgs if im is not None]
        for k in range(max(crops_per_sku, len(neg_imgs) * 4)):
            src = rng.choice(neg_imgs)
            sh, sw = src.shape[:2]
            frac = rng.uniform(0.55, 1.0)
            nw = max(48, int(sw * frac))
            nh = max(48, int(sh * frac))
            x0 = rng.randint(0, max(0, sw - nw))
            y0 = rng.randint(0, max(0, sh - nh))
            crop = src[y0:y0 + nh, x0:x0 + nw]
            if rng.random() < 0.5:
                crop = cv2.flip(crop, 1)
            crop = cv2.resize(crop, (224, 224), interpolation=cv2.INTER_AREA)
            pil_c = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
            pil_c = ImageEnhance.Brightness(pil_c).enhance(rng.uniform(0.7, 1.3))
            pil_c = ImageEnhance.Color(pil_c).enhance(rng.uniform(0.75, 1.25))
            crop = cv2.cvtColor(np.array(pil_c), cv2.COLOR_RGB2BGR)
            crop = apply_global_effects(crop, rng)
            cv2.imwrite(str(rej_dir / f"neg_{k:03d}.jpg"), crop, [int(cv2.IMWRITE_JPEG_QUALITY), rng.randint(72, 94)])
            rej_count += 1

    print(f"[crops] Exported {total_sku_crops} SKU crops across {len(catalog)} SKUs + {rej_count} __reject__ crops.")


def build_preview_grid(stems: List[str], out_path: Path = PREVIEW_PATH) -> None:
    """Build 3x2 visual sanity preview with class-colored GT boxes."""
    cell_w, cell_h = 640, 640
    grid = Image.new("RGB", (cell_w * 3, cell_h * 2), (18, 18, 22))
    draw_legend = ImageDraw.Draw(grid)

    for i, stem in enumerate(stems[:6]):
        img_p = OUT_IMAGES / f"{stem}.jpg"
        lbl_p = OUT_LABELS / f"{stem}.txt"
        im = Image.open(img_p).convert("RGB")
        iw, ih = im.size
        draw = ImageDraw.Draw(im)
        n_boxes = 0
        if lbl_p.exists():
            for line in lbl_p.read_text().splitlines():
                parts = line.strip().split()
                if len(parts) != 5:
                    continue
                cls_id = int(parts[0])
                cx, cy, bw, bh = map(float, parts[1:])
                x1 = (cx - bw / 2.0) * iw
                y1 = (cy - bh / 2.0) * ih
                x2 = (cx + bw / 2.0) * iw
                y2 = (cy + bh / 2.0) * ih
                col = CLASS_COLORS_RGB.get(cls_id, (255, 255, 255))
                draw.rectangle([x1, y1, x2, y2], outline=col, width=3)
                n_boxes += 1

        # Fit into cell keeping aspect ratio
        im.thumbnail((cell_w - 8, cell_h - 32), Image.Resampling.LANCZOS)
        gx = (i % 3) * cell_w + (cell_w - im.width) // 2
        gy = (i // 3) * cell_h + 26 + (cell_h - 28 - im.height) // 2
        grid.paste(im, (gx, gy))
        draw_legend.text(
            ((i % 3) * cell_w + 10, (i // 3) * cell_h + 6),
            f"{stem} ({iw}x{ih}) | {n_boxes} boxes",
            fill=(240, 240, 245),
        )

    grid.save(out_path, quality=92)
    print(f"[preview] Saved {out_path} ({grid.size[0]}x{grid.size[1]})")


def main() -> None:
    t0 = time.time()
    manifest = json.loads(MANIFEST_PATH.read_text())
    catalog = load_sku_catalog(manifest)
    bg_paths = load_train_bg_paths(manifest)
    neg_paths = load_hard_neg_paths()

    OUT_IMAGES.mkdir(parents=True, exist_ok=True)
    OUT_LABELS.mkdir(parents=True, exist_ok=True)

    print(f"[synth] Loaded {len(catalog)} SKUs, {len(bg_paths)} real_scenes_train backgrounds, {len(neg_paths)} hard negatives.")
    for c_id, c_name in CLASS_NAMES.items():
        n_skus = sum(1 for s in catalog if s["cls_id"] == c_id)
        print(f"  class {c_id} ({c_name}): {n_skus} SKUs")

    # Stage 1: generate 1,200 dense synthetic images in parallel on CPU
    tasks = [(i, 100000 + i * 37) for i in range(NUM_IMAGES)]
    total_boxes = 0
    total_cls = {0: 0, 1: 0, 2: 0, 3: 0}
    sample_stems: List[str] = []

    with ProcessPoolExecutor(
        max_workers=NUM_WORKERS,
        initializer=_init_worker,
        initargs=(catalog, bg_paths, neg_paths),
    ) as ex:
        futs = [ex.submit(generate_one_image, t) for t in tasks]
        done = 0
        for fut in as_completed(futs):
            idx, stem, n_boxes, cls_c = fut.result()
            total_boxes += n_boxes
            for k in total_cls:
                total_cls[k] += cls_c[k]
            if idx in {0, 120, 350, 620, 880, 1110}:
                sample_stems.append(stem)
            done += 1
            if done % 200 == 0 or done == NUM_IMAGES:
                elapsed = time.time() - t0
                print(f"[synth] {done:4d}/{NUM_IMAGES} done | {elapsed:.1f}s | boxes={total_boxes}")

    sample_stems.sort()
    build_preview_grid(sample_stems)

    # Stage 2: export augmented Stage-2 SKU crops
    generate_sku_train_crops(catalog, bg_paths, neg_paths, CROPS_PER_SKU)

    meta = {
        "num_images": NUM_IMAGES,
        "total_boxes": total_boxes,
        "avg_boxes_per_image": round(total_boxes / max(1, NUM_IMAGES), 2),
        "class_counts": {CLASS_NAMES[k]: v for k, v in total_cls.items()},
        "num_skus": len(catalog),
        "crops_per_sku": CROPS_PER_SKU,
        "num_real_train_bgs": len(bg_paths),
        "num_hard_negs": len(neg_paths),
        "classes": CLASS_NAMES,
        "elapsed_s": round(time.time() - t0, 1),
    }
    (OUT_DIR / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"[done] {json.dumps(meta, indent=2)}")


if __name__ == "__main__":
    main()
