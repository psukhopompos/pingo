#!/usr/bin/env python3
"""
Builds unified 4-class YOLO and COCO datasets from:
  - synth_frontier/ (1,200 dense multi-row synthetic images)
  - 3x upsampled teacher_labels/ (split in {'train', 'v2_train'} ONLY)
  - val: teacher_labels/ split == 'val' (real_scenes_val)

Outputs:
  - ./dataset_v3/yolo_ds/
      data.yaml, images/{train,val}, labels/{train,val}
  - ./dataset_v3/coco_ds/
      train/_annotations.coco.json (+ images)
      valid/_annotations.coco.json (+ images)
      test/_annotations.coco.json  (+ images, mirror of valid for RF-DETR API)

STRICTLY excludes Golden-12, Holdout-18, real_scenes_val, and 59ef30d93a83.jpg from train.
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import Dict, List, Set, Tuple

from PIL import Image

V3 = Path("./dataset_v3")
V2 = Path("./dataset_v2")
RAW = V3 / "raw"
TEACHER = V3 / "teacher_labels"
SYNTH = V3 / "synth_frontier"
MANIFEST = json.loads((V3 / "manifest_v3.json").read_text())

YOLO_DS = V3 / "yolo_ds"
COCO_DS = V3 / "coco_ds"

CLASS_NAMES = ["bottle", "can", "pack_6x", "fardo_12x"]
TEACHER_UPSAMPLE = 3
FORBIDDEN_NAMES = {"59ef30d93a83.jpg"}


def load_exclusions() -> Tuple[Set[str], Set[str]]:
    golden = set(MANIFEST.get("excluded_v2_golden", []))
    holdout = set(MANIFEST.get("excluded_v2_holdout", []))
    gc_path = V2 / "golden_core.json"
    ho_path = V2 / "stress_suite" / "holdout_18.json"
    if gc_path.exists():
        gc = json.loads(gc_path.read_text())
        if isinstance(gc, list):
            for x in gc:
                if isinstance(x, str):
                    golden.add(x)
                elif isinstance(x, dict) and "video" in x and "frame" in x:
                    golden.add(f"{x['video']}/{x['frame']}")
        elif isinstance(gc, dict):
            for k in gc.get("frames", []):
                golden.add(str(k))
    if ho_path.exists():
        ho = json.loads(ho_path.read_text())
        if isinstance(ho, dict):
            for k in ho.keys():
                if "/" in k:
                    holdout.add(k)
    val_files = {x["file"] for x in MANIFEST.get("real_scenes_val", [])}
    return golden | holdout, val_files


def link_or_copy(src: Path, dst: Path) -> None:
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    try:
        os.symlink(src.resolve(), dst)
    except OSError:
        shutil.copy2(src, dst)


def resolve_teacher_entries() -> Tuple[List[Tuple[str, Path, Path]], List[Tuple[str, Path, Path]]]:
    """Return (train_entries, val_entries) as (key, img_path, lbl_path)."""
    excluded_v2, val_files = load_exclusions()
    meta_path = TEACHER / "labels_meta.json"
    lbl_dir = TEACHER / "labels"

    train_entries: List[Tuple[str, Path, Path]] = []
    val_entries: List[Tuple[str, Path, Path]] = []

    if meta_path.exists():
        meta = json.loads(meta_path.read_text())
        for rec in meta.get("records", []):
            split = rec.get("split", "")
            lbl_raw = rec.get("label_path") or rec.get("label") or ""
            img_raw = rec.get("image_path") or rec.get("image") or ""
            key = rec.get("key") or rec.get("stem") or Path(lbl_raw).stem
            lbl_path = Path(lbl_raw) if lbl_raw else (lbl_dir / f"{key}.txt")
            img_path = Path(img_raw) if img_raw else None
            if img_path is None:
                if key.startswith("v3tr_") or key.startswith("v3va_"):
                    img_path = RAW / f"{key[5:]}.jpg"
                elif key.startswith("v2_"):
                    parts = key.split("_", 2)
                    if len(parts) == 3:
                        img_path = V2 / parts[1] / f"{parts[2]}.jpg"
            if not img_path or not img_path.exists() or not lbl_path.exists():
                continue

            # Hard exclusion guard
            rel_v2 = f"{img_path.parent.name}/{img_path.name}"
            if img_path.name in FORBIDDEN_NAMES:
                raise RuntimeError(f"FORBIDDEN image detected: {img_path}")
            if rel_v2 in excluded_v2:
                continue

            if split in {"train", "v2_train"}:
                if img_path.name in val_files:
                    continue
                train_entries.append((key, img_path, lbl_path))
            elif split == "val":
                val_entries.append((key, img_path, lbl_path))
        return train_entries, val_entries

    # Fallback by filename prefix if labels_meta.json not yet written
    for lbl_path in sorted(lbl_dir.glob("*.txt")):
        key = lbl_path.stem
        if key.startswith("v3tr_"):
            img_path = RAW / f"{key[5:]}.jpg"
            if img_path.exists() and img_path.name not in val_files and img_path.name not in FORBIDDEN_NAMES:
                train_entries.append((key, img_path, lbl_path))
        elif key.startswith("v3va_"):
            img_path = RAW / f"{key[5:]}.jpg"
            if img_path.exists():
                val_entries.append((key, img_path, lbl_path))
        elif key.startswith("v2_"):
            parts = key.split("_", 2)
            if len(parts) == 3:
                img_path = V2 / parts[1] / f"{parts[2]}.jpg"
                rel_v2 = f"{parts[1]}/{parts[2]}.jpg"
                if img_path.exists() and rel_v2 not in excluded_v2 and img_path.name not in FORBIDDEN_NAMES:
                    train_entries.append((key, img_path, lbl_path))

    return train_entries, val_entries


def read_yolo_boxes_px(lbl_path: Path, iw: int, ih: int) -> List[Tuple[int, float, float, float, float]]:
    boxes = []
    if not lbl_path.exists():
        return boxes
    for line in lbl_path.read_text().splitlines():
        parts = line.strip().split()
        if len(parts) != 5:
            continue
        cls_id = int(parts[0])
        if cls_id < 0 or cls_id >= len(CLASS_NAMES):
            continue
        cx, cy, bw, bh = map(float, parts[1:])
        x1 = max(0.0, (cx - bw / 2.0) * iw)
        y1 = max(0.0, (cy - bh / 2.0) * ih)
        x2 = min(float(iw), (cx + bw / 2.0) * iw)
        y2 = min(float(ih), (cy + bh / 2.0) * ih)
        w_px = x2 - x1
        h_px = y2 - y1
        if w_px < 2.0 or h_px < 2.0:
            continue
        boxes.append((cls_id, x1, y1, w_px, h_px))
    return boxes


def write_coco_split(split_dir: Path, items: List[Tuple[str, Path, Path]]) -> Dict[str, int]:
    split_dir.mkdir(parents=True, exist_ok=True)
    categories = [
        {"id": i, "name": name, "supercategory": "beverage"}
        for i, name in enumerate(CLASS_NAMES)
    ]
    images = []
    annotations = []
    ann_id = 1
    cls_counts = {name: 0 for name in CLASS_NAMES}

    for img_id, (out_name, src_img, src_lbl) in enumerate(items, start=1):
        dst_img = split_dir / out_name
        link_or_copy(src_img, dst_img)
        with Image.open(src_img) as im:
            iw, ih = im.size
        images.append({
            "id": img_id,
            "file_name": out_name,
            "width": iw,
            "height": ih,
        })
        for cls_id, x, y, w_px, h_px in read_yolo_boxes_px(src_lbl, iw, ih):
            annotations.append({
                "id": ann_id,
                "image_id": img_id,
                "category_id": cls_id,
                "bbox": [round(x, 2), round(y, 2), round(w_px, 2), round(h_px, 2)],
                "area": round(w_px * h_px, 2),
                "iscrowd": 0,
            })
            cls_counts[CLASS_NAMES[cls_id]] += 1
            ann_id += 1

    coco_json = {
        "info": {"description": "conta-breja bottle_dataset_v3 frontier 4-class dataset"},
        "licenses": [],
        "categories": categories,
        "images": images,
        "annotations": annotations,
    }
    (split_dir / "_annotations.coco.json").write_text(json.dumps(coco_json))
    return cls_counts


def main() -> None:
    teacher_train, teacher_val = resolve_teacher_entries()
    synth_imgs = sorted((SYNTH / "images").glob("*.jpg"))
    synth_lbl_dir = SYNTH / "labels"

    print(f"[splits] synth_frontier={len(synth_imgs)} | teacher_train={len(teacher_train)} (x{TEACHER_UPSAMPLE}) | teacher_val={len(teacher_val)}")
    if not synth_imgs:
        raise RuntimeError("No synthetic images found in synth_frontier/images/. Run synth_frontier.py first.")
    if not teacher_val:
        print("[warn] teacher_val is empty — wait for Helium A to finish real_scenes_val labels before training!")

    # Clean old split dirs
    for d in [YOLO_DS, COCO_DS]:
        if d.exists():
            shutil.rmtree(d)

    for sub in ["images/train", "labels/train", "images/val", "labels/val"]:
        (YOLO_DS / sub).mkdir(parents=True, exist_ok=True)

    train_items: List[Tuple[str, Path, Path]] = []
    # Prefer harmonized images if iclight_harmonize.py produced them
    harm_dir = SYNTH / "images_harmonized"
    for p in synth_imgs:
        lbl = synth_lbl_dir / f"{p.stem}.txt"
        if not lbl.exists():
            continue
        use_img = (harm_dir / p.name) if (harm_dir / p.name).exists() else p
        train_items.append((f"{p.stem}.jpg", use_img, lbl))

    for rep in range(TEACHER_UPSAMPLE):
        for key, img_p, lbl_p in teacher_train:
            train_items.append((f"tea_r{rep}_{key}.jpg", img_p, lbl_p))

    val_items: List[Tuple[str, Path, Path]] = [
        (f"val_{key}.jpg", img_p, lbl_p) for key, img_p, lbl_p in teacher_val
    ]

    # Write YOLO split
    for out_name, img_p, lbl_p in train_items:
        stem = Path(out_name).stem
        link_or_copy(img_p, YOLO_DS / "images/train" / out_name)
        link_or_copy(lbl_p, YOLO_DS / "labels/train" / f"{stem}.txt")
    for out_name, img_p, lbl_p in val_items:
        stem = Path(out_name).stem
        link_or_copy(img_p, YOLO_DS / "images/val" / out_name)
        link_or_copy(lbl_p, YOLO_DS / "labels/val" / f"{stem}.txt")

    yaml_text = (
        f"path: {YOLO_DS}\n"
        f"train: images/train\n"
        f"val: images/val\n"
        f"nc: {len(CLASS_NAMES)}\n"
        f"names:\n"
        + "".join(f"  {i}: {name}\n" for i, name in enumerate(CLASS_NAMES))
    )
    (YOLO_DS / "data.yaml").write_text(yaml_text)

    # Write COCO split (for RF-DETR Medium)
    train_cls = write_coco_split(COCO_DS / "train", train_items)
    val_cls = write_coco_split(COCO_DS / "valid", val_items)
    write_coco_split(COCO_DS / "test", val_items)

    summary = {
        "train_images": len(train_items),
        "val_images": len(val_items),
        "synth_images": len(synth_imgs),
        "teacher_train_unique": len(teacher_train),
        "teacher_upsample": TEACHER_UPSAMPLE,
        "train_class_counts": train_cls,
        "val_class_counts": val_cls,
    }
    (V3 / "splits_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
