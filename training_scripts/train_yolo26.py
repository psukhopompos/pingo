#!/usr/bin/env python3
"""Train YOLO26s (Dec 2026 NMS-free + STAL, 4 classes: bottle, can, pack_6x, fardo_12x)
on Apple M2 MPS using a balanced zero-swap dataset: 100% of real teacher frames (4x) + 320 diverse synth images.
Saves best weights -> ./models/breja_yolo26_v3.pt
"""
from __future__ import annotations

import os
import random
import shutil
import time
from pathlib import Path

V3 = Path("./dataset_v3")
WEIGHTS = V3 / "weights" / "yolo26s.pt"
SRC_YOLO = V3 / "yolo_ds"
FAST_YOLO = V3 / "yolo_ds_fast"
RUNS_DIR = V3 / "runs_yolo26"
DEPLOY_PATH = Path("./models/breja_yolo26_v3.pt")


def build_balanced_subset() -> Path:
    if FAST_YOLO.exists():
        shutil.rmtree(FAST_YOLO)
    for sp in ("train", "val"):
        (FAST_YOLO / "images" / sp).mkdir(parents=True, exist_ok=True)
        (FAST_YOLO / "labels" / sp).mkdir(parents=True, exist_ok=True)

    # Copy all val images untouched
    for img_p in sorted((SRC_YOLO / "images" / "val").iterdir()):
        lbl_p = SRC_YOLO / "labels" / "val" / (img_p.stem + ".txt")
        if lbl_p.exists():
            os.symlink(img_p.resolve(), FAST_YOLO / "images" / "val" / img_p.name)
            os.symlink(lbl_p.resolve(), FAST_YOLO / "labels" / "val" / lbl_p.name)

    train_imgs = sorted((SRC_YOLO / "images" / "train").iterdir())
    real_imgs = [p for p in train_imgs if not p.stem.startswith("synth_")]
    synth_imgs = [p for p in train_imgs if p.stem.startswith("synth_")]

    random.seed(42)
    picked_synth = sorted(random.sample(synth_imgs, min(320, len(synth_imgs))))
    chosen = real_imgs + picked_synth
    print(f"[fast_ds] train={len(chosen)} (real_upsampled={len(real_imgs)}, synth={len(picked_synth)}) | val={len(list((FAST_YOLO/'images'/'val').iterdir()))}", flush=True)

    for img_p in chosen:
        lbl_p = SRC_YOLO / "labels" / "train" / (img_p.stem + ".txt")
        if lbl_p.exists():
            os.symlink(img_p.resolve(), FAST_YOLO / "images" / "train" / img_p.name)
            os.symlink(lbl_p.resolve(), FAST_YOLO / "labels" / "train" / lbl_p.name)

    yaml_p = FAST_YOLO / "data.yaml"
    yaml_p.write_text(
        f"path: {FAST_YOLO}\n"
        "train: images/train\n"
        "val: images/val\n"
        "nc: 4\n"
        "names:\n"
        "  0: bottle\n"
        "  1: can\n"
        "  2: pack_6x\n"
        "  3: fardo_12x\n"
    )
    return yaml_p


def main() -> None:
    from ultralytics import YOLO

    yaml_p = build_balanced_subset()
    t0 = time.time()
    model = YOLO(str(WEIGHTS))
    model.train(
        data=str(yaml_p),
        device="mps",
        imgsz=640,
        epochs=18,
        batch=8,
        patience=6,
        workers=0,
        project=str(RUNS_DIR),
        name="yolo26s_v3",
        exist_ok=True,
        cos_lr=True,
        mosaic=0.7,
        mixup=0.1,
        copy_paste=0.1,
        hsv_h=0.015,
        hsv_s=0.5,
        hsv_v=0.4,
        degrees=8.0,
        scale=0.35,
        fliplr=0.5,
        plots=True,
    )

    best_pt = RUNS_DIR / "yolo26s_v3" / "weights" / "best.pt"
    if not best_pt.exists():
        raise RuntimeError(f"Expected best checkpoint missing: {best_pt}")

    DEPLOY_PATH.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best_pt, DEPLOY_PATH)
    print(f"[yolo26s] DONE in {(time.time() - t0) / 60:.1f} min. Copied {best_pt} -> {DEPLOY_PATH}", flush=True)


if __name__ == "__main__":
    main()
