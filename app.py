import asyncio
import csv
import io
import json
import os
import shutil
import statistics
import threading
import time
import uuid
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any
import numpy as np
from fastapi import Cookie, FastAPI, File, Form, Header, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageDraw, ImageFont, ImageOps
from pydantic import BaseModel

import db
import hes
from detector import ContaBrejaEngine, V2_ROOT
from stitcher import RetailGlueStitcher

app = FastAPI(title="conta-breja", version="3.0.0")
_stitcher = RetailGlueStitcher(prefer_kornia=False)
STATIC_DIR = db.APP_DIR / "static"
STATIC_DIR.mkdir(parents=True, exist_ok=True)
TRACES_DIR = db.UPLOADS_DIR / "traces"
TRACES_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

engine: ContaBrejaEngine | None = None
# Dedicated single-worker MPS inference pool so event loop NEVER blocks!
infer_pool = ThreadPoolExecutor(max_workers=1)
hillclimb_lock = threading.Lock()
rate_buckets: dict[str, deque[float]] = defaultdict(deque)
client_log_buckets: dict[str, deque[float]] = defaultdict(deque)
MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB
MAX_SCANS_PER_MIN = 45
MAX_CLIENT_LOGS_PER_MIN = 60
COOKIE_NAME = "cb_token"


@app.on_event("startup")
def startup_event() -> None:
    global engine
    db.init_db()
    # Sync all 30 Frontier v3.0 SKUs without overwriting user-edited prices/multipliers
    conn = db.get_conn()
    from catalog import DEFAULT_SKUS
    now = time.time()
    for s in DEFAULT_SKUS:
        conn.execute(
            """
            INSERT OR IGNORE INTO catalog_skus (
                venue_id, sku_id, name, short_name, category, color,
                unit_cost_brl, default_multiplier, visual_hint, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "bar-principal",
                s["sku_id"],
                s["name"],
                s["short_name"],
                s["category"],
                s["color"],
                s["unit_cost_brl"],
                s["default_multiplier"],
                s["visual_hint"],
                now,
            ),
        )
        conn.execute(
            "UPDATE catalog_skus SET name = ?, short_name = ?, category = ?, color = ?, visual_hint = ? WHERE sku_id = ?",
            (s["name"], s["short_name"], s["category"], s["color"], s["visual_hint"], s["sku_id"]),
        )
    # Remove legacy 896d CLIP/DINOv2 prototypes & ensure Frontier v3.0 policy is active
    act_pol = conn.execute("SELECT version, config_json FROM policies WHERE is_active = 1 LIMIT 1").fetchone()
    if act_pol:
        cfg = json.loads(act_pol["config_json"])
        if cfg.get("name") != db.DEFAULT_POLICY["name"]:
            max_v = conn.execute("SELECT COALESCE(MAX(version), 0) AS v FROM policies").fetchone()["v"]
            new_v = int(max_v) + 1
            v3_cfg = dict(db.DEFAULT_POLICY, version=new_v)
            conn.execute("UPDATE policies SET is_active = 0")
            conn.execute(
                "INSERT INTO policies (version, created_at, hes_score, holdout_hes, notes, config_json, is_active) VALUES (?, ?, ?, ?, ?, ?, 1)",
                (new_v, now, 0.655, None, "Frontier v3.0: YOLO26s + SigLino (DINOv3-S + SigLIP2-NaFlex + LAB) + Sub-Center ArcFace 256d", json.dumps(v3_cfg)),
            )
    conn.commit()
    conn.close()
    engine = ContaBrejaEngine()


def require_venue(
    authorization: str | None = Header(default=None),
    cb_token: str | None = Cookie(default=None),
) -> str:
    tok = None
    if authorization and authorization.lower().startswith("bearer "):
        tok = authorization.split(" ", 1)[1].strip()
    if not tok:
        tok = cb_token
    venue_id = db.lookup_auth_token(tok)
    if not venue_id:
        raise HTTPException(status_code=401, detail="PIN necessário")
    return venue_id


def _client_ip(request: Request) -> str:
    return request.headers.get("cf-connecting-ip") or (request.client.host if request.client else "local")


def _client_ua(request: Request) -> str:
    return (request.headers.get("user-agent") or "")[:240]


def check_rate_limit(request: Request) -> None:
    ip = _client_ip(request)
    now = time.time()
    q = rate_buckets[ip]
    while q and now - q[0] > 60.0:
        q.popleft()
    if len(q) >= MAX_SCANS_PER_MIN:
        raise HTTPException(status_code=429, detail="Muitas fotos por minuto — aguarde alguns segundos")
    q.append(now)


def check_client_log_rate_limit(request: Request) -> None:
    ip = _client_ip(request)
    now = time.time()
    q = client_log_buckets[ip]
    while q and now - q[0] > 60.0:
        q.popleft()
    if len(q) >= MAX_CLIENT_LOGS_PER_MIN:
        raise HTTPException(status_code=429, detail="Too many client logs")
    q.append(now)


def _optional_venue(
    authorization: str | None = None,
    cb_token: str | None = None,
) -> str | None:
    tok = None
    if authorization and authorization.lower().startswith("bearer "):
        tok = authorization.split(" ", 1)[1].strip()
    if not tok:
        tok = cb_token
    return db.lookup_auth_token(tok)


def _compute_sharpness(img: Image.Image) -> float:
    """Fast Laplacian variance on a small grayscale thumbnail using numpy."""
    try:
        thumb = img.convert("L")
        thumb.thumbnail((256, 256))
        arr = np.asarray(thumb, dtype=np.float32)
        if arr.shape[0] < 3 or arr.shape[1] < 3:
            return 0.0
        lap = (
            -4.0 * arr[1:-1, 1:-1]
            + arr[:-2, 1:-1]
            + arr[2:, 1:-1]
            + arr[1:-1, :-2]
            + arr[1:-1, 2:]
        )
        return round(float(np.var(lap)), 2)
    except Exception:
        return 0.0


def _hex_to_rgb(hex_color: str | None) -> tuple[int, int, int]:
    if not hex_color or not isinstance(hex_color, str):
        return (34, 197, 94)
    h = hex_color.strip().lstrip("#")
    if len(h) != 6:
        return (34, 197, 94)
    try:
        return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))
    except Exception:
        return (34, 197, 94)


def _ink_for_rgb(rgb: tuple[int, int, int]) -> tuple[int, int, int]:
    lum = rgb[0] * 0.299 + rgb[1] * 0.587 + rgb[2] * 0.114
    return (11, 18, 32) if lum > 145 else (255, 255, 255)


def _save_annotated_trace(dst_path: Path, scan_id: str, boxes: list[dict[str, Any]]) -> str | None:
    """Render SKU-colored bounding boxes + short tag onto JPEG for /traces."""
    try:
        TRACES_DIR.mkdir(parents=True, exist_ok=True)
        out_path = TRACES_DIR / f"{scan_id}_annot.jpg"
        with Image.open(dst_path) as im:
            canvas = im.convert("RGB")
        draw = ImageDraw.Draw(canvas)
        font = ImageFont.load_default()
        lw = max(2, min(4, canvas.width // 360))
        for b in boxes or []:
            if not isinstance(b, dict):
                continue
            if b.get("sku_id") == "__reject__":
                continue
            xyxy = b.get("xyxy")
            if not xyxy or len(xyxy) < 4:
                continue
            x1, y1, x2, y2 = [float(v) for v in xyxy[:4]]
            rgb = _hex_to_rgb(b.get("color"))
            ink = _ink_for_rgb(rgb)
            draw.rectangle([x1, y1, x2, y2], outline=rgb, width=lw)

            short = str(b.get("short_name") or b.get("sku_id") or "SKU")[:14]
            mult = int(b.get("multiplier") or 1)
            if mult > 1:
                short = f"{short} x{mult}"
            score = b.get("score")
            if score is None:
                score = b.get("conf")
            label = f"{short} {float(score):.2f}" if isinstance(score, (int, float)) else short

            try:
                tb = draw.textbbox((0, 0), label, font=font)
                tw, th = tb[2] - tb[0], tb[3] - tb[1]
            except Exception:
                tw, th = len(label) * 6, 10
            tx = max(0, min(int(x1), max(0, canvas.width - tw - 6)))
            ty = int(y1) - th - 6
            if ty < 0:
                ty = max(0, int(y1) + 2)
            draw.rectangle([tx, ty, tx + tw + 6, ty + th + 4], fill=rgb)
            draw.text((tx + 3, ty + 2), label, fill=ink, font=font)

        canvas.save(out_path, format="JPEG", quality=82, optimize=True)
        return f"/api/trace-image/{scan_id}"
    except Exception as e:
        print(f"annotate trace warning: {e}", flush=True)
        return None


def venue_stats(venue_id: str) -> dict[str, Any]:
    conn = db.get_conn()
    rows = conn.execute(
        "SELECT final_count, fp_count, fn_count, hes_frame, total_units, total_brl, proto_hits, vlm_cost_usd "
        "FROM scans WHERE venue = ? AND audited = 1",
        (venue_id,),
    ).fetchall()
    conn.close()
    proto_map = db.count_sku_prototypes(venue_id)
    total_audits = len(rows)
    zero_edits = sum(1 for r in rows if (r["fp_count"] or 0) + (r["fn_count"] or 0) == 0)
    avg_hes = round(sum(float(r["hes_frame"] or 0.0) for r in rows) / total_audits, 3) if total_audits else None
    total_brejas = sum(int(r["final_count"] or r["total_units"] or 0) for r in rows)
    reject_protos = proto_map.get("__reject__", 0)
    pos_protos = sum(v for k, v in proto_map.items() if k != "__reject__")
    return {
        "venue": venue_id,
        "audited_scans": total_audits,
        "zero_edit_rate": round(zero_edits / total_audits, 3) if total_audits else 1.0,
        "avg_hes": avg_hes,
        "total_brejas": total_brejas,
        "pos_prototypes": pos_protos,
        "neg_prototypes": reject_protos,
        "proto_by_sku": proto_map,
    }


def compute_session_rollup(session_id: str, venue_id: str) -> dict[str, Any]:
    catalog = db.get_catalog(venue_id)
    cat_map = {s["sku_id"]: s for s in catalog}
    conn = db.get_conn()
    sess = conn.execute("SELECT * FROM sessions WHERE session_id = ? AND venue_id = ?", (session_id, venue_id)).fetchone()
    if not sess:
        conn.close()
        raise HTTPException(status_code=404, detail="Sessão não encontrada")
    scans = conn.execute(
        "SELECT id, created_at, mode, status, image_path, width, height, latency_ms, policy_version, "
        "pred_boxes_json, hybrid_embs_blob, clusters_json, sku_breakdown_json, total_units, total_brl, "
        "proto_hits, vlm_cost_usd, audited, final_count, fp_count, fn_count, hes_frame, gt_points_json "
        "FROM scans WHERE session_id = ? ORDER BY created_at ASC",
        (session_id,),
    ).fetchall()
    conn.close()

    sku_totals: dict[str, dict[str, Any]] = {}
    scan_list = []
    grand_boxes = 0
    grand_units = 0
    grand_brl = 0.0
    total_vlm_usd = 0.0

    for s in scans:
        boxes = json.loads(s["pred_boxes_json"] or "[]")
        clusters = json.loads(s["clusters_json"] or "[]")
        added_pts = json.loads(s["gt_points_json"] or "[]")

        # Live recalculate costs from current editable catalog!
        local_agg: dict[str, dict[str, Any]] = {}
        for bx in boxes:
            sid = bx.get("sku_id", "outro_breja") if isinstance(bx, dict) else "outro_breja"
            if sid == "__reject__":
                continue
            meta = cat_map.get(sid, cat_map.get("outro_breja"))
            mult = int(bx.get("multiplier", meta["default_multiplier"])) if isinstance(bx, dict) else int(meta["default_multiplier"])
            cost = float(meta["unit_cost_brl"])
            entry = local_agg.setdefault(
                meta["sku_id"],
                {
                    "sku_id": meta["sku_id"],
                    "name": meta["name"],
                    "short_name": meta["short_name"],
                    "color": meta["color"],
                    "category": meta["category"],
                    "count": 0,
                    "multiplier": mult,
                    "units": 0,
                    "unit_cost_brl": cost,
                    "subtotal_brl": 0.0,
                },
            )
            entry["count"] += 1
            entry["units"] += mult
            entry["subtotal_brl"] = round(entry["subtotal_brl"] + cost, 2)

        for pt in added_pts:
            sid = pt[2] if len(pt) >= 3 else "outro_breja"
            meta = cat_map.get(sid, cat_map.get("outro_breja"))
            mult = int(pt[3]) if len(pt) >= 4 else int(meta["default_multiplier"])
            cost = float(meta["unit_cost_brl"])
            entry = local_agg.setdefault(
                meta["sku_id"],
                {
                    "sku_id": meta["sku_id"],
                    "name": meta["name"],
                    "short_name": meta["short_name"],
                    "color": meta["color"],
                    "category": meta["category"],
                    "count": 0,
                    "multiplier": mult,
                    "units": 0,
                    "unit_cost_brl": cost,
                    "subtotal_brl": 0.0,
                },
            )
            entry["count"] += 1
            entry["units"] += mult
            entry["subtotal_brl"] = round(entry["subtotal_brl"] + cost, 2)

        s_units = sum(v["units"] for v in local_agg.values())
        s_brl = round(sum(v["subtotal_brl"] for v in local_agg.values()), 2)
        s_boxes = sum(v["count"] for v in local_agg.values())

        for sid, v in local_agg.items():
            g = sku_totals.setdefault(sid, dict(v, count=0, units=0, subtotal_brl=0.0))
            g["count"] += v["count"]
            g["units"] += v["units"]
            g["subtotal_brl"] = round(g["subtotal_brl"] + v["subtotal_brl"], 2)

        grand_boxes += s_boxes
        grand_units += s_units
        grand_brl = round(grand_brl + s_brl, 2)
        total_vlm_usd += float(s["vlm_cost_usd"] or 0.0)

        scan_list.append({
            "scan_id": s["id"],
            "image_url": f"/api/upload/{s['id']}",
            "mode": s["mode"],
            "status": s["status"],
            "width": s["width"],
            "height": s["height"],
            "latency_ms": s["latency_ms"],
            "policy_version": s["policy_version"],
            "boxes": boxes,
            "clusters": clusters,
            "added_points": added_pts,
            "total_boxes": s_boxes,
            "total_units": s_units,
            "total_brl": s_brl,
            "proto_hits": s["proto_hits"] or 0,
            "audited": bool(s["audited"]),
            "sku_breakdown": sorted(local_agg.values(), key=lambda x: x["subtotal_brl"], reverse=True),
        })

    # Optional multi-shot overlap dedup metadata via RetailGlueStitcher
    overlap_dedup_count = 0
    stitch_pairs: list[dict[str, Any]] = []
    if len(scans) >= 2:
        for idx in range(1, len(scans)):
            prev_s, curr_s = scans[idx - 1], scans[idx]
            try:
                p_prev, p_curr = Path(prev_s["image_path"]), Path(curr_s["image_path"])
                if not p_prev.exists() or not p_curr.exists():
                    continue
                b_prev = [bx["xyxy"][:4] for bx in json.loads(prev_s["pred_boxes_json"] or "[]") if isinstance(bx, dict) and "xyxy" in bx]
                b_curr = [bx["xyxy"][:4] for bx in json.loads(curr_s["pred_boxes_json"] or "[]") if isinstance(bx, dict) and "xyxy" in bx]
                e_prev = db.decode_embs(prev_s["hybrid_embs_blob"], dim=256) if prev_s["hybrid_embs_blob"] else None
                e_curr = db.decode_embs(curr_s["hybrid_embs_blob"], dim=256) if curr_s["hybrid_embs_blob"] else None
                if e_prev is not None and len(e_prev) != len(b_prev):
                    e_prev = None
                if e_curr is not None and len(e_curr) != len(b_curr):
                    e_curr = None
                with Image.open(p_prev) as im_a, Image.open(p_curr) as im_b:
                    st = _stitcher.deduplicate_pair(im_a.convert("RGB"), b_prev, e_prev, im_b.convert("RGB"), b_curr, e_curr)
                if st.inliers >= 12 and st.duplicate_indices_b:
                    overlap_dedup_count += len(st.duplicate_indices_b)
                    stitch_pairs.append({
                        "from_scan": prev_s["id"],
                        "to_scan": curr_s["id"],
                        "duplicates": len(st.duplicate_indices_b),
                        "inliers": st.inliers,
                        "method": st.method,
                        "confidence": st.confidence,
                    })
            except Exception:
                continue

    return {
        "session_id": sess["session_id"],
        "venue_id": sess["venue_id"],
        "title": sess["title"],
        "status": sess["status"],
        "scan_count": len(scan_list),
        "total_boxes": grand_boxes,
        "total_units": grand_units,
        "total_brl": grand_brl,
        "overlap_dedup_count": overlap_dedup_count,
        "stitch_pairs": stitch_pairs,
        "vlm_cost_usd": round(total_vlm_usd, 6),
        "sku_breakdown": sorted(sku_totals.values(), key=lambda x: x["subtotal_brl"], reverse=True),
        "scans": scan_list,
    }


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    return HTMLResponse((STATIC_DIR / "index.html").read_text())


@app.get("/favicon.ico")
def favicon():
    p = STATIC_DIR / "favicon.svg"
    if p.exists():
        return FileResponse(p, media_type="image/svg+xml")
    raise HTTPException(status_code=404)


@app.get("/api/health")
def health() -> dict[str, Any]:
    policy = db.get_active_policy()
    return {
        "ok": True,
        "service": "conta-breja",
        "stack": "frontier-v3.0",
        "stage1": "yolo26s",
        "stage2": "siglino-arcface-256d",
        "vlm": "gemma-4-e4b-it-4bit-local",
        "device": engine.device if engine else "initializing",
        "mps": (engine.device == "mps") if engine else False,
        "models_loaded": engine is not None,
        "policy_version": policy["version"],
        "sku_count": len(db.get_catalog("bar-principal")),
        "uptime_s": round(time.time() - engine.start_time, 1) if engine else 0.0,
    }


class AuthPayload(BaseModel):
    pin: str


@app.post("/api/auth")
def auth(payload: AuthPayload) -> JSONResponse:
    venue = db.verify_pin(payload.pin)
    if not venue:
        raise HTTPException(status_code=401, detail="PIN incorreto")
    token = db.create_auth_token(venue["venue_id"])
    resp = JSONResponse({
        "ok": True,
        "token": token,
        "venue_id": venue["venue_id"],
        "venue_name": venue["name"],
        "venue_stats": venue_stats(venue["venue_id"]),
    })
    resp.set_cookie(COOKIE_NAME, token, httponly=True, samesite="lax", max_age=86400 * 7)
    return resp


@app.get("/api/me")
def me(authorization: str | None = Header(default=None), cb_token: str | None = Cookie(default=None)) -> dict[str, Any]:
    venue_id = require_venue(authorization, cb_token)
    return {
        "ok": True,
        "venue_id": venue_id,
        "catalog": db.get_catalog(venue_id),
        "venue_stats": venue_stats(venue_id),
        "policy_version": db.get_active_policy()["version"],
    }


@app.get("/api/catalog")
def get_catalog_route(authorization: str | None = Header(default=None), cb_token: str | None = Cookie(default=None)) -> dict[str, Any]:
    venue_id = require_venue(authorization, cb_token)
    return {"venue_id": venue_id, "skus": db.get_catalog(venue_id)}


class CatalogPatch(BaseModel):
    unit_cost_brl: float | None = None
    default_multiplier: int | None = None


@app.patch("/api/catalog/{sku_id}")
def patch_catalog_route(
    sku_id: str,
    payload: CatalogPatch,
    authorization: str | None = Header(default=None),
    cb_token: str | None = Cookie(default=None),
) -> dict[str, Any]:
    venue_id = require_venue(authorization, cb_token)
    updated = db.update_catalog_sku(venue_id, sku_id, payload.unit_cost_brl, payload.default_multiplier)
    if not updated:
        raise HTTPException(status_code=404, detail="SKU não encontrado")
    return {"ok": True, "sku": updated}


@app.get("/api/samples")
def list_samples(authorization: str | None = Header(default=None), cb_token: str | None = Cookie(default=None)) -> list[dict[str, Any]]:
    require_venue(authorization, cb_token)
    samples = [
        {"key": "IMG_2800/frame_002.jpg", "label": "Cervejeira Metalfrio (Heineken + Amstel + Praya)", "group": "cervejeira"},
        {"key": "IMG_2798/frame_005.jpg", "label": "Geladeira Mista (FYS + Coca + Águas)", "group": "geladeira"},
        {"key": "IMG_2799/frame_015.jpg", "label": "Prateleira Cheia (FYS Limão/Guaraná + Coca)", "group": "geladeira"},
        {"key": "IMG_2801/frame_008.jpg", "label": "Câmara Fria (Aperol + 6pk Amstel + Fardo Água)", "group": "camara"},
        {"key": "IMG_2801/frame_013.jpg", "label": "Câmara Fria Densa (Latas + 6pk + Engradado)", "group": "camara"},
        {"key": "IMG_2798/frame_001.jpg", "label": "Close-up Latas FYS & Águas", "group": "geladeira"},
        {"key": "IMG_2799/frame_002.jpg", "label": "Topo FYS Limão & Guaraná", "group": "geladeira"},
        {"key": "IMG_2800/frame_010.jpg", "label": "Cervejeira Ângulo Aberto", "group": "cervejeira"},
    ]
    out = []
    for s in samples:
        p = V2_ROOT / s["key"]
        if p.exists():
            v, f = s["key"].split("/")
            out.append({**s, "url": f"/api/sample-image/{v}/{f}"})
    return out


@app.get("/api/sample-image/{video}/{frame}")
def get_sample_image(video: str, frame: str):
    if "/" in video or "/" in frame or ".." in video or ".." in frame:
        raise HTTPException(status_code=400, detail="Invalid path")
    p = V2_ROOT / video / frame
    if not p.exists():
        raise HTTPException(status_code=404, detail="Sample not found")
    return FileResponse(p)


@app.get("/api/upload/{scan_id}")
def get_uploaded_image(scan_id: str):
    if "/" in scan_id or ".." in scan_id:
        raise HTTPException(status_code=400, detail="Invalid scan id")
    p = db.UPLOADS_DIR / f"{scan_id}.jpg"
    if not p.exists():
        raise HTTPException(status_code=404, detail="Image not found")
    return FileResponse(p)


@app.get("/api/trace-image/{scan_id}")
def get_trace_image(scan_id: str):
    if "/" in scan_id or "\\" in scan_id or ".." in scan_id:
        raise HTTPException(status_code=400, detail="Invalid scan id")
    p = TRACES_DIR / f"{scan_id}_annot.jpg"
    if not p.exists():
        raise HTTPException(status_code=404, detail="Trace image not found")
    return FileResponse(p, media_type="image/jpeg")


class SessionCreate(BaseModel):
    title: str | None = None


@app.post("/api/sessions")
def create_session_route(
    payload: SessionCreate | None = None,
    authorization: str | None = Header(default=None),
    cb_token: str | None = Cookie(default=None),
) -> dict[str, Any]:
    venue_id = require_venue(authorization, cb_token)
    sid = uuid.uuid4().hex[:10]
    title = (payload.title if payload and payload.title else time.strftime("Contagem %d/%m %H:%M"))
    return db.create_session(sid, venue_id, title)


@app.get("/api/sessions/{session_id}")
def get_session_route(
    session_id: str,
    authorization: str | None = Header(default=None),
    cb_token: str | None = Cookie(default=None),
) -> dict[str, Any]:
    venue_id = require_venue(authorization, cb_token)
    return compute_session_rollup(session_id, venue_id)


@app.post("/api/scan")
async def scan_image(
    request: Request,
    file: UploadFile | None = File(default=None),
    sample_key: str | None = Form(default=None),
    session_id: str | None = Form(default=None),
    mode: str = Form(default="fast"),
    use_vlm: bool = Form(default=False),
    authorization: str | None = Header(default=None),
    cb_token: str | None = Cookie(default=None),
) -> dict[str, Any]:
    venue_id = require_venue(authorization, cb_token)
    check_rate_limit(request)
    assert engine is not None

    scan_id = uuid.uuid4().hex[:12]
    dst_path = db.UPLOADS_DIR / f"{scan_id}.jpg"
    t_req_start = time.perf_counter()
    c_ip = _client_ip(request)
    c_ua = _client_ua(request)
    decode_ms = 0
    sharpness = 0.0
    img_w: int | None = None
    img_h: int | None = None
    run_mode = mode if mode in ("fast", "deep") else "fast"

    try:
        t_dec = time.perf_counter()
        if file is not None:
            raw_bytes = await file.read()
            if len(raw_bytes) > MAX_UPLOAD_BYTES:
                raise HTTPException(status_code=413, detail="Imagem muito grande (máx 10MB)")
            tmp_path = db.UPLOADS_DIR / f"{scan_id}_raw"
            tmp_path.write_bytes(raw_bytes)
            try:
                img = ImageOps.exif_transpose(Image.open(tmp_path)).convert("RGB")
                img_w, img_h = img.size
                sharpness = _compute_sharpness(img)
                img.save(dst_path, quality=90)
            except HTTPException:
                raise
            except Exception:
                raise HTTPException(status_code=400, detail="Arquivo de imagem inválido")
            finally:
                tmp_path.unlink(missing_ok=True)
        elif sample_key:
            parts = sample_key.split("/")
            if len(parts) != 2 or any(".." in p for p in parts):
                raise HTTPException(status_code=400, detail="Invalid sample_key")
            src = V2_ROOT / parts[0] / parts[1]
            if not src.exists():
                raise HTTPException(status_code=404, detail="Sample not found")
            shutil.copyfile(src, dst_path)
            try:
                with Image.open(dst_path) as sim:
                    sim_rgb = ImageOps.exif_transpose(sim).convert("RGB")
                    img_w, img_h = sim_rgb.size
                    sharpness = _compute_sharpness(sim_rgb)
            except Exception:
                pass
        else:
            raise HTTPException(status_code=400, detail="Provide file or sample_key")
        decode_ms = int((time.perf_counter() - t_dec) * 1000)

        if not session_id:
            session_id = uuid.uuid4().hex[:10]
            db.create_session(session_id, venue_id, time.strftime("Contagem %d/%m %H:%M"))

        loop = asyncio.get_running_loop()
        pred = await loop.run_in_executor(
            infer_pool,
            lambda: engine.predict(dst_path, venue_id=venue_id, mode=run_mode, use_vlm=use_vlm),
        )

        conn = db.get_conn()
        conn.execute(
            """
            INSERT INTO scans (
                id, created_at, venue, session_id, mode, status, image_path, width, height,
                policy_version, latency_ms, pred_boxes_json, cand_boxes_json,
                cand_embs_blob, hybrid_embs_blob, clusters_json, sku_breakdown_json,
                total_units, total_brl, vlm_cost_usd, proto_hits
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                scan_id,
                time.time(),
                venue_id,
                session_id,
                run_mode,
                "deep_done" if run_mode == "deep" else "fast_done",
                str(dst_path),
                pred["width"],
                pred["height"],
                pred["policy_version"],
                pred["latency_ms"],
                json.dumps(pred["boxes"]),
                json.dumps(pred["cand_boxes"]),
                db.encode_embs(pred["cand_clip_embs"]),
                db.encode_embs(pred["cand_hybrid_embs"]),
                json.dumps(pred["clusters"]),
                json.dumps(pred["sku_breakdown"]),
                pred["total_units"],
                pred["total_brl"],
                pred["vlm_cost_usd"],
                pred["proto_hits"],
            ),
        )
        conn.commit()
        conn.close()

        annot_url = await asyncio.to_thread(_save_annotated_trace, dst_path, scan_id, pred["boxes"])
        timings = pred.get("timings") if isinstance(pred.get("timings"), dict) else {}
        total_ms = int((time.perf_counter() - t_req_start) * 1000)
        db.log_trace(
            scan_id=scan_id,
            venue_id=venue_id,
            client_ip=c_ip,
            user_agent=c_ua,
            event_type="scan",
            status="ok",
            img_w=pred["width"],
            img_h=pred["height"],
            sharpness=sharpness,
            decode_ms=decode_ms,
            detect_ms=int(timings.get("detect_ms", 0) or 0),
            embed_ms=int(timings.get("embed_ms", 0) or 0),
            classify_ms=int(timings.get("classify_ms", 0) or 0),
            total_ms=total_ms,
            raw_count=int(pred.get("raw_count", len(pred.get("cand_boxes") or [])) or 0),
            final_count=int(pred.get("total_boxes", len(pred.get("boxes") or [])) or 0),
            total_units=int(pred["total_units"]),
            total_brl=float(pred["total_brl"]),
            proto_hits=int(pred["proto_hits"]),
            vlm_model=pred.get("vlm_model_used"),
            annot_url=annot_url,
            meta={
                "sku_breakdown": pred.get("sku_breakdown", []),
                "tiled": bool(pred.get("tiled")),
                "mode": run_mode,
                "policy_version": pred.get("policy_version"),
                "sample_key": sample_key,
            },
        )

        return {
            "scan_id": scan_id,
            "session_id": session_id,
            "image_url": f"/api/upload/{scan_id}",
            "annot_url": annot_url,
            "sharpness": sharpness,
            "mode": run_mode,
            "width": pred["width"],
            "height": pred["height"],
            "boxes": pred["boxes"],
            "clusters": pred["clusters"],
            "sku_breakdown": pred["sku_breakdown"],
            "count": pred["total_units"],
            "total_boxes": pred["total_boxes"],
            "total_units": pred["total_units"],
            "total_brl": pred["total_brl"],
            "proto_hits": pred["proto_hits"],
            "vlm_cost_usd": pred["vlm_cost_usd"],
            "vlm_model_used": pred["vlm_model_used"],
            "tiled": pred["tiled"],
            "latency_ms": pred["latency_ms"],
            "policy_version": pred["policy_version"],
            "venue_stats": venue_stats(venue_id),
        }
    except HTTPException as exc:
        db.log_trace(
            scan_id=scan_id if dst_path.exists() else None,
            venue_id=venue_id,
            client_ip=c_ip,
            user_agent=c_ua,
            event_type="scan",
            status="error",
            error_msg=f"HTTP {exc.status_code}: {exc.detail}",
            img_w=img_w,
            img_h=img_h,
            sharpness=sharpness,
            decode_ms=decode_ms,
            total_ms=int((time.perf_counter() - t_req_start) * 1000),
            meta={"mode": run_mode, "sample_key": sample_key},
        )
        raise
    except Exception as exc:
        db.log_trace(
            scan_id=scan_id if dst_path.exists() else None,
            venue_id=venue_id,
            client_ip=c_ip,
            user_agent=c_ua,
            event_type="scan",
            status="error",
            error_msg=f"{type(exc).__name__}: {exc}",
            img_w=img_w,
            img_h=img_h,
            sharpness=sharpness,
            decode_ms=decode_ms,
            total_ms=int((time.perf_counter() - t_req_start) * 1000),
            meta={"mode": run_mode, "sample_key": sample_key},
        )
        raise


class AuditPayload(BaseModel):
    scan_id: str
    kept_boxes: list[dict[str, Any]]
    deleted_boxes: list[dict[str, Any]] = []
    added_points: list[list[Any]] = []
    dwell_ms: int = 2000


@app.post("/api/audit")
async def submit_audit(
    payload: AuditPayload,
    authorization: str | None = Header(default=None),
    cb_token: str | None = Cookie(default=None),
) -> dict[str, Any]:
    venue_id = require_venue(authorization, cb_token)
    assert engine is not None

    conn = db.get_conn()
    row = conn.execute("SELECT * FROM scans WHERE id = ? AND venue = ?", (payload.scan_id, venue_id)).fetchone()
    conn.close()
    if not row:
        raise HTTPException(status_code=404, detail="Scan not found")

    def _learn_and_save() -> dict[str, Any]:
        img = Image.open(row["image_path"]).convert("RGB")
        catalog = db.get_catalog(venue_id)
        cat_map = {s["sku_id"]: s for s in catalog}

        learned_pos = 0
        learned_neg = 0

        # 1. Deleted FPs -> __reject__ SKU prototype bank
        if payload.deleted_boxes:
            del_xyxy = [b["xyxy"][:4] for b in payload.deleted_boxes if "xyxy" in b]
            if del_xyxy:
                _, h_embs = engine.sku_engine.embed_crops_hybrid(img, del_xyxy, pad_frac=0.15)
                learned_neg += db.add_sku_prototypes(venue_id, "__reject__", "fp_delete", h_embs)

        # 2. Kept boxes (grouped by SKU — captures bulk 1-tap cluster reassignments!)
        by_sku_xyxy: dict[str, list[list[float]]] = defaultdict(list)
        for b in payload.kept_boxes:
            sid = b.get("sku_id", "outro_breja")
            if sid != "__reject__" and "xyxy" in b:
                by_sku_xyxy[sid].append(b["xyxy"][:4])

        for sid, xyxys in by_sku_xyxy.items():
            # Cap per SKU per scan to keep prototype bank diverse
            _, h_embs = engine.sku_engine.embed_crops_hybrid(img, xyxys[:10], pad_frac=0.15)
            learned_pos += db.add_sku_prototypes(venue_id, sid, "audit_kept_or_reassigned", h_embs)

        # 3. Added 1-click FN pins -> lifted local median boxes -> pos prototypes
        widths = [b["xyxy"][2] - b["xyxy"][0] for b in payload.kept_boxes if "xyxy" in b] or [70.0]
        heights = [b["xyxy"][3] - b["xyxy"][1] for b in payload.kept_boxes if "xyxy" in b] or [140.0]
        mw = max(36.0, min(140.0, statistics.median(widths)))
        mh = max(60.0, min(260.0, statistics.median(heights)))
        fn_by_sku: dict[str, list[list[float]]] = defaultdict(list)
        for pt in payload.added_points:
            px, py = float(pt[0]), float(pt[1])
            sid = str(pt[2]) if len(pt) >= 3 else "outro_breja"
            fn_by_sku[sid].append([
                max(0.0, px - mw * 0.5),
                max(0.0, py - mh * 0.5),
                min(float(img.width), px + mw * 0.5),
                min(float(img.height), py + mh * 0.5),
            ])
        for sid, xyxys in fn_by_sku.items():
            _, h_embs = engine.sku_engine.embed_crops_hybrid(img, xyxys, pad_frac=0.15)
            learned_pos += db.add_sku_prototypes(venue_id, sid, "fn_add", h_embs)

        # Recompute scan totals & HES
        tp = len(payload.kept_boxes)
        fp = len(payload.deleted_boxes)
        fn = len(payload.added_points)
        total_units = sum(int(b.get("multiplier", 1)) for b in payload.kept_boxes) + sum(
            int(p[3]) if len(p) >= 4 else int(cat_map.get(str(p[2]) if len(p) >= 3 else "outro_breja", {}).get("default_multiplier", 1))
            for p in payload.added_points
        )
        total_brl = round(
            sum(float(cat_map.get(b.get("sku_id", "outro_breja"), {"unit_cost_brl": 4.5})["unit_cost_brl"]) for b in payload.kept_boxes)
            + sum(float(cat_map.get(str(p[2]) if len(p) >= 3 else "outro_breja", {"unit_cost_brl": 4.5})["unit_cost_brl"]) for p in payload.added_points),
            2,
        )
        final_box_count = tp + fn
        cost, _ = hes.frame_hes_cost(tp, fp, fn, max(final_box_count, 1))
        hes_frame = round(1.0 - cost / (1.6 * max(final_box_count, 1)), 4)

        conn_w = db.get_conn()
        conn_w.execute(
            """
            UPDATE scans
            SET audited = 1, pred_boxes_json = ?, final_count = ?, total_units = ?, total_brl = ?,
                fp_count = ?, fn_count = ?, hes_frame = ?, dwell_ms = ?,
                gt_boxes_json = ?, gt_points_json = ?
            WHERE id = ?
            """,
            (
                json.dumps(payload.kept_boxes),
                final_box_count,
                total_units,
                total_brl,
                fp,
                fn,
                hes_frame,
                payload.dwell_ms,
                json.dumps([b["xyxy"][:4] for b in payload.kept_boxes if "xyxy" in b]),
                json.dumps(payload.added_points),
                payload.scan_id,
            ),
        )
        audited_total = conn_w.execute("SELECT COUNT(*) AS c FROM scans WHERE venue = ? AND audited = 1", (venue_id,)).fetchone()["c"]
        conn_w.commit()
        conn_w.close()

        auto_hc = False
        if audited_total % 4 == 0:
            auto_hc = True
            def _bg():
                if hillclimb_lock.acquire(blocking=False):
                    try:
                        engine.run_hillclimb(venue_id=venue_id, trigger="auto-4-audits")
                    finally:
                        hillclimb_lock.release()
            threading.Thread(target=_bg, daemon=True).start()

        event = "de_primeira" if (fp == 0 and fn == 0) else ("aprendeu_lata" if fp >= fn else "achou_escondida")
        return {
            "final_count": final_box_count,
            "total_units": total_units,
            "total_brl": total_brl,
            "hes_frame": hes_frame,
            "fp": fp,
            "fn": fn,
            "learned_pos": learned_pos,
            "learned_neg": learned_neg,
            "auto_hillclimb": auto_hc,
            "pingo_event": event,
            "venue_stats": venue_stats(venue_id),
        }

    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(infer_pool, _learn_and_save)


@app.post("/api/hillclimb")
def trigger_hillclimb(authorization: str | None = Header(default=None), cb_token: str | None = Cookie(default=None)) -> dict[str, Any]:
    venue_id = require_venue(authorization, cb_token)
    assert engine is not None
    with hillclimb_lock:
        return engine.run_hillclimb(venue_id=venue_id, trigger="manual")


@app.get("/api/brain")
def get_brain(authorization: str | None = Header(default=None), cb_token: str | None = Cookie(default=None)) -> dict[str, Any]:
    venue_id = require_venue(authorization, cb_token)
    conn = db.get_conn()
    policy = db.get_active_policy()
    runs = conn.execute("SELECT * FROM hillclimb_runs ORDER BY id DESC LIMIT 12").fetchall()
    recent_audits = conn.execute(
        "SELECT id, mode, final_count, total_units, total_brl, fp_count, fn_count, hes_frame, proto_hits, policy_version, latency_ms, created_at "
        "FROM scans WHERE venue = ? AND audited = 1 ORDER BY created_at DESC LIMIT 10",
        (venue_id,),
    ).fetchall()
    conn.close()
    return {
        "policy": policy,
        "venue_stats": venue_stats(venue_id),
        "hillclimb_runs": [dict(r) for r in runs],
        "recent_audits": [dict(r) for r in recent_audits],
    }


@app.get("/api/export-dataset")
def export_dataset(authorization: str | None = Header(default=None), cb_token: str | None = Cookie(default=None)) -> dict[str, Any]:
    venue_id = require_venue(authorization, cb_token)
    conn = db.get_conn()
    rows = conn.execute("SELECT * FROM scans WHERE venue = ? AND audited = 1 ORDER BY created_at DESC", (venue_id,)).fetchall()
    conn.close()
    items = []
    for r in rows:
        boxes = json.loads(r["pred_boxes_json"] or "[]")
        pts = json.loads(r["gt_points_json"] or "[]")
        items.append({
            "scan_id": r["id"],
            "venue": r["venue"],
            "width": r["width"],
            "height": r["height"],
            "total_units": r["total_units"],
            "total_brl": r["total_brl"],
            "hes_frame": r["hes_frame"],
            "boxes": boxes,
            "added_points": pts,
        })
    return {"count": len(items), "dataset": items}


@app.get("/api/sessions/{session_id}/csv", response_class=PlainTextResponse)
def export_session_csv(session_id: str, authorization: str | None = Header(default=None), cb_token: str | None = Cookie(default=None)):
    venue_id = require_venue(authorization, cb_token)
    data = compute_session_rollup(session_id, venue_id)
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["sku_id", "produto", "caixas_ou_itens", "multiplicador", "unidades_totais", "custo_unit_brl", "subtotal_brl"])
    for row in data["sku_breakdown"]:
        w.writerow([row["sku_id"], row["name"], row["count"], row["multiplier"], row["units"], f"{row['unit_cost_brl']:.2f}", f"{row['subtotal_brl']:.2f}"])
    w.writerow(["TOTAL", "", data["total_boxes"], "", data["total_units"], "", f"{data['total_brl']:.2f}"])
    return PlainTextResponse(buf.getvalue(), media_type="text/csv", headers={"Content-Disposition": f'attachment; filename="conta-breja-{session_id}.csv"'})


class ClientLogPayload(BaseModel):
    event_type: str = "client_error"
    status: str = "error"
    error_msg: str | None = None
    meta: Any = None
    scan_id: str | None = None


@app.post("/api/client-log")
def post_client_log(
    request: Request,
    payload: ClientLogPayload,
    authorization: str | None = Header(default=None),
    cb_token: str | None = Cookie(default=None),
) -> dict[str, Any]:
    check_client_log_rate_limit(request)
    venue_id = _optional_venue(authorization, cb_token)
    meta_json: str | None = None
    if payload.meta is not None:
        try:
            raw_meta = payload.meta if isinstance(payload.meta, str) else json.dumps(payload.meta, ensure_ascii=False)
            meta_json = raw_meta[:2048]
        except Exception:
            meta_json = None
    err = str(payload.error_msg)[:500] if payload.error_msg is not None else None
    trace_id = db.log_trace(
        scan_id=(payload.scan_id[:32] if payload.scan_id else None),
        venue_id=venue_id,
        client_ip=_client_ip(request),
        user_agent=_client_ua(request),
        event_type=(payload.event_type or "client_error")[:48],
        status=(payload.status or "error")[:24],
        error_msg=err,
        meta_json=meta_json,
    )
    return {"ok": True, "trace_id": trace_id}


@app.get("/api/traces")
def get_traces_route(
    limit: int = 50,
    authorization: str | None = Header(default=None),
    cb_token: str | None = Cookie(default=None),
) -> dict[str, Any]:
    venue_id = require_venue(authorization, cb_token)
    lim = max(1, min(200, int(limit)))
    return {"ok": True, "venue_id": venue_id, "traces": db.list_traces(limit=lim, venue_id=venue_id)}


TRACES_HTML = """<!DOCTYPE html>
<html lang="pt-BR">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<meta name="theme-color" content="#0B1220" />
<title>conta-breja · Traces</title>
<style>
  :root {
    --bg: #0B1220; --surface: #131E33; --surface-2: #1C2A45;
    --border: #2B3E61; --text: #F8FAFC; --muted: #94A3B8;
    --ice: #38BDF8; --amber: #F59E0B; --mint: #22C55E; --coral: #FB7185;
    --mono: "JetBrains Mono", ui-monospace, SFMono-Regular, Menlo, monospace;
    --sans: "Plus Jakarta Sans", -apple-system, BlinkMacSystemFont, sans-serif;
  }
  * { box-sizing: border-box; }
  body { margin: 0; background: var(--bg); color: var(--text); font-family: var(--sans); padding: 14px; }
  .wrap { max-width: 1080px; margin: 0 auto; }
  .hdr {
    display: flex; align-items: center; justify-content: space-between; gap: 10px;
    flex-wrap: wrap; padding-bottom: 12px; border-bottom: 1px solid var(--border); margin-bottom: 14px;
  }
  .hdr h1 { margin: 0; font-size: 18px; letter-spacing: -0.02em; }
  .hdr .sub { font-size: 12px; color: var(--muted); }
  .actions { display: flex; gap: 8px; align-items: center; }
  button, a.btn {
    background: var(--surface-2); color: var(--text); border: 1px solid var(--border);
    border-radius: 10px; padding: 7px 12px; font-size: 12px; font-weight: 700; cursor: pointer;
    text-decoration: none; display: inline-flex; align-items: center; gap: 6px;
  }
  button.primary { background: var(--mint); color: #052E16; border-color: var(--mint); }
  button.active { border-color: var(--amber); color: var(--amber); }
  .pin-box {
    max-width: 320px; margin: 48px auto; background: var(--surface); border: 1px solid var(--border);
    border-radius: 18px; padding: 20px; text-align: center;
  }
  .dots { display: flex; justify-content: center; gap: 10px; margin: 14px 0; }
  .dot { width: 14px; height: 14px; border-radius: 50%; border: 2px solid var(--border); }
  .dot.on { background: var(--amber); border-color: #FDE68A; }
  .dot.err { background: var(--coral); border-color: var(--coral); }
  .pad { display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; }
  .pad button { justify-content: center; padding: 14px 0; font-size: 18px; }
  .grid { display: flex; flex-direction: column; gap: 12px; }
  .card {
    background: var(--surface); border: 1px solid var(--border); border-radius: 14px;
    padding: 12px; display: flex; flex-direction: column; gap: 10px;
  }
  .card.err { border-color: rgba(251,113,133,0.65); }
  .top { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; font-size: 12px; }
  .badge {
    padding: 2px 8px; border-radius: 999px; font-weight: 800; font-size: 11px;
    text-transform: uppercase; letter-spacing: 0.04em; background: var(--surface-2); color: var(--ice);
  }
  .badge.ok { background: rgba(34,197,94,0.16); color: #86EFAC; }
  .badge.error { background: rgba(251,113,133,0.18); color: #FECDD3; }
  .badge.ev { background: rgba(56,189,248,0.14); color: #7DD3FC; }
  .mono { font-family: var(--mono); font-variant-numeric: tabular-nums; }
  .meta-line { font-size: 11px; color: var(--muted); word-break: break-all; }
  .body { display: grid; grid-template-columns: 200px 1fr; gap: 12px; }
  @media (max-width: 640px) { .body { grid-template-columns: 1fr; } }
  .img-col { display: flex; flex-direction: column; gap: 6px; }
  .img-box {
    width: 100%; aspect-ratio: 4/3; background: #070B14; border-radius: 10px;
    overflow: hidden; border: 1px solid var(--border); display: flex; align-items: center; justify-content: center;
  }
  .img-box img { width: 100%; height: 100%; object-fit: cover; display: block; }
  .toggle-row { display: flex; gap: 6px; }
  .toggle-row button { flex: 1; justify-content: center; padding: 5px 8px; font-size: 11px; }
  .stats { display: flex; flex-wrap: wrap; gap: 8px; }
  .stat {
    background: var(--bg); border: 1px solid var(--border); border-radius: 9px;
    padding: 6px 9px; font-size: 11px;
  }
  .stat b { display: block; font-size: 13px; color: var(--text); font-family: var(--mono); }
  .stat span { color: var(--muted); }
  .bar { height: 8px; border-radius: 99px; background: var(--bg); overflow: hidden; display: flex; border: 1px solid var(--border); }
  .seg-dec { background: #38BDF8; } .seg-det { background: #F59E0B; }
  .seg-emb { background: #A78BFA; } .seg-cls { background: #22C55E; }
  .pills { display: flex; flex-wrap: wrap; gap: 6px; }
  .pill {
    padding: 3px 8px; border-radius: 999px; font-size: 11px; font-weight: 800;
    color: #0B1220; background: #22C55E;
  }
  .err-banner {
    background: rgba(251,113,133,0.12); border: 1px solid rgba(251,113,133,0.5);
    color: #FECDD3; border-radius: 9px; padding: 8px 10px; font-size: 12px;
    font-family: var(--mono); white-space: pre-wrap; word-break: break-word;
  }
  .empty { text-align: center; color: var(--muted); padding: 40px 16px; font-size: 13px; }
</style>
</head>
<body>
<div class="wrap">
  <div class="hdr">
    <div>
      <h1>conta-breja · Traces</h1>
      <div class="sub" id="hdrSub">Observabilidade de scans, latência por estágio e erros de câmera/JS</div>
    </div>
    <div class="actions">
      <a class="btn" href="/">← App</a>
      <button id="autoBtn" onclick="toggleAuto()">Auto: OFF</button>
      <button class="primary" onclick="loadTraces()">↻ Atualizar</button>
    </div>
  </div>

  <div id="pinView" style="display:none;">
    <div class="pin-box">
      <div style="font-weight:800;font-size:15px;">PIN do Bar</div>
      <div style="font-size:12px;color:var(--muted);margin-top:4px;" id="pinMsg">Digite o PIN (ex: 1234 — defina via PINGO_PIN) para ver os traces</div>
      <div class="dots" id="dots">
        <div class="dot"></div><div class="dot"></div><div class="dot"></div><div class="dot"></div>
      </div>
      <div class="pad" id="pad">
        <button data-k="1">1</button><button data-k="2">2</button><button data-k="3">3</button>
        <button data-k="4">4</button><button data-k="5">5</button><button data-k="6">6</button>
        <button data-k="7">7</button><button data-k="8">8</button><button data-k="9">9</button>
        <button data-k="C" style="color:var(--coral)">C</button>
        <button data-k="0">0</button>
        <button data-k="OK" style="color:var(--mint)">OK</button>
      </div>
    </div>
  </div>

  <div id="listView" class="grid"></div>
</div>

<script>
let pinBuf = "";
let autoTimer = null;
const imgMode = {};

function esc(s) {
  return String(s ?? "").replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
}
function inkFor(hex) {
  if (!hex || hex.length < 7) return "#0B1220";
  const r = parseInt(hex.slice(1,3),16), g = parseInt(hex.slice(3,5),16), b = parseInt(hex.slice(5,7),16);
  return (r*0.299 + g*0.587 + b*0.114) > 145 ? "#0B1220" : "#FFFFFF";
}
function fmtTime(ts) {
  try { return new Date(ts * 1000).toLocaleString("pt-BR", { hour12: false }); }
  catch { return String(ts); }
}
function fmtBRL(v) {
  return "R$ " + (Number(v) || 0).toLocaleString("pt-BR", { minimumFractionDigits: 2, maximumFractionDigits: 2 });
}
function authHeaders() {
  const tok = localStorage.getItem("cb_auth_token") || "";
  return tok ? { "Authorization": "Bearer " + tok } : {};
}
function renderDots(err = false) {
  document.querySelectorAll("#dots .dot").forEach((d, i) => {
    d.className = "dot" + (err ? " err" : (i < pinBuf.length ? " on" : ""));
  });
}
document.getElementById("pad").addEventListener("click", async (e) => {
  const b = e.target.closest("button");
  if (!b) return;
  const k = b.dataset.k;
  if (k === "C") { pinBuf = ""; renderDots(); return; }
  if (k === "OK") { if (pinBuf.length === 4) submitPin(); return; }
  if (pinBuf.length < 4) {
    pinBuf += k;
    renderDots();
    if (pinBuf.length === 4) submitPin();
  }
});
async function submitPin() {
  try {
    const res = await fetch("/api/auth", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      credentials: "same-origin",
      body: JSON.stringify({ pin: pinBuf }),
    });
    if (!res.ok) {
      renderDots(true);
      document.getElementById("pinMsg").textContent = "PIN incorreto";
      setTimeout(() => { pinBuf = ""; renderDots(); }, 400);
      return;
    }
    const d = await res.json();
    if (d.token) localStorage.setItem("cb_auth_token", d.token);
    pinBuf = "";
    renderDots();
    loadTraces();
  } catch {
    document.getElementById("pinMsg").textContent = "Erro de conexão";
  }
}

function toggleAuto() {
  const btn = document.getElementById("autoBtn");
  if (autoTimer) {
    clearInterval(autoTimer);
    autoTimer = null;
    btn.textContent = "Auto: OFF";
    btn.classList.remove("active");
  } else {
    autoTimer = setInterval(loadTraces, 5000);
    btn.textContent = "Auto: 5s";
    btn.classList.add("active");
  }
}

function setImgMode(traceId, mode, origUrl, annotUrl) {
  imgMode[traceId] = mode;
  const img = document.getElementById("img-" + traceId);
  if (img) img.src = mode === "orig" ? origUrl : annotUrl;
  const bOrig = document.getElementById("bo-" + traceId);
  const bAnn = document.getElementById("ba-" + traceId);
  if (bOrig) bOrig.classList.toggle("active", mode === "orig");
  if (bAnn) bAnn.classList.toggle("active", mode === "annot");
}

function renderTraces(traces) {
  const el = document.getElementById("listView");
  if (!traces.length) {
    el.innerHTML = '<div class="empty">Nenhum trace registrado ainda.</div>';
    return;
  }
  el.innerHTML = traces.map(t => {
    const isErr = t.status === "error";
    const meta = t.meta || {};
    const dec = Number(t.decode_ms || 0);
    const det = Number(t.detect_ms || 0);
    const emb = Number(t.embed_ms || 0);
    const cls = Number(t.classify_ms || 0);
    const tot = Math.max(Number(t.total_ms || 0), dec + det + emb + cls, 1);
    const origUrl = t.scan_id ? `/api/upload/${encodeURIComponent(t.scan_id)}` : "";
    const annotUrl = t.annot_url || origUrl;
    const mode = imgMode[t.trace_id] || (t.annot_url ? "annot" : "orig");
    const activeUrl = mode === "orig" ? origUrl : annotUrl;
    const skus = Array.isArray(meta.sku_breakdown) ? meta.sku_breakdown : [];
    const pillsHtml = skus.length
      ? skus.map(s => `<span class="pill" style="background:${esc(s.color || '#22C55E')};color:${inkFor(s.color)}">${esc(s.short_name || s.sku_id)} ${esc(s.units ?? s.count ?? 0)}</span>`).join("")
      : "";
    const uaShort = (t.user_agent || "").slice(0, 90);
    const imgBlock = t.scan_id
      ? `<div class="img-col">
          <div class="img-box"><img id="img-${esc(t.trace_id)}" src="${esc(activeUrl)}" loading="lazy" alt="trace" onerror="this.style.display='none'" /></div>
          <div class="toggle-row">
            <button id="bo-${esc(t.trace_id)}" class="${mode==='orig'?'active':''}" onclick="setImgMode('${esc(t.trace_id)}','orig','${esc(origUrl)}','${esc(annotUrl)}')">Original</button>
            <button id="ba-${esc(t.trace_id)}" class="${mode==='annot'?'active':''}" onclick="setImgMode('${esc(t.trace_id)}','annot','${esc(origUrl)}','${esc(annotUrl)}')">Caixas</button>
          </div>
        </div>`
      : "";
    const timingBar = (t.event_type === "scan")
      ? `<div class="bar" title="decode ${dec}ms · detect ${det}ms · embed ${emb}ms · classify ${cls}ms · total ${tot}ms">
          <div class="seg-dec" style="width:${(dec/tot*100).toFixed(1)}%"></div>
          <div class="seg-det" style="width:${(det/tot*100).toFixed(1)}%"></div>
          <div class="seg-emb" style="width:${(emb/tot*100).toFixed(1)}%"></div>
          <div class="seg-cls" style="width:${(cls/tot*100).toFixed(1)}%"></div>
        </div>
        <div class="meta-line mono">decode ${dec}ms · detect ${det}ms · embed ${emb}ms · classify ${cls}ms · <b>total ${Number(t.total_ms || 0)}ms</b></div>`
      : "";
    const statsBlock = (t.event_type === "scan")
      ? `<div class="stats">
          <div class="stat"><b>${esc(t.sharpness ?? '-')}</b><span>Nitidez (Lap)</span></div>
          <div class="stat"><b>${esc(t.img_w ?? '-')}×${esc(t.img_h ?? '-')}</b><span>Resolução</span></div>
          <div class="stat"><b>${esc(t.proto_hits ?? 0)} / ${esc(t.final_count ?? 0)}</b><span>proto / boxes</span></div>
          <div class="stat"><b>${esc(t.total_units ?? 0)} un</b><span>${esc(fmtBRL(t.total_brl))}</span></div>
          <div class="stat"><b>${esc(meta.mode || '-')}</b><span>${meta.tiled ? 'tiled' : 'single'}</span></div>
          ${t.vlm_model ? `<div class="stat"><b>${esc(t.vlm_model)}</b><span>VLM</span></div>` : ''}
        </div>`
      : (t.meta_json ? `<div class="meta-line mono">${esc(t.meta_json)}</div>` : "");

    return `<div class="card ${isErr ? 'err' : ''}">
      <div class="top">
        <span class="badge ${isErr ? 'error' : 'ok'}">${esc(t.status)}</span>
        <span class="badge ev">${esc(t.event_type)}</span>
        <span class="mono" style="color:var(--text);font-weight:700;">${esc(fmtTime(t.created_at))}</span>
        ${t.scan_id ? `<span class="mono" style="color:var(--muted)">#${esc(t.scan_id)}</span>` : ""}
        <span class="meta-line">${esc(t.client_ip || '-')}${uaShort ? ' · ' + esc(uaShort) : ''}</span>
      </div>
      ${t.error_msg ? `<div class="err-banner">${esc(t.error_msg)}</div>` : ""}
      ${t.scan_id ? `<div class="body">${imgBlock}<div style="display:flex;flex-direction:column;gap:8px;min-width:0;">${timingBar}${statsBlock}${pillsHtml ? `<div class="pills">${pillsHtml}</div>` : ""}</div></div>` : statsBlock}
    </div>`;
  }).join("");
}

async function loadTraces() {
  try {
    const res = await fetch("/api/traces?limit=50", { headers: authHeaders(), credentials: "same-origin" });
    if (res.status === 401) {
      document.getElementById("pinView").style.display = "block";
      document.getElementById("listView").innerHTML = "";
      document.getElementById("hdrSub").textContent = "Autenticação necessária";
      return;
    }
    if (!res.ok) throw new Error("HTTP " + res.status);
    const data = await res.json();
    document.getElementById("pinView").style.display = "none";
    document.getElementById("hdrSub").textContent = `${data.venue_id} · ${data.traces.length} trace(s) recentes`;
    renderTraces(data.traces || []);
  } catch (err) {
    document.getElementById("listView").innerHTML = `<div class="err-banner">Erro ao carregar traces: ${esc(err.message)}</div>`;
  }
}
loadTraces();
</script>
</body>
</html>
"""


@app.get("/traces", response_class=HTMLResponse)
def traces_page() -> HTMLResponse:
    return HTMLResponse(TRACES_HTML)
