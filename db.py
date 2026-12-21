import json
import os
import secrets
import sqlite3
import time
from pathlib import Path
from typing import Any
import numpy as np

from catalog import DEFAULT_SKUS

APP_DIR = Path(__file__).resolve().parent
DB_PATH = APP_DIR / "conta_breja.db"
UPLOADS_DIR = APP_DIR / "uploads"
UPLOADS_DIR.mkdir(parents=True, exist_ok=True)

DEFAULT_POLICY: dict[str, Any] = {
    "version": 3,
    "name": "v3-frontier-yolo26s-siglino-arcface",
    "yolo_imgsz": 960,
    "bottle_conf": 0.25,
    "can_conf": 0.25,
    "pack_conf": 0.52,
    "fardo_conf": 0.62,
    "fardo_override_conf": 0.72,
    "iou_thr": 0.50,
    "ios_thr": 0.62,
    "min_center_dist": 16.0,
    "sam_conf": 0.45,
    "cluster_cos_thr": 0.80,
    "proto_sku_thr": 0.72,
    "proto_reject_thr": 0.78,
    "arcface_prob_thr": 0.45,
    "arcface_proto_thr": 0.62,
    "arcface_reject_thr": 0.55,
    "vlm_model": "mlx-community/gemma-4-e4b-it-4bit",
    "vlm_system_prompt": (
        "You are a razor-sharp Brazilian bar beverage inventory expert. "
        "Classify each numbered tile strictly using the closed-world SKU catalog or '__reject__'."
    ),
}


def get_conn() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH, timeout=10.0, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA busy_timeout=5000;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    return conn


def _ensure_column(cur: sqlite3.Cursor, table: str, column: str, col_def: str) -> None:
    cols = {r["name"] for r in cur.execute(f"PRAGMA table_info({table})").fetchall()}
    if column not in cols:
        cur.execute(f"ALTER TABLE {table} ADD COLUMN {column} {col_def}")


def init_db() -> None:
    conn = get_conn()
    cur = conn.cursor()
    cur.executescript("""
    CREATE TABLE IF NOT EXISTS venues (
        venue_id TEXT PRIMARY KEY,
        name TEXT NOT NULL,
        pin TEXT NOT NULL,
        created_at REAL NOT NULL
    );

    CREATE TABLE IF NOT EXISTS auth_tokens (
        token TEXT PRIMARY KEY,
        venue_id TEXT NOT NULL,
        created_at REAL NOT NULL,
        expires_at REAL NOT NULL
    );

    CREATE TABLE IF NOT EXISTS catalog_skus (
        venue_id TEXT NOT NULL,
        sku_id TEXT NOT NULL,
        name TEXT NOT NULL,
        short_name TEXT NOT NULL,
        category TEXT NOT NULL,
        color TEXT NOT NULL,
        unit_cost_brl REAL NOT NULL,
        default_multiplier INTEGER NOT NULL DEFAULT 1,
        visual_hint TEXT NOT NULL DEFAULT '',
        updated_at REAL NOT NULL,
        PRIMARY KEY (venue_id, sku_id)
    );

    CREATE TABLE IF NOT EXISTS sessions (
        session_id TEXT PRIMARY KEY,
        venue_id TEXT NOT NULL,
        title TEXT NOT NULL,
        status TEXT NOT NULL DEFAULT 'open',
        created_at REAL NOT NULL,
        closed_at REAL
    );

    CREATE TABLE IF NOT EXISTS policies (
        version INTEGER PRIMARY KEY,
        created_at REAL NOT NULL,
        hes_score REAL NOT NULL,
        holdout_hes REAL,
        notes TEXT NOT NULL,
        config_json TEXT NOT NULL,
        is_active INTEGER NOT NULL DEFAULT 0
    );

    CREATE TABLE IF NOT EXISTS scans (
        id TEXT PRIMARY KEY,
        created_at REAL NOT NULL,
        venue TEXT NOT NULL,
        session_id TEXT,
        mode TEXT NOT NULL,
        status TEXT NOT NULL DEFAULT 'fast_done',
        image_path TEXT NOT NULL,
        width INTEGER NOT NULL,
        height INTEGER NOT NULL,
        policy_version INTEGER NOT NULL,
        latency_ms INTEGER NOT NULL,
        pred_boxes_json TEXT NOT NULL,
        cand_boxes_json TEXT NOT NULL,
        cand_embs_blob BLOB,
        hybrid_embs_blob BLOB,
        clusters_json TEXT,
        sku_breakdown_json TEXT,
        total_units INTEGER DEFAULT 0,
        total_brl REAL DEFAULT 0.0,
        vlm_cost_usd REAL DEFAULT 0.0,
        proto_hits INTEGER DEFAULT 0,
        audited INTEGER NOT NULL DEFAULT 0,
        final_count INTEGER,
        fp_count INTEGER DEFAULT 0,
        fn_count INTEGER DEFAULT 0,
        hes_frame REAL,
        dwell_ms INTEGER DEFAULT 0,
        gt_boxes_json TEXT,
        gt_points_json TEXT
    );

    CREATE TABLE IF NOT EXISTS prototypes (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        created_at REAL NOT NULL,
        venue TEXT NOT NULL,
        label TEXT NOT NULL,
        source TEXT NOT NULL,
        emb_blob BLOB NOT NULL
    );

    CREATE TABLE IF NOT EXISTS sku_prototypes (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        created_at REAL NOT NULL,
        venue_id TEXT NOT NULL,
        sku_id TEXT NOT NULL,
        source TEXT NOT NULL,
        emb_blob BLOB NOT NULL
    );

    CREATE TABLE IF NOT EXISTS hillclimb_runs (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        created_at REAL NOT NULL,
        trigger TEXT NOT NULL,
        prev_version INTEGER NOT NULL,
        new_version INTEGER,
        prev_hes REAL NOT NULL,
        best_hes REAL NOT NULL,
        holdout_hes REAL,
        promoted INTEGER NOT NULL,
        trials INTEGER NOT NULL,
        summary TEXT NOT NULL
    );

    CREATE TABLE IF NOT EXISTS scan_traces (
        trace_id TEXT PRIMARY KEY,
        created_at REAL NOT NULL,
        scan_id TEXT,
        venue_id TEXT,
        client_ip TEXT,
        user_agent TEXT,
        event_type TEXT NOT NULL,
        status TEXT NOT NULL,
        error_msg TEXT,
        img_w INTEGER,
        img_h INTEGER,
        sharpness REAL,
        decode_ms INTEGER,
        detect_ms INTEGER,
        embed_ms INTEGER,
        classify_ms INTEGER,
        total_ms INTEGER,
        raw_count INTEGER,
        final_count INTEGER,
        total_units INTEGER,
        total_brl REAL,
        proto_hits INTEGER,
        vlm_model TEXT,
        annot_url TEXT,
        meta_json TEXT
    );
    CREATE INDEX IF NOT EXISTS idx_scan_traces_created ON scan_traces(created_at DESC);
    """)

    # Safe schema migrations if DB already existed from prototype
    _ensure_column(cur, "policies", "holdout_hes", "REAL")
    _ensure_column(cur, "scans", "session_id", "TEXT")
    _ensure_column(cur, "scans", "status", "TEXT NOT NULL DEFAULT 'fast_done'")
    _ensure_column(cur, "scans", "hybrid_embs_blob", "BLOB")
    _ensure_column(cur, "scans", "clusters_json", "TEXT")
    _ensure_column(cur, "scans", "sku_breakdown_json", "TEXT")
    _ensure_column(cur, "scans", "total_units", "INTEGER DEFAULT 0")
    _ensure_column(cur, "scans", "total_brl", "REAL DEFAULT 0.0")
    _ensure_column(cur, "scans", "vlm_cost_usd", "REAL DEFAULT 0.0")
    _ensure_column(cur, "scans", "proto_hits", "INTEGER DEFAULT 0")
    _ensure_column(cur, "hillclimb_runs", "holdout_hes", "REAL")

    # Seed first bar with PINGO_PIN env var (default: 1234)
    default_pin = os.getenv("PINGO_PIN", "1234").strip() or "1234"
    now = time.time()
    cur.execute(
        "INSERT OR IGNORE INTO venues (venue_id, name, pin, created_at) VALUES (?, ?, ?, ?)",
        ("bar-principal", "Bar Principal", default_pin, now),
    )

    # Seed default 13-SKU + Outra Breja catalog for bar-principal
    for sku in DEFAULT_SKUS:
        cur.execute(
            """
            INSERT OR IGNORE INTO catalog_skus (
                venue_id, sku_id, name, short_name, category, color,
                unit_cost_brl, default_multiplier, visual_hint, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "bar-principal",
                sku["sku_id"],
                sku["name"],
                sku["short_name"],
                sku["category"],
                sku["color"],
                sku["unit_cost_brl"],
                sku["default_multiplier"],
                sku["visual_hint"],
                now,
            ),
        )

    # Seed initial policy if empty
    if cur.execute("SELECT COUNT(*) AS c FROM policies").fetchone()["c"] == 0:
        cur.execute(
            "INSERT INTO policies (version, created_at, hes_score, holdout_hes, notes, config_json, is_active) VALUES (?, ?, ?, ?, ?, ?, 1)",
            (1, now, 0.460, None, "Initial hybrid RF-DETR + DINOv2/CLIP Cluster-First + 13-SKU Contact-Sheet", json.dumps(DEFAULT_POLICY)),
        )
    conn.commit()
    conn.close()


def verify_pin(pin: str) -> dict[str, Any] | None:
    conn = get_conn()
    row = conn.execute("SELECT venue_id, name FROM venues WHERE pin = ? LIMIT 1", (pin.strip(),)).fetchone()
    conn.close()
    return dict(row) if row else None


def create_auth_token(venue_id: str, ttl_seconds: int = 86400 * 7) -> str:
    tok = secrets.token_urlsafe(24)
    now = time.time()
    conn = get_conn()
    conn.execute(
        "INSERT INTO auth_tokens (token, venue_id, created_at, expires_at) VALUES (?, ?, ?, ?)",
        (tok, venue_id, now, now + ttl_seconds),
    )
    conn.commit()
    conn.close()
    return tok


def lookup_auth_token(token: str | None) -> str | None:
    if not token:
        return None
    conn = get_conn()
    row = conn.execute(
        "SELECT venue_id, expires_at FROM auth_tokens WHERE token = ? LIMIT 1",
        (token,),
    ).fetchone()
    conn.close()
    if not row or float(row["expires_at"]) < time.time():
        return None
    return str(row["venue_id"])


def get_catalog(venue_id: str) -> list[dict[str, Any]]:
    conn = get_conn()
    rows = conn.execute(
        "SELECT sku_id, name, short_name, category, color, unit_cost_brl, default_multiplier, visual_hint "
        "FROM catalog_skus WHERE venue_id = ? ORDER BY rowid ASC",
        (venue_id,),
    ).fetchall()
    conn.close()
    if not rows:
        return list(DEFAULT_SKUS)
    return [dict(r) for r in rows]


def update_catalog_sku(venue_id: str, sku_id: str, unit_cost_brl: float | None = None, default_multiplier: int | None = None) -> dict[str, Any] | None:
    conn = get_conn()
    row = conn.execute("SELECT * FROM catalog_skus WHERE venue_id = ? AND sku_id = ?", (venue_id, sku_id)).fetchone()
    if not row:
        conn.close()
        return None
    new_cost = float(unit_cost_brl) if unit_cost_brl is not None else float(row["unit_cost_brl"])
    new_mult = int(default_multiplier) if default_multiplier is not None else int(row["default_multiplier"])
    conn.execute(
        "UPDATE catalog_skus SET unit_cost_brl = ?, default_multiplier = ?, updated_at = ? WHERE venue_id = ? AND sku_id = ?",
        (max(0.0, round(new_cost, 2)), max(1, new_mult), time.time(), venue_id, sku_id),
    )
    updated = conn.execute(
        "SELECT sku_id, name, short_name, category, color, unit_cost_brl, default_multiplier, visual_hint "
        "FROM catalog_skus WHERE venue_id = ? AND sku_id = ?",
        (venue_id, sku_id),
    ).fetchone()
    conn.commit()
    conn.close()
    return dict(updated)


def get_active_policy() -> dict[str, Any]:
    conn = get_conn()
    row = conn.execute("SELECT version, hes_score, holdout_hes, config_json FROM policies WHERE is_active = 1 ORDER BY version DESC LIMIT 1").fetchone()
    conn.close()
    if not row:
        return dict(DEFAULT_POLICY)
    cfg = json.loads(row["config_json"])
    cfg["version"] = row["version"]
    cfg["hes_score"] = row["hes_score"]
    cfg["holdout_hes"] = row["holdout_hes"]
    # Merge any new default keys cleanly for older stored policies
    for k, v in DEFAULT_POLICY.items():
        cfg.setdefault(k, v)
    return cfg


def save_policy(cfg: dict[str, Any], hes_score: float, notes: str, holdout_hes: float | None = None, activate: bool = True) -> int:
    conn = get_conn()
    max_v = conn.execute("SELECT COALESCE(MAX(version), 0) AS v FROM policies").fetchone()["v"]
    new_v = int(max_v) + 1
    cfg = dict(cfg)
    cfg["version"] = new_v
    if activate:
        conn.execute("UPDATE policies SET is_active = 0")
    conn.execute(
        "INSERT INTO policies (version, created_at, hes_score, holdout_hes, notes, config_json, is_active) VALUES (?, ?, ?, ?, ?, ?, ?)",
        (new_v, time.time(), float(hes_score), holdout_hes, notes, json.dumps(cfg), 1 if activate else 0),
    )
    conn.commit()
    conn.close()
    return new_v


def encode_embs(arr: np.ndarray) -> bytes:
    return np.asarray(arr, dtype=np.float16).tobytes()


def decode_embs(blob: bytes | None, dim: int = 256) -> np.ndarray:
    if not blob:
        return np.zeros((0, dim), dtype=np.float32)
    return np.frombuffer(blob, dtype=np.float16).astype(np.float32).reshape(-1, dim)


def add_sku_prototypes(venue_id: str, sku_id: str, source: str, embs: np.ndarray, max_per_venue: int = 350) -> int:
    if embs is None or len(embs) == 0:
        return 0
    conn = get_conn()
    now = time.time()
    for row in embs:
        conn.execute(
            "INSERT INTO sku_prototypes (created_at, venue_id, sku_id, source, emb_blob) VALUES (?, ?, ?, ?, ?)",
            (now, venue_id, sku_id, source, np.asarray(row, dtype=np.float16).tobytes()),
        )
    conn.execute(
        """
        DELETE FROM sku_prototypes WHERE id IN (
            SELECT id FROM sku_prototypes WHERE venue_id = ?
            ORDER BY id DESC LIMIT -1 OFFSET ?
        )
        """,
        (venue_id, max_per_venue),
    )
    conn.commit()
    conn.close()
    return len(embs)


def get_sku_prototypes_with_scope(venue_id: str, dim: int = 256) -> tuple[list[str], np.ndarray, np.ndarray]:
    conn = get_conn()
    rows = conn.execute(
        "SELECT venue_id, sku_id, emb_blob FROM sku_prototypes WHERE venue_id = ? OR venue_id = 'global'",
        (venue_id,),
    ).fetchall()
    conn.close()
    if not rows:
        return [], np.zeros((0, dim), dtype=np.float32), np.zeros((0,), dtype=np.bool_)
    labels: list[str] = []
    vecs: list[np.ndarray] = []
    is_local: list[bool] = []
    for r in rows:
        v = np.frombuffer(r["emb_blob"], dtype=np.float16).astype(np.float32)
        if v.shape[0] == dim:
            labels.append(str(r["sku_id"]))
            vecs.append(v)
            is_local.append(str(r["venue_id"]) == venue_id)
    if not vecs:
        return [], np.zeros((0, dim), dtype=np.float32), np.zeros((0,), dtype=np.bool_)
    return labels, np.stack(vecs), np.asarray(is_local, dtype=np.bool_)


def get_sku_prototypes(venue_id: str, dim: int = 256) -> tuple[list[str], np.ndarray]:
    labels, vecs, _ = get_sku_prototypes_with_scope(venue_id, dim=dim)
    return labels, vecs


def count_sku_prototypes(venue_id: str) -> dict[str, int]:
    conn = get_conn()
    rows = conn.execute(
        "SELECT sku_id, COUNT(*) AS c FROM sku_prototypes WHERE venue_id = ? OR venue_id = 'global' GROUP BY sku_id",
        (venue_id,),
    ).fetchall()
    conn.close()
    return {str(r["sku_id"]): int(r["c"]) for r in rows}


def create_session(session_id: str, venue_id: str, title: str) -> dict[str, Any]:
    now = time.time()
    conn = get_conn()
    conn.execute(
        "INSERT INTO sessions (session_id, venue_id, title, status, created_at) VALUES (?, ?, ?, 'open', ?)",
        (session_id, venue_id, title, now),
    )
    conn.commit()
    conn.close()
    return {"session_id": session_id, "venue_id": venue_id, "title": title, "status": "open", "created_at": now}


def log_trace(**kwargs: Any) -> str:
    """Best-effort trace writer. Never raises so tracing cannot break live scans."""
    trace_id = str(kwargs.get("trace_id") or secrets.token_hex(8))
    try:
        created_at = float(kwargs.get("created_at") or time.time())
        meta_json = kwargs.get("meta_json")
        if meta_json is None and "meta" in kwargs and kwargs["meta"] is not None:
            meta_json = json.dumps(kwargs["meta"], ensure_ascii=False)
        elif isinstance(meta_json, (dict, list)):
            meta_json = json.dumps(meta_json, ensure_ascii=False)
        error_msg = kwargs.get("error_msg")
        if error_msg is not None:
            error_msg = str(error_msg)[:500]
        user_agent = kwargs.get("user_agent")
        if user_agent is not None:
            user_agent = str(user_agent)[:240]

        conn = get_conn()
        conn.execute(
            """
            INSERT OR REPLACE INTO scan_traces (
                trace_id, created_at, scan_id, venue_id, client_ip, user_agent,
                event_type, status, error_msg, img_w, img_h, sharpness,
                decode_ms, detect_ms, embed_ms, classify_ms, total_ms,
                raw_count, final_count, total_units, total_brl, proto_hits,
                vlm_model, annot_url, meta_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                trace_id,
                created_at,
                kwargs.get("scan_id"),
                kwargs.get("venue_id"),
                kwargs.get("client_ip"),
                user_agent,
                str(kwargs.get("event_type") or "scan")[:48],
                str(kwargs.get("status") or "ok")[:24],
                error_msg,
                kwargs.get("img_w"),
                kwargs.get("img_h"),
                kwargs.get("sharpness"),
                kwargs.get("decode_ms"),
                kwargs.get("detect_ms"),
                kwargs.get("embed_ms"),
                kwargs.get("classify_ms"),
                kwargs.get("total_ms"),
                kwargs.get("raw_count"),
                kwargs.get("final_count"),
                kwargs.get("total_units"),
                kwargs.get("total_brl"),
                kwargs.get("proto_hits"),
                kwargs.get("vlm_model"),
                kwargs.get("annot_url"),
                meta_json,
            ),
        )
        conn.commit()
        conn.close()
    except Exception as e:
        print(f"log_trace warning: {e}", flush=True)
    return trace_id


def list_traces(limit: int = 50, venue_id: str | None = None) -> list[dict[str, Any]]:
    try:
        lim = max(1, min(200, int(limit)))
        conn = get_conn()
        if venue_id:
            rows = conn.execute(
                "SELECT * FROM scan_traces WHERE venue_id = ? OR venue_id IS NULL ORDER BY created_at DESC LIMIT ?",
                (venue_id, lim),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM scan_traces ORDER BY created_at DESC LIMIT ?",
                (lim,),
            ).fetchall()
        conn.close()
        out = []
        for r in rows:
            d = dict(r)
            if d.get("meta_json"):
                try:
                    d["meta"] = json.loads(d["meta_json"])
                except Exception:
                    d["meta"] = None
            else:
                d["meta"] = None
            out.append(d)
        return out
    except Exception as e:
        print(f"list_traces warning: {e}", flush=True)
        return []
