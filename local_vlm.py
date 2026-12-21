"""Offline-first local Gemma 4 VLM verifier powered by mlx-vlm.

Uses the cached `mlx-community/gemma-4-e4b-it-4bit` model ($0, zero cloud 503s).
Lazy-loaded on first inference call; never touches GPU/Metal at import time.
"""

from __future__ import annotations

import gc
import json
import re
import tempfile
from pathlib import Path
from typing import Any

from PIL import Image

from catalog import resolve_sku_id

DEFAULT_MODEL_ID = "mlx-community/gemma-4-e4b-it-4bit"
HF_HUB_CACHE = Path.home() / ".cache" / "huggingface" / "hub"


def _resolve_local_snapshot(model_id: str) -> str:
    """Resolve an HF repo id to its local cached snapshot directory (offline-first)."""
    p = Path(model_id)
    if p.exists():
        return str(p)
    repo_dir = HF_HUB_CACHE / f"models--{model_id.replace('/', '--')}"
    refs_main = repo_dir / "refs" / "main"
    if refs_main.exists():
        rev = refs_main.read_text().strip()
        snap = repo_dir / "snapshots" / rev
        if snap.exists():
            return str(snap)
    snaps_dir = repo_dir / "snapshots"
    if snaps_dir.exists():
        snaps = sorted(snaps_dir.iterdir())
        if snaps:
            return str(snaps[-1])
    return model_id


def _extract_json_dict(text: str) -> dict[str, Any]:
    """Robustly extract a JSON object from raw VLM output (handles fences & extra prose)."""
    if not text:
        return {}
    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        obj = json.loads(cleaned)
        return obj if isinstance(obj, dict) else {}
    except Exception:
        pass
    match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    if match:
        try:
            obj = json.loads(match.group(0))
            return obj if isinstance(obj, dict) else {}
        except Exception:
            return {}
    return {}


class LocalGemmaVerifier:
    """Lazy-loaded local Gemma 4 contact-sheet classifier via mlx-vlm."""

    def __init__(self, model_id: str = DEFAULT_MODEL_ID, max_tokens: int = 1024) -> None:
        self.model_id = model_id
        self.max_tokens = max_tokens
        self._model: Any = None
        self._processor: Any = None
        self._config: Any = None

    @property
    def is_loaded(self) -> bool:
        return self._model is not None and self._processor is not None

    def _ensure_loaded(self) -> None:
        if self.is_loaded:
            return
        from mlx_vlm import load
        from mlx_vlm.utils import load_config

        local_path = _resolve_local_snapshot(self.model_id)
        self._model, self._processor = load(local_path)
        self._config = load_config(local_path)

    def unload(self) -> None:
        """Release model weights from Apple unified memory."""
        self._model = None
        self._processor = None
        self._config = None
        gc.collect()
        try:
            import mlx.core as mx  # type: ignore[import-not-found]

            if hasattr(mx, "clear_cache"):
                mx.clear_cache()
            elif hasattr(mx, "metal") and hasattr(mx.metal, "clear_cache"):
                mx.metal.clear_cache()
        except Exception:
            pass

    @staticmethod
    def build_prompt(cluster_ids: list[int], catalog: list[dict[str, Any]]) -> str:
        catalog_lines = "\n".join(
            f"- {s['sku_id']}: {s['name']} (default_mult={s.get('default_multiplier', 1)}) — {s.get('visual_hint', '')}"
            for s in catalog
        )
        return (
            "You are a razor-sharp Brazilian bar beverage inventory expert. "
            "Classify EACH numbered tile in this contact sheet strictly using the closed-world SKU catalog below.\n\n"
            f"Allowed SKUs:\n{catalog_lines}\n"
            "- __reject__: NOT a drink unit (metal beer keg, empty wire shelf, cardboard shipping box, wall, door, floor, cooler, human hand/foot, severe blur).\n\n"
            f"Numbered tiles present: {cluster_ids}.\n"
            "Return ONLY strict JSON matching this schema (no markdown, no explanation outside JSON):\n"
            '{"clusters": [{"cluster_id": 1, "sku_id": "heineken_330", "multiplier": 1, '
            '"is_valid_drink": true, "confidence": 0.92, "reason": "green long-neck bottle"}]}'
        )

    def classify_contact_sheet(
        self,
        image_path_or_pil: str | Path | Image.Image,
        cluster_ids: list[int],
        catalog: list[dict[str, Any]],
    ) -> dict[int, dict[str, Any]]:
        """Classify numbered tiles in a contact sheet. Never raises; returns {} on failure."""
        if not cluster_ids:
            return {}

        tmp_path: Path | None = None
        try:
            self._ensure_loaded()
            from mlx_vlm import generate
            from mlx_vlm.prompt_utils import apply_chat_template

            if isinstance(image_path_or_pil, Image.Image):
                with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tf:
                    tmp_path = Path(tf.name)
                image_path_or_pil.convert("RGB").save(tmp_path, format="JPEG", quality=88)
                img_path_str = str(tmp_path)
            else:
                img_path_str = str(image_path_or_pil)

            raw_prompt = self.build_prompt(cluster_ids, catalog)
            formatted_prompt = apply_chat_template(
                self._processor,
                self._config,
                raw_prompt,
                num_images=1,
            )

            gen_result = generate(
                self._model,
                self._processor,
                formatted_prompt,
                image=img_path_str,
                max_tokens=self.max_tokens,
                temperature=0.0,
                verbose=False,
            )
            raw_text = gen_result.text if hasattr(gen_result, "text") else str(gen_result)
            parsed = _extract_json_dict(raw_text)
            items = parsed.get("clusters", [])
            if not isinstance(items, list):
                return {}

            allowed_ids = {s["sku_id"] for s in catalog}
            sku_mult_defaults = {s["sku_id"]: int(s.get("default_multiplier", 1)) for s in catalog}
            allowed_cluster_set = {int(cid) for cid in cluster_ids}

            out: dict[int, dict[str, Any]] = {}
            for item in items:
                if not isinstance(item, dict):
                    continue
                try:
                    cid = int(item.get("cluster_id"))
                except Exception:
                    continue
                if cid not in allowed_cluster_set:
                    continue

                raw_sku = str(item.get("sku_id") or "__reject__").strip()
                if raw_sku == "__reject__" or item.get("is_valid_drink") is False:
                    out[cid] = {
                        "sku_id": "__reject__",
                        "multiplier": 1,
                        "is_valid_drink": False,
                        "confidence": float(item.get("confidence", 0.5) or 0.5),
                        "reason": str(item.get("reason", ""))[:200],
                    }
                    continue

                canon_sku = resolve_sku_id(raw_sku)
                if canon_sku not in allowed_ids:
                    canon_sku = "outro_breja" if "outro_breja" in allowed_ids else "__reject__"

                is_valid = canon_sku != "__reject__"
                try:
                    mult = int(item.get("multiplier") or sku_mult_defaults.get(canon_sku, 1))
                except Exception:
                    mult = sku_mult_defaults.get(canon_sku, 1)
                mult = max(1, min(24, mult))

                try:
                    conf = float(item.get("confidence", 0.5))
                except Exception:
                    conf = 0.5
                conf = max(0.0, min(1.0, conf))

                out[cid] = {
                    "sku_id": canon_sku,
                    "multiplier": mult if is_valid else 1,
                    "is_valid_drink": is_valid,
                    "confidence": round(conf, 4),
                    "reason": str(item.get("reason", ""))[:200],
                }
            return out
        except Exception as exc:
            print(f"[local_vlm] inference warning: {exc}", flush=True)
            return {}
        finally:
            if tmp_path is not None:
                try:
                    tmp_path.unlink(missing_ok=True)
                except Exception:
                    pass
