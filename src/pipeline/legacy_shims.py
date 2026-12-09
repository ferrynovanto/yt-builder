"""Minimal compatibility shims for web UI / short_branch after legacy flow_pack removal."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from .config import BRAND_DIR, project_dir

ASSET_LIB_DIR = BRAND_DIR / "assets"

DEFAULT_THEME = "paper-philosophy-editorial"
ACCENTS = ("terracotta", "mustard", "ochre", "sage green", "charcoal")
ROTATE_VERBS_RE = re.compile(r"\b(rotates?|tilts?|turns?|hinges?)\b", re.IGNORECASE)


def get_available_themes() -> dict[str, dict[str, str]]:
    return {
        DEFAULT_THEME: {
            "label": "Paper Philosophy Editorial",
            "description": "Tactile mixed-media paper collage editorial style.",
        }
    }


def resolve_theme(theme: str | None = None) -> dict[str, Any]:
    return {"id": theme or DEFAULT_THEME, "label": "Paper Philosophy Editorial"}


def _clean_frag(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip())


def _norm(text: str) -> str:
    return _clean_frag(text).lower()


def _chapter_background_tail(role: str = "default", theme: str | None = None) -> str:
    return "on a warm parchment paper background."


def _style_fixed(theme: str | None = None) -> dict[str, str]:
    return {"style_suffix": "Mixed-media hand-cut paper collage editorial illustration."}


def _select_shot_visual(*args: Any, **kwargs: Any) -> dict[str, Any]:
    return {"motif": "custom", "accent": "terracotta"}


def still_prompt(subject: str, *args: Any, **kwargs: Any) -> str:
    return f"{subject.strip()} Isolated on pure #FFFFFF background, flat even lighting, no text."


def motion_prompt(subject: str, *args: Any, **kwargs: Any) -> str:
    return f"Subtle documentary camera drift on {subject.strip()}, no text."


def build_style_bakeoff(*args: Any, **kwargs: Any) -> dict[str, Any]:
    return {"themes": get_available_themes()}


def _load_asset_index() -> list[dict[str, Any]]:
    idx = ASSET_LIB_DIR / "index.json"
    if idx.exists():
        return json.loads(idx.read_text(encoding="utf-8"))
    return []


def register_asset(file_path: Path, tags: list[str] | None = None, description: str = "") -> dict[str, Any]:
    ASSET_LIB_DIR.mkdir(parents=True, exist_ok=True)
    return {"filename": file_path.name, "tags": tags or [], "description": description}


def plan_flow_shots(*args: Any, **kwargs: Any) -> list[dict[str, Any]]:
    return []


def generate_flow_pack(slug: str, *args: Any, **kwargs: Any) -> Path:
    from .choreography import generate_choreography

    res = generate_choreography(slug)
    return Path(res["prop_sheet_md"])


def regenerate_flow_shots(slug: str, *args: Any, **kwargs: Any) -> Path:
    return generate_flow_pack(slug)


def build_gemini_web_visuals_prompt(*args: Any, **kwargs: Any) -> str:
    return "Use `choreograph` to generate 05_visuals/choreography.json and prop_sheet.md."


def import_gemini_web_visuals_json(slug: str, raw_json: str, *args: Any, **kwargs: Any) -> dict[str, Any]:
    pdir = project_dir(slug)
    out = pdir / "05_visuals" / "choreography.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(raw_json, encoding="utf-8")
    return {"choreography_json": str(out)}
