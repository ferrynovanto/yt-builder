"""Configuration, environment loading, and model/quota constants."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Literal

import yaml
from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parents[2]
BRAND_DIR = ROOT_DIR / "brand"
SHARED_PROPS_RAW_DIR = BRAND_DIR / "assets" / "props_raw"
SHARED_PROPS_CUT_DIR = BRAND_DIR / "assets" / "props_cut"
SHARED_SCENES_DIR = BRAND_DIR / "assets" / "scenes"
SHARED_HERO_DIR = BRAND_DIR / "assets" / "hero"
BANK_DIR = ROOT_DIR / "bank"
PROJECTS_DIR = ROOT_DIR / "projects"
TMP_DIR = ROOT_DIR / ".tmp"
DEFAULT_GEMINI_WEB_URL = "https://gemini.google.com/u/2/app"
STUDIO_SETTINGS_PATH = BRAND_DIR / "studio_settings.json"

# Ensure .env is loaded without overriding explicit process env vars
load_dotenv(ROOT_DIR / ".env", override=False)

# Active models mapped strictly to available_models_and_quotas.md
MODEL_EXPAND = "gemini-4-hydrogen"
MODEL_EXPAND_FALLBACK = "gemini-3.8-flash"
MODEL_FAST = "gemini-3.5-flash-lite"
MODEL_FACTCHECK = "gemini-4-hydrogen"
MODEL_TTS = os.getenv("GEMINI_TTS_MODEL", "gemini-3.8-flash-tts").strip() or "gemini-3.8-flash-tts"
MODEL_TTS_FALLBACK = "gemini-3.8-flash-lite-tts"
MODEL_TRANSCRIBE = "gemini-3.5-transcribe"
MODEL_EMBED = "gemini-embedding-2"

MODEL_EXPAND_CHAIN = [
    "gemini-4-hydrogen",
    "gemini-3.8-flash",
    "gemini-3.6-flash",
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemma-4-31b-it",
    "gemma-4-26b-a4b-it",
]
MODEL_FACTCHECK_CHAIN = [
    "gemini-4-hydrogen",
    "gemini-3.8-flash",
    "gemini-3.6-flash",
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemma-4-31b-it",
    "gemma-4-26b-a4b-it",
]
MODEL_VISUAL_CHAIN = [
    "gemini-4-hydrogen",
    "gemini-3.8-flash",
    "gemini-3.6-flash",
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemma-4-31b-it",
    "gemma-4-26b-a4b-it",
]
MODEL_FAST_CHAIN = [
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemma-4-31b-it",
    "gemma-4-26b-a4b-it",
]

# Polite RPM pacing (seconds between requests per model)
MODEL_MIN_INTERVAL_SEC: dict[str, float] = {
    "gemini-4-hydrogen": 13.0,      # 5 RPM
    "gemini-3.8-flash": 13.0,       # 5 RPM
    "gemini-3.6-flash": 13.0,       # 5 RPM
    "gemini-3.5-flash-lite": 4.5,   # 15 RPM
    "gemini-3.1-flash-lite": 4.5,   # 15 RPM
    "gemma-4-31b-it": 2.5,          # 30 RPM
    "gemma-4-26b-a4b-it": 2.5,      # 30 RPM
    "gemini-3.8-flash-tts": 21.0,          # 3 RPM
    "gemini-3.8-flash-lite-tts": 21.0,     # 3 RPM
    "gemini-3.1-flash-tts-preview": 21.0,  # 3 RPM
    "gemini-2.5-flash-preview-tts": 21.0,  # 3 RPM
    "gemini-3.5-transcribe": 21.0,         # 3 RPM
    "gemini-embedding-2": 0.7,      # 100 RPM
}


def get_api_key(stage: str = "default") -> str:
    """Return the configured Google API key for a pipeline stage."""
    primary = os.getenv("GEMINI_API_KEY", "").strip()
    if stage == "factcheck":
        return os.getenv("GEMINI_FACTCHECK_API_KEY", "").strip() or primary
    if stage == "tts":
        return os.getenv("GEMINI_TTS_API_KEY", "").strip() or primary
    return primary


def use_vertex_ai() -> bool:
    """Return True if GEMINI_USE_VERTEXAI is enabled (e.g., Vertex Express Mode)."""
    return os.getenv("GEMINI_USE_VERTEXAI", "false").strip().lower() in {"1", "true", "yes"}


def default_tiktok_handle() -> str:
    return os.getenv("TIKTOK_HANDLE", "@philosophyminis").strip() or "@philosophyminis"


def default_tiktok_channel_id() -> str:
    return os.getenv("TIKTOK_CHANNEL_ID", "").strip()


def load_style_bible() -> dict[str, Any]:
    path = BRAND_DIR / "style_bible.yaml"
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_channel_guide() -> str:
    path = BRAND_DIR / "channel_guide.md"
    return path.read_text(encoding="utf-8")


def load_visual_planner_prompt() -> str:
    path = BRAND_DIR / "prompts" / "visual_planner.md"
    return path.read_text(encoding="utf-8")


def get_tts_model_chain() -> list[str]:
    """Return ordered TTS model fallback chain respecting GEMINI_TTS_MODEL env override."""
    primary = os.getenv("GEMINI_TTS_MODEL", MODEL_TTS).strip() or "gemini-3.8-flash-tts"
    raw = [
        primary,
        MODEL_TTS_FALLBACK,
        "gemini-3.1-flash-tts-preview",
        "gemini-2.5-flash-preview-tts",
    ]
    seen: list[str] = []
    for m in raw:
        if m and m not in seen:
            seen.append(m)
    return seen


def get_tts_granularity(override: str | None = None) -> Literal["chapter", "scene"]:
    """Return configured TTS synthesis granularity ('chapter' default or 'scene')."""
    val = (override if override is not None else os.getenv("TTS_GRANULARITY", "chapter")).strip().lower()
    return "scene" if val == "scene" else "chapter"


def load_studio_settings() -> dict[str, Any]:
    """Load persistent Studio UI/workflow settings from STUDIO_SETTINGS_PATH."""
    path = STUDIO_SETTINGS_PATH
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def save_studio_settings(updates: dict[str, Any]) -> dict[str, Any]:
    """Merge and persist Studio UI/workflow settings to STUDIO_SETTINGS_PATH."""
    current = load_studio_settings()
    current.update(updates)
    STUDIO_SETTINGS_PATH.parent.mkdir(parents=True, exist_ok=True)
    STUDIO_SETTINGS_PATH.write_text(json.dumps(current, indent=2), encoding="utf-8")
    return current


def get_gemini_web_url() -> str:
    """Return configured Gemini Web subscription URL (settings -> env -> default)."""
    settings = load_studio_settings()
    stored = str(settings.get("gemini_web_url") or "").strip()
    if stored:
        return stored
    env_url = os.getenv("GEMINI_WEB_URL", "").strip()
    return env_url or DEFAULT_GEMINI_WEB_URL


def save_gemini_web_url(url: str) -> str:
    """Validate and save Gemini Web URL; blank resets to DEFAULT_GEMINI_WEB_URL."""
    cleaned = (url or "").strip()
    if not cleaned:
        cleaned = DEFAULT_GEMINI_WEB_URL
    if not (cleaned.startswith("http://") or cleaned.startswith("https://")):
        raise ValueError("Gemini Web URL must start with http:// or https://")
    save_studio_settings({"gemini_web_url": cleaned})
    return cleaned


def project_dir(slug: str) -> Path:
    path = PROJECTS_DIR / slug
    path.mkdir(parents=True, exist_ok=True)
    return path
