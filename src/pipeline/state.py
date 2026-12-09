"""Project state management (projects/<slug>/pipeline.json)."""

from __future__ import annotations

import copy
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from .config import project_dir

PIPELINE_SCHEMA_VERSION = 2


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def migrate_project_state(state: dict[str, Any]) -> dict[str, Any]:
    """Upgrade an existing pipeline.json dict to the current schema with safe defaults."""
    migrated = copy.deepcopy(state) if isinstance(state, dict) else {}
    migrated["schema_version"] = int(migrated.get("schema_version") or PIPELINE_SCHEMA_VERSION)
    if migrated["schema_version"] < PIPELINE_SCHEMA_VERSION:
        migrated["schema_version"] = PIPELINE_SCHEMA_VERSION
    migrated.setdefault("created_at", utc_now())
    migrated.setdefault("updated_at", utc_now())
    if not isinstance(migrated.get("stages"), dict):
        migrated["stages"] = {}
    if not isinstance(migrated.get("packaging"), dict):
        migrated["packaging"] = {}
    if not isinstance(migrated.get("hook_selection"), dict):
        migrated["hook_selection"] = {}
    if not isinstance(migrated.get("editorial_patches"), list):
        migrated["editorial_patches"] = []
    if not isinstance(migrated.get("shorts"), dict):
        migrated["shorts"] = {}
    if not isinstance(migrated.get("tts_log"), dict):
        migrated["tts_log"] = {}
    return migrated


def load_project_state(slug: str) -> dict[str, Any]:
    pdir = project_dir(slug)
    state_file = pdir / "pipeline.json"
    if not state_file.exists():
        return migrate_project_state(
            {
                "slug": slug,
                "schema_version": PIPELINE_SCHEMA_VERSION,
                "created_at": utc_now(),
                "updated_at": utc_now(),
                "stages": {},
            }
        )
    raw = json.loads(state_file.read_text(encoding="utf-8"))
    if isinstance(raw, dict):
        raw.setdefault("slug", slug)
    return migrate_project_state(raw)


def _save_project_state(slug: str, state: dict[str, Any]) -> dict[str, Any]:
    state["schema_version"] = PIPELINE_SCHEMA_VERSION
    state["updated_at"] = utc_now()
    state_file = project_dir(slug) / "pipeline.json"
    state_file.write_text(json.dumps(state, indent=2), encoding="utf-8")
    return state


def update_project_state(slug: str, stage: str, status: str, details: dict[str, Any] | None = None) -> dict[str, Any]:
    state = load_project_state(slug)
    stages = state.setdefault("stages", {})
    stages[stage] = {
        "status": status,
        "updated_at": utc_now(),
        **(details or {}),
    }
    return _save_project_state(slug, state)


def update_project_section(slug: str, section: str, payload: dict[str, Any]) -> dict[str, Any]:
    """Persist a top-level metadata section (packaging, hook_selection, shorts, tts_log) in pipeline.json."""
    state = load_project_state(slug)
    state[section] = payload
    return _save_project_state(slug, state)


def append_editorial_patch(slug: str, patch: dict[str, Any]) -> dict[str, Any]:
    """Append an autonomous editorial patch log entry to pipeline.json['editorial_patches']."""
    state = load_project_state(slug)
    patches = state.setdefault("editorial_patches", [])
    if not isinstance(patches, list):
        patches = []
        state["editorial_patches"] = patches
    patches.append({"logged_at": utc_now(), **patch})
    return _save_project_state(slug, state)


def reset_project_stages(slug: str, stages_to_clear: Sequence[str]) -> dict[str, Any]:
    """Remove specified downstream stage entries from projects/<slug>/pipeline.json."""
    state = load_project_state(slug)
    stages = state.setdefault("stages", {})
    for stage in stages_to_clear:
        stages.pop(stage, None)
    return _save_project_state(slug, state)
