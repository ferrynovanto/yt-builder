"""FastAPI application for Paper Philosophy Studio."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import hashlib
import json
import os
import re
import shutil
import sys
from pathlib import Path
from typing import Any, Literal

import yaml
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from ..assemble import assemble_project
from ..bgm import (
    delete_project_bgm,
    describe_project_bgm,
    save_uploaded_bgm,
)
from ..bank import (
    add_manual_transcript,
    enrich_bank,
    find_related_videos,
    get_bank_facets,
    get_combo_clusters,
    query_bank,
    sync_account,
)
from ..config import (
    BRAND_DIR,
    PROJECTS_DIR,
    SHARED_HERO_DIR,
    SHARED_PROPS_CUT_DIR,
    SHARED_PROPS_RAW_DIR,
    SHARED_SCENES_DIR,
    default_tiktok_handle,
    get_api_key,
    get_gemini_web_url,
    load_style_bible,
    project_dir,
    save_gemini_web_url,
)
from ..expand import (
    SPOKEN_WPM,
    ExpandedScript,
    build_gemini_web_expand_prompt,
    build_gemini_web_expand_prompt_for_project,
    expand_from_bank,
    import_gemini_web_expand_json,
    regenerate_project_script,
    write_script_outputs,
)
from ..factcheck import (
    build_gemini_web_factcheck_prompt,
    import_gemini_web_factcheck_json,
    run_factcheck,
)
from ..legacy_shims import (
    ASSET_LIB_DIR,
    DEFAULT_THEME,
    _load_asset_index,
    build_gemini_web_visuals_prompt,
    generate_flow_pack,
    get_available_themes,
    import_gemini_web_visuals_json,
    plan_flow_shots,
    regenerate_flow_shots,
    register_asset,
)
from ..gemini_client import ping_api
from ..media import check_binary, detect_h264_encoder
from ..overlays import ensure_paper_grain_overlay
from ..publish import build_clean_subtitle_script, publish_project
from ..progress import RunContext
from ..short_branch import (
    ShortScript,
    assemble_short_branch,
    audit_short_script,
    generate_short_flow_pack,
    generate_short_script,
    generate_short_voiceover,
    has_short_branch_ready,
    save_short_script,
    short_dir,
)
from ..state import load_project_state, update_project_state, utc_now
from ..tts import generate_voiceover
from .jobs import job_manager

STATIC_DIR = Path(__file__).resolve().parent / "static"
SLUG_RE = re.compile(r"^[A-Za-z0-9_-]+$")
BEAT_ID_RE = re.compile(r"^[A-Za-z0-9_-]+$")


def _install_windows_proactor_exception_filter(
    loop: asyncio.AbstractEventLoop,
    force: bool = False,
) -> None:
    """Suppress benign WinError 10053/10054 proactor disconnect noise on aborted HTTP 206 media streams."""
    if not force and sys.platform != "win32":
        return
    prev_handler = loop.get_exception_handler()
    if getattr(prev_handler, "_proactor_filter_installed", False):
        return

    def _handler(target_loop: asyncio.AbstractEventLoop, context: dict[str, Any]) -> None:
        exc = context.get("exception")
        winerr = getattr(exc, "winerror", None)
        handle_str = str(context.get("handle") or "")
        msg = str(context.get("message") or "")
        is_proactor_close = (
            "_ProactorBasePipeTransport._call_connection_lost" in handle_str
            or "_ProactorBasePipeTransport._call_connection_lost" in msg
            or "_call_connection_lost" in handle_str
        )
        if is_proactor_close and (isinstance(exc, ConnectionResetError) or winerr in {10053, 10054}):
            return
        if prev_handler is not None:
            prev_handler(target_loop, context)
        else:
            target_loop.default_exception_handler(context)

    setattr(_handler, "_proactor_filter_installed", True)
    loop.set_exception_handler(_handler)


@asynccontextmanager
async def _lifespan(_: FastAPI):
    _install_windows_proactor_exception_filter(asyncio.get_running_loop())
    yield


app = FastAPI(title="Paper Philosophy Studio", version="0.1.0", lifespan=_lifespan)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


def _validate_slug(slug: str) -> str:
    if not SLUG_RE.match(slug):
        raise HTTPException(status_code=400, detail="Invalid project slug.")
    return slug


def _read_json_if_exists(path: Path) -> Any:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


# ---------------- Pydantic Request Models ----------------


class SyncBankRequest(BaseModel):
    handle: str = Field(default_factory=default_tiktok_handle)
    limit: int = Field(default=50, ge=0, le=5000)
    transcriber: str = "auto"
    cookies_path: str | None = None
    channel_id: str | None = None
    max_api_transcribe: int = Field(default=20, ge=0, le=25)


class EnrichBankRequest(BaseModel):
    limit: int = Field(default=60, ge=0, le=1000)
    force: bool = False


class ManualBankRequest(BaseModel):
    video_id: str
    title: str
    transcript: str
    handle: str | None = None


class ExpandRequest(BaseModel):
    video_ids: list[str] = Field(min_length=1)
    slug: str | None = None
    model: str | None = None
    auto_factcheck: bool = True


class SettingsUpdateRequest(BaseModel):
    gemini_web_url: str = ""


class WebExpandPromptRequest(BaseModel):
    video_ids: list[str] = Field(min_length=1)
    slug: str | None = None
    include_web_fact_sheet: bool = False


class WebExpandImportRequest(BaseModel):
    raw_json: str
    video_ids: list[str] | None = None
    slug: str | None = None


class WebFactCheckImportRequest(BaseModel):
    raw_json: str


class WebVisualsPromptRequest(BaseModel):
    theme: str | None = None


class WebVisualsImportRequest(BaseModel):
    raw_json: str
    theme: str | None = None


class RegenerateScriptRequest(BaseModel):
    model: str | None = None
    auto_factcheck: bool = True


class RegenerateVisualsRequest(BaseModel):
    ai: bool = True
    strict_llm: bool = False
    model: str | None = None
    shot_ids: list[str] | None = None
    instruction: str | None = None
    theme: str | None = None


class FlowProjectRequest(BaseModel):
    flow_project_url: str = ""


class TTSRequest(BaseModel):
    provider: str = "gemini"
    voice: str | None = None


class AssembleRequest(BaseModel):
    preview_placeholders: bool = False
    engine: str | None = None
    captions: bool | None = None
    fps: int | None = None
    quality: str | None = None
    include_short: bool | None = None


class PublishRequest(BaseModel):
    dry_run: bool = True
    privacy: str = "private"
    thumbnail_mode: Literal["text_free", "baked_text"] = "text_free"


class TextUpdateRequest(BaseModel):
    content: str


class ShortScriptRequest(BaseModel):
    target_duration_sec: int = 55
    angle: str = ""
    ai: bool = True


class ShortTTSRequest(BaseModel):
    provider: str = "gemini"
    voice: str | None = None


class ShortVisualsRequest(BaseModel):
    theme: str | None = None
    ai: bool = True
    model: str | None = None


class ShortAssembleRequest(BaseModel):
    preview_placeholders: bool = False
    engine: str = "ffmpeg"
    captions: bool = True
    fps: int | None = None
    quality: str = "standard"
    mirror_to_main_render: bool = True


def _find_shot_asset_in(directory: Path, stem_id: str, media_kind: str) -> Path | None:
    if not directory.exists() or not stem_id:
        return None
    exts = (".png", ".jpg", ".jpeg", ".webp") if media_kind == "still" else (".mp4", ".mov", ".webm")
    suffixes = ("_still",) if media_kind == "still" else ("_video", "_anim")
    for sfx in suffixes:
        for ext in exts:
            cand = directory / f"{stem_id}{sfx}{ext}"
            if cand.exists():
                return cand
    return None


def _build_short_branch_detail(slug: str) -> dict[str, Any]:
    sdir = short_dir(slug)
    pdir = project_dir(slug)
    short_script_data = _read_json_if_exists(sdir / "01_script" / "short_script.json")
    timings_data = _read_json_if_exists(sdir / "02_audio" / "short_beat_timings.json")
    flow_payload = _read_json_if_exists(sdir / "03_visuals" / "short_flow_shots.json")
    vis_dir = sdir / "03_visuals"
    main_vis_dir = pdir / "05_visuals"

    audit: dict[str, Any] | None = None
    if short_script_data:
        try:
            short_obj = ShortScript.model_validate(short_script_data)
            verified_p = pdir / "03_factcheck" / "verified_script.json"
            raw_p = pdir / "02_script" / "script.json"
            main_p = verified_p if verified_p.exists() else raw_p
            main_obj = ExpandedScript.model_validate_json(main_p.read_text(encoding="utf-8")) if main_p.exists() else None
            audit = audit_short_script(short_obj, main_script=main_obj)
        except Exception:
            audit = None

    visuals: list[dict[str, Any]] = []
    for sh in (flow_payload or {}).get("shots") or []:
        sid = str(sh.get("shot_id") or "")
        atype = str(sh.get("asset_type") or "still")
        short_still = _find_shot_asset_in(vis_dir, sid, "still")
        short_video = _find_shot_asset_in(vis_dir, sid, "video")
        primary_short = short_video if atype == "video" else short_still
        reuse_id = str(sh.get("reuse_main_shot_id") or "")
        main_still = _find_shot_asset_in(main_vis_dir, reuse_id, "still") if reuse_id else None
        main_video = _find_shot_asset_in(main_vis_dir, reuse_id, "video") if reuse_id else None
        primary_main = main_video if atype == "video" else main_still

        media_url = None
        asset_source = "pending"
        if primary_short:
            media_url = f"/api/projects/{slug}/media/short/03_visuals/{primary_short.name}"
            asset_source = "short"
        elif short_still:
            media_url = f"/api/projects/{slug}/media/short/03_visuals/{short_still.name}"
            asset_source = "short"
        elif primary_main:
            media_url = f"/api/projects/{slug}/media/05_visuals/{primary_main.name}"
            asset_source = f"reused:{reuse_id}"
        elif main_still:
            media_url = f"/api/projects/{slug}/media/05_visuals/{main_still.name}"
            asset_source = f"reused:{reuse_id}"

        visuals.append(
            {
                **sh,
                "still_file": short_still.name if short_still else None,
                "still_url": f"/api/projects/{slug}/media/short/03_visuals/{short_still.name}" if short_still else None,
                "video_file": short_video.name if short_video else None,
                "video_url": f"/api/projects/{slug}/media/short/03_visuals/{short_video.name}" if short_video else None,
                "media_url": media_url,
                "asset_source": asset_source,
            }
        )

    wav_exists = (sdir / "02_audio" / "short_narration.wav").exists()
    short_srt_exists = (sdir / "02_audio" / "short_subtitles.srt").exists()
    mp4_exists = (sdir / "04_render" / "short_9x16.mp4").exists()
    mirrored_exists = (pdir / "06_render" / "short_9x16.mp4").exists()

    return {
        "ready": has_short_branch_ready(slug),
        "script": short_script_data,
        "audit": audit,
        "timings": timings_data,
        "visuals": visuals,
        "theme": (flow_payload or {}).get("theme") or DEFAULT_THEME,
        "style_bakeoff": (flow_payload or {}).get("style_bakeoff") or [],
        "shot_sheet_md": (sdir / "03_visuals" / "short_flow_shot_sheet.md").read_text(encoding="utf-8")
        if (sdir / "03_visuals" / "short_flow_shot_sheet.md").exists()
        else "",
        "media_urls": {
            "short_narration_wav": f"/api/projects/{slug}/media/short/02_audio/short_narration.wav" if wav_exists else None,
            "short_subtitles_srt": f"/api/projects/{slug}/media/short/02_audio/short_subtitles.srt" if short_srt_exists else None,
            "short_9x16": f"/api/projects/{slug}/media/short/04_render/short_9x16.mp4" if mp4_exists else None,
            "mirrored_short_9x16": f"/api/projects/{slug}/media/06_render/short_9x16.mp4" if mirrored_exists else None,
        },
        "bgm": describe_project_bgm(slug, branch="short"),
    }


# ---------------- Root & Health ----------------


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    html = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
    css_v = (STATIC_DIR / "styles.css").stat().st_mtime_ns
    app_v = (STATIC_DIR / "app.js").stat().st_mtime_ns
    html = html.replace('href="/static/styles.css"', f'href="/static/styles.css?v={css_v}"')
    html = html.replace('src="/static/app.js"', f'src="/static/app.js?v={app_v}"')
    return HTMLResponse(html, headers={"Cache-Control": "no-store"})


@app.get("/api/health")
def api_health() -> dict[str, Any]:
    grain = ensure_paper_grain_overlay()
    return {
        "ffmpeg": bool(check_binary("ffmpeg")),
        "ffprobe": bool(check_binary("ffprobe")),
        "video_encoder": detect_h264_encoder(),
        "paper_grain": grain.exists(),
        "tiktok_handle": default_tiktok_handle(),
        "gemini_web_url": get_gemini_web_url(),
        "keys": {
            "default": bool(get_api_key("default")),
            "factcheck": bool(get_api_key("factcheck")),
            "tts": bool(get_api_key("tts")),
        },
    }


@app.post("/api/health/ping")
def api_health_ping() -> dict[str, Any]:
    try:
        reply = ping_api()
        return {"ok": True, "reply": reply}
    except Exception as exc:
        return {"ok": False, "error": str(exc)}


@app.get("/api/settings")
def api_get_settings() -> dict[str, Any]:
    return {"gemini_web_url": get_gemini_web_url()}


@app.put("/api/settings")
def api_update_settings(req: SettingsUpdateRequest) -> dict[str, Any]:
    try:
        saved = save_gemini_web_url(req.gemini_web_url)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"gemini_web_url": saved}


# ---------------- Transcript Bank ----------------


@app.get("/api/bank")
def api_bank_list(
    q: str | None = Query(default=None),
    status: str | None = Query(default=None),
    category: str | None = Query(default=None),
    content_type: str | None = Query(default=None),
    emotion: str | None = Query(default=None),
    cluster: str | None = Query(default=None),
    has_project: str | None = Query(default=None),
    sort: str = Query(default="performance"),
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=20, ge=1, le=200),
) -> dict[str, Any]:
    return query_bank(
        q=q,
        status=status or None,
        category=category or None,
        content_type=content_type or None,
        emotion=emotion or None,
        cluster=cluster or None,
        has_project=has_project or None,
        sort_by=sort,
        page=page,
        page_size=page_size,
    )


@app.get("/api/bank/facets")
def api_bank_facets() -> dict[str, Any]:
    return get_bank_facets()


@app.get("/api/bank/clusters")
def api_bank_clusters(
    min_size: int = Query(default=2, ge=1, le=20),
    limit: int = Query(default=25, ge=1, le=100),
) -> dict[str, Any]:
    return {"clusters": get_combo_clusters(min_size=min_size, limit=limit)}


@app.get("/api/bank/{video_id}/related")
def api_bank_related(
    video_id: str,
    top_k: int = Query(default=6, ge=1, le=25),
) -> dict[str, Any]:
    return {"video_id": video_id, "items": find_related_videos(video_id, top_k=top_k)}


@app.post("/api/bank/enrich")
def api_bank_enrich(req: EnrichBankRequest) -> dict[str, Any]:
    job = job_manager.submit(
        "bank_enrich",
        None,
        enrich_bank,
        limit=req.limit,
        force=req.force,
    )
    return {"job": job}


@app.post("/api/bank/sync")
def api_bank_sync(req: SyncBankRequest) -> dict[str, Any]:
    cookies = Path(req.cookies_path) if req.cookies_path else None
    job = job_manager.submit(
        "bank_sync",
        None,
        sync_account,
        handle=req.handle,
        limit=req.limit,
        cookies_path=cookies,
        transcriber=req.transcriber,
        channel_id=req.channel_id,
        max_api_transcribe=req.max_api_transcribe,
    )
    return {"job": job}


@app.post("/api/bank/manual")
def api_bank_manual(req: ManualBankRequest) -> dict[str, Any]:
    if not req.video_id.strip() or not req.transcript.strip():
        raise HTTPException(status_code=400, detail="video_id and transcript are required.")
    row = add_manual_transcript(
        video_id=req.video_id.strip(),
        title=req.title.strip() or req.video_id.strip(),
        transcript=req.transcript.strip(),
        handle=req.handle,
        use_embeddings=False,
    )
    return {"item": {k: v for k, v in row.items() if k != "embedding_json"}}


# ---------------- Projects ----------------


@app.get("/api/projects")
def api_projects_list() -> dict[str, Any]:
    PROJECTS_DIR.mkdir(parents=True, exist_ok=True)
    items: list[dict[str, Any]] = []
    for p in sorted(PROJECTS_DIR.iterdir()):
        if not p.is_dir() or p.name.startswith("."):
            continue
        slug = p.name
        state = load_project_state(slug)
        verified_script = _read_json_if_exists(p / "03_factcheck" / "verified_script.json")
        raw_script = _read_json_if_exists(p / "02_script" / "script.json")
        script_data = verified_script or raw_script or {}
        items.append(
            {
                "slug": slug,
                "working_title": script_data.get("working_title") or slug,
                "word_count": script_data.get("estimated_word_count") or 0,
                "beats_count": len(script_data.get("beats") or []),
                "has_16x9": (p / "06_render" / "final_16x9.mp4").exists(),
                "has_9x16": (p / "06_render" / "short_9x16.mp4").exists(),
                "updated_at": state.get("updated_at"),
                "stages": state.get("stages") or {},
            }
        )
    items.sort(key=lambda it: it.get("updated_at") or "", reverse=True)
    return {"projects": items}


@app.post("/api/projects/expand")
def api_projects_expand(req: ExpandRequest) -> dict[str, Any]:
    if req.slug:
        _validate_slug(req.slug)

    def _run(ctx: RunContext) -> dict[str, Any]:
        pdir, script = expand_from_bank(
            req.video_ids,
            slug=req.slug or None,
            model=req.model,
            ctx=ctx,
            auto_factcheck=req.auto_factcheck,
        )
        return {
            "slug": script.project_slug,
            "working_title": script.working_title,
            "word_count": script.estimated_word_count,
            "beats": len(script.beats),
            "path": str(pdir),
        }

    job = job_manager.submit("expand", req.slug, _run)
    return {"job": job}


@app.post("/api/projects/expand/web-prompt")
def api_projects_expand_web_prompt(req: WebExpandPromptRequest) -> dict[str, Any]:
    if req.slug:
        _validate_slug(req.slug)
    try:
        return build_gemini_web_expand_prompt(
            req.video_ids,
            slug=req.slug or None,
            include_web_fact_sheet=req.include_web_fact_sheet,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/projects/expand/web-import")
def api_projects_expand_web_import(req: WebExpandImportRequest) -> dict[str, Any]:
    if req.slug:
        _validate_slug(req.slug)
    try:
        pdir, script = import_gemini_web_expand_json(
            req.raw_json,
            video_ids=req.video_ids,
            slug=req.slug or None,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    min_target_words = 1160
    est_minutes = round(script.estimated_word_count / SPOKEN_WPM, 1)
    return {
        "slug": script.project_slug,
        "working_title": script.working_title,
        "word_count": script.estimated_word_count,
        "est_minutes": est_minutes,
        "min_target_words": min_target_words,
        "under_target_length": script.estimated_word_count < min_target_words,
        "beats": len(script.beats),
        "path": str(pdir),
    }


@app.post("/api/projects/{slug}/regenerate")
def api_project_regenerate(slug: str, req: RegenerateScriptRequest | None = None) -> dict[str, Any]:
    _validate_slug(slug)
    pdir = PROJECTS_DIR / slug
    if not pdir.exists():
        raise HTTPException(status_code=404, detail=f"Project '{slug}' not found.")

    chosen_model = req.model if req else None
    regen_kwargs: dict[str, Any] = {"model": chosen_model}
    if req and req.auto_factcheck is False:
        regen_kwargs["auto_factcheck"] = False

    def _run(ctx: RunContext) -> dict[str, Any]:
        out_dir, script, reset_info = regenerate_project_script(
            slug,
            ctx=ctx,
            **regen_kwargs,
        )
        return {
            "slug": script.project_slug,
            "working_title": script.working_title,
            "word_count": script.estimated_word_count,
            "beats": len(script.beats),
            "path": str(out_dir),
            **reset_info,
        }

    job = job_manager.submit("regenerate", slug, _run)
    return {"job": job}


@app.post("/api/projects/{slug}/expand/web-prompt")
def api_project_expand_web_prompt(slug: str) -> dict[str, Any]:
    _validate_slug(slug)
    pdir = PROJECTS_DIR / slug
    if not pdir.exists():
        raise HTTPException(status_code=404, detail=f"Project '{slug}' not found.")
    try:
        return build_gemini_web_expand_prompt_for_project(slug)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/projects/{slug}")
def api_project_detail(slug: str) -> dict[str, Any]:
    _validate_slug(slug)
    pdir = PROJECTS_DIR / slug
    if not pdir.exists():
        raise HTTPException(status_code=404, detail=f"Project '{slug}' not found.")

    state = load_project_state(slug)
    sources = _read_json_if_exists(pdir / "01_source" / "source.json")
    verified_path = pdir / "03_factcheck" / "verified_script.json"
    raw_path = pdir / "02_script" / "script.json"
    script_is_verified = verified_path.exists()
    script_data = _read_json_if_exists(verified_path if script_is_verified else raw_path)
    essence_brief_data = _read_json_if_exists(pdir / "02_script" / "essence_brief.json")
    factcheck_data = _read_json_if_exists(pdir / "03_factcheck" / "factcheck_report.json")
    timings_data = _read_json_if_exists(pdir / "04_audio" / "beat_timings.json")
    metadata_data = _read_json_if_exists(pdir / "07_publish" / "youtube_metadata.json")
    publish_result = _read_json_if_exists(pdir / "07_publish" / "upload_result.json")

    visuals: list[dict[str, Any]] = []
    vis_dir = pdir / "05_visuals"
    shots_payload = _read_json_if_exists(vis_dir / "flow_shots.json")
    sheet_md_path = vis_dir / "flow_shot_sheet.md"
    flow_audit = (shots_payload or {}).get("audit")
    llm_fallback_batches = (shots_payload or {}).get("llm_fallback_batches") or []
    audio_synced = bool((shots_payload or {}).get("audio_synced"))
    flow_shot_sheet = sheet_md_path.read_text(encoding="utf-8") if sheet_md_path.exists() else ""
    current_script_hash = ""
    if script_data and script_data.get("beats"):
        joined = "\n".join(str(b.get("narration", "")).strip() for b in script_data["beats"])
        current_script_hash = hashlib.sha256(joined.encode("utf-8")).hexdigest()
    flow_out_of_sync = bool(
        shots_payload
        and current_script_hash
        and shots_payload.get("script_sha256")
        and shots_payload.get("script_sha256") != current_script_hash
    )

    def _find_shot_file(shot_id: str, media_kind: str) -> Path | None:
        exts = (".png", ".jpg", ".jpeg", ".webp") if media_kind == "still" else (".mp4", ".mov", ".webm")
        for ext in exts:
            cand = vis_dir / f"{shot_id}_{media_kind}{ext}"
            if cand.exists():
                return cand
        return None

    def _visual_entry(sh: dict[str, Any]) -> dict[str, Any]:
        sid = sh["shot_id"]
        atype = sh["asset_type"]
        still_file = _find_shot_file(sid, "still")
        video_file = _find_shot_file(sid, "video")
        primary_file = video_file if atype == "video" else still_file
        return {
            **sh,
            "beat_id": sid,
            "source_beat_id": sh.get("beat_id"),
            "still_file": still_file.name if still_file else None,
            "still_url": f"/api/projects/{slug}/media/05_visuals/{still_file.name}" if still_file else None,
            "video_file": video_file.name if video_file else None,
            "video_url": f"/api/projects/{slug}/media/05_visuals/{video_file.name}" if video_file else None,
            "uploaded_file": primary_file.name if primary_file else None,
            "media_url": f"/api/projects/{slug}/media/05_visuals/{primary_file.name}" if primary_file else None,
        }

    flow_uncompiled = not bool(shots_payload and shots_payload.get("shots"))
    if shots_payload and shots_payload.get("shots"):
        for sh in shots_payload["shots"]:
            visuals.append(_visual_entry(sh))
    elif script_data:
        script_obj = ExpandedScript.model_validate(script_data)
        dur_map = {
            b["beat_id"]: float(b["duration_sec"])
            for b in (timings_data or {}).get("beats", [])
        }
        has_timings = bool(timings_data and timings_data.get("beats"))
        planned_shots = plan_flow_shots(
            script_obj,
            durations=dur_map or None,
            audio_synced=has_timings,
        )
        for sh in planned_shots:
            visuals.append(_visual_entry(sh))

    media_urls = {
        "narration_wav": f"/api/projects/{slug}/media/04_audio/narration.wav"
        if (pdir / "04_audio" / "narration.wav").exists()
        else None,
        "subtitles_srt": f"/api/projects/{slug}/media/04_audio/subtitles.srt"
        if (pdir / "04_audio" / "subtitles.srt").exists()
        else None,
        "final_16x9": f"/api/projects/{slug}/media/06_render/final_16x9.mp4"
        if (pdir / "06_render" / "final_16x9.mp4").exists()
        else None,
        "short_9x16": f"/api/projects/{slug}/media/06_render/short_9x16.mp4"
        if (pdir / "06_render" / "short_9x16.mp4").exists()
        else None,
    }

    available_themes = {
        tid: {
            "label": str(cfg.get("label") or tid),
            "description": str(cfg.get("description") or ""),
        }
        for tid, cfg in get_available_themes().items()
    }
    flow_theme = (shots_payload or {}).get("theme") or DEFAULT_THEME
    style_bakeoff = (shots_payload or {}).get("style_bakeoff") or []

    return {
        "slug": slug,
        "state": state,
        "sources": sources,
        "script": script_data,
        "script_is_verified": script_is_verified,
        "essence_brief": essence_brief_data,
        "factcheck": factcheck_data,
        "timings": timings_data,
        "visuals": visuals,
        "flow_audit": flow_audit,
        "flow_uncompiled": flow_uncompiled,
        "llm_fallback_batches": llm_fallback_batches,
        "audio_synced": audio_synced,
        "flow_out_of_sync": flow_out_of_sync,
        "flow_shot_sheet": flow_shot_sheet,
        "flow_theme": flow_theme,
        "available_themes": available_themes,
        "style_bakeoff": style_bakeoff,
        "flow_project_url": state.get("flow_project_url", ""),
        "metadata": metadata_data,
        "publish_result": publish_result,
        "media_urls": media_urls,
        "bgm": describe_project_bgm(slug, branch="main"),
        "short_branch": _build_short_branch_detail(slug),
    }


@app.put("/api/projects/{slug}/script")
def api_project_update_script(slug: str, script: ExpandedScript) -> dict[str, Any]:
    _validate_slug(slug)
    pdir = project_dir(slug)
    script.project_slug = slug
    script.estimated_word_count = sum(len(b.narration.split()) for b in script.beats)

    verified_dir = pdir / "03_factcheck"
    if (verified_dir / "verified_script.json").exists():
        write_script_outputs(verified_dir, script, prefix="verified_script")
    else:
        write_script_outputs(pdir / "02_script", script, prefix="script")

    update_project_state(
        slug,
        "script_edit",
        "done",
        {"word_count": script.estimated_word_count, "beats": len(script.beats)},
    )
    return {"ok": True, "word_count": script.estimated_word_count, "script": script.model_dump()}


@app.post("/api/projects/{slug}/factcheck")
def api_project_factcheck(slug: str) -> dict[str, Any]:
    _validate_slug(slug)

    def _run(ctx: RunContext) -> dict[str, Any]:
        fc_dir, results, _ = run_factcheck(slug, ctx=ctx)
        return {
            "slug": slug,
            "claims_checked": len(results),
            "issues_found": sum(1 for r in results if r.verdict != "VERIFIED"),
            "report_dir": str(fc_dir),
        }

    job = job_manager.submit("factcheck", slug, _run)
    return {"job": job}


@app.post("/api/projects/{slug}/factcheck/web-prompt")
def api_project_factcheck_web_prompt(slug: str) -> dict[str, Any]:
    _validate_slug(slug)
    try:
        return build_gemini_web_factcheck_prompt(slug)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/api/projects/{slug}/factcheck/web-import")
def api_project_factcheck_web_import(slug: str, req: WebFactCheckImportRequest) -> dict[str, Any]:
    _validate_slug(slug)
    try:
        _, claims, _ = import_gemini_web_factcheck_json(slug, req.raw_json)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    issues_found = sum(1 for r in claims if r.verdict != "VERIFIED")
    issues_fixed = sum(1 for r in claims if r.verdict != "VERIFIED" and r.fixed)
    return {
        "slug": slug,
        "total_claims": len(claims),
        "issues_found": issues_found,
        "issues_fixed": issues_fixed,
        "remaining_unfixed": issues_found - issues_fixed,
    }


@app.post("/api/projects/{slug}/tts")
def api_project_tts(slug: str, req: TTSRequest) -> dict[str, Any]:
    _validate_slug(slug)
    job = job_manager.submit(
        "tts",
        slug,
        generate_voiceover,
        slug=slug,
        provider=req.provider,
        voice=req.voice or None,
    )
    return {"job": job}


@app.post("/api/projects/{slug}/bgm/upload")
async def api_project_bgm_upload(
    slug: str,
    file: UploadFile = File(...),
    branch: str = Form("main"),
) -> dict[str, Any]:
    _validate_slug(slug)
    pdir = PROJECTS_DIR / slug
    if not pdir.exists():
        raise HTTPException(status_code=404, detail=f"Project '{slug}' not found.")
    if branch not in ("main", "short"):
        raise HTTPException(status_code=400, detail="branch must be 'main' or 'short'.")
    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded audio file is empty.")
    try:
        meta = save_uploaded_bgm(slug, file.filename or "bgm.mp3", content, branch=branch)  # type: ignore[arg-type]
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {
        "ok": True,
        "bgm": describe_project_bgm(slug, branch=branch),  # type: ignore[arg-type]
        "meta": meta,
    }


@app.delete("/api/projects/{slug}/bgm")
def api_project_bgm_delete(slug: str, branch: str = Query(default="main")) -> dict[str, Any]:
    _validate_slug(slug)
    if branch not in ("main", "short"):
        raise HTTPException(status_code=400, detail="branch must be 'main' or 'short'.")
    res = delete_project_bgm(slug, branch=branch)  # type: ignore[arg-type]
    return {"ok": True, **res}


@app.post("/api/projects/{slug}/flow-pack")
def api_project_flow_pack(
    slug: str,
    ai: bool = Query(default=True),
    strict_llm: bool = Query(default=False),
    theme: str | None = Query(default=None),
) -> dict[str, Any]:
    _validate_slug(slug)
    try:
        kwargs: dict[str, Any] = {"use_llm": ai, "strict_llm": strict_llm}
        if theme and theme.strip():
            kwargs["theme"] = theme.strip()
        sheet_path = generate_flow_pack(slug, **kwargs)
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    shots_payload = _read_json_if_exists(project_dir(slug) / "05_visuals" / "flow_shots.json") or {}
    return {
        "ok": True,
        "shot_sheet_path": str(sheet_path),
        "theme": shots_payload.get("theme"),
        "llm_fallback_batches": shots_payload.get("llm_fallback_batches", []),
        "audio_synced": shots_payload.get("audio_synced", False),
        "audit": shots_payload.get("audit"),
    }


@app.post("/api/projects/{slug}/visuals/regenerate")
def api_project_visuals_regenerate(
    slug: str,
    req: RegenerateVisualsRequest | None = None,
) -> dict[str, Any]:
    _validate_slug(slug)
    pdir = PROJECTS_DIR / slug
    if not pdir.exists():
        raise HTTPException(status_code=404, detail="Project not found.")
    payload = req or RegenerateVisualsRequest()
    clean_shot_ids: list[str] | None = None
    if payload.shot_ids:
        cleaned: list[str] = []
        for raw_id in payload.shot_ids:
            sid = (raw_id or "").strip().upper()
            if not sid:
                continue
            if not BEAT_ID_RE.match(sid):
                raise HTTPException(status_code=400, detail=f"Invalid shot_id: {raw_id}")
            if sid not in cleaned:
                cleaned.append(sid)
        clean_shot_ids = cleaned or None
    clean_theme = (payload.theme or "").strip() or None

    def _run(ctx: RunContext) -> dict[str, Any]:
        if clean_shot_ids:
            regen_kwargs: dict[str, Any] = {
                "shot_ids": clean_shot_ids,
                "use_llm": payload.ai,
                "strict_llm": payload.strict_llm,
                "model": payload.model,
                "instruction": payload.instruction,
                "ctx": ctx,
            }
            if clean_theme:
                regen_kwargs["theme"] = clean_theme
            sheet_path = regenerate_flow_shots(slug, **regen_kwargs)
        else:
            pack_kwargs: dict[str, Any] = {
                "use_llm": payload.ai,
                "strict_llm": payload.strict_llm,
                "model": payload.model,
                "ctx": ctx,
            }
            if clean_theme:
                pack_kwargs["theme"] = clean_theme
            sheet_path = generate_flow_pack(slug, **pack_kwargs)
        shots_payload = _read_json_if_exists(project_dir(slug) / "05_visuals" / "flow_shots.json") or {}
        return {
            "ok": True,
            "slug": slug,
            "shot_ids": clean_shot_ids,
            "theme": shots_payload.get("theme"),
            "shot_sheet_path": str(sheet_path),
            "llm_fallback_batches": shots_payload.get("llm_fallback_batches", []),
            "audio_synced": shots_payload.get("audio_synced", False),
            "audit": shots_payload.get("audit"),
        }

    job = job_manager.submit("flow_pack", slug, _run)
    return {"job": job}


@app.post("/api/projects/{slug}/visuals/web-prompt")
def api_project_visuals_web_prompt(
    slug: str,
    req: WebVisualsPromptRequest | None = None,
    theme: str | None = Query(default=None),
) -> dict[str, Any]:
    _validate_slug(slug)
    pdir = PROJECTS_DIR / slug
    if not pdir.exists():
        raise HTTPException(status_code=404, detail=f"Project '{slug}' not found.")
    chosen_theme = (req.theme if req and req.theme else theme) or None
    try:
        return build_gemini_web_visuals_prompt(slug, theme=chosen_theme)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/projects/{slug}/visuals/web-import")
def api_project_visuals_web_import(slug: str, req: WebVisualsImportRequest) -> dict[str, Any]:
    _validate_slug(slug)
    pdir = PROJECTS_DIR / slug
    if not pdir.exists():
        raise HTTPException(status_code=404, detail=f"Project '{slug}' not found.")
    try:
        sheet_path = import_gemini_web_visuals_json(slug, req.raw_json, theme=req.theme)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    shots_payload = _read_json_if_exists(project_dir(slug) / "05_visuals" / "flow_shots.json") or {}
    return {
        "ok": True,
        "slug": slug,
        "theme": shots_payload.get("theme"),
        "shot_sheet_path": str(sheet_path),
        "audit": shots_payload.get("audit"),
    }


@app.put("/api/projects/{slug}/flow-project")
def api_project_set_flow_url(slug: str, req: FlowProjectRequest) -> dict[str, Any]:
    _validate_slug(slug)
    pdir = project_dir(slug)
    state = load_project_state(slug)
    state["flow_project_url"] = req.flow_project_url.strip()
    state["updated_at"] = utc_now()
    (pdir / "pipeline.json").write_text(json.dumps(state, indent=2), encoding="utf-8")
    return {"ok": True, "flow_project_url": state["flow_project_url"]}


@app.post("/api/projects/{slug}/visuals/bulk-attach")
async def api_project_bulk_attach_visuals(
    slug: str,
    files: list[UploadFile] = File(...),
    asset_type: str = Form("still"),
) -> dict[str, Any]:
    _validate_slug(slug)
    if asset_type not in {"still", "video"}:
        raise HTTPException(status_code=400, detail="asset_type must be 'still' or 'video'.")

    pdir = project_dir(slug)
    vis_dir = pdir / "05_visuals"
    vis_dir.mkdir(parents=True, exist_ok=True)
    shots_payload = _read_json_if_exists(vis_dir / "flow_shots.json")
    if shots_payload and shots_payload.get("shots"):
        shot_ids = [sh["shot_id"] for sh in shots_payload["shots"] if sh.get("shot_id")]
    else:
        script_data = _read_json_if_exists(pdir / "03_factcheck" / "verified_script.json") or _read_json_if_exists(
            pdir / "02_script" / "script.json"
        )
        if not script_data:
            raise HTTPException(status_code=404, detail="Missing project script or shot sheet.")
        shot_ids = [b["beat_id"] for b in script_data.get("beats", []) if b.get("beat_id")]

    allowed_exts = {".png", ".jpg", ".jpeg", ".webp"} if asset_type == "still" else {".mp4", ".mov", ".webm"}
    shot_id_lookup = {sid.upper(): sid for sid in shot_ids}
    named_matches: dict[str, UploadFile] = {}
    unnamed: list[UploadFile] = []
    skipped: list[str] = []

    for up in files:
        fname = Path(up.filename or "").name
        ext = Path(fname).suffix.lower()
        if ext not in allowed_exts:
            skipped.append(fname or "unnamed")
            continue
        m = re.search(r"(?:^|[_\-\s])(S\d{2,3})(?:[_\-\s.]|$)", fname, re.IGNORECASE)
        if m and m.group(1).upper() in shot_id_lookup:
            sid = shot_id_lookup[m.group(1).upper()]
            if sid not in named_matches:
                named_matches[sid] = up
                continue
        unnamed.append(up)

    def _has_file(sid: str) -> bool:
        return any((vis_dir / f"{sid}_{asset_type}{ext}").exists() for ext in allowed_exts)

    assignments: list[tuple[str, UploadFile]] = [
        (sid, up) for sid, up in named_matches.items()
    ]
    missing_slots = [sid for sid in shot_ids if sid not in named_matches and not _has_file(sid)]
    unnamed_sorted = sorted(unnamed, key=lambda u: Path(u.filename or "").name.lower())
    for sid, up in zip(missing_slots, unnamed_sorted):
        assignments.append((sid, up))
    for extra_up in unnamed_sorted[len(missing_slots) :]:
        skipped.append(Path(extra_up.filename or "").name or "unnamed")

    attached: list[dict[str, Any]] = []
    for sid, up in assignments:
        orig_name = Path(up.filename or f"{sid}.png").name
        ext = Path(orig_name).suffix.lower()
        for old_ext in allowed_exts:
            old_file = vis_dir / f"{sid}_{asset_type}{old_ext}"
            if old_file.exists():
                old_file.unlink()
        target = vis_dir / f"{sid}_{asset_type}{ext}"
        target.write_bytes(await up.read())
        attached.append(
            {
                "shot_id": sid,
                "source_filename": orig_name,
                "saved_filename": target.name,
                "media_url": f"/api/projects/{slug}/media/05_visuals/{target.name}",
            }
        )

    return {
        "ok": True,
        "attached_count": len(attached),
        "attached": attached,
        "skipped": skipped,
    }


@app.post("/api/projects/{slug}/visuals/{beat_id}")
async def api_project_upload_visual(
    slug: str,
    beat_id: str,
    file: UploadFile = File(...),
    asset_type: str = Form("still"),
    save_to_library: bool = Form(False),
    tags: str = Form(""),
    description: str = Form(""),
) -> dict[str, Any]:
    _validate_slug(slug)
    if not BEAT_ID_RE.match(beat_id):
        raise HTTPException(status_code=400, detail="Invalid beat_id.")
    if asset_type not in {"still", "video"}:
        raise HTTPException(status_code=400, detail="asset_type must be 'still' or 'video'.")

    orig_name = Path(file.filename or "upload.png")
    ext = orig_name.suffix.lower()
    allowed_exts = {".png", ".jpg", ".jpeg", ".webp"} if asset_type == "still" else {".mp4", ".mov", ".webm"}
    if ext not in allowed_exts:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file extension '{ext}' for asset_type '{asset_type}'.",
        )

    vis_dir = project_dir(slug) / "05_visuals"
    vis_dir.mkdir(parents=True, exist_ok=True)

    # Remove older uploads for this beat_id + asset_type with different extensions
    for old_ext in allowed_exts:
        old_file = vis_dir / f"{beat_id}_{asset_type}{old_ext}"
        if old_file.exists():
            old_file.unlink()

    target = vis_dir / f"{beat_id}_{asset_type}{ext}"
    content = await file.read()
    target.write_bytes(content)

    library_entry = None
    if save_to_library:
        tag_list = [t.strip() for t in tags.split(",") if t.strip()] or [beat_id.lower(), asset_type]
        library_entry = register_asset(
            target,
            tags=tag_list,
            description=description or f"{slug} {beat_id}",
            use_embeddings=False,
        )

    return {
        "ok": True,
        "beat_id": beat_id,
        "filename": target.name,
        "media_url": f"/api/projects/{slug}/media/05_visuals/{target.name}",
        "library_entry": library_entry,
    }


@app.post("/api/projects/{slug}/assemble")
def api_project_assemble(slug: str, req: AssembleRequest) -> dict[str, Any]:
    _validate_slug(slug)
    extra: dict[str, Any] = {}
    if req.engine:
        extra["engine"] = req.engine
    if req.captions is not None:
        extra["captions"] = req.captions
    if req.fps is not None:
        extra["fps"] = req.fps
    if req.quality is not None:
        extra["quality"] = req.quality
    if req.include_short is not None:
        extra["include_short"] = req.include_short
    job = job_manager.submit(
        "assemble",
        slug,
        assemble_project,
        slug=slug,
        preview_placeholders=req.preview_placeholders,
        **extra,
    )
    return {"job": job}


@app.get("/api/projects/{slug}/subtitles/clean")
def api_project_clean_subtitles(slug: str, branch: str = Query(default="main")) -> PlainTextResponse:
    _validate_slug(slug)
    if branch not in ("main", "short"):
        raise HTTPException(status_code=400, detail="branch must be 'main' or 'short'.")
    try:
        text = build_clean_subtitle_script(slug, branch=branch)  # type: ignore[arg-type]
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    fname = f"{slug}_{'short_' if branch == 'short' else ''}english_us_subtitles.txt"
    return PlainTextResponse(
        text,
        headers={"Content-Disposition": f'attachment; filename="{fname}"'},
    )


@app.post("/api/projects/{slug}/publish")
def api_project_publish(slug: str, req: PublishRequest) -> dict[str, Any]:
    _validate_slug(slug)
    job = job_manager.submit(
        "publish",
        slug,
        publish_project,
        slug=slug,
        dry_run=req.dry_run,
        privacy=req.privacy,
        thumbnail_mode=req.thumbnail_mode,
    )
    return {"job": job}


# ---------------- Short Branch (~60s) ----------------


@app.get("/api/projects/{slug}/short")
def api_project_short_detail(slug: str) -> dict[str, Any]:
    _validate_slug(slug)
    if not project_dir(slug).exists():
        raise HTTPException(status_code=404, detail=f"Project '{slug}' not found.")
    return {"slug": slug, "short_branch": _build_short_branch_detail(slug)}


@app.post("/api/projects/{slug}/short/script")
def api_project_short_script(slug: str, req: ShortScriptRequest) -> dict[str, Any]:
    _validate_slug(slug)
    job = job_manager.submit(
        "short_script",
        slug,
        generate_short_script,
        slug=slug,
        target_duration_sec=req.target_duration_sec,
        angle=req.angle,
        use_llm=req.ai,
    )
    return {"job": job}


@app.put("/api/projects/{slug}/short/script")
def api_project_short_script_save(slug: str, script: ShortScript) -> dict[str, Any]:
    _validate_slug(slug)
    res = save_short_script(slug, script)
    return {"ok": True, **res}


@app.post("/api/projects/{slug}/short/tts")
def api_project_short_tts(slug: str, req: ShortTTSRequest) -> dict[str, Any]:
    _validate_slug(slug)
    job = job_manager.submit(
        "short_tts",
        slug,
        generate_short_voiceover,
        slug=slug,
        provider=req.provider,
        voice=req.voice,
    )
    return {"job": job}


@app.post("/api/projects/{slug}/short/visuals/generate")
def api_project_short_visuals(slug: str, req: ShortVisualsRequest) -> dict[str, Any]:
    _validate_slug(slug)
    job = job_manager.submit(
        "short_visuals",
        slug,
        generate_short_flow_pack,
        slug=slug,
        theme=req.theme,
        use_llm=req.ai,
        model=req.model,
    )
    return {"job": job}


@app.post("/api/projects/{slug}/short/visuals/{shot_id}")
async def api_project_short_visual_upload(
    slug: str,
    shot_id: str,
    file: UploadFile = File(...),
    asset_type: str = Form("still"),
) -> dict[str, Any]:
    _validate_slug(slug)
    if not BEAT_ID_RE.match(shot_id):
        raise HTTPException(status_code=400, detail="Invalid shot_id.")
    if asset_type not in {"still", "video"}:
        raise HTTPException(status_code=400, detail="asset_type must be 'still' or 'video'.")

    orig_name = Path(file.filename or "upload.png")
    ext = orig_name.suffix.lower()
    allowed_exts = {".png", ".jpg", ".jpeg", ".webp"} if asset_type == "still" else {".mp4", ".mov", ".webm"}
    if ext not in allowed_exts:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file extension '{ext}' for asset_type '{asset_type}'.",
        )

    vis_dir = short_dir(slug) / "03_visuals"
    vis_dir.mkdir(parents=True, exist_ok=True)
    for old_ext in allowed_exts:
        old_file = vis_dir / f"{shot_id}_{asset_type}{old_ext}"
        if old_file.exists():
            old_file.unlink()

    target = vis_dir / f"{shot_id}_{asset_type}{ext}"
    target.write_bytes(await file.read())
    return {
        "ok": True,
        "shot_id": shot_id,
        "filename": target.name,
        "media_url": f"/api/projects/{slug}/media/short/03_visuals/{target.name}",
    }


@app.post("/api/projects/{slug}/short/assemble")
def api_project_short_assemble(slug: str, req: ShortAssembleRequest) -> dict[str, Any]:
    _validate_slug(slug)
    job = job_manager.submit(
        "short_assemble",
        slug,
        assemble_short_branch,
        slug=slug,
        preview_placeholders=req.preview_placeholders,
        engine=req.engine,
        captions=req.captions,
        fps=req.fps,
        quality=req.quality,
        mirror_to_main_render=req.mirror_to_main_render,
    )
    return {"job": job}


@app.get("/api/projects/{slug}/media/{subpath:path}")
def api_project_media(slug: str, subpath: str) -> FileResponse:
    _validate_slug(slug)
    if ".." in Path(subpath).parts:
        raise HTTPException(status_code=403, detail="Path traversal is not allowed.")
    project_root = (PROJECTS_DIR / slug).resolve()
    target = (project_root / subpath).resolve()
    if not target.is_relative_to(project_root):
        raise HTTPException(status_code=403, detail="Access denied.")
    if not target.is_file():
        raise HTTPException(status_code=404, detail="Media file not found.")
    return FileResponse(path=target)


# ---------------- Brand Studio ----------------


@app.get("/api/brand")
def api_brand_get() -> dict[str, Any]:
    style_path = BRAND_DIR / "style_bible.yaml"
    guide_path = BRAND_DIR / "channel_guide.md"
    ing_path = BRAND_DIR / "ingredients" / "README.md"
    music_dir = BRAND_DIR / "audio_pack" / "music"
    music_files = [p.name for p in sorted(music_dir.glob("*")) if p.is_file()] if music_dir.exists() else []
    assets = [
        {k: v for k, v in it.items() if k != "embedding"}
        for it in _load_asset_index()
    ]
    return {
        "style_bible_yaml": style_path.read_text(encoding="utf-8") if style_path.exists() else "",
        "channel_guide_md": guide_path.read_text(encoding="utf-8") if guide_path.exists() else "",
        "ingredients_readme": ing_path.read_text(encoding="utf-8") if ing_path.exists() else "",
        "asset_library": assets,
        "music_files": music_files,
    }


@app.put("/api/brand/style-bible")
def api_brand_update_style(req: TextUpdateRequest) -> dict[str, Any]:
    try:
        parsed = yaml.safe_load(req.content)
        if not isinstance(parsed, dict):
            raise ValueError("Style bible must be a YAML mapping.")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid YAML: {exc}") from exc
    (BRAND_DIR / "style_bible.yaml").write_text(req.content, encoding="utf-8")
    return {"ok": True}


@app.put("/api/brand/channel-guide")
def api_brand_update_guide(req: TextUpdateRequest) -> dict[str, Any]:
    (BRAND_DIR / "channel_guide.md").write_text(req.content, encoding="utf-8")
    return {"ok": True}


@app.post("/api/brand/assets")
async def api_brand_upload_asset(
    file: UploadFile = File(...),
    tags: str = Form(...),
    description: str = Form(...),
) -> dict[str, Any]:
    ASSET_LIB_DIR.mkdir(parents=True, exist_ok=True)
    safe_name = Path(file.filename or "asset.png").name
    dest = ASSET_LIB_DIR / safe_name
    dest.write_bytes(await file.read())
    tag_list = [t.strip() for t in tags.split(",") if t.strip()]
    entry = register_asset(dest, tags=tag_list, description=description, use_embeddings=False)
    return {"ok": True, "asset": {k: v for k, v in entry.items() if k != "embedding"}}


@app.get("/api/brand/assets/{filename}")
def api_brand_asset_file(filename: str) -> FileResponse:
    if ".." in Path(filename).parts or "/" in filename or "\\" in filename:
        raise HTTPException(status_code=403, detail="Invalid filename.")
    root = ASSET_LIB_DIR.resolve()
    target = (root / filename).resolve()
    if not target.is_relative_to(root) or not target.is_file():
        raise HTTPException(status_code=404, detail="Asset not found.")
    return FileResponse(path=target)


@app.get("/api/brand/music/{filename}")
def api_brand_music_file(filename: str) -> FileResponse:
    if ".." in Path(filename).parts or "/" in filename or "\\" in filename:
        raise HTTPException(status_code=403, detail="Invalid filename.")
    root = (BRAND_DIR / "audio_pack" / "music").resolve()
    target = (root / filename).resolve()
    if not target.is_relative_to(root) or not target.is_file():
        raise HTTPException(status_code=404, detail="Music file not found.")
    return FileResponse(path=target)


# ---------------- Jobs ----------------


@app.get("/api/jobs")
def api_jobs_list() -> dict[str, Any]:
    return {"jobs": job_manager.list_recent()}


@app.get("/api/jobs/{job_id}")
def api_job_detail(job_id: str) -> dict[str, Any]:
    job = job_manager.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found.")
    return {"job": job}


@app.post("/api/jobs/{job_id}/cancel")
def api_job_cancel(job_id: str) -> dict[str, Any]:
    job = job_manager.cancel(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found.")
    return {"job": job}


# ---------------- Vox Studio ----------------


def _ensure_d_drive_env() -> None:
    """Lock all temp, cache, and model environment paths to D:."""
    os.environ.setdefault("TEMP", r"D:\hyperframes-tmp")
    os.environ.setdefault("TMP", r"D:\hyperframes-tmp")
    os.environ.setdefault("TMPDIR", r"D:\hyperframes-tmp")
    os.environ.setdefault("HYPERFRAMES_CACHE_DIR", r"D:\hyperframes-cache")
    os.environ.setdefault("HYPERFRAMES_TMP_DIR", r"D:\hyperframes-tmp")
    os.environ.setdefault("HF_HOME", r"D:\hf-cache")
    os.environ.setdefault("U2NET_HOME", r"D:\hf-cache\u2net")


class VoxRunRequest(BaseModel):
    quality: Literal["draft", "standard", "high"] = "standard"
    allow_missing: bool = False
    force: bool = False


class VoxRecutRequest(BaseModel):
    filename: str
    mode: Literal["auto", "isnet", "border_only"] = "auto"


def _build_vox_status(slug: str) -> dict[str, Any]:
    from ..assemble import run_vox_preflight
    from ..choreography import (
        ChoreographyPlan,
        evaluate_plan_assets,
        lint_choreography,
        load_vox_config,
        scan_available_assets,
    )

    _validate_slug(slug)
    pdir = project_dir(slug)
    if not pdir.exists():
        raise HTTPException(status_code=404, detail=f"Project '{slug}' not found.")

    cfg = load_vox_config(slug)
    inventory = scan_available_assets(pdir)
    narr = pdir / "04_audio" / "narration.wav"
    ts_path = pdir / "word_timestamps.json"
    choreo_path = pdir / "05_visuals" / "choreography.json"
    mp4_path = pdir / "06_render" / "final_16x9.mp4"

    narr_ok = narr.exists()
    ts_exists = ts_path.exists()
    ts_fresh = ts_exists and (not narr_ok or ts_path.stat().st_mtime >= narr.stat().st_mtime)
    ts_meta: dict[str, Any] = {"word_count": 0, "duration": 0.0}
    if ts_exists:
        try:
            ts_data = json.loads(ts_path.read_text(encoding="utf-8"))
            ts_meta = {
                "word_count": len(ts_data.get("words") or []),
                "duration": float(ts_data.get("duration") or 0.0),
            }
        except Exception:
            ts_fresh = False

    plan: ChoreographyPlan | None = None
    lint_errors: list[str] = []
    if choreo_path.exists():
        try:
            plan = ChoreographyPlan.model_validate_json(choreo_path.read_text(encoding="utf-8"))
            lint_errors = lint_choreography(plan, cfg, inventory)
        except Exception as exc:
            lint_errors = [f"Invalid choreography.json: {exc}"]

    choreo_ok = plan is not None and len(lint_errors) == 0

    available_items: list[dict[str, Any]] = []
    missing_items: list[dict[str, Any]] = []
    uncut_raw = list(inventory["uncut_raw"])
    if plan is not None:
        eval_res = evaluate_plan_assets(plan, pdir, inventory)
        available_items = eval_res["available"]
        missing_items = eval_res["missing"]
        uncut_raw = eval_res["uncut_raw_files"]

    uncut_raw_items: list[dict[str, Any]] = []
    for raw_name in uncut_raw:
        raw_p = SHARED_PROPS_RAW_DIR / raw_name
        if not raw_p.exists():
            raw_p = pdir / "05_visuals" / "props_raw" / raw_name
        mtime = raw_p.stat().st_mtime if raw_p.exists() else 0.0
        uncut_raw_items.append({
            "filename": raw_name,
            "url": f"/api/vox/shared-asset/props_raw/{raw_name}?t={int(mtime)}",
        })

    cut_items: list[dict[str, Any]] = []
    for cut_name in inventory["props_cut"]:
        cut_p = SHARED_PROPS_CUT_DIR / cut_name
        if not cut_p.exists():
            cut_p = pdir / "05_visuals" / "props_cut" / cut_name
        mtime = cut_p.stat().st_mtime if cut_p.exists() else 0.0
        cut_items.append({
            "filename": cut_name,
            "url": f"/api/vox/shared-asset/props_cut/{cut_name}?t={int(mtime)}",
        })

    assets_ok = (plan is not None) and (len(missing_items) == 0) and (len(uncut_raw) == 0)

    pre = run_vox_preflight(slug, allow_missing=False)
    ready_to_render = bool(pre["ok"])

    mp4_exists = mp4_path.exists()
    mp4_stat = mp4_path.stat() if mp4_exists else None
    mp4_fresh = False
    if mp4_exists and mp4_stat is not None:
        mp4_mtime = mp4_stat.st_mtime
        choreo_mtime = choreo_path.stat().st_mtime if choreo_path.exists() else float("inf")
        narr_mtime = narr.stat().st_mtime if narr_ok else float("inf")
        mp4_fresh = ready_to_render and (mp4_mtime >= choreo_mtime) and (mp4_mtime >= narr_mtime)

    render_status = "PASS" if mp4_fresh else ("STALE" if mp4_exists else "PENDING")

    recent = [
        j for j in job_manager.list_recent(limit=25)
        if j.get("slug") == slug and str(j.get("kind", "")).startswith("vox_")
    ]
    active_job = next((j for j in recent if j.get("status") in {"queued", "running"}), recent[0] if recent else None)

    return {
        "slug": slug,
        "steps": {
            "narration": {"ok": narr_ok, "status": "PASS" if narr_ok else "MISSING"},
            "word_align": {
                "ok": ts_fresh,
                "status": "PASS" if ts_fresh else ("STALE" if ts_exists else "MISSING"),
                **ts_meta,
            },
            "choreograph": {
                "ok": choreo_ok,
                "status": "PASS" if choreo_ok else ("FAIL" if choreo_path.exists() else "MISSING"),
                "scene_count": len(plan.scenes) if plan else 0,
                "lint_errors": lint_errors,
            },
            "assets": {
                "ok": assets_ok,
                "status": "PASS" if assets_ok else "MISSING",
                "available": available_items,
                "missing": missing_items,
                "uncut_raw_files": uncut_raw,
                "uncut_raw_items": uncut_raw_items,
                "cut_items": cut_items,
            },
            "render": {
                "ok": mp4_fresh,
                "status": render_status,
                "size_bytes": mp4_stat.st_size if mp4_stat else 0,
                "mtime": mp4_stat.st_mtime if mp4_stat else 0.0,
                "video_url": f"/api/vox/{slug}/video" if mp4_exists else None,
            },
        },
        "preflight_checks": [{"name": n, "ok": ok, "detail": d} for n, ok, d in pre["checks"]],
        "ready_to_render": ready_to_render,
        "config": cfg.model_dump(),
        "has_override": (pdir / "vox_override.yaml").exists(),
        "active_job": active_job,
    }


@app.get("/api/vox/{slug}/status")
def api_vox_status(slug: str) -> dict[str, Any]:
    return _build_vox_status(slug)


@app.post("/api/vox/{slug}/run/{step}")
def api_vox_run_step(slug: str, step: str, req: VoxRunRequest | None = None) -> dict[str, Any]:
    from ..assemble import run_vox_preflight
    from ..choreography import generate_choreography
    from ..prep_cutouts import process_directory
    from ..word_align import align_audio

    _validate_slug(slug)
    _ensure_d_drive_env()
    pdir = project_dir(slug)
    if not pdir.exists():
        raise HTTPException(status_code=404, detail=f"Project '{slug}' not found.")

    payload = req or VoxRunRequest()
    if step not in {"word-align", "choreograph", "prep-cutouts", "assemble"}:
        raise HTTPException(status_code=400, detail=f"Unknown Vox step: {step}")

    narr = pdir / "04_audio" / "narration.wav"
    ts_path = pdir / "word_timestamps.json"
    if step == "word-align":
        if not narr.exists():
            raise HTTPException(status_code=400, detail="Missing 04_audio/narration.wav. Run TTS first.")

        def _run_wa(ctx: RunContext) -> dict[str, Any]:
            ctx.progress(10, "Running faster-whisper word alignment...")
            res = align_audio(narr, ts_path)
            return {"duration": res["duration"], "words": len(res["words"])}

        return {"job": job_manager.submit("vox_word_align", slug, _run_wa)}

    if step == "choreograph":
        script_exists = (pdir / "03_factcheck" / "verified_script.json").exists() or (pdir / "02_script" / "script.json").exists()
        if not script_exists or not ts_path.exists():
            raise HTTPException(status_code=400, detail="Requires script.json and fresh word_timestamps.json.")

        def _run_ch(ctx: RunContext) -> dict[str, Any]:
            return generate_choreography(slug, ctx=ctx)

        return {"job": job_manager.submit("vox_choreograph", slug, _run_ch)}

    if step == "prep-cutouts":
        SHARED_PROPS_RAW_DIR.mkdir(parents=True, exist_ok=True)
        SHARED_PROPS_CUT_DIR.mkdir(parents=True, exist_ok=True)

        def _run_pc(ctx: RunContext) -> dict[str, Any]:
            ctx.progress(15, "Removing backgrounds with rembg (shared brand/assets/props_raw -> props_cut)...")
            outs = process_directory(SHARED_PROPS_RAW_DIR, SHARED_PROPS_CUT_DIR, force=payload.force)
            return {"processed": len(outs)}

        return {"job": job_manager.submit("vox_prep_cutouts", slug, _run_pc)}

    pre = run_vox_preflight(slug, allow_missing=payload.allow_missing)
    if not pre["ok"]:
        failing = [f"{n}: {d}" for n, ok, d in pre["checks"] if not ok]
        raise HTTPException(status_code=400, detail="Pre-flight gate failed: " + "; ".join(failing))

    def _run_asm(ctx: RunContext) -> dict[str, Any]:
        return assemble_project(
            slug,
            engine="vox",
            quality=payload.quality,
            allow_missing=payload.allow_missing,
            ctx=ctx,
        )

    return {"job": job_manager.submit("vox_assemble", slug, _run_asm)}


@app.post("/api/vox/{slug}/props/recut")
def api_vox_recut_prop(slug: str, req: VoxRecutRequest) -> dict[str, Any]:
    from ..prep_cutouts import cut_single_prop

    _validate_slug(slug)
    _ensure_d_drive_env()
    clean = (req.filename or "").strip()
    if not clean or ".." in clean or "/" in clean or "\\" in clean or Path(clean).name != clean:
        raise HTTPException(status_code=400, detail="Invalid filename (path traversal blocked).")

    stem = Path(clean).stem
    src_path: Path | None = None
    for ext in (".png", ".jpg", ".jpeg", ".webp"):
        cand = SHARED_PROPS_RAW_DIR / f"{stem}{ext}"
        if cand.exists() and cand.is_file():
            src_path = cand
            break
    if src_path is None:
        raise HTTPException(status_code=404, detail=f"Raw prop not found in brand/assets/props_raw/ for stem '{stem}'.")

    dst_path = SHARED_PROPS_CUT_DIR / f"{stem}.png"
    res = cut_single_prop(src_path, dst_path, force=True, mode=req.mode)
    return {
        "ok": True,
        "filename": dst_path.name,
        "method": res["method"],
        "elapsed_sec": res["elapsed_sec"],
        "width": res["width"],
        "height": res["height"],
    }


@app.post("/api/vox/{slug}/upload-asset")
async def api_vox_upload_asset(
    slug: str,
    file: UploadFile = File(...),
    bucket: str = Form(...),
    target_filename: str = Form(...),
) -> dict[str, Any]:
    _validate_slug(slug)
    pdir = project_dir(slug)
    if not pdir.exists():
        raise HTTPException(status_code=404, detail=f"Project '{slug}' not found.")

    clean_name = (target_filename or "").strip()
    if (
        not clean_name
        or ".." in clean_name
        or "/" in clean_name
        or "\\" in clean_name
        or clean_name.startswith(".")
        or Path(clean_name).name != clean_name
    ):
        raise HTTPException(status_code=400, detail="Invalid target_filename (path traversal blocked).")

    bucket_roots = {
        "props_raw": SHARED_PROPS_RAW_DIR.resolve(),
        "props_cut": SHARED_PROPS_CUT_DIR.resolve(),
        "scenes": SHARED_SCENES_DIR.resolve(),
        "hero": SHARED_HERO_DIR.resolve(),
        "brand_sfx": (BRAND_DIR / "sfx").resolve(),
        "brand_audio": (BRAND_DIR / "audio").resolve(),
    }
    if bucket not in bucket_roots:
        raise HTTPException(status_code=400, detail=f"Invalid bucket: {bucket}")

    root = bucket_roots[bucket]
    root.mkdir(parents=True, exist_ok=True)
    dest = (root / clean_name).resolve()
    if not dest.is_relative_to(root):
        raise HTTPException(status_code=403, detail="Access denied.")

    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    dest.write_bytes(content)

    return {"ok": True, "saved_path": str(dest), "status": _build_vox_status(slug)}


@app.post("/api/vox/{slug}/config")
def api_vox_save_config(slug: str, overrides: dict[str, Any]) -> dict[str, Any]:
    from ..choreography import VoxConfig, _deep_merge

    _validate_slug(slug)
    pdir = project_dir(slug)
    if not pdir.exists():
        raise HTTPException(status_code=404, detail=f"Project '{slug}' not found.")

    base_path = BRAND_DIR / "vox_config.yaml"
    base_data = yaml.safe_load(base_path.read_text(encoding="utf-8")) or {} if base_path.exists() else {}
    merged = _deep_merge(base_data, overrides or {})
    try:
        validated = VoxConfig.model_validate(merged)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid VoxConfig override: {exc}") from exc

    ov_path = pdir / "vox_override.yaml"
    ov_path.write_text(yaml.safe_dump(overrides or {}, sort_keys=False), encoding="utf-8")
    return {"ok": True, "config": validated.model_dump(), "has_override": True}


@app.delete("/api/vox/{slug}/config")
def api_vox_reset_config(slug: str) -> dict[str, Any]:
    from ..choreography import load_vox_config

    _validate_slug(slug)
    pdir = project_dir(slug)
    if not pdir.exists():
        raise HTTPException(status_code=404, detail=f"Project '{slug}' not found.")

    ov_path = pdir / "vox_override.yaml"
    ov_path.unlink(missing_ok=True)
    return {"ok": True, "config": load_vox_config(slug).model_dump(), "has_override": False}


@app.get("/api/vox/{slug}/video")
def api_vox_video(slug: str) -> FileResponse:
    _validate_slug(slug)
    mp4 = (project_dir(slug) / "06_render" / "final_16x9.mp4").resolve()
    if not mp4.is_file():
        raise HTTPException(status_code=404, detail="Rendered Vox MP4 not found.")
    return FileResponse(path=mp4, media_type="video/mp4")


@app.get("/api/vox/shared-asset/{bucket}/{filename}")
def api_vox_shared_asset(bucket: str, filename: str) -> FileResponse:
    clean = (filename or "").strip()
    if not clean or ".." in clean or "/" in clean or "\\" in clean or Path(clean).name != clean:
        raise HTTPException(status_code=403, detail="Invalid filename.")
    bucket_map = {
        "props_raw": SHARED_PROPS_RAW_DIR.resolve(),
        "props_cut": SHARED_PROPS_CUT_DIR.resolve(),
        "scenes": SHARED_SCENES_DIR.resolve(),
        "hero": SHARED_HERO_DIR.resolve(),
    }
    if bucket not in bucket_map:
        raise HTTPException(status_code=400, detail=f"Invalid bucket: {bucket}")
    root = bucket_map[bucket]
    target = (root / clean).resolve()
    if not target.is_relative_to(root) or not target.is_file():
        raise HTTPException(status_code=404, detail="Shared asset not found.")
    return FileResponse(path=target, headers={"Cache-Control": "no-store"})


import ctypes
import time


class _MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", ctypes.c_long),
        ("dy", ctypes.c_long),
        ("mouseData", ctypes.c_ulong),
        ("dwFlags", ctypes.c_ulong),
        ("time", ctypes.c_ulong),
        ("dwExtraInfo", ctypes.c_size_t),
    ]


class _KEYBDINPUT(ctypes.Structure):
    _fields_ = [
        ("wVk", ctypes.c_ushort),
        ("wScan", ctypes.c_ushort),
        ("dwFlags", ctypes.c_ulong),
        ("time", ctypes.c_ulong),
        ("dwExtraInfo", ctypes.c_size_t),
    ]


class _HARDWAREINPUT(ctypes.Structure):
    _fields_ = [
        ("uMsg", ctypes.c_ulong),
        ("wParamL", ctypes.c_ushort),
        ("wParamH", ctypes.c_ushort),
    ]


class _INPUT_UNION(ctypes.Union):
    _fields_ = [
        ("mi", _MOUSEINPUT),
        ("ki", _KEYBDINPUT),
        ("hi", _HARDWAREINPUT),
    ]


class _INPUT(ctypes.Structure):
    _fields_ = [
        ("type", ctypes.c_ulong),
        ("union", _INPUT_UNION),
    ]


@app.post("/api/vox/send-enter")
def vox_send_enter() -> dict[str, Any]:
    INPUT_KEYBOARD = 1
    VK_RETURN = 0x0D
    SCAN_RETURN = 0x1C
    KEYEVENTF_KEYUP = 0x0002

    down = _INPUT(type=INPUT_KEYBOARD)
    down.union.ki = _KEYBDINPUT(wVk=VK_RETURN, wScan=SCAN_RETURN, dwFlags=0, time=0, dwExtraInfo=0)

    up = _INPUT(type=INPUT_KEYBOARD)
    up.union.ki = _KEYBDINPUT(wVk=VK_RETURN, wScan=SCAN_RETURN, dwFlags=KEYEVENTF_KEYUP, time=0, dwExtraInfo=0)

    user32 = ctypes.windll.user32
    s1 = user32.SendInput(1, ctypes.byref(down), ctypes.sizeof(_INPUT))
    time.sleep(0.04)
    s2 = user32.SendInput(1, ctypes.byref(up), ctypes.sizeof(_INPUT))
    return {"ok": bool(s1 and s2), "sent": int(s1 + s2)}
