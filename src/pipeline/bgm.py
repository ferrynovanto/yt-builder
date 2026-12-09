"""Background music (BGM) upload, resolution, and FFmpeg/HyperFrames looping."""

from __future__ import annotations

import json
import logging
import shutil
from pathlib import Path
from typing import Any, Literal

from .config import BRAND_DIR, project_dir
from .media import probe_duration, run_ffmpeg
from .progress import NOOP_CTX, RunContext
from .state import reset_project_stages, update_project_state

logger = logging.getLogger(__name__)

AUDIO_EXTS: tuple[str, ...] = (".mp3", ".wav", ".m4a", ".flac")


def _read_json_safe(path: Path) -> Any:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def brand_default_bgm_path() -> Path | None:
    """Return the first channel-wide BGM file in brand/audio_pack/music/, if any."""
    music_dir = BRAND_DIR / "audio_pack" / "music"
    if not music_dir.exists():
        return None
    for ext in AUDIO_EXTS:
        tracks = sorted(music_dir.glob(f"*{ext}"))
        if tracks:
            return tracks[0]
    return None


def project_bgm_path(slug: str, branch: Literal["main", "short"] = "main") -> Path | None:
    """Return the dedicated project or Short BGM file if one exists."""
    pdir = project_dir(slug)
    if branch == "short":
        audio_dir = pdir / "short" / "02_audio"
        stem = "short_bgm"
    else:
        audio_dir = pdir / "04_audio"
        stem = "bgm"
    for ext in AUDIO_EXTS:
        cand = audio_dir / f"{stem}{ext}"
        if cand.exists():
            return cand
    return None


def resolve_bg_music(slug: str | None = None, branch: Literal["main", "short"] = "main") -> Path | None:
    """Resolve active BGM path: short_bgm -> main bgm -> brand/audio_pack/music/."""
    if slug:
        if branch == "short":
            return (
                project_bgm_path(slug, "short")
                or project_bgm_path(slug, "main")
                or brand_default_bgm_path()
            )
        return project_bgm_path(slug, "main") or brand_default_bgm_path()
    return brand_default_bgm_path()


def _meta_path(slug: str, branch: Literal["main", "short"] = "main") -> Path:
    pdir = project_dir(slug)
    if branch == "short":
        return pdir / "short" / "02_audio" / "short_bgm_meta.json"
    return pdir / "04_audio" / "bgm_meta.json"


def describe_project_bgm(slug: str, branch: Literal["main", "short"] = "main") -> dict[str, Any]:
    """Inspect active BGM source, audio URL, and saved metadata for UI."""
    own_path = project_bgm_path(slug, branch)
    main_path = project_bgm_path(slug, "main") if branch == "short" else own_path
    brand_path = brand_default_bgm_path()

    active_source = "none"
    active_path: Path | None = None
    media_url: str | None = None
    meta: dict[str, Any] | None = None

    if own_path is not None:
        active_path = own_path
        active_source = "short" if branch == "short" else "project"
        media_url = (
            f"/api/projects/{slug}/media/short/02_audio/{own_path.name}"
            if branch == "short"
            else f"/api/projects/{slug}/media/04_audio/{own_path.name}"
        )
        meta = _read_json_safe(_meta_path(slug, branch))
    elif branch == "short" and main_path is not None:
        active_path = main_path
        active_source = "project"
        media_url = f"/api/projects/{slug}/media/04_audio/{main_path.name}"
        meta = _read_json_safe(_meta_path(slug, "main"))
    elif brand_path is not None:
        active_path = brand_path
        active_source = "brand"
        media_url = f"/api/brand/music/{brand_path.name}"

    return {
        "branch": branch,
        "active_source": active_source,
        "filename": active_path.name if active_path else None,
        "path": str(active_path) if active_path else None,
        "media_url": media_url,
        "has_own_bgm": own_path is not None,
        "meta": meta if isinstance(meta, dict) else None,
    }


def prepare_looped_bgm(
    src_bgm: Path,
    target_duration_sec: float,
    out_path: Path,
    fade_in_sec: float = 1.2,
    fade_out_sec: float = 2.0,
    ctx: RunContext | None = None,
) -> Path:
    """Loop and smoothly fade src_bgm to match target_duration_sec for HyperFrames playback."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    dur = max(0.5, float(target_duration_sec))
    try:
        src_dur = probe_duration(src_bgm)
    except Exception:
        src_dur = 0.0
    if src_dur <= 0.0:
        shutil.copy2(src_bgm, out_path)
        return out_path

    fade_in = min(fade_in_sec, dur * 0.25)
    fade_out = min(fade_out_sec, dur * 0.35)
    fade_out_start = max(0.0, dur - fade_out)
    af = f"afade=t=in:st=0:d={fade_in:.2f},afade=t=out:st={fade_out_start:.2f}:d={fade_out:.2f}"
    codec_args = (
        ["-c:a", "pcm_s16le", "-ar", "48000"]
        if out_path.suffix.lower() == ".wav"
        else ["-c:a", "libmp3lame", "-q:a", "4", "-ar", "48000"]
    )
    try:
        run_ffmpeg(
            [
                "-stream_loop",
                "-1",
                "-i",
                str(src_bgm),
                "-t",
                f"{dur:.3f}",
                "-af",
                af,
                *codec_args,
                str(out_path),
            ],
            ctx=ctx,
        )
        return out_path
    except Exception as exc:
        logger.warning("Failed to loop BGM via FFmpeg (%s); copying raw track instead.", exc)
        shutil.copy2(src_bgm, out_path)
        return out_path


def save_uploaded_bgm(
    slug: str,
    filename: str,
    data: bytes,
    branch: Literal["main", "short"] = "main",
) -> dict[str, Any]:
    """Save a user-uploaded background music track and mark assembly ready to mix it."""
    ext = Path(filename or "").suffix.lower()
    if ext not in AUDIO_EXTS:
        raise ValueError(f"Unsupported audio format '{ext or 'none'}'. Allowed: {', '.join(AUDIO_EXTS)}")
    if not data:
        raise ValueError("Uploaded audio file is empty.")

    pdir = project_dir(slug)
    if branch == "short":
        audio_dir = pdir / "short" / "02_audio"
        stem = "short_bgm"
        stage_name = "short_bgm"
        stale_stage = "short_assemble"
    else:
        audio_dir = pdir / "04_audio"
        stem = "bgm"
        stage_name = "bgm"
        stale_stage = "assemble"

    audio_dir.mkdir(parents=True, exist_ok=True)
    for old_ext in AUDIO_EXTS:
        old_p = audio_dir / f"{stem}{old_ext}"
        if old_p.exists():
            old_p.unlink()

    out_path = audio_dir / f"{stem}{ext}"
    out_path.write_bytes(data)

    try:
        actual_dur = round(probe_duration(out_path), 2)
    except Exception:
        actual_dur = 0.0

    media_url = (
        f"/api/projects/{slug}/media/short/02_audio/{out_path.name}"
        if branch == "short"
        else f"/api/projects/{slug}/media/04_audio/{out_path.name}"
    )
    meta_payload = {
        "source": "upload",
        "branch": branch,
        "original_filename": Path(filename).name,
        "filename": out_path.name,
        "duration_sec": actual_dur,
        "file": str(out_path),
        "media_url": media_url,
    }
    _meta_path(slug, branch).write_text(json.dumps(meta_payload, indent=2), encoding="utf-8")

    update_project_state(
        slug,
        stage_name,
        "done",
        {
            "source": "upload",
            "original_filename": Path(filename).name,
            "file": str(out_path),
            "duration_sec": actual_dur,
        },
    )
    reset_project_stages(slug, [stale_stage])
    return meta_payload


def delete_project_bgm(
    slug: str,
    branch: Literal["main", "short"] = "main",
) -> dict[str, Any]:
    """Remove a project's or Short's custom BGM track and metadata."""
    pdir = project_dir(slug)
    if branch == "short":
        audio_dir = pdir / "short" / "02_audio"
        stem = "short_bgm"
        stage_name = "short_bgm"
        stale_stage = "short_assemble"
    else:
        audio_dir = pdir / "04_audio"
        stem = "bgm"
        stage_name = "bgm"
        stale_stage = "assemble"

    deleted = False
    for ext in AUDIO_EXTS:
        cand = audio_dir / f"{stem}{ext}"
        if cand.exists():
            cand.unlink()
            deleted = True
    meta_p = _meta_path(slug, branch)
    if meta_p.exists():
        meta_p.unlink()
    reset_project_stages(slug, [stage_name, stale_stage])
    return {"deleted": deleted, "branch": branch}
