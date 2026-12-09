"""Stage 1: TikTok account mirror (@philosophyminis), Transcript Bank, performance scoring & AI enrichment."""

from __future__ import annotations

import json
import math
import re
import sqlite3
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from .config import BANK_DIR, MODEL_FAST_CHAIN, PROJECTS_DIR, default_tiktok_channel_id, default_tiktok_handle
from .gemini_client import embed_text, generate_structured_with_fallback, transcribe_audio
from .progress import NOOP_CTX, JobCancelled, RunContext

DB_PATH = BANK_DIR / "transcript_bank.db"
RAW_DIR = BANK_DIR / "raw"

EXTRA_COLUMNS: dict[str, str] = {
    "comment_count": "INTEGER DEFAULT 0",
    "repost_count": "INTEGER DEFAULT 0",
    "save_count": "INTEGER DEFAULT 0",
    "performance_score": "REAL DEFAULT 0.0",
    "category": "TEXT DEFAULT ''",
    "content_type": "TEXT DEFAULT ''",
    "emotion": "TEXT DEFAULT ''",
    "animation_score": "INTEGER DEFAULT 0",
    "animation_reason": "TEXT DEFAULT ''",
    "themes_json": "TEXT DEFAULT '[]'",
    "thinkers_json": "TEXT DEFAULT '[]'",
    "combo_cluster": "TEXT DEFAULT ''",
    "enriched_at": "TEXT DEFAULT ''",
}


class TranscriptMetadata(BaseModel):
    video_id: str
    category: Literal[
        "Stoicism",
        "Existentialism",
        "Ethics & Virtue",
        "Psychology & Bias",
        "Epistemology & Logic",
        "Political Philosophy",
        "Eastern Philosophy",
        "Love & Relationships",
        "History of Ideas",
    ]
    content_type: Literal[
        "Concept Breakdown",
        "Thinker Story",
        "Thought Experiment",
        "Psychological Trap",
        "Quote Debunk",
        "Life Advice",
    ]
    emotion: Literal[
        "Curiosity",
        "Calm",
        "Awe",
        "Vindication",
        "Urgency",
        "Melancholy",
        "Empowerment",
        "Unease",
    ]
    animation_score: int = Field(
        ge=1,
        le=10,
        description="1-10 suitability for tactile paper cut-out / collage animation (concrete metaphors, scenes, historical props score highest)",
    )
    animation_reason: str = Field(description="1-sentence visual reason why it animates well or poorly in paper collage")
    themes: list[str] = Field(min_length=2, max_length=5, description="2-5 concise lowercase topic tags")
    thinkers: list[str] = Field(default_factory=list, description="Philosophers, psychologists, or figures mentioned")
    combo_cluster: str = Field(
        description="Short 2-4 word thematic cluster name so related videos can be combined into an 8-minute essay"
    )


class EnrichmentBatch(BaseModel):
    items: list[TranscriptMetadata]


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def compute_performance_score(
    views: int,
    likes: int = 0,
    comments: int = 0,
    reposts: int = 0,
    saves: int = 0,
) -> float:
    """Compute a 0-100 TikTok performance score combining reach (views) and weighted engagement."""
    v = max(1, int(views or 0))
    views_pts = min(65.0, max(0.0, (math.log10(v) - 2.5) * 18.0))
    weighted_rate = (
        max(0, int(likes or 0))
        + max(0, int(saves or 0)) * 2
        + max(0, int(comments or 0)) * 3
        + max(0, int(reposts or 0)) * 2
    ) / v
    eng_pts = min(35.0, max(0.0, weighted_rate * 220.0))
    return round(views_pts + eng_pts, 1)


def get_conn(db_path: Path | None = None) -> sqlite3.Connection:
    target = db_path or DB_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(target))
    conn.row_factory = sqlite3.Row
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS tiktok_videos (
            video_id TEXT PRIMARY KEY,
            handle TEXT NOT NULL,
            url TEXT NOT NULL,
            title TEXT,
            caption TEXT,
            upload_date TEXT,
            duration_sec REAL,
            view_count INTEGER,
            like_count INTEGER,
            audio_path TEXT,
            transcript TEXT,
            transcriber TEXT,
            embedding_json TEXT,
            status TEXT NOT NULL DEFAULT 'synced',
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        )
        """
    )
    existing_cols = {
        r["name"] for r in conn.execute("PRAGMA table_info(tiktok_videos)").fetchall()
    }
    for col, col_def in EXTRA_COLUMNS.items():
        if col not in existing_cols:
            conn.execute(f"ALTER TABLE tiktok_videos ADD COLUMN {col} {col_def}")
    repair_truncated_titles(conn)
    conn.commit()
    return conn


def _derive_clean_title(
    raw_title: str,
    caption: str = "",
    transcript: str = "",
    fallback: str = "",
) -> str:
    """Recover a complete sentence title when yt-dlp truncates TikTok metadata mid-word with '...'."""
    clean_raw = re.sub(r"\s+", " ", (raw_title or "").strip())
    if clean_raw and not clean_raw.endswith(("...", "…")):
        return clean_raw

    for source in (caption, transcript):
        cleaned = re.sub(r"(?:^|\s)#[^\s#]+", " ", source or "")
        cleaned = re.sub(r"\s+", " ", cleaned).strip()
        if not cleaned:
            continue
        sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", cleaned) if s.strip()]
        if sents:
            candidate = sents[0]
            if len(candidate) < 55 and len(sents) > 1 and len(candidate) + 1 + len(sents[1]) <= 150:
                candidate = f"{candidate} {sents[1]}"
        else:
            candidate = cleaned
        if len(candidate) > 160:
            candidate = candidate[:160].rsplit(" ", 1)[0].rstrip(",;:-")
        if candidate and candidate != clean_raw:
            return candidate

    return clean_raw or fallback


def repair_truncated_titles(conn: sqlite3.Connection) -> int:
    """Backfill existing SQLite rows whose titles were cut off mid-word with '...'."""
    rows = conn.execute(
        "SELECT video_id, title, caption, transcript FROM tiktok_videos "
        "WHERE title IS NULL OR TRIM(title) = '' OR title LIKE '%...' OR title LIKE '%…'"
    ).fetchall()
    updated = 0
    for r in rows:
        cur_title = str(r["title"] or "")
        fixed = _derive_clean_title(
            cur_title,
            caption=str(r["caption"] or ""),
            transcript=str(r["transcript"] or ""),
            fallback=str(r["video_id"]),
        )
        if fixed and fixed != cur_title:
            conn.execute(
                "UPDATE tiktok_videos SET title = ? WHERE video_id = ?",
                (fixed, r["video_id"]),
            )
            updated += 1
    if updated:
        conn.commit()
    return updated


def _ytdlp_cmd() -> list[str]:
    """Use yt-dlp inside current Python env if available, else global binary."""
    venv_ytdlp = Path(sys.executable).with_name("yt-dlp.exe")
    if venv_ytdlp.exists():
        return [str(venv_ytdlp)]
    return [sys.executable, "-m", "yt_dlp"]


def _clean_subtitle_file(sub_path: Path) -> str:
    """Extract clean plain text from .vtt or .srt subtitle files."""
    raw = sub_path.read_text(encoding="utf-8", errors="replace")
    lines: list[str] = []
    seen: set[str] = set()
    for line in raw.splitlines():
        s = line.strip()
        if not s or s == "WEBVTT" or s.startswith(("Kind:", "Language:", "NOTE")):
            continue
        if re.match(r"^\d+$", s) or "-->" in s:
            continue
        s = re.sub(r"<[^>]+>", "", s).strip()
        if s and s not in seen:
            seen.add(s)
            lines.append(s)
    return " ".join(lines).strip()


def _transcribe_local_whisper(audio_path: Path) -> str:
    try:
        from faster_whisper import WhisperModel  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "faster-whisper is not installed in this Python environment. "
            "Use --transcriber auto or --transcriber gemini."
        ) from exc
    model = WhisperModel("small", device="auto", compute_type="int8")
    segments, _ = model.transcribe(str(audio_path), vad_filter=True)
    return " ".join(seg.text.strip() for seg in segments).strip()


def _export_transcript_md(row: dict[str, Any], raw_dir: Path | None = None) -> Path:
    out_dir = (raw_dir or RAW_DIR) / row["video_id"]
    out_dir.mkdir(parents=True, exist_ok=True)
    md_path = out_dir / "transcript.md"
    content = (
        f"# {row.get('title') or row['video_id']}\n\n"
        f"- **Video ID:** `{row['video_id']}`\n"
        f"- **Handle:** `{row['handle']}`\n"
        f"- **URL:** {row['url']}\n"
        f"- **Upload Date:** {row.get('upload_date') or 'unknown'}\n"
        f"- **Duration:** {row.get('duration_sec') or 0:.1f}s\n"
        f"- **Views / Likes:** {row.get('view_count') or 0} / {row.get('like_count') or 0}\n"
        f"- **Transcriber:** `{row.get('transcriber') or 'unknown'}`\n"
        f"- **Status:** `{row.get('status')}`\n\n"
        f"## Caption\n\n{row.get('caption') or '_None_'}\n\n"
        f"## Transcript\n\n{row.get('transcript') or '_Pending_'}\n"
    )
    md_path.write_text(content, encoding="utf-8")
    return md_path


def build_profile_target(handle: str, channel_id: str | None = None) -> tuple[str, str]:
    """Return (normalized_handle, yt-dlp target URL/extractor string)."""
    raw = handle.strip()
    if raw.startswith("tiktokuser:"):
        return raw, raw
    normalized = raw if raw.startswith("@") else f"@{raw}"
    resolved_cid = (channel_id or "").strip()
    if not resolved_cid and normalized.lower() == default_tiktok_handle().lower():
        resolved_cid = default_tiktok_channel_id()
    if resolved_cid:
        return normalized, f"tiktokuser:{resolved_cid}"
    return normalized, f"https://www.tiktok.com/{normalized}"


def _run_interruptible(cmd: list[str], ctx: RunContext) -> subprocess.CompletedProcess[str]:
    ctx.check_cancelled()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    ctx.register_process(proc)
    try:
        while proc.poll() is None:
            if ctx.is_cancelled():
                proc.terminate()
                raise JobCancelled("Stopped by user")
            ctx.sleep(0.2)
        stdout, stderr = proc.communicate()
        if ctx.is_cancelled():
            raise JobCancelled("Stopped by user")
        return subprocess.CompletedProcess(cmd, proc.returncode, stdout or "", stderr or "")
    finally:
        ctx.unregister_process(proc)


def discover_profile_videos(
    handle: str,
    limit: int = 0,
    cookies_path: Path | None = None,
    channel_id: str | None = None,
    ctx: RunContext | None = None,
) -> list[dict[str, Any]]:
    """List TikTok entries from a profile using yt-dlp --flat-playlist (limit=0 scans all)."""
    run_ctx = ctx or NOOP_CTX
    _, profile_target = build_profile_target(handle, channel_id=channel_id)
    cmd = [
        *_ytdlp_cmd(),
        "--flat-playlist",
        "--dump-json",
        "--no-warnings",
    ]
    if limit and limit > 0:
        cmd.extend(["--playlist-end", str(limit)])
    if cookies_path:
        cmd.extend(["--cookies", str(cookies_path)])
    cmd.append(profile_target)

    proc = _run_interruptible(cmd, run_ctx)
    if proc.returncode != 0 and not proc.stdout.strip():
        raise RuntimeError(
            f"yt-dlp failed listing {profile_target}. "
            f"If TikTok blocked scraping, export browser cookies to cookies.txt and pass --cookies cookies.txt.\n"
            f"Details: {proc.stderr.strip()}"
        )

    items: list[dict[str, Any]] = []
    for line in proc.stdout.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            items.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return items


def sync_account(
    handle: str | None = None,
    limit: int = 50,
    cookies_path: Path | None = None,
    transcriber: str = "auto",
    db_path: Path | None = None,
    channel_id: str | None = None,
    compute_embeddings: bool = False,
    raw_dir: Path | None = None,
    max_api_transcribe: int = 20,
    ctx: RunContext | None = None,
) -> dict[str, Any]:
    """Incrementally mirror TikTok videos without double-transcribing existing transcripts."""
    run_ctx = ctx or NOOP_CTX
    run_ctx.progress(5, f"Discovering videos for {handle or default_tiktok_handle()}...")
    target_handle, _ = build_profile_target(handle or default_tiktok_handle(), channel_id=channel_id)
    target_raw_dir = raw_dir or RAW_DIR

    conn = get_conn(db_path)
    entries = discover_profile_videos(
        target_handle, limit=limit, cookies_path=cookies_path, channel_id=channel_id, ctx=run_ctx
    )

    transcribed_ids = {
        r["video_id"]
        for r in conn.execute(
            "SELECT video_id FROM tiktok_videos WHERE transcript IS NOT NULL AND TRIM(transcript) != ''"
        ).fetchall()
    }
    seen_this_run: set[str] = set()

    added = 0
    skipped = 0
    refreshed_stats = 0
    deferred_api_quota = 0
    api_transcribe_used = 0
    errors: list[str] = []
    total_entries = max(1, len(entries))

    for idx, entry in enumerate(entries, start=1):
        run_ctx.check_cancelled()
        pct = 10 + (85.0 * idx / total_entries)
        if idx == 1 or idx % 5 == 0 or idx == len(entries):
            run_ctx.progress(pct, f"Syncing {idx}/{len(entries)} videos ({added} added, {skipped} skipped)...")

        vid = str(entry.get("id") or "").strip()
        if not vid or vid in seen_this_run:
            continue
        seen_this_run.add(vid)

        views = int(entry.get("view_count") or 0)
        likes = int(entry.get("like_count") or 0)
        comments = int(entry.get("comment_count") or 0)
        reposts = int(entry.get("repost_count") or 0)
        saves = int(entry.get("save_count") or 0)
        perf = compute_performance_score(views, likes, comments, reposts, saves)

        # Never re-download or re-transcribe videos that already have a transcript
        if vid in transcribed_ids:
            conn.execute(
                """
                UPDATE tiktok_videos
                SET view_count = CASE WHEN ? > 0 THEN ? ELSE view_count END,
                    like_count = CASE WHEN ? > 0 THEN ? ELSE like_count END,
                    comment_count = CASE WHEN ? > 0 THEN ? ELSE comment_count END,
                    repost_count = CASE WHEN ? > 0 THEN ? ELSE repost_count END,
                    save_count = CASE WHEN ? > 0 THEN ? ELSE save_count END,
                    performance_score = ?,
                    updated_at = ?
                WHERE video_id = ?
                """,
                (
                    views, views,
                    likes, likes,
                    comments, comments,
                    reposts, reposts,
                    saves, saves,
                    perf,
                    _utc_now(),
                    vid,
                ),
            )
            skipped += 1
            refreshed_stats += 1
            continue

        video_url = entry.get("webpage_url") or entry.get("url") or f"https://www.tiktok.com/{target_handle}/video/{vid}"
        desc = (entry.get("description") or "").strip()
        out_dir = target_raw_dir / vid
        out_dir.mkdir(parents=True, exist_ok=True)

        info: dict[str, Any] = {}
        audio_path = ""
        transcript = ""
        used_transcriber = "none"

        # Fast path: creator already placed full spoken essay/script in TikTok description
        if transcriber in {"auto", "description"} and len(desc.split()) >= 80:
            transcript = desc
            used_transcriber = "tiktok_description"
        elif transcriber != "description":
            # If we are already out of API transcribe budget and would need Gemini, defer cleanly
            if transcriber == "gemini" and api_transcribe_used >= max_api_transcribe:
                deferred_api_quota += 1
            else:
                dl_cmd = [
                    *_ytdlp_cmd(),
                    "--write-info-json",
                    "--write-subs",
                    "--write-auto-subs",
                    "--sub-langs",
                    "en.*,eng.*",
                    "-x",
                    "--audio-format",
                    "mp3",
                    "-o",
                    str(out_dir / "%(id)s.%(ext)s"),
                    "--no-warnings",
                ]
                if cookies_path:
                    dl_cmd.extend(["--cookies", str(cookies_path)])
                dl_cmd.append(video_url)

                proc = _run_interruptible(dl_cmd, run_ctx)
                if proc.returncode != 0:
                    errors.append(f"{vid}: download failed ({proc.stderr.strip()[:200]})")
                    continue

                info_files = list(out_dir.glob("*.info.json"))
                if info_files:
                    info = json.loads(info_files[0].read_text(encoding="utf-8"))

                audio_files = list(out_dir.glob("*.mp3")) + list(out_dir.glob("*.m4a"))
                audio_path = str(audio_files[0]) if audio_files else ""

                sub_files = list(out_dir.glob("*.vtt")) + list(out_dir.glob("*.srt"))
                if transcriber in {"auto", "captions"} and sub_files:
                    transcript = _clean_subtitle_file(sub_files[0])
                    if transcript:
                        used_transcriber = "tiktok_captions"

                if not transcript and audio_path:
                    if transcriber == "whisper":
                        transcript = _transcribe_local_whisper(Path(audio_path))
                        used_transcriber = "faster_whisper"
                    elif transcriber in {"auto", "gemini"}:
                        if api_transcribe_used >= max_api_transcribe:
                            deferred_api_quota += 1
                        else:
                            try:
                                transcript = transcribe_audio(Path(audio_path), ctx=run_ctx)
                                used_transcriber = "gemini-3.5-transcribe"
                                api_transcribe_used += 1
                            except JobCancelled:
                                raise
                            except Exception as exc:
                                errors.append(f"{vid}: transcription failed ({exc})")

        final_views = int(info.get("view_count") or views)
        final_likes = int(info.get("like_count") or likes)
        final_comments = int(info.get("comment_count") or comments)
        final_reposts = int(info.get("repost_count") or reposts)
        final_saves = int(info.get("save_count") or saves)
        final_perf = compute_performance_score(
            final_views, final_likes, final_comments, final_reposts, final_saves
        )

        emb_json = None
        if compute_embeddings and transcript:
            try:
                vec = embed_text(transcript[:4000])
                emb_json = json.dumps(vec)
            except Exception:
                emb_json = None

        now = _utc_now()
        status = "transcribed" if transcript else "synced"
        raw_title = str(info.get("title") or entry.get("title") or vid)
        raw_caption = str(info.get("description") or desc or "")
        row_data = {
            "video_id": vid,
            "handle": target_handle,
            "url": info.get("webpage_url") or video_url,
            "title": _derive_clean_title(raw_title, caption=raw_caption, transcript=transcript, fallback=vid),
            "caption": raw_caption,
            "upload_date": info.get("upload_date") or entry.get("upload_date") or "",
            "duration_sec": float(info.get("duration") or entry.get("duration") or 0.0),
            "view_count": final_views,
            "like_count": final_likes,
            "comment_count": final_comments,
            "repost_count": final_reposts,
            "save_count": final_saves,
            "performance_score": final_perf,
            "audio_path": audio_path,
            "transcript": transcript,
            "transcriber": used_transcriber,
            "embedding_json": emb_json,
            "status": status,
            "created_at": now,
            "updated_at": now,
        }
        upsert_video(conn, row_data)
        _export_transcript_md(row_data, raw_dir=target_raw_dir)
        if transcript:
            transcribed_ids.add(vid)
        added += 1

    conn.commit()
    conn.close()
    run_ctx.progress(100, f"Sync complete ({added} added, {skipped} skipped)")
    return {
        "handle": target_handle,
        "discovered": len(entries),
        "added": added,
        "skipped": skipped,
        "refreshed_stats": refreshed_stats,
        "api_transcribe_used": api_transcribe_used,
        "deferred_api_quota": deferred_api_quota,
        "errors": errors,
    }


def upsert_video(conn: sqlite3.Connection, row: dict[str, Any]) -> None:
    defaults = {
        "comment_count": 0,
        "repost_count": 0,
        "save_count": 0,
        "performance_score": compute_performance_score(
            row.get("view_count") or 0,
            row.get("like_count") or 0,
            row.get("comment_count") or 0,
            row.get("repost_count") or 0,
            row.get("save_count") or 0,
        ),
    }
    payload = {**defaults, **row}
    conn.execute(
        """
        INSERT INTO tiktok_videos (
            video_id, handle, url, title, caption, upload_date, duration_sec,
            view_count, like_count, comment_count, repost_count, save_count,
            performance_score, audio_path, transcript, transcriber,
            embedding_json, status, created_at, updated_at
        ) VALUES (
            :video_id, :handle, :url, :title, :caption, :upload_date, :duration_sec,
            :view_count, :like_count, :comment_count, :repost_count, :save_count,
            :performance_score, :audio_path, :transcript, :transcriber,
            :embedding_json, :status, :created_at, :updated_at
        )
        ON CONFLICT(video_id) DO UPDATE SET
            title = excluded.title,
            caption = excluded.caption,
            view_count = excluded.view_count,
            like_count = excluded.like_count,
            comment_count = excluded.comment_count,
            repost_count = excluded.repost_count,
            save_count = excluded.save_count,
            performance_score = excluded.performance_score,
            audio_path = CASE WHEN excluded.audio_path != '' THEN excluded.audio_path ELSE tiktok_videos.audio_path END,
            transcript = CASE WHEN excluded.transcript != '' THEN excluded.transcript ELSE tiktok_videos.transcript END,
            transcriber = CASE WHEN excluded.transcript != '' THEN excluded.transcriber ELSE tiktok_videos.transcriber END,
            embedding_json = COALESCE(excluded.embedding_json, tiktok_videos.embedding_json),
            status = CASE WHEN tiktok_videos.status IN ('expanded', 'fact_checked') THEN tiktok_videos.status ELSE excluded.status END,
            updated_at = excluded.updated_at
        """,
        payload,
    )
    conn.commit()


def add_manual_transcript(
    video_id: str,
    title: str,
    transcript: str,
    handle: str | None = None,
    url: str = "",
    caption: str = "",
    use_embeddings: bool = True,
    db_path: Path | None = None,
) -> dict[str, Any]:
    """Insert or update a manual transcript entry."""
    target_handle = handle or default_tiktok_handle()
    now = _utc_now()
    emb_json = None
    if use_embeddings and transcript.strip():
        try:
            emb_json = json.dumps(embed_text(transcript[:4000]))
        except Exception:
            emb_json = None

    row = {
        "video_id": video_id,
        "handle": target_handle,
        "url": url or f"https://www.tiktok.com/{target_handle}/video/{video_id}",
        "title": title,
        "caption": caption,
        "upload_date": datetime.now(timezone.utc).strftime("%Y%m%d"),
        "duration_sec": 60.0,
        "view_count": 0,
        "like_count": 0,
        "comment_count": 0,
        "repost_count": 0,
        "save_count": 0,
        "performance_score": 0.0,
        "audio_path": "",
        "transcript": transcript.strip(),
        "transcriber": "manual",
        "embedding_json": emb_json,
        "status": "transcribed",
        "created_at": now,
        "updated_at": now,
    }
    conn = get_conn(db_path)
    upsert_video(conn, row)
    conn.close()
    _export_transcript_md(row)
    return row


def enrich_bank(
    limit: int = 60,
    force: bool = False,
    db_path: Path | None = None,
    ctx: RunContext | None = None,
) -> dict[str, Any]:
    """Batch-classify transcripts with category, type, emotion, 1-10 animation score, and combo clusters."""
    run_ctx = ctx or NOOP_CTX
    run_ctx.progress(5, "Loading unscored transcripts...")
    conn = get_conn(db_path)
    where = "WHERE transcript IS NOT NULL AND TRIM(transcript) != ''"
    if not force:
        where += " AND (enriched_at IS NULL OR enriched_at = '')"
    sql = f"SELECT * FROM tiktok_videos {where} ORDER BY view_count DESC, upload_date DESC"
    if limit and limit > 0:
        sql += f" LIMIT {int(limit)}"
    rows = [dict(r) for r in conn.execute(sql).fetchall()]

    existing_clusters = [
        r["combo_cluster"]
        for r in conn.execute(
            "SELECT DISTINCT combo_cluster FROM tiktok_videos WHERE combo_cluster IS NOT NULL AND combo_cluster != ''"
        ).fetchall()
    ]

    enriched = 0
    errors: list[str] = []
    batch_size = 15
    total_batches = max(1, math.ceil(len(rows) / batch_size))

    for i in range(0, len(rows), batch_size):
        run_ctx.check_cancelled()
        batch_num = i // batch_size + 1
        pct = 10 + (85.0 * (batch_num - 1) / total_batches)
        run_ctx.progress(pct, f"Ranking batch {batch_num}/{total_batches} ({enriched}/{len(rows)} scored)...")
        batch = rows[i : i + batch_size]
        payload = [
            {
                "video_id": r["video_id"],
                "title": r.get("title") or "",
                "transcript": (r.get("transcript") or "")[:1800],
            }
            for r in batch
        ]
        try:
            res, _ = generate_structured_with_fallback(
                models=MODEL_FAST_CHAIN,
                system_instruction=(
                    "You are curating a philosophy YouTube channel using tactile paper cut-out & collage animation. "
                    "For each transcript, classify category, content_type, primary emotion, 1-10 animation_score "
                    "(how visually concrete, metaphorical, and rewarding it is to animate in paper cut-out style), "
                    "themes, thinkers, and a short combo_cluster name (2-4 words) so related videos can be combined "
                    "into an 8-minute YouTube essay. Reuse an existing cluster name below when the topic fits.\n"
                    f"Existing combo clusters: {', '.join(existing_clusters[:40]) or 'None yet'}"
                ),
                prompt=json.dumps(payload, indent=2),
                schema_cls=EnrichmentBatch,
                stage="default",
                ctx=run_ctx,
                progress_pct=int(pct),
            )
            by_id = {m.video_id: m for m in res.items}
            now = _utc_now()
            for r in batch:
                meta = by_id.get(r["video_id"])
                if not meta:
                    continue
                perf = compute_performance_score(
                    r.get("view_count") or 0,
                    r.get("like_count") or 0,
                    r.get("comment_count") or 0,
                    r.get("repost_count") or 0,
                    r.get("save_count") or 0,
                )
                conn.execute(
                    """
                    UPDATE tiktok_videos
                    SET category = ?,
                        content_type = ?,
                        emotion = ?,
                        animation_score = ?,
                        animation_reason = ?,
                        themes_json = ?,
                        thinkers_json = ?,
                        combo_cluster = ?,
                        performance_score = ?,
                        enriched_at = ?,
                        updated_at = ?
                    WHERE video_id = ?
                    """,
                    (
                        meta.category,
                        meta.content_type,
                        meta.emotion,
                        int(meta.animation_score),
                        meta.animation_reason,
                        json.dumps([t.lower().strip() for t in meta.themes]),
                        json.dumps(meta.thinkers),
                        meta.combo_cluster.strip(),
                        perf,
                        now,
                        now,
                        r["video_id"],
                    ),
                )
                if meta.combo_cluster.strip() and meta.combo_cluster.strip() not in existing_clusters:
                    existing_clusters.append(meta.combo_cluster.strip())
                enriched += 1
            conn.commit()
        except JobCancelled:
            raise
        except Exception as exc:
            errors.append(f"Batch {i // batch_size + 1}: {exc}")

    conn.close()
    run_ctx.progress(100, f"Ranked {enriched} transcripts")
    return {"targeted": len(rows), "enriched": enriched, "errors": errors}


_STAGE_PRIORITY: tuple[str, ...] = (
    "publish",
    "short_assemble",
    "assemble",
    "flow_pack",
    "tts",
    "factcheck",
    "expand",
)


def _read_json_safe(path: Path) -> Any:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def map_video_ids_to_projects(projects_dir: Path | None = None) -> dict[str, list[dict[str, Any]]]:
    """Scan projects directory and map each source video_id to active project summaries."""
    root = projects_dir or PROJECTS_DIR
    if not root.exists():
        return {}

    mapping: dict[str, list[dict[str, Any]]] = {}
    for p in sorted(root.iterdir()):
        if not p.is_dir() or p.name.startswith("."):
            continue

        video_ids: list[str] = []
        seen_vids: set[str] = set()

        def _add_vid(raw_vid: Any) -> None:
            v = str(raw_vid or "").strip()
            if v and v not in seen_vids:
                seen_vids.add(v)
                video_ids.append(v)

        sources = _read_json_safe(p / "01_source" / "source.json")
        if isinstance(sources, list):
            for item in sources:
                if isinstance(item, dict):
                    _add_vid(item.get("video_id"))

        verified_script = _read_json_safe(p / "03_factcheck" / "verified_script.json")
        raw_script = _read_json_safe(p / "02_script" / "script.json")
        for sc in (verified_script, raw_script):
            if isinstance(sc, dict):
                for vid in sc.get("source_video_ids") or []:
                    _add_vid(vid)

        pipeline_state = _read_json_safe(p / "pipeline.json")
        stages = pipeline_state.get("stages") or {} if isinstance(pipeline_state, dict) else {}
        expand_stage = stages.get("expand") or {}
        if isinstance(expand_stage, dict):
            for vid in expand_stage.get("source_video_ids") or []:
                _add_vid(vid)

        if not video_ids:
            continue

        working_title = (
            (verified_script.get("working_title") if isinstance(verified_script, dict) else None)
            or (raw_script.get("working_title") if isinstance(raw_script, dict) else None)
            or (expand_stage.get("working_title") if isinstance(expand_stage, dict) else None)
            or p.name
        )
        updated_at = str(pipeline_state.get("updated_at") or "") if isinstance(pipeline_state, dict) else ""

        latest_stage = "draft"
        for st_name in _STAGE_PRIORITY:
            st_info = stages.get(st_name)
            if isinstance(st_info, dict) and st_info.get("status") in {"done", "uploaded"}:
                latest_stage = st_name
                break

        summary = {
            "slug": p.name,
            "working_title": str(working_title),
            "updated_at": updated_at,
            "latest_stage": latest_stage,
        }
        for vid in video_ids:
            mapping.setdefault(vid, []).append(dict(summary))

    for vid, projs in mapping.items():
        projs.sort(key=lambda item: item.get("updated_at") or "", reverse=True)
    return mapping


def _row_to_ui_dict(
    row: sqlite3.Row | dict[str, Any],
    active_projects_map: dict[str, list[dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    d = dict(row)
    d.pop("embedding_json", None)
    try:
        d["themes"] = json.loads(d.pop("themes_json", "[]") or "[]")
    except Exception:
        d["themes"] = []
    try:
        d["thinkers"] = json.loads(d.pop("thinkers_json", "[]") or "[]")
    except Exception:
        d["thinkers"] = []
    if not d.get("performance_score") and (d.get("view_count") or 0) > 0:
        d["performance_score"] = compute_performance_score(
            d.get("view_count") or 0,
            d.get("like_count") or 0,
            d.get("comment_count") or 0,
            d.get("repost_count") or 0,
            d.get("save_count") or 0,
        )
    d["title"] = _derive_clean_title(
        str(d.get("title") or ""),
        caption=str(d.get("caption") or ""),
        transcript=str(d.get("transcript") or ""),
        fallback=str(d.get("video_id") or ""),
    )
    active_projects = list((active_projects_map or {}).get(str(d.get("video_id") or ""), []))
    d["active_projects"] = active_projects
    d["has_active_project"] = bool(active_projects)
    return d


def query_bank(
    q: str | None = None,
    status: str | None = None,
    category: str | None = None,
    content_type: str | None = None,
    emotion: str | None = None,
    cluster: str | None = None,
    has_project: str | None = None,
    sort_by: str = "performance",
    page: int = 1,
    page_size: int = 20,
    db_path: Path | None = None,
    projects_dir: Path | None = None,
) -> dict[str, Any]:
    """Paginated, filtered, and sorted query over the Transcript Bank."""
    active_map = map_video_ids_to_projects(projects_dir)
    safe_page_size = max(1, min(200, int(page_size)))
    if has_project == "active" and not active_map:
        return {
            "items": [],
            "total": 0,
            "page": 1,
            "page_size": safe_page_size,
            "total_pages": 1,
        }

    conn = get_conn(db_path)
    clauses: list[str] = []
    params: list[Any] = []

    if q and q.strip():
        like_q = f"%{q.strip()}%"
        clauses.append(
            "(title LIKE ? OR transcript LIKE ? OR themes_json LIKE ? OR thinkers_json LIKE ? OR combo_cluster LIKE ?)"
        )
        params.extend([like_q, like_q, like_q, like_q, like_q])
    if status:
        clauses.append("status = ?")
        params.append(status)
    if category:
        clauses.append("category = ?")
        params.append(category)
    if content_type:
        clauses.append("content_type = ?")
        params.append(content_type)
    if emotion:
        clauses.append("emotion = ?")
        params.append(emotion)
    if cluster:
        clauses.append("combo_cluster = ?")
        params.append(cluster)
    if has_project == "active" and active_map:
        active_ids = sorted(active_map.keys())
        placeholders = ", ".join("?" for _ in active_ids)
        clauses.append(f"video_id IN ({placeholders})")
        params.extend(active_ids)
    elif has_project == "unused" and active_map:
        active_ids = sorted(active_map.keys())
        placeholders = ", ".join("?" for _ in active_ids)
        clauses.append(f"video_id NOT IN ({placeholders})")
        params.extend(active_ids)

    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    order_map = {
        "performance": "performance_score DESC, view_count DESC, upload_date DESC",
        "views": "view_count DESC, like_count DESC",
        "likes": "like_count DESC, view_count DESC",
        "animation": "animation_score DESC, performance_score DESC",
        "newest": "upload_date DESC, created_at DESC",
        "cluster": "combo_cluster ASC, performance_score DESC",
    }
    order_sql = order_map.get(sort_by, order_map["performance"])

    total = int(
        conn.execute(f"SELECT COUNT(*) FROM tiktok_videos {where_sql}", params).fetchone()[0]
    )
    total_pages = max(1, math.ceil(total / safe_page_size))
    safe_page = max(1, min(int(page), total_pages))
    offset = (safe_page - 1) * safe_page_size

    rows = conn.execute(
        f"SELECT * FROM tiktok_videos {where_sql} ORDER BY {order_sql} LIMIT ? OFFSET ?",
        [*params, safe_page_size, offset],
    ).fetchall()
    conn.close()

    return {
        "items": [_row_to_ui_dict(r, active_map) for r in rows],
        "total": total,
        "page": safe_page,
        "page_size": safe_page_size,
        "total_pages": total_pages,
    }


def get_bank_facets(
    db_path: Path | None = None,
    projects_dir: Path | None = None,
) -> dict[str, Any]:
    """Return summary counts and distinct filter values for the Transcript Bank."""
    active_map = map_video_ids_to_projects(projects_dir)
    conn = get_conn(db_path)
    total = int(conn.execute("SELECT COUNT(*) FROM tiktok_videos").fetchone()[0])
    transcribed = int(
        conn.execute(
            "SELECT COUNT(*) FROM tiktok_videos WHERE transcript IS NOT NULL AND TRIM(transcript) != ''"
        ).fetchone()[0]
    )
    enriched = int(
        conn.execute(
            "SELECT COUNT(*) FROM tiktok_videos WHERE enriched_at IS NOT NULL AND enriched_at != ''"
        ).fetchone()[0]
    )
    with_active_project = 0
    if active_map:
        all_vids = {str(r[0]) for r in conn.execute("SELECT video_id FROM tiktok_videos").fetchall()}
        with_active_project = sum(1 for vid in active_map if vid in all_vids)

    def _distinct(col: str) -> list[str]:
        rows = conn.execute(
            f"SELECT DISTINCT {col} FROM tiktok_videos WHERE {col} IS NOT NULL AND {col} != '' ORDER BY {col} ASC"
        ).fetchall()
        return [str(r[0]) for r in rows]

    clusters = _distinct("combo_cluster")
    facets = {
        "counts": {
            "total": total,
            "transcribed": transcribed,
            "pending_transcript": max(0, total - transcribed),
            "enriched": enriched,
            "clusters": len(clusters),
            "with_active_project": with_active_project,
        },
        "categories": _distinct("category"),
        "content_types": _distinct("content_type"),
        "emotions": _distinct("emotion"),
        "statuses": _distinct("status"),
        "clusters": clusters,
    }
    conn.close()
    return facets


def find_related_videos(
    video_id: str,
    top_k: int = 6,
    db_path: Path | None = None,
    projects_dir: Path | None = None,
) -> list[dict[str, Any]]:
    """Find combinable/related transcripts using cluster, themes, thinkers, category, emotion, and embeddings."""
    active_map = map_video_ids_to_projects(projects_dir)
    conn = get_conn(db_path)
    rows = [
        dict(r)
        for r in conn.execute(
            "SELECT * FROM tiktok_videos WHERE transcript IS NOT NULL AND TRIM(transcript) != ''"
        ).fetchall()
    ]
    conn.close()

    target = next((r for r in rows if r["video_id"] == video_id), None)
    if not target:
        return []

    t_themes = set(json.loads(target.get("themes_json") or "[]"))
    t_thinkers = {x.lower() for x in json.loads(target.get("thinkers_json") or "[]")}
    t_cluster = (target.get("combo_cluster") or "").strip().lower()
    t_cat = (target.get("category") or "").strip().lower()
    t_emo = (target.get("emotion") or "").strip().lower()
    t_emb = json.loads(target["embedding_json"]) if target.get("embedding_json") else None

    scored: list[tuple[float, dict[str, Any]]] = []
    for r in rows:
        if r["video_id"] == video_id:
            continue
        score = 0.0
        reasons: list[str] = []

        r_cluster = (r.get("combo_cluster") or "").strip().lower()
        if t_cluster and r_cluster and t_cluster == r_cluster:
            score += 0.45
            reasons.append(f"Same cluster ({r.get('combo_cluster')})")

        r_themes = set(json.loads(r.get("themes_json") or "[]"))
        if t_themes and r_themes:
            union = t_themes | r_themes
            inter = t_themes & r_themes
            if inter:
                score += 0.30 * (len(inter) / len(union))
                reasons.append(f"Shared themes: {', '.join(sorted(inter)[:3])}")

        r_thinkers = {x.lower() for x in json.loads(r.get("thinkers_json") or "[]")}
        shared_thinkers = t_thinkers & r_thinkers
        if shared_thinkers:
            score += 0.15
            reasons.append(f"Shared thinkers: {', '.join(sorted(shared_thinkers))}")

        if t_cat and (r.get("category") or "").strip().lower() == t_cat:
            score += 0.10
            reasons.append(f"Category: {r.get('category')}")

        if t_emo and (r.get("emotion") or "").strip().lower() == t_emo:
            score += 0.05
            reasons.append(f"Emotion: {r.get('emotion')}")

        if t_emb and r.get("embedding_json"):
            cos = _cosine(t_emb, json.loads(r["embedding_json"]))
            if cos > 0:
                score += 0.20 * cos

        if score > 0:
            item = _row_to_ui_dict(r, active_map)
            item["similarity_score"] = round(min(1.0, score), 3)
            item["match_reasons"] = reasons
            scored.append((score, item))

    scored.sort(key=lambda pair: (pair[0], pair[1].get("performance_score", 0.0)), reverse=True)
    return [pair[1] for pair in scored[:top_k]]


def get_combo_clusters(
    min_size: int = 2,
    limit: int = 25,
    db_path: Path | None = None,
    projects_dir: Path | None = None,
) -> list[dict[str, Any]]:
    """Group enriched transcripts by combo_cluster for multi-video 8-minute essay combinations."""
    active_map = map_video_ids_to_projects(projects_dir)
    conn = get_conn(db_path)
    rows = [
        _row_to_ui_dict(r, active_map)
        for r in conn.execute(
            "SELECT * FROM tiktok_videos WHERE combo_cluster IS NOT NULL AND combo_cluster != ''"
        ).fetchall()
    ]
    conn.close()

    groups: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        groups.setdefault(r["combo_cluster"], []).append(r)

    clusters: list[dict[str, Any]] = []
    for name, members in groups.items():
        if len(members) < min_size:
            continue
        members.sort(key=lambda m: m.get("view_count") or 0, reverse=True)
        total_views = sum(int(m.get("view_count") or 0) for m in members)
        avg_anim = sum(int(m.get("animation_score") or 0) for m in members) / len(members)
        avg_perf = sum(float(m.get("performance_score") or 0.0) for m in members) / len(members)
        active_project_count = sum(1 for m in members if m.get("has_active_project"))

        emo_counts: dict[str, int] = {}
        for m in members:
            em = m.get("emotion") or "Unknown"
            emo_counts[em] = emo_counts.get(em, 0) + 1
        dominant_emotion = max(emo_counts.items(), key=lambda kv: kv[1])[0]

        clusters.append(
            {
                "cluster": name,
                "count": len(members),
                "total_views": total_views,
                "avg_animation_score": round(avg_anim, 1),
                "avg_performance_score": round(avg_perf, 1),
                "dominant_emotion": dominant_emotion,
                "active_project_count": active_project_count,
                "videos": [
                    {
                        "video_id": m["video_id"],
                        "title": _derive_clean_title(
                            str(m.get("title") or ""),
                            caption=str(m.get("caption") or ""),
                            transcript=str(m.get("transcript") or ""),
                            fallback=str(m["video_id"]),
                        ),
                        "view_count": m.get("view_count") or 0,
                        "animation_score": m.get("animation_score") or 0,
                        "has_active_project": bool(m.get("has_active_project")),
                        "active_projects": list(m.get("active_projects") or []),
                    }
                    for m in members
                ],
            }
        )

    clusters.sort(key=lambda c: (c["count"], c["total_views"]), reverse=True)
    return clusters[:limit]


def get_video(
    video_id: str,
    db_path: Path | None = None,
    projects_dir: Path | None = None,
) -> dict[str, Any] | None:
    active_map = map_video_ids_to_projects(projects_dir)
    conn = get_conn(db_path)
    row = conn.execute(
        "SELECT * FROM tiktok_videos WHERE video_id = ?", (video_id,)
    ).fetchone()
    conn.close()
    return _row_to_ui_dict(row, active_map) if row else None


def update_video_status(video_id: str, status: str, db_path: Path | None = None) -> None:
    conn = get_conn(db_path)
    conn.execute(
        "UPDATE tiktok_videos SET status = ?, updated_at = ? WHERE video_id = ?",
        (status, _utc_now(), video_id),
    )
    conn.commit()
    conn.close()


def list_bank(
    status: str | None = None,
    limit: int = 25,
    db_path: Path | None = None,
    projects_dir: Path | None = None,
) -> list[dict[str, Any]]:
    return query_bank(
        status=status,
        sort_by="newest",
        page=1,
        page_size=limit,
        db_path=db_path,
        projects_dir=projects_dir,
    )["items"]


def _cosine(a: list[float], b: list[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na > 0 and nb > 0 else 0.0


def search_bank(
    query: str,
    top_k: int = 5,
    use_embeddings: bool = True,
    db_path: Path | None = None,
    projects_dir: Path | None = None,
) -> list[dict[str, Any]]:
    """Semantic search over transcript bank using gemini-embedding-2, with keyword fallback."""
    active_map = map_video_ids_to_projects(projects_dir)
    conn = get_conn(db_path)
    rows = [dict(r) for r in conn.execute("SELECT * FROM tiktok_videos").fetchall()]
    conn.close()

    if not rows:
        return []

    query_vec: list[float] | None = None
    if use_embeddings and any(r.get("embedding_json") for r in rows):
        try:
            query_vec = embed_text(query)
        except Exception:
            query_vec = None

    if query_vec:
        scored: list[tuple[float, dict[str, Any]]] = []
        for r in rows:
            emb_raw = r.get("embedding_json")
            if emb_raw:
                score = _cosine(query_vec, json.loads(emb_raw))
            else:
                score = 0.1 if query.lower() in (r.get("transcript") or "").lower() else 0.0
            ui = _row_to_ui_dict(r, active_map)
            ui["score"] = round(score, 4)
            scored.append((score, ui))
        scored.sort(key=lambda item: item[0], reverse=True)
        return [item[1] for item in scored[:top_k]]

    q_lower = query.lower()
    matched = [
        {**_row_to_ui_dict(r, active_map), "score": 1.0}
        for r in rows
        if q_lower in (r.get("title") or "").lower()
        or q_lower in (r.get("caption") or "").lower()
        or q_lower in (r.get("transcript") or "").lower()
        or q_lower in (r.get("themes_json") or "").lower()
        or q_lower in (r.get("combo_cluster") or "").lower()
    ]
    return matched[:top_k]
