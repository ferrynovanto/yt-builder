"""Stage 6: FFmpeg assembly for 16:9 YouTube essay and 9:16 YouTube Short with paper-grain glue."""

from __future__ import annotations

import concurrent.futures
import hashlib
import inspect
import json
import threading
import time
from pathlib import Path
from typing import Any

from .bgm import resolve_bg_music
from .config import BRAND_DIR, load_style_bible, project_dir
from .expand import ExpandedScript
from .media import (
    default_ffmpeg_workers,
    detect_h264_encoder,
    escape_ffmpeg_filter_path,
    h264_encoder_args,
    probe_duration,
    probe_media,
    run_ffmpeg,
)
from .overlays import (
    ensure_editorial_mat_16x9,
    ensure_paper_grain_overlay,
    render_editorial_chapter_card_16x9,
    render_editorial_title_card_16x9,
    render_placeholder_card,
)
from .progress import NOOP_CTX, RunContext
from .state import update_project_section, update_project_state


def _find_beat_asset(vis_dir: Path, beat_id: str, asset_type: str) -> Path | None:
    exts = (".png", ".jpg", ".jpeg", ".webp") if asset_type == "still" else (".mp4", ".mov", ".webm")
    for ext in exts:
        cand = vis_dir / f"{beat_id}_{asset_type}{ext}"
        if cand.exists():
            return cand
    return None


def _find_bg_music(slug: str | None = None, branch: str = "main") -> Path | None:
    return resolve_bg_music(slug=slug, branch="short" if branch == "short" else "main")


def shot_content_hash(
    item: dict[str, Any],
    asset_path: Path | None,
    grain_path: Path,
    fps: int,
    resolution: str,
    encoder: str,
    quality: str = "standard",
) -> str:
    """Compute deterministic per-shot content hash for 06_render/cache/ reuse."""
    h = hashlib.sha256()
    if item.get("visual_track") == "data_card" and (item.get("component_name") or item.get("component_props")):
        h.update(f"comp:{item.get('component_name', '')}|".encode("utf-8"))
        h.update(json.dumps(item.get("component_props") or {}, sort_keys=True).encode("utf-8"))
    elif asset_path is not None:
        try:
            st = asset_path.stat()
            h.update(f"asset:{asset_path.resolve()}|{st.st_size}|{st.st_mtime_ns}|".encode("utf-8"))
        except OSError:
            h.update(f"asset:{asset_path}|missing|".encode("utf-8"))
    try:
        gst = grain_path.stat()
        h.update(f"grain:{gst.st_size}|{gst.st_mtime_ns}|".encode("utf-8"))
    except OSError:
        h.update(b"grain:missing|")
    h.update(
        (
            f"type={item.get('asset_type', 'still')}|track={item.get('visual_track', '')}|"
            f"dur={round(float(item.get('duration_sec', 0.0)), 3)}|fps={int(fps)}|res={resolution}|"
            f"motion={item.get('motion_mode', '')}|overlay={item.get('overlay_text', '')}|"
            f"enc={encoder}|q={quality}"
        ).encode("utf-8")
    )
    return h.hexdigest()


def _is_valid_cached_clip(path: Path) -> bool:
    """Verify a cached shot MP4 exists, is non-empty, and passes quick ffprobe stream sanity check."""
    if not path.exists():
        return False
    try:
        if path.stat().st_size <= 1024:
            return False
    except OSError:
        return False
    try:
        info = probe_media(path)
        streams = info.get("streams") or []
        has_v = any(s.get("codec_type") == "video" for s in streams)
        dur = float((info.get("format") or {}).get("duration") or 0.0)
        return has_v and dur > 0.0
    except Exception:
        return False


def discover_three_act_stems(music_dir: Path | None = None) -> list[Path]:
    """Locate 3-act BGM stems (act1_tense, act2_investigative, act3_resolved) under brand/music/."""
    mdir = music_dir or (BRAND_DIR / "music")
    if not mdir.exists():
        return []
    stems: list[Path] = []
    for prefix in ("act1_tense", "act2_investigative", "act3_resolved"):
        hit: Path | None = None
        for ext in (".wav", ".mp3", ".m4a", ".flac", ".ogg"):
            cand = mdir / f"{prefix}{ext}"
            if cand.exists():
                hit = cand
                break
        if hit is not None:
            stems.append(hit)
    return stems if len(stems) >= 2 else []


def build_three_act_bgm(
    stems: list[Path],
    total_duration_sec: float,
    out_wav: Path,
    crossfade_sec: float = 1.5,
    ctx: RunContext | None = None,
) -> Path:
    """Stitch 2-3 BGM act stems across total_duration_sec with smooth 1.5s crossfades."""
    if len(stems) < 2:
        raise ValueError("build_three_act_bgm requires at least 2 stems.")
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    total_dur = max(2.0, float(total_duration_sec))
    cf = max(0.2, min(crossfade_sec, total_dur / (len(stems) * 3.0)))
    n = len(stems)
    seg_dur = (total_dur + cf * (n - 1)) / n

    inputs: list[str] = []
    f_parts: list[str] = []
    for idx, st in enumerate(stems):
        inputs += ["-stream_loop", "-1", "-i", str(st)]
        f_parts.append(
            f"[{idx}:a]atrim=duration={seg_dur:.3f},asetpts=PTS-STARTPTS,"
            f"aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo[s{idx}]"
        )

    cur = "s0"
    for idx in range(1, n):
        nxt = f"cf{idx}" if idx < n - 1 else "aout"
        f_parts.append(f"[{cur}][s{idx}]acrossfade=d={cf:.3f}:c1=tri:c2=tri[{nxt}]")
        cur = nxt

    run_ffmpeg(
        [
            *inputs,
            "-filter_complex",
            ";".join(f_parts),
            "-map",
            "[aout]",
            "-t",
            f"{total_dur:.3f}",
            "-ar",
            "48000",
            "-ac",
            "2",
            "-c:a",
            "pcm_s16le",
            str(out_wav),
        ],
        ctx=ctx,
    )
    return out_wav


def discover_paper_sfx(sfx_dir: Path | None = None) -> dict[str, Path]:
    """Discover tactile paper SFX cues under brand/sfx/ (gracefully empty dict if absent)."""
    sdir = sfx_dir or (BRAND_DIR / "sfx")
    if not sdir.exists():
        return {}
    found: dict[str, Path] = {}
    for name in ("paper_slide", "stamp_thud", "toggle_click", "page_turn"):
        for ext in (".wav", ".mp3", ".ogg"):
            cand = sdir / f"{name}{ext}"
            if cand.exists():
                found[name] = cand
                break
    return found


def collect_sfx_cues(
    timings: dict[str, Any],
    render_items: list[dict[str, Any]],
    sfx_map: dict[str, Path],
    max_cues: int = 24,
) -> list[tuple[Path, float, float]]:
    """Build subtle (-18 dB) paper SFX cues on chapter entrances, data_card reveals, and transitions."""
    if not sfx_map:
        return []
    cues: list[tuple[Path, float, float]] = []
    seen_ch: set[str] = set()
    for b_t in timings.get("beats", []):
        ch = str(b_t.get("chapter") or "").strip()
        if ch and ch not in seen_ch:
            seen_ch.add(ch)
            if ch.lower() != "hook" and "paper_slide" in sfx_map:
                cues.append((sfx_map["paper_slide"], max(0.0, float(b_t.get("start_sec") or 0.0)), -18.0))

    cursor = 0.0
    for idx, item in enumerate(render_items):
        if len(cues) >= max_cues:
            break
        dur = float(item.get("duration_sec") or 0.0)
        if item.get("visual_track") == "data_card":
            sfx_p = sfx_map.get("stamp_thud") or sfx_map.get("toggle_click")
            if sfx_p:
                cues.append((sfx_p, max(0.0, cursor), -17.0))
        elif idx > 0 and "page_turn" in sfx_map and idx % 3 == 0:
            cues.append((sfx_map["page_turn"], max(0.0, cursor), -19.0))
        cursor += dur
    return cues[:max_cues]


def verify_rendered_video(
    mp4_path: Path,
    expected_width: int = 1920,
    expected_height: int = 1080,
) -> dict[str, Any]:
    """Run ffprobe post-render sanity check on final MP4 streams, duration, and dimensions."""
    if not mp4_path.exists():
        raise FileNotFoundError(f"Rendered video missing: {mp4_path}")
    info = probe_media(mp4_path)
    streams = info.get("streams") or []
    v_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    a_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)
    dur = float((info.get("format") or {}).get("duration") or 0.0)
    if v_stream is None or a_stream is None or dur <= 0.0:
        raise RuntimeError(f"Post-render ffprobe check failed for {mp4_path}: v={bool(v_stream)} a={bool(a_stream)} dur={dur}")
    w = int(v_stream.get("width") or 0)
    h = int(v_stream.get("height") or 0)
    if w != expected_width or h != expected_height:
        raise RuntimeError(f"Unexpected dimensions for {mp4_path}: {w}x{h} != {expected_width}x{expected_height}")
    return {
        "ok": True,
        "path": str(mp4_path),
        "width": w,
        "height": h,
        "duration_sec": round(dur, 3),
        "video_codec": str(v_stream.get("codec_name") or ""),
        "audio_codec": str(a_stream.get("codec_name") or ""),
        "r_frame_rate": str(v_stream.get("r_frame_rate") or ""),
    }


def _render_segment_16x9(
    asset_path: Path,
    asset_type: str,
    duration_sec: float,
    grain_path: Path,
    out_mp4: Path,
    fps: int = 24,
    ctx: RunContext | None = None,
    quality: str = "standard",
    motion_mode: str = "",
) -> None:
    """Render one beat segment in 1920x1080 with capped 3840:-2 scale, normalized stream params & grain."""
    dur = max(0.5, duration_sec)
    enc_args = h264_encoder_args(quality=quality)
    if asset_type == "still":
        total_frames = max(12, int(round(dur * fps)))
        # Cap pre-scale to 3840:-2 (with safe crop to 1852:1024 aspect) instead of 8000px CPU upscaling
        step_fps = "10" if motion_mode == "stepped_jitter_10fps" else str(fps)
        zoom_rate = "0.0004" if motion_mode == "camera_push_3pct" else "0.0007"
        vf = (
            f"[0:v]scale=3840:-2,scale=2200:1216:force_original_aspect_ratio=increase,"
            f"crop=2200:1216,"
            f"zoompan=z='min(zoom+{zoom_rate},1.08)':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':"
            f"d={total_frames}:s=1852x1024:fps={step_fps},fps={fps},pad=1920:1080:34:28:#F3EBDD[base];"
            f"[1:v]scale=1920:1080,format=rgba[grain];"
            f"[base][grain]overlay=0:0:format=auto:shortest=0:repeatlast=1,setsar=1,format=yuv420p[v]"
        )
        run_ffmpeg(
            [
                "-i",
                str(asset_path),
                "-i",
                str(grain_path),
                "-filter_complex",
                vf,
                "-map",
                "[v]",
                "-t",
                f"{dur:.3f}",
                "-an",
                *enc_args,
                "-r",
                str(fps),
                "-video_track_timescale",
                "24000",
                str(out_mp4),
            ],
            ctx=ctx,
        )
    else:
        vf = (
            f"[0:v]scale=1852:1024:force_original_aspect_ratio=increase,"
            f"crop=1852:1024,fps={fps},tpad=stop_mode=clone:stop_duration=30,"
            f"pad=1920:1080:34:28:#F3EBDD[base];"
            f"[1:v]scale=1920:1080,format=rgba[grain];"
            f"[base][grain]overlay=0:0:format=auto:shortest=0:repeatlast=1,setsar=1,format=yuv420p[v]"
        )
        run_ffmpeg(
            [
                "-i",
                str(asset_path),
                "-i",
                str(grain_path),
                "-filter_complex",
                vf,
                "-map",
                "[v]",
                "-t",
                f"{dur:.3f}",
                "-an",
                *enc_args,
                "-r",
                str(fps),
                "-video_track_timescale",
                "24000",
                str(out_mp4),
            ],
            ctx=ctx,
        )


setattr(_render_segment_16x9, "_is_builtin_renderer", True)


def _concat_videos(segments: list[Path], out_mp4: Path, ctx: RunContext | None = None) -> None:
    list_file = out_mp4.parent / f"_{out_mp4.stem}_concat.txt"
    lines = [f"file '{p.resolve().as_posix()}'" for p in segments]
    list_file.write_text("\n".join(lines), encoding="utf-8")
    run_ffmpeg(
        ["-f", "concat", "-safe", "0", "-i", str(list_file), "-c", "copy", "-movflags", "+faststart", str(out_mp4)],
        ctx=ctx,
    )
    list_file.unlink(missing_ok=True)


def _mux_audio_and_music(
    video_only: Path,
    narration_wav: Path,
    out_mp4: Path,
    music_path: Path | None,
    duck_db: float = -12.0,
    ctx: RunContext | None = None,
    ass_path: Path | None = None,
    quality: str = "standard",
    editorial_overlays: list[tuple[Path, float, float]] | None = None,
    progress_bar_color: str | None = None,
    sfx_cues: list[tuple[Path, float, float]] | None = None,
    act_stems: list[Path] | None = None,
) -> None:
    total_dur = probe_duration(video_only)
    overlays = [(p, s, e) for (p, s, e) in (editorial_overlays or []) if p.exists() and e > s]
    cues = [(p, float(ts), float(gdb)) for (p, ts, gdb) in (sfx_cues or []) if p.exists() and ts >= 0.0]
    needs_video_filter = bool(
        (ass_path and ass_path.exists()) or overlays or (progress_bar_color and total_dur > 0)
    )

    resolved_music = music_path
    temp_act_bgm: Path | None = None
    if act_stems and len(act_stems) >= 2 and total_dur > 1.0:
        temp_act_bgm = out_mp4.parent / f"_{out_mp4.stem}_3act_bgm.wav"
        resolved_music = build_three_act_bgm(act_stems, total_dur, temp_act_bgm, crossfade_sec=1.5, ctx=ctx)

    try:
        if not needs_video_filter and not resolved_music and not cues:
            run_ffmpeg(
                [
                    "-i",
                    str(video_only),
                    "-i",
                    str(narration_wav),
                    "-map",
                    "0:v",
                    "-map",
                    "1:a",
                    "-c:v",
                    "copy",
                    "-c:a",
                    "aac",
                    "-b:a",
                    "192k",
                    "-shortest",
                    "-movflags",
                    "+faststart",
                    str(out_mp4),
                ],
                ctx=ctx,
            )
            return

        inputs: list[str] = ["-i", str(video_only), "-i", str(narration_wav)]
        next_idx = 2
        music_idx: int | None = None
        if resolved_music:
            if temp_act_bgm is not None:
                inputs += ["-i", str(resolved_music)]
            else:
                inputs += ["-stream_loop", "-1", "-i", str(resolved_music)]
            music_idx = next_idx
            next_idx += 1

        sfx_indices: list[tuple[int, float, float]] = []
        for sfx_p, ts, gdb in cues:
            inputs += ["-i", str(sfx_p)]
            sfx_indices.append((next_idx, ts, gdb))
            next_idx += 1

        filter_parts: list[str] = []
        if needs_video_filter:
            cur_v = "0:v"
            for png_path, st, en in overlays:
                ov_idx = next_idx
                next_idx += 1
                inputs += ["-i", str(png_path)]
                nxt_v = f"v{ov_idx}"
                filter_parts.append(
                    f"[{cur_v}][{ov_idx}:v]overlay=0:0:enable='between(t,{st:.3f},{en:.3f})':repeatlast=1[{nxt_v}]"
                )
                cur_v = nxt_v

            if progress_bar_color and total_dur > 0:
                pb_idx = next_idx
                next_idx += 1
                inputs += ["-f", "lavfi", "-i", f"color=c={progress_bar_color}:s=1920x4:r=24"]
                filter_parts.append(
                    f"[{cur_v}][{pb_idx}:v]overlay=x='-w+w*min(1,t/{total_dur:.3f})':y=H-4:shortest=1[vpb]"
                )
                cur_v = "vpb"

            if ass_path and ass_path.exists():
                filter_parts.append(
                    f"[{cur_v}]ass='{escape_ffmpeg_filter_path(ass_path)}',format=yuv420p[vout]"
                )
            else:
                filter_parts.append(f"[{cur_v}]format=yuv420p[vout]")

            v_map = "[vout]"
            v_codec = h264_encoder_args(quality=quality)
        else:
            v_map = "0:v"
            v_codec = ["-c:v", "copy"]

        audio_mix_labels: list[str] = []
        if music_idx is not None or sfx_indices:
            filter_parts.append(
                "[1:a]aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo,asplit=2[narr_mix][narr_sc]"
            )
            audio_mix_labels.append("[narr_mix]")
            if music_idx is not None:
                filter_parts.append(
                    f"[{music_idx}:a]aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo,volume={duck_db}dB[bgm_lvl];"
                    "[bgm_lvl][narr_sc]sidechaincompress=threshold=0.05:ratio=4:attack=20:release=250[bgm_duck]"
                )
                audio_mix_labels.append("[bgm_duck]")
            else:
                filter_parts.append("[narr_sc]anullsink")
            for s_idx, (in_i, ts, gdb) in enumerate(sfx_indices):
                delay_ms = max(0, int(round(ts * 1000)))
                lbl = f"sfx{s_idx}"
                filter_parts.append(
                    f"[{in_i}:a]aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo,"
                    f"volume={gdb}dB,adelay={delay_ms}|{delay_ms}[{lbl}]"
                )
                audio_mix_labels.append(f"[{lbl}]")
            filter_parts.append(
                f"{''.join(audio_mix_labels)}amix=inputs={len(audio_mix_labels)}:duration=first:dropout_transition=2:normalize=0[aout]"
            )
            a_map = "[aout]"
            end_args = ["-t", f"{total_dur:.3f}"] if total_dur > 0 else ["-shortest"]
        else:
            a_map = "1:a"
            end_args = ["-shortest"]

        run_ffmpeg(
            [
                *inputs,
                "-filter_complex",
                ";".join(filter_parts),
                "-map",
                v_map,
                "-map",
                a_map,
                *end_args,
                *v_codec,
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                "-movflags",
                "+faststart",
                str(out_mp4),
            ],
            ctx=ctx,
        )
    finally:
        if temp_act_bgm is not None:
            temp_act_bgm.unlink(missing_ok=True)


def run_vox_preflight(slug: str, allow_missing: bool = False) -> dict[str, Any]:
    """Run the 5-point strict pre-flight gate for --engine vox."""
    from .choreography import (
        ChoreographyPlan,
        lint_choreography,
        load_vox_config,
        render_asset_checklist_md,
        scan_available_assets,
    )

    pdir = project_dir(slug)
    cfg = load_vox_config(slug)
    narr = pdir / "04_audio" / "narration.wav"
    ts = pdir / "word_timestamps.json"
    choreo_p = pdir / "05_visuals" / "choreography.json"

    checks: list[tuple[str, bool, str]] = []
    checks.append(("narration.wav", narr.exists(), str(narr)))

    ts_ok = ts.exists() and (not narr.exists() or ts.stat().st_mtime >= narr.stat().st_mtime)
    checks.append(("word_timestamps.json (>= narration)", ts_ok, "fresh" if ts_ok else "missing or stale"))

    inventory = scan_available_assets(pdir)
    lint_errs: list[str] = []
    missing_total = 0
    if choreo_p.exists():
        plan = ChoreographyPlan.model_validate_json(choreo_p.read_text(encoding="utf-8"))
        lint_errs = lint_choreography(plan, cfg, inventory)
        _, missing = render_asset_checklist_md(plan, pdir, inventory)
        missing_total = sum(len(v) for v in missing.values())
    else:
        lint_errs = ["Missing 05_visuals/choreography.json"]

    checks.append(("choreography lint", len(lint_errs) == 0, "; ".join(lint_errs[:3]) or "0 violations"))

    uncut = inventory["uncut_raw"]
    assets_ok = (missing_total == 0 and len(uncut) == 0) or allow_missing
    checks.append(
        ("check-assets (0 missing, 0 uncut)", assets_ok, f"missing={missing_total}, uncut={len(uncut)}")
    )

    all_ok = all(ok for _, ok, _ in checks)
    return {"ok": all_ok, "checks": checks, "lint_errors": lint_errs, "missing_total": missing_total, "uncut": uncut}


def assemble_project(
    slug: str,
    preview_placeholders: bool = False,
    engine: str = "ffmpeg",
    max_duration_sec: float | None = None,
    captions: bool = False,
    fps: int | None = None,
    include_short: bool = True,
    quality: str = "standard",
    workers: int | None = None,
    allow_missing: bool = False,
    ctx: RunContext | None = None,
) -> dict[str, Any]:
    """Assemble final_16x9.mp4 (and optionally short_9x16.mp4) from 04_audio/ and 05_visuals/."""
    run_ctx = ctx or NOOP_CTX
    if engine == "vox" and not preview_placeholders:
        from .hyperframes_render import lint_hyperframes
        from .vox_engine import compile_choreography_to_hyperframes, render_vox_prototype

        pre = run_vox_preflight(slug, allow_missing=allow_missing)
        for name, ok, detail in pre["checks"]:
            print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")
        if not pre["ok"]:
            raise RuntimeError("Vox pre-flight gate failed. Fix reported issues or pass --allow-missing.")

        pdir = project_dir(slug)
        comp = compile_choreography_to_hyperframes(slug)
        lint_out = lint_hyperframes(Path(comp["out_dir"]))
        low = lint_out.lower()
        lint_ok = (
            ("0 error(s)" in low or "0 errors" in low)
            and "composition_heavy_overlay_count_high" not in low
            and "duplicate_media_discovery_risk" not in low
        )
        print(f"[{'PASS' if lint_ok else 'FAIL'}] hyperframes lint: {lint_out.strip().splitlines()[-1] if lint_out.strip() else 'ok'}")
        if not lint_ok:
            raise RuntimeError(f"HyperFrames lint failed:\n{lint_out}")

        out_mp4 = pdir / "06_render" / "final_16x9.mp4"
        out_mp4.parent.mkdir(parents=True, exist_ok=True)
        res = render_vox_prototype(Path(comp["out_dir"]), out_mp4, quality=quality, ctx=run_ctx)
        res.update({"engine": "vox", "scene_count": comp["scene_count"], "duration_sec": comp["duration_sec"]})
        return res

    if engine == "hyperframes" and not preview_placeholders:
        from .hyperframes_render import render_hyperframes_project

        return render_hyperframes_project(
            slug,
            quality=quality,
            workers=workers,
            max_duration_sec=max_duration_sec,
            captions=captions,
            fps=fps,
            include_short=include_short,
            ctx=run_ctx,
        )

    t0 = time.monotonic()
    run_ctx.progress(5, "Preparing assets & paper grain overlay...")
    pdir = project_dir(slug)
    style = load_style_bible()
    fps = int(fps) if fps and int(fps) > 0 else int(style["assembly"]["fps"])
    duck_db = float(style["assembly"]["music_duck_db"])
    short_max = float(style["assembly"]["short_max_duration_sec"])

    verified = pdir / "03_factcheck" / "verified_script.json"
    raw = pdir / "02_script" / "script.json"
    script_path = verified if verified.exists() else raw
    if not script_path.exists():
        raise FileNotFoundError(f"Missing script for '{slug}'.")
    script = ExpandedScript.model_validate_json(script_path.read_text(encoding="utf-8"))

    timings_path = pdir / "04_audio" / "beat_timings.json"
    narration_wav = pdir / "04_audio" / "narration.wav"
    if not timings_path.exists() or not narration_wav.exists():
        raise FileNotFoundError(f"Missing TTS outputs in {pdir / '04_audio'}. Run tts first.")
    timings = json.loads(timings_path.read_text(encoding="utf-8"))

    vis_dir = pdir / "05_visuals"
    render_dir = pdir / "06_render"
    seg_dir = render_dir / "_segments"
    cache_dir = render_dir / "cache"
    placeholder_dir = vis_dir / "_placeholders"
    render_dir.mkdir(parents=True, exist_ok=True)
    seg_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    ensure_paper_grain_overlay()
    grain_path = ensure_editorial_mat_16x9(palette=style.get("palette"))
    music_path = _find_bg_music(slug, "main")

    beat_map = {b.beat_id: b for b in script.beats}
    missing: list[str] = []
    segment_paths: list[Path] = []

    # Check if a 55-70 shot Flow shot list exists in 05_visuals/flow_shots.json
    shots_json = vis_dir / "flow_shots.json"
    shots_by_beat: dict[str, list[dict[str, Any]]] = {}
    flow_shots: list[dict[str, Any]] = []
    if shots_json.exists():
        flow_shots = json.loads(shots_json.read_text(encoding="utf-8")).get("shots", [])
        for sh in flow_shots:
            shots_by_beat.setdefault(sh["beat_id"], []).append(sh)

    use_shot_level = False
    if flow_shots:
        has_shot_uploads = any(_find_beat_asset(vis_dir, sh["shot_id"], sh["asset_type"]) for sh in flow_shots)
        has_legacy_beat_uploads = any(
            _find_beat_asset(vis_dir, b["beat_id"], beat_map[b["beat_id"]].asset_type)
            for b in timings["beats"]
            if b["beat_id"] in beat_map
        )
        use_shot_level = has_shot_uploads or (not has_legacy_beat_uploads)

    # Flatten renderable items while preserving exact narration synchronization per beat
    render_items: list[dict[str, Any]] = []
    for b_timing in timings["beats"]:
        bid = b_timing["beat_id"]
        b_meta = beat_map[bid]
        b_dur = float(b_timing["duration_sec"])
        beat_shots = shots_by_beat.get(bid, []) if use_shot_level else []
        if beat_shots:
            hold_sum = max(1.0, sum(float(s.get("hold_sec", 8)) for s in beat_shots))
            for sh in beat_shots:
                sh_dur = b_dur * (float(sh.get("hold_sec", 8)) / hold_sum)
                render_items.append(
                    {
                        "id": sh["shot_id"],
                        "chapter": getattr(b_meta, "chapter_display_title", "") or b_meta.chapter,
                        "subject": sh.get("motif", b_meta.subject),
                        "asset_type": sh["asset_type"],
                        "visual_track": sh.get("visual_track") or ("flow_hero" if sh.get("animate") else "cutout_still"),
                        "component_name": sh.get("component_name") or "",
                        "component_props": sh.get("component_props") or {},
                        "motion_mode": sh.get("motion_mode") or "",
                        "duration_sec": sh_dur,
                    }
                )
        else:
            render_items.append(
                {
                    "id": bid,
                    "chapter": getattr(b_meta, "chapter_display_title", "") or b_meta.chapter,
                    "subject": b_meta.subject,
                    "asset_type": b_meta.asset_type,
                    "visual_track": "flow_hero" if b_meta.asset_type == "video" else "cutout_still",
                    "component_name": "",
                    "component_props": {},
                    "motion_mode": "",
                    "duration_sec": b_dur,
                }
            )

    encoder = detect_h264_encoder()
    use_cache = bool(getattr(_render_segment_16x9, "_is_builtin_renderer", False))
    seg_sig_params = inspect.signature(_render_segment_16x9).parameters
    supports_quality = "quality" in seg_sig_params
    supports_motion = "motion_mode" in seg_sig_params

    resolved_tasks: list[dict[str, Any]] = []
    for item in render_items:
        run_ctx.check_cancelled()
        item_id = item["id"]
        v_track = str(item.get("visual_track") or ("flow_hero" if item["asset_type"] == "video" else "cutout_still"))
        asset = _find_beat_asset(vis_dir, item_id, item["asset_type"])
        effective_type = item["asset_type"]
        if asset is None and item["asset_type"] == "video":
            still_fallback = _find_beat_asset(vis_dir, item_id, "still")
            if still_fallback is not None:
                asset = still_fallback
                effective_type = "still"

        is_data_card_auto = False
        if asset is None and v_track == "data_card":
            is_data_card_auto = True
            comp_name = str(item.get("component_name") or "StatCounter")
            comp_props = dict(item.get("component_props") or {})
            card_sub = str(
                comp_props.get("value")
                or comp_props.get("quote")
                or comp_props.get("title")
                or item["subject"]
            )
            data_cards_dir = seg_dir / "_data_cards"
            data_cards_dir.mkdir(parents=True, exist_ok=True)
            asset = render_placeholder_card(
                data_cards_dir / f"{item_id}_{comp_name}.png",
                beat_id=item_id,
                chapter=item["chapter"],
                subject=card_sub,
                asset_type="still",
            )
            effective_type = "still"

        if asset is None:
            if not preview_placeholders:
                missing.append(f"{item_id}_{item['asset_type']}")
                continue
            asset = render_placeholder_card(
                placeholder_dir / f"{item_id}_placeholder.png",
                beat_id=item_id,
                chapter=item["chapter"],
                subject=item["subject"],
                asset_type=item["asset_type"],
            )
            effective_type = "still"

        ckey = shot_content_hash(
            item=item,
            asset_path=asset,
            grain_path=grain_path,
            fps=fps,
            resolution="1920x1080",
            encoder=encoder,
            quality=quality,
        )
        cache_out = cache_dir / f"{item_id}_{ckey[:12]}.mp4"
        is_cached = use_cache and _is_valid_cached_clip(cache_out)
        resolved_tasks.append(
            {
                "id": item_id,
                "item": item,
                "visual_track": v_track,
                "is_data_card_auto": is_data_card_auto,
                "asset": asset,
                "effective_type": effective_type,
                "duration_sec": float(item["duration_sec"]),
                "motion_mode": str(item.get("motion_mode") or ""),
                "seg_out": cache_out,
                "ckey": ckey,
                "cached": is_cached,
            }
        )

    if missing:
        raise FileNotFoundError(
            f"Missing {len(missing)} Google Flow assets in {vis_dir}: {', '.join(missing[:8])}. "
            "Drop assets into 05_visuals/ or pass --preview-placeholders to render a preview."
        )

    segment_paths = [t["seg_out"] for t in resolved_tasks]
    to_render = [t for t in resolved_tasks if not t["cached"]]
    cached_count = len(resolved_tasks) - len(to_render)
    total_to_render = len(to_render)

    if to_render:
        from .hyperframes_render import render_data_card_clip

        max_workers = int(workers) if (workers and int(workers) > 0) else min(3, default_ffmpeg_workers())
        data_tasks = [t for t in to_render if t["is_data_card_auto"] and not preview_placeholders]
        ffmpeg_tasks = [t for t in to_render if t not in data_tasks]
        progress_lock = threading.Lock()
        completed = 0

        def _render_ffmpeg_one(task: dict[str, Any]) -> None:
            nonlocal completed
            run_ctx.check_cancelled()
            kwargs: dict[str, Any] = {
                "asset_path": task["asset"],
                "asset_type": task["effective_type"],
                "duration_sec": task["duration_sec"],
                "grain_path": grain_path,
                "out_mp4": task["seg_out"],
                "fps": fps,
                "ctx": run_ctx,
            }
            if supports_quality:
                kwargs["quality"] = quality
            if supports_motion:
                kwargs["motion_mode"] = task["motion_mode"]
            _render_segment_16x9(**kwargs)
            with progress_lock:
                completed += 1
                pct = 10 + (64.0 * completed / max(1, total_to_render))
                run_ctx.progress(
                    pct,
                    f"Rendered shot {completed}/{total_to_render} ({task['id']}) via {encoder}"
                    + (f" ({cached_count} cached)" if cached_count else ""),
                )

        # Render data_card shots via HyperFrames (default --workers 2, --frames-cache-dir D:\hyperframes-cache), falling back cleanly to FFmpeg
        for task in data_tasks:
            run_ctx.check_cancelled()
            hf_ok = False
            try:
                render_data_card_clip(
                    shot=task["item"],
                    output_mp4=task["seg_out"],
                    fps=fps,
                    quality=quality,
                    palette=style.get("palette"),
                    workers=workers,
                    ctx=run_ctx,
                )
                hf_ok = _is_valid_cached_clip(task["seg_out"])
            except Exception:
                hf_ok = False
            if hf_ok:
                with progress_lock:
                    completed += 1
                    pct = 10 + (64.0 * completed / max(1, total_to_render))
                    run_ctx.progress(pct, f"Rendered data_card {completed}/{total_to_render} ({task['id']}) via HyperFrames")
            else:
                _render_ffmpeg_one(task)

        if ffmpeg_tasks:
            eff_workers = min(max_workers, max(1, len(ffmpeg_tasks)))
            if eff_workers <= 1:
                for t in ffmpeg_tasks:
                    _render_ffmpeg_one(t)
            else:
                with concurrent.futures.ThreadPoolExecutor(max_workers=eff_workers) as pool:
                    futures = [pool.submit(_render_ffmpeg_one, t) for t in ffmpeg_tasks]
                    for fut in concurrent.futures.as_completed(futures):
                        fut.result()
    else:
        run_ctx.progress(74, f"Reused all {cached_count} cached 16:9 segments...")

    run_ctx.progress(76, "Concatenating 16:9 segments...")
    video_only_16x9 = render_dir / "_video_16x9.mp4"
    _concat_videos(segment_paths, video_only_16x9, ctx=run_ctx)

    # Long-form 16:9: NEVER burn in word-by-word karaoke ASS/SRT captions (GEMINI.md Rule 3)
    ass_path: Path | None = None
    supports_ass = "ass_path" in inspect.signature(_mux_audio_and_music).parameters

    editorial_overlays: list[tuple[Path, float, float]] = []
    mux_sig_params = inspect.signature(_mux_audio_and_music).parameters
    supports_editorial = "editorial_overlays" in mux_sig_params
    supports_sfx = "sfx_cues" in mux_sig_params
    supports_act_stems = "act_stems" in mux_sig_params

    if supports_editorial and not preview_placeholders:
        from .hyperframes_render import _split_chapter_label

        pal = style.get("palette") or {}
        total_audio_dur = float(timings.get("total_duration_sec") or 0.0)
        if total_audio_dur >= 2.0:
            title_png = render_editorial_title_card_16x9(
                seg_dir / "_card_title.png",
                script.working_title,
                palette=pal,
            )
            editorial_overlays.append((title_png, 0.25, min(4.8, total_audio_dur - 0.3)))

        seen_ch: set[str] = set()
        accent_cycle = [
            pal.get("terracotta", "#C4684A"),
            pal.get("ochre", pal.get("mustard_gold", "#D4A23C")),
            pal.get("sage_green", "#8FA88A"),
            pal.get("charcoal_ink", "#2B2B2B"),
        ]
        for b_t in timings.get("beats", []):
            ch_label = str(b_t.get("chapter") or "").strip()
            if not ch_label or ch_label in seen_ch:
                continue
            seen_ch.add(ch_label)
            if ch_label.lower() == "hook":
                continue
            if len(editorial_overlays) >= 11:
                break
            st_t = float(b_t.get("start_sec") or 0.0) + 0.35
            en_t = min(st_t + 3.2, float(b_t.get("end_sec") or (st_t + 3.2)))
            if en_t - st_t >= 1.2:
                kicker, title_txt = _split_chapter_label(ch_label)
                c_idx = len(editorial_overlays)
                ch_png = render_editorial_chapter_card_16x9(
                    seg_dir / f"_card_ch_{c_idx}.png",
                    kicker=kicker,
                    title=title_txt or kicker.title(),
                    accent_hex=accent_cycle[(c_idx - 1) % len(accent_cycle)],
                    palette=pal,
                )
                editorial_overlays.append((ch_png, st_t, en_t))

    act_stems = discover_three_act_stems() if supports_act_stems else []
    sfx_cues = collect_sfx_cues(timings, render_items, discover_paper_sfx()) if supports_sfx else []

    run_ctx.progress(82, "Muxing editorial overlays, 3-act BGM, paper SFX & narration into 16:9 master...")
    final_16x9 = render_dir / "final_16x9.mp4"
    mux_kwargs: dict[str, Any] = {"duck_db": duck_db, "ctx": run_ctx}
    if supports_ass:
        mux_kwargs["ass_path"] = ass_path
        mux_kwargs["quality"] = quality
    if supports_editorial:
        mux_kwargs["editorial_overlays"] = editorial_overlays
        if not preview_placeholders:
            mux_kwargs["progress_bar_color"] = (style.get("palette") or {}).get("terracotta", "#C4684A")
    if supports_sfx and sfx_cues:
        mux_kwargs["sfx_cues"] = sfx_cues
    if supports_act_stems and act_stems:
        mux_kwargs["act_stems"] = act_stems
    _mux_audio_and_music(
        video_only_16x9, narration_wav, final_16x9, music_path, **mux_kwargs
    )
    video_only_16x9.unlink(missing_ok=True)

    from .short_branch import SHORT_VARIANTS, assemble_short_branch, assemble_short_suite, has_short_branch_ready

    short_9x16 = render_dir / "short_9x16.mp4"
    short_branch_used = False
    if not include_short:
        run_ctx.progress(95, "Skipping 9:16 Short (handled in dedicated Short Branch)...")
    elif all(has_short_branch_ready(slug, variant=v) for v in SHORT_VARIANTS):
        run_ctx.progress(90, "Assembling 3-Short suite (paradox, experiment, habit)...")
        suite_res = assemble_short_suite(
            slug,
            preview_placeholders=preview_placeholders,
            engine="ffmpeg",
            captions=True,
            fps=fps,
            quality=quality,
            mirror_to_main_render=True,
            ctx=run_ctx,
        )
        paradox_res = (suite_res.get("variants") or {}).get("paradox") or {}
        short_9x16 = Path(paradox_res.get("mirrored_short_9x16") or short_9x16)
        short_branch_used = True
    elif has_short_branch_ready(slug):
        run_ctx.progress(90, "Assembling standalone 9:16 Short from dedicated Short branch...")
        short_res = assemble_short_branch(
            slug,
            preview_placeholders=preview_placeholders,
            engine="ffmpeg",
            captions=True,
            fps=fps,
            mirror_to_main_render=True,
            ctx=run_ctx,
        )
        short_9x16 = Path(short_res.get("mirrored_short_9x16") or short_9x16)
        short_branch_used = True
    else:
        # Fallback: render 9:16 YouTube Short from contiguous is_short_highlight beats
        short_beats = [b for b in timings["beats"] if b.get("is_short_highlight")]
        if not short_beats:
            short_beats = timings["beats"][:4]

        short_start = float(short_beats[0]["start_sec"])
        short_end = float(short_beats[-1]["end_sec"])
        short_dur = min(short_max, max(5.0, short_end - short_start))

        short_srt = pdir / "04_audio" / "short_subtitles.srt"

        crop_filter = (
            f"[0:v]trim=start={short_start:.3f}:duration={short_dur:.3f},setpts=PTS-STARTPTS,"
            f"scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920"
        )
        if short_srt.exists() and short_srt.read_text(encoding="utf-8").strip():
            esc_srt = escape_ffmpeg_filter_path(short_srt)
            crop_filter += (
                f",subtitles='{esc_srt}':force_style='FontName=Georgia,FontSize=14,"
                f"PrimaryColour=&H00F5EFE6,OutlineColour=&H00232323,BackColour=&H99232323,"
                f"BorderStyle=3,Outline=2,Alignment=2,MarginV=120'"
            )
        crop_filter += "[v]"

        run_ctx.progress(90, "Rendering 9:16 YouTube Short with burned captions...")
        run_ffmpeg(
            [
                "-i",
                str(final_16x9),
                "-filter_complex",
                crop_filter,
                "-af",
                f"atrim=start={short_start:.3f}:duration={short_dur:.3f},asetpts=PTS-STARTPTS",
                "-map",
                "[v]",
                "-map",
                "0:a",
                *h264_encoder_args(quality=quality),
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                "-movflags",
                "+faststart",
                str(short_9x16),
            ],
            ctx=run_ctx,
        )

    short_exists = short_9x16.exists()
    render_time_sec = round(time.monotonic() - t0, 2)
    render_report: dict[str, Any] = {
        "engine": "hybrid_ffmpeg",
        "encoder": encoder,
        "quality": quality,
        "cached_segments": cached_count,
        "total_segments": len(resolved_tasks),
        "act_stems_used": [p.name for p in act_stems],
        "sfx_cues_count": len(sfx_cues),
    }
    try:
        render_report["verification_16x9"] = verify_rendered_video(final_16x9, 1920, 1080)
    except Exception as exc:
        render_report["verification_16x9"] = {"ok": False, "note": str(exc)}
    update_project_section(slug, "render_report", render_report)
    update_project_state(
        slug,
        "assemble",
        "done",
        {
            "final_16x9": str(final_16x9),
            "short_9x16": str(short_9x16) if short_exists else "",
            "preview_placeholders": preview_placeholders,
            "short_branch_used": short_branch_used,
            "encoder": encoder,
            "quality": quality,
            "cached_segments": cached_count,
            "render_time_sec": render_time_sec,
        },
    )
    run_ctx.progress(
        100,
        f"Rendered 16:9 YouTube master in {render_time_sec:.1f}s"
        if not include_short
        else f"Rendered 16:9 YouTube master & 9:16 Short in {render_time_sec:.1f}s",
    )
    return {
        "slug": slug,
        "final_16x9": str(final_16x9),
        "short_9x16": str(short_9x16) if short_exists else None,
        "duration_16x9_sec": round(probe_duration(final_16x9), 2),
        "duration_9x16_sec": round(probe_duration(short_9x16), 2) if short_exists else 0.0,
        "encoder": encoder,
        "cached_segments": cached_count,
        "render_time_sec": render_time_sec,
    }
