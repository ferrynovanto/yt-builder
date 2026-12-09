"""FFmpeg / FFprobe media helpers."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
from functools import lru_cache
from pathlib import Path

from .config import TMP_DIR
from .progress import NOOP_CTX, JobCancelled, RunContext


def ffmpeg_env() -> dict[str, str]:
    """Return subprocess env with TEMP and TMP forced onto D:\\AI Projects\\Youtube\\.tmp."""
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    tmp_str = str(TMP_DIR)
    env["TEMP"] = tmp_str
    env["TMP"] = tmp_str
    return env


def check_binary(name: str) -> str | None:
    return shutil.which(name)


@lru_cache(maxsize=1)
def detect_h264_encoder() -> str:
    """Probe and cache the fastest working H.264 encoder (NVENC/QSV/AMF or libx264 fallback)."""
    pref = os.getenv("FFMPEG_HWACCEL", "auto").strip().lower()
    if pref in {"cpu", "libx264", "off", "false", "0"}:
        return "libx264"
    if pref == "nvenc":
        candidates = ["h264_nvenc"]
    elif pref == "qsv":
        candidates = ["h264_qsv"]
    elif pref == "amf":
        candidates = ["h264_amf"]
    else:
        candidates = ["h264_nvenc", "h264_qsv", "h264_amf"]

    for cand in candidates:
        try:
            proc = subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-f",
                    "lavfi",
                    "-i",
                    "color=c=black:s=256x256:d=0.1",
                    "-frames:v",
                    "1",
                    "-pix_fmt",
                    "yuv420p",
                    "-c:v",
                    cand,
                    "-f",
                    "null",
                    "-",
                ],
                capture_output=True,
                text=True,
                timeout=6,
                check=False,
                env=ffmpeg_env(),
            )
            if proc.returncode == 0:
                return cand
        except Exception:
            continue
    return "libx264"


def has_hw_h264_encoder() -> bool:
    return detect_h264_encoder() != "libx264"


def h264_encoder_args(quality: str = "standard", encoder: str | None = None) -> list[str]:
    """Return speed-tuned FFmpeg H.264 encoding flags for the active encoder and quality preset."""
    enc = encoder or detect_h264_encoder()
    q = (quality or "standard").strip().lower()
    if q not in {"draft", "standard", "high"}:
        q = "standard"

    if enc == "h264_nvenc":
        preset, cq = {"draft": ("p2", "24"), "standard": ("p4", "21"), "high": ("p5", "18")}[q]
        return ["-c:v", "h264_nvenc", "-preset", preset, "-rc", "vbr", "-cq", cq, "-b:v", "0", "-pix_fmt", "yuv420p"]
    if enc == "h264_qsv":
        gq = {"draft": "24", "standard": "21", "high": "18"}[q]
        return ["-c:v", "h264_qsv", "-preset", "veryfast", "-global_quality", gq, "-pix_fmt", "yuv420p"]
    if enc == "h264_amf":
        qp = {"draft": "24", "standard": "21", "high": "18"}[q]
        return ["-c:v", "h264_amf", "-quality", "speed", "-rc", "cqp", "-qp_i", qp, "-qp_p", qp, "-pix_fmt", "yuv420p"]

    preset, crf = {"draft": ("ultrafast", "24"), "standard": ("veryfast", "21"), "high": ("fast", "18")}[q]
    return ["-c:v", "libx264", "-preset", preset, "-crf", crf, "-pix_fmt", "yuv420p"]


def default_ffmpeg_workers() -> int:
    """Return parallel FFmpeg segment render worker count (env override or CPU-scaled cap)."""
    raw = os.getenv("FFMPEG_RENDER_WORKERS", "").strip()
    if raw.isdigit() and int(raw) > 0:
        return min(8, int(raw))
    return min(4, max(2, (os.cpu_count() or 4) // 2))


def segment_cache_key(
    asset_path: Path,
    asset_type: str,
    duration_sec: float,
    fps: int,
    grain_path: Path,
    resolution: str,
    encoder: str,
    quality: str = "standard",
) -> str:
    """Build a content-addressed cache digest for a rendered FFmpeg segment."""
    h = hashlib.sha256()
    for p in (asset_path, grain_path):
        try:
            st = p.stat()
            h.update(f"{p.resolve()}|{st.st_size}|{st.st_mtime_ns}|".encode("utf-8"))
        except OSError:
            h.update(f"{p}|missing|".encode("utf-8"))
    h.update(f"{asset_type}|{round(float(duration_sec), 3)}|{fps}|{resolution}|{encoder}|{quality}".encode("utf-8"))
    return h.hexdigest()


def _communicate_with_cancel(proc: subprocess.Popen[str], run_ctx: RunContext) -> tuple[str, str]:
    """Drain stdout/stderr continuously via communicate(timeout=0.2) to avoid Windows pipe deadlocks."""
    while True:
        if run_ctx.is_cancelled():
            proc.terminate()
            try:
                proc.communicate(timeout=2.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.communicate()
            raise JobCancelled("Stopped by user")
        try:
            stdout, stderr = proc.communicate(timeout=0.2)
            break
        except subprocess.TimeoutExpired:
            continue
    if run_ctx.is_cancelled():
        raise JobCancelled("Stopped by user")
    return stdout or "", stderr or ""


def run_ffmpeg(args: list[str], ctx: RunContext | None = None) -> None:
    run_ctx = ctx or NOOP_CTX
    run_ctx.check_cancelled()
    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", *args]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=ffmpeg_env())
    run_ctx.register_process(proc)
    try:
        _, stderr = _communicate_with_cancel(proc, run_ctx)
        if proc.returncode != 0:
            raise RuntimeError(f"ffmpeg failed ({proc.returncode}): {(stderr or '').strip()}")
    finally:
        run_ctx.unregister_process(proc)


def run_ffmpeg_capture(
    args: list[str],
    ctx: RunContext | None = None,
    loglevel: str = "info",
) -> tuple[str, str]:
    """Run FFmpeg with TEMP/TMP safety and return (stdout, stderr) for filter inspection (e.g. loudnorm)."""
    run_ctx = ctx or NOOP_CTX
    run_ctx.check_cancelled()
    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", loglevel, *args]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=ffmpeg_env())
    run_ctx.register_process(proc)
    try:
        stdout, stderr = _communicate_with_cancel(proc, run_ctx)
        if proc.returncode != 0:
            raise RuntimeError(f"ffmpeg failed ({proc.returncode}): {(stderr or '').strip()}")
        return stdout, stderr
    finally:
        run_ctx.unregister_process(proc)


def probe_media(path: Path) -> dict:
    """Return ffprobe JSON format + streams info."""
    cmd = [
        "ffprobe",
        "-v",
        "quiet",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, env=ffmpeg_env())
    if proc.returncode != 0:
        raise RuntimeError(f"ffprobe failed on {path}: {proc.stderr.strip()}")
    return json.loads(proc.stdout)


def probe_duration(path: Path) -> float:
    info = probe_media(path)
    fmt = info.get("format", {})
    if "duration" in fmt:
        return float(fmt["duration"])
    for stream in info.get("streams", []):
        if "duration" in stream:
            return float(stream["duration"])
    return 0.0


def probe_dimensions(path: Path) -> tuple[int, int]:
    info = probe_media(path)
    for stream in info.get("streams", []):
        if stream.get("codec_type") == "video" or ("width" in stream and "height" in stream):
            w = int(stream.get("width", 0))
            h = int(stream.get("height", 0))
            if w > 0 and h > 0:
                return w, h
    return 0, 0


def escape_ffmpeg_filter_path(path: Path) -> str:
    """Escape a path for FFmpeg filter arguments (e.g., subtitles='D\\:/...')."""
    s = path.resolve().as_posix()
    # Escape colon after drive letter and single quotes
    s = s.replace(":", "\\:").replace("'", "\\'")
    return s
