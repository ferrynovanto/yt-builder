"""Lean HyperFrames CLI wrapper (render, lint, snapshot, TEMP/cache on D:)."""

from __future__ import annotations

import logging
import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

from .config import ROOT_DIR, project_dir
from .progress import NOOP_CTX, RunContext

logger = logging.getLogger(__name__)


def _npx_bin() -> str:
    return shutil.which("npx") or shutil.which("npx.cmd") or "npx"


def _hf_cmd_prefix() -> list[str]:
    direct = shutil.which("hyperframes") or shutil.which("hyperframes.cmd")
    if direct:
        return [direct]
    npx = _npx_bin()
    local_bin = ROOT_DIR / "node_modules" / ".bin"
    if (local_bin / "hyperframes.cmd").exists() or (local_bin / "hyperframes").exists():
        return [npx, "--no-install", "hyperframes"]
    return [npx, "--yes", "hyperframes"]


def default_hyperframes_cache_dir() -> Path:
    """Return HyperFrames frames cache directory, defaulting to D:\\hyperframes-cache."""
    raw = os.getenv("HYPERFRAMES_CACHE_DIR", "").strip()
    p = Path(raw) if raw else Path(r"D:\hyperframes-cache")
    p.mkdir(parents=True, exist_ok=True)
    return p


def default_hyperframes_tmp_dir() -> Path:
    """Return HyperFrames child-process TEMP/TMP directory on D:, defaulting to <ROOT_DIR>/_tmp/hyperframes."""
    raw = os.getenv("HYPERFRAMES_TMP_DIR", "").strip()
    p = Path(raw) if raw else (ROOT_DIR / "_tmp" / "hyperframes")
    p.mkdir(parents=True, exist_ok=True)
    return p


def default_hyperframes_workers() -> int:
    """Choose worker count (default 2, overridable via HYPERFRAMES_WORKERS)."""
    raw = os.getenv("HYPERFRAMES_WORKERS", "").strip()
    if raw.isdigit() and int(raw) > 0:
        return int(raw)
    return 2


def _hf_env() -> dict[str, str]:
    hf_tmp = default_hyperframes_tmp_dir()
    env = os.environ.copy()
    env["TEMP"] = str(hf_tmp)
    env["TMP"] = str(hf_tmp)
    env["TMPDIR"] = str(hf_tmp)
    return env


def _run_hf_cmd(args: list[str], cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
    cmd = [*_hf_cmd_prefix(), *args]
    res = subprocess.run(cmd, cwd=str(cwd or ROOT_DIR), env=_hf_env(), capture_output=True, text=True)
    if res.returncode != 0:
        tail = "\n".join((res.stderr or res.stdout or "").splitlines()[-20:])
        raise RuntimeError(f"hyperframes {' '.join(args)} failed (code {res.returncode}):\n{tail}")
    return res


def _run_hf_render(args: list[str], cwd: Path) -> None:
    try:
        _run_hf_cmd(["render", *args, "--gpu"], cwd=cwd)
    except RuntimeError as exc:
        logger.warning("HyperFrames --gpu render failed (%s); retrying with CPU encoder.", exc)
        _run_hf_cmd(["render", *args], cwd=cwd)


def lint_hyperframes(comp_dir: Path) -> str:
    """Run `hyperframes lint` on a composition directory."""
    return _run_hf_cmd(["lint", str(comp_dir)]).stdout


def snapshot_hyperframes(comp_dir: Path, at: str, out_dir: Path) -> str:
    """Run `hyperframes snapshot` at comma-separated timestamps."""
    return _run_hf_cmd(["snapshot", str(comp_dir), "--at", at, "-o", str(out_dir)]).stdout


def _stage_file(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def _split_chapter_label(label: str) -> tuple[str, str]:
    raw = (label or "01 · CHAPTER").strip()
    parts = [p.strip() for p in re.split(r"\s*[·:\-–—]\s*", raw, maxsplit=1)]
    return (parts[0] if parts else "01"), (parts[1] if len(parts) > 1 else raw)


def render_data_card_clip(*args: Any, **kwargs: Any) -> Path:
    """Legacy stub retained for backward compatibility; use vox_engine.compile_choreography_to_hyperframes."""
    raise RuntimeError("Legacy data_card_clip removed. Use --engine vox with choreography.json.")


def render_hyperframes_project(
    slug: str,
    quality: str = "standard",
    workers: int | None = None,
    max_duration_sec: float | None = None,
    captions: bool = True,
    fps: int | None = None,
    include_short: bool = True,
    ctx: RunContext | None = None,
) -> dict[str, Any]:
    """Delegate HyperFrames project rendering to the lean Vox engine."""
    from .vox_engine import compile_choreography_to_hyperframes, render_vox_prototype

    run_ctx = ctx or NOOP_CTX
    run_ctx.progress(10, "Compiling Vox HyperFrames composition...")
    pdir = project_dir(slug)
    comp = compile_choreography_to_hyperframes(slug)
    out_mp4 = pdir / "06_render" / "final_16x9.mp4"
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    run_ctx.progress(45, "Rendering Vox HyperFrames MP4...")
    res = render_vox_prototype(Path(comp["out_dir"]), out_mp4, quality=quality)
    res.update({"engine": "vox", "scene_count": comp["scene_count"], "duration_sec": comp["duration_sec"]})
    return res
