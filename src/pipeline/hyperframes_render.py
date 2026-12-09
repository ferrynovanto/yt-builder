"""Stage 6 (HyperFrames): Deterministic 0-token HTML/CSS/GSAP editorial video renderer."""

from __future__ import annotations

import base64
import hashlib
import html
import io
import json
import logging
import os
import random
import re
import shutil
import subprocess
import time
import uuid
from functools import lru_cache
from pathlib import Path
from typing import Any

from .bgm import prepare_looped_bgm, resolve_bg_music
from .config import BRAND_DIR, ROOT_DIR, TMP_DIR, load_style_bible, project_dir
from .captions import load_caption_pages, slice_pages
from .expand import ExpandedScript
from .media import has_hw_h264_encoder, probe_duration
from .progress import NOOP_CTX, RunContext
from .state import update_project_state

logger = logging.getLogger(__name__)

_MOTION_PROFILES = (
    ("push_in", 1.00, 1.07, 0, 0, -14, 0, 0.0, 0.0),
    ("pull_back", 1.08, 1.01, -10, 10, 0, 0, 0.0, 0.0),
    ("pan_right", 1.05, 1.06, -24, 24, 0, 0, 0.0, 0.0),
    ("pan_left", 1.06, 1.05, 24, -24, 0, 0, 0.0, 0.0),
    ("float_up", 1.05, 1.07, 0, 0, 18, -18, 0.0, 0.0),
)

_ACCENT_HEX_DEFAULT = {
    "terracotta": "#C4684A",
    "mustard": "#D4A23C",
    "ochre": "#D4A23C",
    "sage green": "#8FA88A",
    "sage": "#8FA88A",
    "charcoal": "#2B2B2B",
}

_BRAND_SERIF_STACK = "'Playfair Display', 'Lora', Georgia, serif"


def _brand_pal(palette: dict[str, str] | None = None) -> dict[str, str]:
    p = palette or {}
    return {
        "cream": p.get("cream_paper", "#F3EBDD"),
        "terracotta": p.get("terracotta", "#C4684A"),
        "charcoal": p.get("charcoal_ink", "#2B2B2B"),
        "sage": p.get("sage_green", "#8FA88A"),
        "ochre": p.get("ochre", p.get("mustard_gold", "#D4A23C")),
    }


def render_chapter_card_html(
    chapter_display_title: str,
    accent_hex: str | None = None,
    palette: dict[str, str] | None = None,
) -> str:
    """Render top-left numbered editorial ChapterCard component."""
    pal = _brand_pal(palette)
    accent = accent_hex or pal["terracotta"]
    raw = (chapter_display_title or "01 · CHAPTER").strip()
    parts = [p.strip() for p in re.split(r"\s*[·:\-–—]\s*", raw, maxsplit=1)]
    num_txt = parts[0] if parts else "01"
    title_txt = parts[1] if len(parts) > 1 else raw
    return (
        f'<div class="pp-card pp-chapter-card" style="display:inline-flex;align-items:stretch;'
        f'background:{pal["cream"]};border:1.5px solid rgba(43,43,43,0.18);'
        f'box-shadow:0 12px 28px rgba(43,43,43,0.14);font-family:{_BRAND_SERIF_STACK};">'
        f'<span style="display:block;width:8px;background:{html.escape(accent)};"></span>'
        f'<span style="display:flex;align-items:baseline;gap:14px;padding:16px 26px;">'
        f'<span style="color:{html.escape(accent)};font-weight:700;font-size:28px;letter-spacing:0.06em;">{html.escape(num_txt)}</span>'
        f'<span style="color:{pal["charcoal"]};font-weight:700;font-size:28px;letter-spacing:0.02em;">{html.escape(title_txt)}</span>'
        f"</span></div>"
    )


def render_stat_counter_html(
    value: str,
    label: str,
    sublabel: str = "",
    accent_hex: str | None = None,
    palette: dict[str, str] | None = None,
) -> str:
    """Render StatCounter editorial paper card for percentages, temperatures, and comparisons."""
    pal = _brand_pal(palette)
    accent = accent_hex or pal["terracotta"]
    return (
        f'<div class="pp-card pp-stat-counter" style="width:100%;height:100%;display:flex;flex-direction:column;'
        f'justify-content:center;align-items:center;text-align:center;padding:64px 96px;'
        f'background:{pal["cream"]};color:{pal["charcoal"]};font-family:{_BRAND_SERIF_STACK};">'
        f'<div style="background:rgba(255,255,255,0.42);border:1.5px solid rgba(43,43,43,0.14);'
        f'border-top:8px solid {html.escape(accent)};padding:48px 68px;max-width:1180px;'
        f'box-shadow:0 18px 40px rgba(43,43,43,0.12);">'
        + (f'<div style="font-size:18px;letter-spacing:0.14em;text-transform:uppercase;color:{pal["sage"]};margin-bottom:14px;font-weight:700;">{html.escape(sublabel)}</div>' if sublabel else "")
        + f'<div class="pp-stat-value" style="font-size:128px;line-height:1.05;font-weight:700;color:{html.escape(accent)};margin-bottom:22px;">{html.escape(value)}</div>'
        f'<div style="font-size:34px;line-height:1.35;color:{pal["charcoal"]};max-width:960px;">{html.escape(label)}</div>'
        f"</div></div>"
    )


def render_paper_bar_chart_html(
    title: str,
    bars: list[dict[str, Any]],
    palette: dict[str, str] | None = None,
) -> str:
    """Render PaperBarChart SVG/CSS component with 2-5 staggered paper-cut bars."""
    pal = _brand_pal(palette)
    items = (bars or [])[:5]
    max_val = max([float(b.get("value") or 0.0) for b in items] + [1.0])
    accent_lut = {"terracotta": pal["terracotta"], "sage": pal["sage"], "ochre": pal["ochre"], "charcoal": pal["charcoal"]}
    bar_rows: list[str] = []
    for idx, b in enumerate(items):
        val = float(b.get("value") or 0.0)
        pct_w = max(6.0, min(100.0, (val / max_val) * 100.0))
        color = accent_lut.get(str(b.get("accent") or "").lower(), pal["terracotta"] if idx == 0 else pal["sage"])
        disp = str(b.get("display") or f"{val:g}")
        lbl = str(b.get("label") or f"Item {idx + 1}")
        bar_rows.append(
            f'<div class="pp-bar-row" style="margin-bottom:24px;">'
            f'<div style="display:flex;justify-content:space-between;font-size:26px;font-weight:700;margin-bottom:8px;">'
            f'<span>{html.escape(lbl)}</span><span style="color:{color};">{html.escape(disp)}</span></div>'
            f'<div style="width:100%;height:34px;background:rgba(43,43,43,0.08);border:1px solid rgba(43,43,43,0.14);">'
            f'<div class="pp-bar-fill" style="width:{pct_w:.1f}%;height:100%;background:{color};'
            f'box-shadow:2px 3px 8px rgba(43,43,43,0.18);"></div></div></div>'
        )
    return (
        f'<div class="pp-card pp-bar-chart" style="width:100%;height:100%;display:flex;flex-direction:column;'
        f'justify-content:center;align-items:center;padding:64px 110px;background:{pal["cream"]};'
        f'color:{pal["charcoal"]};font-family:{_BRAND_SERIF_STACK};">'
        f'<div style="width:100%;max-width:1180px;background:rgba(255,255,255,0.38);'
        f'border:1.5px solid rgba(43,43,43,0.15);padding:44px 56px;box-shadow:0 16px 36px rgba(43,43,43,0.12);">'
        f'<div style="font-size:36px;font-weight:700;margin-bottom:32px;border-bottom:2px solid {pal["ochre"]};padding-bottom:14px;">{html.escape(title)}</div>'
        f'{"".join(bar_rows)}'
        f"</div></div>"
    )


def render_comparison_diagram_html(
    title: str,
    reference_label: str,
    reference_len: float,
    choices: list[dict[str, Any]],
    highlight_index: int | None = None,
    palette: dict[str, str] | None = None,
) -> str:
    """Render SVG ComparisonDiagram (1 reference line + 3 choices A/B/C with highlight state)."""
    pal = _brand_pal(palette)
    ref_h = max(40.0, min(260.0, float(reference_len) * 260.0))
    cols: list[str] = [
        f'<g transform="translate(140, 60)">'
        f'<line x1="0" y1="{280 - ref_h:.1f}" x2="0" y2="280" stroke="{pal["charcoal"]}" stroke-width="14" stroke-linecap="square" />'
        f'<text x="0" y="322" text-anchor="middle" fill="{pal["charcoal"]}" font-size="22" font-family="{_BRAND_SERIF_STACK}" font-weight="700">{html.escape(reference_label)}</text>'
        f"</g>"
    ]
    for idx, ch in enumerate((choices or [])[:3]):
        x = 380 + idx * 170
        ch_h = max(40.0, min(260.0, float(ch.get("len") or 0.5) * 260.0))
        is_hi = highlight_index is not None and idx == int(highlight_index)
        stroke_c = pal["terracotta"] if is_hi else pal["sage"]
        lbl = str(ch.get("label") or chr(65 + idx))
        cols.append(
            f'<g transform="translate({x}, 60)">'
            + (
                f'<rect x="-34" y="{280 - ch_h - 14:.1f}" width="68" height="{ch_h + 28:.1f}" fill="none" stroke="{pal["ochre"]}" stroke-width="3" stroke-dasharray="6 4" />'
                if is_hi
                else ""
            )
            + f'<line x1="0" y1="{280 - ch_h:.1f}" x2="0" y2="280" stroke="{stroke_c}" stroke-width="14" stroke-linecap="square" />'
            f'<text x="0" y="322" text-anchor="middle" fill="{stroke_c}" font-size="24" font-family="{_BRAND_SERIF_STACK}" font-weight="700">{html.escape(lbl)}</text>'
            f"</g>"
        )
    return (
        f'<div class="pp-card pp-comparison-diagram" style="width:100%;height:100%;display:flex;flex-direction:column;'
        f'justify-content:center;align-items:center;padding:56px 96px;background:{pal["cream"]};'
        f'color:{pal["charcoal"]};font-family:{_BRAND_SERIF_STACK};">'
        f'<div style="background:rgba(255,255,255,0.40);border:1.5px solid rgba(43,43,43,0.16);'
        f'padding:36px 48px;box-shadow:0 16px 36px rgba(43,43,43,0.12);text-align:center;">'
        f'<div style="font-size:34px;font-weight:700;margin-bottom:20px;">{html.escape(title)}</div>'
        f'<svg viewBox="0 0 860 360" width="860" height="360" role="img" aria-label="{html.escape(title)}">{"".join(cols)}</svg>'
        f"</div></div>"
    )


def render_quote_card_html(
    quote: str,
    author: str,
    source: str = "",
    palette: dict[str, str] | None = None,
) -> str:
    """Render QuoteCard torn-paper editorial serif quote with attribution."""
    pal = _brand_pal(palette)
    return (
        f'<div class="pp-card pp-quote-card" style="width:100%;height:100%;display:flex;justify-content:center;'
        f'align-items:center;padding:72px 110px;background:{pal["cream"]};color:{pal["charcoal"]};'
        f'font-family:{_BRAND_SERIF_STACK};">'
        f'<blockquote style="max-width:1160px;background:rgba(255,255,255,0.52);border-left:10px solid {pal["terracotta"]};'
        f'border-top:1px dashed rgba(43,43,43,0.22);border-bottom:1px dashed rgba(43,43,43,0.22);'
        f'padding:52px 64px;box-shadow:0 18px 40px rgba(43,43,43,0.14);">'
        f'<p style="font-size:44px;line-height:1.35;font-style:italic;margin-bottom:26px;">&ldquo;{html.escape(quote)}&rdquo;</p>'
        f'<footer style="font-size:24px;font-weight:700;color:{pal["terracotta"]};letter-spacing:0.04em;">'
        f'&mdash; {html.escape(author)}'
        + (f' <span style="color:{pal["charcoal"]};font-weight:400;opacity:0.78;">({html.escape(source)})</span>' if source else "")
        + f"</footer></blockquote></div>"
    )


def render_layered_cutout_html(
    foreground_src: str,
    background_src: str = "",
    motion_mode: str = "stepped_jitter_10fps",
    push_pct: float = 3.0,
    palette: dict[str, str] | None = None,
) -> str:
    """Render LayeredCutout composition (foreground PNG + background texture + 8-12fps stepped jitter / 2-4% push)."""
    pal = _brand_pal(palette)
    clamped_push = max(2.0, min(4.0, float(push_pct or 3.0)))
    bg_html = (
        f'<img class="pp-cutout-bg" src="{html.escape(background_src)}" alt="paper-bg" '
        f'style="position:absolute;inset:0;width:100%;height:100%;object-fit:cover;opacity:0.92;" />'
        if background_src
        else f'<div class="pp-cutout-bg" style="position:absolute;inset:0;background:{pal["cream"]};"></div>'
    )
    return (
        f'<div class="pp-card pp-layered-cutout" data-motion-mode="{html.escape(motion_mode)}" '
        f'data-push-pct="{clamped_push:.1f}" style="position:relative;width:100%;height:100%;overflow:hidden;'
        f'background:{pal["cream"]};">'
        f"{bg_html}"
        f'<img class="pp-cutout-fg" src="{html.escape(foreground_src)}" alt="cutout-fg" '
        f'style="position:relative;z-index:2;width:100%;height:100%;object-fit:contain;'
        f'filter:drop-shadow(-6px 10px 14px rgba(43,43,43,0.22));'
        f'transform:scale({1.0 + clamped_push / 100.0:.3f});" />'
        f"</div>"
    )


def _render_data_card_inner_html(
    component_name: str,
    component_props: dict[str, Any],
    accent_hex: str,
    palette: dict[str, str] | None = None,
) -> str:
    """Shared helper to render any data_card component HTML."""
    comp_props = dict(component_props or {})
    if component_name == "PaperBarChart":
        return render_paper_bar_chart_html(
            str(comp_props.get("title") or "Comparison"),
            list(comp_props.get("bars") or []),
            palette=palette,
        )
    if component_name == "ComparisonDiagram":
        return render_comparison_diagram_html(
            str(comp_props.get("title") or "Line Comparison"),
            str(comp_props.get("reference_label") or "Standard"),
            float(comp_props.get("reference_len") or 0.65),
            list(comp_props.get("choices") or []),
            highlight_index=comp_props.get("highlight_index"),
            palette=palette,
        )
    if component_name == "QuoteCard":
        return render_quote_card_html(
            str(comp_props.get("quote") or ""),
            str(comp_props.get("author") or "Source"),
            source=str(comp_props.get("source") or ""),
            palette=palette,
        )
    return render_stat_counter_html(
        str(comp_props.get("value") or "DATA"),
        str(comp_props.get("label") or ""),
        sublabel=str(comp_props.get("sublabel") or ""),
        accent_hex=accent_hex,
        palette=palette,
    )


def render_component_document(
    component_name: str,
    props: dict[str, Any],
    duration_sec: float = 4.0,
    fps: int = 24,
    palette: dict[str, str] | None = None,
) -> str:
    """Wrap any of the 6 Editorial Paper Components in a complete standalone 1920x1080 HyperFrames HTML document."""
    pal = _brand_pal(palette)
    grain_uri = _paper_grain_data_uri()
    if component_name == "ChapterCard":
        body = render_chapter_card_html(
            str(props.get("chapter_display_title") or props.get("title") or "01 · CHAPTER"),
            accent_hex=props.get("accent_hex"),
            palette=palette,
        )
    elif component_name == "StatCounter":
        body = render_stat_counter_html(
            str(props.get("value") or "0%"),
            str(props.get("label") or ""),
            sublabel=str(props.get("sublabel") or ""),
            accent_hex=props.get("accent_hex"),
            palette=palette,
        )
    elif component_name == "PaperBarChart":
        body = render_paper_bar_chart_html(
            str(props.get("title") or "Comparison"),
            list(props.get("bars") or []),
            palette=palette,
        )
    elif component_name == "ComparisonDiagram":
        body = render_comparison_diagram_html(
            str(props.get("title") or "Line Comparison"),
            str(props.get("reference_label") or "Standard"),
            float(props.get("reference_len") or 0.65),
            list(props.get("choices") or []),
            highlight_index=props.get("highlight_index"),
            palette=palette,
        )
    elif component_name == "QuoteCard":
        body = render_quote_card_html(
            str(props.get("quote") or ""),
            str(props.get("author") or "Unknown"),
            source=str(props.get("source") or ""),
            palette=palette,
        )
    else:
        body = render_layered_cutout_html(
            str(props.get("foreground_src") or ""),
            background_src=str(props.get("background_src") or ""),
            motion_mode=str(props.get("motion_mode") or "stepped_jitter_10fps"),
            push_pct=float(props.get("push_pct") or 3.0),
            palette=palette,
        )

    dur = max(0.5, float(duration_sec))
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>{html.escape(component_name)}</title>
  <script src="https://cdn.jsdelivr.net/npm/gsap@3/dist/gsap.min.js"></script>
  <style>
    * {{ box-sizing: border-box; margin: 0; padding: 0; }}
    html, body {{ width: 1920px; height: 1080px; overflow: hidden; background: {pal["cream"]}; color: {pal["charcoal"]}; font-family: {_BRAND_SERIF_STACK}; }}
    #root {{ position: relative; width: 1920px; height: 1080px; overflow: hidden; background: {pal["cream"]}; }}
    .paper-grain {{ position: absolute; inset: 0; pointer-events: none; z-index: 400; opacity: 0.18; background-image: url("{grain_uri}"); background-repeat: repeat; background-size: 160px 160px; }}
  </style>
</head>
<body>
  <div id="root" class="composition" data-composition-id="root" data-start="0" data-duration="{dur:.3f}" data-width="1920" data-height="1080" data-fps="{int(fps)}">
    <div id="comp-stage" class="clip" data-start="0" data-duration="{dur:.3f}" data-track-index="1" style="width:100%;height:100%;">{body}</div>
    <div class="paper-grain"></div>
  </div>
  <script>
    const tl = gsap.timeline({{ paused: true }});
    const stage = document.getElementById("comp-stage");
    if (stage) tl.fromTo(stage, {{ autoAlpha: 0.96, scale: 1.0 }}, {{ autoAlpha: 1.0, scale: 1.03, duration: {dur:.3f}, ease: "none" }}, 0);
    window.__timelines = window.__timelines || {{}};
    window.__timelines["root"] = tl;
  </script>
</body>
</html>"""


@lru_cache(maxsize=4)
def _paper_grain_data_uri(size: int = 160) -> str:
    """Generate a deterministic tiled paper-speckle PNG data URI without mix-blend-mode."""
    from PIL import Image

    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    rng = random.Random(42)
    pixels = [
        (35, 35, 35, rng.randint(6, 42)) if rng.random() < 0.28 else (0, 0, 0, 0)
        for _ in range(size * size)
    ]
    img.putdata(pixels)
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _find_shot_media(vis_dir: Path, shot_id: str, preferred_type: str) -> tuple[Path | None, str]:
    """Return (path, media_kind), preferring video if requested and present else falling back to still."""
    if preferred_type == "video":
        for ext in (".mp4", ".mov", ".webm"):
            cand = vis_dir / f"{shot_id}_video{ext}"
            if cand.exists():
                return cand, "video"
    for ext in (".png", ".jpg", ".jpeg", ".webp"):
        cand = vis_dir / f"{shot_id}_still{ext}"
        if cand.exists():
            return cand, "still"
    return None, preferred_type


def _find_bg_music(slug: str | None = None, branch: str = "main") -> Path | None:
    return resolve_bg_music(slug=slug, branch="short" if branch == "short" else "main")


def _stage_file(src: Path, dst: Path) -> None:
    """Link or copy an asset into the HyperFrames workspace without wasting disk when possible."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        try:
            if dst.stat().st_size == src.stat().st_size and os.path.samefile(src, dst):
                return
        except OSError:
            pass
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def _split_chapter_label(chapter: str) -> tuple[str, str]:
    """Split 'Body 2 — The Science of the Spell' into ('BODY 2', 'The Science of the Spell')."""
    clean = re.sub(r"\s+", " ", (chapter or "").strip())
    if not clean:
        return "ESSAY", ""
    for sep in (" — ", " - ", ": "):
        if sep in clean:
            head, tail = clean.split(sep, 1)
            return head.strip().upper(), tail.strip()
    return clean.upper(), ""


def _parse_srt_entries(srt_text: str | Path) -> list[dict[str, Any]]:
    """Parse SRT blocks into start/end seconds and clean single-line/two-line text."""
    if isinstance(srt_text, Path):
        if not srt_text.exists():
            return []
        srt_text = srt_text.read_text(encoding="utf-8")
    entries: list[dict[str, Any]] = []
    if not srt_text or not srt_text.strip():
        return entries

    def _ts_to_sec(raw: str) -> float:
        m = re.match(r"(\d+):(\d+):(\d+)[,.](\d+)", raw.strip())
        if not m:
            return 0.0
        h, mn, s, ms = int(m.group(1)), int(m.group(2)), int(m.group(3)), int(m.group(4))
        return h * 3600 + mn * 60 + s + (ms / 1000.0)

    blocks = re.split(r"\r?\n\s*\r?\n", srt_text.strip())
    for block in blocks:
        lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
        if len(lines) < 2:
            continue
        ts_idx = 1 if "-->" in lines[1] else (0 if "-->" in lines[0] else -1)
        if ts_idx < 0:
            continue
        parts = lines[ts_idx].split("-->")
        if len(parts) != 2:
            continue
        start_s = _ts_to_sec(parts[0])
        end_s = _ts_to_sec(parts[1])
        text = " ".join(lines[ts_idx + 1 :]).strip()
        if text and end_s > start_s:
            entries.append({"start": round(start_s, 3), "end": round(end_s, 3), "text": text})
    return entries


def _hero_motion_for_shot(shot: dict[str, Any], idx: int) -> dict[str, Any]:
    """Choose tactile motion parameters tailored to the shot's motion hint or varied cycle."""
    mot = (shot.get("motion") or "").lower()
    is_hero = bool(shot.get("animate"))
    if is_hero and any(k in mot for k in ("lift", "upward", "rise", "step", "flutter")):
        return {
            "s0": 1.03, "s1": 1.08, "x0": 0, "x1": 0, "y0": 26, "y1": -26, "r0": 0.0, "r1": 0.0, "hero": True,
        }
    if is_hero and any(k in mot for k in ("slide", "across", "open", "drift", "fan")):
        return {
            "s0": 1.03, "s1": 1.07, "x0": -34, "x1": 34, "y0": 0, "y1": 0, "r0": -0.3, "r1": 0.3, "hero": True,
        }
    if is_hero and any(k in mot for k in ("rotat", "turn", "tilt", "settle")):
        return {
            "s0": 1.04, "s1": 1.08, "x0": 0, "x1": 0, "y0": 0, "y1": 0, "r0": -1.3, "r1": 1.3, "hero": True,
        }
    _, s0, s1, x0, x1, y0, y1, r0, r1 = _MOTION_PROFILES[idx % len(_MOTION_PROFILES)]
    return {"s0": s0, "s1": s1, "x0": x0, "x1": x1, "y0": y0, "y1": y1, "r0": r0, "r1": r1, "hero": is_hero}


def _build_timeline_items(
    script: ExpandedScript,
    timings: dict[str, Any],
    flow_shots: list[dict[str, Any]],
    vis_dir: Path,
    assets_dir: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Resolve synced shot durations and chapter transitions, staging media into assets_dir."""
    beat_map = {b.beat_id: b for b in script.beats}
    shots_by_beat: dict[str, list[dict[str, Any]]] = {}
    for sh in flow_shots:
        shots_by_beat.setdefault(sh["beat_id"], []).append(sh)

    timeline_shots: list[dict[str, Any]] = []
    missing: list[str] = []
    cur_t = 0.0

    for bt in timings["beats"]:
        bid = bt["beat_id"]
        b_meta = beat_map.get(bid)
        if b_meta is None:
            continue
        b_dur = float(bt["duration_sec"])
        beat_shots = shots_by_beat.get(bid, [])
        if beat_shots:
            hold_sum = max(1.0, sum(float(s.get("hold_sec", 8)) for s in beat_shots))
            for sh in beat_shots:
                sid = sh["shot_id"]
                sh_dur = b_dur * (float(sh.get("hold_sec", 8)) / hold_sum)
                v_track = str(sh.get("visual_track") or "")
                src_path, media_kind = _find_shot_media(vis_dir, sid, sh.get("asset_type", "still"))
                if src_path is None and v_track == "data_card":
                    timeline_shots.append(
                        {
                            "shot_id": sid,
                            "beat_id": bid,
                            "chapter": getattr(b_meta, "chapter_display_title", "") or b_meta.chapter,
                            "is_short_highlight": bool(bt.get("is_short_highlight", b_meta.is_short_highlight)),
                            "start": round(cur_t, 3),
                            "duration": round(sh_dur, 3),
                            "end": round(cur_t + sh_dur, 3),
                            "media_rel": "",
                            "media_kind": "data_card",
                            "visual_track": "data_card",
                            "component_name": str(sh.get("component_name") or "StatCounter"),
                            "component_props": dict(sh.get("component_props") or {"value": "", "label": sh.get("script_line", "")}),
                            "motion_mode": str(sh.get("motion_mode") or "data_card_anim"),
                            "animate": False,
                            "motion": "",
                            "accent": (sh.get("accent") or sh.get("accent_color") or "terracotta").lower(),
                        }
                    )
                    cur_t += sh_dur
                    continue
                if src_path is None:
                    missing.append(sid)
                    continue
                rel_name = f"{sid}_{media_kind}{src_path.suffix.lower()}"
                _stage_file(src_path, assets_dir / rel_name)
                timeline_shots.append(
                    {
                        "shot_id": sid,
                        "beat_id": bid,
                        "chapter": getattr(b_meta, "chapter_display_title", "") or b_meta.chapter,
                        "is_short_highlight": bool(bt.get("is_short_highlight", b_meta.is_short_highlight)),
                        "start": round(cur_t, 3),
                        "duration": round(sh_dur, 3),
                        "end": round(cur_t + sh_dur, 3),
                        "media_rel": f"./assets/{rel_name}",
                        "media_kind": media_kind,
                        "visual_track": v_track or ("flow_hero" if sh.get("animate") else "cutout_still"),
                        "component_name": str(sh.get("component_name") or ""),
                        "component_props": dict(sh.get("component_props") or {}),
                        "motion_mode": str(sh.get("motion_mode") or ""),
                        "animate": bool(sh.get("animate")),
                        "motion": sh.get("motion") or "",
                        "accent": (sh.get("accent") or sh.get("accent_color") or "charcoal").lower(),
                    }
                )
                cur_t += sh_dur
        else:
            src_path, media_kind = _find_shot_media(vis_dir, bid, b_meta.asset_type)
            if src_path is None:
                missing.append(bid)
                continue
            rel_name = f"{bid}_{media_kind}{src_path.suffix.lower()}"
            _stage_file(src_path, assets_dir / rel_name)
            timeline_shots.append(
                {
                    "shot_id": bid,
                    "beat_id": bid,
                    "chapter": b_meta.chapter,
                    "is_short_highlight": bool(bt.get("is_short_highlight", b_meta.is_short_highlight)),
                    "start": round(cur_t, 3),
                    "duration": round(b_dur, 3),
                    "end": round(cur_t + b_dur, 3),
                    "media_rel": f"./assets/{rel_name}",
                    "media_kind": media_kind,
                    "animate": b_meta.asset_type == "video",
                    "motion": b_meta.action,
                    "accent": "charcoal",
                }
            )
            cur_t += b_dur

    if missing:
        raise FileNotFoundError(
            f"Missing {len(missing)} shot media files in {vis_dir}: {', '.join(missing[:8])}."
        )

    chapters: list[dict[str, Any]] = []
    seen_chapters: set[str] = set()
    for sh in timeline_shots:
        ch = (sh.get("chapter") or "").strip()
        if not ch or ch in seen_chapters:
            continue
        seen_chapters.add(ch)
        if ch.lower() == "hook":
            continue
        kicker, title = _split_chapter_label(ch)
        chapters.append(
            {
                "id": f"chap-{len(chapters) + 1}",
                "kicker": kicker,
                "title": title or kicker.title(),
                "start": round(sh["start"] + 0.35, 3),
                "duration": round(min(3.4, max(2.0, sh["duration"] - 0.6)), 3),
                "accent": sh["accent"],
            }
        )

    return timeline_shots, chapters


def _caption_css(font_px: int, stroke_px: int, bottom_px: int, side_px: int, pal: dict[str, str]) -> str:
    row_gap = max(4, round(font_px * 0.08))
    col_gap = max(14, round(font_px * 0.28))
    return f"""
    .cap-page {{
      top: auto; bottom: {bottom_px}px; height: auto; left: {side_px}px; right: {side_px}px; width: auto;
      display: flex; justify-content: center; align-items: center; text-align: center;
      z-index: 520; pointer-events: none; opacity: 0; visibility: hidden;
      contain: layout style paint;
    }}
    .cap-line {{ display: inline-flex; flex-wrap: wrap; justify-content: center; row-gap: {row_gap}px; column-gap: {col_gap}px; max-width: 100%; }}
    .cw {{
      position: relative; display: inline-block; margin: 0;
      font-family: "Oswald", sans-serif;
      font-size: {font_px}px; line-height: 1.12; font-weight: 700;
      letter-spacing: 0.02em; text-transform: uppercase;
    }}
    .cw-b, .cw-h {{
      display: inline-block;
      -webkit-text-stroke: {stroke_px}px {pal['charcoal']};
      paint-order: stroke fill;
      text-shadow: 0 4px 0 {pal['charcoal']};
    }}
    .cw-b {{ color: {pal['cream']}; }}
    .cw-h {{ position: absolute; left: 0; top: 0; color: {pal['mustard']}; opacity: 0; }}
    """


def _caption_markup(pages: list[dict[str, Any]], prefix: str, total_sec: float) -> tuple[str, list[dict[str, Any]]]:
    """Build TikTok-style caption page nodes plus compact GSAP specs (page pop-in + per-word highlight)."""
    nodes: list[str] = []
    specs: list[dict[str, Any]] = []
    for pi, p in enumerate(pages):
        if p["start"] >= total_sec - 0.28:
            continue
        p_end = min(total_sec, p["end"])
        p_dur = round(min(total_sec - p["start"], max(0.25, p_end - p["start"])), 3)
        pid = f"{prefix}-{pi}"
        word_html: list[str] = []
        wspec: list[list[Any]] = []
        for wi, w in enumerate(p["words"]):
            wid = f"{pid}-w{wi}"
            safe = html.escape(w["text"])
            word_html.append(f'<span class="cw"><span class="cw-b">{safe}</span><span id="{wid}" class="cw-h">{safe}</span></span>')
            wspec.append([wid, round(max(0.0, w["start"]), 3), round(min(total_sec, w["end"]), 3)])
        nodes.append(
            f'<div id="{pid}" class="clip cap-page" data-layout-allow-overlap data-start="{p["start"]:.3f}" data-duration="{p_dur:.3f}" data-track-index="6">'
            f'<span class="cap-line">{"".join(word_html)}</span></div>'
        )
        specs.append({"id": pid, "start": round(p["start"], 3), "dur": p_dur, "words": wspec})
    return "".join(nodes), specs


_CAPTION_JS = """
    for (const cp of CAPS) {
      const el = document.getElementById(cp.id);
      if (!el) continue;
      tl.fromTo(el, { autoAlpha: 0, scale: 0.86, y: 12 }, { autoAlpha: 1, scale: 1, y: 0, duration: 0.09, ease: "back.out(2.0)" }, cp.start);
      tl.to(el, { autoAlpha: 0, duration: 0.04, ease: "none" }, Math.max(cp.start + 0.1, cp.start + cp.dur - 0.04));
      for (const w of cp.words) {
        const he = document.getElementById(w[0]);
        if (!he) continue;
        tl.fromTo(he, { opacity: 0 }, { opacity: 1, duration: 0.04, ease: "none" }, w[1]);
        tl.to(he, { opacity: 0, duration: 0.04, ease: "none" }, Math.max(w[1] + 0.05, w[2]));
      }
    }
"""


def build_hyperframes_16x9(
    working_title: str,
    timeline_shots: list[dict[str, Any]],
    chapters: list[dict[str, Any]],
    total_duration_sec: float,
    palette: dict[str, str] | None = None,
    has_bgm: bool = False,
    bgm_rel: str = "./assets/bgm.mp3",
    duck_db: float = -12.0,
    fps: int = 24,
    max_duration_sec: float | None = None,
    caption_pages: list[dict[str, Any]] | None = None,
) -> str:
    """Build deterministic Paper Philosophy 16:9 HyperFrames HTML composition with GSAP choreography."""
    pal = _brand_pal(palette)
    pal["mustard"] = pal["ochre"]
    accent_map = {
        "terracotta": pal["terracotta"],
        "mustard": pal["ochre"],
        "ochre": pal["ochre"],
        "sage green": pal["sage"],
        "charcoal": pal["charcoal"],
    }

    eff_total = round(
        min(total_duration_sec, max_duration_sec) if max_duration_sec and max_duration_sec > 0 else total_duration_sec,
        3,
    )
    active_shots = [dict(sh) for sh in timeline_shots if sh["start"] < eff_total]
    for sh in active_shots:
        if sh["start"] + sh["duration"] > eff_total:
            sh["duration"] = round(max(0.25, eff_total - sh["start"]), 3)
            sh["end"] = eff_total
    active_chapters = [dict(ch) for ch in chapters if ch["start"] < eff_total - 0.8]

    shot_nodes: list[str] = []
    gsap_specs: list[dict[str, Any]] = []
    crossfade = 0.45

    for idx, sh in enumerate(active_shots):
        sid = sh["shot_id"]
        fade_tail = crossfade if idx < len(active_shots) - 1 else 0.0
        clip_dur = round(min(eff_total - sh["start"], sh["duration"] + fade_tail), 3)
        z = 10 + idx
        mot = _hero_motion_for_shot(sh, idx)
        accent_hex = accent_map.get(sh.get("accent", "charcoal"), pal["charcoal"])
        if sh["media_kind"] == "data_card":
            inner_html = _render_data_card_inner_html(
                str(sh.get("component_name") or "StatCounter"),
                dict(sh.get("component_props") or {}),
                accent_hex=accent_hex,
                palette=palette,
            )
            shot_nodes.append(
                f'<div id="shot-{html.escape(sid)}" class="clip shot-clip" '
                f'data-start="{sh["start"]:.3f}" data-duration="{clip_dur:.3f}" data-track-index="1" '
                f'style="z-index:{z};">'
                f'<span id="media-{html.escape(sid)}" class="paper-mat">{inner_html}</span>'
                f"</div>"
            )
            media_id = f"media-{sid}"
        elif sh["media_kind"] == "video":
            shot_nodes.append(
                f'<video id="shot-{html.escape(sid)}" class="clip shot-video" '
                f'src="{html.escape(sh["media_rel"])}" '
                f'data-start="{sh["start"]:.3f}" data-duration="{clip_dur:.3f}" data-track-index="1" '
                f'style="z-index:{z};" muted playsinline preload="metadata"></video>'
            )
            media_id = f"shot-{sid}"
        else:
            media_tag = (
                f'<img id="media-{html.escape(sid)}" class="shot-media" decoding="async" '
                f'src="{html.escape(sh["media_rel"])}" alt="{html.escape(sid)}" />'
            )
            hero_bar = (
                f'<span class="hero-accent-line" style="background:{accent_hex};"></span>'
                if sh.get("animate")
                else ""
            )
            shot_nodes.append(
                f'<div id="shot-{html.escape(sid)}" class="clip shot-clip" '
                f'data-start="{sh["start"]:.3f}" data-duration="{clip_dur:.3f}" data-track-index="1" '
                f'style="z-index:{z};">'
                f'<span class="paper-mat">{media_tag}{hero_bar}</span>'
                f"</div>"
            )
            media_id = f"media-{sid}"
        gsap_specs.append(
            {
                "id": f"shot-{sid}",
                "mediaId": media_id,
                "start": sh["start"],
                "dur": clip_dur,
                "crossfade": idx > 0,
                "isLast": idx == len(active_shots) - 1,
                **mot,
            }
        )

    chapter_nodes: list[str] = []
    for ch in active_chapters:
        ac_hex = accent_map.get(ch.get("accent", "charcoal"), pal["terracotta"])
        ch_dur = min(ch["duration"], max(0.8, eff_total - ch["start"]))
        chapter_nodes.append(
            f'<div id="{ch["id"]}" class="clip chapter-card" '
            f'data-start="{ch["start"]:.3f}" data-duration="{ch_dur:.3f}" data-track-index="3">'
            f'<span class="chapter-stripe" style="background:{ac_hex};"></span>'
            f'<span class="chapter-copy">'
            f'<span class="chapter-kicker">{html.escape(ch["kicker"])}</span>'
            f'<span class="chapter-title">{html.escape(ch["title"])}</span>'
            f"</span></div>"
        )
        ch["dur_clamped"] = ch_dur

    bgm_vol = round(10 ** (duck_db / 20.0), 3)
    bgm_tag = (
        f'<audio class="clip" src="{html.escape(bgm_rel)}" id="bgm-audio" data-start="0" data-duration="{eff_total:.3f}" data-volume="{bgm_vol}"></audio>'
        if has_bgm
        else ""
    )

    title_dur = min(4.2, max(1.5, eff_total - 0.3))
    # Long-form 16:9: NEVER burn in word-by-word karaoke captions (GEMINI.md Rule 3)
    cap_nodes_html, cap_specs = "", []
    cap_css = ""
    cap_js = ""
    grain_uri = _paper_grain_data_uri()
    specs_json = json.dumps({"shots": gsap_specs, "chapters": active_chapters, "total": eff_total, "titleDur": title_dur})

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>{html.escape(working_title)}</title>
  <link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Oswald:wght@700&display=swap" />
  <script src="https://cdn.jsdelivr.net/npm/gsap@3/dist/gsap.min.js"></script>
  <style>
    * {{ box-sizing: border-box; margin: 0; padding: 0; }}
    html, body {{
      width: 1920px; height: 1080px; overflow: hidden;
      background: {pal["cream"]};
      color: {pal["charcoal"]};
      font-family: "Georgia", "Times New Roman", serif;
    }}
    #root {{
      position: relative; width: 1920px; height: 1080px; overflow: hidden;
      background: {pal["cream"]};
    }}
    .clip {{ position: absolute; inset: 0; width: 100%; height: 100%; }}
    .shot-clip {{
      padding: 28px 34px;
      display: flex; align-items: center; justify-content: center;
      background: {pal["cream"]};
      visibility: hidden; contain: layout style paint;
    }}
    .paper-mat {{
      display: block; position: relative; width: 100%; height: 100%; overflow: hidden;
      border-radius: 6px;
      background: {pal["cream"]};
      box-shadow: 0 18px 46px rgba(35, 35, 35, 0.14), 0 0 0 1px rgba(35, 35, 35, 0.08);
    }}
    .shot-video {{
      inset: auto; left: 34px; top: 28px; width: 1852px; height: 1024px;
      object-fit: cover; display: block; border-radius: 6px;
      background: {pal["cream"]};
      box-shadow: 0 18px 46px rgba(35, 35, 35, 0.14), 0 0 0 1px rgba(35, 35, 35, 0.08);
      transform-origin: center center;
      visibility: hidden; contain: layout style paint;
    }}
    .shot-media {{
      width: 100%; height: 100%; object-fit: cover; display: block;
      transform-origin: center center;
      will-change: transform;
    }}
    .hero-accent-line {{
      display: block; position: absolute; left: 0; right: 0; bottom: 0; height: 5px; opacity: 0.9;
    }}
    .paper-grain {{
      position: absolute; inset: 0; pointer-events: none; z-index: 400;
      opacity: 0.22;
      background-image: url("{grain_uri}");
      background-repeat: repeat;
      background-size: 160px 160px;
    }}
    .vignette {{
      position: absolute; inset: 0; pointer-events: none; z-index: 410;
      background: radial-gradient(ellipse at center, rgba(35, 35, 35, 0) 62%, rgba(35, 35, 35, 0.12) 100%);
    }}
    .title-card {{
      position: absolute; left: 72px; top: 58px; bottom: auto; right: auto;
      width: auto; height: auto; z-index: 500; opacity: 0; visibility: hidden;
      contain: layout style paint;
      background: rgba(245, 239, 230, 0.95);
      border: 1.5px solid rgba(35, 35, 35, 0.18);
      border-left: 8px solid {pal["terracotta"]};
      padding: 22px 32px;
      box-shadow: 0 14px 32px rgba(35, 35, 35, 0.16);
      max-width: 980px;
    }}
    .title-kicker {{
      display: block; font-family: system-ui, -apple-system, sans-serif;
      font-size: 15px; font-weight: 700; letter-spacing: 0.16em;
      text-transform: uppercase; color: {pal["terracotta"]};
      margin-bottom: 8px;
    }}
    .title-main {{
      display: block; font-size: 40px; line-height: 1.18; font-weight: 700; color: {pal["charcoal"]};
    }}
    .chapter-card {{
      position: absolute; left: 68px; top: 58px; right: auto; bottom: auto;
      width: auto; height: auto; z-index: 510; opacity: 0; visibility: hidden;
      contain: layout style paint;
      display: flex; align-items: stretch;
      background: rgba(245, 239, 230, 0.94);
      border: 1.5px solid rgba(35, 35, 35, 0.16);
      box-shadow: 0 10px 26px rgba(35, 35, 35, 0.14);
    }}
    .chapter-stripe {{ display: block; width: 8px; }}
    .chapter-copy {{ display: block; padding: 14px 22px; }}
    .chapter-kicker {{
      display: block; font-family: system-ui, -apple-system, sans-serif;
      font-size: 13px; font-weight: 700; letter-spacing: 0.16em;
      text-transform: uppercase; color: rgba(35, 35, 35, 0.7);
      margin-bottom: 4px;
    }}
    .chapter-title {{
      display: block; font-size: 26px; font-weight: 700; color: {pal["charcoal"]};
    }}
    .progress-track {{
      position: absolute; left: 0; right: 0; bottom: 0; height: 4px; z-index: 550;
      background: rgba(35, 35, 35, 0.08);
    }}
    .progress-fill {{
      width: 100%; height: 100%; background: {pal["terracotta"]};
      transform-origin: left center; transform: scaleX(0);
    }}
    {cap_css}
  </style>
</head>
<body>
  <div id="root" class="composition" data-composition-id="root" data-start="0" data-duration="{eff_total:.3f}" data-width="1920" data-height="1080" data-fps="{fps}">
    {''.join(shot_nodes)}
    <div id="opening-title" class="clip title-card" data-start="0.250" data-duration="{title_dur:.3f}" data-track-index="4">
      <span class="title-kicker">PAPER PHILOSOPHY ESSAY</span>
      <span class="title-main">{html.escape(working_title)}</span>
    </div>
    {''.join(chapter_nodes)}
    <div class="progress-track"><div id="progress-fill" class="progress-fill"></div></div>
    {cap_nodes_html}
    <div class="paper-grain"></div>
    <div class="vignette"></div>
    <audio class="clip" src="./assets/narration.wav" id="narration-audio" data-start="0" data-duration="{eff_total:.3f}" data-track-index="5" data-volume="1"></audio>
    {bgm_tag}
  </div>
  <script>
    const CONFIG = {specs_json};
    const CAPS = {json.dumps(cap_specs)};
    const tl = gsap.timeline({{ paused: true }});

    for (const s of CONFIG.shots) {{
      const wrap = document.getElementById(s.id);
      const media = document.getElementById(s.mediaId);
      if (wrap) {{
        if (s.crossfade) {{
          tl.fromTo(wrap, {{ autoAlpha: 0 }}, {{ autoAlpha: 1, duration: 0.42, ease: "power2.out" }}, s.start);
        }} else {{
          tl.set(wrap, {{ autoAlpha: 1 }}, 0);
        }}
        if (!s.isLast) {{
          tl.set(wrap, {{ autoAlpha: 0 }}, s.start + s.dur);
        }}
      }}
      if (media) {{
        tl.fromTo(
          media,
          {{ scale: s.s0, x: s.x0, y: s.y0, rotation: s.r0 }},
          {{ scale: s.s1, x: s.x1, y: s.y1, rotation: s.r1, duration: s.dur, ease: "none" }},
          s.start
        );
      }}
    }}

    const titleCard = document.getElementById("opening-title");
    if (titleCard) {{
      tl.fromTo(titleCard, {{ autoAlpha: 0, y: 24 }}, {{ autoAlpha: 1, y: 0, duration: 0.55, ease: "power2.out" }}, 0.25);
      tl.to(titleCard, {{ autoAlpha: 0, y: -12, duration: 0.45, ease: "power2.in" }}, Math.max(0.9, CONFIG.titleDur - 0.25));
    }}

    for (const ch of CONFIG.chapters) {{
      const el = document.getElementById(ch.id);
      if (!el) continue;
      tl.fromTo(el, {{ autoAlpha: 0, x: -28 }}, {{ autoAlpha: 1, x: 0, duration: 0.42, ease: "power2.out" }}, ch.start);
      tl.to(el, {{ autoAlpha: 0, x: -16, duration: 0.35, ease: "power2.in" }}, ch.start + ch.dur_clamped - 0.35);
    }}

    const pFill = document.getElementById("progress-fill");
    if (pFill) {{
      tl.fromTo(pFill, {{ scaleX: 0 }}, {{ scaleX: 1, duration: CONFIG.total, ease: "none" }}, 0);
    }}
{cap_js}
    window.__timelines = window.__timelines || {{}};
    window.__timelines["root"] = tl;
  </script>
</body>
</html>
"""


def build_hyperframes_short(
    short_title: str,
    timeline_shots: list[dict[str, Any]],
    short_start: float,
    short_dur: float,
    srt_entries: list[dict[str, Any]],
    palette: dict[str, str] | None = None,
    fps: int = 24,
    caption_pages: list[dict[str, Any]] | None = None,
    audio_rel: str = "./assets/narration.wav",
    has_bgm: bool = False,
    bgm_rel: str = "./assets/bgm.mp3",
    duck_db: float = -12.0,
) -> str:
    """Build deterministic vertical 9:16 Paper Philosophy YouTube Short HTML/GSAP composition."""
    pal = _brand_pal(palette)
    short_end = short_start + short_dur
    sub_shots: list[dict[str, Any]] = []
    for sh in timeline_shots:
        if sh["end"] <= short_start or sh["start"] >= short_end:
            continue
        s0 = max(short_start, sh["start"]) - short_start
        s1 = min(short_end, sh["end"]) - short_start
        if s1 - s0 > 0.2:
            sub_shots.append({**sh, "rel_start": round(s0, 3), "rel_dur": round(s1 - s0, 3)})

    shot_nodes: list[str] = []
    gsap_shots: list[dict[str, Any]] = []
    for idx, sh in enumerate(sub_shots):
        sid = sh["shot_id"]
        tail = 0.35 if idx < len(sub_shots) - 1 else 0.0
        cdur = round(min(short_dur - sh["rel_start"], sh["rel_dur"] + tail), 3)
        mot = _hero_motion_for_shot(sh, idx)
        if sh["media_kind"] == "data_card":
            inner_html = _render_data_card_inner_html(
                str(sh.get("component_name") or "StatCounter"),
                dict(sh.get("component_props") or {}),
                accent_hex=pal["terracotta"],
                palette=palette,
            )
            shot_nodes.append(
                f'<div id="sshot-{html.escape(sid)}" class="clip stage-card-wrap" '
                f'data-start="{sh["rel_start"]:.3f}" data-duration="{cdur:.3f}" data-track-index="1" '
                f'style="z-index:{10 + idx};">'
                f'<span id="smedia-{html.escape(sid)}" class="stage-frame">{inner_html}</span>'
                f"</div>"
            )
            media_id = f"smedia-{sid}"
        elif sh["media_kind"] == "video":
            shot_nodes.append(
                f'<video id="sshot-{html.escape(sid)}" class="clip short-video" '
                f'src="{html.escape(sh["media_rel"])}" '
                f'data-start="{sh["rel_start"]:.3f}" data-duration="{cdur:.3f}" data-track-index="1" '
                f'style="z-index:{10 + idx};" muted playsinline preload="metadata"></video>'
            )
            media_id = f"sshot-{sid}"
        else:
            media_tag = f'<img id="smedia-{html.escape(sid)}" class="short-media" decoding="async" src="{html.escape(sh["media_rel"])}" alt="{html.escape(sid)}" />'
            shot_nodes.append(
                f'<div id="sshot-{html.escape(sid)}" class="clip stage-card-wrap" '
                f'data-start="{sh["rel_start"]:.3f}" data-duration="{cdur:.3f}" data-track-index="1" '
                f'style="z-index:{10 + idx};">'
                f'<span class="stage-frame">{media_tag}</span></div>'
            )
            media_id = f"smedia-{sid}"
        gsap_shots.append(
            {
                "id": f"sshot-{sid}",
                "mediaId": media_id,
                "start": sh["rel_start"],
                "dur": cdur,
                "crossfade": idx > 0,
                "isLast": idx == len(sub_shots) - 1,
                **mot,
            }
        )

    cap_nodes: list[str] = []
    gsap_caps: list[dict[str, Any]] = []
    for idx, cap in enumerate(srt_entries):
        if cap["start"] >= short_dur - 0.28:
            continue
        c_end = min(short_dur, cap["end"])
        c_dur = round(min(short_dur - cap["start"], max(0.25, c_end - cap["start"])), 3)
        cid = f"cap-{idx + 1}"
        cap_nodes.append(
            f'<div id="{cid}" class="clip cap-wrap" data-start="{cap["start"]:.3f}" data-duration="{c_dur:.3f}" data-track-index="3">'
            f'<span class="cap-box">{html.escape(cap["text"])}</span></div>'
        )
        gsap_caps.append({"id": cid, "start": cap["start"], "dur": c_dur})

    specs_json = json.dumps({"shots": gsap_shots, "caps": gsap_caps, "total": round(short_dur, 3)})

    tt_nodes_html, tt_specs = _caption_markup(caption_pages or [], "tt", short_dur)
    if tt_specs:
        cap_nodes = []
        gsap_caps = []
        specs_json = json.dumps({"shots": gsap_shots, "caps": gsap_caps, "total": round(short_dur, 3)})
    tt_css = _caption_css(76, 10, 300, 64, {**pal, "mustard": (palette or {}).get("mustard_gold", "#D9A441")}) if tt_specs else ""
    tt_js = _CAPTION_JS if tt_specs else ""
    grain_uri = _paper_grain_data_uri()

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>{html.escape(short_title)}</title>
  <link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Oswald:wght@700&display=swap" />
  <script src="https://cdn.jsdelivr.net/npm/gsap@3/dist/gsap.min.js"></script>
  <style>
    * {{ box-sizing: border-box; margin: 0; padding: 0; }}
    html, body {{
      width: 1080px; height: 1920px; overflow: hidden;
      background: {pal["cream"]}; color: {pal["charcoal"]};
      font-family: "Georgia", "Times New Roman", serif;
    }}
    #short {{ position: relative; width: 1080px; height: 1920px; overflow: hidden; background: {pal["cream"]}; }}
    .clip {{ position: absolute; inset: 0; width: 100%; height: 100%; }}
    .short-header {{
      position: absolute; top: 150px; left: 64px; right: 64px; z-index: 450; text-align: center;
    }}
    .short-kicker {{
      font-family: system-ui, -apple-system, sans-serif;
      font-size: 20px; font-weight: 700; letter-spacing: 0.16em; text-transform: uppercase;
      color: {pal["terracotta"]}; margin-bottom: 14px;
    }}
    .short-title {{
      font-size: 46px; line-height: 1.16; font-weight: 700; color: {pal["charcoal"]};
    }}
    .stage-card-wrap {{
      padding: 460px 44px 520px; display: flex; align-items: center; justify-content: center;
      background: {pal["cream"]};
      visibility: hidden; contain: layout style paint;
    }}
    .stage-frame {{
      display: block; width: 100%; height: 100%; overflow: hidden; border-radius: 10px;
      background: {pal["cream"]};
      box-shadow: 0 22px 48px rgba(35, 35, 35, 0.16), 0 0 0 1.5px rgba(35, 35, 35, 0.10);
    }}
    .short-video {{
      inset: auto; left: 44px; top: 460px; width: 992px; height: 940px;
      object-fit: cover; display: block; border-radius: 10px;
      background: {pal["cream"]};
      box-shadow: 0 22px 48px rgba(35, 35, 35, 0.16), 0 0 0 1.5px rgba(35, 35, 35, 0.10);
      transform-origin: center center;
      visibility: hidden; contain: layout style paint;
    }}
    .short-media {{ width: 100%; height: 100%; object-fit: cover; display: block; transform-origin: center center; will-change: transform; }}
    .cap-wrap {{
      top: auto; bottom: 200px; height: auto; left: 64px; right: 64px; width: auto;
      display: flex; justify-content: center; align-items: center; z-index: 500; opacity: 0; visibility: hidden;
      contain: layout style paint;
    }}
    .cap-box {{
      display: block; background: rgba(35, 35, 35, 0.92); color: {pal["cream"]};
      padding: 20px 30px; border-radius: 10px; text-align: center;
      font-size: 36px; line-height: 1.3; font-weight: 700;
      box-shadow: 0 12px 28px rgba(35, 35, 35, 0.22);
      border-bottom: 4px solid {pal["sage"]};
    }}
    .paper-grain {{
      position: absolute; inset: 0; pointer-events: none; z-index: 600;
      opacity: 0.22;
      background-image: url("{grain_uri}");
      background-repeat: repeat;
      background-size: 160px 160px;
    }}
    {tt_css}
  </style>
</head>
<body>
  <div id="short" class="composition" data-composition-id="short" data-start="0" data-duration="{short_dur:.3f}" data-width="1080" data-height="1920" data-fps="{fps}">
    {''.join(shot_nodes)}
    <div class="short-header">
      <div class="short-kicker">PAPER PHILOSOPHY</div>
      <div class="short-title">{html.escape(short_title)}</div>
    </div>
    {''.join(cap_nodes)}
    {tt_nodes_html}
    <div class="paper-grain"></div>
    <audio class="clip" src="{html.escape(audio_rel)}" id="narration-audio" data-start="0" data-media-start="{short_start:.3f}" data-duration="{short_dur:.3f}" data-track-index="5" data-volume="1"></audio>
    {f'<audio class="clip" src="{html.escape(bgm_rel)}" id="bgm-audio" data-start="0" data-duration="{short_dur:.3f}" data-track-index="6" data-volume="{10 ** (duck_db / 20):.3f}"></audio>' if has_bgm else ''}
  </div>
  <script>
    const SCONF = {specs_json};
    const CAPS = {json.dumps(tt_specs)};
    const tl = gsap.timeline({{ paused: true }});
    for (const s of SCONF.shots) {{
      const wrap = document.getElementById(s.id);
      const media = document.getElementById(s.mediaId);
      if (wrap) {{
        if (s.crossfade) {{
          tl.fromTo(wrap, {{ autoAlpha: 0 }}, {{ autoAlpha: 1, duration: 0.35, ease: "power2.out" }}, s.start);
        }} else {{
          tl.set(wrap, {{ autoAlpha: 1 }}, 0);
        }}
        if (!s.isLast) {{
          tl.set(wrap, {{ autoAlpha: 0 }}, s.start + s.dur);
        }}
      }}
      if (media) {{
        tl.fromTo(
          media,
          {{ scale: s.s0, x: s.x0, y: s.y0, rotation: s.r0 }},
          {{ scale: s.s1, x: s.x1, y: s.y1, rotation: s.r1, duration: s.dur, ease: "none" }},
          s.start
        );
      }}
    }}
    for (const c of SCONF.caps) {{
      const el = document.getElementById(c.id);
      if (!el) continue;
      tl.fromTo(el, {{ autoAlpha: 0, y: 12 }}, {{ autoAlpha: 1, y: 0, duration: 0.16, ease: "power2.out" }}, c.start);
      tl.to(el, {{ autoAlpha: 0, y: -6, duration: 0.14, ease: "power2.in" }}, c.start + Math.max(0.18, c.dur - 0.14));
    }}
{tt_js}
    window.__timelines = window.__timelines || {{}};
    window.__timelines["short"] = tl;
  </script>
</body>
</html>
"""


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
    """Return HyperFrames child-process TEMP/TMP directory, defaulting to D:\\hyperframes-tmp."""
    raw = os.getenv("HYPERFRAMES_TMP_DIR", "").strip()
    p = Path(raw) if raw else Path(r"D:\hyperframes-tmp")
    p.mkdir(parents=True, exist_ok=True)
    return p


def render_data_card_clip(
    shot: dict[str, Any],
    output_mp4: Path,
    fps: int = 24,
    quality: str = "standard",
    palette: dict[str, str] | None = None,
    workers: int | None = None,
    frames_cache_dir: Path | str | None = None,
    ctx: RunContext | None = None,
) -> Path:
    """Render a single data_card (or LayeredCutout) shot via targeted HyperFrames (--workers 2 --fps 24)."""
    used_fps = int(fps) if fps and int(fps) > 0 else 24
    used_quality = quality if quality in {"draft", "standard", "high"} else "standard"
    used_workers = int(workers) if workers and int(workers) > 0 else default_hyperframes_workers()
    cache_dir = Path(frames_cache_dir) if frames_cache_dir else default_hyperframes_cache_dir()
    cache_dir.mkdir(parents=True, exist_ok=True)
    tmp_root = default_hyperframes_tmp_dir()
    comp_name = str(shot.get("component_name") or ("LayeredCutout" if shot.get("visual_track") == "cutout_still" else "StatCounter"))
    comp_props = dict(shot.get("component_props") or {})
    if not comp_props and comp_name == "StatCounter":
        comp_props = {
            "value": str(shot.get("value") or shot.get("motif") or "DATA"),
            "label": str(shot.get("script_line") or shot.get("subject") or ""),
            "sublabel": str(shot.get("chapter") or ""),
        }
    dur = max(0.5, float(shot.get("duration_sec") or shot.get("hold_sec") or 4.0))
    sid = str(shot.get("id") or shot.get("shot_id") or "card")

    stage_dir = tmp_root / f"hf_shot_{sid}_{uuid.uuid4().hex[:8]}"
    stage_dir.mkdir(parents=True, exist_ok=True)
    output_mp4.parent.mkdir(parents=True, exist_ok=True)
    try:
        html_doc = render_component_document(
            component_name=comp_name,
            props=comp_props,
            duration_sec=dur,
            fps=used_fps,
            palette=palette,
        )
        (stage_dir / "index.html").write_text(html_doc, encoding="utf-8")
        _run_hf_render(
            [
                ".",
                "-c",
                "index.html",
                "-o",
                str(output_mp4.resolve()),
                "--fps",
                str(used_fps),
                "--workers",
                str(used_workers),
                "--frames-cache-dir",
                str(cache_dir),
                "--quality",
                used_quality,
            ],
            cwd=stage_dir,
            use_gpu=True,
            ctx=ctx,
        )
        return output_mp4
    finally:
        shutil.rmtree(stage_dir, ignore_errors=True)


def default_hyperframes_workers() -> int:
    """Choose worker count (default 2, overridable via HYPERFRAMES_WORKERS)."""
    raw = os.getenv("HYPERFRAMES_WORKERS", "").strip()
    if raw.isdigit() and int(raw) > 0:
        return min(12, int(raw))
    return 2


def _run_hf_cli(args: list[str], cwd: Path, ctx: RunContext | None = None) -> subprocess.CompletedProcess[str]:
    hf_tmp = default_hyperframes_tmp_dir()
    env = dict(os.environ)
    env["TEMP"] = str(hf_tmp)
    env["TMP"] = str(hf_tmp)
    env["TMPDIR"] = str(hf_tmp)
    cmd = [*_hf_cmd_prefix(), *args]
    res = subprocess.run(
        cmd,
        cwd=str(cwd),
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if res.returncode != 0:
        tail = "\n".join((res.stdout + "\n" + res.stderr).splitlines()[-25:])
        raise RuntimeError(f"hyperframes {' '.join(args)} failed (code {res.returncode}):\n{tail}")
    if ctx:
        ctx.check_cancelled()
    return res


def _run_hf_render(
    args: list[str],
    cwd: Path,
    use_gpu: bool = True,
    ctx: RunContext | None = None,
) -> subprocess.CompletedProcess[str]:
    """Run hyperframes render with fast JPG frame extraction and GPU encoding (+ CPU fallback)."""
    base_args = ["render", *args, "--video-frame-format", "jpg"]
    gpu_enabled = bool(use_gpu and has_hw_h264_encoder())
    if gpu_enabled:
        try:
            return _run_hf_cli([*base_args, "--gpu"], cwd=cwd, ctx=ctx)
        except RuntimeError as exc:
            logger.warning("HyperFrames --gpu render failed (%s); retrying with CPU encoder.", exc)
    return _run_hf_cli(base_args, cwd=cwd, ctx=ctx)


_AUDIO_EXTS = {".wav", ".mp3", ".m4a", ".flac"}


def _hf_visual_fingerprint(html_str: str, assets_dir: Path, fps: int, quality: str) -> str:
    """Compute a content hash of visual composition + visual assets, ignoring audio/BGM tags."""
    visual_html = re.sub(r"<audio\b[^>]*>.*?</audio>", "", html_str, flags=re.I | re.S)
    h = hashlib.sha256()
    h.update(f"fps={fps};quality={quality}\n".encode("utf-8"))
    h.update(visual_html.encode("utf-8"))
    if assets_dir.exists():
        for p in sorted(assets_dir.iterdir()):
            if not p.is_file() or p.suffix.lower() in _AUDIO_EXTS:
                continue
            st = p.stat()
            h.update(f"\n{p.name}:{st.st_size}:{st.st_mtime_ns}".encode("utf-8"))
    return h.hexdigest()


def _fast_remux_audio_only(
    existing_mp4: Path,
    narration_wav: Path,
    bgm_path: Path | None,
    duck_db: float,
    out_mp4: Path,
    ctx: RunContext | None = None,
) -> None:
    """Instant audio-only remix preserving the rendered HyperFrames video stream via -c:v copy."""
    from .media import run_ffmpeg

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    total_dur = probe_duration(existing_mp4)
    tmp_in = out_mp4.with_name(f"._vcopy_{out_mp4.name}")
    shutil.copy2(existing_mp4, tmp_in)
    try:
        if bgm_path and bgm_path.exists():
            af = (
                f"[1:a]aresample=48000[narr];"
                f"[2:a]aresample=48000,volume={duck_db}dB[bgm];"
                f"[narr][bgm]amix=inputs=2:duration=first:dropout_transition=2[a]"
            )
            run_ffmpeg(
                [
                    "-i", str(tmp_in),
                    "-i", str(narration_wav),
                    "-stream_loop", "-1", "-i", str(bgm_path),
                    "-filter_complex", af,
                    "-map", "0:v", "-map", "[a]",
                    "-t", f"{total_dur:.3f}",
                    "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart",
                    str(out_mp4),
                ],
                ctx=ctx,
            )
        else:
            run_ffmpeg(
                [
                    "-i", str(tmp_in),
                    "-i", str(narration_wav),
                    "-map", "0:v", "-map", "1:a",
                    "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-shortest", "-movflags", "+faststart",
                    str(out_mp4),
                ],
                ctx=ctx,
            )
    finally:
        tmp_in.unlink(missing_ok=True)


def prepare_hyperframes_workspace(
    slug: str,
    max_duration_sec: float | None = None,
    captions: bool = True,
    auto_transcribe: bool = False,
    fps: int | None = None,
    quality: str = "standard",
) -> dict[str, Any]:
    """Generate the HyperFrames compositions and stage assets for a project without rendering."""
    pdir = project_dir(slug)
    style = load_style_bible()
    fps = int(fps) if fps and int(fps) > 0 else int(style["assembly"]["fps"])
    duck_db = float(style["assembly"]["music_duck_db"])
    short_max = float(style["assembly"]["short_max_duration_sec"])
    palette = style.get("palette") or {}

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
    shots_json = vis_dir / "flow_shots.json"
    if shots_json.exists():
        flow_shots = json.loads(shots_json.read_text(encoding="utf-8")).get("shots", [])
    elif any(vis_dir.glob("S01_*")):
        from .flow_pack import plan_flow_shots

        dur_map = {
            str(b["beat_id"]): float(b["duration_sec"])
            for b in (timings.get("beats") or [])
            if b.get("beat_id")
        }
        flow_shots = plan_flow_shots(script, durations=dur_map or None, audio_synced=bool(dur_map))
    else:
        flow_shots = []

    render_dir = pdir / "06_render"
    hf_dir = render_dir / "hyperframes"
    assets_dir = hf_dir / "assets"
    render_dir.mkdir(parents=True, exist_ok=True)
    assets_dir.mkdir(parents=True, exist_ok=True)

    timeline_shots, chapters = _build_timeline_items(script, timings, flow_shots, vis_dir, assets_dir)
    _stage_file(narration_wav, assets_dir / "narration.wav")

    total_dur = max((sh["end"] for sh in timeline_shots), default=float(timings.get("total_duration_sec", 60.0)))
    if not max_duration_sec:
        wav_dur = probe_duration(narration_wav)
        if wav_dur > 1.0:
            total_dur = max(total_dur, wav_dur)

    bgm_src = _find_bg_music(slug, "main")
    bgm_rel = ""
    if bgm_src is not None:
        eff_dur = min(total_dur, max_duration_sec) if max_duration_sec and max_duration_sec > 0 else total_dur
        prepare_looped_bgm(bgm_src, eff_dur, assets_dir / "bgm.mp3")
        bgm_rel = "./assets/bgm.mp3"

    # 16:9 never receives word-by-word karaoke captions; load caption pages strictly for the 9:16 Short
    caption_pages = load_caption_pages(pdir / "04_audio", timings["beats"], auto_transcribe=auto_transcribe)

    index_html = build_hyperframes_16x9(
        working_title=script.working_title,
        timeline_shots=timeline_shots,
        chapters=chapters,
        total_duration_sec=total_dur,
        palette=palette,
        has_bgm=bool(bgm_rel),
        bgm_rel=bgm_rel or "./assets/bgm.mp3",
        duck_db=duck_db,
        fps=fps,
        max_duration_sec=max_duration_sec,
        caption_pages=None,
    )
    for old_html in hf_dir.glob("*.html"):
        old_html.unlink(missing_ok=True)
    comp_path = hf_dir / "index.html"
    comp_path.write_text(index_html, encoding="utf-8")

    short_beats = [b for b in timings["beats"] if b.get("is_short_highlight")] or timings["beats"][:4]
    short_start = float(short_beats[0]["start_sec"])
    short_end = float(short_beats[-1]["end_sec"])
    short_dur = min(short_max, max(5.0, short_end - short_start))
    srt_path = pdir / "04_audio" / "short_subtitles.srt"
    srt_entries = _parse_srt_entries(srt_path.read_text(encoding="utf-8")) if srt_path.exists() else []
    short_html = build_hyperframes_short(
        short_title=script.short_title or script.working_title,
        timeline_shots=timeline_shots,
        short_start=short_start,
        short_dur=short_dur,
        srt_entries=srt_entries,
        palette=palette,
        fps=fps,
        caption_pages=slice_pages(caption_pages, short_start, short_dur),
        has_bgm=bool(bgm_rel),
        bgm_rel=bgm_rel or "./assets/bgm.mp3",
        duck_db=duck_db,
    )
    hf_short_dir = render_dir / "hyperframes_short"
    short_assets_dir = hf_short_dir / "assets"
    short_assets_dir.mkdir(parents=True, exist_ok=True)
    for asset_file in assets_dir.iterdir():
        if asset_file.is_file():
            _stage_file(asset_file, short_assets_dir / asset_file.name)
    for old_html in hf_short_dir.glob("*.html"):
        old_html.unlink(missing_ok=True)
    short_comp_path = hf_short_dir / "index.html"
    short_comp_path.write_text(short_html, encoding="utf-8")

    return {
        "hf_dir": hf_dir,
        "hf_short_dir": hf_short_dir,
        "comp_path": comp_path,
        "short_comp_path": short_comp_path,
        "fps": fps,
        "total_duration_sec": total_dur,
        "short_duration_sec": short_dur,
        "shot_count": len(timeline_shots),
        "visual_fingerprint": _hf_visual_fingerprint(index_html, assets_dir, fps, quality),
        "short_visual_fingerprint": _hf_visual_fingerprint(short_html, short_assets_dir, fps, quality),
        "narration_wav": narration_wav,
        "bgm_path": bgm_src,
        "duck_db": duck_db,
    }


def render_hyperframes_project(
    slug: str,
    quality: str = "standard",
    workers: int | None = None,
    max_duration_sec: float | None = None,
    captions: bool = True,
    fps: int | None = None,
    include_short: bool = True,
    frames_cache_dir: Path | str | None = None,
    ctx: RunContext | None = None,
) -> dict[str, Any]:
    """Build and locally render 16:9 YouTube master (and optionally 9:16 Short) using HyperFrames."""
    run_ctx = ctx or NOOP_CTX
    t0 = time.monotonic()
    used_workers = int(workers) if workers and int(workers) > 0 else default_hyperframes_workers()
    used_quality = quality if quality in {"draft", "standard", "high"} else "standard"
    run_ctx.progress(8, "Building HyperFrames HTML/CSS/GSAP editorial compositions...")
    prep = prepare_hyperframes_workspace(
        slug,
        max_duration_sec=max_duration_sec,
        captions=captions,
        auto_transcribe=captions,
        fps=fps,
        quality=used_quality,
    )
    hf_dir: Path = prep["hf_dir"]
    comp_path: Path = prep["comp_path"]
    fps: int = prep["fps"]
    cache_dir = Path(frames_cache_dir) if frames_cache_dir else default_hyperframes_cache_dir()
    cache_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = default_hyperframes_tmp_dir()
    for stale in tmp_dir.glob("hf-render-*"):
        if stale.is_dir():
            shutil.rmtree(stale, ignore_errors=True)
    render_dir = project_dir(slug) / "06_render"

    if max_duration_sec:
        pilot_mp4 = render_dir / f"preview_hyperframes_{int(round(max_duration_sec))}s.mp4"
        run_ctx.progress(25, f"Rendering {int(round(max_duration_sec))}s HyperFrames pilot MP4 ({used_workers}w, {used_quality})...")
        _run_hf_render(
            [
                ".",
                "-c",
                comp_path.name,
                "-o",
                str(pilot_mp4),
                "--fps",
                str(fps),
                "--quality",
                used_quality,
                "--workers",
                str(used_workers),
                "--frames-cache-dir",
                str(cache_dir),
            ],
            cwd=hf_dir,
            ctx=run_ctx,
        )
        render_time_sec = round(time.monotonic() - t0, 2)
        run_ctx.progress(100, f"Rendered {pilot_mp4.name} in {render_time_sec:.1f}s")
        return {
            "slug": slug,
            "engine": "hyperframes",
            "pilot_mp4": str(pilot_mp4),
            "duration_sec": round(probe_duration(pilot_mp4), 2),
            "render_time_sec": render_time_sec,
        }

    final_16x9 = render_dir / "final_16x9.mp4"
    short_9x16 = render_dir / "short_9x16.mp4"
    hf_cache_path = render_dir / "_hf_visual_cache.json"
    hf_cache: dict[str, str] = {}
    if hf_cache_path.exists():
        try:
            loaded_cache = json.loads(hf_cache_path.read_text(encoding="utf-8"))
            if isinstance(loaded_cache, dict):
                hf_cache = {str(k): str(v) for k, v in loaded_cache.items()}
        except Exception:
            hf_cache = {}

    visual_fp = str(prep.get("visual_fingerprint") or "")
    fast_audio_remix = False
    if (
        visual_fp
        and final_16x9.exists()
        and final_16x9.stat().st_size > 1024
        and hf_cache.get("final_16x9") == visual_fp
    ):
        run_ctx.progress(45, "Visuals unchanged — fast-remixing narration & music onto existing 16:9 HyperFrames render...")
        _fast_remux_audio_only(
            final_16x9,
            prep["narration_wav"],
            prep.get("bgm_path"),
            float(prep.get("duck_db", -12.0)),
            final_16x9,
            ctx=run_ctx,
        )
        fast_audio_remix = True
    else:
        run_ctx.progress(24, f"Rendering full 16:9 editorial master via HyperFrames ({used_workers}w, {used_quality})...")
        _run_hf_render(
            [
                ".",
                "-c",
                "index.html",
                "-o",
                str(final_16x9),
                "--fps",
                str(fps),
                "--quality",
                used_quality,
                "--workers",
                str(used_workers),
                "--frames-cache-dir",
                str(cache_dir),
            ],
            cwd=hf_dir,
            ctx=run_ctx,
        )
        if visual_fp:
            hf_cache["final_16x9"] = visual_fp
            hf_cache_path.write_text(json.dumps(hf_cache, indent=2), encoding="utf-8")

    from .short_branch import assemble_short_branch, has_short_branch_ready

    short_branch_used = False
    if not include_short:
        run_ctx.progress(95, "Skipping 9:16 Short (handled in dedicated Short Branch)...")
    elif has_short_branch_ready(slug):
        run_ctx.progress(72, "Rendering standalone 9:16 YouTube Short branch via HyperFrames...")
        assemble_short_branch(
            slug,
            preview_placeholders=False,
            engine="hyperframes",
            captions=captions,
            fps=fps,
            quality=used_quality,
            mirror_to_main_render=True,
            ctx=run_ctx,
        )
        short_branch_used = True
    else:
        hf_short_dir: Path = prep["hf_short_dir"]
        run_ctx.progress(72, f"Rendering 9:16 YouTube Short via HyperFrames ({used_workers}w, {used_quality})...")
        _run_hf_render(
            [
                ".",
                "-c",
                "index.html",
                "-o",
                str(short_9x16),
                "--fps",
                str(fps),
                "--quality",
                used_quality,
                "--workers",
                str(used_workers),
                "--frames-cache-dir",
                str(cache_dir),
            ],
            cwd=hf_short_dir,
            ctx=run_ctx,
        )

    short_exists = short_9x16.exists()
    render_time_sec = round(time.monotonic() - t0, 2)
    update_project_state(
        slug,
        "assemble",
        "done",
        {
            "final_16x9": str(final_16x9),
            "short_9x16": str(short_9x16) if short_exists else "",
            "preview_placeholders": False,
            "engine": "hyperframes",
            "quality": used_quality,
            "workers": used_workers,
            "short_branch_used": short_branch_used,
            "fast_audio_remix": fast_audio_remix,
            "render_time_sec": render_time_sec,
        },
    )
    run_ctx.progress(
        100,
        f"Rendered HyperFrames 16:9 YouTube master in {render_time_sec:.1f}s"
        if not include_short
        else f"Rendered HyperFrames 16:9 YouTube master & 9:16 Short in {render_time_sec:.1f}s",
    )
    return {
        "slug": slug,
        "engine": "hyperframes",
        "final_16x9": str(final_16x9),
        "short_9x16": str(short_9x16) if short_exists else None,
        "duration_16x9_sec": round(probe_duration(final_16x9), 2),
        "duration_9x16_sec": round(probe_duration(short_9x16), 2) if short_exists else 0.0,
        "fast_audio_remix": fast_audio_remix,
        "render_time_sec": render_time_sec,
    }
