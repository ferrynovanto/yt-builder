"""Unified Vox + Tactile Evidence Desk HyperFrames engine (10-min scalable + VoxConfig-driven)."""

from __future__ import annotations

import html
import json
import logging
import math
import os
import shutil
import struct
import subprocess
import time
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .choreography import (
    ChoreographyPlan,
    ChoreographyScene,
    SfxCueModel,
    VoxConfig,
    WordTriggerModel,
    load_vox_config,
)
from .config import (
    BRAND_DIR,
    ROOT_DIR,
    SHARED_HERO_DIR,
    SHARED_PROPS_CUT_DIR,
    SHARED_SCENES_DIR,
    project_dir,
)
from .hyperframes_render import (
    _hf_cmd_prefix,
    default_hyperframes_cache_dir,
    default_hyperframes_tmp_dir,
    default_hyperframes_workers,
)

logger = logging.getLogger(__name__)

_FONT_DISPLAY = "Arial, sans-serif"
_FONT_MONO = "'Courier New', Courier, monospace"
_FONT_SERIF = "Georgia, 'Times New Roman', serif"

_PALETTE = {
    "parchment": "#EFE6D3",
    "sticker": "#F4ECE0",
    "terracotta": "#C4684A",
    "terracotta_dark": "#8A3B24",
    "ochre": "#D4A23C",
    "charcoal": "#2B2B2B",
    "ink": "#221D18",
}

_INLINE_BYTES_CAP = 1_450_000


@dataclass(frozen=True)
class SfxEvent:
    """Single frame-synced foley SFX cue."""

    time_sec: float
    sfx_type: str
    gain: float = 0.40

    def to_dict(self) -> dict[str, Any]:
        return {
            "time_sec": round(float(self.time_sec), 3),
            "sfx_type": str(self.sfx_type),
            "gain": round(float(self.gain), 3),
        }


def _stage_asset(src: Path, dst: Path) -> str:
    """Copy asset into composition assets/ while capping JPEGs AND RGBA PNGs < 1.45 MB."""
    if not src.exists() or not src.is_file():
        return ""
    dst.parent.mkdir(parents=True, exist_ok=True)
    ext = src.suffix.lower()

    if src.stat().st_size > _INLINE_BYTES_CAP and ext in {".jpg", ".jpeg", ".png"}:
        from PIL import Image

        with Image.open(src) as im:
            if ext in {".jpg", ".jpeg"}:
                work = im.convert("RGB")
                work.thumbnail((1920, 1080), Image.Resampling.LANCZOS)
                quality = 84
                while quality >= 54:
                    work.save(dst, format="JPEG", quality=quality, optimize=True)
                    if dst.stat().st_size <= _INLINE_BYTES_CAP:
                        break
                    quality -= 8
            else:
                work = im.convert("RGBA")
                max_dim = 1600
                while max_dim >= 640:
                    resized = work.copy()
                    resized.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
                    resized.save(dst, format="PNG", optimize=True)
                    if dst.stat().st_size <= _INLINE_BYTES_CAP:
                        break
                    max_dim = int(max_dim * 0.8)
    else:
        shutil.copy2(src, dst)

    return f"./assets/{dst.parent.name}/{dst.name}" if dst.parent.name != "assets" else f"./assets/{dst.name}"


def _resolve_prop_path(prop_name: str, props_cut_dir: Path) -> Path:
    """Resolve cutout prop: shared props_cut/ -> project props_cut/ -> brand/assets/kit/."""
    clean = Path(prop_name).name
    for cand in (
        SHARED_PROPS_CUT_DIR / clean,
        props_cut_dir / clean,
        BRAND_DIR / "assets" / "kit" / clean,
    ):
        if cand.exists() and cand.is_file():
            return cand
    return SHARED_PROPS_CUT_DIR / clean


def _resolve_scene_path(scene_name: str, scenes_dir: Path) -> Path:
    """Resolve scene plate: shared scenes/ -> project scenes/."""
    clean = Path(scene_name).name
    for d in (SHARED_SCENES_DIR, scenes_dir):
        cand = d / clean
        if cand.exists() and cand.is_file():
            return cand
    stem = Path(clean).stem.lower()
    for d in (SHARED_SCENES_DIR, scenes_dir):
        if d.exists():
            for p in d.iterdir():
                if p.is_file() and p.stem.lower() == stem:
                    return p
    return SHARED_SCENES_DIR / clean


def _resolve_hero_path(video_name: str, pdir: Path) -> Path:
    """Resolve hero video: shared hero/ -> project 05_visuals/hero/."""
    clean = Path(video_name).name
    for cand in (SHARED_HERO_DIR / clean, pdir / "05_visuals" / "hero" / clean):
        if cand.exists() and cand.is_file():
            return cand
    return SHARED_HERO_DIR / clean


def _stage_kit_assets(staged_assets_dir: Path) -> dict[str, str]:
    """Stage all permanent Tactile Kit PNGs and Color-World textures."""
    kit_dir = BRAND_DIR / "assets" / "kit"
    tex_dir = BRAND_DIR / "assets" / "textures"
    out: dict[str, str] = {}

    for name in (
        "legal_pad.png",
        "manila_folder.png",
        "matte_black_torn.png",
        "matte_grid_torn.png",
        "matte_ochre_torn.png",
        "gaffer_tape_red.png",
        "pushpin_red.png",
    ):
        out[name] = _stage_asset(kit_dir / name, staged_assets_dir / "kit" / name)

    for name in (
        "world_warm_map.jpg",
        "world_noir_archival.jpg",
        "world_crimson_halftone.jpg",
    ):
        out[name] = _stage_asset(tex_dir / name, staged_assets_dir / "textures" / name)

    grain_src = BRAND_DIR / "overlays" / "paper_grain.png"
    out["paper_grain.png"] = _stage_asset(grain_src, staged_assets_dir / "textures" / "paper_grain.png")
    return out


def _render_pushpin_html(pin_rel: str, left_px: int, top_px: int, extra_cls: str = "", elem_id: str = "") -> str:
    """Render pushpin_red.png clipped (~45% bottom needle hidden), angled ~22deg, with entry contact shadow."""
    if not pin_rel:
        return ""
    id_attr = f' id="{html.escape(elem_id)}"' if elem_id else ""
    return (
        f'<div class="pin-mount {html.escape(extra_cls)}"{id_attr} style="left:{left_px}px;top:{top_px}px;">'
        f'<div class="pin-contact-shadow"></div>'
        f'<div class="pin-clip"><div class="pin-img" style="background-image:url(\'{pin_rel}\');"></div></div>'
        f'</div>'
    )


def _backdrop_layer_html(
    color_world: str,
    kit: dict[str, str],
    cfg: VoxConfig,
    bg_rel: str = "",
    scene_idx: int = 0,
) -> str:
    """Render per-scene Color-World backdrop driven by VoxConfig."""
    bid = f"bg-world-{scene_idx:02d}"
    v = cfg.visuals
    if color_world == "noir_charcoal":
        tex = kit.get("world_noir_archival.jpg", "")
        style = (
            f"background-image:url('{tex}');background-size:cover;background-position:center;"
            f"filter:brightness({v.noir_brightness});transform:scale(1.06);"
        )
    elif color_world == "editorial_crimson":
        tex = kit.get("world_crimson_halftone.jpg", "")
        style = (
            f"background-image:url('{tex}');background-size:cover;background-position:center;"
            f"transform:scale({v.crimson_overscan});"
        )
    elif color_world == "full_bleed_plate" and bg_rel:
        style = (
            f"background-image:linear-gradient(rgba(239,230,211,0.22), rgba(43,34,24,0.24)), url('{bg_rel}');"
            "background-size:cover;background-position:center;filter:sepia(0.30) contrast(1.04);transform:scale(1.06);"
        )
    else:
        tex = kit.get("world_warm_map.jpg", "")
        style = (
            f"background-image:url('{tex}');background-size:cover;background-position:center;"
            f"filter:brightness({v.warm_map_brightness});transform:scale(1.06);"
        )

    return (
        f'<div class="world-bg-wrap" id="{bid}">'
        f'<div class="world-bg-tex" style="{style}"></div>'
        f'</div>'
    )


def _render_editorial_notebook(sc: ChoreographyScene, sid: str, kit: dict[str, str]) -> tuple[str, dict[str, Any]]:
    pad_rel = kit.get("legal_pad.png", "")
    tape_rel = kit.get("gaffer_tape_red.png", "")
    pros = (sc.pro_entries or ["Take the job", "Get married"])[:2]
    cons = (sc.con_entries or ["Stay put", "Walk away"])[:2]
    right_hdr = sc.title or "THE RIGHT LIFE"

    dur = max(0.5, float(sc.end_sec) - float(sc.start_sec))
    html_out = f"""
    <div class="scene-stage" id="{sid}-stage">
      <div class="nb-pad-wrap" id="{sid}-pad">
        <div class="boil-matte"><img class="nb-pad-img" src="{pad_rel}" data-start="{sc.start_sec:.3f}" data-duration="{dur:.3f}" alt="Legal pad" /></div>
        <div class="nb-ink-header">
          <span>LEDGER &middot; NO. 01</span>
          <span>{html.escape(right_hdr)}</span>
        </div>
        <svg class="nb-center-svg" viewBox="0 0 16 620">
          <path id="{sid}-line" d="M 8 0 L 8 610" stroke="#1E1B18" stroke-width="6" stroke-linecap="round" fill="none" stroke-dasharray="615" stroke-dashoffset="615" />
        </svg>
        <div class="nb-stamp nb-pros" id="{sid}-pros">PROS</div>
        <div class="nb-stamp nb-cons" id="{sid}-cons">CONS</div>

        <div class="nb-entry" id="{sid}-p1" style="left:82px;top:268px;">+ {html.escape(pros[0])}</div>
        <div class="nb-entry" id="{sid}-p2" style="left:84px;top:418px;">+ {html.escape(pros[1])}</div>
        <div class="nb-entry nb-entry-con" id="{sid}-c1" style="left:364px;top:268px;">&minus; {html.escape(cons[0])}</div>
        <div class="nb-entry nb-entry-con" id="{sid}-c2" style="left:366px;top:418px;">&minus; {html.escape(cons[1])}</div>

        <svg class="nb-circle-svg" viewBox="0 0 566 276">
          <ellipse id="{sid}-circle" cx="283" cy="138" rx="268" ry="122" stroke="#C4684A" stroke-width="7" fill="none" stroke-dasharray="1340" stroke-dashoffset="1340" />
        </svg>
        {f'<div class="nb-tape-top" style="background-image:url(\'{tape_rel}\');"></div>' if tape_rel else ''}
      </div>
    </div>
    """
    return html_out, {"template": "editorial_notebook", "sid": sid, "triggers": [t.model_dump() for t in sc.word_triggers]}


def _render_split_verdict(sc: ChoreographyScene, sid: str, kit: dict[str, str]) -> tuple[str, dict[str, Any]]:
    folder_rel = kit.get("manila_folder.png", "")
    grid_rel = kit.get("matte_grid_torn.png", "")
    tape_rel = kit.get("gaffer_tape_red.png", "")
    pin_rel = kit.get("pushpin_red.png", "")

    a_kicker = sc.card_a_kicker or "FUTURE A · CHOSEN"
    a_title = sc.card_a_title or "The Life You Step Into"
    b_kicker = sc.card_b_kicker or "FUTURE B · UNLIVED"
    b_title = sc.card_b_title or "The Road You Leave Behind"

    html_out = f"""
    <div class="scene-stage" id="{sid}-stage">
      <div class="sv-cam" id="{sid}-cam">
        <div class="sv-header" id="{sid}-hdr" style="background-image:url('{grid_rel}');"><span>{html.escape(sc.title or 'THE COST OF CHOOSING')}</span></div>

        <div class="sv-dossier sv-left" id="{sid}-card-a">
          <div class="boil-matte">
            <div class="sv-folder-img" style="background-image:url('{folder_rel}');"></div>
            <div class="sv-slip-img" style="background-image:url('{grid_rel}');"></div>
          </div>
          <div class="sv-text-box">
            <div class="sv-kicker">{html.escape(a_kicker)}</div>
            <div class="sv-title">{html.escape(a_title)}</div>
          </div>
          {_render_pushpin_html(pin_rel, 330, -18)}
        </div>

        <div class="sv-dossier sv-right" id="{sid}-card-b">
          <div class="boil-matte">
            <div class="sv-folder-img" style="background-image:url('{folder_rel}');"></div>
            <div class="sv-slip-img" style="background-image:url('{grid_rel}');"></div>
          </div>
          <div class="sv-text-box">
            <div class="sv-kicker">{html.escape(b_kicker)}</div>
            <div class="sv-title">{html.escape(b_title)}</div>
          </div>
          <div class="sv-dim-wash" id="{sid}-b-dim"></div>
          <div class="sv-tape-x" id="{sid}-b-x">
            <div class="sv-tape-strip sv-tx-1" id="{sid}-x1" style="background-image:url('{tape_rel}');"></div>
            <div class="sv-tape-strip sv-tx-2" id="{sid}-x2" style="background-image:url('{tape_rel}');"></div>
          </div>
          {_render_pushpin_html(pin_rel, 330, -18)}
        </div>
      </div>
    </div>
    """
    return html_out, {"template": "split_verdict", "sid": sid, "triggers": [t.model_dump() for t in sc.word_triggers]}


def _render_evidence_stack(
    sc: ChoreographyScene,
    sid: str,
    kit: dict[str, str],
    props_cut_dir: Path,
    staged_assets_dir: Path,
) -> tuple[str, dict[str, Any]]:
    matte_map = {
        "grid": kit.get("matte_grid_torn.png", ""),
        "black": kit.get("matte_black_torn.png", ""),
        "ochre": kit.get("matte_ochre_torn.png", ""),
        "manila": kit.get("manila_folder.png", ""),
    }
    matte_cycle = ["grid", "black", "ochre"]
    tape_rel = kit.get("gaffer_tape_red.png", "")
    pin_rel = kit.get("pushpin_red.png", "")

    props = sc.props or ["prop_dashboard.png"]
    labels = sc.prop_labels or [Path(p).stem.replace("prop_", "").upper() for p in props]
    scene_dur = max(0.5, float(sc.end_sec) - float(sc.start_sec))
    step_dur = scene_dur / max(1, len(props))

    prop_cards_html: list[str] = []
    for pidx, prop_name in enumerate(props):
        p_src = _resolve_prop_path(prop_name, props_cut_dir)
        p_rel = _stage_asset(p_src, staged_assets_dir / "props" / p_src.name)
        m_key = sc.backing_matte if (pidx == 0 and sc.backing_matte in matte_map) else matte_cycle[pidx % len(matte_cycle)]
        m_rel = matte_map.get(m_key, kit.get("matte_grid_torn.png", ""))
        lbl = labels[pidx] if pidx < len(labels) else ""
        left_x = pidx * 1920
        rot_matte = -3.2 if pidx % 2 == 0 else 2.8
        rot_prop = 2.0 if pidx % 2 == 0 else -2.2

        raw_bg = sc.bg_headlines[pidx] if pidx < len(sc.bg_headlines) else (sc.bg_headline or lbl or "EVIDENCE")
        bg_word = html.escape(raw_bg.upper())
        string_svg = ""
        if sc.red_string_links and pidx > 0:
            string_svg = (
                f'<svg class="ev-string-svg" style="left:{left_x - 956}px;top:175px;width:1920px;height:200px;" viewBox="0 0 1920 200">'
                f'<path id="{sid}-str-{pidx}" d="M 0 34 Q 960 175 1920 34" stroke="#C4684A" stroke-width="5.5" '
                f'fill="none" stroke-linecap="round" stroke-dasharray="2050" stroke-dashoffset="2050" />'
                f'</svg>'
            )

        prop_cards_html.append(
            f'{string_svg}'
            f'<div class="ev-station" id="{sid}-st-{pidx}" style="left:{left_x}px;">'
            f'  <div class="ev-bg-type">{bg_word}</div>'
            f'  <div class="ev-matte-wrap" id="{sid}-mat-{pidx}" style="transform:rotate({rot_matte}deg);">'
            f'    <div class="boil-matte"><div class="ev-matte-img" style="background-image:url(\'{m_rel}\');"></div></div>'
            f'  </div>'
            f'  <div class="ev-prop-wrap" id="{sid}-prop-{pidx}" style="transform:rotate({rot_prop}deg);">'
            f'    <img class="ev-cutout" src="{p_rel}" data-start="{float(sc.start_sec) + pidx * step_dur:.3f}" data-duration="{step_dur:.3f}" alt="" />'
            f'  </div>'
            f'  <div class="ev-fg-wrap" id="{sid}-fg-{pidx}">'
            f'    <div class="ev-tape" style="background-image:url(\'{tape_rel}\');"></div>'
            f'    {_render_pushpin_html(pin_rel, 460, -28)}'
            f'    <div class="ev-stamp-torn"><span>{html.escape(lbl)}</span></div>'
            f'  </div>'
            f'</div>'
        )

    banner_html = ""
    if sc.banner_prefix or sc.banner_highlight:
        banner_html = (
            f'<div class="ev-banner-torn" id="{sid}-banner">'
            f'  <span>{html.escape(sc.banner_prefix)} </span>'
            f'  <span class="ev-hi-wrap">'
            f'    <span class="ev-hi-bar" id="{sid}-hibar"></span>'
            f'    <span class="ev-hi-txt">{html.escape(sc.banner_highlight)}</span>'
            f'  </span>'
            f'</div>'
        )

    world_w = max(1920, len(props) * 1920)
    html_out = f"""
    <div class="scene-stage" id="{sid}-stage">
      <div class="ev-desk-world" id="{sid}-world" style="width:{world_w}px;">
        {''.join(prop_cards_html)}
      </div>
      {banner_html}
    </div>
    """
    return html_out, {
        "template": sc.template,
        "sid": sid,
        "prop_count": len(props),
        "triggers": [t.model_dump() for t in sc.word_triggers],
    }


def _render_parallax_portrait(
    sc: ChoreographyScene,
    sid: str,
    kit: dict[str, str],
    props_cut_dir: Path,
    scenes_dir: Path,
    staged_assets_dir: Path,
) -> tuple[str, dict[str, Any]]:
    bg_name = sc.background_asset or "bg_copenhagen.jpg"
    bg_path = _resolve_scene_path(bg_name, scenes_dir)
    if not bg_path.exists():
        bg_path = next(SHARED_SCENES_DIR.glob("*.*"), next(scenes_dir.glob("*.*"), Path("missing")))
    bg_rel = _stage_asset(bg_path, staged_assets_dir / "scenes" / bg_path.name)

    fg_name = sc.props[0] if sc.props else "prop_kierkegaard.png"
    fg_path = _resolve_prop_path(fg_name, props_cut_dir)
    fg_rel = _stage_asset(fg_path, staged_assets_dir / "props" / fg_path.name)

    matte_rel = kit.get("matte_grid_torn.png", "")
    tape_rel = kit.get("gaffer_tape_red.png", "")
    pin_rel = kit.get("pushpin_red.png", "")

    kicker = sc.subtitle or "COPENHAGEN · EITHER / OR"
    nameplate = sc.title or "S\u00d8REN KIERKEGAARD \u00b7 1843"

    dur = max(0.5, float(sc.end_sec) - float(sc.start_sec))
    html_out = f"""
    <div class="scene-stage portrait-stage" id="{sid}-stage">
      <div class="portrait-world" id="{sid}-pworld">
        <div class="p-plane-bg" style="background-image:linear-gradient(rgba(239,230,211,0.22), rgba(32,24,16,0.28)), url('{bg_rel}');"></div>
        <div class="p-plane-fg">
          <img src="{fg_rel}" data-start="{sc.start_sec:.3f}" data-duration="{dur:.3f}" alt="{html.escape(nameplate)}" />
        </div>
        <div class="p-plane-plate" id="{sid}-plate">
          <div class="boil-matte"><div class="p-plate-matte" style="background-image:url('{matte_rel}');"></div></div>
          <div class="p-plate-content">
            <div class="p-plate-kicker">{html.escape(kicker)}</div>
            <div class="p-plate-name">{html.escape(nameplate)}</div>
            <div class="p-plate-rule" id="{sid}-rule"></div>
          </div>
          {f'<div class="p-plate-tape" style="background-image:url(\'{tape_rel}\');"></div>' if tape_rel else ''}
          {_render_pushpin_html(pin_rel, 48, -22)}
        </div>
      </div>
    </div>
    """
    return html_out, {"template": "parallax_portrait", "sid": sid, "triggers": [t.model_dump() for t in sc.word_triggers]}


def _render_stat_reveal(sc: ChoreographyScene, sid: str, kit: dict[str, str]) -> tuple[str, dict[str, Any]]:
    matte_rel = kit.get("matte_grid_torn.png", "")
    pin_rel = kit.get("pushpin_red.png", "")
    bar_rows = ""
    for idx, b in enumerate((sc.bars or [])[:4]):
        pct = max(8, min(100, int(b.get("pct", 60))))
        lbl = html.escape(str(b.get("label", f"Metric {idx+1}")))
        color = _PALETTE["terracotta"] if idx % 2 == 0 else _PALETTE["ochre"]
        bar_rows += (
            f'<div class="sr-bar-row"><div class="sr-bar-lbl">{lbl}</div>'
            f'<div class="sr-bar-track"><div class="sr-bar-fill" style="width:{pct}%;background:{color};"></div></div></div>'
        )
    html_out = f"""
    <div class="scene-stage" id="{sid}-stage" style="display:flex;align-items:center;justify-content:center;">
      <div class="sr-card" id="{sid}-card">
        <div class="boil-matte"><div class="sr-matte-bg" style="background-image:url('{matte_rel}');"></div></div>
        <div class="sr-inner">
          <div class="sr-value">{html.escape(sc.stat_value or sc.title or '01')}</div>
          <div class="sr-label">{html.escape(sc.subtitle or sc.narration_excerpt)}</div>
          {f'<div class="sr-bars">{bar_rows}</div>' if bar_rows else ''}
        </div>
        {_render_pushpin_html(pin_rel, 460, -24)}
      </div>
    </div>
    """
    return html_out, {"template": "stat_reveal", "sid": sid, "triggers": []}


def _render_archival_quote(sc: ChoreographyScene, sid: str, kit: dict[str, str]) -> tuple[str, dict[str, Any]]:
    matte_rel = kit.get("matte_ochre_torn.png", "") or kit.get("matte_grid_torn.png", "")
    pin_rel = kit.get("pushpin_red.png", "")
    html_out = f"""
    <div class="scene-stage" id="{sid}-stage" style="display:flex;align-items:center;justify-content:center;">
      <div class="aq-clipping" id="{sid}-card">
        <div class="boil-matte"><div class="sr-matte-bg" style="background-image:url('{matte_rel}');"></div></div>
        <div class="sr-inner">
          <div class="aq-kicker">ARCHIVAL CLIPPING</div>
          <div class="aq-quote-wrap">
            <div class="aq-highlight" id="{sid}-hi"></div>
            <blockquote class="aq-quote">&ldquo;{html.escape(sc.title or sc.narration_excerpt)}&rdquo;</blockquote>
          </div>
          {f'<div class="aq-attr">&mdash; {html.escape(sc.subtitle)}</div>' if sc.subtitle else ''}
        </div>
        {_render_pushpin_html(pin_rel, 480, -24)}
      </div>
    </div>
    """
    return html_out, {"template": "archival_quote", "sid": sid, "triggers": []}


def _render_hero_video(
    sc: ChoreographyScene,
    sid: str,
    pdir: Path,
    kit: dict[str, str],
    staged_assets_dir: Path,
) -> tuple[str, dict[str, Any]]:
    v_name = Path(sc.video_asset or "hero_01.mp4").name
    v_src = _resolve_hero_path(v_name, pdir)
    v_rel = _stage_asset(v_src, staged_assets_dir / "video" / v_src.name)
    matte_rel = kit.get("matte_grid_torn.png", "")
    dur = max(0.5, float(sc.end_sec) - float(sc.start_sec))
    video_tag = (
        f'<video class="hv-video" id="{sid}-video" src="{html.escape(v_rel)}" data-start="{sc.start_sec:.3f}" data-duration="{dur:.3f}" loop muted playsinline preload="auto"></video>'
        if v_rel
        else ""
    )
    plate = (
        f'<div class="hv-plate" style="background-image:url(\'{matte_rel}\');">{html.escape(sc.title)}</div>'
        if sc.title
        else ""
    )
    html_out = f'<div class="scene-stage" id="{sid}-stage">{video_tag}{plate}</div>'
    return html_out, {"template": "hero_video_insert", "sid": sid, "triggers": []}


def _shared_css(kit: dict[str, str], cfg: VoxConfig) -> str:
    grain_rel = kit.get("paper_grain.png", "")
    grain_bg = (
        f"background-image:url('{grain_rel}');background-size:460px 460px;opacity:0.12;"
        if grain_rel
        else "background-image:radial-gradient(rgba(32,24,16,0.22) 1px, transparent 1px);background-size:12px 12px;opacity:0.10;"
    )
    prop_h = int(1080 * (cfg.visuals.prop_viewport_height_pct / 100.0))
    return f"""
    * {{ box-sizing: border-box; margin: 0; padding: 0; }}
    html, body {{
      width: 1920px; height: 1080px; overflow: hidden;
      background: {_PALETTE['parchment']}; color: {_PALETTE['ink']};
      font-family: {_FONT_SERIF};
    }}
    #root {{ position: relative; width: 1920px; height: 1080px; overflow: hidden; }}
    .vox-scene-container {{ position: absolute; inset: 0; overflow: hidden; transform-origin: 960px 540px; }}
    .vox-scene-container:not(:first-child) {{ display: none; }}
    .shared-vignette {{ position: absolute; inset: 0; pointer-events: none; z-index: 850; box-shadow: inset 0 0 180px rgba(15,10,6,0.48); }}
    .world-bg-wrap {{ position: absolute; inset: 0; overflow: hidden; }}
    .world-bg-tex {{ position: absolute; inset: 0; }}
    .world-bg-vig {{ position: absolute; inset: 0; pointer-events: none; }}
    .scene-stage {{ position: absolute; inset: 0; overflow: hidden; transform-origin: 960px 540px; }}
    .boil-matte {{ position: relative; width: 100%; height: 100%; }}
    .p-plane-plate > .boil-matte, .sr-card > .boil-matte, .aq-clipping > .boil-matte {{ position: absolute; inset: 0; z-index: 0; pointer-events: none; }}
    .ed-grain-stepped {{ position: absolute; inset: -40px; {grain_bg} pointer-events: none; z-index: 900; }}

    .pin-mount {{ position: absolute; width: 88px; height: 90px; pointer-events: none; z-index: 60; transform: rotate(22deg); transform-origin: 44px 72px; }}
    .pin-contact-shadow {{ position: absolute; left: 32px; bottom: 8px; width: 28px; height: 12px; border-radius: 50%; background: rgba(15,10,6,0.55); box-shadow: 0 0 6px rgba(15,10,6,0.60); }}
    .pin-clip {{ position: absolute; left: 18px; top: 0; width: 52px; height: 76px; overflow: hidden; }}
    .pin-img {{ width: 52px; height: 150px; background-size: 100% auto; background-repeat: no-repeat; background-position: top center; filter: drop-shadow(3px 5px 6px rgba(15,10,6,0.45)); }}

    .nb-pad-wrap {{ position: absolute; left: 615px; top: 82px; width: 690px; height: 916px; filter: drop-shadow(0 32px 54px rgba(15,10,6,0.52)); transform-origin: center center; }}
    .nb-pad-img {{ width: 100%; height: 100%; object-fit: fill; display: block; }}
    .nb-ink-header {{ position: absolute; left: 38px; right: 38px; top: 26px; display: flex; justify-content: space-between; align-items: center; font-family: {_FONT_MONO}; font-size: 17px; font-weight: 700; letter-spacing: 0.1em; color: {_PALETTE['sticker']}; }}
    .nb-center-svg {{ position: absolute; left: 337px; top: 132px; width: 16px; height: 690px; overflow: visible; }}
    .nb-stamp {{ position: absolute; top: 146px; padding: 6px 22px; border: 4px solid #221D18; font-family: {_FONT_DISPLAY}; font-weight: 900; font-size: 40px; letter-spacing: 0.04em; color: #221D18; }}
    .nb-pros {{ left: 118px; }}
    .nb-cons {{ right: 112px; border-color: {_PALETTE['terracotta']}; color: {_PALETTE['terracotta']}; }}
    .nb-entry {{ position: absolute; font-family: {_FONT_SERIF}; font-style: italic; font-size: 27px; font-weight: 700; color: #1F1B17; }}
    .nb-entry-con {{ color: #7C2F1E; }}
    .nb-circle-svg {{ position: absolute; left: 62px; top: 230px; width: 566px; height: 276px; overflow: visible; }}
    .nb-tape-top {{ position: absolute; left: 245px; top: -24px; width: 200px; height: 52px; background-size: contain; background-repeat: no-repeat; background-position: center; transform: rotate(-3deg); filter: drop-shadow(0 6px 10px rgba(15,10,6,0.35)); }}

    .sv-cam {{ position: absolute; inset: 0; transform-origin: 960px 540px; }}
    .sv-header {{ position: absolute; left: 500px; top: 68px; width: 920px; text-align: center; padding: 26px 40px; background-size: 100% 100%; background-repeat: no-repeat; filter: drop-shadow(0 18px 36px rgba(10,6,4,0.52)); font-family: {_FONT_DISPLAY}; font-weight: 900; font-size: 46px; letter-spacing: 0.02em; color: {_PALETTE['ink']}; }}
    .sv-dossier {{ position: absolute; top: 248px; width: 740px; height: 520px; filter: drop-shadow(0 28px 50px rgba(10,6,4,0.58)); }}
    .sv-left {{ left: 145px; }}
    .sv-right {{ right: 145px; }}
    .sv-folder-img {{ position: absolute; inset: 0; width: 100%; height: 100%; background-size: 100% 100%; background-repeat: no-repeat; }}
    .sv-slip-img {{ position: absolute; left: 44px; top: 72px; width: 652px; height: 404px; background-size: 100% 100%; background-repeat: no-repeat; opacity: 0.94; transform: rotate(-1.2deg); }}
    .sv-text-box {{ position: absolute; left: 82px; top: 120px; width: 576px; height: 290px; display: flex; flex-direction: column; justify-content: center; gap: 24px; }}
    .sv-kicker {{ font-family: {_FONT_MONO}; font-size: 22px; font-weight: 700; letter-spacing: 0.12em; color: {_PALETTE['terracotta']}; }}
    .sv-title {{ font-family: {_FONT_DISPLAY}; font-weight: 900; font-size: 54px; line-height: 1.06; color: {_PALETTE['ink']}; }}
    .sv-dim-wash {{ position: absolute; inset: 22px 16px 14px 16px; background: rgba(18,16,14,0.62); pointer-events: none; }}
    .sv-tape-x {{ position: absolute; inset: 0; pointer-events: none; }}
    .sv-tape-strip {{ position: absolute; left: 70px; top: 184px; width: 600px; height: 152px; background-size: contain; background-repeat: no-repeat; background-position: center; filter: drop-shadow(0 10px 18px rgba(10,6,4,0.55)); }}
    .sv-tx-1 {{ transform: rotate(24deg); }}
    .sv-tx-2 {{ transform: rotate(-24deg); }}

    .ev-desk-world {{ position: absolute; left: 0; top: 0; height: 1080px; }}
    .ev-station {{ position: absolute; top: 0; width: 1920px; height: 1080px; }}
    .ev-bg-type {{ position: absolute; left: 60px; right: 60px; top: 24px; z-index: 10; text-align: center; font-family: {_FONT_DISPLAY}; font-weight: 900; font-size: 168px; line-height: 0.92; letter-spacing: -0.02em; color: rgba(250,246,238,0.25); pointer-events: none; }}
    .ev-string-svg {{ position: absolute; z-index: 15; overflow: visible; pointer-events: none; }}
    .ev-matte-wrap {{ position: absolute; left: 480px; top: 195px; width: 960px; height: 560px; z-index: 20; filter: drop-shadow(0 24px 44px rgba(15,10,6,0.45)); }}
    .ev-matte-img {{ width: 100%; height: 100%; background-size: contain; background-repeat: no-repeat; background-position: center; }}
    .ev-prop-wrap {{ position: absolute; left: 560px; top: 185px; width: 800px; height: 540px; z-index: 30; display: flex; align-items: center; justify-content: center; filter: drop-shadow(0 30px 46px rgba(15,10,6,0.48)); }}
    .ev-cutout {{ max-width: 100%; max-height: {prop_h}px; object-fit: contain; }}
    .ev-fg-wrap {{ position: absolute; left: 460px; top: 165px; width: 1000px; height: 680px; z-index: 40; pointer-events: none; }}
    .ev-tape {{ position: absolute; left: 400px; top: 16px; width: 200px; height: 52px; background-size: contain; background-repeat: no-repeat; background-position: center; transform: rotate(-4deg); filter: drop-shadow(0 6px 12px rgba(15,10,6,0.38)); }}
    .ev-stamp-torn {{
      position: absolute; left: 190px; bottom: 28px; width: 620px; text-align: center;
      padding: 15px 30px; background: {_PALETTE['sticker']};
      border: 2px solid rgba(34,29,24,0.28);
      box-shadow: 0 16px 32px rgba(15,10,6,0.42);
      font-family: {_FONT_MONO}; font-size: 33px; font-weight: 700; letter-spacing: 0.06em; color: {_PALETTE['ink']};
    }}
    .ev-banner-torn {{
      position: absolute; left: 260px; bottom: 52px; width: 1400px; z-index: 50;
      padding: 18px 34px; background: {_PALETTE['sticker']};
      border: 2px solid rgba(34,29,24,0.30);
      box-shadow: 0 20px 42px rgba(15,10,6,0.45);
      text-align: center; font-family: {_FONT_DISPLAY}; font-weight: 900; font-size: 44px; letter-spacing: 0.01em; color: {_PALETTE['ink']};
    }}
    .ev-hi-wrap {{ position: relative; display: inline-block; padding: 0 10px; }}
    .ev-hi-bar {{ position: absolute; inset: 2px 0; background: rgba(212,162,60,0.50); transform-origin: left center; z-index: 0; }}
    .ev-hi-txt {{ position: relative; z-index: 1; }}

    .portrait-stage {{ perspective: 1200px; }}
    .portrait-world {{ position: absolute; inset: 0; transform-style: preserve-3d; }}
    .p-plane-bg {{ position: absolute; left: -140px; top: -90px; width: 2200px; height: 1260px; transform: translateZ(-140px) scale(1.14); background-size: cover; background-position: center; filter: sepia(0.32) contrast(1.04); }}
    /* Anchored ~35px lower so lower-left chair notch stays cleanly off-screen from 35.0s */
    .p-plane-fg {{ position: absolute; left: 50%; bottom: -118px; width: 820px; height: 980px; margin-left: -410px; transform: translateZ(0px); display: flex; align-items: flex-end; justify-content: center; pointer-events: none; }}
    .p-plane-fg img {{ height: 100%; width: auto; object-fit: contain; object-position: bottom center; filter: drop-shadow(0 28px 46px rgba(15,10,6,0.52)); }}
    .p-plane-plate {{ position: absolute; left: 96px; bottom: 96px; width: 840px; height: 220px; transform: translateZ(90px); filter: drop-shadow(0 24px 44px rgba(15,10,6,0.48)); }}
    .p-plate-matte {{ position: absolute; inset: 0; width: 100%; height: 100%; background-size: 100% 100%; background-repeat: no-repeat; }}
    .p-plate-content {{ position: relative; padding: 42px 52px; z-index: 5; }}
    .p-plate-kicker {{ font-family: {_FONT_MONO}; font-size: 20px; font-weight: 700; letter-spacing: 0.14em; color: {_PALETTE['terracotta_dark']}; margin-bottom: 6px; }}
    .p-plate-name {{ font-family: {_FONT_SERIF}; font-size: 46px; font-weight: 700; color: {_PALETTE['ink']}; }}
    .p-plate-rule {{ margin-top: 12px; height: 6px; width: 100%; background: {_PALETTE['terracotta']}; transform-origin: left center; }}
    .p-plate-tape {{ position: absolute; right: 42px; top: -18px; width: 150px; height: 40px; background-size: contain; background-repeat: no-repeat; transform: rotate(6deg); }}

    .sr-card, .aq-clipping {{ position: relative; width: 1040px; min-height: 520px; filter: drop-shadow(0 28px 54px rgba(15,10,6,0.48)); }}
    .sr-matte-bg {{ position: absolute; inset: 0; width: 100%; height: 100%; background-size: 100% 100%; background-repeat: no-repeat; }}
    .sr-inner {{ position: relative; padding: 72px 84px; z-index: 5; }}
    .sr-value {{ font-family: {_FONT_DISPLAY}; font-weight: 900; font-size: 132px; color: {_PALETTE['terracotta']}; line-height: 1.0; margin-bottom: 14px; }}
    .sr-label {{ font-family: {_FONT_SERIF}; font-size: 36px; font-weight: 700; color: {_PALETTE['ink']}; }}
    .sr-bars {{ margin-top: 30px; display: flex; flex-direction: column; gap: 16px; }}
    .sr-bar-lbl {{ font-family: {_FONT_MONO}; font-size: 20px; font-weight: 700; margin-bottom: 6px; }}
    .sr-bar-track {{ height: 22px; background: rgba(34,29,24,0.14); }}
    .sr-bar-fill {{ height: 100%; transform-origin: left center; }}
    .aq-kicker {{ font-family: {_FONT_MONO}; font-size: 20px; font-weight: 700; letter-spacing: 0.14em; color: {_PALETTE['terracotta_dark']}; margin-bottom: 16px; }}
    .aq-quote-wrap {{ position: relative; padding: 12px 18px; overflow: hidden; }}
    .aq-highlight {{ position: absolute; inset: 0; background: rgba(212,162,60,0.42); transform-origin: left center; }}
    .aq-quote {{ position: relative; font-family: {_FONT_SERIF}; font-size: 42px; font-weight: 700; line-height: 1.32; color: {_PALETTE['ink']}; }}
    .aq-attr {{ margin-top: 22px; font-family: {_FONT_MONO}; font-size: 22px; font-weight: 700; color: #4A3E34; }}
    .hv-video {{ width: 100%; height: 100%; object-fit: cover; }}
    .hv-plate {{ position: absolute; left: 96px; bottom: 84px; padding: 26px 46px; background-size: 100% 100%; background-repeat: no-repeat; filter: drop-shadow(0 18px 36px rgba(10,6,4,0.45)); font-family: {_FONT_SERIF}; font-size: 36px; font-weight: 700; color: {_PALETTE['ink']}; }}
    """


def _synthesize_fallback_sfx(sfx_type: str, out_path: Path) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sr = 48000
    dur = 0.22
    n_samples = int(sr * dur)
    frames = bytearray()
    for i in range(n_samples):
        t = i / sr
        env = math.exp(-t * 18.0)
        if sfx_type in {"stamp_thud", "card_slap"}:
            val = math.sin(2 * math.pi * 110.0 * t * math.exp(-t * 6.0)) * env * 0.55
        elif sfx_type in {"marker_swoosh", "camera_whoosh_soft"}:
            val = math.sin(2 * math.pi * (280.0 + 180.0 * t) * t) * env * 0.25
        else:
            val = (math.sin(2 * math.pi * 730 * t) + 0.5 * math.sin(2 * math.pi * 1190 * t)) * env * 0.18
        sample = max(-32767, min(32767, int(val * 32767)))
        frames.extend(struct.pack("<h", sample))

    with wave.open(str(out_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(bytes(frames))
    return out_path


def _load_sfx_stereo_48k(wav_path: Path, cache_dir: Path) -> np.ndarray:
    """Decode any SFX WAV once to 48 kHz stereo float32 numpy array."""
    norm_wav = cache_dir / f"_48k_{wav_path.stem}.wav"
    if not norm_wav.exists() or norm_wav.stat().st_mtime < wav_path.stat().st_mtime:
        subprocess.run(
            ["ffmpeg", "-y", "-i", str(wav_path), "-ar", "48000", "-ac", "2", "-f", "wav", str(norm_wav)],
            check=True,
            capture_output=True,
        )
    with wave.open(str(norm_wav), "rb") as wf:
        raw = wf.readframes(wf.getnframes())
    arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    return arr.reshape(-1, 2)


def _resolve_brand_bgm(bgm_path: Path | None = None) -> Path | None:
    if bgm_path is not None and bgm_path.exists():
        return bgm_path
    audio_dir = BRAND_DIR / "audio"
    if audio_dir.exists():
        for ext in ("*.mp3", "*.wav"):
            found = sorted(audio_dir.glob(ext))
            if found:
                return found[0]
    return None


def mix_audio_with_sfx(
    narration_wav: Path,
    sfx_events: list[dict[str, Any]],
    output_wav: Path,
    duration_sec: float,
    brand_sfx_dir: Path | None = None,
    sfx_boost: float | None = None,
    bgm_path: Path | None = None,
    config: VoxConfig | None = None,
) -> dict[str, Any]:
    """10-min safe mixer: Python numpy foley_track.wav + 3-input FFmpeg sidechaincompress + alimiter."""
    cfg = config or load_vox_config()
    a_cfg = cfg.audio
    boost = float(sfx_boost if sfx_boost is not None else a_cfg.sfx_boost)

    sfx_dir = brand_sfx_dir or (BRAND_DIR / "sfx")
    tmp_dir = default_hyperframes_tmp_dir()
    fallback_dir = tmp_dir / "sfx_fallback"
    sfx_cache_dir = tmp_dir / "sfx_48k_cache"
    sfx_cache_dir.mkdir(parents=True, exist_ok=True)
    output_wav.parent.mkdir(parents=True, exist_ok=True)

    sr = 48000
    total_frames = max(1, int(round(duration_sec * sr)))
    foley_buf = np.zeros((total_frames, 2), dtype=np.float32)
    loaded_sfx: dict[str, np.ndarray] = {}
    synthesized: list[str] = []
    sfx_count = 0

    for ev in sfx_events:
        t_sec = float(ev["time_sec"])
        if t_sec < 0 or t_sec >= duration_sec:
            continue
        stype = str(ev["sfx_type"])
        gain = min(0.92, float(ev.get("gain", 0.38)) * boost)
        if stype not in loaded_sfx:
            wav_path = sfx_dir / f"{stype}.wav"
            if not wav_path.exists():
                wav_path = _synthesize_fallback_sfx(stype, fallback_dir / f"{stype}.wav")
                synthesized.append(stype)
            loaded_sfx[stype] = _load_sfx_stereo_48k(wav_path, sfx_cache_dir)

        clip = loaded_sfx[stype]
        start_idx = int(round(t_sec * sr))
        end_idx = min(total_frames, start_idx + clip.shape[0])
        if end_idx > start_idx:
            foley_buf[start_idx:end_idx] += clip[: end_idx - start_idx] * gain
            sfx_count += 1

    np.clip(foley_buf, -0.98, 0.98, out=foley_buf)
    foley_wav = output_wav.parent / "foley_track.wav"
    with wave.open(str(foley_wav), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes((foley_buf * 32767.0).astype(np.int16).tobytes())

    resolved_bgm = _resolve_brand_bgm(bgm_path)
    has_bgm = resolved_bgm is not None
    bgm_vol = 10.0 ** (float(a_cfg.bgm_base_db) / 20.0)
    fade_out_st = max(0.0, duration_sec - 0.60)

    if has_bgm:
        cmd = [
            "ffmpeg", "-y",
            "-i", str(narration_wav),
            "-i", str(foley_wav),
            "-stream_loop", "-1", "-i", str(resolved_bgm),
            "-filter_complex",
            (
                f"[0:a]atrim=0:{duration_sec:.3f},asetpts=PTS-STARTPTS,"
                f"aformat=sample_rates=48000:channel_layouts=stereo,"
                f"afade=t=out:st={max(0.0, duration_sec - 0.04):.3f}:d=0.04,asplit=2[narr][narr_sc];"
                f"[1:a]atrim=0:{duration_sec:.3f},asetpts=PTS-STARTPTS,"
                f"aformat=sample_rates=48000:channel_layouts=stereo[foley];"
                f"[2:a]atrim=0:{duration_sec:.3f},asetpts=PTS-STARTPTS,"
                f"aformat=sample_rates=48000:channel_layouts=stereo,"
                f"volume={bgm_vol:.4f},afade=t=in:st=0:d=0.50,afade=t=out:st={fade_out_st:.3f}:d=0.60[bgm_pre];"
                f"[bgm_pre][narr_sc]sidechaincompress=threshold={a_cfg.sidechain_threshold}:"
                f"ratio={a_cfg.sidechain_ratio}:attack={a_cfg.sidechain_attack_ms}:"
                f"release={a_cfg.sidechain_release_ms}[bgm_ducked];"
                f"[narr][foley][bgm_ducked]amix=inputs=3:duration=first:normalize=0,"
                f"alimiter=limit={a_cfg.limiter_limit}[outa]"
            ),
            "-map", "[outa]", "-ar", "48000", "-ac", "2", str(output_wav),
        ]
    else:
        cmd = [
            "ffmpeg", "-y",
            "-i", str(narration_wav),
            "-i", str(foley_wav),
            "-filter_complex",
            (
                f"[0:a]atrim=0:{duration_sec:.3f},asetpts=PTS-STARTPTS,"
                f"aformat=sample_rates=48000:channel_layouts=stereo,"
                f"afade=t=out:st={max(0.0, duration_sec - 0.04):.3f}:d=0.04[narr];"
                f"[1:a]atrim=0:{duration_sec:.3f},asetpts=PTS-STARTPTS,"
                f"aformat=sample_rates=48000:channel_layouts=stereo[foley];"
                f"[narr][foley]amix=inputs=2:duration=first:normalize=0,"
                f"alimiter=limit={a_cfg.limiter_limit}[outa]"
            ),
            "-map", "[outa]", "-ar", "48000", "-ac", "2", str(output_wav),
        ]

    subprocess.run(cmd, check=True, capture_output=True)
    return {
        "synthesized": synthesized,
        "sfx_count": sfx_count,
        "has_bgm": has_bgm,
        "bgm_file": resolved_bgm.name if resolved_bgm else "",
        "foley_track": str(foley_wav),
    }


def _find_word_time(words: list[dict[str, Any]], needle: str, min_start: float = 0.0) -> float:
    low = needle.lower()
    for w in words:
        if float(w["start"]) < min_start:
            continue
        cleaned = str(w["word"]).lower().strip(".,?!:;\"'-")
        if low in cleaned:
            return float(w["start"])
    raise ValueError(f"Could not find word '{needle}' >= {min_start}s in word_timestamps.json")


def compile_choreography_to_hyperframes(
    slug: str,
    out_dir: Path | None = None,
    choreography_path: Path | None = None,
) -> dict[str, Any]:
    """Unified compiler: ChoreographyPlan + VoxConfig + Tactile Kit -> HyperFrames + audio mix."""
    pdir = project_dir(slug)
    cfg = load_vox_config(slug)
    c_path = choreography_path or (pdir / "05_visuals" / "choreography.json")
    if not c_path.exists():
        raise FileNotFoundError(f"Missing choreography.json at {c_path}")
    plan = ChoreographyPlan.model_validate_json(c_path.read_text(encoding="utf-8"))

    hf_dir = out_dir or (pdir / "06_render" / "vox_hyperframes")
    hf_dir.mkdir(parents=True, exist_ok=True)
    staged_assets_dir = hf_dir / "assets"
    props_cut_dir = pdir / "05_visuals" / "props_cut"
    scenes_dir = pdir / "05_visuals" / "scenes"

    kit = _stage_kit_assets(staged_assets_dir)
    duration_sec = round(max(float(s.end_sec) for s in plan.scenes), 3)

    scene_wrappers: list[str] = []
    scene_specs: list[dict[str, Any]] = []
    sfx_events: list[dict[str, Any]] = []

    for idx, sc in enumerate(plan.scenes):
        sid = f"vs{idx:02d}"
        bg_rel = ""
        if sc.background_asset:
            bg_src = _resolve_scene_path(sc.background_asset, scenes_dir)
            if bg_src.exists():
                bg_rel = _stage_asset(bg_src, staged_assets_dir / "scenes" / bg_src.name)

        backdrop_html = _backdrop_layer_html(sc.color_world, kit, cfg, bg_rel=bg_rel, scene_idx=idx)
        if sc.template == "editorial_notebook":
            stage_html, meta = _render_editorial_notebook(sc, sid, kit)
        elif sc.template == "split_verdict":
            stage_html, meta = _render_split_verdict(sc, sid, kit)
        elif sc.template in ("rapid_evidence_stack", "desk_pan_board"):
            stage_html, meta = _render_evidence_stack(sc, sid, kit, props_cut_dir, staged_assets_dir)
        elif sc.template == "parallax_portrait":
            stage_html, meta = _render_parallax_portrait(sc, sid, kit, props_cut_dir, scenes_dir, staged_assets_dir)
        elif sc.template == "stat_reveal":
            stage_html, meta = _render_stat_reveal(sc, sid, kit)
        elif sc.template == "hero_video_insert":
            stage_html, meta = _render_hero_video(sc, sid, pdir, kit, staged_assets_dir)
        else:
            stage_html, meta = _render_archival_quote(sc, sid, kit)

        scene_wrappers.append(
            f'<section class="vox-scene-container" id="{sid}-root" style="z-index:{10 + idx * 10};">'
            f'{backdrop_html}{stage_html}'
            f'</section>'
        )

        meta.update({
            "idx": idx,
            "start": float(sc.start_sec),
            "end": float(sc.end_sec),
            "transition_in": sc.transition_in,
            "color_world": sc.color_world,
        })
        scene_specs.append(meta)

        if idx > 0 and sc.transition_in == "torn_wipe":
            sfx_events.append(SfxEvent(sc.start_sec, "paper_tear", 0.36).to_dict())
        for cue in sc.sfx_cues:
            sfx_events.append(SfxEvent(cue.time_sec, cue.sfx_type, cue.gain).to_dict())

    specs_json = json.dumps({
        "scenes": scene_specs,
        "duration": duration_sec,
        "motion": cfg.motion.model_dump(),
    })
    index_html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>{html.escape(plan.working_title or slug)}</title>
  <script src="https://cdn.jsdelivr.net/npm/gsap@3/dist/gsap.min.js"></script>
  <style>{_shared_css(kit, cfg)}</style>
</head>
<body>
  <div id="root" class="composition" data-composition-id="root" data-start="0" data-duration="{duration_sec:.3f}" data-width="1920" data-height="1080" data-fps="24">
    <audio id="vox-audio" src="mixed_audio.wav" data-start="0" data-duration="{duration_sec:.3f}" data-track-index="0" data-volume="1"></audio>
    <div id="desk-layer" style="position:absolute;inset:0;overflow:hidden;">
      {''.join(scene_wrappers)}
      <div class="shared-vignette"></div>
      <div class="ed-grain-stepped" id="ed-grain-stepped"></div>
    </div>
  </div>
  <script>
    (function() {{
      const SPEC = {specs_json};
      const M = SPEC.motion;
      const tl = gsap.timeline({{ paused: true }});

      const WIPE_STEPS = [
        "polygon(0% 0%, 16% 0%, 10% 24%, 15% 48%, 6% 76%, 12% 100%, 0% 100%)",
        "polygon(0% 0%, 44% 0%, 38% 26%, 46% 52%, 35% 78%, 40% 100%, 0% 100%)",
        "polygon(0% 0%, 76% 0%, 70% 24%, 78% 50%, 66% 74%, 72% 100%, 0% 100%)",
        "polygon(0% 0%, 100% 0%, 100% 100%, 0% 100%)"
      ];

      function microShake(target, tHit) {{
        const s = M.shake_px;
        const step = M.shake_duration_sec / 4.0;
        tl.to(target, {{ x: -s, y: s * 0.7, duration: step, ease: "none" }}, tHit);
        tl.to(target, {{ x: s, y: -s * 0.7, duration: step, ease: "none" }}, tHit + step);
        tl.to(target, {{ x: -s * 0.5, y: s * 0.5, duration: step, ease: "none" }}, tHit + step * 2);
        tl.to(target, {{ x: 0, y: 0, duration: step, ease: "none" }}, tHit + step * 3);
      }}

      // Stepped grain + matte boil (ONLY background grain and .boil-matte, never text)
      const boilFps = Math.max(1, M.boil_fps);
      const boilStep = 1.0 / boilFps;
      gsap.set("#ed-grain-stepped", {{ x: 0, y: 0 }});
      for (let g = 0; g < Math.floor(SPEC.duration * boilFps); g++) {{
        tl.set("#ed-grain-stepped", {{ x: ((g * 17) % 24) - 12, y: ((g * 13) % 24) - 12 }}, g * boilStep);
      }}
      const boilNodes = document.querySelectorAll(".boil-matte");
      if (boilNodes.length > 0) {{
        for (let b = 0; b < Math.floor(SPEC.duration * boilFps); b++) {{
          const bx = ((b % 3) - 1) * M.boil_px;
          const by = (((b + 1) % 3) - 1) * M.boil_px;
          const br = ((b % 2) === 0 ? M.boil_deg : -M.boil_deg);
          tl.set(boilNodes, {{ x: bx, y: by, rotation: br }}, b * boilStep);
        }}
      }}

      for (const sc of SPEC.scenes) {{
        const rootEl = document.getElementById(sc.sid + "-root");
        const stageEl = document.getElementById(sc.sid + "-stage");
        const bgEl = document.getElementById("bg-world-" + String(sc.idx).padStart(2, "0"));
        const dur = Math.max(0.5, sc.end - sc.start);

        // 10-minute DOM culling: hide inactive scenes outside [start - 0.5s, end + 0.5s]
        if (sc.idx === 0) {{
          gsap.set(rootEl, {{ display: "block", autoAlpha: 1, clipPath: WIPE_STEPS[3] }});
        }} else {{
          gsap.set(rootEl, {{ display: "none", autoAlpha: 0, clipPath: WIPE_STEPS[0] }});
          tl.set(rootEl, {{ display: "block" }}, Math.max(0, sc.start - 0.5));
          if (sc.transition_in === "torn_wipe") {{
            tl.set(rootEl, {{ autoAlpha: 1 }}, sc.start);
            const wStep = M.wipe_duration_sec / 4.0;
            WIPE_STEPS.forEach((poly, wi) => {{
              tl.set(rootEl, {{ clipPath: poly }}, sc.start + wi * wStep);
            }});
          }} else {{
            tl.to(rootEl, {{ autoAlpha: 1, duration: 0.35, ease: "power2.out" }}, sc.start);
          }}
        }}
        if (sc.idx < SPEC.scenes.length - 1) {{
          tl.set(rootEl, {{ display: "none" }}, Math.min(SPEC.duration, sc.end + 0.5));
        }}

        if (stageEl && sc.template !== "parallax_portrait") {{
          gsap.set(stageEl, {{ scale: 1.0 }});
          tl.to(stageEl, {{ scale: M.drift_scale_max, duration: dur, ease: "none" }}, sc.start);
        }}
        if (bgEl) {{
          gsap.set(bgEl, {{ x: 0, y: 0 }});
          tl.to(bgEl, {{ x: -18, y: -10, duration: dur, ease: "none" }}, sc.start);
        }}

        const trig = (action, fallback) => {{
          const hit = (sc.triggers || []).find((t) => t.action === action);
          return hit ? Number(hit.time_sec) : fallback;
        }};

        if (sc.template === "editorial_notebook") {{
          const pad = document.getElementById(sc.sid + "-pad");
          gsap.set(pad, {{ scale: 1.18, rotation: -3.0, autoAlpha: 0 }});
          gsap.set(["#" + sc.sid + "-pros", "#" + sc.sid + "-cons"], {{ scale: 1.4, autoAlpha: 0 }});
          gsap.set(["#" + sc.sid + "-p1", "#" + sc.sid + "-p2", "#" + sc.sid + "-c1", "#" + sc.sid + "-c2"], {{ autoAlpha: 0 }});

          tl.to(pad, {{ scale: 1.0, rotation: -1.2, autoAlpha: 1, duration: 0.38, ease: "back.out(1.35)" }}, sc.start + 0.05);
          tl.to("#" + sc.sid + "-line", {{ strokeDashoffset: 0, duration: 0.65, ease: "power2.inOut" }}, trig("draw_line", sc.start + 0.9));

          const tCols = trig("stamp_columns", sc.start + 2.3);
          tl.to("#" + sc.sid + "-pros", {{ scale: 1.0, rotation: -2, autoAlpha: 1, duration: 0.24, ease: "back.out(1.8)" }}, tCols);
          tl.to("#" + sc.sid + "-cons", {{ scale: 1.0, rotation: 2, autoAlpha: 1, duration: 0.24, ease: "back.out(1.8)" }}, tCols + 0.14);
          tl.to("#" + sc.sid + "-p1", {{ autoAlpha: 1, duration: 0.28 }}, tCols + 0.28);
          tl.to("#" + sc.sid + "-c1", {{ autoAlpha: 1, duration: 0.28 }}, tCols + 0.44);

          const tBoth = trig("fill_second_row", sc.start + 6.8);
          tl.to("#" + sc.sid + "-p2", {{ autoAlpha: 1, duration: 0.28 }}, tBoth);
          tl.to("#" + sc.sid + "-c2", {{ autoAlpha: 1, duration: 0.28 }}, tBoth + 0.14);
          tl.to("#" + sc.sid + "-circle", {{ strokeDashoffset: 0, duration: 0.55, ease: "power2.inOut" }}, trig("circle_entry", tBoth + 0.35));
        }} else if (sc.template === "split_verdict") {{
          const hdr = document.getElementById(sc.sid + "-hdr");
          const cardA = document.getElementById(sc.sid + "-card-a");
          const cardB = document.getElementById(sc.sid + "-card-b");
          const bDim = document.getElementById(sc.sid + "-b-dim");
          const bX = document.getElementById(sc.sid + "-b-x");
          const x1 = document.getElementById(sc.sid + "-x1");
          const x2 = document.getElementById(sc.sid + "-x2");
          const cam = document.getElementById(sc.sid + "-cam");

          gsap.set(hdr, {{ y: -24, autoAlpha: 0 }});
          gsap.set(cardA, {{ scale: 1.16, rotation: -4, autoAlpha: 0 }});
          gsap.set(cardB, {{ scale: 1.16, rotation: 4, autoAlpha: 0 }});
          gsap.set(bDim, {{ autoAlpha: 0 }});
          gsap.set(bX, {{ autoAlpha: 1 }});
          gsap.set([x1, x2], {{ scale: 1.28, autoAlpha: 0 }});

          tl.to(hdr, {{ y: 0, autoAlpha: 1, duration: 0.35, ease: "power2.out" }}, sc.start + 0.18);
          tl.to(cardA, {{ scale: 1.0, rotation: -2.2, autoAlpha: 1, duration: 0.38, ease: "back.out(1.35)" }}, sc.start + 0.32);
          tl.to(cardB, {{ scale: 1.0, rotation: 2.4, autoAlpha: 1, duration: 0.38, ease: "back.out(1.35)" }}, sc.start + 0.48);

          const tSlam = trig("slam_x", sc.start + dur * 0.55);
          tl.to(bDim, {{ autoAlpha: 1, duration: 0.28, ease: "power2.out" }}, tSlam);
          tl.to(x1, {{ scale: 1.0, autoAlpha: 1, duration: 0.20, ease: "back.out(1.6)" }}, tSlam);
          tl.to(x2, {{ scale: 1.0, autoAlpha: 1, duration: 0.20, ease: "back.out(1.6)" }}, tSlam + 0.12);
          tl.to(cam, {{ scale: 1.07, x: -55, y: 14, duration: 0.45, ease: "power2.out" }}, tSlam);
          microShake(rootEl, tSlam);
        }} else if (sc.template === "rapid_evidence_stack" || sc.template === "desk_pan_board") {{
          const world = document.getElementById(sc.sid + "-world");
          const count = Math.max(1, sc.prop_count || 1);
          const stepDur = dur / count;
          const banner = document.getElementById(sc.sid + "-banner");
          const hibar = document.getElementById(sc.sid + "-hibar");

          if (banner) gsap.set(banner, {{ y: 36, autoAlpha: 0 }});
          if (hibar) gsap.set(hibar, {{ scaleX: 0 }});

          for (let p = 0; p < count; p++) {{
            const mat = document.getElementById(sc.sid + "-mat-" + p);
            const prop = document.getElementById(sc.sid + "-prop-" + p);
            const fg = document.getElementById(sc.sid + "-fg-" + p);
            const str = document.getElementById(sc.sid + "-str-" + p);
            const trigHit = (sc.triggers || []).filter((t) => t.action === "prop_slap")[p];
            const tProp = trigHit ? Number(trigHit.time_sec) : (sc.start + p * stepDur + 0.15);

            gsap.set([mat, prop, fg], {{ scale: 1.18, autoAlpha: 0 }});
            if (p > 0) {{
              tl.to(world, {{ x: -(p * 1920), duration: 0.65, ease: "power3.inOut" }}, Math.max(sc.start, tProp - 0.35));
            }}
            if (str) {{
              tl.to(str, {{ strokeDashoffset: 0, duration: 0.55, ease: "power2.inOut" }}, Math.max(sc.start, tProp - 0.35));
            }}
            tl.to(mat, {{ scale: 1.0, autoAlpha: 1, duration: 0.30, ease: "back.out(1.3)" }}, tProp);
            tl.to(prop, {{ scale: 1.0, autoAlpha: 1, duration: 0.34, ease: "back.out(1.35)" }}, tProp + 0.06);
            tl.to(fg, {{ scale: 1.0, autoAlpha: 1, duration: 0.28, ease: "back.out(1.4)" }}, tProp + 0.12);
            if (!M.shake_climax_only) microShake(rootEl, tProp + 0.08);
          }}

          if (banner) {{
            const tBan = trig("highlight_phrase", sc.end - 2.6);
            tl.to(banner, {{ y: 0, autoAlpha: 1, duration: 0.32, ease: "power2.out" }}, tBan - 0.25);
            if (hibar) tl.to(hibar, {{ scaleX: 1, duration: 0.55, ease: "power2.inOut" }}, tBan);
          }}
        }} else if (sc.template === "parallax_portrait") {{
          const pw = document.getElementById(sc.sid + "-pworld");
          const plate = document.getElementById(sc.sid + "-plate");
          const rule = document.getElementById(sc.sid + "-rule");
          gsap.set(pw, {{ scale: 1.05, rotationY: -3.2, x: 26 }});
          gsap.set(plate, {{ x: -48, autoAlpha: 0 }});
          gsap.set(rule, {{ scaleX: 0 }});

          tl.to(pw, {{ scale: 1.0, rotationY: 2.2, x: -20, duration: dur, ease: "sine.inOut" }}, sc.start);
          const tPlate = trig("show_nameplate", sc.start + 1.1);
          tl.to(plate, {{ x: 0, autoAlpha: 1, duration: 0.48, ease: "power3.out" }}, tPlate);
          tl.to(rule, {{ scaleX: 1, duration: 0.45, ease: "power2.out" }}, tPlate + 0.28);
        }} else if (sc.template === "archival_quote") {{
          const hi = document.getElementById(sc.sid + "-hi");
          if (hi) {{
            gsap.set(hi, {{ scaleX: 0 }});
            tl.to(hi, {{ scaleX: 1, duration: 0.65, ease: "power2.inOut" }}, sc.start + 0.45);
          }}
        }}
      }}

      window.__timelines = window.__timelines || {{}};
      window.__timelines["root"] = tl;
    }})();
  </script>
</body>
</html>
"""

    (hf_dir / "index.html").write_text(index_html, encoding="utf-8")
    (hf_dir / "hyperframes.json").write_text(
        json.dumps({"entry": "index.html", "width": 1920, "height": 1080, "fps": 24, "duration": duration_sec}, indent=2),
        encoding="utf-8",
    )
    (hf_dir / "sfx_events.json").write_text(json.dumps(sfx_events, indent=2), encoding="utf-8")

    narr_wav = pdir / "04_audio" / "narration.wav"
    brand_bgm = _resolve_brand_bgm(None)
    proj_bgm = pdir / "04_audio" / "bgm.mp3"
    chosen_bgm = brand_bgm or (proj_bgm if proj_bgm.exists() else None)
    mixed_wav = hf_dir / "mixed_audio.wav"
    mix_info: dict[str, Any] = {"synthesized": [], "sfx_count": 0, "has_bgm": False, "bgm_file": ""}
    if narr_wav.exists():
        mix_info = mix_audio_with_sfx(
            narration_wav=narr_wav,
            sfx_events=sfx_events,
            output_wav=mixed_wav,
            duration_sec=duration_sec,
            bgm_path=chosen_bgm,
            config=cfg,
        )

    return {
        "out_dir": str(hf_dir),
        "duration_sec": duration_sec,
        "scene_count": len(plan.scenes),
        "sfx_count": len(sfx_events),
        "mix_info": mix_info,
    }


def build_episode2_opening_prototype(
    out_dir: Path,
    slug: str = "if-you-get-married-you-will-regret-it-if-you-do-no",
) -> dict[str, Any]:
    """Construct Episode 2 opening ChoreographyPlan and compile via unified engine."""
    pdir = project_dir(slug)
    words = json.loads((pdir / "word_timestamps.json").read_text(encoding="utf-8"))["words"]

    t_black = _find_word_time(words, "black", 0.0)       # 0.92
    t_yellow = _find_word_time(words, "yellow", 1.5)     # 2.38
    t_both = _find_word_time(words, "both", 6.0)         # 7.20
    t_hardest = _find_word_time(words, "hardest", 9.5)   # 10.78
    t_kills = _find_word_time(words, "kills", 14.0)      # 16.50
    t_warning = _find_word_time(words, "warning", 19.5)  # 21.32
    t_dash = _find_word_time(words, "dashboard", 20.0)   # 22.34
    t_take = _find_word_time(words, "take", 24.5)        # 25.50
    t_married = _find_word_time(words, "married", 26.5)  # 27.80
    t_clean = _find_word_time(words, "clean", 29.5)      # 31.44
    t_danish = _find_word_time(words, "danish", 34.0)    # 36.00

    t_works_end = 42.42
    for w in words:
        if float(w["start"]) >= 40.0 and "works" in str(w["word"]).lower():
            t_works_end = float(w["end"])
            break
    duration_sec = round(t_works_end + 0.48, 2)  # 42.90s

    t_s2 = round(t_hardest - 0.50, 2)            # 10.28s
    t_s3 = round(t_warning - 1.20, 2)            # 20.12s
    t_s4 = round(t_danish - 0.96, 2)             # 35.04s

    plan = ChoreographyPlan(
        working_title="Episode 2 — Vox Prototype v4",
        total_duration_sec=duration_sec,
        scenes=[
            ChoreographyScene(
                scene_id="S01_notebook",
                template="editorial_notebook",
                start_sec=0.0,
                end_sec=t_s2,
                color_world="warm_map",
                backing_matte="none",
                transition_in="punch_cut",
                title="THE RIGHT LIFE",
                pro_entries=["Take the job", "Get married"],
                con_entries=["Stay put", "Walk away"],
                word_triggers=[
                    WordTriggerModel(word="black", time_sec=t_black, action="draw_line"),
                    WordTriggerModel(word="yellow", time_sec=t_yellow, action="stamp_columns"),
                    WordTriggerModel(word="both", time_sec=t_both, action="fill_second_row"),
                    WordTriggerModel(word="both", time_sec=t_both + 0.45, action="circle_entry"),
                ],
                sfx_cues=[
                    SfxCueModel(time_sec=0.05, sfx_type="card_slap", gain=0.40),
                    SfxCueModel(time_sec=t_black, sfx_type="marker_swoosh", gain=0.35),
                    SfxCueModel(time_sec=t_yellow, sfx_type="stamp_thud", gain=0.38),
                    SfxCueModel(time_sec=t_both, sfx_type="paper_slide", gain=0.34),
                    SfxCueModel(time_sec=t_both + 0.45, sfx_type="marker_swoosh", gain=0.34),
                ],
            ),
            ChoreographyScene(
                scene_id="S02_verdict",
                template="split_verdict",
                start_sec=t_s2,
                end_sec=t_s3,
                color_world="noir_charcoal",
                backing_matte="grid",
                transition_in="torn_wipe",
                title="THE COST OF CHOOSING",
                card_a_kicker="FUTURE A · CHOSEN",
                card_a_title="The Life You Step Into",
                card_b_kicker="FUTURE B · UNLIVED",
                card_b_title="The Road You Leave Behind",
                word_triggers=[
                    WordTriggerModel(word="kills", time_sec=t_kills, action="slam_x"),
                ],
                sfx_cues=[
                    SfxCueModel(time_sec=t_s2 + 0.32, sfx_type="card_slap", gain=0.38),
                    SfxCueModel(time_sec=t_kills, sfx_type="stamp_thud", gain=0.46),
                ],
            ),
            ChoreographyScene(
                scene_id="S03_evidence",
                template="rapid_evidence_stack",
                start_sec=t_s3,
                end_sec=t_s4,
                color_world="editorial_crimson",
                backing_matte="black",
                transition_in="torn_wipe",
                bg_headlines=["WARNING", "CAREER", "MARRIAGE"],
                red_string_links=True,
                props=["prop_dashboard.png", "prop_briefcase.png", "prop_ring.png"],
                prop_labels=["WRONG TURN?", "TAKE THE JOB / STAY PUT", "GET MARRIED / WALK AWAY"],
                banner_prefix="ONE CLEAN ROUTE WHERE",
                banner_highlight="DOUBT DISAPPEARS",
                word_triggers=[
                    WordTriggerModel(word="warning", time_sec=t_warning, action="prop_slap", target="prop_dashboard.png"),
                    WordTriggerModel(word="take", time_sec=t_take, action="prop_slap", target="prop_briefcase.png"),
                    WordTriggerModel(word="married", time_sec=t_married, action="prop_slap", target="prop_ring.png"),
                    WordTriggerModel(word="clean", time_sec=t_clean, action="highlight_phrase"),
                ],
                sfx_cues=[
                    SfxCueModel(time_sec=t_warning, sfx_type="card_slap", gain=0.40),
                    SfxCueModel(time_sec=t_dash, sfx_type="paper_tear", gain=0.34),
                    SfxCueModel(time_sec=t_take, sfx_type="card_slap", gain=0.40),
                    SfxCueModel(time_sec=t_married, sfx_type="card_slap", gain=0.40),
                    SfxCueModel(time_sec=t_clean, sfx_type="marker_swoosh", gain=0.36),
                ],
            ),
            ChoreographyScene(
                scene_id="S04_portrait",
                template="parallax_portrait",
                start_sec=t_s4,
                end_sec=duration_sec,
                color_world="full_bleed_plate",
                backing_matte="grid",
                transition_in="torn_wipe",
                title="S\u00d8REN KIERKEGAARD \u00b7 1843",
                subtitle="COPENHAGEN \u00b7 EITHER / OR",
                props=["prop_kierkegaard.png"],
                background_asset="bg_copenhagen.jpg",
                word_triggers=[
                    WordTriggerModel(word="danish", time_sec=t_danish + 0.3, action="show_nameplate"),
                ],
                sfx_cues=[
                    SfxCueModel(time_sec=t_s4 + 0.05, sfx_type="camera_whoosh_soft", gain=0.36),
                    SfxCueModel(time_sec=t_danish + 0.3, sfx_type="paper_tear", gain=0.34),
                ],
            ),
        ],
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    proto_choreo_path = out_dir / "choreography_proto.json"
    proto_choreo_path.write_text(plan.model_dump_json(indent=2), encoding="utf-8")
    return compile_choreography_to_hyperframes(
        slug=slug,
        out_dir=out_dir,
        choreography_path=proto_choreo_path,
    )


def render_vox_prototype(
    out_dir: Path,
    output_mp4: Path,
    quality: str = "standard",
    ctx: Any = None,
) -> dict[str, Any]:
    """Render any Vox HyperFrames composition (TEMP/TMP & cache on D:) and mux mixed_audio.wav."""
    hf_tmp = default_hyperframes_tmp_dir()
    hf_cache = default_hyperframes_cache_dir()
    hf_tmp.mkdir(parents=True, exist_ok=True)
    hf_cache.mkdir(parents=True, exist_ok=True)
    workers = default_hyperframes_workers()

    env = os.environ.copy()
    env["TEMP"] = str(hf_tmp)
    env["TMP"] = str(hf_tmp)
    env["TMPDIR"] = str(hf_tmp)
    msg = f"HyperFrames render env: TEMP={hf_tmp} TMP={hf_tmp} TMPDIR={hf_tmp} cache={hf_cache} workers={workers}"
    logger.info(msg)
    if ctx is not None and hasattr(ctx, "progress"):
        ctx.progress(0.05, msg)

    hf_cmd = _hf_cmd_prefix()
    silent_mp4 = out_dir / "_silent_render.mp4"
    t0 = time.perf_counter()
    res = subprocess.run(
        [
            *hf_cmd,
            "render",
            str(out_dir),
            "-c",
            "index.html",
            "-o",
            str(silent_mp4),
            "--fps",
            "24",
            "--workers",
            str(workers),
            "--frames-cache-dir",
            str(hf_cache),
            "--quality",
            quality,
        ],
        cwd=str(ROOT_DIR),
        env=env,
        capture_output=True,
        text=True,
    )
    if res.returncode != 0:
        raise RuntimeError(f"HyperFrames render failed:\n{res.stdout}\n{res.stderr}")

    mixed_wav = out_dir / "mixed_audio.wav"
    if mixed_wav.exists():
        subprocess.run(
            [
                "ffmpeg", "-y",
                "-i", str(silent_mp4),
                "-i", str(mixed_wav),
                "-c:v", "copy",
                "-c:a", "aac", "-b:a", "192k",
                "-shortest",
                str(output_mp4),
            ],
            check=True,
            capture_output=True,
        )
        silent_mp4.unlink(missing_ok=True)
    else:
        shutil.move(str(silent_mp4), str(output_mp4))

    for stale in hf_tmp.glob("hf-render-*"):
        if stale.is_dir():
            shutil.rmtree(stale, ignore_errors=True)
        else:
            stale.unlink(missing_ok=True)
    silent_mp4.unlink(missing_ok=True)

    return {
        "output_mp4": str(output_mp4),
        "render_time_sec": round(time.perf_counter() - t0, 2),
        "quality": quality,
        "workers": workers,
        "temp_dir": str(hf_tmp),
    }
