"""Vox + Tactile Evidence Desk HyperFrames engine (deterministic HTML/CSS/GSAP + Foley SFX mixer)."""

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

from .config import BRAND_DIR, ROOT_DIR, project_dir
from .hyperframes_render import (
    _hf_cmd_prefix,
    default_hyperframes_cache_dir,
    default_hyperframes_tmp_dir,
    default_hyperframes_workers,
)

logger = logging.getLogger(__name__)

_FONT_STACK = "'Playfair Display', Georgia, serif"
_HAND_STACK = "'Georgia', 'Times New Roman', serif"
_MONO_STACK = "'Courier New', Courier, monospace"

_PALETTE = {
    "parchment": "#EFE6D3",
    "cream": "#F3EBDD",
    "sticker": "#FAF6EE",
    "terracotta": "#C4684A",
    "ochre": "#D4A23C",
    "charcoal": "#2B2B2B",
    "sage": "#8FA88A",
    "legal_yellow": "#F2DA78",
    "legal_margin": "#C96B5C",
    "tape": "rgba(229, 212, 176, 0.84)",
}


@dataclass(frozen=True)
class SfxEvent:
    """Single frame-synced foley SFX cue."""

    time_sec: float
    sfx_type: str
    gain: float = 0.56

    def to_dict(self) -> dict[str, Any]:
        return {
            "time_sec": round(float(self.time_sec), 3),
            "sfx_type": str(self.sfx_type),
            "gain": round(float(self.gain), 3),
        }


def _stage_asset(src: Path, dst: Path) -> str:
    """Copy asset into composition assets/ directory (downscaling >1.5MB JPEGs for inline budget)."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src.exists() and src.is_file():
        if src.suffix.lower() in {".jpg", ".jpeg"} and src.stat().st_size > 1_500_000:
            from PIL import Image

            with Image.open(src) as im:
                im = im.convert("RGB")
                im.thumbnail((1920, 1080), Image.Resampling.LANCZOS)
                im.save(dst, format="JPEG", quality=84, optimize=True)
        else:
            shutil.copy2(src, dst)
        return f"./assets/{dst.parent.name}/{dst.name}" if dst.parent.name != "assets" else f"./assets/{dst.name}"
    return ""


def _build_editorial_backdrop_html(
    textures_dir: Path | None,
    staged_assets_dir: Path,
) -> tuple[str, str]:
    """Primitive 1: 3-layer EditorialBackdrop with dark-sepia archival depth & stepped grain."""
    paper_rel = ""
    archival_rel = ""
    grain_rel = ""
    if textures_dir and textures_dir.exists():
        # Never use parchment.jpg (contains checkerboard edge)
        for cand in ("paper.jpg", "parchment_2.jpg", "parchment_3.jpg"):
            p_src = textures_dir / cand
            if p_src.exists():
                paper_rel = _stage_asset(p_src, staged_assets_dir / "textures" / p_src.name)
                break

        for cand in ("newsprint.jpg", "vintage_map.jpg", "grid_paper.jpg"):
            u_src = textures_dir / cand
            if u_src.exists():
                archival_rel = _stage_asset(u_src, staged_assets_dir / "textures" / u_src.name)
                break

    grain_src = BRAND_DIR / "overlays" / "paper_grain.png"
    if grain_src.exists():
        grain_rel = _stage_asset(grain_src, staged_assets_dir / "textures" / grain_src.name)

    paper_bg = (
        f"background-image: linear-gradient(rgba(235,222,198,0.68), rgba(226,210,182,0.74)), url('{paper_rel}'); background-size: cover;"
        if paper_rel
        else f"background-color: {_PALETTE['parchment']};"
    )
    archival_bg = (
        f"background-image: url('{archival_rel}'); background-size: cover; background-position: center; "
        f"filter: sepia(0.58) contrast(1.16) brightness(0.84); opacity: 0.23;"
        if archival_rel
        else (
            "background-image: "
            "linear-gradient(to right, rgba(43,34,24,0.12) 1px, transparent 1px), "
            "linear-gradient(to bottom, rgba(43,34,24,0.12) 1px, transparent 1px); "
            "background-size: 44px 44px; opacity: 0.20;"
        )
    )
    grain_bg = (
        f"background-image: url('{grain_rel}'); background-size: 480px 480px; opacity: 0.14;"
        if grain_rel
        else "background-image: radial-gradient(rgba(32,24,16,0.22) 1px, transparent 1px); background-size: 12px 12px; opacity: 0.11;"
    )

    css = f"""
    .ed-backdrop {{
      position: absolute;
      inset: 0;
      overflow: hidden;
      {paper_bg}
    }}
    .ed-underlay {{
      position: absolute;
      inset: -70px;
      {archival_bg}
      pointer-events: none;
    }}
    .ed-halftone {{
      position: absolute;
      inset: -60px;
      background-image: radial-gradient(rgba(32,24,16,0.20) 1.2px, transparent 1.2px);
      background-size: 16px 16px;
      opacity: 0.10;
      pointer-events: none;
    }}
    .ed-grain-stepped {{
      position: absolute;
      inset: -40px;
      {grain_bg}
      pointer-events: none;
      z-index: 380;
    }}
    .ed-vignette {{
      position: absolute;
      inset: 0;
      background: radial-gradient(circle at 50% 48%, rgba(239,230,211,0) 40%, rgba(32,24,16,0.24) 100%);
      pointer-events: none;
      z-index: 390;
    }}
    """
    markup = """
    <div class="ed-backdrop" id="ed-backdrop">
      <div class="ed-underlay" id="ed-underlay"></div>
      <div class="ed-halftone" id="ed-halftone"></div>
    </div>
    """
    return css, markup


def _build_notebook_cluster_html(
    cluster_id: str = "cluster-notebook",
    left_px: int = 0,
    title_right: str = "CASE: THE RIGHT LIFE",
    pro_entries: tuple[str, str] = ("Certainty & safety", "Clear next step"),
    con_entries: tuple[str, str] = ("Quiet regret", "Unlived path"),
) -> tuple[str, str]:
    """Primitive 2: Upgraded EditorialNotebook — ink entries directly on ruled lines, tactile pad."""
    css = f"""
    .cluster-notebook {{
      position: absolute;
      left: {left_px}px;
      top: 0;
      width: 1920px;
      height: 1080px;
    }}
    .legal-pad {{
      position: absolute;
      left: 390px;
      top: 84px;
      width: 1140px;
      height: 912px;
      background: linear-gradient(175deg, #F6E289 0%, #EED065 100%);
      border: 2px solid rgba(43,34,24,0.28);
      box-shadow:
        inset 0 0 48px rgba(120, 92, 36, 0.18),
        0 32px 68px rgba(32,24,16,0.36),
        0 6px 16px rgba(32,24,16,0.18);
      transform-origin: center center;
    }}
    .pad-header {{
      height: 82px;
      background: #2F231C;
      border-bottom: 5px solid {_PALETTE['terracotta']};
      display: flex;
      align-items: center;
      justify-content: space-between;
      padding: 0 46px;
      color: {_PALETTE['sticker']};
      font-family: {_MONO_STACK};
      font-size: 21px;
      letter-spacing: 0.15em;
    }}
    .pad-lines {{
      position: absolute;
      left: 0;
      right: 0;
      top: 82px;
      bottom: 0;
      background-image: repeating-linear-gradient(
        to bottom,
        transparent 0px,
        transparent 62px,
        rgba(72, 114, 158, 0.34) 62px,
        rgba(72, 114, 158, 0.34) 64px
      );
    }}
    .pad-margin-rule {{
      position: absolute;
      top: 82px;
      bottom: 0;
      left: 96px;
      width: 2.5px;
      background: rgba(196, 104, 74, 0.55);
    }}
    .pad-center-svg {{
      position: absolute;
      left: 562px;
      top: 102px;
      width: 16px;
      height: 790px;
      overflow: visible;
    }}
    .pad-col-stamp {{
      position: absolute;
      top: 122px;
      padding: 10px 30px;
      border: 4px solid {_PALETTE['charcoal']};
      font-family: {_FONT_STACK};
      font-weight: 800;
      font-size: 40px;
      letter-spacing: 0.11em;
      color: {_PALETTE['charcoal']};
      background: rgba(250, 246, 238, 0.36);
    }}
    .pad-pros {{ left: 215px; }}
    .pad-cons {{ right: 215px; border-color: {_PALETTE['terracotta']}; color: {_PALETTE['terracotta']}; }}
    .pad-ink-entry {{
      position: absolute;
      font-family: {_HAND_STACK};
      font-style: italic;
      font-size: 32px;
      font-weight: 700;
      color: #24211E;
      letter-spacing: 0.01em;
      text-shadow: 0 1px 0 rgba(255,255,255,0.25);
    }}
    .pad-q-svg {{
      position: absolute;
      left: 460px;
      top: 560px;
      width: 220px;
      height: 220px;
      overflow: visible;
    }}
    .pad-q-text {{
      position: absolute;
      left: 522px;
      top: 602px;
      font-family: {_FONT_STACK};
      font-size: 112px;
      font-weight: 800;
      color: {_PALETTE['terracotta']};
    }}
    .tape-strip {{
      position: absolute;
      width: 124px;
      height: 32px;
      background: {_PALETTE['tape']};
      border-left: 1px dashed rgba(43,43,43,0.18);
      border-right: 1px dashed rgba(43,43,43,0.18);
      box-shadow: 0 3px 8px rgba(32,24,16,0.16);
    }}
    """
    markup = f"""
    <section class="cluster-notebook" id="{html.escape(cluster_id)}">
      <div class="legal-pad" id="legal-pad">
        <div class="tape-strip" style="left: 508px; top: -17px; transform: rotate(-2deg);"></div>
        <div class="pad-header">
          <span>DECISION LEDGER &middot; NO. 01</span>
          <span>{html.escape(title_right)}</span>
        </div>
        <div class="pad-lines"></div>
        <div class="pad-margin-rule"></div>
        <svg class="pad-center-svg" viewBox="0 0 16 790">
          <path id="pad-center-line" d="M 8 0 L 8 780" stroke="#2B2B2B" stroke-width="6.5" stroke-linecap="round" fill="none" stroke-dasharray="780" stroke-dashoffset="780" />
        </svg>
        <div class="pad-col-stamp pad-pros" id="stamp-pros">PROS</div>
        <div class="pad-col-stamp pad-cons" id="stamp-cons">CONS</div>

        <div class="pad-ink-entry" id="strip-pro-1" style="left: 130px; top: 282px;">+ {html.escape(pro_entries[0])}</div>
        <div class="pad-ink-entry" id="strip-pro-2" style="left: 134px; top: 410px;">+ {html.escape(pro_entries[1])}</div>
        <div class="pad-ink-entry" id="strip-con-1" style="left: 618px; top: 282px; color: #7C3623;">&minus; {html.escape(con_entries[0])}</div>
        <div class="pad-ink-entry" id="strip-con-2" style="left: 622px; top: 410px; color: #7C3623;">&minus; {html.escape(con_entries[1])}</div>

        <svg class="pad-q-svg" viewBox="0 0 220 220">
          <circle id="pad-circle" cx="110" cy="110" r="88" stroke="#C4684A" stroke-width="7.5" fill="none" stroke-dasharray="554" stroke-dashoffset="554" />
        </svg>
        <div class="pad-q-text" id="pad-q-mark">?</div>
      </div>
    </section>
    """
    return css, markup


def _build_split_verdict_html(
    cluster_id: str = "cluster-verdict",
    left_px: int = 1920,
    header_text: str = "THE COST OF CHOOSING",
    card_a_kicker: str = "FUTURE A · CHOSEN",
    card_a_title: str = "The Life You Step Into",
    card_a_note: str = "Concrete, lived, irreversible — carrying every unchosen shadow behind it.",
    card_b_kicker: str = "FUTURE B · UNLIVED",
    card_b_title: str = "The Road You Leave Behind",
    card_b_note: str = "Quietly foreclosed the moment a real commitment is signed.",
    card_a_img_rel: str = "",
    card_b_img_rel: str = "",
) -> tuple[str, str]:
    """Primitive 3: Upgraded SplitVerdict — vintage archival Polaroid/index cards + torn-tape X."""
    css = f"""
    .cluster-verdict {{
      position: absolute;
      left: {left_px}px;
      top: 0;
      width: 1920px;
      height: 1080px;
    }}
    .verdict-header {{
      position: absolute;
      left: 520px;
      top: 86px;
      width: 880px;
      text-align: center;
      padding: 18px 36px;
      background: {_PALETTE['sticker']};
      border: 2px solid rgba(43,34,24,0.24);
      box-shadow: 0 16px 34px rgba(32,24,16,0.24);
      font-family: {_FONT_STACK};
      font-size: 40px;
      font-weight: 800;
      letter-spacing: 0.04em;
      color: {_PALETTE['charcoal']};
    }}
    .verdict-card {{
      position: absolute;
      top: 230px;
      width: 660px;
      height: 640px;
      background: linear-gradient(170deg, #FCF9F2 0%, #F2E8D4 100%);
      border: 2px solid rgba(43,34,24,0.26);
      box-shadow:
        inset 0 0 36px rgba(120, 92, 56, 0.14),
        0 28px 60px rgba(32,24,16,0.32);
      padding: 48px 48px;
      display: flex;
      flex-direction: column;
      justify-content: space-between;
    }}
    .verdict-card-a {{ left: 210px; }}
    .verdict-card-b {{ right: 210px; }}
    .vc-photo-frame {{
      width: 100%;
      height: 220px;
      background: rgba(43,34,24,0.08);
      border: 1.5px solid rgba(43,34,24,0.18);
      overflow: hidden;
      margin: 12px 0;
    }}
    .vc-photo-frame img {{
      width: 100%;
      height: 100%;
      object-fit: cover;
      filter: sepia(0.35) contrast(1.06);
    }}
    .vc-kicker {{
      font-family: {_MONO_STACK};
      font-size: 21px;
      font-weight: 700;
      letter-spacing: 0.14em;
      color: {_PALETTE['terracotta']};
    }}
    .vc-title {{
      font-family: {_FONT_STACK};
      font-size: 54px;
      font-weight: 800;
      line-height: 1.12;
      color: {_PALETTE['charcoal']};
    }}
    .vc-note {{
      font-family: {_FONT_STACK};
      font-size: 26px;
      line-height: 1.42;
      color: rgba(43,43,43,0.86);
      border-top: 2px solid rgba(43,34,24,0.16);
      padding-top: 20px;
    }}
    .vc-dim-wash {{
      position: absolute;
      inset: 0;
      background: rgba(34, 30, 26, 0.58);
      pointer-events: none;
    }}
    .vc-tape-x {{
      position: absolute;
      inset: 0;
      pointer-events: none;
    }}
    .vc-tape-bar {{
      position: absolute;
      left: 55px;
      top: 292px;
      width: 550px;
      height: 52px;
      background: linear-gradient(180deg, #CC7153 0%, #B8583B 100%);
      box-shadow: 0 10px 22px rgba(24,18,12,0.36);
      border-left: 4px dashed #FAF6EE;
      border-right: 4px dashed #FAF6EE;
    }}
    """
    img_a = f'<div class="vc-photo-frame"><img src="{card_a_img_rel}" alt="" /></div>' if card_a_img_rel else ""
    img_b = f'<div class="vc-photo-frame"><img src="{card_b_img_rel}" alt="" /></div>' if card_b_img_rel else ""
    markup = f"""
    <section class="cluster-verdict" id="{html.escape(cluster_id)}">
      <div class="verdict-header" id="verdict-header">{html.escape(header_text)}</div>

      <div class="verdict-card verdict-card-a" id="verdict-card-a">
        <div class="tape-strip" style="left: 265px; top: -16px; transform: rotate(-3deg);"></div>
        <div class="vc-kicker">{html.escape(card_a_kicker)}</div>
        {img_a}
        <div class="vc-title">{html.escape(card_a_title)}</div>
        <div class="vc-note">{html.escape(card_a_note)}</div>
      </div>

      <div class="verdict-card verdict-card-b" id="verdict-card-b">
        <div class="tape-strip" style="left: 265px; top: -16px; transform: rotate(2.5deg);"></div>
        <div class="vc-kicker">{html.escape(card_b_kicker)}</div>
        {img_b}
        <div class="vc-title">{html.escape(card_b_title)}</div>
        <div class="vc-note">{html.escape(card_b_note)}</div>
        <div class="vc-dim-wash" id="verdict-b-dim"></div>
        <div class="vc-tape-x" id="verdict-b-x">
          <div class="vc-tape-bar" style="transform: rotate(28deg);"></div>
          <div class="vc-tape-bar" style="transform: rotate(-28deg);"></div>
        </div>
      </div>
    </section>
    """
    return css, markup


def _build_evidence_stack_html(
    props_cut_dir: Path,
    staged_assets_dir: Path,
) -> tuple[str, str]:
    """Primitive 4: RapidEvidenceStack — 45–60% viewport-height props with camera glide."""
    dash_rel = _stage_asset(props_cut_dir / "prop_dashboard.png", staged_assets_dir / "props" / "prop_dashboard.png")
    brief_rel = _stage_asset(props_cut_dir / "prop_briefcase.png", staged_assets_dir / "props" / "prop_briefcase.png")
    ring_rel = _stage_asset(props_cut_dir / "prop_ring.png", staged_assets_dir / "props" / "prop_ring.png")

    css = f"""
    .cluster-evidence {{
      position: absolute;
      left: 3840px;
      top: 0;
      width: 2640px;
      height: 1080px;
    }}
    .ev-prop-wrap {{
      position: absolute;
      display: flex;
      flex-direction: column;
      align-items: center;
    }}
    .ev-cutout {{
      max-width: 100%;
      filter: drop-shadow(0 28px 42px rgba(28,20,14,0.38));
    }}
    .ev-label {{
      margin-top: -16px;
      padding: 14px 32px;
      background: {_PALETTE['sticker']};
      border: 2px solid rgba(43,34,24,0.22);
      box-shadow: 0 14px 28px rgba(32,24,16,0.24);
      font-family: {_FONT_STACK};
      font-size: 36px;
      font-weight: 800;
      letter-spacing: 0.04em;
      color: {_PALETTE['charcoal']};
    }}
    .ev-arrow-svg {{
      position: absolute;
      overflow: visible;
      pointer-events: none;
    }}
    .ev-banner {{
      position: absolute;
      left: 1180px;
      bottom: 66px;
      width: 1180px;
      padding: 22px 40px;
      background: {_PALETTE['sticker']};
      border: 2px solid rgba(43,34,24,0.24);
      box-shadow: 0 18px 38px rgba(32,24,16,0.26);
      text-align: center;
      font-family: {_FONT_STACK};
      font-size: 42px;
      font-weight: 800;
      color: {_PALETTE['charcoal']};
      overflow: hidden;
    }}
    .ev-highlight {{
      position: absolute;
      left: 0;
      top: 0;
      bottom: 0;
      width: 100%;
      background: rgba(212, 162, 60, 0.36);
      transform-origin: left center;
      z-index: 0;
    }}
    .ev-banner-txt {{
      position: relative;
      z-index: 1;
    }}
    """
    markup = f"""
    <section class="cluster-evidence" id="cluster-evidence">
      <!-- Prop 1: Dashboard (540px height = 50% viewport) -->
      <div class="ev-prop-wrap" id="ev-dash" style="left: 160px; top: 140px; width: 700px;">
        <div class="tape-strip" style="top: -14px; transform: rotate(-4deg);"></div>
        <img class="ev-cutout" src="{dash_rel}" alt="Dashboard warning light" style="height: 540px; object-fit: contain;" />
        <div class="ev-label" style="color: {_PALETTE['terracotta']};">WRONG TURN?</div>
      </div>

      <svg class="ev-arrow-svg" style="left: 810px; top: 340px; width: 170px; height: 110px;" viewBox="0 0 170 110">
        <path id="ev-arrow-1" d="M 10 65 Q 85 15 156 48" stroke="#C4684A" stroke-width="7" fill="none" stroke-linecap="round" stroke-dasharray="190" stroke-dashoffset="190" />
      </svg>

      <!-- Prop 2: Briefcase (530px height) -->
      <div class="ev-prop-wrap" id="ev-brief" style="left: 960px; top: 130px; width: 680px;">
        <div class="tape-strip" style="top: -14px; transform: rotate(3deg);"></div>
        <img class="ev-cutout" src="{brief_rel}" alt="Briefcase" style="height: 530px; object-fit: contain;" />
        <div class="ev-label">TAKE THE JOB</div>
      </div>

      <svg class="ev-arrow-svg" style="left: 1600px; top: 340px; width: 170px; height: 110px;" viewBox="0 0 170 110">
        <path id="ev-arrow-2" d="M 10 42 Q 85 88 156 44" stroke="#C4684A" stroke-width="7" fill="none" stroke-linecap="round" stroke-dasharray="190" stroke-dashoffset="190" />
      </svg>

      <!-- Prop 3: Ring (510px height) -->
      <div class="ev-prop-wrap" id="ev-ring" style="left: 1750px; top: 145px; width: 680px;">
        <div class="tape-strip" style="top: -14px; transform: rotate(-2deg);"></div>
        <img class="ev-cutout" src="{ring_rel}" alt="Wedding ring" style="height: 510px; object-fit: contain;" />
        <div class="ev-label">GET MARRIED</div>
      </div>

      <div class="ev-banner" id="ev-banner">
        <div class="ev-highlight" id="ev-highlight"></div>
        <span class="ev-banner-txt">ONE CLEAN ROUTE WHERE DOUBT DISAPPEARS?</span>
      </div>
    </section>
    """
    return css, markup


def _build_parallax_portrait_html(
    bg_scene_path: Path,
    kierkegaard_cutout_path: Path,
    staged_assets_dir: Path,
    kicker: str = "COPENHAGEN · EITHER / OR",
    nameplate: str = "SØREN KIERKEGAARD · 1843",
) -> tuple[str, str]:
    """Primitive 5: ParallaxPortrait — true 3-plane CSS 3D with bottom-anchored cutout."""
    bg_rel = _stage_asset(bg_scene_path, staged_assets_dir / "scenes" / bg_scene_path.name)
    fg_rel = _stage_asset(kierkegaard_cutout_path, staged_assets_dir / "props" / kierkegaard_cutout_path.name)

    css = f"""
    .portrait-stage {{
      position: absolute;
      inset: 0;
      perspective: 1200px;
      overflow: hidden;
      background: {_PALETTE['parchment']};
    }}
    .portrait-world {{
      position: absolute;
      inset: 0;
      transform-style: preserve-3d;
    }}
    .p-plane-bg {{
      position: absolute;
      left: -140px;
      top: -90px;
      width: 2200px;
      height: 1260px;
      transform: translateZ(-140px) scale(1.14);
      background-image: linear-gradient(rgba(239,230,211,0.30), rgba(43,43,43,0.28)), url('{bg_rel}');
      background-size: cover;
      background-position: center;
      filter: sepia(0.32) contrast(1.04);
    }}
    .p-plane-fg {{
      position: absolute;
      left: 50%;
      bottom: -82px;
      width: 820px;
      height: 980px;
      margin-left: -410px;
      transform: translateZ(0px);
      display: flex;
      align-items: flex-end;
      justify-content: center;
      pointer-events: none;
    }}
    .p-plane-fg img {{
      height: 100%;
      width: auto;
      object-fit: contain;
      object-position: bottom center;
      filter: drop-shadow(0 28px 46px rgba(43,43,43,0.45));
    }}
    .p-plane-plate {{
      position: absolute;
      left: 110px;
      bottom: 118px;
      transform: translateZ(90px);
      padding: 26px 40px 22px 40px;
      background: {_PALETTE['sticker']};
      border: 2px solid rgba(43,43,43,0.22);
      box-shadow: 0 22px 44px rgba(43,43,43,0.32);
    }}
    .p-plate-kicker {{
      font-family: {_MONO_STACK};
      font-size: 20px;
      font-weight: 700;
      letter-spacing: 0.16em;
      color: {_PALETTE['terracotta']};
      margin-bottom: 6px;
    }}
    .p-plate-name {{
      font-family: {_FONT_STACK};
      font-size: 52px;
      font-weight: 800;
      color: {_PALETTE['charcoal']};
      letter-spacing: 0.02em;
    }}
    .p-plate-rule {{
      margin-top: 12px;
      height: 6px;
      width: 100%;
      background: {_PALETTE['terracotta']};
      transform-origin: left center;
    }}
    """
    markup = f"""
    <section class="portrait-stage" id="portrait-stage">
      <div class="portrait-world" id="portrait-world">
        <div class="p-plane-bg" id="p-plane-bg"></div>
        <div class="p-plane-fg" id="p-plane-fg">
          <img src="{fg_rel}" alt="{html.escape(nameplate)}" />
        </div>
        <div class="p-plane-plate" id="p-plane-plate">
          <div class="tape-strip" style="left: 36px; top: -14px; transform: rotate(-3deg);"></div>
          <div class="p-plate-kicker">{html.escape(kicker)}</div>
          <div class="p-plate-name">{html.escape(nameplate)}</div>
          <div class="p-plate-rule" id="p-plate-rule"></div>
        </div>
      </div>
    </section>
    """
    return css, markup


def _build_stat_reveal_html(
    scene_id: str,
    stat_value: str,
    stat_label: str,
    bars: list[dict[str, Any]] | None = None,
) -> str:
    """Primitive 6: StatReveal — paper-layered animated number/bar counter over grid paper."""
    bar_rows = ""
    for idx, b in enumerate((bars or [])[:4]):
        pct = max(8, min(100, int(b.get("pct", 60))))
        lbl = html.escape(str(b.get("label", f"Metric {idx+1}")))
        color = _PALETTE["terracotta"] if idx % 2 == 0 else _PALETTE["ochre"]
        bar_rows += (
            f'<div class="sr-bar-row">'
            f'<div class="sr-bar-lbl">{lbl}</div>'
            f'<div class="sr-bar-track"><div class="sr-bar-fill" style="width:{pct}%;background:{color};"></div></div>'
            f'</div>'
        )
    return f"""
    <section class="vox-scene vox-stat-reveal" id="{html.escape(scene_id)}">
      <div class="sr-card">
        <div class="tape-strip" style="left:460px;top:-16px;transform:rotate(-2deg);"></div>
        <div class="sr-value">{html.escape(stat_value)}</div>
        <div class="sr-label">{html.escape(stat_label)}</div>
        {f'<div class="sr-bars">{bar_rows}</div>' if bar_rows else ''}
      </div>
    </section>
    """


def _build_archival_quote_html(
    scene_id: str,
    quote_text: str,
    attribution: str = "",
) -> str:
    """Primitive 7: ArchivalQuote — torn newspaper clipping with live #D4A23C ochre highlighter sweep."""
    return f"""
    <section class="vox-scene vox-archival-quote" id="{html.escape(scene_id)}">
      <div class="aq-clipping">
        <div class="tape-strip" style="left:480px;top:-16px;transform:rotate(2deg);"></div>
        <div class="aq-kicker">ARCHIVAL CLIPPING</div>
        <div class="aq-quote-wrap">
          <div class="aq-highlight"></div>
          <blockquote class="aq-quote">&ldquo;{html.escape(quote_text)}&rdquo;</blockquote>
        </div>
        {f'<div class="aq-attr">&mdash; {html.escape(attribution)}</div>' if attribution else ''}
      </div>
    </section>
    """


def _build_hero_video_insert_html(
    scene_id: str,
    video_rel: str,
    caption_label: str = "",
) -> str:
    """Primitive 8: HeroVideoInsert — full-bleed Veo clip framed with subtle paper grain overlay."""
    return f"""
    <section class="vox-scene vox-hero-video" id="{html.escape(scene_id)}">
      <video class="hv-video" src="{html.escape(video_rel)}" muted playsinline preload="auto"></video>
      {f'<div class="hv-plate">{html.escape(caption_label)}</div>' if caption_label else ''}
    </section>
    """


def _shared_extra_primitives_css() -> str:
    return f"""
    .vox-scene {{
      position: absolute;
      inset: 0;
      display: flex;
      align-items: center;
      justify-content: center;
    }}
    .sr-card, .aq-clipping {{
      position: relative;
      width: 1120px;
      padding: 64px 72px;
      background: linear-gradient(175deg, #FCF9F2 0%, #F1E6D2 100%);
      border: 2px solid rgba(43,34,24,0.24);
      box-shadow: 0 28px 60px rgba(32,24,16,0.30);
    }}
    .sr-value {{
      font-family: {_FONT_STACK};
      font-size: 132px;
      font-weight: 800;
      color: {_PALETTE['terracotta']};
      line-height: 1.0;
      margin-bottom: 18px;
    }}
    .sr-label {{
      font-family: {_FONT_STACK};
      font-size: 38px;
      font-weight: 700;
      color: {_PALETTE['charcoal']};
      line-height: 1.3;
    }}
    .sr-bars {{ margin-top: 34px; display: flex; flex-direction: column; gap: 18px; }}
    .sr-bar-lbl {{ font-family: {_MONO_STACK}; font-size: 20px; font-weight: 700; margin-bottom: 6px; }}
    .sr-bar-track {{ height: 22px; background: rgba(43,34,24,0.12); }}
    .sr-bar-fill {{ height: 100%; transform-origin: left center; }}
    .aq-kicker {{
      font-family: {_MONO_STACK};
      font-size: 20px;
      font-weight: 700;
      letter-spacing: 0.16em;
      color: {_PALETTE['terracotta']};
      margin-bottom: 18px;
    }}
    .aq-quote-wrap {{ position: relative; padding: 12px 18px; overflow: hidden; }}
    .aq-highlight {{
      position: absolute;
      inset: 0;
      background: rgba(212, 162, 60, 0.34);
      transform-origin: left center;
    }}
    .aq-quote {{
      position: relative;
      font-family: {_FONT_STACK};
      font-size: 46px;
      font-weight: 700;
      line-height: 1.32;
      color: {_PALETTE['charcoal']};
    }}
    .aq-attr {{
      margin-top: 24px;
      font-family: {_MONO_STACK};
      font-size: 22px;
      font-weight: 700;
      color: rgba(43,34,24,0.78);
    }}
    .hv-video {{
      width: 100%;
      height: 100%;
      object-fit: cover;
    }}
    .hv-plate {{
      position: absolute;
      left: 96px;
      bottom: 84px;
      padding: 18px 34px;
      background: {_PALETTE['sticker']};
      border: 2px solid rgba(43,34,24,0.22);
      box-shadow: 0 18px 36px rgba(24,18,12,0.32);
      font-family: {_FONT_STACK};
      font-size: 36px;
      font-weight: 800;
      color: {_PALETTE['charcoal']};
    }}
    """


def _synthesize_fallback_sfx(sfx_type: str, out_path: Path) -> Path:
    """Synthesize a clean subtle procedural foley WAV if brand/sfx/<type>.wav is missing."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sr = 44100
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


def mix_audio_with_sfx(
    narration_wav: Path,
    sfx_events: list[dict[str, Any]],
    output_wav: Path,
    duration_sec: float,
    brand_sfx_dir: Path | None = None,
    sfx_boost: float = 1.75,
    bgm_path: Path | None = None,
    bgm_volume: float = 0.08,
) -> dict[str, Any]:
    """Mix trimmed narration.wav with boosted (+4..6 dB) foley SFX and optional ducked BGM."""
    sfx_dir = brand_sfx_dir or (BRAND_DIR / "sfx")
    fallback_dir = default_hyperframes_tmp_dir() / "sfx_fallback"
    output_wav.parent.mkdir(parents=True, exist_ok=True)

    resolved_events: list[tuple[float, Path, float]] = []
    synthesized: list[str] = []
    for ev in sfx_events:
        t_sec = float(ev["time_sec"])
        if t_sec < 0 or t_sec >= duration_sec:
            continue
        stype = str(ev["sfx_type"])
        raw_gain = float(ev.get("gain", 0.35))
        gain = min(0.92, raw_gain * sfx_boost)
        wav_path = sfx_dir / f"{stype}.wav"
        if not wav_path.exists():
            wav_path = _synthesize_fallback_sfx(stype, fallback_dir / f"{stype}.wav")
            if stype not in synthesized:
                synthesized.append(stype)
        resolved_events.append((t_sec, wav_path, gain))

    if not resolved_events and (bgm_path is None or not bgm_path.exists()):
        subprocess.run(
            [
                "ffmpeg", "-y", "-i", str(narration_wav),
                "-t", f"{duration_sec:.3f}",
                "-af", f"afade=t=out:st={max(0.0, duration_sec - 0.04):.3f}:d=0.04",
                "-ar", "48000", "-ac", "2", str(output_wav),
            ],
            check=True,
            capture_output=True,
        )
        return {"synthesized": synthesized, "sfx_count": 0, "has_bgm": False}

    cmd = ["ffmpeg", "-y", "-i", str(narration_wav)]
    has_bgm = bgm_path is not None and bgm_path.exists()
    if has_bgm:
        cmd.extend(["-stream_loop", "-1", "-i", str(bgm_path)])
    for _, wav_path, _ in resolved_events:
        cmd.extend(["-i", str(wav_path)])

    filter_parts = [
        f"[0:a]atrim=0:{duration_sec:.3f},asetpts=PTS-STARTPTS,"
        f"aformat=sample_rates=48000:channel_layouts=stereo,"
        f"afade=t=out:st={max(0.0, duration_sec - 0.04):.3f}:d=0.04[narr]"
    ]
    mix_labels = ["[narr]"]
    next_idx = 1
    if has_bgm:
        filter_parts.append(
            f"[1:a]atrim=0:{duration_sec:.3f},asetpts=PTS-STARTPTS,"
            f"aformat=sample_rates=48000:channel_layouts=stereo,"
            f"volume={bgm_volume:.3f},afade=t=out:st={max(0.0, duration_sec - 0.25):.3f}:d=0.25[bgm]"
        )
        mix_labels.append("[bgm]")
        next_idx = 2

    for idx, (t_sec, _, gain) in enumerate(resolved_events, start=next_idx):
        delay_ms = max(0, int(round(t_sec * 1000)))
        lbl = f"[s{idx}]"
        filter_parts.append(
            f"[{idx}:a]aformat=sample_rates=48000:channel_layouts=stereo,"
            f"volume={gain:.3f},adelay={delay_ms}|{delay_ms}[s{idx}]"
        )
        mix_labels.append(lbl)

    n_inputs = len(mix_labels)
    filter_parts.append(
        f"{''.join(mix_labels)}amix=inputs={n_inputs}:duration=first:normalize=0,"
        f"alimiter=limit=0.95[outa]"
    )
    cmd.extend(["-filter_complex", ";".join(filter_parts), "-map", "[outa]", "-ar", "48000", "-ac", "2", str(output_wav)])
    subprocess.run(cmd, check=True, capture_output=True)
    return {"synthesized": synthesized, "sfx_count": len(resolved_events), "has_bgm": has_bgm}


def _find_word_time(words: list[dict[str, Any]], needle: str, min_start: float = 0.0) -> float:
    """Find the first word matching needle (case-insensitive substring) at or after min_start."""
    low = needle.lower()
    for w in words:
        if float(w["start"]) < min_start:
            continue
        cleaned = str(w["word"]).lower().strip(".,?!:;\"'-")
        if low in cleaned:
            return float(w["start"])
    raise ValueError(f"Could not find word '{needle}' >= {min_start}s in word_timestamps.json")


def build_episode2_opening_prototype(
    out_dir: Path,
    slug: str = "if-you-get-married-you-will-regret-it-if-you-do-no",
) -> dict[str, Any]:
    """Build Episode 2's upgraded 42.9s Vox + Tactile Evidence Desk v2 prototype."""
    pdir = project_dir(slug)
    ts_data = json.loads((pdir / "word_timestamps.json").read_text(encoding="utf-8"))
    words: list[dict[str, Any]] = ts_data["words"]

    t_black_line = _find_word_time(words, "black", 0.0)          # 0.92
    t_yellow_pad = _find_word_time(words, "yellow", 1.5)         # 2.38
    t_right_life = _find_word_time(words, "right", 3.5)          # 4.60
    t_both_cols = _find_word_time(words, "both", 6.0)            # 7.20
    t_hardest = _find_word_time(words, "hardest", 9.5)           # 10.78
    t_kills = _find_word_time(words, "kills", 14.0)              # 16.50
    t_warning = _find_word_time(words, "warning", 19.5)          # 21.32
    t_dashboard = _find_word_time(words, "dashboard", 20.0)      # 22.34
    t_take_job = _find_word_time(words, "take", 24.5)            # 25.50
    t_get_married = _find_word_time(words, "married", 26.5)      # 27.80
    t_clean_route = _find_word_time(words, "clean", 29.5)        # 31.44
    t_danish = _find_word_time(words, "danish", 34.0)            # 36.00

    t_works_end = 42.42
    for w in words:
        if float(w["start"]) >= 40.0 and "works" in str(w["word"]).lower():
            t_works_end = float(w["end"])
            break
    duration_sec = round(t_works_end + 0.48, 2)  # 42.90s
    t_pan_portrait = round(t_danish - 0.96, 2)   # 35.04s

    out_dir.mkdir(parents=True, exist_ok=True)
    staged_assets_dir = out_dir / "assets"
    props_cut_dir = pdir / "05_visuals" / "props_cut"
    bg_copenhagen = pdir / "05_visuals" / "scenes" / "bg_copenhagen.jpg"
    kierkegaard_cut = props_cut_dir / "prop_kierkegaard.png"

    css_bg, html_bg = _build_editorial_backdrop_html(BRAND_DIR / "assets" / "textures", staged_assets_dir)
    css_pad, html_pad = _build_notebook_cluster_html()
    css_verdict, html_verdict = _build_split_verdict_html()
    css_ev, html_ev = _build_evidence_stack_html(props_cut_dir, staged_assets_dir)
    css_port, html_port = _build_parallax_portrait_html(bg_copenhagen, kierkegaard_cut, staged_assets_dir)

    cues = {
        "duration": duration_sec,
        "t_black_line": t_black_line,
        "t_yellow_pad": t_yellow_pad,
        "t_right_life": t_right_life,
        "t_both_cols": t_both_cols,
        "t_hardest": t_hardest,
        "t_kills": t_kills,
        "t_warning": t_warning,
        "t_dashboard": t_dashboard,
        "t_take_job": t_take_job,
        "t_get_married": t_get_married,
        "t_clean_route": t_clean_route,
        "t_pan_portrait": t_pan_portrait,
        "t_danish": t_danish,
    }
    cues_json = json.dumps(cues)

    sfx_events = [
        SfxEvent(0.05, "card_slap", 0.38),
        SfxEvent(t_black_line, "marker_swoosh", 0.34),
        SfxEvent(t_yellow_pad, "stamp_thud", 0.36),
        SfxEvent(t_right_life, "marker_swoosh", 0.32),
        SfxEvent(t_both_cols, "paper_slide", 0.32),
        SfxEvent(t_hardest - 0.15, "camera_whoosh_soft", 0.30),
        SfxEvent(t_kills, "stamp_thud", 0.44),
        SfxEvent(t_warning - 0.25, "camera_whoosh_soft", 0.30),
        SfxEvent(t_warning, "card_slap", 0.38),
        SfxEvent(t_dashboard, "paper_tear", 0.34),
        SfxEvent(t_take_job, "card_slap", 0.38),
        SfxEvent(t_get_married, "card_slap", 0.38),
        SfxEvent(t_clean_route, "marker_swoosh", 0.34),
        SfxEvent(t_pan_portrait, "camera_whoosh_soft", 0.34),
        SfxEvent(t_danish + 0.5, "paper_tear", 0.32),
    ]

    index_html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>Episode 2 — Vox Prototype v2</title>
  <script src="https://cdn.jsdelivr.net/npm/gsap@3/dist/gsap.min.js"></script>
  <style>
    * {{ box-sizing: border-box; margin: 0; padding: 0; }}
    html, body {{
      width: 1920px;
      height: 1080px;
      overflow: hidden;
      background: {_PALETTE['parchment']};
      color: {_PALETTE['charcoal']};
      font-family: {_FONT_STACK};
    }}
    #root {{
      position: relative;
      width: 1920px;
      height: 1080px;
      overflow: hidden;
      background: {_PALETTE['parchment']};
    }}
    .desk-world {{
      position: absolute;
      left: 0;
      top: 0;
      width: 6480px;
      height: 1080px;
      will-change: transform;
      transform-origin: 960px 540px;
    }}
    {css_bg}
    {css_pad}
    {css_verdict}
    {css_ev}
    {css_port}
  </style>
</head>
<body>
  <div id="root" class="composition" data-composition-id="root" data-start="0" data-duration="{duration_sec:.3f}" data-width="1920" data-height="1080" data-fps="24">
    <audio id="vox-audio" src="mixed_audio.wav" data-start="0" data-duration="{duration_sec:.3f}" data-track-index="0" data-volume="1"></audio>
    <div id="desk-layer" style="position:absolute;inset:0;overflow:hidden;">
      {html_bg}
      <div class="desk-world" id="desk-world">
        {html_pad}
        {html_verdict}
        {html_ev}
      </div>
      {html_port}
      <div class="ed-grain-stepped" id="ed-grain-stepped"></div>
      <div class="ed-vignette"></div>
    </div>
  </div>
  <script>
    (function() {{
      const C = {cues_json};
      const tl = gsap.timeline({{ paused: true }});

      gsap.set("#ed-underlay", {{ x: 0, y: 0, scale: 1.04 }});
      gsap.set("#ed-halftone", {{ x: 0, y: 0 }});
      gsap.set("#ed-grain-stepped", {{ x: 0, y: 0 }});
      gsap.set("#desk-world", {{ x: 0, y: 0, scale: 1.0 }});

      // Cluster 1: EditorialNotebook
      gsap.set("#legal-pad", {{ y: 90, rotation: -3.5, scale: 0.92, autoAlpha: 0 }});
      gsap.set(["#stamp-pros", "#stamp-cons"], {{ scale: 1.5, rotation: -6, autoAlpha: 0 }});
      gsap.set(["#strip-pro-1", "#strip-pro-2", "#strip-con-1", "#strip-con-2"], {{ x: -20, autoAlpha: 0 }});
      gsap.set("#pad-q-mark", {{ scale: 0.5, autoAlpha: 0 }});

      // Cluster 2: SplitVerdict
      gsap.set("#verdict-header", {{ y: -26, autoAlpha: 0 }});
      gsap.set("#verdict-card-a", {{ y: 60, rotation: -1.8, autoAlpha: 0 }});
      gsap.set("#verdict-card-b", {{ y: 60, rotation: 2.1, autoAlpha: 0 }});
      gsap.set("#verdict-b-dim", {{ autoAlpha: 0 }});
      gsap.set("#verdict-b-x", {{ scale: 1.45, rotation: -4, autoAlpha: 0 }});

      // Cluster 3: RapidEvidenceStack (arrows hidden until target prop enters)
      gsap.set("#ev-dash", {{ y: -70, rotation: -4, scale: 0.86, autoAlpha: 0 }});
      gsap.set("#ev-brief", {{ y: -70, rotation: 2.5, scale: 0.86, autoAlpha: 0 }});
      gsap.set("#ev-ring", {{ y: -70, rotation: -2.5, scale: 0.86, autoAlpha: 0 }});
      gsap.set("#ev-banner", {{ y: 40, autoAlpha: 0 }});
      gsap.set("#ev-highlight", {{ scaleX: 0 }});

      // Scene 4: ParallaxPortrait
      gsap.set("#portrait-stage", {{ autoAlpha: 0 }});
      gsap.set("#portrait-world", {{ scale: 1.04, rotationY: -3, x: 24 }});
      gsap.set("#p-plane-plate", {{ x: -48, autoAlpha: 0 }});
      gsap.set("#p-plate-rule", {{ scaleX: 0 }});

      // Continuous subtle backdrop drift + 10fps stepped paper grain
      tl.to("#ed-underlay", {{ x: -36, y: -16, duration: C.t_pan_portrait, ease: "none" }}, 0);
      tl.to("#ed-halftone", {{ x: 28, y: 18, duration: C.t_pan_portrait, ease: "none" }}, 0);
      for (let g = 0; g < Math.floor(C.duration * 10); g++) {{
        const gx = ((g * 17) % 24) - 12;
        const gy = ((g * 13) % 24) - 12;
        tl.set("#ed-grain-stepped", {{ x: gx, y: gy }}, g * 0.1);
      }}

      // Cluster 1: EditorialNotebook + continuous ambient push (1.00 -> 1.04)
      tl.to("#legal-pad", {{ y: 0, rotation: -1.1, scale: 1.0, autoAlpha: 1, duration: 0.42, ease: "back.out(1.4)" }}, 0.05);
      tl.to("#legal-pad", {{ scale: 1.04, rotation: -0.5, duration: C.t_hardest - 0.6, ease: "none" }}, 0.50);
      tl.to("#pad-center-line", {{ strokeDashoffset: 0, duration: 0.72, ease: "power2.inOut" }}, C.t_black_line);
      tl.to("#stamp-pros", {{ scale: 1, rotation: -2, autoAlpha: 1, duration: 0.28, ease: "back.out(2)" }}, C.t_yellow_pad);
      tl.to("#stamp-cons", {{ scale: 1, rotation: 2, autoAlpha: 1, duration: 0.28, ease: "back.out(2)" }}, C.t_yellow_pad + 0.16);
      tl.to("#strip-pro-1", {{ x: 0, autoAlpha: 1, duration: 0.30, ease: "power2.out" }}, C.t_yellow_pad + 0.35);
      tl.to("#strip-con-1", {{ x: 0, autoAlpha: 1, duration: 0.30, ease: "power2.out" }}, C.t_yellow_pad + 0.55);
      tl.to("#pad-circle", {{ strokeDashoffset: 0, duration: 0.65, ease: "power2.inOut" }}, C.t_right_life);
      tl.to("#pad-q-mark", {{ scale: 1, autoAlpha: 1, duration: 0.30, ease: "back.out(1.8)" }}, C.t_right_life + 0.25);
      tl.to("#strip-pro-2", {{ x: 0, autoAlpha: 1, duration: 0.30, ease: "power2.out" }}, C.t_both_cols);
      tl.to("#strip-con-2", {{ x: 0, autoAlpha: 1, duration: 0.30, ease: "power2.out" }}, C.t_both_cols + 0.18);

      // Cluster 2: SplitVerdict pan + continuous ambient drift
      tl.to("#desk-world", {{ x: -1920, duration: 0.90, ease: "power3.inOut" }}, C.t_hardest - 0.15);
      tl.to("#verdict-header", {{ y: 0, autoAlpha: 1, duration: 0.40, ease: "power2.out" }}, C.t_hardest + 0.25);
      tl.to("#verdict-card-a", {{ y: 0, rotation: -1.4, autoAlpha: 1, duration: 0.45, ease: "back.out(1.3)" }}, C.t_hardest + 0.45);
      tl.to("#verdict-card-b", {{ y: 0, rotation: 1.8, autoAlpha: 1, duration: 0.45, ease: "back.out(1.3)" }}, C.t_hardest + 0.65);
      tl.to("#cluster-verdict", {{ scale: 1.035, duration: (C.t_warning - C.t_hardest) - 0.6, ease: "none" }}, C.t_hardest + 0.50);
      tl.to("#verdict-b-dim", {{ autoAlpha: 1, duration: 0.32, ease: "power2.out" }}, C.t_kills);
      tl.to("#verdict-b-x", {{ scale: 1, rotation: 0, autoAlpha: 1, duration: 0.28, ease: "back.out(2.2)" }}, C.t_kills);

      // Cluster 3: RapidEvidenceStack — tight pan from prop to prop (50%+ viewport height)
      tl.to("#desk-world", {{ x: -3460, duration: 0.85, ease: "power3.inOut" }}, C.t_warning - 0.25);
      tl.to("#ev-dash", {{ y: 0, rotation: -2.2, scale: 1, autoAlpha: 1, duration: 0.38, ease: "back.out(1.5)" }}, C.t_warning + 0.10);

      // Glide to Briefcase right as "Take the job" hits + draw arrow-1 into it
      tl.to("#desk-world", {{ x: -4180, duration: 0.75, ease: "power2.inOut" }}, C.t_take_job - 0.20);
      tl.to("#ev-arrow-1", {{ strokeDashoffset: 0, duration: 0.36, ease: "power2.out" }}, C.t_take_job - 0.05);
      tl.to("#ev-brief", {{ y: 0, rotation: 1.5, scale: 1, autoAlpha: 1, duration: 0.36, ease: "back.out(1.6)" }}, C.t_take_job);

      // Glide to Ring right as "get married" hits + draw arrow-2 into it
      tl.to("#desk-world", {{ x: -4720, duration: 0.75, ease: "power2.inOut" }}, C.t_get_married - 0.20);
      tl.to("#ev-arrow-2", {{ strokeDashoffset: 0, duration: 0.36, ease: "power2.out" }}, C.t_get_married - 0.05);
      tl.to("#ev-ring", {{ y: 0, rotation: -1.8, scale: 1, autoAlpha: 1, duration: 0.36, ease: "back.out(1.6)" }}, C.t_get_married);

      // Pull slightly back to reveal banner + ochre highlighter sweep on "one clean route"
      tl.to("#desk-world", {{ x: -4560, duration: 0.80, ease: "power2.out" }}, C.t_clean_route - 0.40);
      tl.to("#ev-banner", {{ y: 0, autoAlpha: 1, duration: 0.35, ease: "power2.out" }}, C.t_clean_route - 0.30);
      tl.to("#ev-highlight", {{ scaleX: 1, duration: 0.70, ease: "power2.inOut" }}, C.t_clean_route);

      // Scene 4: 3D ParallaxPortrait ("Yet, a sharp Danish philosopher...")
      tl.to("#portrait-stage", {{ autoAlpha: 1, duration: 0.65, ease: "power2.inOut" }}, C.t_pan_portrait);
      tl.to("#portrait-world", {{
        scale: 1.0,
        rotationY: 2.2,
        x: -18,
        duration: C.duration - C.t_pan_portrait,
        ease: "sine.inOut"
      }}, C.t_pan_portrait);
      tl.to("#p-plane-plate", {{ x: 0, autoAlpha: 1, duration: 0.55, ease: "power3.out" }}, C.t_danish + 0.45);
      tl.to("#p-plate-rule", {{ scaleX: 1, duration: 0.50, ease: "power2.out" }}, C.t_danish + 0.75);

      window.__timelines = window.__timelines || {{}};
      window.__timelines["root"] = tl;
    }})();
  </script>
</body>
</html>
"""

    (out_dir / "index.html").write_text(index_html, encoding="utf-8")
    (out_dir / "hyperframes.json").write_text(
        json.dumps(
            {
                "entry": "index.html",
                "width": 1920,
                "height": 1080,
                "fps": 24,
                "duration": duration_sec,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (out_dir / "sfx_events.json").write_text(
        json.dumps([e.to_dict() for e in sfx_events], indent=2),
        encoding="utf-8",
    )

    mixed_wav = out_dir / "mixed_audio.wav"
    mix_info = mix_audio_with_sfx(
        narration_wav=pdir / "04_audio" / "narration.wav",
        sfx_events=[e.to_dict() for e in sfx_events],
        output_wav=mixed_wav,
        duration_sec=duration_sec,
    )
    return {
        "out_dir": str(out_dir),
        "duration_sec": duration_sec,
        "cues": cues,
        "sfx_events": [e.to_dict() for e in sfx_events],
        "mixed_audio": str(mixed_wav),
        "mix_info": mix_info,
    }


def compile_choreography_to_hyperframes(
    slug: str,
    out_dir: Path | None = None,
    choreography_path: Path | None = None,
) -> dict[str, Any]:
    """Compile any valid choreography.json + 05_visuals/ into a HyperFrames composition + mixed audio."""
    pdir = project_dir(slug)
    c_path = choreography_path or (pdir / "05_visuals" / "choreography.json")
    if not c_path.exists():
        raise FileNotFoundError(f"Missing choreography.json at {c_path}")
    choreo = json.loads(c_path.read_text(encoding="utf-8"))
    scenes: list[dict[str, Any]] = list(choreo.get("scenes") or [])
    if not scenes:
        raise ValueError("choreography.json contains no scenes")

    hf_dir = out_dir or (pdir / "06_render" / "vox_hyperframes")
    hf_dir.mkdir(parents=True, exist_ok=True)
    staged_assets_dir = hf_dir / "assets"
    props_cut_dir = pdir / "05_visuals" / "props_cut"
    scenes_dir = pdir / "05_visuals" / "scenes"

    duration_sec = round(max(float(s.get("end_sec", 0.0)) for s in scenes), 3)
    css_bg, html_bg = _build_editorial_backdrop_html(BRAND_DIR / "assets" / "textures", staged_assets_dir)

    scene_blocks: list[str] = []
    gsap_specs: list[dict[str, Any]] = []
    sfx_events: list[dict[str, Any]] = []

    for idx, sc in enumerate(scenes):
        sid = f"vox-scene-{idx:02d}"
        tmpl = str(sc.get("template") or "archival_quote")
        t_start = float(sc.get("start_sec", 0.0))
        t_end = float(sc.get("end_sec", t_start + 5.0))
        title = str(sc.get("title") or "")
        subtitle = str(sc.get("subtitle") or "")
        props = list(sc.get("props") or [])
        bg_asset = str(sc.get("background_asset") or "")

        if tmpl == "editorial_notebook":
            _, body = _build_notebook_cluster_html(
                cluster_id=sid,
                left_px=0,
                title_right=title or "CASE NOTES",
            )
            scene_blocks.append(f'<div class="vox-scene" id="{sid}-wrap">{body}</div>')
        elif tmpl == "split_verdict":
            _, body = _build_split_verdict_html(
                cluster_id=sid,
                left_px=0,
                header_text=title or "THE COST OF CHOOSING",
                card_a_title=str(sc.get("card_a_title") or "Option A"),
                card_b_title=str(sc.get("card_b_title") or "Option B"),
            )
            scene_blocks.append(f'<div class="vox-scene" id="{sid}-wrap">{body}</div>')
        elif tmpl == "stat_reveal":
            scene_blocks.append(
                _build_stat_reveal_html(
                    scene_id=f"{sid}-wrap",
                    stat_value=str(sc.get("stat_value") or title or "01"),
                    stat_label=subtitle or str(sc.get("narration_excerpt") or ""),
                    bars=sc.get("bars"),
                )
            )
        elif tmpl == "parallax_portrait":
            bg_path = scenes_dir / bg_asset if bg_asset else next(scenes_dir.glob("*.*"), Path("missing"))
            fg_name = props[0] if props else ""
            fg_path = props_cut_dir / fg_name if fg_name else next(props_cut_dir.glob("*.png"), Path("missing"))
            _, body = _build_parallax_portrait_html(
                bg_scene_path=bg_path,
                kierkegaard_cutout_path=fg_path,
                staged_assets_dir=staged_assets_dir,
                kicker=subtitle or "ARCHIVAL PORTRAIT",
                nameplate=title or "KEY FIGURE",
            )
            scene_blocks.append(f'<div class="vox-scene" id="{sid}-wrap">{body}</div>')
        elif tmpl == "hero_video_insert" and sc.get("video_asset"):
            v_src = pdir / "05_visuals" / str(sc["video_asset"])
            v_rel = _stage_asset(v_src, staged_assets_dir / "video" / v_src.name)
            scene_blocks.append(_build_hero_video_insert_html(f"{sid}-wrap", v_rel, title))
        else:
            # archival_quote / rapid_evidence_stack / desk_pan_board fallback with optional prop
            if props:
                p_rel = _stage_asset(props_cut_dir / props[0], staged_assets_dir / "props" / props[0])
                scene_blocks.append(
                    f'<section class="vox-scene" id="{sid}-wrap">'
                    f'<div class="ev-prop-wrap" style="position:relative;align-items:center;">'
                    f'<img class="ev-cutout" src="{p_rel}" alt="" style="height:540px;object-fit:contain;" />'
                    f'<div class="ev-label">{html.escape(title or subtitle)}</div>'
                    f'</div></section>'
                )
            else:
                scene_blocks.append(
                    _build_archival_quote_html(
                        scene_id=f"{sid}-wrap",
                        quote_text=title or str(sc.get("narration_excerpt") or ""),
                        attribution=subtitle,
                    )
                )

        gsap_specs.append({"id": f"{sid}-wrap", "start": t_start, "end": t_end})
        for cue in sc.get("sfx_cues") or [{"time_sec": t_start + 0.05, "sfx_type": "card_slap", "gain": 0.36}]:
            sfx_events.append(
                SfxEvent(
                    float(cue.get("time_sec", t_start)),
                    str(cue.get("sfx_type", "card_slap")),
                    float(cue.get("gain", 0.36)),
                ).to_dict()
            )

    specs_json = json.dumps({"scenes": gsap_specs, "duration": duration_sec})
    index_html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>{html.escape(str(choreo.get('working_title') or slug))}</title>
  <script src="https://cdn.jsdelivr.net/npm/gsap@3/dist/gsap.min.js"></script>
  <style>
    * {{ box-sizing: border-box; margin: 0; padding: 0; }}
    html, body {{ width: 1920px; height: 1080px; overflow: hidden; background: {_PALETTE['parchment']}; color: {_PALETTE['charcoal']}; font-family: {_FONT_STACK}; }}
    #root {{ position: relative; width: 1920px; height: 1080px; overflow: hidden; background: {_PALETTE['parchment']}; }}
    {css_bg}
    {_shared_extra_primitives_css()}
    .ev-prop-wrap {{ display: flex; flex-direction: column; align-items: center; }}
    .ev-cutout {{ filter: drop-shadow(0 28px 42px rgba(28,20,14,0.38)); }}
    .ev-label {{ margin-top: -12px; padding: 14px 32px; background: {_PALETTE['sticker']}; border: 2px solid rgba(43,34,24,0.22); box-shadow: 0 14px 28px rgba(32,24,16,0.24); font-family: {_FONT_STACK}; font-size: 36px; font-weight: 800; }}
    .tape-strip {{ position: absolute; width: 124px; height: 32px; background: {_PALETTE['tape']}; border-left: 1px dashed rgba(43,43,43,0.18); border-right: 1px dashed rgba(43,43,43,0.18); box-shadow: 0 3px 8px rgba(32,24,16,0.16); }}
  </style>
</head>
<body>
  <div id="root" class="composition" data-composition-id="root" data-start="0" data-duration="{duration_sec:.3f}" data-width="1920" data-height="1080" data-fps="24">
    <audio id="vox-audio" src="mixed_audio.wav" data-start="0" data-duration="{duration_sec:.3f}" data-track-index="0" data-volume="1"></audio>
    <div id="desk-layer" style="position:absolute;inset:0;overflow:hidden;">
      {html_bg}
      {''.join(scene_blocks)}
      <div class="ed-grain-stepped" id="ed-grain-stepped"></div>
      <div class="ed-vignette"></div>
    </div>
  </div>
  <script>
    (function() {{
      const SPEC = {specs_json};
      const tl = gsap.timeline({{ paused: true }});
      gsap.set("#ed-underlay", {{ x: 0, y: 0, scale: 1.04 }});
      tl.to("#ed-underlay", {{ x: -40, y: -18, duration: SPEC.duration, ease: "none" }}, 0);
      for (const sc of SPEC.scenes) {{
        const el = document.getElementById(sc.id);
        if (!el) continue;
        const dur = Math.max(0.5, sc.end - sc.start);
        gsap.set(el, {{ autoAlpha: 0, scale: 0.98 }});
        tl.to(el, {{ autoAlpha: 1, scale: 1.0, duration: 0.35, ease: "power2.out" }}, sc.start);
        tl.to(el, {{ scale: 1.04, duration: dur, ease: "none" }}, sc.start);
        tl.to(el, {{ autoAlpha: 0, duration: 0.30, ease: "power2.in" }}, Math.max(sc.start + 0.35, sc.end - 0.30));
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
    bgm_wav = pdir / "04_audio" / "bgm.mp3"
    mixed_wav = hf_dir / "mixed_audio.wav"
    mix_info: dict[str, Any] = {"synthesized": [], "sfx_count": 0, "has_bgm": False}
    if narr_wav.exists():
        mix_info = mix_audio_with_sfx(
            narration_wav=narr_wav,
            sfx_events=sfx_events,
            output_wav=mixed_wav,
            duration_sec=duration_sec,
            bgm_path=bgm_wav if bgm_wav.exists() else None,
        )

    return {
        "out_dir": str(hf_dir),
        "duration_sec": duration_sec,
        "scene_count": len(scenes),
        "sfx_count": len(sfx_events),
        "mix_info": mix_info,
    }


def render_vox_prototype(
    out_dir: Path,
    output_mp4: Path,
    quality: str = "standard",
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

    return {
        "output_mp4": str(output_mp4),
        "render_time_sec": round(time.perf_counter() - t0, 2),
        "quality": quality,
        "workers": workers,
    }
