"""Vox Motion Director: VoxConfig, inventory scanner, choreography linter, and LLM director."""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, model_validator

from .config import (
    BRAND_DIR,
    MODEL_VISUAL_CHAIN,
    SHARED_HERO_DIR,
    SHARED_PROPS_CUT_DIR,
    SHARED_PROPS_RAW_DIR,
    SHARED_SCENES_DIR,
    project_dir,
)
from .gemini_client import generate_structured_with_fallback
from .progress import NOOP_CTX, RunContext
from .veo_prompts import build_veo_hero_prompt

TemplateName = Literal[
    "editorial_notebook",
    "split_verdict",
    "rapid_evidence_stack",
    "desk_pan_board",
    "parallax_portrait",
    "stat_reveal",
    "archival_quote",
    "hero_video_insert",
]

ColorWorldName = Literal[
    "warm_map",
    "noir_charcoal",
    "editorial_crimson",
    "full_bleed_plate",
]

BackingMatteName = Literal["grid", "black", "ochre", "manila", "none"]
TransitionName = Literal["torn_wipe", "desk_pan", "punch_cut"]

_WORLD_CYCLE: tuple[ColorWorldName, ...] = (
    "warm_map",
    "noir_charcoal",
    "editorial_crimson",
    "full_bleed_plate",
)

_FILLER_SUBTEXT_PATTERNS = (
    "concrete, lived, irreversible",
    "quietly foreclosed",
    "placeholder",
    "lorem ipsum",
    "insert text",
)

_STUB_PROMPT_MARKERS = (
    "vintage editorial object for",
    "19th-century archival engraving for",
    "subject: bg_",
    "subject: prop_",
)

_PROP_SUFFIX_STD = (
    "isolated centered on pure solid #FFFFFF white background, flat even studio lighting, "
    "zero cast shadow, no text, no watermark."
)
_PROP_SUFFIX_SIGNAGE = (
    "isolated centered on pure solid #FFFFFF white background, flat even studio lighting, "
    "zero cast shadow, no extra text, no watermark."
)
_SCENE_SUFFIX = (
    "wide 16:9 editorial composition, pure illustration only, strictly no text, "
    "no titles, no labels, no callout boxes, no borders."
)

_LEADING_PREFIX_RE = re.compile(r"^\s*(?:subject|prompt|image|visual)\s*:\s*", re.IGNORECASE)
_SIGNAGE_RE = re.compile(r"(?:reads\s+['\"]|\bstreet\s+sign\b|\btypography\b|\blettering\b)", re.IGNORECASE)
_MEDICAL_DIAGRAM_RE = re.compile(r"\b(?:brain|anatom\w*|medical|diagram|skull|nerv\w*|organ|blueprint)\b", re.IGNORECASE)

_PROP_CONFLICT_PHRASES = (
    r"\bresting\s+against\s+a\s+dark\s+wooden\s+tabletop\b",
    r"\bagainst\s+a\s+dark\s+wooden\s+tabletop\b",
    r"\bon\s+a\s+dark\s+wooden\s+tabletop\b",
    r"\bon\s+a\s+textured\s+surface\b",
    r"\bon\s+a\s+wooden\s+desk\b",
    r"\bisolated\s+against\s+neutral\s+plain\s+backdrop\b",
    r"\bisolated\s+on\s+a\s+neutral\s+backdrop\b",
    r"\bisolated\s+on\s+a\s+white\s+background\b",
    r"\bisolated\s+on\s+white\s+background\b",
    r"\bisolated\s+on\s+a\s+transparent\s+background\b",
    r"\bon\s+a\s+transparent\s+background\b",
    r"\btransparent\s+background\b",
    r"\bagainst\s+neutral\s+plain\s+backdrop\b",
    r"\bon\s+neutral\s+studio\s+void\b",
    r"\bneutral\s+studio\s+void\b",
    r"\bcheckerboard\b",
    r"\bstudio\s+lighting\s+on\s+neutral\s+studio\s+void\b",
    r"\bcinematic\s+lighting\b",
    r"\bdramatic\s+lighting\b",
    r"\bmoody\s+lighting\b",
    r"\bcasting\s+a\s+sharp\s+editorial\s+shadow\b",
    r"\bsharp\s+editorial\s+shadows?\b",
    r"\bdetailed\s+shadows?\b",
    r"\bdramatic\s+shadows?\b",
    r"(?<!zero\s)(?<!no\s)\bcast\s+shadows?\b",
    r"\bappearing\s+as\s+a\s+weathered\s+metal\s+cutout\b",
    r"\bappearing\s+as\s+a\s+[^,.]*?\bcutout\b",
    r"\bpaper\s+cutout\s+style\b",
    r"\bcutout\s+paper\s+style\b",
    r"\bcutout\s+paper\s+design\b",
    r"\bpaper\s+cutout\b",
    r"\bclean\s+white\s+borders?\b",
    r"\bwith\s+white\s+borders?\b",
    r"\bcutout\s+asset\b",
    r"\bcutout\s+illustration\b",
    r"\bcutout\b",
)


def _clean_punctuation(text: str) -> str:
    s = re.sub(r"\s*,\s*,+", ",", text)
    s = re.sub(r",\s*—", " —", s)
    s = re.sub(r"—\s*,", "— ", s)
    s = re.sub(r"\.\.+", ".", s)
    s = re.sub(r"\s+([,.;:])", r"\1", s)
    s = re.sub(r"\s{2,}", " ", s).strip(" ,;-")
    return s


def _strip_prefix_and_cap(text: str) -> str:
    s = _LEADING_PREFIX_RE.sub("", (text or "").strip()).strip()
    if s and s[0].islower():
        s = s[0].upper() + s[1:]
    return s


def sanitize_prop_prompt(prompt: str) -> str:
    """Strip leading prefixes, lighting/backdrop/cutout clashes, and append #FFFFFF suffix once."""
    cleaned = _strip_prefix_and_cap(prompt)
    is_signage = bool(_SIGNAGE_RE.search(cleaned))
    for pat in _PROP_CONFLICT_PHRASES:
        cleaned = re.sub(pat, "", cleaned, flags=re.IGNORECASE)
    cleaned = _clean_punctuation(cleaned)
    if cleaned and cleaned[0].islower():
        cleaned = cleaned[0].upper() + cleaned[1:]

    low = cleaned.lower()
    suffix = _PROP_SUFFIX_SIGNAGE if is_signage else _PROP_SUFFIX_STD
    if "#ffffff" not in low and "pure solid" not in low:
        cleaned = f"{cleaned.rstrip('.')} — {suffix}" if cleaned else suffix
    return _clean_punctuation(cleaned)


def sanitize_scene_prompt(prompt: str) -> str:
    """Strip leading prefixes, fix annotation/label clashes, and append 16:9 no-text suffix once."""
    cleaned = _strip_prefix_and_cap(prompt)
    if _MEDICAL_DIAGRAM_RE.search(cleaned):
        cleaned = re.sub(
            r"\bwith\s+(?:technical|anatomical)\s+annotations\b",
            "with pure anatomical linework",
            cleaned,
            flags=re.IGNORECASE,
        )
        cleaned = re.sub(
            r"\bwith\s+(?:text\s+)?labels\b",
            "with pure anatomical linework",
            cleaned,
            flags=re.IGNORECASE,
        )
    else:
        cleaned = re.sub(
            r"\bwith\s+(?:technical\s+annotations|anatomical\s+annotations|text\s+labels|labels)\b",
            "",
            cleaned,
            flags=re.IGNORECASE,
        )
    cleaned = _clean_punctuation(cleaned)
    if cleaned and cleaned[0].islower():
        cleaned = cleaned[0].upper() + cleaned[1:]

    low = cleaned.lower()
    if "wide 16:9 editorial composition" not in low and "no callout boxes" not in low:
        cleaned = f"{cleaned.rstrip('.')} — {_SCENE_SUFFIX}" if cleaned else _SCENE_SUFFIX
    return _clean_punctuation(cleaned)


class AudioConfig(BaseModel):
    bgm_base_db: float = -15.0
    sidechain_threshold: float = 0.04
    sidechain_ratio: float = 3.5
    sidechain_attack_ms: int = 25
    sidechain_release_ms: int = 350
    sfx_boost: float = 1.75
    limiter_limit: float = 0.95


class MotionConfig(BaseModel):
    shake_px: float = 1.8
    shake_duration_sec: float = 0.10
    shake_climax_only: bool = True
    boil_px: float = 0.4
    boil_deg: float = 0.15
    boil_fps: int = 4
    drift_scale_max: float = 1.045
    wipe_duration_sec: float = 0.35


class VisualsConfig(BaseModel):
    crimson_overscan: float = 1.10
    warm_map_blur_px: float = 0.8
    warm_map_brightness: float = 0.82
    noir_blur_px: float = 1.0
    noir_brightness: float = 0.62
    prop_viewport_height_pct: int = 54


class StrictGatesConfig(BaseModel):
    max_label_words: int = 6
    max_static_hold_sec: float = 5.0
    forbid_consecutive_color_world: bool = True
    forbid_filler_subtext: bool = True
    require_zero_missing_assets: bool = True
    require_lint_clean: bool = True
    min_unique_props_per_minute: float = 1.8
    max_prop_reuse_count: int = 2
    min_scene_plates_per_10min: int = 4


class VoxConfig(BaseModel):
    audio: AudioConfig = Field(default_factory=AudioConfig)
    motion: MotionConfig = Field(default_factory=MotionConfig)
    visuals: VisualsConfig = Field(default_factory=VisualsConfig)
    strict_gates: StrictGatesConfig = Field(default_factory=StrictGatesConfig)


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(merged.get(k), dict):
            merged[k] = _deep_merge(merged[k], v)
        else:
            merged[k] = v
    return merged


def load_vox_config(slug: str | None = None) -> VoxConfig:
    """Load brand/vox_config.yaml and deep-merge optional projects/<slug>/vox_override.yaml."""
    base_path = BRAND_DIR / "vox_config.yaml"
    data: dict[str, Any] = {}
    if base_path.exists():
        data = yaml.safe_load(base_path.read_text(encoding="utf-8")) or {}
    if slug:
        ov_path = project_dir(slug) / "vox_override.yaml"
        if ov_path.exists():
            ov_data = yaml.safe_load(ov_path.read_text(encoding="utf-8")) or {}
            data = _deep_merge(data, ov_data)
    return VoxConfig.model_validate(data)


class SfxCueModel(BaseModel):
    time_sec: float = Field(..., ge=0.0)
    sfx_type: Literal[
        "paper_tear",
        "paper_slide",
        "card_slap",
        "stamp_thud",
        "marker_swoosh",
        "camera_whoosh_soft",
    ]
    gain: float = Field(default=0.38, ge=0.05, le=1.0)


class WordTriggerModel(BaseModel):
    word: str
    time_sec: float = Field(..., ge=0.0)
    action: str
    label: str = ""
    target: str = ""


class ChoreographyScene(BaseModel):
    scene_id: str
    template: TemplateName
    start_sec: float = Field(..., ge=0.0)
    end_sec: float = Field(..., gt=0.0)
    color_world: ColorWorldName = "warm_map"
    backing_matte: BackingMatteName = "grid"
    transition_in: TransitionName = "torn_wipe"
    bg_headline: str = ""
    bg_headlines: list[str] = Field(default_factory=list)
    red_string_links: bool = False
    title: str = ""
    subtitle: str = ""
    narration_excerpt: str = ""
    props: list[str] = Field(default_factory=list)
    prop_labels: list[str] = Field(default_factory=list)
    background_asset: str = ""
    video_asset: str = ""
    pro_entries: list[str] = Field(default_factory=list)
    con_entries: list[str] = Field(default_factory=list)
    circle_target: str = ""
    card_a_kicker: str = ""
    card_a_title: str = ""
    card_a_note: str = ""
    card_b_kicker: str = ""
    card_b_title: str = ""
    card_b_note: str = ""
    banner_prefix: str = ""
    banner_highlight: str = ""
    stat_value: str = ""
    bars: list[dict[str, Any]] = Field(default_factory=list)
    word_triggers: list[WordTriggerModel] = Field(default_factory=list)
    sfx_cues: list[SfxCueModel] = Field(default_factory=list)


class PropPromptSpec(BaseModel):
    filename: str
    subject_prompt: str


class ScenePlateSpec(BaseModel):
    filename: str
    plate_prompt: str


class VeoClipSpec(BaseModel):
    filename: str
    subject: str
    camera_move: str = "dolly_in"


class PromptEnrichmentResult(BaseModel):
    prop_prompts: list[PropPromptSpec] = Field(default_factory=list)
    scene_plates: list[ScenePlateSpec] = Field(default_factory=list)
    veo_clips: list[VeoClipSpec] = Field(default_factory=list)


class ChoreographyPlan(BaseModel):
    working_title: str
    total_duration_sec: float = Field(..., gt=0.0)
    scenes: list[ChoreographyScene] = Field(..., min_length=1)
    prop_prompts: list[PropPromptSpec] = Field(default_factory=list)
    scene_plates: list[ScenePlateSpec] = Field(default_factory=list)
    veo_clips: list[VeoClipSpec] = Field(default_factory=list)

    @model_validator(mode="after")
    def _enforce_alternating_color_worlds(self) -> "ChoreographyPlan":
        """Ensure consecutive scenes never get stuck on the same Color World."""
        prev_world: ColorWorldName | None = None
        for idx, sc in enumerate(self.scenes):
            if sc.template == "parallax_portrait":
                sc.color_world = "full_bleed_plate"
            elif prev_world is not None and sc.color_world == prev_world and sc.transition_in != "desk_pan":
                candidates = [w for w in _WORLD_CYCLE if w != prev_world and w != "full_bleed_plate"]
                sc.color_world = candidates[idx % len(candidates)]
            prev_world = sc.color_world
        return self


def scan_available_assets(pdir: Path) -> dict[str, Any]:
    """Scan global shared brand/assets/{props_raw,props_cut,scenes,hero} + kit/textures/sfx/audio (with project fallback)."""
    def _names(dirs: list[Path], exts: set[str] | None = None) -> list[str]:
        found: set[str] = set()
        for d in dirs:
            if d.exists():
                for p in d.iterdir():
                    if p.is_file() and (exts is None or p.suffix.lower() in exts):
                        found.add(p.name)
        return sorted(found)

    vis = pdir / "05_visuals"
    props_raw = _names([SHARED_PROPS_RAW_DIR, vis / "props_raw"], {".jpg", ".jpeg", ".png", ".webp"})
    props_cut = _names([SHARED_PROPS_CUT_DIR, vis / "props_cut"], {".png"})
    props_lib = _names([BRAND_DIR / "assets" / "props_library"], {".png"})
    scenes = _names([SHARED_SCENES_DIR, vis / "scenes"], {".jpg", ".jpeg", ".png", ".webp"})
    hero = _names([SHARED_HERO_DIR, vis / "hero"], {".mp4", ".mov"})
    kit = _names([BRAND_DIR / "assets" / "kit"], {".png"})
    textures = _names([BRAND_DIR / "assets" / "textures"], {".jpg", ".jpeg", ".png"})
    sfx = _names([BRAND_DIR / "sfx"], {".wav"})
    audio = _names([BRAND_DIR / "audio"], {".mp3", ".wav"})

    uncut_raw: list[str] = []
    for raw_name in props_raw:
        raw_p = SHARED_PROPS_RAW_DIR / raw_name
        if not raw_p.exists():
            raw_p = vis / "props_raw" / raw_name
        cut_shared = SHARED_PROPS_CUT_DIR / f"{Path(raw_name).stem}.png"
        cut_proj = vis / "props_cut" / f"{Path(raw_name).stem}.png"
        cut_p = cut_shared if cut_shared.exists() else cut_proj
        if not cut_p.exists() or cut_p.stat().st_mtime < raw_p.stat().st_mtime:
            uncut_raw.append(raw_name)

    return {
        "kit": kit,
        "textures": textures,
        "props_library": props_lib,
        "props_raw": props_raw,
        "props_cut": props_cut,
        "uncut_raw": uncut_raw,
        "scenes": scenes,
        "hero": hero,
        "sfx": sfx,
        "audio": audio,
    }


def _normalize_plan_filenames(plan: ChoreographyPlan, inventory: dict[str, Any]) -> ChoreographyPlan:
    """Normalize extensions and stem-match existing scenes/props on disk."""
    scene_by_stem = {Path(s).stem.lower(): s for s in inventory.get("scenes") or []}
    prop_by_stem = {
        Path(p).stem.lower(): p
        for p in (list(inventory.get("props_cut") or []) + list(inventory.get("props_library") or []))
    }

    for sc in plan.scenes:
        norm_props: list[str] = []
        for p in sc.props:
            if p.startswith("kit/"):
                norm_props.append(p)
            else:
                stem = Path(p).stem.lower()
                norm_props.append(prop_by_stem.get(stem, f"{Path(p).stem}.png"))
        sc.props = norm_props

        if sc.background_asset:
            bg_stem = Path(sc.background_asset).stem.lower()
            sc.background_asset = scene_by_stem.get(bg_stem, f"{Path(sc.background_asset).stem}.jpg")

        if sc.template == "hero_video_insert":
            vname = Path(sc.video_asset or "").name
            if not vname and sc.props:
                sc.template = "rapid_evidence_stack"
                sc.video_asset = ""
            elif vname and (not vname.lower().endswith(".mp4") or vname.lower().startswith(("bg_", "prop_"))):
                clean_stem = Path(vname).stem
                if clean_stem.lower().startswith(("bg_", "prop_")):
                    clean_stem = clean_stem.split("_", 1)[1]
                sc.video_asset = f"hero_{clean_stem}.mp4"
            else:
                sc.video_asset = vname

    for pp in plan.prop_prompts:
        pp.filename = f"{Path(pp.filename).stem}.png"
    for sp in plan.scene_plates:
        sp.filename = scene_by_stem.get(Path(sp.filename).stem.lower(), f"{Path(sp.filename).stem}.jpg")
    for vc in plan.veo_clips:
        vc.filename = f"{Path(vc.filename).stem}.mp4"

    # Ensure parallax_portrait / full_bleed_plate scenes always carry a valid background_asset
    avail_scenes = list(inventory.get("scenes") or [])
    if avail_scenes:
        s_idx = 0
        for sc in plan.scenes:
            if (sc.template == "parallax_portrait" or sc.color_world == "full_bleed_plate") and not sc.background_asset:
                sc.background_asset = avail_scenes[s_idx % len(avail_scenes)]
                s_idx += 1
    return plan


def snap_choreography_timeline(plan: ChoreographyPlan, audio_duration: float) -> ChoreographyPlan:
    """Deterministically snap scene start/end timestamps to cover 0.0s -> audio_duration with zero gaps/overlaps."""
    if not plan.scenes:
        return plan
    scenes = sorted(plan.scenes, key=lambda s: float(s.start_sec))
    scenes[0].start_sec = 0.0
    for i in range(len(scenes) - 1):
        cur = scenes[i]
        nxt = scenes[i + 1]
        if cur.end_sec <= cur.start_sec:
            cur.end_sec = round(cur.start_sec + 1.0, 3)
        nxt.start_sec = round(cur.end_sec, 3)
    scenes[-1].end_sec = round(max(scenes[-1].start_sec + 0.5, float(audio_duration)), 3)
    plan.scenes = scenes
    plan.total_duration_sec = scenes[-1].end_sec
    return plan


def _is_stub_or_short_prompt(text: str) -> bool:
    low = (text or "").strip().lower()
    if not low or len(low.split()) < 18:
        return True
    return any(marker in low for marker in _STUB_PROMPT_MARKERS)


def lint_choreography(
    plan: ChoreographyPlan,
    config: VoxConfig,
    inventory: dict[str, Any] | None = None,
) -> list[str]:
    """Validate ChoreographyPlan against strict_gates; return list of human-readable violations."""
    errors: list[str] = []
    gates = config.strict_gates
    prev_world: str | None = None
    inv = inventory or {}
    known_kit = set(inv.get("kit") or [])
    avail_props_stems = {
        Path(p).stem.lower()
        for p in (
            list(inv.get("props_cut") or [])
            + list(inv.get("props_raw") or [])
            + list(inv.get("props_library") or [])
            + list(inv.get("kit") or [])
        )
    }
    avail_scene_stems = {Path(s).stem.lower() for s in (inv.get("scenes") or [])}
    avail_hero_names = set(inv.get("hero") or [])

    prop_prompt_map = {Path(p.filename).stem.lower(): p.subject_prompt for p in plan.prop_prompts}
    plate_prompt_map = {Path(s.filename).stem.lower(): s.plate_prompt for s in plan.scene_plates}
    veo_map = {Path(v.filename).name.lower(): v for v in plan.veo_clips}

    prop_counts: Counter[str] = Counter()
    unique_scenes: set[str] = set()

    for idx, sc in enumerate(plan.scenes):
        dur = float(sc.end_sec) - float(sc.start_sec)
        if dur <= 0:
            errors.append(f"{sc.scene_id}: non-positive duration ({dur:.2f}s)")
        if idx > 0 and abs(float(sc.start_sec) - float(plan.scenes[idx - 1].end_sec)) > 0.05:
            errors.append(f"{sc.scene_id}: gap/overlap with previous scene")

        if gates.forbid_consecutive_color_world and prev_world == sc.color_world and sc.transition_in != "desk_pan":
            errors.append(f"{sc.scene_id}: consecutive color_world '{sc.color_world}' without desk_pan")
        prev_world = sc.color_world

        for lbl in sc.prop_labels:
            if len(lbl.split()) > gates.max_label_words:
                errors.append(f"{sc.scene_id}: prop_label '{lbl}' exceeds {gates.max_label_words} words")

        if gates.forbid_filler_subtext:
            blob = " ".join([sc.card_a_note, sc.card_b_note, sc.subtitle, sc.title]).lower()
            for pat in _FILLER_SUBTEXT_PATTERNS:
                if pat in blob:
                    errors.append(f"{sc.scene_id}: contains banned filler subtext '{pat}'")

        if dur > gates.max_static_hold_sec and not sc.word_triggers and len(sc.props) <= 1:
            errors.append(f"{sc.scene_id}: static hold {dur:.2f}s > {gates.max_static_hold_sec}s with no word_triggers")

        for p in sc.props:
            if known_kit and p.startswith("kit/") and Path(p).name not in known_kit:
                errors.append(f"{sc.scene_id}: unknown kit asset '{p}'")
            if not p.startswith("kit/"):
                pstem = Path(p).stem.lower()
                prop_counts[pstem] += 1
                if pstem not in avail_props_stems:
                    prompt_txt = prop_prompt_map.get(pstem, "")
                    if not prompt_txt or _is_stub_or_short_prompt(prompt_txt):
                        errors.append(f"{sc.scene_id}: missing or stub/short prop_prompts entry for '{p}'")

        if sc.background_asset:
            bstem = Path(sc.background_asset).stem.lower()
            unique_scenes.add(bstem)
            if bstem not in avail_scene_stems:
                plate_txt = plate_prompt_map.get(bstem, "")
                if not plate_txt or _is_stub_or_short_prompt(plate_txt):
                    errors.append(f"{sc.scene_id}: missing or stub/short scene_plates entry for '{sc.background_asset}'")

        if (sc.template == "hero_video_insert" and not sc.props) or sc.video_asset:
            vname = Path(sc.video_asset or "").name
            if not vname.lower().endswith(".mp4") or vname.lower().startswith(("bg_", "prop_")):
                errors.append(f"{sc.scene_id}: hero video_asset '{sc.video_asset}' must be an .mp4 (not bg_*/prop_* image)")
            elif vname not in avail_hero_names:
                spec = veo_map.get(vname.lower())
                if not spec or "bg_" in spec.subject.lower() or len(spec.subject.split()) < 4:
                    errors.append(f"{sc.scene_id}: missing or stub veo_clips entry for '{vname}'")

    for pstem, cnt in prop_counts.items():
        if cnt > gates.max_prop_reuse_count:
            errors.append(f"prop '{pstem}' reused {cnt} times (max_prop_reuse_count={gates.max_prop_reuse_count})")

    if plan.total_duration_sec >= 120.0:
        min_props = max(4, int(round((plan.total_duration_sec / 60.0) * gates.min_unique_props_per_minute)))
        if len(prop_counts) < min_props:
            errors.append(
                f"insufficient visual variety: {len(prop_counts)} unique props for {plan.total_duration_sec:.0f}s "
                f"(minimum {min_props})"
            )
    total_plates = unique_scenes | {Path(s.filename).stem.lower() for s in plan.scene_plates}
    if plan.total_duration_sec >= 480.0 and len(total_plates) < gates.min_scene_plates_per_10min:
        errors.append(
            f"insufficient archival plates: {len(total_plates)} unique scenes "
            f"(minimum {gates.min_scene_plates_per_10min})"
        )

    return errors


def evaluate_plan_assets(
    plan: ChoreographyPlan,
    pdir: Path,
    inventory: dict[str, Any],
) -> dict[str, Any]:
    """Single source of truth for stem-aware bucket matching & missing-only asset prompts."""
    avail_props_by_stem = {
        Path(p).stem.lower(): p
        for p in (list(inventory["props_cut"]) + list(inventory["props_library"]) + list(inventory["kit"]))
    }
    raw_by_stem = {Path(r).stem.lower(): r for r in inventory["props_raw"]}
    avail_scenes_by_stem = {Path(s).stem.lower(): s for s in inventory["scenes"]}
    avail_hero = set(inventory["hero"])
    avail_sfx = set(inventory["sfx"])
    avail_audio = list(inventory["audio"])

    prop_prompts = {Path(p.filename).stem.lower(): p.subject_prompt for p in plan.prop_prompts}
    plate_prompts = {Path(s.filename).stem.lower(): s.plate_prompt for s in plan.scene_plates}
    veo_specs = {Path(v.filename).name.lower(): v for v in plan.veo_clips}

    req_props: dict[str, str] = {}
    req_scenes: dict[str, str] = {}
    req_hero: dict[str, str] = {}
    req_sfx: list[str] = []

    for sc in plan.scenes:
        for p in sc.props:
            if not p.startswith("kit/"):
                req_props.setdefault(Path(p).stem.lower(), f"{Path(p).stem}.png")
        if sc.background_asset:
            req_scenes.setdefault(Path(sc.background_asset).stem.lower(), f"{Path(sc.background_asset).stem}.jpg")
        if sc.video_asset:
            vname = Path(sc.video_asset).name
            req_hero.setdefault(vname.lower(), vname)
        for c in sc.sfx_cues:
            w = f"{c.sfx_type}.wav"
            if w not in req_sfx:
                req_sfx.append(w)

    available: list[dict[str, Any]] = []
    missing: list[dict[str, Any]] = []

    for pstem, pname in req_props.items():
        if pstem in avail_props_by_stem:
            available.append({"filename": avail_props_by_stem[pstem], "bucket": "props_cut", "category": "prop"})
        elif pstem not in raw_by_stem:
            raw_txt = prop_prompts.get(pstem, "")
            prompt_txt = sanitize_prop_prompt(raw_txt) if raw_txt else ""
            missing.append({
                "filename": pname,
                "bucket": "props_raw",
                "dest_dir": "brand/assets/props_raw/",
                "needs_cutout": True,
                "prompt": prompt_txt,
            })

    for bstem, bname in req_scenes.items():
        if bstem in avail_scenes_by_stem:
            available.append({"filename": avail_scenes_by_stem[bstem], "bucket": "scenes", "category": "scene"})
        else:
            raw_txt = plate_prompts.get(bstem, "")
            prompt_txt = sanitize_scene_prompt(raw_txt) if raw_txt else ""
            missing.append({
                "filename": bname,
                "bucket": "scenes",
                "dest_dir": "brand/assets/scenes/",
                "needs_cutout": False,
                "prompt": prompt_txt,
            })

    for hlow, hname in req_hero.items():
        if hname in avail_hero:
            available.append({"filename": hname, "bucket": "hero", "category": "hero"})
        else:
            spec = veo_specs.get(hlow)
            prompt = build_veo_hero_prompt(spec.subject, spec.camera_move) if spec else ""
            missing.append({
                "filename": hname,
                "bucket": "hero",
                "dest_dir": "brand/assets/hero/",
                "needs_cutout": False,
                "prompt": prompt,
            })

    for x in req_sfx:
        if x in avail_sfx:
            available.append({"filename": x, "bucket": "brand_sfx", "category": "sfx"})
        else:
            missing.append({
                "filename": x,
                "bucket": "brand_sfx",
                "dest_dir": "brand/sfx/",
                "needs_cutout": False,
                "prompt": f"Clean dry foley WAV for {Path(x).stem}.",
            })

    if avail_audio:
        available.append({"filename": avail_audio[0], "bucket": "brand_audio", "category": "audio"})
    else:
        missing.append({
            "filename": "bgm_default.mp3",
            "bucket": "brand_audio",
            "dest_dir": "brand/audio/",
            "needs_cutout": False,
            "prompt": "Subtle instrumental editorial underscore.",
        })

    return {
        "available": available,
        "missing": missing,
        "uncut_raw_files": list(inventory["uncut_raw"]),
    }


def render_prop_sheet_md(plan: ChoreographyPlan) -> str:
    """Format clean, un-shackled prop/scene/Veo prompts into 05_visuals/prop_sheet.md."""
    lines: list[str] = [
        f"# Prop & Asset Sheet — {plan.working_title}",
        "",
        "## 1. Isolated Props (`05_visuals/props_raw/`)",
        "> Rules: Pure solid `#FFFFFF` background, flat even studio lighting, zero cast shadow, vintage photo / archival engraving / real-object aesthetic. Run `prep-cutouts` after generating.",
        "",
    ]
    for p in plan.prop_prompts:
        lines.append(f"- **`{p.filename}`**: {sanitize_prop_prompt(p.subject_prompt)}")

    lines.extend([
        "",
        "## 2. Wide Archival Scene Plates (`brand/assets/scenes/`)",
        "> Rules: Full-bleed 16:9 text-free archival engraving or historical photograph.",
        "",
    ])
    for s in plan.scene_plates:
        lines.append(f"- **`{s.filename}`**: {sanitize_scene_prompt(s.plate_prompt)}")

    if plan.veo_clips:
        lines.extend(["", "## 3. Optional Veo Hero Clips (`brand/assets/hero/`)", ""])
        for v in plan.veo_clips:
            lines.append(f"- **`{v.filename}`**: {build_veo_hero_prompt(v.subject, v.camera_move)}")

    return "\n".join(lines) + "\n"


def render_asset_checklist_md(
    plan: ChoreographyPlan,
    pdir: Path,
    inventory: dict[str, Any],
) -> tuple[str, dict[str, list[str]]]:
    """Build missing-only 05_visuals/asset_checklist.md using evaluate_plan_assets."""
    eval_res = evaluate_plan_assets(plan, pdir, inventory)
    avail = eval_res["available"]
    missing = eval_res["missing"]

    avail_by_cat: dict[str, list[str]] = {}
    for item in avail:
        avail_by_cat.setdefault(item["category"], []).append(item["filename"])

    miss_by_bucket: dict[str, list[dict[str, Any]]] = {}
    for item in missing:
        miss_by_bucket.setdefault(item["bucket"], []).append(item)

    lines: list[str] = [
        f"# Asset Checklist — {plan.working_title}",
        "",
        "## Section 1 — ALREADY AVAILABLE (`[OK]` — Skip / Do Not Regenerate)",
        f"- **Kit & Textures**: {len(inventory['kit'])} kit PNGs, {len(inventory['textures'])} textures",
        f"- **Props Ready**: {', '.join(sorted(avail_by_cat.get('prop', []))) or 'None'}",
        f"- **Scenes Ready**: {', '.join(sorted(avail_by_cat.get('scene', []))) or 'None'}",
        f"- **BGM Ready**: {', '.join(sorted(avail_by_cat.get('audio', []))) or 'None'}",
        f"- **SFX Ready**: {', '.join(sorted(avail_by_cat.get('sfx', []))) or 'None'}",
        "",
        "## Section 2 — TO GENERATE / PREPARE (Missing Only)",
    ]

    sections = [
        ("props_raw", "### `brand/assets/props_raw/` (Run `prep-cutouts` after generating)"),
        ("scenes", "### `brand/assets/scenes/` (Keep uncut 16:9)"),
        ("hero", "### `brand/assets/hero/` (Optional Veo `.mp4` clips)"),
        ("brand_sfx", "### `brand/sfx/` (44.1/48 kHz `.wav`)"),
        ("brand_audio", "### `brand/audio/` (Looping BGM)"),
    ]
    for bucket, heading in sections:
        lines.extend(["", heading])
        items = miss_by_bucket.get(bucket) or []
        if items:
            for it in items:
                lines.append(f"- **`{it['filename']}`**: {it['prompt']}")
        else:
            lines.append("- All ready — nothing to generate")

    missing_summary = {
        "props": [i["filename"] for i in miss_by_bucket.get("props_raw", [])],
        "scenes": [i["filename"] for i in miss_by_bucket.get("scenes", [])],
        "hero": [i["filename"] for i in miss_by_bucket.get("hero", [])],
        "sfx": [i["filename"] for i in miss_by_bucket.get("brand_sfx", [])],
        "audio": [i["filename"] for i in miss_by_bucket.get("brand_audio", [])],
    }
    return "\n".join(lines) + "\n", missing_summary


def _enrich_missing_prompts(
    plan: ChoreographyPlan,
    inventory: dict[str, Any],
    model_chain: list[str] | None,
    ctx: RunContext,
) -> ChoreographyPlan:
    """If any referenced asset lacks a rich >=18-word prompt, run one small Gemini enrichment call."""
    eval_res = evaluate_plan_assets(plan, Path("."), inventory)
    need_props: list[str] = []
    need_scenes: list[str] = []
    need_hero: list[str] = []

    prop_map = {Path(p.filename).stem.lower(): p for p in plan.prop_prompts}
    plate_map = {Path(s.filename).stem.lower(): s for s in plan.scene_plates}
    veo_map = {Path(v.filename).name.lower(): v for v in plan.veo_clips}

    for it in eval_res["missing"]:
        fname = it["filename"]
        stem = Path(fname).stem.lower()
        if it["bucket"] == "props_raw":
            spec = prop_map.get(stem)
            if not spec or _is_stub_or_short_prompt(spec.subject_prompt):
                need_props.append(fname)
        elif it["bucket"] == "scenes":
            spec_s = plate_map.get(stem)
            if not spec_s or _is_stub_or_short_prompt(spec_s.plate_prompt):
                need_scenes.append(fname)
        elif it["bucket"] == "hero":
            spec_v = veo_map.get(fname.lower())
            if not spec_v or "bg_" in spec_v.subject.lower() or len(spec_v.subject.split()) < 4:
                need_hero.append(fname)

    if not (need_props or need_scenes or need_hero):
        return plan

    context_lines: list[str] = []
    for sc in plan.scenes:
        for fname in need_props + need_scenes + need_hero:
            if fname in sc.props or fname == sc.background_asset or fname == Path(sc.video_asset or "").name:
                context_lines.append(f"- {fname} (scene '{sc.title}': {sc.narration_excerpt[:140]})")

    enrich_prompt = (
        "Generate broadcast-grade Google Flow / Veo prompts (>= 22 words each) for these missing assets.\n"
        "Props: concrete physical object, era, material patina, studio angle, ending with "
        f"'{_PROP_SUFFIX_STD}'\n"
        "Scene plates: wide 16:9 19th-century engraving or archival sepia photo, ending with "
        f"'{_SCENE_SUFFIX}'\n"
        "Veo clips: concrete atmospheric subject + camera_move.\n\n"
        f"Missing props: {need_props}\nMissing scenes: {need_scenes}\nMissing hero mp4s: {need_hero}\n"
        f"Scene context:\n" + "\n".join(context_lines[:40])
    )
    enriched, _ = generate_structured_with_fallback(
        models=model_chain or MODEL_VISUAL_CHAIN,
        system_instruction="You are a Paper Philosophy Vox visual prompt director. Output valid JSON matching the schema.",
        prompt=enrich_prompt,
        schema_cls=PromptEnrichmentResult,
        stage="choreography",
        ctx=ctx,
    )
    for p in enriched.prop_prompts:
        prop_map[Path(p.filename).stem.lower()] = p
    for s in enriched.scene_plates:
        plate_map[Path(s.filename).stem.lower()] = s
    for v in enriched.veo_clips:
        veo_map[Path(v.filename).name.lower()] = v

    plan.prop_prompts = list(prop_map.values())
    plan.scene_plates = list(plate_map.values())
    plan.veo_clips = list(veo_map.values())
    return plan


def _chunk_words(words: list[dict[str, Any]], chunk_sec: float = 160.0) -> list[tuple[float, float, list[dict[str, Any]]]]:
    """Split word timestamps into <=160s chunks on sentence boundaries for 10-min scripts."""
    if not words:
        return []
    total_end = float(words[-1]["end"])
    if total_end <= 180.0:
        return [(0.0, total_end, words)]

    chunks: list[tuple[float, float, list[dict[str, Any]]]] = []
    cur: list[dict[str, Any]] = []
    c_start = 0.0
    for w in words:
        cur.append(w)
        w_end = float(w["end"])
        is_sentence_end = str(w["word"]).endswith((".", "?", "!"))
        if (w_end - c_start) >= chunk_sec and is_sentence_end:
            chunks.append((c_start, w_end, cur))
            cur = []
            c_start = w_end
    if cur:
        chunks.append((c_start, float(cur[-1]["end"]), cur))
    return chunks


def generate_choreography(
    slug: str,
    model_chain: list[str] | None = None,
    ctx: RunContext | None = None,
) -> dict[str, Any]:
    """Generate choreography.json, prop_sheet.md, and missing-only asset_checklist.md."""
    run_ctx = ctx or NOOP_CTX
    pdir = project_dir(slug)
    cfg = load_vox_config(slug)
    inventory = scan_available_assets(pdir)

    verified = pdir / "03_factcheck" / "verified_script.json"
    raw_script = pdir / "02_script" / "script.json"
    script_path = verified if verified.exists() else raw_script
    if not script_path.exists():
        raise FileNotFoundError(f"Missing script.json for '{slug}'")

    ts_path = pdir / "word_timestamps.json"
    if not ts_path.exists():
        raise FileNotFoundError(f"Missing word_timestamps.json for '{slug}'. Run word-align first.")

    script_data = json.loads(script_path.read_text(encoding="utf-8"))
    ts_data = json.loads(ts_path.read_text(encoding="utf-8"))
    words = ts_data.get("words") or []
    duration = float(ts_data.get("duration") or (words[-1]["end"] if words else 0.0))

    chunks = _chunk_words(words, chunk_sec=160.0)
    all_scenes: list[ChoreographyScene] = []
    all_props: list[PropPromptSpec] = []
    all_plates: list[ScenePlateSpec] = []
    all_veo: list[VeoClipSpec] = []
    used_in_prev_chunks: list[str] = []

    inv_summary = (
        f"EXISTING ON-DISK PROPS: {', '.join(inventory['props_cut'] + inventory['props_library']) or 'none'}\n"
        f"EXISTING ON-DISK SCENES: {', '.join(inventory['scenes']) or 'none'}\n"
        f"AVAILABLE SFX: {', '.join(inventory['sfx'])}\n"
    )

    for c_idx, (c_start, c_end, c_words) in enumerate(chunks):
        sampled = [
            f"{w['word']}@{w['start']}"
            for i, w in enumerate(c_words)
            if i % 3 == 0 or str(w["word"]).endswith((".", "?", "!"))
        ]
        prev_block = (
            f"ALREADY USED IN PREVIOUS CHUNKS (DO NOT RECYCLE): {', '.join(used_in_prev_chunks)}\n"
            if used_in_prev_chunks
            else ""
        )
        prompt = (
            "You are a Vox Motion Director for Paper Philosophy.\n"
            f"Title: {script_data.get('working_title', slug)}\n"
            f"Segment {c_idx + 1}/{len(chunks)}: {c_start:.2f}s to {c_end:.2f}s\n\n"
            f"{inv_summary}{prev_block}\n"
            "STRICT VISUAL VARIETY & PROMPT RULES:\n"
            "- Reuse an existing prop ONLY when that exact object fits the current spoken metaphor — NEVER recycle unrelated props from earlier chapters.\n"
            "- Introduce 4-6 NEW story-specific cutout props (prop_<name>.png) and 1-2 wide archival plates (bg_<name>.jpg) in THIS segment (plus 0-1 optional hero_<name>.mp4).\n"
            "- Assign background_asset (e.g. bg_copenhagen.jpg) on every parallax_portrait and full_bleed_plate scene, and populate scene_plates so the full episode has >= 4-6 unique archival plates.\n"
            "- NEVER invent near-duplicate variants of the same object in one episode (pick ONE canonical prop per object type).\n"
            "- FORBIDDEN in prop_prompts: 'subject:' prefixes, 'cinematic lighting', tabletops, wooden desks, transparent/checkerboard backgrounds, cast/editorial shadows, or paper cutout / white border phrases (prep_cutouts adds the border automatically).\n"
            "- FORBIDDEN in scene_plates: 'subject:' prefixes or 'with technical annotations' / 'with labels' (plates must be purely text-free).\n"
            "- Every prop_*.png, bg_*.jpg, and hero_*.mp4 referenced in ANY scene MUST have a rich >= 22-word entry in prop_prompts, scene_plates, or veo_clips.\n"
            "- hero_video_insert video_asset MUST end in .mp4 (never a .png/.jpg or bg_*/prop_* image).\n"
            "- Write ONLY crisp 2-5 word intentional screen labels tied to spoken words (no filler subtext).\n"
            "- Alternate color_world (warm_map, noir_charcoal, editorial_crimson, full_bleed_plate).\n\n"
            f"Word Timestamps:\n{' '.join(sampled[:1400])}\n"
        )
        run_ctx.progress(15 + int(50 * (c_idx / max(1, len(chunks)))), f"Choreographing segment {c_idx + 1}/{len(chunks)}...")
        part, _ = generate_structured_with_fallback(
            models=model_chain or MODEL_VISUAL_CHAIN,
            system_instruction="You are a Paper Philosophy Vox Motion Director. Output valid JSON matching ChoreographyPlan.",
            prompt=prompt,
            schema_cls=ChoreographyPlan,
            stage="choreography",
            ctx=run_ctx,
        )
        all_scenes.extend(part.scenes)
        all_props.extend(part.prop_prompts)
        all_plates.extend(part.scene_plates)
        all_veo.extend(part.veo_clips)
        for sc in part.scenes:
            for p in sc.props:
                if p not in used_in_prev_chunks:
                    used_in_prev_chunks.append(p)

    plan = ChoreographyPlan(
        working_title=str(script_data.get("working_title") or slug),
        total_duration_sec=duration,
        scenes=all_scenes,
        prop_prompts=all_props,
        scene_plates=all_plates,
        veo_clips=all_veo,
    )
    plan = _normalize_plan_filenames(plan, inventory)
    for pp in plan.prop_prompts:
        pp.subject_prompt = sanitize_prop_prompt(pp.subject_prompt)
    for sp in plan.scene_plates:
        sp.plate_prompt = sanitize_scene_prompt(sp.plate_prompt)
    plan = snap_choreography_timeline(plan, duration)
    plan = _enrich_missing_prompts(plan, inventory, model_chain, run_ctx)
    lint_errors = lint_choreography(plan, cfg, inventory)

    # Max 1 targeted LLM repair pass if lint_choreography catches variety/stub/reuse violations
    if lint_errors:
        run_ctx.progress(75, f"Repairing {len(lint_errors)} choreography lint issue(s)...")
        repair_prompt = (
            "Fix ONLY these lint violations in the ChoreographyPlan while preserving timestamps:\n"
            + "\n".join(f"- {e}" for e in lint_errors[:25])
            + f"\n\nCurrent Plan JSON:\n{plan.model_dump_json()}"
        )
        repaired, _ = generate_structured_with_fallback(
            models=model_chain or MODEL_VISUAL_CHAIN,
            system_instruction="You are a Paper Philosophy Vox Motion Director repairing lint violations. Output valid JSON matching ChoreographyPlan.",
            prompt=repair_prompt,
            schema_cls=ChoreographyPlan,
            stage="choreography",
            ctx=run_ctx,
        )
        plan = _normalize_plan_filenames(repaired, inventory)
        plan = snap_choreography_timeline(plan, duration)
        plan = _enrich_missing_prompts(plan, inventory, model_chain, run_ctx)
        lint_errors = lint_choreography(plan, cfg, inventory)

    vis_dir = pdir / "05_visuals"
    vis_dir.mkdir(parents=True, exist_ok=True)
    choreo_path = vis_dir / "choreography.json"
    sheet_path = vis_dir / "prop_sheet.md"
    checklist_path = vis_dir / "asset_checklist.md"

    choreo_path.write_text(plan.model_dump_json(indent=2), encoding="utf-8")
    sheet_path.write_text(render_prop_sheet_md(plan), encoding="utf-8")
    checklist_md, missing = render_asset_checklist_md(plan, pdir, inventory)
    checklist_path.write_text(checklist_md, encoding="utf-8")

    return {
        "choreography_json": str(choreo_path),
        "prop_sheet_md": str(sheet_path),
        "asset_checklist_md": str(checklist_path),
        "scene_count": len(plan.scenes),
        "lint_errors": lint_errors,
        "missing": missing,
    }
