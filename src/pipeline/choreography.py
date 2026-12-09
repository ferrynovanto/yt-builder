"""Vox Motion Director: VoxConfig, inventory scanner, choreography linter, and LLM director."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, model_validator

from .config import BRAND_DIR, MODEL_VISUAL_CHAIN, project_dir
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
    """Scan brand kit/textures/props_library/sfx/audio and project 05_visuals/."""
    def _names(d: Path, exts: set[str] | None = None) -> list[str]:
        if not d.exists():
            return []
        return sorted(
            p.name for p in d.iterdir()
            if p.is_file() and (exts is None or p.suffix.lower() in exts)
        )

    vis = pdir / "05_visuals"
    props_raw = _names(vis / "props_raw", {".jpg", ".jpeg", ".png"})
    props_cut = _names(vis / "props_cut", {".png"})
    props_lib = _names(BRAND_DIR / "assets" / "props_library", {".png"})
    scenes = _names(vis / "scenes", {".jpg", ".jpeg", ".png"})
    hero = _names(vis / "hero", {".mp4", ".mov"})
    kit = _names(BRAND_DIR / "assets" / "kit", {".png"})
    textures = _names(BRAND_DIR / "assets" / "textures", {".jpg", ".jpeg", ".png"})
    sfx = _names(BRAND_DIR / "sfx", {".wav"})
    audio = _names(BRAND_DIR / "audio", {".mp3", ".wav"})

    uncut_raw: list[str] = []
    for raw_name in props_raw:
        raw_p = vis / "props_raw" / raw_name
        cut_p = vis / "props_cut" / f"{Path(raw_name).stem}.png"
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


def lint_choreography(
    plan: ChoreographyPlan,
    config: VoxConfig,
    inventory: dict[str, Any] | None = None,
) -> list[str]:
    """Validate ChoreographyPlan against strict_gates; return list of human-readable violations."""
    errors: list[str] = []
    gates = config.strict_gates
    prev_world: str | None = None
    known_kit = set((inventory or {}).get("kit") or [])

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

        if known_kit:
            for p in sc.props:
                if p.startswith("kit/") and Path(p).name not in known_kit:
                    errors.append(f"{sc.scene_id}: unknown kit asset '{p}'")

    return errors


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
        lines.append(
            f"- **`{p.filename}`**: {p.subject_prompt.strip()} "
            f"Isolated single object centered on a pure solid #FFFFFF background, flat even lighting, zero cast shadow, no text."
        )

    lines.extend([
        "",
        "## 2. Wide Archival Scene Plates (`05_visuals/scenes/`)",
        "> Rules: Full-bleed 16:9 text-free archival engraving or historical photograph.",
        "",
    ])
    for s in plan.scene_plates:
        lines.append(
            f"- **`{s.filename}`**: {s.plate_prompt.strip()} "
            f"Wide 16:9 archival plate, warm sepia-tinted paper tone, strictly text-free."
        )

    if plan.veo_clips:
        lines.extend(["", "## 3. Optional Veo Hero Clips (`05_visuals/hero/`)", ""])
        for v in plan.veo_clips:
            lines.append(f"- **`{v.filename}`**: {build_veo_hero_prompt(v.subject, v.camera_move)}")

    return "\n".join(lines) + "\n"


def render_asset_checklist_md(
    plan: ChoreographyPlan,
    pdir: Path,
    inventory: dict[str, Any],
) -> tuple[str, dict[str, list[str]]]:
    """Build missing-only 05_visuals/asset_checklist.md and return (markdown, missing_by_cat)."""
    avail_props = set(inventory["props_cut"]) | set(inventory["props_library"]) | set(inventory["kit"])
    avail_scenes = set(inventory["scenes"])
    avail_hero = set(inventory["hero"])
    avail_sfx = set(inventory["sfx"])
    avail_audio = set(inventory["audio"])

    req_props: list[str] = []
    req_scenes: list[str] = []
    req_hero: list[str] = []
    req_sfx: list[str] = []

    for sc in plan.scenes:
        for p in sc.props:
            if p not in req_props:
                req_props.append(p)
        if sc.background_asset and sc.background_asset not in req_scenes:
            req_scenes.append(sc.background_asset)
        if sc.video_asset and Path(sc.video_asset).name not in req_hero:
            req_hero.append(Path(sc.video_asset).name)
        for c in sc.sfx_cues:
            wav = f"{c.sfx_type}.wav"
            if wav not in req_sfx:
                req_sfx.append(wav)

    missing_props = [p for p in req_props if p not in avail_props]
    missing_scenes = [s for s in req_scenes if s not in avail_scenes]
    missing_hero = [h for h in req_hero if h not in avail_hero]
    missing_sfx = [x for x in req_sfx if x not in avail_sfx]
    missing_audio = [] if avail_audio else ["bgm_default.mp3"]

    prop_prompts_map = {p.filename: p.subject_prompt for p in plan.prop_prompts}
    plate_prompts_map = {s.filename: s.plate_prompt for s in plan.scene_plates}
    veo_map = {v.filename: v for v in plan.veo_clips}

    lines: list[str] = [
        f"# Asset Checklist — {plan.working_title}",
        "",
        "## Section 1 — ALREADY AVAILABLE (`[OK]` — Skip / Do Not Regenerate)",
        f"- **Kit & Textures**: {len(inventory['kit'])} kit PNGs, {len(inventory['textures'])} textures",
        f"- **Props Ready**: {', '.join(sorted(p for p in req_props if p in avail_props)) or 'None'}",
        f"- **Scenes Ready**: {', '.join(sorted(s for s in req_scenes if s in avail_scenes)) or 'None'}",
        f"- **BGM Ready**: {', '.join(sorted(avail_audio)) or 'None'}",
        f"- **SFX Ready**: {', '.join(sorted(x for x in req_sfx if x in avail_sfx)) or 'None'}",
        "",
        "## Section 2 — TO GENERATE / PREPARE (Missing Only)",
        "",
        f"### `projects/{pdir.name}/05_visuals/props_raw/` (Run `prep-cutouts` after generating)",
    ]
    if missing_props:
        for p in missing_props:
            desc = prop_prompts_map.get(p, f"Vintage editorial object representing {Path(p).stem.replace('prop_', '')}.")
            lines.append(
                f"- **`{p}`**: {desc} Pure solid `#FFFFFF` background, flat even lighting, zero cast shadow, no text."
            )
    else:
        lines.append("- All ready — nothing to generate")

    lines.extend(["", f"### `projects/{pdir.name}/05_visuals/scenes/` (Keep uncut 16:9)"])
    if missing_scenes:
        for s in missing_scenes:
            desc = plate_prompts_map.get(s, f"19th-century archival engraving for {Path(s).stem}.")
            lines.append(f"- **`{s}`**: {desc} Wide 16:9 text-free archival plate.")
    else:
        lines.append("- All ready — nothing to generate")

    lines.extend(["", f"### `projects/{pdir.name}/05_visuals/hero/` (Optional Veo clips)"])
    if missing_hero:
        for h in missing_hero:
            spec = veo_map.get(h)
            prompt = build_veo_hero_prompt(spec.subject, spec.camera_move) if spec else build_veo_hero_prompt(h)
            lines.append(f"- **`{h}`**: {prompt}")
    else:
        lines.append("- All ready — nothing to generate")

    lines.extend(["", "### `brand/sfx/` (44.1/48 kHz `.wav`)"])
    if missing_sfx:
        for x in missing_sfx:
            lines.append(f"- **`{x}`**: Clean dry foley sound effect for `{Path(x).stem}`.")
    else:
        lines.append("- All ready — nothing to generate")

    lines.extend(["", "### `brand/audio/` (Looping BGM)"])
    if missing_audio:
        lines.append("- **`bgm_default.mp3`**: Subtle instrumental editorial underscore.")
    else:
        lines.append("- All ready — nothing to generate")

    missing = {
        "props": missing_props,
        "scenes": missing_scenes,
        "hero": missing_hero,
        "sfx": missing_sfx,
        "audio": missing_audio,
    }
    return "\n".join(lines) + "\n", missing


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

    inv_summary = (
        f"AVAILABLE PROPS (REUSE THESE): {', '.join(inventory['props_cut'] + inventory['props_library']) or 'none'}\n"
        f"AVAILABLE SCENES (REUSE THESE): {', '.join(inventory['scenes']) or 'none'}\n"
        f"AVAILABLE SFX: {', '.join(inventory['sfx'])}\n"
    )

    for c_idx, (c_start, c_end, c_words) in enumerate(chunks):
        sampled = [
            f"{w['word']}@{w['start']}"
            for i, w in enumerate(c_words)
            if i % 3 == 0 or str(w["word"]).endswith((".", "?", "!"))
        ]
        prompt = (
            "You are a Vox Motion Director for Paper Philosophy.\n"
            f"Title: {script_data.get('working_title', slug)}\n"
            f"Segment {c_idx + 1}/{len(chunks)}: {c_start:.2f}s to {c_end:.2f}s\n\n"
            f"{inv_summary}\n"
            "Rules:\n"
            "- REUSE available props, scenes, and .wav SFX whenever they fit; never recommend regenerating files already on disk.\n"
            "- Write ONLY crisp 2-5 word intentional screen labels tied to spoken words (no filler subtext).\n"
            "- Alternate color_world (warm_map, noir_charcoal, editorial_crimson, full_bleed_plate).\n"
            "- Use templates: editorial_notebook, split_verdict, rapid_evidence_stack, desk_pan_board, "
            "parallax_portrait, stat_reveal, archival_quote, hero_video_insert.\n\n"
            f"Word Timestamps:\n{' '.join(sampled[:1400])}\n"
        )
        run_ctx.progress(15 + int(55 * (c_idx / max(1, len(chunks)))), f"Choreographing segment {c_idx + 1}/{len(chunks)}...")
        part = generate_structured_with_fallback(
            prompt=prompt,
            schema=ChoreographyPlan,
            models=model_chain or MODEL_VISUAL_CHAIN,
            stage="choreography",
            ctx=run_ctx,
        )
        all_scenes.extend(part.scenes)
        all_props.extend(part.prop_prompts)
        all_plates.extend(part.scene_plates)
        all_veo.extend(part.veo_clips)

    plan = ChoreographyPlan(
        working_title=str(script_data.get("working_title") or slug),
        total_duration_sec=duration,
        scenes=all_scenes,
        prop_prompts=all_props,
        scene_plates=all_plates,
        veo_clips=all_veo,
    )
    plan = snap_choreography_timeline(plan, duration)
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
