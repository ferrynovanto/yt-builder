"""Vox Motion Director: single-call LLM choreography -> choreography.json + prop_sheet.md."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from .config import MODEL_VISUAL_CHAIN, project_dir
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


class ChoreographyScene(BaseModel):
    scene_id: str
    template: TemplateName
    start_sec: float = Field(..., ge=0.0)
    end_sec: float = Field(..., gt=0.0)
    title: str = ""
    subtitle: str = ""
    narration_excerpt: str = ""
    props: list[str] = Field(default_factory=list)
    background_asset: str = ""
    video_asset: str = ""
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
        lines.extend([
            "",
            "## 3. Optional Veo Hero Clips (`05_visuals/video/`)",
            "",
        ])
        for v in plan.veo_clips:
            lines.append(f"- **`{v.filename}`**: {build_veo_hero_prompt(v.subject, v.camera_move)}")

    return "\n".join(lines) + "\n"


def generate_choreography(
    slug: str,
    model_chain: list[str] | None = None,
    ctx: RunContext | None = None,
) -> dict[str, Any]:
    """Generate 05_visuals/choreography.json and 05_visuals/prop_sheet.md in one LLM call."""
    run_ctx = ctx or NOOP_CTX
    pdir = project_dir(slug)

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
    duration = float(ts_data.get("duration") or 0.0)

    # Compact word timeline summary (every ~5th word + punctuation boundaries) to fit one clean call
    sampled_words = [
        f"{w['word']}@{w['start']}"
        for i, w in enumerate(words)
        if i % 4 == 0 or str(w["word"]).endswith((".", "?", "!"))
    ]
    prompt = (
        "You are a Vox Motion Director for Paper Philosophy.\n"
        f"Title: {script_data.get('working_title', slug)}\n"
        f"Total Duration: {duration:.2f}s\n\n"
        "Choreograph the entire episode into a continuous sequence of scenes covering 0.0s to "
        f"{duration:.2f}s using ONLY these 8 templates:\n"
        "- editorial_notebook\n- split_verdict\n- rapid_evidence_stack\n- desk_pan_board\n"
        "- parallax_portrait\n- stat_reveal\n- archival_quote\n- hero_video_insert\n\n"
        "Also generate:\n"
        "- prop_prompts: 20-25 concrete isolated props (filenames like prop_key.png)\n"
        "- scene_plates: 4-6 wide text-free archival engraving/photo plates (filenames like bg_city.jpg)\n"
        "- veo_clips: 3-5 optional hero video clips\n\n"
        f"Word Timestamps:\n{' '.join(sampled_words[:1800])}\n"
    )

    run_ctx.progress(20, "Calling Gemini Vox Motion Director...")
    plan = generate_structured_with_fallback(
        prompt=prompt,
        schema=ChoreographyPlan,
        models=model_chain or MODEL_VISUAL_CHAIN,
        stage="choreography",
        ctx=run_ctx,
    )

    vis_dir = pdir / "05_visuals"
    vis_dir.mkdir(parents=True, exist_ok=True)
    choreo_path = vis_dir / "choreography.json"
    sheet_path = vis_dir / "prop_sheet.md"

    choreo_path.write_text(plan.model_dump_json(indent=2), encoding="utf-8")
    sheet_path.write_text(render_prop_sheet_md(plan), encoding="utf-8")

    return {
        "choreography_json": str(choreo_path),
        "prop_sheet_md": str(sheet_path),
        "scene_count": len(plan.scenes),
        "prop_count": len(plan.prop_prompts),
        "plate_count": len(plan.scene_plates),
    }
