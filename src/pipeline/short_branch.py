"""Dedicated Short Video Branch pipeline: standalone ~60s summarized script, TTS, v4 Vox visuals, and 9:16 render."""

from __future__ import annotations

import concurrent.futures
import csv
import hashlib
import inspect
import json
import logging
import re
import shutil
import threading
import time
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from .bgm import prepare_looped_bgm, resolve_bg_music
from .captions import load_caption_pages
from .config import (
    MODEL_EXPAND_CHAIN,
    MODEL_VISUAL_CHAIN,
    ROOT_DIR,
    get_tts_model_chain,
    load_channel_guide,
    load_style_bible,
    project_dir,
)
from .expand import (
    BANNED_PHRASES,
    SPOKEN_WPM,
    _STOPWORDS,
    _VISUAL_SELF_REFS,
    ExpandedScript,
    normalize_spoken_text,
    scrub_display_text,
)
from .flow_pack import (
    ACCENTS,
    ROTATE_VERBS_RE,
    _chapter_background_tail,
    _clean_frag,
    _norm,
    _select_shot_visual,
    _style_fixed,
    build_style_bakeoff,
    get_available_themes,
    motion_prompt,
    resolve_theme,
    still_prompt,
)
from .gemini_client import generate_structured_with_fallback, synthesize_tts
from .hyperframes_render import (
    _hero_motion_for_shot,
    _parse_srt_entries,
    _run_hf_render,
    _stage_file,
    build_hyperframes_short,
    default_hyperframes_workers,
)
from .media import (
    default_ffmpeg_workers,
    detect_h264_encoder,
    escape_ffmpeg_filter_path,
    h264_encoder_args,
    probe_duration,
    run_ffmpeg,
    segment_cache_key,
)
from .overlays import ensure_paper_grain_overlay, render_editorial_short_frame, render_placeholder_card
from .progress import NOOP_CTX, JobCancelled, RunContext
from .state import update_project_section, update_project_state
from .tts import (
    DEFAULT_EDGE_VOICE,
    DEFAULT_GEMINI_VOICE,
    VOICE_STYLE_PREFIXES,
    _concat_wavs,
    _read_wav_pcm16,
    _synthesize_gemini_with_chain,
    _trim_leading_silence,
    _write_srt,
    _write_wav_pcm16,
    polish_narration_audio,
    synthesize_edge_clip,
)

logger = logging.getLogger(__name__)

ShortRole = Literal["hook", "setup", "twist", "proof", "payoff", "cta"]
ShortVariant = Literal["paradox", "experiment", "habit"]
SHORT_VARIANTS: tuple[ShortVariant, ...] = ("paradox", "experiment", "habit")
SHORT_SLOT_IDS: dict[str, str] = {
    "paradox": "short_01_paradox",
    "experiment": "short_02_experiment",
    "habit": "short_03_habit",
}
SHORT_HOOK_TYPES: dict[str, str] = {
    "paradox": "paradox",
    "experiment": "stats_myth",
    "habit": "modern_habit",
}
SHORT_VOICE_STYLES: dict[str, str] = {
    "paradox": "hook",
    "experiment": "stats",
    "habit": "habit",
}
SHORT_SIMILARITY_CEILING = 0.45


class ShortBeat(BaseModel):
    beat_id: str
    role: ShortRole = "setup"
    source_beat_id: str = ""
    narration: str
    spoken_text: str = ""
    display_text: str = ""
    word_count: int = 0
    duration_est_sec: float = 0.0
    visual_cue: str = ""
    on_screen_text: str = ""
    motif_hint: str = ""


class ShortScript(BaseModel):
    slug: str = ""
    variant: str = ""
    slot_id: str = ""
    hook_type: str = ""
    short_title: str
    hook_angle: str = ""
    source_script_sha256: str = ""
    target_duration_sec: int = 55
    word_count: int = 0
    estimated_duration_sec: float = 0.0
    closing_cta: str = ""
    hashtags: list[str] = Field(default_factory=lambda: ["#Shorts", "#Philosophy", "#CriticalThinking"])
    source_citations_used: list[str] = Field(default_factory=list)
    beats: list[ShortBeat]


class _LLMShortBeat(BaseModel):
    role: ShortRole
    source_beat_id: str = ""
    narration: str
    visual_cue: str = ""
    on_screen_text: str = ""
    motif_hint: str = ""


class _LLMShortDraft(BaseModel):
    short_title: str
    hook_angle: str
    closing_cta: str
    hashtags: list[str] = Field(default_factory=list)
    source_citations_used: list[str] = Field(default_factory=list)
    beats: list[_LLMShortBeat]


def short_dir(slug: str, variant: str | None = None) -> Path:
    """Return root directory for a project's Short branch (or variant subfolder)."""
    base = project_dir(slug) / "short"
    if variant:
        return base / variant
    return base


def _short_paths(slug: str, variant: str | None = None) -> dict[str, Path]:
    base = short_dir(slug, variant=variant)
    return {
        "root": base,
        "script_dir": base / "01_script",
        "script_json": base / "01_script" / "short_script.json",
        "script_md": base / "01_script" / "short_script.md",
        "audio_dir": base / "02_audio",
        "narration_wav": base / "02_audio" / "short_narration.wav",
        "timings_json": base / "02_audio" / "short_beat_timings.json",
        "srt": base / "02_audio" / "short_subtitles.srt",
        "visuals_dir": base / "03_visuals",
        "flow_json": base / "03_visuals" / "short_flow_shots.json",
        "flow_csv": base / "03_visuals" / "short_flow_prompts.csv",
        "flow_md": base / "03_visuals" / "short_flow_shot_sheet.md",
        "render_dir": base / "04_render",
        "short_mp4": base / "04_render" / "short_9x16.mp4",
        "hf_short_dir": base / "04_render" / "hyperframes_short",
    }


def has_short_branch_ready(slug: str, variant: str | None = None) -> bool:
    """Return True only when dedicated Short script, WAV audio, and timings all exist."""
    paths = _short_paths(slug, variant=variant)
    return (
        paths["script_json"].exists()
        and paths["narration_wav"].exists()
        and paths["timings_json"].exists()
    )


def _load_main_script(slug: str, require_verified: bool = False) -> tuple[ExpandedScript, Path]:
    pdir = project_dir(slug)
    verified = pdir / "03_factcheck" / "verified_script.json"
    raw = pdir / "02_script" / "script.json"
    if require_verified:
        if not verified.exists():
            raise FileNotFoundError(f"Missing verified script at {verified}. Run factcheck first.")
        script_path = verified
    else:
        script_path = verified if verified.exists() else raw
    if not script_path.exists():
        raise FileNotFoundError(f"Missing verified/raw script for '{slug}'. Run expand or factcheck first.")
    return ExpandedScript.model_validate_json(script_path.read_text(encoding="utf-8")), script_path


def _script_sha(script: ExpandedScript) -> str:
    joined = "\n".join(b.narration.strip() for b in script.beats)
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()


def _scrub_dashes(text: str) -> str:
    """Replace em-dashes, en-dashes, and double-hyphens with clean spoken punctuation."""
    txt = re.sub(r"\s*[—–]\s*", ", ", text or "")
    txt = re.sub(r"\s*--\s*", ", ", txt)
    return re.sub(r"\s{2,}", " ", txt).strip()


def _normalize_short_script(slug: str, raw_script: ShortScript, main_sha: str = "") -> ShortScript:
    beats: list[ShortBeat] = []
    total_words = 0
    total_est = 0.0
    for idx, beat in enumerate(raw_script.beats, start=1):
        nar_clean = (beat.narration or "").strip()
        disp_clean = (beat.display_text or "").strip()
        if disp_clean and nar_clean and nar_clean != disp_clean:
            raw_sp = nar_clean
            raw_disp = nar_clean
        else:
            raw_sp = (beat.spoken_text or nar_clean).strip()
            raw_disp = (disp_clean or raw_sp).strip()
        if not raw_sp:
            continue
        spoken = normalize_spoken_text(raw_sp)
        display = scrub_display_text(raw_disp)
        wc = len(display.split())
        est = round((wc / SPOKEN_WPM) * 60.0, 2)
        total_words += wc
        total_est += est
        beats.append(
            ShortBeat(
                beat_id=f"SHB{idx:02d}",
                role=beat.role,
                source_beat_id=(beat.source_beat_id or "").strip(),
                narration=display,
                spoken_text=spoken,
                display_text=display,
                word_count=wc,
                duration_est_sec=est,
                visual_cue=_scrub_dashes(beat.visual_cue),
                on_screen_text=_scrub_dashes(beat.on_screen_text),
                motif_hint=(beat.motif_hint or "").strip(),
            )
        )
    tags = [t.strip() for t in (raw_script.hashtags or []) if t.strip()]
    if "#Shorts" not in tags:
        tags.insert(0, "#Shorts")
    min_dur = 28 if raw_script.variant in SHORT_VARIANTS else 35
    max_dur = 42 if raw_script.variant in SHORT_VARIANTS else 60
    default_dur = 35 if raw_script.variant in SHORT_VARIANTS else 55
    return ShortScript(
        slug=slug,
        variant=raw_script.variant,
        slot_id=raw_script.slot_id or SHORT_SLOT_IDS.get(raw_script.variant, ""),
        hook_type=raw_script.hook_type or SHORT_HOOK_TYPES.get(raw_script.variant, ""),
        short_title=_scrub_dashes(raw_script.short_title),
        hook_angle=_scrub_dashes(raw_script.hook_angle),
        source_script_sha256=raw_script.source_script_sha256 or main_sha,
        target_duration_sec=max(min_dur, min(max_dur, int(raw_script.target_duration_sec or default_dur))),
        word_count=total_words,
        estimated_duration_sec=round(total_est, 2),
        closing_cta=_scrub_dashes(raw_script.closing_cta),
        hashtags=tags[:6],
        source_citations_used=[c.strip() for c in raw_script.source_citations_used if c.strip()],
        beats=beats,
    )


def audit_short_script(
    script: ShortScript,
    main_script: ExpandedScript | None = None,
) -> dict[str, Any]:
    """Audit standalone Short script word count, pacing, banned cliché rules, and source mapping."""
    issues: list[str] = []
    warnings: list[str] = []
    if not script.beats:
        issues.append("Short script has zero narration beats.")

    full_text = " ".join((b.display_text or b.narration) for b in script.beats)
    words = full_text.split()
    wc = len(words)
    est_sec = round((wc / SPOKEN_WPM) * 60.0, 2) if wc else 0.0

    is_suite_variant = script.variant in SHORT_VARIANTS
    min_w = 65 if is_suite_variant else 95
    max_w = 105 if is_suite_variant else 165
    if wc < min_w:
        warnings.append(f"Word count ({wc}) is under {min_w} words (~{est_sec:.1f}s).")
    elif wc > max_w:
        warnings.append(f"Word count ({wc}) exceeds {max_w} words (~{est_sec:.1f}s).")

    if len(script.beats) < 5:
        warnings.append(f"Only {len(script.beats)} beats; aim for 6-8 punchy beats for 9:16 pacing.")

    low = full_text.lower()
    for phrase in BANNED_PHRASES:
        if phrase in low:
            issues.append(f"Banned cliché phrase found: '{phrase}'")
    for ref in _VISUAL_SELF_REFS:
        if ref in low:
            issues.append(f"Meta-visual narration phrase found: '{ref}'")
    if "—" in full_text or "–" in full_text:
        issues.append("Narration still contains an em-dash or en-dash.")

    valid_beat_ids = {b.beat_id for b in main_script.beats} if main_script else set()
    invalid_sources: list[str] = []
    for b in script.beats:
        if valid_beat_ids and b.source_beat_id and b.source_beat_id not in valid_beat_ids:
            invalid_sources.append(f"{b.beat_id}->{b.source_beat_id}")
    if invalid_sources:
        warnings.append(f"Unmatched source_beat_id references: {', '.join(invalid_sources)}")

    return {
        "ok": len(issues) == 0,
        "word_count": wc,
        "estimated_duration_sec": est_sec,
        "beat_count": len(script.beats),
        "issues": issues,
        "warnings": warnings,
    }


def write_short_script_outputs(slug: str, script: ShortScript, variant: str | None = None) -> tuple[Path, Path]:
    """Persist short_script.json and readable short_script.md under projects/<slug>/short/[variant/]01_script/."""
    use_variant = variant if variant is not None else (script.variant or None)
    paths = _short_paths(slug, variant=use_variant)
    paths["script_dir"].mkdir(parents=True, exist_ok=True)
    paths["script_json"].write_text(script.model_dump_json(indent=2), encoding="utf-8")

    md_lines = [
        f"# Short Script — {script.short_title}",
        "",
        f"- **Slug:** `{slug}`",
        f"- **Variant:** `{use_variant or 'legacy_single'}`",
        f"- **Target Duration:** ~{script.target_duration_sec}s",
        f"- **Words / Est. Spoken:** {script.word_count} words (~{script.estimated_duration_sec:.1f}s @ {int(SPOKEN_WPM)} WPM)",
        f"- **Hook Angle:** {script.hook_angle or 'Distilled core thesis'}",
        f"- **Hashtags:** {' '.join(script.hashtags)}",
        "",
        "## Beats",
        "",
    ]
    for b in script.beats:
        src = f" *(from {b.source_beat_id})*" if b.source_beat_id else ""
        md_lines.append(f"### {b.beat_id} [{b.role.upper()}]{src} — ~{b.duration_est_sec:.1f}s ({b.word_count}w)")
        md_lines.append(f"> {b.display_text or b.narration}")
        if b.on_screen_text:
            md_lines.append(f"- **Overlay:** `{b.on_screen_text}`")
        if b.visual_cue:
            md_lines.append(f"- **Visual cue:** {b.visual_cue}")
        md_lines.append("")

    if script.closing_cta:
        md_lines.extend(["## Closing CTA", "", script.closing_cta, ""])
    paths["script_md"].write_text("\n".join(md_lines), encoding="utf-8")
    return paths["script_json"], paths["script_md"]


def load_short_script(slug: str, variant: str | None = None) -> ShortScript:
    p = _short_paths(slug, variant=variant)["script_json"]
    if not p.exists():
        raise FileNotFoundError(f"Missing short script at {p}. Generate the Short script first.")
    return ShortScript.model_validate_json(p.read_text(encoding="utf-8"))


def save_short_script(slug: str, script: ShortScript, variant: str | None = None) -> dict[str, Any]:
    """Validate, normalize, persist, and state-update an edited ShortScript."""
    use_variant = variant if variant is not None else (script.variant or None)
    main_script: ExpandedScript | None = None
    main_sha = ""
    try:
        main_script, _ = _load_main_script(slug)
        main_sha = _script_sha(main_script)
    except FileNotFoundError:
        pass
    normed = _normalize_short_script(slug, script, main_sha=main_sha)
    audit = audit_short_script(normed, main_script=main_script)
    json_path, md_path = write_short_script_outputs(slug, normed, variant=use_variant)
    update_project_state(
        slug,
        "short_script",
        "done",
        {
            "script_json": str(json_path),
            "script_md": str(md_path),
            "word_count": normed.word_count,
            "estimated_duration_sec": normed.estimated_duration_sec,
            "beat_count": len(normed.beats),
            "audit": audit,
        },
    )
    return {
        "slug": slug,
        "variant": use_variant,
        "script": normed.model_dump(),
        "audit": audit,
        "script_json": str(json_path),
        "script_md": str(md_path),
    }


def _first_clean_sentence(text: str, max_words: int = 24) -> str:
    cleaned = _scrub_dashes(text)
    parts = re.split(r"(?<=[.!?])\s+", cleaned)
    sent = parts[0] if parts and parts[0] else cleaned
    words = sent.split()
    if len(words) > max_words:
        sent = " ".join(words[:max_words]).rstrip(".,;:") + "."
    elif sent and sent[-1] not in ".!?":
        sent += "."
    return sent


def _build_deterministic_short_script(
    slug: str,
    main_script: ExpandedScript,
    target_duration_sec: int,
    angle: str = "",
) -> ShortScript:
    """Summarize the full multi-chapter essay into a punchy 6-7 beat ~130w standalone Short."""
    target_words = max(105, min(150, int(round((target_duration_sec / 60.0) * SPOKEN_WPM * 0.92))))
    beats_src = main_script.beats
    n = len(beats_src)
    # Pick representative beats spanning hook -> twist/mechanism -> proof -> payoff -> cta
    if n >= 6:
        sample_specs: list[tuple[ShortRole, int, str]] = [
            ("hook", 0, "Bold paradox opening"),
            ("setup", max(1, n // 5), "Core setup"),
            ("twist", max(2, (2 * n) // 5), "Hidden reversal"),
            ("proof", max(3, (3 * n) // 5), "Verified historical proof"),
            ("payoff", max(4, n - 2), "Actionable takeaway"),
            ("cta", n - 1, "Closing question & invite"),
        ]
        # Add an extra highlight proof beat if budget allows
        hl_indices = [i for i, b in enumerate(beats_src) if b.is_short_highlight]
        for hi in hl_indices:
            if hi not in {s[1] for s in sample_specs} and hi not in (0, n - 1):
                sample_specs.insert(3, ("proof", hi, "Key essay insight"))
                break
    else:
        roles: list[ShortRole] = ["hook", "setup", "twist", "proof", "payoff", "cta"]
        sample_specs = [
            (roles[min(i, len(roles) - 1)], i, "Condensed beat")
            for i in range(max(1, n))
        ]

    per_beat_cap = max(16, min(26, target_words // max(1, len(sample_specs))))
    short_beats: list[ShortBeat] = []
    seen_texts: set[str] = set()
    for idx, (role, src_idx, cue_lbl) in enumerate(sample_specs, start=1):
        src_b = beats_src[min(src_idx, n - 1)]
        sent = _first_clean_sentence(src_b.narration, max_words=per_beat_cap)
        if role == "cta" and "full essay" not in sent.lower():
            sent = f"{sent.rstrip('.')} Watch the full essay on the channel."
        norm_s = sent.lower()
        if norm_s in seen_texts and len(src_b.narration.split()) > per_beat_cap:
            sent = _first_clean_sentence(" ".join(src_b.narration.split()[8:]), max_words=per_beat_cap)
        seen_texts.add(sent.lower())
        short_beats.append(
            ShortBeat(
                beat_id=f"SHB{idx:02d}",
                role=role,
                source_beat_id=src_b.beat_id,
                narration=sent,
                visual_cue=getattr(src_b, "subject", "") or f"{cue_lbl}: {src_b.chapter}",
                on_screen_text=" ".join(sent.split()[:4]).upper().rstrip(".,!?"),
                motif_hint="",
            )
        )

    title = main_script.short_title or f"{main_script.working_title} (60s Summary)"
    return _normalize_short_script(
        slug,
        ShortScript(
            slug=slug,
            short_title=title,
            hook_angle=angle or main_script.new_hook_rationale or "Standalone 60-second distillation of the 8-minute essay",
            source_script_sha256=_script_sha(main_script),
            target_duration_sec=target_duration_sec,
            closing_cta="Watch the full 8-minute breakdown linked below.",
            hashtags=["#Shorts", "#Philosophy", "#CriticalThinking", "#PaperPhilosophy"],
            beats=short_beats,
        ),
        main_sha=_script_sha(main_script),
    )


def generate_short_script(
    slug: str,
    target_duration_sec: int = 55,
    angle: str = "",
    use_llm: bool = True,
    ctx: RunContext | None = None,
) -> dict[str, Any]:
    """Summarize the verified 8-minute essay into a standalone ~1-minute spoken Short script."""
    run_ctx = ctx or NOOP_CTX
    run_ctx.progress(10, "Loading verified 8-minute essay for Short distillation...")
    main_script, script_path = _load_main_script(slug)
    main_sha = _script_sha(main_script)
    target_sec = max(40, min(58, int(target_duration_sec or 55)))
    target_words = int(round((target_sec / 60.0) * SPOKEN_WPM))

    # Include verified claims context if available so LLM stays 100% factual
    pdir = project_dir(slug)
    fc_path = pdir / "03_factcheck" / "factcheck_report.json"
    fc_note = ""
    if fc_path.exists():
        try:
            fc_data = json.loads(fc_path.read_text(encoding="utf-8"))
            citations = [c.get("source_title") or c.get("claim", "") for c in (fc_data.get("results") or []) if c.get("status") == "verified"]
            if citations:
                fc_note = f"\nVerified citations available: {'; '.join(citations[:6])}\n"
        except Exception:
            pass

    model_used = "deterministic-summarizer"
    short_script: ShortScript | None = None

    if use_llm:
        guide = load_channel_guide()
        guide_excerpt = re.sub(r"\s+", " ", (guide or "").strip())[:600]
        beats_dump = "\n".join(
            f"- {b.beat_id} [{b.chapter}]{' *HIGHLIGHT*' if b.is_short_highlight else ''}: {b.narration.strip()}"
            for b in main_script.beats
        )
        system_inst = (
            "You are an editorial script director for Paper Philosophy. "
            "Distill an 8-minute philosophy video essay into a standalone, self-contained ~55-second YouTube Short. "
            "DO NOT just copy-paste consecutive highlight paragraphs from the middle of the essay. "
            "Write a cohesive mini-essay arc across 6 to 8 punchy spoken beats: "
            "hook -> setup -> twist -> proof -> payoff -> cta. "
            f"Target total word count: {max(115, target_words - 12)} to {min(155, target_words + 12)} words "
            f"(~{target_sec} seconds at {int(SPOKEN_WPM)} WPM). "
            "STRICT FACTUAL RULE: Use ONLY facts, experiments, dates, names, and quotes explicitly present in the provided verified script; "
            "never invent statistics, studies, or unverified biographical details. "
            "No em-dashes, no 'in this video' meta talk, no cliché filler ('here is why', 'let us dive in', 'picture this'). "
            f"Channel guide excerpt: {guide_excerpt}."
        )
        prompt = (
            f"Main Essay Title: {main_script.working_title}\n"
            f"Short Title Hint: {main_script.short_title}\n"
            f"Angle Preference: {angle or 'Distill the sharpest thesis + surprise twist + memorable takeaway'}\n"
            f"{fc_note}\n"
            f"Verified 8-Minute Script Beats:\n{beats_dump}\n\n"
            "Map each ShortBeat.source_beat_id to the exact beat_id from the essay above that grounds it."
        )
        try:
            run_ctx.progress(35, "Summarizing 8-minute essay into ~55s standalone Short via Gemini...")
            draft, model_used = generate_structured_with_fallback(
                models=MODEL_EXPAND_CHAIN,
                system_instruction=system_inst,
                prompt=prompt,
                schema_cls=_LLMShortDraft,
                stage="expand",
                ctx=run_ctx,
                progress_pct=55,
            )
            short_script = _normalize_short_script(
                slug,
                ShortScript(
                    slug=slug,
                    short_title=draft.short_title or main_script.short_title,
                    hook_angle=draft.hook_angle,
                    source_script_sha256=main_sha,
                    target_duration_sec=target_sec,
                    closing_cta=draft.closing_cta,
                    hashtags=draft.hashtags or ["#Shorts", "#Philosophy"],
                    source_citations_used=draft.source_citations_used,
                    beats=[
                        ShortBeat(
                            beat_id=f"SHB{i:02d}",
                            role=b.role,
                            source_beat_id=b.source_beat_id,
                            narration=b.narration,
                            visual_cue=b.visual_cue,
                            on_screen_text=b.on_screen_text,
                            motif_hint=b.motif_hint,
                        )
                        for i, b in enumerate(draft.beats, start=1)
                    ],
                ),
                main_sha=main_sha,
            )
        except JobCancelled:
            raise
        except Exception as exc:
            logger.warning("Short script LLM synthesis failed (%s); falling back to deterministic summarizer.", exc)
            short_script = None

    if short_script is None or not short_script.beats:
        run_ctx.progress(65, "Generating deterministic standalone Short summary...")
        short_script = _build_deterministic_short_script(
            slug=slug,
            main_script=main_script,
            target_duration_sec=target_sec,
            angle=angle,
        )
        model_used = "deterministic-summarizer"

    audit = audit_short_script(short_script, main_script=main_script)
    json_path, md_path = write_short_script_outputs(slug, short_script)
    update_project_state(
        slug,
        "short_script",
        "done",
        {
            "script_json": str(json_path),
            "script_md": str(md_path),
            "source_script": str(script_path),
            "model_used": model_used,
            "word_count": short_script.word_count,
            "estimated_duration_sec": short_script.estimated_duration_sec,
            "beat_count": len(short_script.beats),
            "audit": audit,
        },
    )
    run_ctx.progress(100, f"Short script ready ({short_script.word_count} words, ~{short_script.estimated_duration_sec:.1f}s)")
    return {
        "slug": slug,
        "model_used": model_used,
        "script": short_script.model_dump(),
        "audit": audit,
        "script_json": str(json_path),
        "script_md": str(md_path),
    }


def generate_short_voiceover(
    slug: str,
    provider: str = "gemini",
    voice: str | None = None,
    variant: str | None = None,
    polish_audio: bool = True,
    ctx: RunContext | None = None,
) -> dict[str, Any]:
    """Generate dedicated Short voiceover WAV (zero leading silence, -14 LUFS 48kHz), timings JSON, and SRT."""
    run_ctx = ctx or NOOP_CTX
    run_ctx.progress(8, "Loading standalone Short script for TTS...")
    script = load_short_script(slug, variant=variant)
    use_variant = variant if variant is not None else (script.variant or None)
    paths = _short_paths(slug, variant=use_variant)
    audio_dir = paths["audio_dir"]
    chunks_dir = audio_dir / "chunks"
    chunks_dir.mkdir(parents=True, exist_ok=True)
    wav_out = paths["narration_wav"]

    used_provider = provider
    chosen_voice = voice or (DEFAULT_GEMINI_VOICE if provider == "gemini" else DEFAULT_EDGE_VOICE)
    style_key = SHORT_VOICE_STYLES.get(use_variant or "", "hook")
    style_prefix = VOICE_STYLE_PREFIXES.get(style_key, VOICE_STYLE_PREFIXES["hook"])
    beat_timings: list[dict[str, Any]] = []
    model_degradations: list[str] = []

    if provider == "gemini":
        chosen_voice = voice or DEFAULT_GEMINI_VOICE
        full_text = " ".join((b.spoken_text or b.narration).strip() for b in script.beats)
        raw_wav = chunks_dir / "short_raw.wav"
        try:
            run_ctx.progress(28, f"Synthesizing coherent ~{script.estimated_duration_sec:.0f}s Gemini TTS Short track...")
            wav_bytes = b""
            last_tts_exc: Exception | None = None
            models = get_tts_model_chain()
            for idx, model_id in enumerate(models):
                try:
                    wav_bytes = synthesize_tts(
                        text=full_text,
                        style=style_prefix,
                        voice=chosen_voice,
                        model=model_id,
                        ctx=run_ctx,
                    )
                    break
                except JobCancelled:
                    raise
                except Exception as exc:
                    last_tts_exc = exc
                    model_degradations.append(f"{model_id}: {exc}")
                    if idx < len(models) - 1:
                        logger.warning("Short TTS model '%s' failed (%s); degrading to '%s'.", model_id, exc, models[idx + 1])
            else:
                if last_tts_exc:
                    raise last_tts_exc
                raise RuntimeError("No TTS models configured.")
            raw_wav.write_bytes(wav_bytes)
            samples, sr = _read_wav_pcm16(raw_wav)
            # Enforce ZERO leading silence on Shorts
            samples = _trim_leading_silence(samples, sr)
            raw_master = chunks_dir / "short_master_raw.wav"
            _write_wav_pcm16(raw_master, samples, sr)
            raw_wav.unlink(missing_ok=True)
            if polish_audio:
                polish_narration_audio(raw_master, wav_out, ctx=run_ctx)
                raw_master.unlink(missing_ok=True)
            else:
                raw_master.replace(wav_out)

            total_dur = probe_duration(wav_out)
            total_words = sum(max(1, len((b.spoken_text or b.narration).split())) for b in script.beats)
            cursor = 0.0
            for b in script.beats:
                spoken = (b.spoken_text or b.narration).strip()
                display = (b.display_text or b.narration).strip()
                w = max(1, len(spoken.split()))
                b_dur = total_dur * (w / total_words)
                beat_timings.append(
                    {
                        "beat_id": b.beat_id,
                        "role": b.role,
                        "source_beat_id": b.source_beat_id,
                        "start_sec": round(cursor, 3),
                        "end_sec": round(cursor + b_dur, 3),
                        "duration_sec": round(b_dur, 3),
                        "narration": display,
                        "spoken_text": spoken,
                        "display_text": display,
                        "on_screen_text": b.on_screen_text,
                    }
                )
                cursor += b_dur
        except JobCancelled:
            raise
        except Exception as exc:
            logger.warning("Gemini Short TTS failed (%s); switching to free Edge TTS.", exc)
            used_provider = "edge"
            model_degradations.append(f"edge_fallback: {exc}")
            beat_timings.clear()

    if used_provider == "edge":
        chosen_voice = voice if (voice and "-" in voice) else DEFAULT_EDGE_VOICE
        chunk_wavs: list[Path] = []
        cursor = 0.0
        total_b = max(1, len(script.beats))
        for idx, b in enumerate(script.beats, start=1):
            run_ctx.check_cancelled()
            pct = 20.0 + 65.0 * ((idx - 1) / total_b)
            run_ctx.progress(pct, f"Edge TTS Short beat {idx}/{total_b} ({b.beat_id})...")
            wav_p = chunks_dir / f"{b.beat_id}.wav"
            spoken = (b.spoken_text or b.narration).strip()
            display = (b.display_text or b.narration).strip()
            synthesize_edge_clip(spoken, wav_p, voice=chosen_voice)
            samples, sr = _read_wav_pcm16(wav_p)
            if idx == 1:
                samples = _trim_leading_silence(samples, sr)
            _write_wav_pcm16(wav_p, samples, sr)
            b_dur = len(samples) / float(sr)
            chunk_wavs.append(wav_p)
            beat_timings.append(
                {
                    "beat_id": b.beat_id,
                    "role": b.role,
                    "source_beat_id": b.source_beat_id,
                    "start_sec": round(cursor, 3),
                    "end_sec": round(cursor + b_dur, 3),
                    "duration_sec": round(b_dur, 3),
                    "narration": display,
                    "spoken_text": spoken,
                    "display_text": display,
                    "on_screen_text": b.on_screen_text,
                }
            )
            cursor += b_dur
        run_ctx.progress(88, "Concatenating & polishing Short narration clips...")
        raw_master = chunks_dir / "short_master_raw.wav"
        _concat_wavs(chunk_wavs, raw_master)
        if polish_audio:
            polish_narration_audio(raw_master, wav_out, ctx=run_ctx)
            raw_master.unlink(missing_ok=True)
        else:
            raw_master.replace(wav_out)
        total_dur = probe_duration(wav_out)
    else:
        total_dur = probe_duration(wav_out)

    (audio_dir / "word_timings.json").unlink(missing_ok=True)

    timings_payload = {
        "slug": slug,
        "branch": "short",
        "variant": use_variant,
        "provider": used_provider,
        "voice": chosen_voice,
        "voice_style": style_key,
        "zero_leading_silence": True,
        "model_degradations": model_degradations,
        "total_duration_sec": round(total_dur, 3),
        "beats": beat_timings,
    }
    paths["timings_json"].write_text(json.dumps(timings_payload, indent=2), encoding="utf-8")

    srt_entries = [(b["start_sec"], b["end_sec"], b["display_text"]) for b in beat_timings]
    _write_srt(srt_entries, paths["srt"])

    update_project_state(
        slug,
        "short_tts",
        "done",
        {
            "variant": use_variant,
            "provider": used_provider,
            "voice": chosen_voice,
            "total_duration_sec": round(total_dur, 2),
            "wav_path": str(wav_out),
            "timings_path": str(paths["timings_json"]),
            "srt_path": str(paths["srt"]),
        },
    )
    run_ctx.progress(100, f"Short voiceover ready ({total_dur:.1f}s via {used_provider})")
    return timings_payload


class _ShortVisualItem(BaseModel):
    beat_id: str
    subject: str
    pose: str
    supporting_layers: str = ""
    motif: str = "custom"
    accent_color: Literal["terracotta", "mustard", "sage green", "charcoal"] = "terracotta"
    distance: Literal["wide", "medium", "close"] = "medium"
    asset_type: Literal["still", "video"] = "still"
    animate_action: str = "no"


class _ShortVisualPlan(BaseModel):
    shots: list[_ShortVisualItem]


def _main_visual_map(slug: str) -> tuple[dict[str, list[dict[str, Any]]], dict[str, dict[str, Any]], Path]:
    pdir = project_dir(slug)
    vis_dir = pdir / "05_visuals"
    by_beat: dict[str, list[dict[str, Any]]] = {}
    by_shot: dict[str, dict[str, Any]] = {}
    flow_path = vis_dir / "flow_shots.json"
    if flow_path.exists():
        try:
            payload = json.loads(flow_path.read_text(encoding="utf-8"))
            for sh in payload.get("shots") or []:
                sid = str(sh.get("shot_id") or "")
                bid = str(sh.get("beat_id") or "")
                if sid:
                    by_shot[sid] = sh
                if bid:
                    by_beat.setdefault(bid, []).append(sh)
        except Exception:
            pass
    return by_beat, by_shot, vis_dir


def _find_asset_in_dir(directory: Path, stem_id: str, asset_type: str) -> Path | None:
    if not directory.exists():
        return None
    exts = (".mp4", ".mov", ".webm") if asset_type == "video" else (".png", ".jpg", ".jpeg", ".webp")
    suffixes = ("_video", "_anim") if asset_type == "video" else ("_still",)
    for suffix in suffixes:
        for ext in exts:
            cand = directory / f"{stem_id}{suffix}{ext}"
            if cand.exists():
                return cand
    # Also allow still fallback even when video requested
    if asset_type == "video":
        for ext in (".png", ".jpg", ".jpeg", ".webp"):
            cand = directory / f"{stem_id}_still{ext}"
            if cand.exists():
                return cand
    return None


def _match_main_reuse_candidate(
    source_beat_id: str,
    motif: str,
    accent: str,
    by_beat: dict[str, list[dict[str, Any]]],
    by_shot: dict[str, dict[str, Any]],
) -> str:
    if source_beat_id and source_beat_id in by_beat:
        cands = by_beat[source_beat_id]
        for sh in cands:
            if sh.get("motif") == motif:
                return str(sh.get("shot_id") or "")
        return str(cands[0].get("shot_id") or "")
    for sid, sh in by_shot.items():
        if motif and motif != "custom" and sh.get("motif") == motif and sh.get("accent_color") == accent:
            return sid
    return ""


def generate_short_flow_pack(
    slug: str,
    theme: str | None = None,
    use_llm: bool = True,
    model: str | None = None,
    variant: str | None = None,
    ctx: RunContext | None = None,
) -> dict[str, Any]:
    """Compile v4 Editorial Vox visual prompts for the Short branch (`SH01`, `SH02`, ...) with smart main-asset reuse."""
    run_ctx = ctx or NOOP_CTX
    run_ctx.progress(8, "Loading Short script & timings for v4 Vox visual planning...")
    script = load_short_script(slug, variant=variant)
    use_variant = variant if variant is not None else (script.variant or None)
    paths = _short_paths(slug, variant=use_variant)
    vis_dir = paths["visuals_dir"]
    vis_dir.mkdir(parents=True, exist_ok=True)

    active_theme, _ = resolve_theme(theme)
    fixed = _style_fixed(active_theme)
    durations: dict[str, float] = {b.beat_id: float(b.duration_est_sec or 6.0) for b in script.beats}
    if paths["timings_json"].exists():
        try:
            tdata = json.loads(paths["timings_json"].read_text(encoding="utf-8"))
            for bt in tdata.get("beats") or []:
                durations[bt["beat_id"]] = float(bt["duration_sec"])
        except Exception:
            pass

    by_beat, by_shot, main_vis_dir = _main_visual_map(slug)
    full_script_low = " ".join(b.narration.lower() for b in script.beats)

    # Expand beats > 9.5s into two quick vertical visual beats (Shorts need snappy ~5-7s visual rhythm)
    segments: list[tuple[ShortBeat, float]] = []
    for b in script.beats:
        dur = max(2.5, float(durations.get(b.beat_id, b.duration_est_sec or 6.0)))
        if dur > 9.5 and len(b.narration.split()) >= 14:
            words = b.narration.split()
            mid = len(words) // 2
            s1_txt = " ".join(words[:mid])
            s2_txt = " ".join(words[mid:])
            b1 = b.model_copy(update={"narration": s1_txt})
            b2 = b.model_copy(update={"narration": s2_txt})
            segments.append((b1, round(dur * 0.5, 2)))
            segments.append((b2, round(dur * 0.5, 2)))
        else:
            segments.append((b, round(dur, 2)))

    llm_items: dict[int, _ShortVisualItem] = {}
    models_used: list[str] = []
    if use_llm:
        try:
            run_ctx.progress(28, "Planning bespoke Short paper cut-out scenes via Gemini...")
            seg_lines = "\n".join(
                f"{idx+1}. beat_id={b.beat_id} role={b.role} dur={dur:.1f}s cue='{b.visual_cue}' text='{b.narration}'"
                for idx, (b, dur) in enumerate(segments)
            )
            models_chain = [model] if model else MODEL_VISUAL_CHAIN
            plan, m_used = generate_structured_with_fallback(
                models=models_chain,
                system_instruction=(
                    "Design literal flat 2D hand-cut paper collage scenes for a 9:16 vertical Paper Philosophy YouTube Short. "
                    "Use ONLY physical paper cutouts, faceless silhouettes, and concrete props matching each beat's narration. "
                    "NEVER include anatomy words (eye/face/hand), camera words (zoom/pan), or filler adverbs (calmly/quietly/stone). "
                    "Final closing shot MUST use accent_color='sage green'. Animate 2 key beats max (`asset_type='video'`), keep others 'still'."
                ),
                prompt=f"Short Title: {script.short_title}\nTheme: {active_theme}\nShots needed ({len(segments)} total, ordered 1..{len(segments)}):\n{seg_lines}",
                schema_cls=_ShortVisualPlan,
                stage="visual",
                ctx=run_ctx,
                progress_pct=55,
            )
            if plan and len(plan.shots) == len(segments):
                for idx, item in enumerate(plan.shots):
                    llm_items[idx] = item
                models_used.append(m_used)
        except JobCancelled:
            raise
        except Exception as exc:
            logger.warning("Short LLM visual planning failed (%s); using deterministic v4 Vox planner.", exc)

    used_counts: dict[str, int] = {}
    used_subjects: set[str] = set()
    used_bank_keys: set[tuple[str, int]] = set()
    prev_motif = ""
    hook_info: tuple[str, str, str, str] | None = None
    shots: list[dict[str, Any]] = []
    total_shots = len(segments)

    run_ctx.progress(72, "Compiling v4 Vox prompts & detecting main asset reuse...")
    for idx, (b, dur) in enumerate(segments):
        shot_id = f"SH{idx + 1:02d}"
        chapter_lbl = f"Short · {b.role.title()}"
        llm_choice = llm_items.get(idx)

        det_motif, det_subj, det_pose, det_acc, det_dist, det_act, det_mtype, det_layers = _select_shot_visual(
            seg_txt=b.narration,
            chapter=chapter_lbl,
            used_counts=used_counts,
            used_subjects=used_subjects,
            used_bank_keys=used_bank_keys,
            prev_motif=prev_motif,
            pos=idx,
            total_shots=total_shots,
            full_script_lower=full_script_low,
            hook_shot_info=hook_info,
        )

        if llm_choice is not None:
            subj = _clean_frag(llm_choice.subject) or det_subj
            pose = _clean_frag(llm_choice.pose) or det_pose
            layers = _clean_frag(llm_choice.supporting_layers) or det_layers
            motif = llm_choice.motif or det_motif
            acc = "sage green" if idx == total_shots - 1 else (llm_choice.accent_color if llm_choice.accent_color in ACCENTS else det_acc)
            dist = llm_choice.distance if llm_choice.distance in ("wide", "medium", "close") else det_dist
            # Keep animation budget tight (~2 animated hero shots in a 60s Short)
            want_anim = llm_choice.asset_type == "video" and llm_choice.animate_action not in ("", "no")
            act = _clean_frag(llm_choice.animate_action) if want_anim else det_act
            mtype: Literal["translate", "rotate"] = "rotate" if ROTATE_VERBS_RE.search(act) else "translate"
        else:
            subj, pose, layers, motif, acc, dist, act, mtype = (
                det_subj,
                det_pose,
                det_layers,
                det_motif,
                "sage green" if idx == total_shots - 1 else det_acc,
                det_dist,
                det_act,
                det_mtype,  # type: ignore[assignment]
            )
            want_anim = idx in (0, max(1, total_shots - 2))

        used_counts[motif] = used_counts.get(motif, 0) + 1
        used_subjects.add(_norm(subj))
        prev_motif = motif
        if idx == 0:
            hook_info = (motif, subj, pose, dist)

        asset_type: Literal["still", "video"] = "video" if want_anim else "still"
        is_callback = idx == total_shots - 1
        bg_tail = _chapter_background_tail(chapter_lbl, acc, fixed, is_callback=is_callback)
        prompt_still = still_prompt(
            subject=subj,
            pose=pose,
            accent=acc,
            distance=dist,
            mode="direct",
            shot_id=shot_id,
            supporting_layers=layers,
            theme=active_theme,
            background_tail=bg_tail,
        )
        prompt_anim = (
            motion_prompt(
                action=act,
                mode="direct",
                shot_id=shot_id,
                motion_type=mtype,
                theme=active_theme,
            )
            if asset_type == "video"
            else "no"
        )
        reuse_main_id = _match_main_reuse_candidate(b.source_beat_id, motif, acc, by_beat, by_shot)
        target_fn = f"{shot_id}_{asset_type}{'.mp4' if asset_type == 'video' else '.png'}"

        # Check current asset presence (dedicated Short first, then smart main reuse)
        local_asset = _find_asset_in_dir(vis_dir, shot_id, asset_type)
        main_asset = _find_asset_in_dir(main_vis_dir, reuse_main_id, asset_type) if reuse_main_id else None
        if local_asset:
            asset_status = "short_uploaded"
        elif main_asset:
            asset_status = f"reused_main:{reuse_main_id}"
        else:
            asset_status = "pending"

        shots.append(
            {
                "shot_id": shot_id,
                "beat_id": b.beat_id,
                "role": b.role,
                "source_beat_id": b.source_beat_id,
                "chapter": chapter_lbl,
                "hold_sec": max(2, int(round(dur))),
                "duration_sec": round(dur, 3),
                "motif": motif,
                "accent_color": acc,
                "distance": dist,
                "subject": subj,
                "pose": pose,
                "supporting_layers": layers,
                "script_line": b.narration,
                "on_screen_text": b.on_screen_text,
                "asset_type": asset_type,
                "target_filename": target_fn,
                "still_prompt": prompt_still,
                "animate_prompt": prompt_anim or "no",
                "motion_type": mtype if asset_type == "video" else "none",
                "reuse_main_shot_id": reuse_main_id,
                "asset_status": asset_status,
                "theme": active_theme,
            }
        )

    available_themes = {
        tid: {"label": str(cfg.get("label") or tid), "description": str(cfg.get("description") or "")}
        for tid, cfg in get_available_themes().items()
    }
    style_bakeoff = build_style_bakeoff(shots[0], active_theme) if shots else []

    payload = {
        "slug": slug,
        "branch": "short",
        "short_title": script.short_title,
        "theme": active_theme,
        "available_themes": available_themes,
        "style_bakeoff": style_bakeoff,
        "models_used": models_used or ["deterministic-vox-v4"],
        "shot_count": len(shots),
        "total_duration_sec": round(sum(s["duration_sec"] for s in shots), 2),
        "shots": shots,
    }
    paths["flow_json"].write_text(json.dumps(payload, indent=2), encoding="utf-8")

    with paths["flow_csv"].open("w", newline="", encoding="utf-8") as f:
        fields = [
            "shot_id", "beat_id", "role", "source_beat_id", "target_filename",
            "asset_type", "duration_sec", "motif", "accent_color", "distance",
            "reuse_main_shot_id", "script_line", "still_prompt", "animate_prompt", "theme",
        ]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for sh in shots:
            writer.writerow({k: sh.get(k, "") for k in fields})

    md_lines = [
        f"# Short Visual Shot Sheet — {script.short_title}",
        "",
        f"- **Theme:** `{active_theme}`",
        f"- **Shots:** {len(shots)} ({sum(s['duration_sec'] for s in shots):.1f}s total)",
        "",
        "> Tip: Upload bespoke `9:16` assets to `short/03_visuals/SH01_still.png` etc., or leave empty to smart-reuse the linked main essay asset (`reuse_main_shot_id`).",
        "",
    ]
    for sh in shots:
        reuse_lbl = f" | Reuse Main: `{sh['reuse_main_shot_id']}`" if sh["reuse_main_shot_id"] else ""
        md_lines.extend(
            [
                f"## {sh['shot_id']} ({sh['beat_id']} · {sh['role']}) — {sh['duration_sec']:.1f}s [{sh['asset_type'].upper()}]{reuse_lbl}",
                f"- **Line:** {sh['script_line']}",
                f"- **Target File:** `{sh['target_filename']}`",
                f"- **STILL Prompt:** `{sh['still_prompt']}`",
                f"- **ANIMATE Prompt:** `{sh['animate_prompt']}`",
                "",
            ]
        )
    paths["flow_md"].write_text("\n".join(md_lines), encoding="utf-8")

    update_project_state(
        slug,
        "short_visuals",
        "done",
        {
            "flow_json": str(paths["flow_json"]),
            "flow_csv": str(paths["flow_csv"]),
            "flow_md": str(paths["flow_md"]),
            "shot_count": len(shots),
            "theme": active_theme,
        },
    )
    run_ctx.progress(100, f"Compiled {len(shots)} Short visual prompts ({active_theme})")
    return payload


def _resolve_short_render_timeline(
    slug: str,
    preview_placeholders: bool,
    render_dir: Path,
    variant: str | None = None,
) -> tuple[ShortScript, dict[str, Any], list[dict[str, Any]], int, bool]:
    """Return (short_script, timings, resolved_shots, used_placeholders_count, using_reused_main)."""
    paths = _short_paths(slug, variant=variant)
    script = load_short_script(slug, variant=variant)
    if not paths["timings_json"].exists() or not paths["narration_wav"].exists():
        raise FileNotFoundError(f"Missing Short TTS files in {paths['audio_dir']}. Run Short TTS first.")
    timings = json.loads(paths["timings_json"].read_text(encoding="utf-8"))

    # Auto-generate short_flow_shots.json deterministically if user went straight from TTS -> Assemble
    if not paths["flow_json"].exists():
        generate_short_flow_pack(slug, use_llm=False, variant=variant)

    flow_payload = json.loads(paths["flow_json"].read_text(encoding="utf-8"))
    raw_shots: list[dict[str, Any]] = list(flow_payload.get("shots") or [])
    vis_dir = paths["visuals_dir"]
    main_vis_dir = project_dir(slug) / "05_visuals"

    # Re-align shot start/end cleanly against exact Short audio duration
    total_audio_dur = max(0.5, float(timings.get("total_duration_sec") or probe_duration(paths["narration_wav"])))
    raw_sum = sum(max(0.5, float(sh.get("duration_sec") or sh.get("hold_sec") or 4.0)) for sh in raw_shots) or total_audio_dur
    scale = total_audio_dur / raw_sum

    cursor = 0.0
    placeholders_dir = render_dir / "_placeholders"
    resolved_shots: list[dict[str, Any]] = []
    placeholders_used = 0
    reused_used = False

    for idx, sh in enumerate(raw_shots):
        shot_id = sh["shot_id"]
        asset_type = sh.get("asset_type", "still")
        dur = max(0.5, float(sh.get("duration_sec") or sh.get("hold_sec") or 4.0) * scale)
        if idx == len(raw_shots) - 1:
            dur = max(0.5, total_audio_dur - cursor)

        asset_path = _find_asset_in_dir(vis_dir, shot_id, asset_type)
        resolved_type = "video" if (asset_path and asset_path.suffix.lower() in (".mp4", ".mov", ".webm")) else "still"
        source_kind = "short"

        if asset_path is None and sh.get("reuse_main_shot_id"):
            main_cand = _find_asset_in_dir(main_vis_dir, sh["reuse_main_shot_id"], asset_type)
            if main_cand is not None:
                asset_path = main_cand
                resolved_type = "video" if main_cand.suffix.lower() in (".mp4", ".mov", ".webm") else "still"
                source_kind = "reused_main"
                reused_used = True

        if asset_path is None and sh.get("source_beat_id"):
            beat_cand = _find_asset_in_dir(main_vis_dir, sh["source_beat_id"], asset_type)
            if beat_cand is not None:
                asset_path = beat_cand
                resolved_type = "video" if beat_cand.suffix.lower() in (".mp4", ".mov", ".webm") else "still"
                source_kind = "reused_main"
                reused_used = True

        if asset_path is None:
            if not preview_placeholders:
                raise FileNotFoundError(
                    f"Missing visual for {shot_id} ({sh.get('target_filename')}). "
                    f"Upload to {vis_dir}, map reuse_main_shot_id in 05_visuals, or pass preview_placeholders=True."
                )
            placeholders_dir.mkdir(parents=True, exist_ok=True)
            asset_path = render_placeholder_card(
                output_path=placeholders_dir / f"{shot_id}_placeholder.png",
                beat_id=shot_id,
                chapter=sh.get("chapter", f"Short · {sh.get('role', 'beat')}"),
                subject=sh.get("script_line") or sh.get("subject", ""),
                asset_type=asset_type,
                width=1080,
                height=1920,
            )
            resolved_type = "still"
            source_kind = "placeholder"
            placeholders_used += 1

        resolved_shots.append(
            {
                **sh,
                "start": round(cursor, 3),
                "end": round(cursor + dur, 3),
                "duration": round(dur, 3),
                "asset_path": asset_path,
                "resolved_type": resolved_type,
                "source_kind": source_kind,
                "motion": sh.get("animate_prompt", ""),
            }
        )
        cursor += dur

    return script, timings, resolved_shots, placeholders_used, reused_used


def _render_segment_9x16(
    asset_path: Path,
    asset_type: str,
    duration_sec: float,
    grain_path: Path,
    out_mp4: Path,
    fps: int = 24,
    ctx: RunContext | None = None,
    quality: str = "standard",
) -> None:
    """Render one vertical 1080x1920 editorial segment with square framed card, motion, header, and paper grain."""
    dur = max(0.5, duration_sec)
    enc_args = h264_encoder_args(quality=quality)
    if asset_type == "still":
        total_frames = max(12, int(round(dur * fps)))
        vf = (
            f"[0:v]scale=1080:1080:force_original_aspect_ratio=increase,"
            f"crop=1080:1080,"
            f"zoompan=z='min(zoom+0.0007,1.10)':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':"
            f"d={total_frames}:s=992x992:fps={fps},pad=1080:1920:44:436:#F5EFE6[base];"
            f"[1:v]scale=1080:1920,format=rgba[grain];"
            f"[base][grain]overlay=0:0:format=auto:shortest=0:repeatlast=1,format=yuv420p[v]"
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
                *enc_args,
                "-r",
                str(fps),
                str(out_mp4),
            ],
            ctx=ctx,
        )
    else:
        vf = (
            f"[0:v]scale=992:992:force_original_aspect_ratio=increase,"
            f"crop=992:992,fps={fps},tpad=stop_mode=clone:stop_duration=30,"
            f"pad=1080:1920:44:436:#F5EFE6[base];"
            f"[1:v]scale=1080:1920,format=rgba[grain];"
            f"[base][grain]overlay=0:0:format=auto:shortest=0:repeatlast=1,format=yuv420p[v]"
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
                str(out_mp4),
            ],
            ctx=ctx,
        )


setattr(_render_segment_9x16, "_is_builtin_renderer", True)


def _assemble_short_ffmpeg(
    slug: str,
    script: ShortScript,
    resolved_shots: list[dict[str, Any]],
    fps: int,
    duck_db: float,
    captions: bool,
    ctx: RunContext,
    quality: str = "standard",
    variant: str | None = None,
) -> Path:
    use_variant = variant if variant is not None else (script.variant or None)
    paths = _short_paths(slug, variant=use_variant)
    render_dir = paths["render_dir"]
    seg_dir = render_dir / "segments"
    seg_dir.mkdir(parents=True, exist_ok=True)
    ensure_paper_grain_overlay()
    style_cfg = load_style_bible()
    grain_path = render_editorial_short_frame(
        render_dir / "_short_editorial_frame.png",
        short_title=script.short_title,
        palette=style_cfg.get("palette"),
    )

    encoder = detect_h264_encoder()
    use_cache = bool(getattr(_render_segment_9x16, "_is_builtin_renderer", False))
    supports_quality = "quality" in inspect.signature(_render_segment_9x16).parameters
    cache_path = seg_dir / "_cache.json"
    cache_map: dict[str, str] = {}
    if use_cache and cache_path.exists():
        try:
            loaded = json.loads(cache_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                cache_map = {str(k): str(v) for k, v in loaded.items()}
        except Exception:
            cache_map = {}

    tasks: list[dict[str, Any]] = []
    for idx, sh in enumerate(resolved_shots):
        shot_key = f"{idx + 1:03d}_{sh['shot_id']}"
        seg_mp4 = seg_dir / f"{shot_key}.mp4"
        asset_p = Path(sh["asset_path"])
        ckey = segment_cache_key(
            asset_p,
            sh["resolved_type"],
            float(sh["duration"]),
            fps,
            grain_path,
            "1080x1920",
            encoder,
            quality=quality,
        )
        is_cached = (
            use_cache
            and seg_mp4.exists()
            and seg_mp4.stat().st_size > 1024
            and cache_map.get(shot_key) == ckey
        )
        tasks.append(
            {
                "key": shot_key,
                "shot_id": sh["shot_id"],
                "asset": asset_p,
                "resolved_type": sh["resolved_type"],
                "duration": float(sh["duration"]),
                "seg_mp4": seg_mp4,
                "ckey": ckey,
                "cached": is_cached,
            }
        )

    seg_files = [t["seg_mp4"] for t in tasks]
    to_render = [t for t in tasks if not t["cached"]]
    cached_count = len(tasks) - len(to_render)
    total_to_render = len(to_render)

    if to_render:
        workers = min(default_ffmpeg_workers(), max(1, total_to_render))
        progress_lock = threading.Lock()
        completed = 0

        def _render_one(t: dict[str, Any]) -> None:
            nonlocal completed
            ctx.check_cancelled()
            kwargs: dict[str, Any] = {
                "asset_path": t["asset"],
                "asset_type": t["resolved_type"],
                "duration_sec": t["duration"],
                "grain_path": grain_path,
                "out_mp4": t["seg_mp4"],
                "fps": fps,
                "ctx": ctx,
            }
            if supports_quality:
                kwargs["quality"] = quality
            _render_segment_9x16(**kwargs)
            with progress_lock:
                completed += 1
                cache_map[t["key"]] = t["ckey"]
                pct = 12.0 + 58.0 * (completed / max(1, total_to_render))
                ctx.progress(
                    pct,
                    f"Rendered Short 9:16 segment {completed}/{total_to_render} ({t['shot_id']}) via {encoder}"
                    + (f" ({cached_count} cached)" if cached_count else ""),
                )

        if workers <= 1:
            for t in to_render:
                _render_one(t)
        else:
            with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
                futures = [pool.submit(_render_one, t) for t in to_render]
                for fut in concurrent.futures.as_completed(futures):
                    fut.result()
    else:
        ctx.progress(70, f"Reused all {cached_count} cached Short 9:16 segments...")

    if use_cache:
        cache_path.write_text(json.dumps(cache_map, indent=2), encoding="utf-8")

    ctx.progress(74, "Concatenating vertical Short segments & muxing narration audio...")
    video_only = render_dir / "_short_video_only.mp4"
    list_file = render_dir / "_short_concat.txt"
    list_file.write_text("\n".join(f"file '{p.resolve().as_posix()}'" for p in seg_files), encoding="utf-8")
    run_ffmpeg(["-f", "concat", "-safe", "0", "-i", str(list_file), "-c", "copy", str(video_only)], ctx=ctx)
    list_file.unlink(missing_ok=True)

    muxed = render_dir / "_short_muxed.mp4"
    bgm = resolve_bg_music(slug, branch="short")
    total_dur = probe_duration(video_only)
    narr_wav = paths["narration_wav"]

    if bgm:
        af = (
            f"[1:a]aresample=48000[narr];"
            f"[2:a]aresample=48000,volume={duck_db}dB[bgm];"
            f"[narr][bgm]amix=inputs=2:duration=first:dropout_transition=2[a]"
        )
        run_ffmpeg(
            [
                "-i", str(video_only),
                "-i", str(narr_wav),
                "-stream_loop", "-1", "-i", str(bgm),
                "-filter_complex", af,
                "-map", "0:v", "-map", "[a]",
                "-t", f"{total_dur:.3f}",
                "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart",
                str(muxed),
            ],
            ctx=ctx,
        )
    else:
        run_ffmpeg(
            [
                "-i", str(video_only),
                "-i", str(narr_wav),
                "-map", "0:v", "-map", "1:a",
                "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-shortest", "-movflags", "+faststart",
                str(muxed),
            ],
            ctx=ctx,
        )
    video_only.unlink(missing_ok=True)

    short_mp4 = paths["short_mp4"]
    if captions:
        from .captions import build_tiktok_ass, load_caption_pages

        timings_data: dict[str, Any] = {}
        if paths["timings_json"].exists():
            timings_data = json.loads(paths["timings_json"].read_text(encoding="utf-8"))
        cap_pages = (
            load_caption_pages(
                paths["audio_dir"],
                timings_data.get("beats", []),
                max_words=3,
                auto_transcribe=False,
                wav_filename="short_narration.wav",
            )
            if timings_data.get("beats")
            else []
        )
        if cap_pages:
            ctx.progress(88, "Burning TikTok word-highlighted captions onto 9:16 Short...")
            style_cfg = load_style_bible()
            ass_file = render_dir / "short_captions.ass"
            ass_file.write_text(
                build_tiktok_ass(cap_pages, 1080, 1920, style_cfg.get("palette")),
                encoding="utf-8",
            )
            ass_esc = escape_ffmpeg_filter_path(ass_file)
            run_ffmpeg(
                [
                    "-i", str(muxed),
                    "-vf", f"ass='{ass_esc}'",
                    *h264_encoder_args(quality=quality), "-c:a", "copy",
                    "-movflags", "+faststart",
                    str(short_mp4),
                ],
                ctx=ctx,
            )
            muxed.unlink(missing_ok=True)
            return short_mp4
    if captions and paths["srt"].exists() and paths["srt"].read_text(encoding="utf-8").strip():
        ctx.progress(88, "Burning Paper Philosophy vertical captions onto 9:16 Short...")
        srt_esc = escape_ffmpeg_filter_path(paths["srt"])
        sub_style = (
            "Fontname=Arial,FontSize=14,PrimaryColour=&H00F5EFE6,OutlineColour=&H00232323,"
            "BackColour=&HC0232323,BorderStyle=3,Outline=2,Shadow=0,Alignment=2,MarginV=55"
        )
        run_ffmpeg(
            [
                "-i", str(muxed),
                "-vf", f"subtitles='{srt_esc}':force_style='{sub_style}'",
                *h264_encoder_args(quality=quality), "-c:a", "copy",
                "-movflags", "+faststart",
                str(short_mp4),
            ],
            ctx=ctx,
        )
        muxed.unlink(missing_ok=True)
    else:
        muxed.replace(short_mp4)

    return short_mp4


def prepare_hyperframes_short_branch(
    slug: str,
    preview_placeholders: bool = False,
    captions: bool = True,
    auto_transcribe: bool = False,
    fps: int | None = None,
    quality: str = "standard",
    variant: str | None = None,
    ctx: RunContext | None = None,
) -> dict[str, Any]:
    """Build standalone HyperFrames 9:16 composition under short/[variant/]04_render/hyperframes_short/."""
    run_ctx = ctx or NOOP_CTX
    t0 = time.monotonic()
    paths = _short_paths(slug, variant=variant)
    hf_dir = paths["hf_short_dir"]
    hf_dir.mkdir(parents=True, exist_ok=True)
    assets_dir = hf_dir / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)

    style = load_style_bible()
    used_fps = int(fps) if fps and int(fps) > 0 else int(style["assembly"]["fps"])
    duck_db = float(style["assembly"]["music_duck_db"])
    palette = dict(style.get("palette") or {})

    script, timings, resolved_shots, placeholders_used, reused_used = _resolve_short_render_timeline(
        slug=slug,
        preview_placeholders=preview_placeholders,
        render_dir=paths["render_dir"],
        variant=variant,
    )

    staged_shots: list[dict[str, Any]] = []
    for sh in resolved_shots:
        src_p = Path(sh["asset_path"])
        staged_name = f"{sh['shot_id']}_{sh['resolved_type']}{src_p.suffix.lower()}"
        _stage_file(src_p, assets_dir / staged_name)
        rel = f"./assets/{staged_name}"
        staged_shots.append(
            {
                **sh,
                "media_rel": rel,
                "media_kind": sh["resolved_type"],
                "asset_rel": rel,
                "asset_type": sh["resolved_type"],
                "crossfade": True,
            }
        )

    _stage_file(paths["narration_wav"], assets_dir / "short_narration.wav")
    narr_rel = "./assets/short_narration.wav"
    short_dur = max(0.5, float(timings.get("total_duration_sec") or probe_duration(paths["narration_wav"])))
    bgm_src = resolve_bg_music(slug, branch="short")
    bgm_rel = ""
    if bgm_src:
        prepare_looped_bgm(bgm_src, short_dur, assets_dir / "bgm.mp3", ctx=run_ctx)
        bgm_rel = "./assets/bgm.mp3"
    srt_entries = (
        _parse_srt_entries(paths["srt"].read_text(encoding="utf-8"))
        if (captions and paths["srt"].exists())
        else []
    )
    cap_pages = (
        load_caption_pages(
            paths["audio_dir"],
            timings.get("beats", []),
            max_words=3,
            auto_transcribe=auto_transcribe,
            wav_filename="short_narration.wav",
        )
        if captions
        else None
    )

    html_str = build_hyperframes_short(
        short_title=script.short_title,
        timeline_shots=staged_shots,
        short_start=0.0,
        short_dur=short_dur,
        srt_entries=srt_entries,
        palette=palette,
        fps=used_fps,
        caption_pages=cap_pages,
        audio_rel=narr_rel,
        has_bgm=bool(bgm_rel),
        bgm_rel=bgm_rel or "./assets/bgm.mp3",
        duck_db=duck_db,
    )
    comp_path = hf_dir / "index.html"
    comp_path.write_text(html_str, encoding="utf-8")
    from .hyperframes_render import _hf_visual_fingerprint

    return {
        "hf_short_dir": hf_dir,
        "comp_path": comp_path,
        "fps": used_fps,
        "duration_sec": short_dur,
        "placeholders_used": placeholders_used,
        "reused_used": reused_used,
        "visual_fingerprint": _hf_visual_fingerprint(html_str, assets_dir, used_fps, quality),
        "narration_wav": paths["narration_wav"],
        "bgm_path": bgm_src,
        "duck_db": duck_db,
    }


def assemble_short_branch(
    slug: str,
    preview_placeholders: bool = False,
    engine: str = "ffmpeg",
    captions: bool = True,
    fps: int | None = None,
    quality: str = "standard",
    mirror_to_main_render: bool = True,
    variant: str | None = None,
    ctx: RunContext | None = None,
) -> dict[str, Any]:
    """Assemble standalone 9:16 Short under short/[variant/]04_render/short_9x16.mp4 and mirror to 06_render/short_9x16.mp4."""
    run_ctx = ctx or NOOP_CTX
    t0 = time.monotonic()
    paths = _short_paths(slug, variant=variant)
    paths["render_dir"].mkdir(parents=True, exist_ok=True)
    style = load_style_bible()
    used_fps = int(fps) if fps and int(fps) > 0 else int(style["assembly"]["fps"])
    duck_db = float(style["assembly"]["music_duck_db"])
    used_quality = quality if quality in {"draft", "standard", "high"} else "standard"

    if engine == "hyperframes":
        from .hyperframes_render import _fast_remux_audio_only

        used_workers = default_hyperframes_workers()
        run_ctx.progress(12, "Preparing HyperFrames 9:16 Short branch composition...")
        prep = prepare_hyperframes_short_branch(
            slug,
            preview_placeholders=preview_placeholders,
            captions=captions,
            auto_transcribe=captions,
            fps=used_fps,
            quality=used_quality,
            variant=variant,
            ctx=run_ctx,
        )
        hf_dir: Path = prep["hf_short_dir"]
        cache_dir = ROOT_DIR / ".hf-cache"
        cache_dir.mkdir(parents=True, exist_ok=True)
        short_mp4 = paths["short_mp4"]
        hf_cache_path = paths["render_dir"] / "_hf_visual_cache.json"
        hf_cache: dict[str, str] = {}
        if hf_cache_path.exists():
            try:
                loaded_cache = json.loads(hf_cache_path.read_text(encoding="utf-8"))
                if isinstance(loaded_cache, dict):
                    hf_cache = {str(k): str(v) for k, v in loaded_cache.items()}
            except Exception:
                hf_cache = {}
        short_fp = str(prep.get("visual_fingerprint") or "")
        if (
            short_fp
            and short_mp4.exists()
            and short_mp4.stat().st_size > 1024
            and hf_cache.get("short_9x16") == short_fp
        ):
            run_ctx.progress(55, "Short visuals unchanged — fast-remixing narration & music...")
            _fast_remux_audio_only(
                short_mp4,
                prep["narration_wav"],
                prep.get("bgm_path"),
                float(prep.get("duck_db", -12.0)),
                short_mp4,
                ctx=run_ctx,
            )
        else:
            run_ctx.progress(40, f"Rendering standalone 9:16 Short via HyperFrames ({used_workers}w, {used_quality})...")
            _run_hf_render(
                [
                    ".",
                    "-c",
                    "index.html",
                    "-o",
                    str(short_mp4),
                    "--fps",
                    str(prep["fps"]),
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
            if short_fp:
                hf_cache["short_9x16"] = short_fp
                hf_cache_path.write_text(json.dumps(hf_cache, indent=2), encoding="utf-8")
        placeholders_used = prep["placeholders_used"]
        reused_used = prep["reused_used"]
    else:
        run_ctx.progress(6, "Resolving Short script, timings, and visuals...")
        script, _, resolved_shots, placeholders_used, reused_used = _resolve_short_render_timeline(
            slug=slug,
            preview_placeholders=preview_placeholders,
            render_dir=paths["render_dir"],
            variant=variant,
        )
        short_mp4 = _assemble_short_ffmpeg(
            slug=slug,
            script=script,
            resolved_shots=resolved_shots,
            fps=used_fps,
            duck_db=duck_db,
            captions=captions,
            ctx=run_ctx,
            quality=used_quality,
            variant=variant,
        )

    mirrored_path = ""
    if mirror_to_main_render:
        main_render = project_dir(slug) / "06_render"
        main_render.mkdir(parents=True, exist_ok=True)
        dest = main_render / "short_9x16.mp4"
        shutil.copy2(short_mp4, dest)
        mirrored_path = str(dest)

    dur_sec = round(probe_duration(short_mp4), 2)
    render_time_sec = round(time.monotonic() - t0, 2)
    update_project_state(
        slug,
        "short_assemble",
        "done",
        {
            "engine": engine,
            "quality": used_quality,
            "short_9x16": str(short_mp4),
            "mirrored_short_9x16": mirrored_path,
            "duration_sec": dur_sec,
            "render_time_sec": render_time_sec,
            "preview_placeholders": placeholders_used > 0,
            "placeholders_used": placeholders_used,
            "reused_main_assets": reused_used,
        },
    )
    run_ctx.progress(100, f"Assembled standalone 9:16 Short ({dur_sec}s via {engine}) in {render_time_sec:.1f}s")
    return {
        "slug": slug,
        "branch": "short",
        "engine": engine,
        "short_9x16": str(short_mp4),
        "mirrored_short_9x16": mirrored_path,
        "duration_9x16_sec": dur_sec,
        "render_time_sec": render_time_sec,
        "placeholders_used": placeholders_used,
        "reused_main_assets": reused_used,
    }



class _ShortSuiteDraft(BaseModel):
    paradox: _LLMShortDraft
    experiment: _LLMShortDraft
    habit: _LLMShortDraft


def extract_verified_claims_context(slug: str, main_script: ExpandedScript) -> list[dict[str, str]]:
    """Return ONLY verified claims from 03_factcheck/factcheck_report.json and verified_script.json."""
    fc_path = project_dir(slug) / "03_factcheck" / "factcheck_report.json"
    verified_claims: list[dict[str, str]] = []
    if fc_path.exists():
        try:
            fc_data = json.loads(fc_path.read_text(encoding="utf-8"))
            for c in fc_data.get("claims") or fc_data.get("results") or []:
                verdict = str(c.get("verdict") or c.get("status") or "").upper()
                fixed = bool(c.get("fixed", False))
                if verdict == "VERIFIED" or fixed:
                    verified_claims.append(
                        {
                            "beat_id": str(c.get("beat_id") or ""),
                            "claim": str(c.get("claim_text") or c.get("claim") or ""),
                            "verdict": verdict or "VERIFIED",
                            "correction": str(c.get("suggested_correction") or ""),
                        }
                    )
        except Exception:
            pass
    if not verified_claims:
        for v in getattr(main_script, "verify_list", []) or []:
            if getattr(v, "confidence", "") == "high":
                verified_claims.append(
                    {
                        "beat_id": main_script.beats[0].beat_id if main_script.beats else "B01",
                        "claim": v.claim,
                        "verdict": "VERIFIED",
                        "correction": "",
                    }
                )
    return verified_claims


def hook_token_similarity(text_a: str, text_b: str) -> float:
    """Compute non-stopword Jaccard token similarity between two hook texts."""
    toks_a = {w for w in re.findall(r"[a-z0-9]+", (text_a or "").lower()) if w not in _STOPWORDS and len(w) > 2}
    toks_b = {w for w in re.findall(r"[a-z0-9]+", (text_b or "").lower()) if w not in _STOPWORDS and len(w) > 2}
    if not toks_a or not toks_b:
        return 0.0
    return round(len(toks_a & toks_b) / len(toks_a | toks_b), 4)


def check_short_hook_diversity(
    hooks_by_variant: dict[str, str],
    long_hook: str = "",
    ceiling: float = SHORT_SIMILARITY_CEILING,
) -> dict[str, Any]:
    """Check pairwise hook token similarity across all 3 Shorts and against the long-form hook."""
    pairs: dict[str, float] = {}
    violations: list[dict[str, Any]] = []
    keys = list(hooks_by_variant.keys())
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            k1, k2 = keys[i], keys[j]
            sim = hook_token_similarity(hooks_by_variant[k1], hooks_by_variant[k2])
            pair_name = f"{k1}_vs_{k2}"
            pairs[pair_name] = sim
            if sim > ceiling:
                violations.append({"pair": pair_name, "similarity": sim, "ceiling": ceiling})
    if long_hook.strip():
        for k in keys:
            sim = hook_token_similarity(hooks_by_variant[k], long_hook)
            pair_name = f"{k}_vs_long_hook"
            pairs[pair_name] = sim
            if sim > ceiling:
                violations.append({"pair": pair_name, "similarity": sim, "ceiling": ceiling})
    max_sim = max(pairs.values()) if pairs else 0.0
    return {
        "ok": len(violations) == 0,
        "ceiling": ceiling,
        "max_similarity": max_sim,
        "pairs": pairs,
        "violations": violations,
    }


def _distinct_hook_opener(variant: str, base_text: str, main_script: ExpandedScript) -> str:
    """Create a guaranteed-distinct frame-1 hook sentence for a Short variant when LLM collides."""
    clean_base = _first_clean_sentence(base_text, max_words=18).rstrip(".!?")
    if variant == "paradox":
        return f"Here is the unsettling contradiction behind {clean_base.lower()}."
    if variant == "experiment":
        return f"Test results expose a sharp numerical reality: {clean_base}"
    return f"Next time a tense room goes quiet, try one simple shift instead."


def _build_deterministic_variant_short(
    slug: str,
    variant: ShortVariant,
    main_script: ExpandedScript,
    verified_claims: list[dict[str, str]],
) -> ShortScript:
    """Build a deterministic 30-40s (~75-95w) standalone Short for one of the 3 Sprint 1 slots."""
    slot_id = SHORT_SLOT_IDS[variant]
    hook_type = SHORT_HOOK_TYPES[variant]
    beats_src = main_script.beats
    n = len(beats_src)
    main_sha = _script_sha(main_script)

    def _pick(idx: int) -> Any:
        return beats_src[max(0, min(n - 1, idx))]

    if variant == "paradox":
        hook_b = _pick(min(1, n - 1))
        hist_b = _pick(max(1, n // 4))
        twist_b = _pick(max(1, n // 2))
        loop_b = _pick(n - 1)
        raw_beats = [
            ShortBeat(
                beat_id="SHB01",
                role="hook",
                source_beat_id=hook_b.beat_id,
                narration=f"Why do smart, careful people stay silent when they know the room is wrong?",
                visual_cue=getattr(hook_b, "subject", "") or "Unsettling contrast cutout",
                on_screen_text="THE SILENT PARADOX",
            ),
            ShortBeat(
                beat_id="SHB02",
                role="setup",
                source_beat_id=hist_b.beat_id,
                narration=_first_clean_sentence(hist_b.narration, max_words=22),
                visual_cue=getattr(hist_b, "subject", "") or "Historical contrast scene",
                on_screen_text="HISTORICAL CONTRAST",
            ),
            ShortBeat(
                beat_id="SHB03",
                role="twist",
                source_beat_id=twist_b.beat_id,
                narration=_first_clean_sentence(twist_b.narration, max_words=22),
                visual_cue=getattr(twist_b, "subject", "") or "Turning point",
                on_screen_text="THE REAL MECHANISM",
            ),
            ShortBeat(
                beat_id="SHB04",
                role="cta",
                source_beat_id=loop_b.beat_id,
                narration="One person speaking up breaks the spell — and the full essay shows exactly how that happens.",
                visual_cue=getattr(loop_b, "subject", "") or "Open loop payoff",
                on_screen_text="FULL ESSAY LINKED",
            ),
        ]
        title = f"{main_script.short_title or main_script.working_title} (Paradox)"
        angle = "Unsettling claim + historical contrast + open loop"
    elif variant == "experiment":
        stat_b = next(
            (b for b in beats_src if len(re.findall(r"\b\d+(?:\.\d+)?%?", b.narration)) >= 1),
            _pick(max(1, n // 2)),
        )
        proof_b = _pick(max(1, (2 * n) // 3))
        claim_text = verified_claims[0]["claim"] if verified_claims else _first_clean_sentence(stat_b.narration, max_words=20)
        raw_beats = [
            ShortBeat(
                beat_id="SHB01",
                role="hook",
                source_beat_id=stat_b.beat_id,
                narration="Most people think independent minds hold firm, until laboratory numbers reveal how fast a group bends judgment.",
                visual_cue=getattr(stat_b, "subject", "") or "Data comparison card",
                on_screen_text="THE DATA SHOCK",
            ),
            ShortBeat(
                beat_id="SHB02",
                role="proof",
                source_beat_id=stat_b.beat_id,
                narration=_first_clean_sentence(claim_text, max_words=24),
                visual_cue="Experimental line test chart",
                on_screen_text="VERIFIED RESULT",
            ),
            ShortBeat(
                beat_id="SHB03",
                role="twist",
                source_beat_id=proof_b.beat_id,
                narration=_first_clean_sentence(proof_b.narration, max_words=22),
                visual_cue=getattr(proof_b, "subject", "") or "Myth debunked",
                on_screen_text="MYTH DEBUNKED",
            ),
            ShortBeat(
                beat_id="SHB04",
                role="payoff",
                source_beat_id=proof_b.beat_id,
                narration="The chart proves pressure works through silence, not force, and drops the moment one ally agrees.",
                visual_cue="Single dissenting marker",
                on_screen_text="ONE ALLY BREAKS IT",
            ),
        ]
        title = f"The Experiment That Disproves Group Consensus"
        angle = "Single shocking verified stat + visual data proof"
    else:  # habit
        tool_b = next(
            (b for b in beats_src if "tool" in b.chapter.lower() or "habit" in b.chapter.lower()),
            _pick(max(1, n - 2)),
        )
        end_b = _pick(n - 1)
        raw_beats = [
            ShortBeat(
                beat_id="SHB01",
                role="hook",
                source_beat_id=tool_b.beat_id,
                narration="Every awkward meeting has a five-second pause where nobody wants to sound difficult.",
                visual_cue=getattr(tool_b, "subject", "") or "Modern meeting cutout",
                on_screen_text="5-SECOND PAUSE",
            ),
            ShortBeat(
                beat_id="SHB02",
                role="setup",
                source_beat_id=tool_b.beat_id,
                narration=_first_clean_sentence(tool_b.narration, max_words=22),
                visual_cue="Two chairs facing table",
                on_screen_text="BREAK UNANIMITY",
            ),
            ShortBeat(
                beat_id="SHB03",
                role="payoff",
                source_beat_id=tool_b.beat_id,
                narration="Ask one calm clarifying question out loud before the room votes, because one voice breaks unanimous silence.",
                visual_cue="Single speech marker cutout",
                on_screen_text="ONE SENTENCE HABIT",
            ),
            ShortBeat(
                beat_id="SHB04",
                role="cta",
                source_beat_id=end_b.beat_id,
                narration="And that single question changes what happens in...",
                visual_cue=getattr(end_b, "subject", "") or "Loop transition",
                on_screen_text="LOOP TO START",
            ),
        ]
        title = f"One Sentence Habit To Break Group Silence"
        angle = "Relatable modern scenario + exact 1-sentence habit + loopable ending"

    return _normalize_short_script(
        slug,
        ShortScript(
            slug=slug,
            variant=variant,
            slot_id=slot_id,
            hook_type=hook_type,
            short_title=title,
            hook_angle=angle,
            source_script_sha256=main_sha,
            target_duration_sec=35,
            closing_cta="Full breakdown on Paper Philosophy." if variant != "habit" else "",
            hashtags=["#Shorts", "#Philosophy", "#PaperPhilosophy"],
            source_citations_used=[vc["claim"] for vc in verified_claims[:4] if vc.get("claim")],
            beats=raw_beats,
        ),
        main_sha=main_sha,
    )


def generate_short_suite_scripts(
    slug: str,
    use_llm: bool = True,
    require_verified: bool = True,
    ctx: RunContext | None = None,
) -> dict[str, Any]:
    """Autonomously generate 3 distinct 30-40s Shorts (paradox, experiment, habit) from verified_script.json."""
    run_ctx = ctx or NOOP_CTX
    run_ctx.progress(10, "Loading verified script & claims for 3-Short suite...")
    main_script, script_path = _load_main_script(slug, require_verified=require_verified)
    main_sha = _script_sha(main_script)
    verified_claims = extract_verified_claims_context(slug, main_script)
    long_hook = (main_script.beats[0].display_text or main_script.beats[0].narration) if main_script.beats else ""

    drafts_by_variant: dict[str, ShortScript] = {}
    model_used = "deterministic-suite"

    if use_llm:
        try:
            run_ctx.progress(30, "Drafting 3 distinct 30-40s Shorts (paradox, experiment, habit)...")
            beats_dump = "\n".join(
                f"- {b.beat_id} [{b.chapter_display_title or b.chapter}]: {b.display_text or b.narration}"
                for b in main_script.beats
            )
            sys_inst = (
                "Create 3 DISTINCT standalone 30-40s YouTube Shorts (75-95 words each, 4-5 beats each) "
                "from the verified essay. Rules for ALL 3:\n"
                "- Frame-1 hook (first sentence <= 18 words, ZERO filler like 'Imagine', ZERO leading silence).\n"
                "- Use ONLY verified claims present in `verified_claims` and `verified_beats`.\n"
                "- Every Short MUST use a distinct opening hook with low word overlap against the other 2 Shorts AND against `long_hook`.\n"
                "Slot 1 (`paradox`): unsettling claim + historical contrast + open loop to full video.\n"
                "Slot 2 (`experiment`): single shocking verified stat or debunked myth + visual data proof.\n"
                "Slot 3 (`habit`): relatable modern scenario + exact 1-sentence habit + loopable ending."
            )
            prompt = json.dumps(
                {
                    "title": main_script.working_title,
                    "long_hook": long_hook,
                    "verified_claims": verified_claims,
                    "verified_beats": beats_dump,
                },
                indent=2,
            )
            suite_draft, model_used = generate_structured_with_fallback(
                models=MODEL_EXPAND_CHAIN,
                system_instruction=sys_inst,
                prompt=prompt,
                schema_cls=_ShortSuiteDraft,
                stage="expand",
                ctx=run_ctx,
                progress_pct=55,
            )
            for v in SHORT_VARIANTS:
                d: _LLMShortDraft = getattr(suite_draft, v)
                drafts_by_variant[v] = _normalize_short_script(
                    slug,
                    ShortScript(
                        slug=slug,
                        variant=v,
                        slot_id=SHORT_SLOT_IDS[v],
                        hook_type=SHORT_HOOK_TYPES[v],
                        short_title=d.short_title or f"{main_script.short_title} ({v})",
                        hook_angle=d.hook_angle,
                        source_script_sha256=main_sha,
                        target_duration_sec=35,
                        closing_cta=d.closing_cta,
                        hashtags=d.hashtags or ["#Shorts", "#Philosophy"],
                        source_citations_used=d.source_citations_used or [c["claim"] for c in verified_claims[:3]],
                        beats=[
                            ShortBeat(
                                beat_id=f"SHB{i:02d}",
                                role=b.role,
                                source_beat_id=b.source_beat_id,
                                narration=b.narration,
                                visual_cue=b.visual_cue,
                                on_screen_text=b.on_screen_text,
                                motif_hint=b.motif_hint,
                            )
                            for i, b in enumerate(d.beats, start=1)
                        ],
                    ),
                    main_sha=main_sha,
                )
        except JobCancelled:
            raise
        except Exception as exc:
            logger.warning("Short suite LLM drafting failed (%s); using deterministic suite.", exc)
            drafts_by_variant.clear()

    if len(drafts_by_variant) != 3:
        model_used = "deterministic-suite"
        drafts_by_variant = {
            v: _build_deterministic_variant_short(slug, v, main_script, verified_claims)
            for v in SHORT_VARIANTS
        }

    # Enforce token-similarity ceiling across all 3 Short hooks AND against long_hook
    hooks = {v: drafts_by_variant[v].beats[0].display_text for v in SHORT_VARIANTS if drafts_by_variant[v].beats}
    diversity = check_short_hook_diversity(hooks, long_hook=long_hook, ceiling=SHORT_SIMILARITY_CEILING)
    if not diversity["ok"]:
        for v in SHORT_VARIANTS:
            if not drafts_by_variant[v].beats:
                continue
            rewritten = _distinct_hook_opener(v, drafts_by_variant[v].beats[0].display_text, main_script)
            drafts_by_variant[v].beats[0].spoken_text = normalize_spoken_text(rewritten)
            drafts_by_variant[v].beats[0].display_text = scrub_display_text(rewritten)
            drafts_by_variant[v].beats[0].narration = drafts_by_variant[v].beats[0].display_text
            drafts_by_variant[v] = _normalize_short_script(slug, drafts_by_variant[v], main_sha=main_sha)
        hooks = {v: drafts_by_variant[v].beats[0].display_text for v in SHORT_VARIANTS if drafts_by_variant[v].beats}
        diversity = check_short_hook_diversity(hooks, long_hook=long_hook, ceiling=SHORT_SIMILARITY_CEILING)

    results: dict[str, Any] = {}
    for v in SHORT_VARIANTS:
        sc = drafts_by_variant[v]
        audit = audit_short_script(sc, main_script=main_script)
        jp, mp = write_short_script_outputs(slug, sc, variant=v)
        results[v] = {
            "slot_id": SHORT_SLOT_IDS[v],
            "hook_type": SHORT_HOOK_TYPES[v],
            "short_title": sc.short_title,
            "word_count": sc.word_count,
            "estimated_duration_sec": sc.estimated_duration_sec,
            "hook_text": sc.beats[0].display_text if sc.beats else "",
            "script_json": str(jp),
            "script_md": str(mp),
            "audit": audit,
        }

    shorts_log = {
        "mode": "suite_3",
        "source_script": str(script_path),
        "model_used": model_used,
        "verified_claims_count": len(verified_claims),
        "hook_diversity": diversity,
        "variants": results,
    }
    update_project_section(slug, "shorts", shorts_log)
    run_ctx.progress(100, "Generated 3 distinct 30-40s Shorts (paradox, experiment, habit)")
    return {"slug": slug, **shorts_log}


def generate_short_suite_voiceover(
    slug: str,
    provider: str = "gemini",
    voice: str | None = None,
    polish_audio: bool = True,
    ctx: RunContext | None = None,
) -> dict[str, Any]:
    """Synthesize TTS (1 call per Short, zero leading silence, -14 LUFS 48kHz) across all 3 Short variants."""
    run_ctx = ctx or NOOP_CTX
    out: dict[str, Any] = {}
    for idx, v in enumerate(SHORT_VARIANTS, start=1):
        sub_ctx = run_ctx.sub_context((idx - 1) * 33.0, idx * 33.0, f"[{v}] ")
        out[v] = generate_short_voiceover(
            slug,
            provider=provider,
            voice=voice,
            variant=v,
            polish_audio=polish_audio,
            ctx=sub_ctx,
        )
    return {"slug": slug, "mode": "suite_3", "variants": out}


def generate_short_suite_flow_pack(
    slug: str,
    theme: str | None = None,
    use_llm: bool = True,
    model: str | None = None,
    ctx: RunContext | None = None,
) -> dict[str, Any]:
    """Compile Short visual flow-packs reusing main assets across all 3 Short variants."""
    run_ctx = ctx or NOOP_CTX
    out: dict[str, Any] = {}
    for idx, v in enumerate(SHORT_VARIANTS, start=1):
        sub_ctx = run_ctx.sub_context((idx - 1) * 33.0, idx * 33.0, f"[{v}] ")
        out[v] = generate_short_flow_pack(slug, theme=theme, use_llm=use_llm, model=model, variant=v, ctx=sub_ctx)
    return {"slug": slug, "mode": "suite_3", "variants": out}


def assemble_short_suite(
    slug: str,
    preview_placeholders: bool = False,
    engine: str = "ffmpeg",
    captions: bool = True,
    fps: int | None = None,
    quality: str = "standard",
    mirror_to_main_render: bool = True,
    ctx: RunContext | None = None,
) -> dict[str, Any]:
    """Assemble all 3 standalone 9:16 Shorts and mirror short_01_paradox to 06_render/short_9x16.mp4."""
    run_ctx = ctx or NOOP_CTX
    out: dict[str, Any] = {}
    for idx, v in enumerate(SHORT_VARIANTS, start=1):
        sub_ctx = run_ctx.sub_context((idx - 1) * 33.0, idx * 33.0, f"[{v}] ")
        # Mirror paradox (short_01_paradox) to 06_render/short_9x16.mp4 for publish.py backward compat
        should_mirror = mirror_to_main_render and (v == "paradox")
        out[v] = assemble_short_branch(
            slug,
            preview_placeholders=preview_placeholders,
            engine=engine,
            captions=captions,
            fps=fps,
            quality=quality,
            mirror_to_main_render=should_mirror,
            variant=v,
            ctx=sub_ctx,
        )
    return {"slug": slug, "mode": "suite_3", "mirrored_variant": "paradox", "variants": out}
