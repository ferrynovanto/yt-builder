"""Stage 2: 5-step psychology/philosophy research, spoken-word expansion, self-check rewrite, and storyboard."""

from __future__ import annotations

import json
import logging
import re
import shutil
import sqlite3
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

from .bank import get_video, update_video_status
from .config import (
    BANK_DIR,
    MODEL_EXPAND_CHAIN,
    MODEL_FAST_CHAIN,
    get_gemini_web_url,
    load_channel_guide,
    load_style_bible,
    project_dir,
)
from .gemini_client import generate_structured_with_fallback
from .progress import NOOP_CTX, JobCancelled, RunContext
from .state import (
    append_editorial_patch,
    load_project_state,
    reset_project_stages,
    update_project_section,
    update_project_state,
)
from .web_sources import gather_claim_evidence, lookup_books_and_theories

logger = logging.getLogger(__name__)

SPOKEN_WPM = 145.0

BANNED_PHRASES: tuple[str, ...] = (
    "you are about to discover",
    "we usually assume",
    "let us",
    "let's dive in",
    "let's bring this home",
    "in a world where",
    "understanding how this happens changes",
    "slowly, then all at once",
    "emperor has no clothes",
    "terrifyingly efficient",
    "empty vessel",
    "it's important to remember",
    "it is important to remember",
    "it is worth noting",
    "systemic",
    "autonomy",
    "sociological",
    "telemetry",
    "compliance",
    "cohesion",
    "institutional momentum",
    "collective delusion",
    "conscience goes on vacation",
    "straight off a cliff",
    "no protection whatsoever",
    "the only defense",
    "blank notepad head",
    "paper doll chain",
    "hollow vessel",
    "moral agent",
    "moral agency",
    "social dynamics",
    "delegating morality",
    "delve",
    "tapestry",
    "crucible",
    "paradigm",
    "human flourishing",
    "well-intentioned credulity",
    "abdication of",
    "capitulation of",
    "abdication",
    "capitulation",
    "ideologue",
    "categorization",
    "docile instruments",
    "structural failure",
    "schedule momentum",
    "moral resistance",
    "ecological validity",
    "methodological deceptions",
    "the most dangerous in history",
    "our opening image",
    "returning to our opening image",
    "as you can see",
    "shown on screen",
    "look at this image",
)

_VISUAL_SELF_REFS: tuple[str, ...] = (
    "our opening image",
    "returning to our opening image",
    "as you can see",
    "shown on screen",
    "look at this image",
    "paper dolls",
    "paper doll",
    "paper figures",
    "paper figure",
    "paper cutouts",
    "paper cutout",
    "wooden desk",
    "paper chain",
    "folded silhouettes",
    "paper silhouettes",
)

_BLANKET_MOTIVE_PATTERNS: tuple[str, ...] = (
    "acted without hatred",
    "without genuine hatred",
    "without malice",
    "whole population believed",
    "everyone secretly wanted",
)


_STOPWORDS: frozenset[str] = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "been", "being", "but", "by",
        "can", "could", "did", "do", "does", "for", "from", "had", "has", "have",
        "he", "her", "here", "hers", "him", "his", "how", "i", "if", "in", "into",
        "is", "it", "its", "just", "more", "most", "no", "not", "now", "of", "on",
        "one", "only", "or", "other", "our", "out", "over", "she", "so", "some",
        "than", "that", "the", "their", "them", "then", "there", "these", "they",
        "this", "those", "to", "too", "up", "us", "very", "was", "we", "were",
        "what", "when", "where", "which", "who", "why", "will", "with", "would",
        "you", "your",
    }
)


class ResearchTheory(BaseModel):
    name: str = Field(description="Exact theory, experiment, or documented case name")
    researcher_and_year: str = Field(description="Researcher/author name(s) and publication or study year")
    key_result_or_number: str = Field(description="Concrete finding, number, percentage, or historical fact")
    honest_criticism: str = Field(description="One honest limitation or real critic counterpoint")


class VerifyItem(BaseModel):
    claim: str = Field(description="Specific factual claim, name, date, study figure, or event used in the script")
    confidence: Literal["high", "medium", "low", "new"] = Field(
        description="Confidence rating ('new' if added beyond the provided Fact Sheet)"
    )
    source_to_check: str = Field(description="Primary book, essay, study author/year, or archive to check")


class TitleCandidate(BaseModel):
    candidate_title: str = Field(description="Curiosity-driven YouTube title pairing named_concept and tension")
    angle: str = Field(default="", description="Brief packaging angle")
    deterministic_score: float = 0.0
    rubric_score: float = 0.0
    total_score: float = 0.0


class HookCandidate(BaseModel):
    hook_id: str = Field(description="Candidate ID H1..H5")
    hook_type: Literal["paradox", "modern_stakes", "unsettling_question"]
    text: str = Field(description="Opening 0-15s spoken hook text (~20-40 words, NO chronological date/year)")
    factual_claims: list[str] = Field(
        default_factory=list,
        description="Any factual claims, numbers, or named phenomena referenced in this hook",
    )


class HookCandidateBatch(BaseModel):
    hooks: list[HookCandidate]


class HookJudgeScore(BaseModel):
    hook_id: str
    tension_score: float = Field(ge=0.0, le=10.0)
    clarity_score: float = Field(ge=0.0, le=10.0)
    novelty_score: float = Field(ge=0.0, le=10.0)
    groundedness_score: float = Field(ge=0.0, le=10.0)
    rationale: str = ""


class HookJudgeBatch(BaseModel):
    scores: list[HookJudgeScore]


class ChapterTitlePatch(BaseModel):
    old_title: str
    new_title: str


class ChapterTitlePatchList(BaseModel):
    patches: list[ChapterTitlePatch]


class EssenceBrief(BaseModel):
    core_philosophical_thesis: str = Field(
        description="The distilled 2-3 sentence thesis in plain Grade 8 spoken English"
    )
    named_concept: str = Field(
        default="",
        description="Memorable, concrete name for the central psychological/philosophical mechanism",
    )
    counter_intuitive_twist: str = Field(
        default="",
        description="The surprising empirical or philosophical reversal that breaks intuition",
    )
    signature_habit: str = Field(
        default="",
        description="Concrete 1-sentence daily habit the viewer can execute today",
    )
    title_candidates: list[TitleCandidate] = Field(
        default_factory=list,
        description="3 distinct YouTube title candidates pairing named_concept + tension",
    )
    selected_title: str = Field(
        default="",
        description="Auto-selected winning title candidate",
    )
    thumbnail_concepts: list[str] = Field(
        default_factory=list,
        description="3 focal-cutout paper-collage thumbnail concepts (no raw text clutter)",
    )
    key_concepts_and_thinkers: list[str] = Field(
        description="Real historical thinkers, psychologists, concepts, or published studies"
    )
    theories_and_source_books: list[str] = Field(
        default_factory=list,
        description="Real named theory, thinker, and primary source book, essay, or paper (with year and true context)",
    )
    real_story_beats: list[str] = Field(
        default_factory=list,
        description="2-3 real chronological biographical moments about the central thinker/event with dates and stakes (never shift prison/pre-arrest dates)",
    )
    supporting_theories: list[ResearchTheory] = Field(
        default_factory=list,
        description="3 real theories, studies, or documented cases (who, year, key result/number, honest criticism)",
    )
    high_stakes_real_example: str = Field(
        default="",
        description="One real checkable high-stakes historical, institutional, or corporate case",
    )
    everyday_real_example: str = Field(
        default="",
        description="One relatable everyday situation the viewer has lived",
    )
    practical_tool: str = Field(
        default="",
        description="One concrete test, question, or habit the viewer can use today",
    )
    forbidden_source_examples: list[str] = Field(
        description="ONLY the source TikTok's fictional characters, jokes, analogies, or opening metaphors that must not be reused. NEVER put real philosophers, historians, theories, or published books here."
    )
    fresh_story_angles: list[str] = Field(
        default_factory=list,
        description="Real high-stakes + everyday anchors carried through the video (no invented fictional parables)",
    )
    paper_collage_central_metaphor: str = Field(
        description="One real-world concrete object from the story (e.g., Bonhoeffer's Christmas letter and fountain pen) introduced in the hook and paid off in the ending — NEVER paper dolls, paper figures, or craft/tabletop props"
    )


class VisualBeat(BaseModel):
    beat_id: str = Field(description="Sequential beat ID like B01, B02, ...")
    chapter: str = Field(
        description="Section label such as 'Hook', '01 · THE WARNING', '02 · THE EXPERIMENT'"
    )
    beat_role: str = Field(
        default="",
        description="Internal structural role: hook, story, body_1, body_2, body_3, body_4, tool, ending",
    )
    chapter_display_title: str = Field(
        default="",
        description="Viewer-facing numbered editorial chapter card (e.g. '01 · THE WARNING'); NEVER raw STORY/BODY/TOOL/ENDING/TBD",
    )
    voice_style: Literal["hook", "story", "stats", "habit"] = Field(
        default="story",
        description="TTS vocal delivery register for this chapter/beat",
    )
    narration: str = Field(
        default="",
        description="Optional plain spoken display text (auto-populated from spoken_text if omitted)",
    )
    spoken_text: str = Field(
        default="",
        description="TTS-ready spoken text (preserves em-dashes for natural pauses; normalizes numbers/dates/units/symbols)",
    )
    display_text: str = Field(
        default="",
        description="Caption/on-screen display text (em-dashes scrubbed cleanly)",
    )
    duration_est_sec: int = Field(description="Estimated beat duration in seconds (typically 18-28s)")
    asset_type: Literal["still", "video", "data_card"] = Field(
        description="Use 'still' for ~60-70% of beats, 'data_card' for numeric/percentage/two-group experiment beats, and 'video' for 3-5 hero/hook/transition beats"
    )
    subject: str = Field(
        description="Concrete physical paper cut-out scene subject (no art style keywords, and no text-rendering directives like titled, marked, stamped, labeled, or printed numbers/words)"
    )
    action: str = Field(description="What happens visually in this beat")
    props: list[str] = Field(
        description="Specific text-free paper cut-out props, symbols, or historical objects (never titled, marked, stamped, labeled, or printed words/numbers)"
    )
    framing: Literal["overhead_wide", "overhead_medium", "closeup_cutout"] = Field(
        default="overhead_medium",
        description="Tabletop framing inside the middle safe zone so both 16:9 and 9:16 work",
    )

    @field_validator("framing", mode="before")
    @classmethod
    def _normalize_framing(cls, v: Any) -> str:
        raw = str(v or "overhead_medium").strip().lower().replace("-", "_").replace(" ", "_")
        alias_map = {
            "overhead_wide": "overhead_wide",
            "wide": "overhead_wide",
            "full_wide": "overhead_wide",
            "overhead_medium": "overhead_medium",
            "medium_wide": "overhead_medium",
            "medium": "overhead_medium",
            "mid": "overhead_medium",
            "closeup_cutout": "closeup_cutout",
            "overhead_close": "closeup_cutout",
            "close": "closeup_cutout",
            "closeup": "closeup_cutout",
            "close_up": "closeup_cutout",
        }
        return alias_map.get(raw, "overhead_medium")
    mood: str = Field(description="Emotional tone of the scene")
    narrator_present: bool = Field(description="Whether the recurring narrator silhouette appears")
    is_short_highlight: bool = Field(
        description="True ONLY for 4-6 contiguous beats (~45-58s total) forming the YouTube Short highlight teaser"
    )


class ExpandedScript(BaseModel):
    project_slug: str
    source_video_ids: list[str]
    working_title: str = Field(description="Compelling curiosity-driven YouTube title")
    alt_titles: list[str] = Field(description="2 alternative YouTube titles")
    new_hook_rationale: str = Field(description="Why the opening <45s hook works without 'Imagine...' or invented scenes")
    short_title: str = Field(description="Punchy title for the mirrored YouTube Short (#Shorts)")
    essence_summary: str = Field(default="", description="Core philosophical/psychological thesis in plain English")
    central_metaphor: str = Field(default="", description="Single central visual metaphor used across the script")
    source_books_and_theories: list[str] = Field(
        default_factory=list,
        description="Named theories and primary source books/essays/studies cited in this video",
    )
    fresh_analogies_used: list[str] = Field(
        default_factory=list,
        description="Real high-stakes + everyday anchors used in this video",
    )
    verify_list: list[VerifyItem] = Field(
        default_factory=list,
        description="Every factual claim/date/number checked or needing verification, with confidence and source",
    )
    selected_hook_claims: list[str] = Field(
        default_factory=list,
        description="Factual claims present in the winning opening hook to be verified in factcheck",
    )
    binge_bridge_target: str = Field(
        default="",
        description="Real next queued topic or series-level target referenced by the closing Binge Bridge",
    )
    estimated_word_count: int
    beats: list[VisualBeat] = Field(min_length=1)


class BeatNarrationPatch(BaseModel):
    beat_id: str
    narration: str
    chapter: str | None = None


class BeatNarrationPatchList(BaseModel):
    patches: list[BeatNarrationPatch]


def _slugify(text: str) -> str:
    clean = re.sub(r"[^a-zA-Z0-9]+", "-", text.lower()).strip("-")
    return clean[:50] or "philosophy-essay"


def _normalize_words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


_SPOKEN_ONES: dict[str, int] = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
    "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19,
}
_SPOKEN_TENS: dict[str, int] = {
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
    "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
}
_SPOKEN_ORDINALS: dict[str, int] = {
    "first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5,
    "sixth": 6, "seventh": 7, "eighth": 8, "ninth": 9, "tenth": 10,
    "eleventh": 11, "twelfth": 12, "thirteenth": 13, "fourteenth": 14,
    "fifteenth": 15, "sixteenth": 16, "seventeenth": 17, "eighteenth": 18,
    "nineteenth": 19, "twentieth": 20, "thirtieth": 30,
}


def _spoken_two_digits(tokens: list[str]) -> int | None:
    if len(tokens) == 1:
        t = tokens[0]
        if t in _SPOKEN_ONES:
            return _SPOKEN_ONES[t]
        if t in _SPOKEN_TENS:
            return _SPOKEN_TENS[t]
        if t in _SPOKEN_ORDINALS:
            return _SPOKEN_ORDINALS[t]
        return None
    if len(tokens) == 2 and tokens[0] in _SPOKEN_TENS:
        base = _SPOKEN_TENS[tokens[0]]
        unit = _SPOKEN_ONES.get(tokens[1]) or _SPOKEN_ORDINALS.get(tokens[1])
        if unit is not None and 1 <= unit <= 9:
            return base + unit
    return None


def _normalize_spoken_dates(text: str) -> str:
    """Normalize spoken-out English years and month-day-year dates to digits for chronology checks."""
    low = re.sub(r"[-]+", " ", text.lower())

    _year_tens = r"(?:twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety)"
    _year_teens = r"(?:ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen)"
    _year_ones = r"(?:one|two|three|four|five|six|seven|eight|nine)"
    year_pat = re.compile(
        rf"\b(nineteen|twenty)\s+(?:(oh|zero)\s+({_year_ones})|({_year_tens})(?:\s+({_year_ones}))?|({_year_teens}))\b",
        re.IGNORECASE,
    )

    def _repl_year_full(m: re.Match[str]) -> str:
        c = 19 if m.group(1).lower() == "nineteen" else 20
        if m.group(3):
            return str(c * 100 + _SPOKEN_ONES[m.group(3).lower()])
        if m.group(4):
            tens_val = _SPOKEN_TENS[m.group(4).lower()]
            ones_val = _SPOKEN_ONES[m.group(5).lower()] if m.group(5) else 0
            if c == 20 and tens_val > 30:
                return m.group(0)
            return str(c * 100 + tens_val + ones_val)
        if m.group(6):
            return str(c * 100 + _SPOKEN_ONES[m.group(6).lower()])
        return m.group(0)

    low = year_pat.sub(_repl_year_full, low)

    months = r"(?:january|february|march|april|may|june|july|august|september|october|november|december)"
    day_year_pat = re.compile(
        rf"\b({months})\s+([a-z]+(?:\s+[a-z]+)?)\s+(\d{{4}})\b",
        re.IGNORECASE,
    )

    def _repl_month_day(m: re.Match[str]) -> str:
        day_toks = m.group(2).split()
        day = _spoken_two_digits(day_toks)
        if day is not None and 1 <= day <= 31:
            return f"{m.group(1).lower()} {day} {m.group(3)}"
        return m.group(0)

    return day_year_pat.sub(_repl_month_day, low)


def _sentence_overlap_ratio(sent_a: str, sent_b: str) -> float:
    """Return normalized non-stopword token overlap ratio between two sentences."""
    toks_a = {w for w in re.findall(r"[a-z0-9_]+", sent_a.lower()) if w not in _STOPWORDS}
    toks_b = {w for w in re.findall(r"[a-z0-9_]+", sent_b.lower()) if w not in _STOPWORDS}
    if min(len(toks_a), len(toks_b)) < 3:
        return 0.0
    return len(toks_a & toks_b) / min(len(toks_a), len(toks_b))


def _format_mmss(seconds: float) -> str:
    total = max(0, int(round(seconds)))
    mins, secs = divmod(total, 60)
    return f"{mins:02d}:{secs:02d}"


def normalize_spoken_text(text: str) -> str:
    """Normalize units, symbols, and ranges for natural TTS while preserving em-dashes."""
    out = (text or "").strip()
    if not out:
        return ""
    out = re.sub(
        r"(\d+(?:\.\d+)?)\s*%\s*(?:→|->|to)\s*(\d+(?:\.\d+)?)\s*%",
        r"\1 percent to \2 percent",
        out,
    )
    out = re.sub(r"(\d+(?:\.\d+)?)\s*°\s*F\b", r"\1 degrees Fahrenheit", out, flags=re.IGNORECASE)
    out = re.sub(r"(\d+(?:\.\d+)?)\s*°\s*C\b", r"\1 degrees Celsius", out, flags=re.IGNORECASE)
    out = re.sub(r"(\d+(?:\.\d+)?)\s*%", r"\1 percent", out)
    out = out.replace("→", " to ").replace("->", " to ")
    out = re.sub(r"[ \t]{2,}", " ", out)
    return out.strip()


def scrub_display_text(text: str) -> str:
    """Scrub em-dashes, en-dashes, and double-hyphens for on-screen display/captions."""
    txt = re.sub(r"\s*[—–]\s*", ", ", text or "")
    txt = re.sub(r"\s*--\s*", ", ", txt)
    return re.sub(r"\s{2,}", " ", txt).strip()


def populate_beat_texts(script: ExpandedScript) -> None:
    """Ensure every beat has normalized spoken_text (em-dashes preserved) and scrubbed display_text."""
    for beat in script.beats:
        nar_clean = (beat.narration or "").strip()
        disp_clean = (beat.display_text or "").strip()
        if disp_clean and nar_clean and nar_clean != disp_clean:
            raw_spoken = nar_clean
            raw_display = nar_clean
        else:
            raw_spoken = (beat.spoken_text or nar_clean).strip()
            raw_display = (disp_clean or nar_clean or raw_spoken).strip()
        beat.spoken_text = normalize_spoken_text(raw_spoken)
        beat.display_text = scrub_display_text(raw_display)
        beat.narration = beat.display_text


def _scrub_em_dashes(script: ExpandedScript) -> None:
    """Scrub em-dashes ONLY in display_text/narration while preserving them in spoken_text."""
    populate_beat_texts(script)


def _expand_short_beats(
    script: ExpandedScript,
    brief: EssenceBrief,
    fact_sheet: str,
    model_chain: list[str],
    run_ctx: RunContext,
    guide: str | None = None,
) -> ExpandedScript:
    """Top up under-length beats without padding/paraphrasing adjacent beats."""
    actual_words = sum(len(b.narration.split()) for b in script.beats)
    if len(script.beats) < 8 or actual_words >= 1250:
        return script

    per_beat_target = max(58, min(95, round(1300 / max(1, len(script.beats) - 1))))
    last_idx = len(script.beats) - 1
    under_length: list[dict[str, Any]] = []
    for idx, beat in enumerate(script.beats):
        curr_wc = len(beat.narration.split())
        target_wc = min(45, per_beat_target) if idx == last_idx else per_beat_target
        if curr_wc < target_wc:
            under_length.append(
                {
                    "beat_id": beat.beat_id,
                    "chapter": beat.chapter,
                    "current_words": curr_wc,
                    "target_words": target_wc,
                    "is_final_beat": idx == last_idx,
                    "prev_narration": script.beats[idx - 1].narration if idx > 0 else "",
                    "current_narration": beat.narration,
                    "next_narration": script.beats[idx + 1].narration if idx < last_idx else "",
                }
            )
    if not under_length:
        return script

    updated = script.model_copy(deep=True)
    active_guide = guide if guide is not None else load_channel_guide()
    brief_context = {
        "core_philosophical_thesis": brief.core_philosophical_thesis,
        "real_story_beats": brief.real_story_beats,
        "supporting_theories": [t.model_dump() for t in brief.supporting_theories],
        "high_stakes_real_example": brief.high_stakes_real_example,
        "everyday_real_example": brief.everyday_real_example,
        "practical_tool": brief.practical_tool,
    }
    sys_msg = (
        "You are an editor expanding concise spoken-word psychology/philosophy beats to their target word counts "
        "following the channel editorial guide below.\n\n"
        f"{active_guide}\n\n"
        "EXPANSION GUARDRAILS:\n"
        "- BANNED: Paraphrasing, restating, or summarizing points already covered in `prev_narration` or `next_narration`. "
        "NEVER repeat or paraphrase the closing sentence of `prev_narration` as the opening sentence of `current_narration`, "
        "or the opening sentence of `next_narration` as the closing sentence.\n"
        "- REQUIRED: Expand only by adding concrete sensory detail, a brief real-world analogy, grounded Fact Sheet detail, "
        "or a clearer spoken transition bridge between ideas.\n"
        "- Never invent dates, quotes, or scenes. Keep Grade 8 conversational spoken English.\n"
        "- If `is_final_beat=true`, synthesize the core takeaway without biographical recap and end directly on a plain declarative "
        "statement UNDER 15 WORDS tied to the hook (NOT an imperative command, NOT a question, NO trailing tagline, NO visual prop self-references)."
    )

    patch_map: dict[str, str] = {}
    for start in range(0, len(under_length), 10):
        batch = under_length[start : start + 10]
        run_ctx.progress(
            62 + min(8, start // 2),
            f"Expanding {len(batch)} short beat(s) toward 1,250-1,350w spoken target...",
        )
        prompt = (
            f"Expand EVERY beat in this batch to hit its exact `target_words` (~{per_beat_target} words) without repeating "
            f"`prev_narration` or `next_narration`, using grounded detail from the Fact Sheet and Research Brief below:\n\n"
            + (f"Fact Sheet:\n{fact_sheet}\n\n" if fact_sheet else "")
            + f"Key Brief Facts:\n{json.dumps(brief_context, indent=2)}\n\n"
            + f"Short beats to expand:\n{json.dumps(batch, indent=2)}"
        )
        try:
            res, _ = generate_structured_with_fallback(
                models=model_chain,
                system_instruction=sys_msg,
                prompt=prompt,
                schema_cls=BeatNarrationPatchList,
                stage="expand",
                ctx=run_ctx,
                progress_pct=65,
            )
            for item in getattr(res, "patches", []):
                if item.narration and item.narration.strip():
                    patch_map[item.beat_id.strip()] = item.narration.strip()
        except Exception:
            break

    for beat in updated.beats:
        cand = patch_map.get(beat.beat_id)
        if cand and len(cand.split()) > len(beat.narration.split()):
            beat.narration = cand
    _scrub_em_dashes(updated)
    updated.estimated_word_count = sum(len(b.narration.split()) for b in updated.beats)
    return updated


def _patch_offending_beats(
    script: ExpandedScript,
    audit: dict[str, Any],
    brief: EssenceBrief,
    fact_sheet: str,
    model_chain: list[str],
    run_ctx: RunContext,
    guide: str | None = None,
) -> ExpandedScript:
    """Fix ONLY the specific beats causing non-length Step-5 audit issues without shrinking script length."""
    if len(script.beats) < 8:
        return script

    banned = set(audit.get("banned_phrases_found", []))
    overclaims = set(audit.get("overclaims_found", []))
    vis_refs = set(audit.get("visual_refs_found", []))
    motives = set(audit.get("blanket_motives_found", []))
    camel = set(audit.get("camelcase_tokens", []))
    recap_ids = {msg.split(" ", 1)[0].strip() for msg in audit.get("timeline_recap_errors", []) if msg.strip()}
    overlap_ids = {msg.split(" ", 1)[0].strip() for msg in audit.get("adjacent_overlap_errors", []) if msg.strip()}
    tool_tp_errs = list(audit.get("tool_turning_point_errors", []))

    turning_point_beats = [
        b for b in script.beats
        if b.chapter.strip().lower().startswith("body")
        and re.search(
            r"\b(?:ally|allies|unanimity|five percent|5%|antidote|turning point|dissenting voice|partner)\b",
            b.narration.lower(),
        )
    ]

    flagged: dict[str, list[str]] = {}
    even_seen = 0
    meeting_seen = 0
    for idx, beat in enumerate(script.beats):
        bl = beat.narration.lower()
        ch_low = beat.chapter.strip().lower()
        reasons: list[str] = []
        if re.search(r"\bnot\s+[^,.!?;]{1,45},\s+but\b", bl) or re.search(
            r"\b(?:isn't|is not|aren't|are not)\s+[^,.!?;]{1,45},\s+it(?:'s| is)\b",
            bl,
        ):
            reasons.append("Remove 'not X, but Y' / 'isn't X, it's Y' phrasing; state directly instead.")
        for grp_label, grp in (("banned phrase", banned), ("overclaim", overclaims), ("visual ref", vis_refs), ("blanket motive", motives)):
            for term in grp:
                if re.search(rf"\b{re.escape(term)}\b", bl):
                    reasons.append(f"Remove {grp_label} '{term}'.")
        for term in banned:
            if re.search(rf"\b{re.escape(term)}\b", ch_low):
                reasons.append(f"Remove banned phrase '{term}' from chapter heading '{beat.chapter}' and return updated `chapter`.")
        if re.search(r"(?<!thiokol\s)(?<!nasa\s)\bmanagement overruled\b|\boverruled by management\b", bl):
            reasons.append("Replace generic 'management overruled' with the exact decision-makers and outcome from the Fact Sheet.")
        for tok in camel:
            if tok in beat.narration:
                reasons.append(f"Replace CamelCase '{tok}' with clean spaced/hyphenated form.")
        if beat.beat_id in recap_ids:
            reasons.append("Remove repeated/recapped date already established earlier (Single-Tell Chronology Rule).")
        if beat.beat_id in overlap_ids:
            reasons.append(
                "Eliminate sentence/concept/fact repetition with earlier beat or paragraph in this section; "
                "advance with a genuinely new mechanism, sensory detail, or consequence."
            )
        if tool_tp_errs and ch_low.startswith("tool"):
            reasons.append(
                "Explicitly tie this Tool directly to the script's hopeful empirical turning point "
                "(e.g., naming the study/ally finding and building the daily habit around recruiting or being that first dissenting ally)."
            )
        if audit.get("even_so_count", 0) > 1 and re.search(r"\beven so\b", bl):
            even_seen += 1
            if even_seen > 1:
                reasons.append("Remove duplicate 'even so' transition.")
        if audit.get("meeting_chapters_count", 0) > 1 and (ch_low.startswith("body") or ch_low.startswith("story")):
            if re.search(r"\b(?:meeting|conference room|boardroom|roomful of peers|bad proposal)\b", bl):
                meeting_seen += 1
                if meeting_seen > 1:
                    reasons.append("Do not repeat the everyday meeting example; replace or pivot cleanly.")
        if idx == 0 and (audit.get("hook_starts_with_imagine") or not audit.get("hook_has_anchor")):
            reasons.append("First sentence MUST open with a concrete person, dated moment, or number (NO 'Imagine').")
        if idx == len(script.beats) - 1:
            if audit.get("ending_ends_question"):
                reasons.append("Final sentence must be a plain declarative statement tied to the hook, NOT a question.")
            if audit.get("ending_is_imperative"):
                reasons.append("Final sentence must be a plain declarative statement tied to the hook, NOT an imperative command.")
            if audit.get("ending_last_words", 0) >= 15:
                reasons.append("Final sentence must be UNDER 15 WORDS with no trailing tagline.")
        if reasons:
            flagged[beat.beat_id] = reasons

    if not flagged:
        return script

    target_payload = []
    for i, b in enumerate(script.beats):
        if b.beat_id not in flagged:
            continue
        ch_low = b.chapter.strip().lower()
        same_sec_prior = [
            {"beat_id": pb.beat_id, "narration": pb.narration}
            for pb in script.beats[:i]
            if pb.chapter.strip().lower() == ch_low
        ]
        item: dict[str, Any] = {
            "beat_id": b.beat_id,
            "chapter": b.chapter,
            "current_words": len(b.narration.split()),
            "min_words": min(45, len(b.narration.split())) if i == len(script.beats) - 1 else max(50, len(b.narration.split())),
            "issues_to_fix": flagged[b.beat_id],
            "prev_narration": script.beats[i - 1].narration if i > 0 else "",
            "current_narration": b.narration,
            "next_narration": script.beats[i + 1].narration if i < len(script.beats) - 1 else "",
        }
        if same_sec_prior and b.beat_id in overlap_ids:
            item["same_section_prior_narrations"] = same_sec_prior
        if tool_tp_errs and ch_low.startswith("tool") and turning_point_beats:
            item["hopeful_turning_point_beats"] = [
                {"beat_id": tp.beat_id, "narration": tp.narration}
                for tp in turning_point_beats
            ]
        target_payload.append(item)

    active_guide = guide if guide is not None else load_channel_guide()
    sys_msg = (
        "Revise ONLY the flagged beats below to resolve EVERY listed `issues_to_fix`, following the channel editorial guide:\n\n"
        f"{active_guide}\n\n"
        "Preserve Grade 8 conversational spoken English and meet or exceed `min_words` for every beat without repeating `prev_narration` or `next_narration`."
    )
    prompt = (
        (f"Fact Sheet:\n{fact_sheet}\n\n" if fact_sheet else "")
        + f"Brief thesis: {brief.core_philosophical_thesis}\n\n"
        + f"Flagged beats to revise:\n{json.dumps(target_payload, indent=2)}"
    )
    try:
        res, _ = generate_structured_with_fallback(
            models=model_chain,
            system_instruction=sys_msg,
            prompt=prompt,
            schema_cls=BeatNarrationPatchList,
            stage="expand",
            ctx=run_ctx,
            progress_pct=82,
        )
    except Exception:
        return script

    updated = script.model_copy(deep=True)
    patch_map = {
        p.beat_id.strip(): p
        for p in getattr(res, "patches", [])
        if p.narration and p.narration.strip()
    }
    for beat in updated.beats:
        if beat.beat_id in patch_map:
            p = patch_map[beat.beat_id]
            beat.narration = p.narration.strip()
            if getattr(p, "chapter", None) and p.chapter.strip():
                beat.chapter = p.chapter.strip()
    _scrub_em_dashes(updated)
    updated.estimated_word_count = sum(len(b.narration.split()) for b in updated.beats)
    return updated


def audit_script_quality(
    script: ExpandedScript,
    brief: EssenceBrief | None = None,
) -> dict[str, Any]:
    """Deterministic Step-5 self-check auditor enforcing structure, language, and banned patterns."""
    all_narration = " ".join((b.display_text or b.narration).strip() for b in script.beats)
    word_count = len(all_narration.split())
    est_duration_sec = round((word_count / SPOKEN_WPM) * 60.0, 1) if word_count else 0.0
    lower_text = all_narration.lower()

    # Check em-dashes ONLY in display_text (never penalize spoken_text em-dashes)
    em_dash_count = sum(
        (b.display_text or b.narration).count("—") + (b.display_text or b.narration).count("--")
        for b in script.beats
    )

    first_narration = script.beats[0].narration.strip().lower() if script.beats else ""
    hook_starts_with_imagine = bool(
        re.match(r"^(?:imagine\b|picture\s+(?:a|an|this|that|yourself)\b)", first_narration)
    )
    hook_first_sentence = (
        re.split(r"(?<=[.!?])\s+", script.beats[0].narration.strip())[0]
        if script.beats and script.beats[0].narration.strip()
        else ""
    )
    hook_has_anchor = bool(
        re.search(r"\b\d+\b", hook_first_sentence)
        or re.search(r"\b[A-Z][a-z]{2,}\b", re.sub(r"^[A-Z][a-z]+\s+", "", hook_first_sentence))
    )

    all_chapters_lower = " ".join(b.chapter.strip().lower() for b in script.beats)
    combined_banned_text = f"{lower_text} {all_chapters_lower}"
    banned_found: list[str] = []
    for phrase in BANNED_PHRASES:
        if re.search(rf"\b{re.escape(phrase)}\b", combined_banned_text):
            banned_found.append(phrase)

    overclaims_found = [
        w for w in ("rare", "always") if re.search(rf"\b{w}\b", lower_text)
    ]

    even_so_count = len(re.findall(r"\beven so\b", lower_text))

    not_x_but_y_matches = re.findall(r"\bnot\s+[^,.!?;]{1,45},\s+but\b", lower_text)
    not_x_but_y_matches += re.findall(
        r"\b(?:isn't|is not|aren't|are not)\s+[^,.!?;]{1,45},\s+it(?:'s| is)\b",
        lower_text,
    )
    not_x_but_y_count = len(not_x_but_y_matches)

    final_text = script.beats[-1].narration.strip() if script.beats else ""
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", final_text) if s.strip()]
    ending_last_line = sentences[-1] if sentences else ""
    ending_last_words = len(ending_last_line.split())
    ending_ends_question = ending_last_line.rstrip("\"' ").endswith("?")
    ending_is_imperative = bool(
        re.match(
            r"^(?:stop|start|pause|check|never|always|don't|do not|write|ask|question|remember|refuse|step|speak|think|trust|break|leave|keep|make|look|listen|build|find|take|give|choose)\b",
            ending_last_line.lstrip("\"' "),
            flags=re.IGNORECASE,
        )
    )

    visual_refs_found = [p for p in _VISUAL_SELF_REFS if re.search(rf"\b{re.escape(p)}\b", lower_text)]

    blanket_motives_found: list[str] = []
    counterpoint_sections: set[str] = set()
    meeting_chapters: set[str] = set()
    seen_milestones: dict[str, str] = {}
    prior_sentences: list[tuple[str, str]] = []
    section_units: dict[str, list[tuple[str, str]]] = {}
    timeline_recap_errors: list[str] = []
    adjacent_overlap_errors: list[str] = []
    generic_management_errors: list[str] = []
    tool_turning_point_errors: list[str] = []
    _month_year_re = re.compile(
        r"\b(?:january|february|march|april|may|june|july|august|september|october|november|december)\s+(?:\d{1,2},?\s+)?\d{4}\b"
    )

    for idx, beat in enumerate(script.beats):
        bl = beat.narration.lower()
        bl_dates = _normalize_spoken_dates(bl)
        ch_low = beat.chapter.strip().lower()
        raw_milestones = _month_year_re.findall(bl_dates)
        beat_milestones = [
            (re.sub(r"[,\s]+", " ", my).strip(), my.strip())
            for my in raw_milestones
        ]

        for my_key, my_disp in beat_milestones:
            if my_key in seen_milestones:
                prev_loc, prev_disp = seen_milestones[my_key]
                shown = my_disp if "," in my_disp else prev_disp
                timeline_recap_errors.append(
                    f"{beat.beat_id} ({beat.chapter}) repeats '{shown}' already stated in {prev_loc} (Single-Tell Chronology Rule)."
                )
                break
        for my_key, my_disp in beat_milestones:
            if my_key not in seen_milestones:
                seen_milestones[my_key] = (f"{beat.beat_id} ({beat.chapter})", my_disp)

        curr_sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", beat.narration.strip()) if s.strip()]
        beat_overlap_flagged = False
        if idx > 0:
            prev_sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", script.beats[idx - 1].narration.strip()) if s.strip()]
            if prev_sents and curr_sents:
                sent_overlap = _sentence_overlap_ratio(prev_sents[-1], curr_sents[0])
                if sent_overlap > 0.60:
                    adjacent_overlap_errors.append(
                        f"{beat.beat_id} ({beat.chapter}) repeats closing sentence of {script.beats[idx - 1].beat_id} "
                        f"({sent_overlap:.0%} token overlap)."
                    )
                    beat_overlap_flagged = True

        paras = [p.strip() for p in re.split(r"\n\s*\n", beat.narration.strip()) if p.strip()]
        for p_idx in range(len(paras) - 1):
            sents_a = [s.strip() for s in re.split(r"(?<=[.!?])\s+", paras[p_idx]) if s.strip()]
            sents_b = [s.strip() for s in re.split(r"(?<=[.!?])\s+", paras[p_idx + 1]) if s.strip()]
            if sents_a and sents_b:
                para_overlap = _sentence_overlap_ratio(sents_a[-1], sents_b[0])
                if para_overlap > 0.60:
                    adjacent_overlap_errors.append(
                        f"{beat.beat_id} ({beat.chapter}) repeats closing sentence across adjacent paragraphs "
                        f"({para_overlap:.0%} token overlap)."
                    )
                    beat_overlap_flagged = True
                    break

        if not beat_overlap_flagged:
            for cs in curr_sents:
                cs_toks = {w for w in _normalize_words(cs) if w not in _STOPWORDS}
                if len(cs_toks) < 5:
                    continue
                matched_prior = False
                for prev_bid, prev_s in prior_sentences:
                    if prev_bid == beat.beat_id:
                        continue
                    dup_ratio = _sentence_overlap_ratio(prev_s, cs)
                    if dup_ratio > 0.70:
                        adjacent_overlap_errors.append(
                            f"{beat.beat_id} ({beat.chapter}) repeats an earlier sentence from {prev_bid} ({dup_ratio:.0%} token overlap)."
                        )
                        beat_overlap_flagged = True
                        matched_prior = True
                        break
                if matched_prior:
                    break

        for cs in curr_sents:
            cs_toks = {w for w in _normalize_words(cs) if w not in _STOPWORDS}
            if len(cs_toks) >= 5:
                prior_sentences.append((beat.beat_id, cs))

        if re.search(r"(?<!thiokol\s)(?<!nasa\s)\bmanagement overruled\b|\boverruled by management\b", bl):
            generic_management_errors.append(
                f"{beat.beat_id} ({beat.chapter}) uses generic 'management overruled'; name exact decision-makers and outcome."
            )

        # Compare ALL earlier paragraphs/beats within the same section (not just adjacent idx - 1)
        curr_units = paras if paras else [beat.narration.strip()]
        if not beat_overlap_flagged and ch_low in section_units:
            for u_idx, curr_unit in enumerate(curr_units):
                curr_words = _normalize_words(curr_unit)
                if len(curr_words) < 12:
                    continue
                curr_ng = {tuple(curr_words[j : j + 4]) for j in range(len(curr_words) - 3)}
                curr_kw = {w for w in curr_words if len(w) > 3 and w not in _STOPWORDS}
                matched_unit = False
                for prev_bid, prev_unit in section_units[ch_low]:
                    prev_words = _normalize_words(prev_unit)
                    if len(prev_words) < 12:
                        continue
                    prev_ng = {tuple(prev_words[j : j + 4]) for j in range(len(prev_words) - 3)}
                    ng_ratio = (len(prev_ng & curr_ng) / min(len(prev_ng), len(curr_ng))) if (prev_ng and curr_ng) else 0.0
                    prev_kw = {w for w in prev_words if len(w) > 3 and w not in _STOPWORDS}
                    union_kw = prev_kw | curr_kw
                    kw_jaccard = (len(prev_kw & curr_kw) / len(union_kw)) if union_kw else 0.0
                    min_kw = min(len(prev_kw), len(curr_kw))
                    kw_containment = (len(prev_kw & curr_kw) / min_kw) if min_kw >= 10 else 0.0
                    if ng_ratio >= 0.20 or kw_jaccard >= 0.40 or kw_containment >= 0.50:
                        unit_label = f"paragraph {u_idx + 1}" if len(curr_units) > 1 else "beat"
                        adjacent_overlap_errors.append(
                            f"{beat.beat_id} ({beat.chapter}) {unit_label} repeats facts/concepts from {prev_bid} "
                            f"within same section (4-gram={ng_ratio:.0%}, jaccard={kw_jaccard:.0%}, containment={kw_containment:.0%})."
                        )
                        beat_overlap_flagged = True
                        matched_unit = True
                        break
                if matched_unit:
                    break
        for u in curr_units:
            if u.strip():
                section_units.setdefault(ch_low, []).append((beat.beat_id, u))
        if len(curr_units) > 1:
            section_units.setdefault(ch_low, []).append((beat.beat_id, beat.narration.strip()))

        beat_has_qualifier = any(q in bl for q in ("historians", "disagree", "debate", "scholars argue"))
        if not beat_has_qualifier:
            for p in _BLANKET_MOTIVE_PATTERNS:
                if re.search(rf"\b{re.escape(p)}\b", bl) and p not in blanket_motives_found:
                    blanket_motives_found.append(p)
        if re.search(r"\b(?:critics|pushback|however, later|scholars argue)\b", bl):
            counterpoint_sections.add(beat.chapter)
        if (ch_low.startswith("body") or ch_low.startswith("story")) and re.search(
            r"\b(?:meeting|conference room|boardroom|roomful of peers|bad proposal)\b", bl
        ):
            meeting_chapters.add(beat.chapter)

    # Verify Tool explicitly ties to the script's hopeful empirical turning point
    tp_cue_re = re.compile(
        r"\b(?:ally|allies|unanimity|five percent|5%|antidote|turning point|dissenting voice|partner)\b",
        re.IGNORECASE,
    )
    tool_anchor_re = re.compile(
        r"\b(?:ally|allies|partner|unanimity|five percent|5%|asch|experiment|study|laboratory|researcher|"
        r"first voice|second voice|dissenting voice|lone voice|one friend|one coworker|one colleague|one person who|"
        r"break unanimity|break the silence|someone else)\b",
        re.IGNORECASE,
    )
    tp_beats = [
        b for b in script.beats
        if b.chapter.strip().lower().startswith("body") and tp_cue_re.search(b.narration)
    ]
    tool_beats = [
        b for b in script.beats
        if b.chapter.strip().lower().startswith("tool")
    ]
    if tp_beats and tool_beats:
        tool_combined = " ".join(b.narration for b in tool_beats)
        if not tool_anchor_re.search(tool_combined):
            tp_ids = ", ".join(b.beat_id for b in tp_beats)
            tool_turning_point_errors.append(
                f"Tool ({tool_beats[0].beat_id}) does not explicitly connect to the script's hopeful empirical turning point ({tp_ids})."
            )

    camelcase_allow = {"YouTube", "McCarthy", "MacArthur", "McNamara", "DeVos", "LeBon"}
    camelcase_tokens = sorted(
        {
            m.group(1)
            for m in re.finditer(r"\b([A-Z][a-z]+[A-Z][a-zA-Z]*)\b", all_narration)
            if m.group(1) not in camelcase_allow
        }
    )

    critics_beat_count = len(counterpoint_sections)

    issues: list[str] = []
    if word_count < 1250:
        issues.append(
            f"Word count too low ({word_count}w < 1,250w minimum; target 1,250-1,350w by adding concrete scenes, numbers, decision-makers, or outcomes — never padding)."
        )
    elif word_count > 1420:
        issues.append(f"Word count too high ({word_count}w > 1,420w; trim toward 1,250-1,350w).")
    if em_dash_count > 0:
        issues.append(f"Found {em_dash_count} em dash(es) ('—' or '--'); replace with periods or commas.")
    if hook_starts_with_imagine:
        issues.append("Hook opens with 'Imagine...' or 'Picture...'; open with a person, moment, or number instead.")
    elif hook_first_sentence and not hook_has_anchor:
        issues.append("First sentence of the hook must name a person, dated moment, or concrete number.")
    if banned_found:
        issues.append(f"Banned phrases/jargon detected: {', '.join(banned_found)}.")
    if overclaims_found:
        issues.append(f"Absolute overclaim word(s) detected: {', '.join(overclaims_found)}.")
    if even_so_count > 1:
        issues.append(f"'Even so' used {even_so_count} times (at most 1 allowed).")
    if visual_refs_found:
        issues.append(f"Narration refers to unstated visuals ({', '.join(visual_refs_found)}); describe in plain words instead.")
    if blanket_motives_found:
        issues.append(
            f"Unqualified whole-population motive claim ({', '.join(blanket_motives_found)}); qualify scope and note disagreement."
        )
    if critics_beat_count > 2:
        issues.append(f"Counterpoint beat appears in {critics_beat_count} sections (max 2 sections allowed).")
    if len(meeting_chapters) > 1:
        issues.append(f"Everyday meeting example repeated across {len(meeting_chapters)} chapters (use once only).")
    if timeline_recap_errors:
        issues.extend(timeline_recap_errors)
    if adjacent_overlap_errors:
        issues.extend(adjacent_overlap_errors)
    if generic_management_errors:
        issues.extend(generic_management_errors)
    if tool_turning_point_errors:
        issues.extend(tool_turning_point_errors)
    if camelcase_tokens:
        issues.append(
            f"CamelCase term detected ({', '.join(camelcase_tokens)}); use clean spaces/hyphens."
        )
    if not_x_but_y_count > 0:
        issues.append(f"'Not X, but Y' / 'It isn't X, it's Y' used {not_x_but_y_count} time(s); ZERO allowed — rewrite plainly.")
    if ending_last_line:
        if ending_last_words >= 15:
            issues.append(f"Final line has {ending_last_words} words (must be under 15 plain words).")
        if ending_ends_question:
            issues.append("Final line ends with a question mark (must be a plain statement tied to the hook, not a question).")
        if ending_is_imperative:
            issues.append("Final line opens as an imperative command (must be a plain statement tied to the hook, not an imperative).")
    if not script.verify_list:
        issues.append("VERIFY list is empty; list every name, date, number, and event with confidence (high/medium/low/new).")
    if brief and len(brief.supporting_theories) > 3:
        issues.append(f"Research brief listed {len(brief.supporting_theories)} supporting theories (max 3 distinct theories).")
    if brief and len(brief.supporting_theories) >= 3 and len(script.source_books_and_theories) < 2:
        issues.append("Script metadata should list the cited theories and primary source books.")

    # Draft-label guard on chapter_display_title (when populated)
    for beat in script.beats:
        if (beat.chapter_display_title or "").strip():
            ok_title, title_err = validate_chapter_display_title(beat.chapter_display_title)
            if not ok_title:
                issues.append(f"{beat.beat_id} chapter_display_title invalid: {title_err}")

    return {
        "word_count": word_count,
        "target_range": "1250-1350",
        "est_duration_sec": est_duration_sec,
        "est_duration_label": _format_mmss(est_duration_sec),
        "em_dash_count": em_dash_count,
        "hook_starts_with_imagine": hook_starts_with_imagine,
        "hook_has_anchor": hook_has_anchor,
        "banned_phrases_found": banned_found,
        "overclaims_found": overclaims_found,
        "even_so_count": even_so_count,
        "visual_refs_found": visual_refs_found,
        "blanket_motives_found": blanket_motives_found,
        "critics_beat_count": critics_beat_count,
        "meeting_chapters_count": len(meeting_chapters),
        "timeline_recap_errors": timeline_recap_errors,
        "adjacent_overlap_errors": adjacent_overlap_errors,
        "generic_management_errors": generic_management_errors,
        "tool_turning_point_errors": tool_turning_point_errors,
        "camelcase_tokens": camelcase_tokens,
        "not_x_but_y_count": not_x_but_y_count,
        "ending_last_line": ending_last_line,
        "ending_last_words": ending_last_words,
        "ending_ends_question": ending_ends_question,
        "ending_is_imperative": ending_is_imperative,
        "verify_items_count": len(script.verify_list),
        "issues": issues,
        "passed": len(issues) == 0,
    }


def _sanitize_forbidden_examples(brief: EssenceBrief) -> EssenceBrief:
    """Ensure real thinkers, theories, and source books are never accidentally blacklisted."""
    real_anchors = list(brief.key_concepts_and_thinkers) + list(brief.theories_and_source_books)
    for t in brief.supporting_theories:
        real_anchors.extend([t.name, t.researcher_and_year])

    keep_phrases = [
        " ".join(_normalize_words(item))
        for item in real_anchors
        if _normalize_words(item)
    ]
    keep_tokens: set[str] = set()
    for phrase in keep_phrases:
        for tok in phrase.split():
            if len(tok) >= 5:
                keep_tokens.add(tok)

    cleaned_forbidden: list[str] = []
    for item in brief.forbidden_source_examples:
        norm = " ".join(_normalize_words(item))
        if not norm:
            continue
        is_real_anchor = any(norm == kp or norm in kp or kp in norm for kp in keep_phrases)
        item_words = norm.split()
        if not is_real_anchor and len(item_words) <= 2 and all(w in keep_tokens for w in item_words):
            is_real_anchor = True
        if not is_real_anchor:
            cleaned_forbidden.append(item)

    brief.forbidden_source_examples = cleaned_forbidden

    if not brief.fresh_story_angles:
        angles = [a for a in (brief.high_stakes_real_example, brief.everyday_real_example) if a.strip()]
        brief.fresh_story_angles = angles[:2]
    elif len(brief.fresh_story_angles) > 2:
        brief.fresh_story_angles = brief.fresh_story_angles[:2]
    return brief


def extract_essence_brief(
    source_payload: list[dict[str, Any]],
    ctx: RunContext | None = None,
    fact_sheet: str | None = None,
) -> EssenceBrief:
    """Step 1 (Research): Distill thesis, max 3 distinct theories, concrete Story moments, and real cases."""
    fact_block = f"\n\nPROVIDED FACT SHEET (authoritative ground truth — NEVER contradict):\n{fact_sheet.strip()}" if (fact_sheet or "").strip() else ""
    system_instruction = (
        "You are a psychology & philosophy documentary researcher preparing structured notes AND packaging BEFORE writing a spoken-word YouTube script.\n"
        "Follow these research rules strictly:\n"
        "1. core_philosophical_thesis: Write the core claim in plain Grade 8 English.\n"
        "2. named_concept: Coin or name the memorable central psychological/philosophical mechanism (2-5 words).\n"
        "3. counter_intuitive_twist: State the sharpest empirical or historical twist that flips common intuition.\n"
        "4. signature_habit: State one concrete 1-sentence daily habit the viewer can practice today.\n"
        "5. title_candidates: Provide EXACTLY 3 distinct YouTube title candidates pairing `named_concept` with tension/stakes (5-12 words each, no clickbait all-caps).\n"
        "6. thumbnail_concepts: Provide EXACTLY 3 focal paper-cutout collage thumbnail concepts (concrete visual objects + high contrast; no cluttered text).\n"
        "7. supporting_theories: Pick AT MOST 3 REAL theories or studies, EACH adding a genuinely NEW piece of the argument "
        "(never two theories that repeat the same point). For each give: researcher_and_year, key_result_or_number, honest_criticism.\n"
        "8. theories_and_source_books & key_concepts_and_thinkers: List the central thinker, exact theory, and true primary source book, essay, or paper with year.\n"
        "9. real_story_beats: List 2-3 CONCRETE biographical or historical moments (a scene, a decision, a personal risk) with exact places and dates matching the Fact Sheet.\n"
        "10. high_stakes_real_example: One REAL checkable high-stakes historical, institutional, or corporate case told accurately including any overruled warnings or dissent.\n"
        "11. everyday_real_example: One relatable everyday situation the viewer has lived (used once only).\n"
        "12. practical_tool: One concrete test, question, or habit a viewer can apply today, EXPLICITLY built on the hopeful empirical turning point in `supporting_theories` (e.g., recruiting or being the single dissenting ally that breaks unanimity).\n"
        "13. forbidden_source_examples: ONLY the source TikTok's fictional characters, jokes, or opening metaphors to avoid repeating.\n"
        "14. paper_collage_central_metaphor: One real-world concrete object from the story (e.g., a Christmas letter and fountain pen) introduced in the hook and paid off in the ending — NEVER paper dolls, paper figures, or wooden desk."
        + fact_block
    )
    prompt = "Source TikTok entries:\n" + json.dumps(source_payload, indent=2)
    brief, _ = generate_structured_with_fallback(
        models=MODEL_EXPAND_CHAIN,
        system_instruction=system_instruction,
        prompt=prompt,
        schema_cls=EssenceBrief,
        stage="expand",
        ctx=ctx,
        progress_pct=20,
    )
    if len(brief.supporting_theories) > 3:
        brief.supporting_theories = brief.supporting_theories[:3]
    brief = _sanitize_forbidden_examples(brief)
    if not brief.signature_habit.strip() and brief.practical_tool.strip():
        brief.signature_habit = brief.practical_tool.strip().split(".")[0].strip() + "."
    return brief


_DRAFT_LABEL_TOKENS = ("STORY", "BODY", "TOOL", "ENDING", "TBD")
_HOOK_TENSION_CUES = re.compile(
    r"\b(?:why|never|without|wrong|cost|lost|trap|silent|secret|dangerous|mistake|everyone|nobody|against|refused|stopped|broke|failed|risk|price)\b|\?",
    re.IGNORECASE,
)
_HOOK_DATE_15S_RE = re.compile(
    r"\b(?:1[0-9]{3}|20[0-9]{2}|january|february|march|april|may|june|july|august|september|october|november|december)\b",
    re.IGNORECASE,
)


def score_and_select_title(
    brief: EssenceBrief,
    model_chain: list[str] | None = None,
    ctx: RunContext | None = None,
) -> tuple[str, list[dict[str, Any]]]:
    """Deterministically + rubric score 3 title candidates pairing named_concept + tension and select primary."""
    concept = (brief.named_concept or brief.core_philosophical_thesis.split(".")[0]).strip()
    candidates = list(brief.title_candidates or [])[:3]
    if len(candidates) < 3:
        defaults = [
            TitleCandidate(candidate_title=f"Why {concept} Silences Smart People", angle="tension_paradox"),
            TitleCandidate(candidate_title=f"The {concept} Trap Nobody Notices", angle="modern_stakes"),
            TitleCandidate(candidate_title=f"How {concept} Rewires Your Decisions", angle="agency"),
        ]
        existing_lower = {c.candidate_title.strip().lower() for c in candidates if c.candidate_title.strip()}
        for d in defaults:
            if len(candidates) >= 3:
                break
            if d.candidate_title.lower() not in existing_lower:
                candidates.append(d)

    concept_tokens = {w for w in _normalize_words(concept) if w not in _STOPWORDS and len(w) >= 3}
    scored_records: list[dict[str, Any]] = []
    for c in candidates:
        title_clean = scrub_display_text(c.candidate_title).strip()
        words = title_clean.split()
        t_tokens = set(_normalize_words(title_clean))
        has_concept = bool(concept_tokens & t_tokens)
        has_tension = bool(_HOOK_TENSION_CUES.search(title_clean))
        len_score = 4.0 if 5 <= len(words) <= 11 else (2.5 if 3 <= len(words) <= 14 else 1.0)
        det = len_score + (3.0 if has_concept else 0.0) + (3.0 if has_tension else 0.0)
        rubric = 7.0 + (1.5 if has_tension else 0.0) + (1.5 if not any(w.isupper() and len(w) > 3 for w in words) else -1.5)
        c.candidate_title = title_clean
        c.deterministic_score = round(det, 2)
        c.rubric_score = round(max(0.0, min(10.0, rubric)), 2)
        c.total_score = round(0.5 * c.deterministic_score + 0.5 * c.rubric_score, 2)
        rec = c.model_dump()
        rec["title"] = title_clean
        scored_records.append(rec)

    scored_records.sort(key=lambda r: (-r["total_score"], -r["deterministic_score"], len(r["candidate_title"]), r["candidate_title"]))
    winner = scored_records[0]["candidate_title"]
    brief.title_candidates = [
        TitleCandidate(**{k: v for k, v in r.items() if k in TitleCandidate.model_fields})
        for r in scored_records
    ]
    brief.selected_title = winner
    return winner, scored_records


def apply_hook_gates(candidate: HookCandidate) -> tuple[bool, list[str]]:
    """Enforce deterministic Sprint 1 hook gates: no date in first 15s, opening <=25w, tension present."""
    reasons: list[str] = []
    text = (candidate.text or "").strip()
    if not text:
        return False, ["Empty hook text."]

    first_15s_words = text.split()[:36]
    first_15s_raw = " ".join(first_15s_words)
    first_15s_norm = _normalize_spoken_dates(first_15s_raw)
    if _HOOK_DATE_15S_RE.search(first_15s_raw) or _HOOK_DATE_15S_RE.search(first_15s_norm):
        reasons.append("Contains a year or calendar date inside the opening 15 seconds.")

    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
    opening_sentence = sentences[0] if sentences else text
    opening_wc = len(opening_sentence.split())
    if opening_wc > 25:
        reasons.append(f"Opening sentence is {opening_wc} words (must be <= 25 words).")

    if re.match(r"^(?:imagine\b|picture\s+(?:a|an|this|that|yourself)\b)", text.lower()):
        reasons.append("Opens with banned 'Imagine...' / 'Picture...' framing.")

    if not _HOOK_TENSION_CUES.search(text):
        reasons.append("Missing clear curiosity/tension cue.")

    return len(reasons) == 0, reasons


def _evaluate_hook_candidates(
    candidates: list[HookCandidate],
    score_by_id: dict[str, HookJudgeScore] | None = None,
    gen_model: str = "deterministic-fallback",
    judge_model: str = "deterministic-rubric",
) -> dict[str, Any]:
    """Run deterministic hook gates, apply weighted rubric scoring, and pick the winning hook."""
    evaluated: list[dict[str, Any]] = []
    for idx, c in enumerate(candidates, start=1):
        if not (c.hook_id or "").strip():
            c.hook_id = f"H{idx}"
        passed, reasons = apply_hook_gates(c)
        evaluated.append(
            {
                "hook_id": c.hook_id,
                "hook_type": c.hook_type,
                "text": c.text,
                "factual_claims": list(c.factual_claims),
                "passed_gates": passed,
                "gate_failures": reasons,
            }
        )

    scores = score_by_id or {}
    for rec in evaluated:
        hid = rec["hook_id"]
        js = scores.get(hid)
        if js is not None:
            total = round(
                0.35 * js.tension_score
                + 0.25 * js.clarity_score
                + 0.20 * js.novelty_score
                + 0.20 * js.groundedness_score,
                4,
            )
            rec["scores"] = js.model_dump()
            rec["total_score"] = total if rec["passed_gates"] else round(total * 0.25, 4)
        else:
            has_q = "?" in rec["text"]
            wc = len(rec["text"].split())
            det_score = 7.5 + (1.0 if has_q else 0.0) + (0.5 if 12 <= wc <= 35 else 0.0)
            rec["scores"] = {"deterministic_rubric": det_score}
            rec["total_score"] = det_score if rec["passed_gates"] else round(det_score * 0.25, 4)

        sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", rec["text"].strip()) if s.strip()]
        rec["opening_sentence_words"] = len((sents[0] if sents else rec["text"]).split())

    evaluated.sort(
        key=lambda r: (
            -float(r["total_score"]),
            -int(bool(r["passed_gates"])),
            int(r["opening_sentence_words"]),
            str(r["hook_id"]),
        )
    )
    selected = evaluated[0] if evaluated else {}
    return {
        "generator_model": gen_model,
        "judge_model": judge_model,
        "judge_temperature": 0.0,
        "tie_break_rule": "(-total_score, -passed_gates, opening_sentence_words, hook_id)",
        "candidates": evaluated,
        "selected_hook": selected,
    }


def generate_and_select_hook(
    brief: EssenceBrief,
    fact_sheet: str,
    model_chain: list[str],
    ctx: RunContext | None = None,
) -> dict[str, Any]:
    """Autonomously generate 5 hook candidates, apply deterministic gates, judge at temp=0, and tie-break."""
    gen_sys = (
        "Generate EXACTLY 5 distinct opening hooks (0-15s, ~22-35 words each) for a Paper Philosophy essay. "
        "Span all three types: 'paradox', 'modern_stakes', and 'unsettling_question'. "
        "HARD RULES: "
        "1) Opening sentence MUST be <= 25 words. "
        "2) ZERO years, centuries, or calendar dates anywhere in the hook (open with present-day tension). "
        "3) NEVER start with 'Imagine' or 'Picture'. "
        "4) List any factual claims, statistics, or named phenomena in `factual_claims`."
    )
    gen_prompt = json.dumps(
        {
            "named_concept": brief.named_concept,
            "core_thesis": brief.core_philosophical_thesis,
            "counter_intuitive_twist": brief.counter_intuitive_twist,
            "everyday_real_example": brief.everyday_real_example,
            "fact_sheet_excerpt": (fact_sheet or "")[:900],
        },
        indent=2,
    )
    gen_model = "deterministic-fallback"
    candidates: list[HookCandidate] = []
    try:
        batch, gen_model = generate_structured_with_fallback(
            models=model_chain,
            system_instruction=gen_sys,
            prompt=gen_prompt,
            schema_cls=HookCandidateBatch,
            stage="expand",
            ctx=ctx,
            progress_pct=42,
        )
        if isinstance(batch, HookCandidateBatch) and getattr(batch, "hooks", None):
            candidates = list(batch.hooks[:5])
    except JobCancelled:
        raise
    except Exception:
        candidates = []

    if not candidates:
        concept = (brief.named_concept or "this quiet reflex").strip()
        twist = (brief.counter_intuitive_twist or brief.core_philosophical_thesis).strip().split(".")[0]
        candidates = [
            HookCandidate(hook_id="H1", hook_type="paradox", text=f"Why do smart people ignore {concept} even when the evidence is right in front of them?"),
            HookCandidate(hook_id="H2", hook_type="modern_stakes", text=f"Why do bad decisions still pass unchallenged when nobody wants to break the silence first?"),
            HookCandidate(hook_id="H3", hook_type="unsettling_question", text=f"What happens when {twist.lower()} and nobody stops to question it?"),
            HookCandidate(hook_id="H4", hook_type="paradox", text="Your own judgment sees the risk clearly, yet group pressure still makes you doubt yourself."),
            HookCandidate(hook_id="H5", hook_type="modern_stakes", text="Why does one silent room cost teams more than any open disagreement ever could?"),
        ]
    for idx, c in enumerate(candidates, start=1):
        if not c.hook_id.strip():
            c.hook_id = f"H{idx}"

    evaluated: list[dict[str, Any]] = []
    survivors: list[HookCandidate] = []
    for c in candidates:
        passed, reasons = apply_hook_gates(c)
        if passed:
            survivors.append(c)
        evaluated.append(
            {
                "hook_id": c.hook_id,
                "hook_type": c.hook_type,
                "text": c.text,
                "factual_claims": list(c.factual_claims),
                "passed_gates": passed,
                "gate_failures": reasons,
            }
        )

    to_judge = survivors if survivors else candidates
    judge_sys = (
        "Score each hook candidate strictly from 0 to 10 on tension_score, clarity_score, novelty_score, "
        "and groundedness_score. Be deterministic and concise."
    )
    judge_prompt = json.dumps([c.model_dump() for c in to_judge], indent=2)
    judge_model = "deterministic-rubric"
    score_by_id: dict[str, HookJudgeScore] = {}
    try:
        judge_batch, judge_model = generate_structured_with_fallback(
            models=model_chain,
            system_instruction=judge_sys,
            prompt=judge_prompt,
            schema_cls=HookJudgeBatch,
            stage="expand",
            ctx=ctx,
            progress_pct=46,
            temperature=0.0,
        )
        if isinstance(judge_batch, HookJudgeBatch):
            score_by_id = {s.hook_id: s for s in judge_batch.scores}
    except JobCancelled:
        raise
    except Exception:
        score_by_id = {}

    return _evaluate_hook_candidates(
        candidates=candidates,
        score_by_id=score_by_id,
        gen_model=gen_model,
        judge_model=judge_model,
    )


def validate_chapter_display_title(title: str) -> tuple[bool, str | None]:
    """Block standalone/leading draft labels (STORY, BODY, TOOL, ENDING, TBD) while allowing real titles like '01 · THE STORY OF CONFORMITY'."""
    clean = (title or "").strip()
    if not clean:
        return False, "Empty chapter_display_title."

    upper = clean.upper()
    if re.match(r"^(?:STORY|BODY(?:\s*\d+)?|TOOL|ENDING|TBD)(?:\b|$)", upper):
        return False, f"Starts with internal draft label: '{clean}'"

    if re.match(r"^\d+\s*[·:\-–—]\s*(?:STORY|BODY(?:\s*\d+)?|TOOL|ENDING|TBD)\s*$", upper):
        return False, f"Numbered bare draft label: '{clean}'"

    stripped_alpha = re.sub(r"[^A-Z\s]", " ", upper).strip()
    if stripped_alpha in _DRAFT_LABEL_TOKENS or re.match(r"^BODY\s+\d+$", stripped_alpha):
        return False, f"Standalone draft label: '{clean}'"

    return True, None


def _infer_beat_role(beat: VisualBeat, idx: int, total_beats: int) -> str:
    if (beat.beat_role or "").strip():
        return beat.beat_role.strip().lower()
    ch = (beat.chapter or "").strip().lower()
    if idx == 0 or ch.startswith("hook"):
        return "hook"
    if ch.startswith("story"):
        return "story"
    if ch.startswith("tool") or "habit" in ch:
        return "tool"
    if ch.startswith("ending") or idx == total_beats - 1:
        return "ending"
    m = re.match(r"^body\s*(\d+)", ch)
    if m:
        return f"body_{m.group(1)}"
    return f"body_{max(1, idx)}"


def _deterministic_chapter_fallback(sec_num: int, beats: list[VisualBeat]) -> str:
    """Build a clean numbered editorial chapter title from beat content without draft labels."""
    text = " ".join((b.narration or "").strip() for b in beats)
    words = [
        w.upper()
        for w in re.findall(r"[A-Za-z]{4,}", text)
        if w.lower() not in _STOPWORDS and w.upper() not in _DRAFT_LABEL_TOKENS
    ]
    picked: list[str] = []
    for w in words:
        if w not in picked:
            picked.append(w)
        if len(picked) >= 3:
            break
    label = " ".join(picked) if picked else f"CHAPTER {sec_num:02d}"
    return f"{sec_num:02d} · {label}"


def enforce_clean_chapter_titles(
    script: ExpandedScript,
    slug: str,
    model_chain: list[str] | None = None,
    ctx: RunContext | None = None,
) -> list[dict[str, Any]]:
    """Validate chapter_display_title on all beats; regenerate or deterministic-fallback any invalid label and log patches."""
    patches: list[dict[str, Any]] = []
    groups: list[tuple[str, list[VisualBeat]]] = []
    total = len(script.beats)
    for idx, beat in enumerate(script.beats):
        beat.beat_role = _infer_beat_role(beat, idx, total)
        raw_title = (beat.chapter_display_title or beat.chapter or "").strip()
        if not groups or groups[-1][0] != raw_title:
            groups.append((raw_title, [beat]))
        else:
            groups[-1][1].append(beat)

    invalid_groups: list[tuple[int, str, list[VisualBeat], str]] = []
    for sec_idx, (raw_title, g_beats) in enumerate(groups, start=1):
        ok, reason = validate_chapter_display_title(raw_title)
        if not ok:
            invalid_groups.append((sec_idx, raw_title, g_beats, reason or "Invalid chapter title"))

    llm_replacements: dict[str, str] = {}
    if invalid_groups and model_chain:
        try:
            req_payload = [
                {
                    "old_title": old_t,
                    "section_number": f"{sec_i:02d}",
                    "excerpt": " ".join(b.narration for b in g_beats)[:320],
                }
                for sec_i, old_t, g_beats, _ in invalid_groups
            ]
            patch_res, _ = generate_structured_with_fallback(
                models=model_chain,
                system_instruction=(
                    "Rewrite each invalid draft chapter label into a compelling numbered editorial chapter card "
                    "like '01 · THE WARNING' or '02 · SILENT CONFORMITY'. "
                    "NEVER use raw draft words STORY, BODY, TOOL, ENDING, or TBD as standalone or leading labels."
                ),
                prompt=json.dumps(req_payload, indent=2),
                schema_cls=ChapterTitlePatchList,
                stage="expand",
                ctx=ctx,
                temperature=0.0,
            )
            for p in patch_res.patches:
                llm_replacements[p.old_title.strip()] = p.new_title.strip()
        except Exception:
            llm_replacements = {}

    for sec_idx, (raw_title, g_beats) in enumerate(groups, start=1):
        ok, reason = validate_chapter_display_title(raw_title)
        final_title = raw_title
        if not ok:
            cand = llm_replacements.get(raw_title, "").strip()
            cand_ok, _ = validate_chapter_display_title(cand)
            if cand and cand_ok:
                final_title = cand
                patch_method = "llm_regenerated"
            else:
                final_title = _deterministic_chapter_fallback(sec_idx, g_beats)
                patch_method = "deterministic_fallback"
            patch_entry = {
                "type": "chapter_display_title_guard",
                "section_index": sec_idx,
                "old_title": raw_title,
                "new_title": final_title,
                "reason": reason,
                "method": patch_method,
                "beat_ids": [b.beat_id for b in g_beats],
            }
            patches.append(patch_entry)
            append_editorial_patch(slug, patch_entry)

        for b in g_beats:
            b.chapter_display_title = final_title
            b.chapter = final_title
            if b.beat_role == "hook":
                b.voice_style = "hook"
            elif b.beat_role in {"tool", "habit"}:
                b.voice_style = "habit"
            elif len(re.findall(r"\b\d+(?:\.\d+)?%?", b.narration)) >= 2:
                b.voice_style = "stats"
            else:
                b.voice_style = "story"

    return patches


_BRIDGE_LEADING_CLAUSE_RE = re.compile(
    r"^(?:"
    r"(?:in|on|during|by|from|around)\s+\d{3,4}\b"
    r"|\d{3,4}\b"
    r"|(?:if|when|while|why|how|what|who|that|because|although"
    r"|imagine|picture|what\s+if|have\s+you\s+ever|ever\s+wonder|remember|think\s+about|stop|never|don't|do\s+not)\b"
    r")",
    re.IGNORECASE,
)
_BRIDGE_FINITE_VERB_RE = re.compile(
    r"\b(?:argued|claimed|said|wrote|proved|believed|thought|discovered|showed|explained|stated|"
    r"is|are|was|were|will|would|could|should|has|have|had)\b",
    re.IGNORECASE,
)
_BRIDGE_AWKWARD_HOW_YEAR_RE = re.compile(r"\bhow\s+(?:in\s+)?\d{3,4}\b", re.IGNORECASE)


def _clean_bridge_concept(raw_topic: str | None) -> str | None:
    """Return a clean short noun phrase (2-8 words, no leading date or clause), else None."""
    cleaned = scrub_display_text((raw_topic or "").strip())
    cleaned = cleaned.strip(" \t\r\n\"'“”‘’").rstrip(".!?;:")
    if not cleaned or cleaned.lower() == "paper philosophy series":
        return None
    if any(sep in cleaned for sep in (". ", "? ", "! ")) or '"' in cleaned or "'" in cleaned:
        return None
    if _BRIDGE_LEADING_CLAUSE_RE.match(cleaned) or _BRIDGE_FINITE_VERB_RE.search(cleaned):
        return None
    words = cleaned.split()
    if len(words) < 2 or len(words) > 8:
        return None
    return cleaned


def _has_repeated_4gram(text: str) -> bool:
    tokens = _normalize_words(text)
    if len(tokens) < 4:
        return False
    seen: set[tuple[str, str, str, str]] = set()
    for i in range(len(tokens) - 3):
        gram = (tokens[i], tokens[i + 1], tokens[i + 2], tokens[i + 3])
        if gram in seen:
            return True
        seen.add(gram)
    return False


def _bridge_is_invalid(existing_text: str, bridge_text: str) -> bool:
    """Reject awkward 'how In <year>' grammar or duplicated 4+-word n-grams."""
    if _BRIDGE_AWKWARD_HOW_YEAR_RE.search(bridge_text):
        return True
    if _has_repeated_4gram(bridge_text):
        return True
    bridge_tokens = _normalize_words(bridge_text)
    existing_tokens = _normalize_words(existing_text)
    if len(bridge_tokens) >= 4 and len(existing_tokens) >= 4:
        existing_grams = {
            tuple(existing_tokens[i : i + 4]) for i in range(len(existing_tokens) - 3)
        }
        for i in range(len(bridge_tokens) - 3):
            if tuple(bridge_tokens[i : i + 4]) in existing_grams:
                return True
    return False


def _lookup_next_queued_topic(current_video_ids: list[str]) -> str | None:
    """Read-only lookup of the next queued clean noun-phrase topic in transcript_bank.db (no bank.py edits)."""
    db_path = BANK_DIR / "transcript_bank.db"
    if not db_path.exists():
        return None
    try:
        conn = sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True)
        conn.row_factory = sqlite3.Row
        try:
            rows = conn.execute(
                """
                SELECT video_id, title FROM tiktok_videos
                WHERE COALESCE(status, 'transcribed') NOT IN ('expanded', 'fact_checked', 'published')
                  AND TRIM(COALESCE(title, '')) != ''
                ORDER BY COALESCE(performance_score, 0) DESC, ROWID ASC
                LIMIT 10
                """
            ).fetchall()
        finally:
            conn.close()
        excluded = {str(v) for v in current_video_ids}
        for r in rows:
            if str(r["video_id"]) not in excluded:
                concept = _clean_bridge_concept(str(r["title"]))
                if concept:
                    return concept
    except Exception as exc:
        logger.debug("Read-only queue lookup skipped: %s", exc)
    return None


def append_binge_bridge(script: ExpandedScript, next_topic: str | None) -> str:
    """Append an 8-10s (~18-24 word) grounded binge bridge after the habit in the final beat."""
    if not script.beats:
        return ""
    final_beat = script.beats[-1]
    existing_spoken = (final_beat.spoken_text or final_beat.narration).strip()

    series_target = "Paper Philosophy series"
    primary_series_bridge = (
        "Once you spot that quiet reflex once, you begin catching it in the small moments that steer your week. "
        "Every Paper Philosophy essay follows that same test."
    )
    alt_series_bridge = (
        "Carry that question into your next hard conversation, and notice how quickly hidden assumptions surface. "
        "That practical lens guides every Paper Philosophy essay."
    )

    concept = _clean_bridge_concept(next_topic)
    if concept:
        target = concept
        bridge = (
            f"And once you notice that pattern, the next question is how {concept} shapes what you accept every day. "
            "That hidden mechanism is where our next essay begins."
        )
    else:
        target = series_target
        bridge = primary_series_bridge

    if _bridge_is_invalid(existing_spoken, bridge):
        target = series_target
        bridge = (
            alt_series_bridge
            if _bridge_is_invalid(existing_spoken, primary_series_bridge)
            else primary_series_bridge
        )

    if target.lower() not in existing_spoken.lower() and "next essay" not in existing_spoken.lower():
        final_beat.spoken_text = normalize_spoken_text(f"{existing_spoken} {bridge}")
        final_beat.display_text = scrub_display_text(f"{(final_beat.display_text or existing_spoken).strip()} {bridge}")
        final_beat.narration = final_beat.display_text
    script.binge_bridge_target = target
    return target


def check_originality(
    source_texts: list[str],
    brief: EssenceBrief | None,
    script: ExpandedScript,
) -> dict[str, Any]:
    """Verify low n-gram overlap and absence of blacklisted source TikTok examples."""
    script_text = " ".join(b.narration for b in script.beats)
    script_tokens = _normalize_words(script_text)
    source_tokens = _normalize_words(" ".join(source_texts))

    n = 5
    script_ngrams = (
        {tuple(script_tokens[i : i + n]) for i in range(len(script_tokens) - n + 1)}
        if len(script_tokens) >= n
        else set()
    )
    source_ngrams = (
        {tuple(source_tokens[i : i + n]) for i in range(len(source_tokens) - n + 1)}
        if len(source_tokens) >= n
        else set()
    )
    shared = script_ngrams & source_ngrams
    overlap_pct = round((len(shared) / len(script_ngrams)) * 100.0, 2) if script_ngrams else 0.0

    norm_script = " ".join(script_tokens)
    flagged: list[str] = []
    for item in (brief.forbidden_source_examples if brief else []):
        item_tokens = _normalize_words(item)
        if not item_tokens:
            continue
        phrase = " ".join(item_tokens)
        if len(item_tokens) == 1:
            if len(phrase) >= 4 and re.search(rf"\b{re.escape(phrase)}\b", norm_script):
                flagged.append(item)
        elif phrase in norm_script:
            flagged.append(item)

    return {
        "ngram_overlap_pct": overlap_pct,
        "flagged_examples": flagged,
        "passed": overlap_pct < 2.0 and len(flagged) == 0,
    }


def _format_source_books(brief: EssenceBrief, refs: list[dict[str, str]]) -> list[str]:
    items: list[str] = []
    seen: set[str] = set()
    candidates = list(brief.theories_and_source_books) + [
        f"{t.name} ({t.researcher_and_year})" for t in brief.supporting_theories if t.name
    ]
    for entry in candidates:
        clean = entry.strip()
        if clean and clean.lower() not in seen:
            seen.add(clean.lower())
            items.append(clean)
    for rec in refs:
        if rec.get("source") == "openlibrary":
            label = rec.get("snippet") or rec.get("title") or ""
            if label and label.lower() not in seen:
                seen.add(label.lower())
                items.append(label)
    return items[:8]


def _default_verify_items(brief: EssenceBrief) -> list[VerifyItem]:
    items: list[VerifyItem] = []
    for beat in brief.real_story_beats:
        if beat.strip():
            items.append(
                VerifyItem(
                    claim=beat.strip(),
                    confidence="medium",
                    source_to_check="; ".join(brief.theories_and_source_books[:2]) or "Historical biography",
                )
            )
    for t in brief.supporting_theories:
        items.append(
            VerifyItem(
                claim=f"{t.name} ({t.researcher_and_year}): {t.key_result_or_number}",
                confidence="medium",
                source_to_check=f"{t.researcher_and_year} primary paper / summary",
            )
        )
    if brief.high_stakes_real_example.strip():
        items.append(
            VerifyItem(
                claim=brief.high_stakes_real_example.strip(),
                confidence="medium",
                source_to_check="Historical/institutional record",
            )
        )
    return items


def reset_downstream_after_script_regen(slug: str) -> dict[str, Any]:
    """Reset stale fact-check, voiceover, visual prompts, and renders after script regeneration."""
    pdir = project_dir(slug)

    fc_dir = pdir / "03_factcheck"
    factcheck_reset = fc_dir.exists()
    shutil.rmtree(fc_dir, ignore_errors=True)

    audio_dir = pdir / "04_audio"
    voiceover_reset = audio_dir.exists()
    shutil.rmtree(audio_dir, ignore_errors=True)

    vis_dir = pdir / "05_visuals"
    visual_prompts_reset = False
    for fname in ("flow_shots.json", "flow_prompts.csv", "flow_shot_sheet.md"):
        fp = vis_dir / fname
        if fp.exists():
            fp.unlink(missing_ok=True)
            visual_prompts_reset = True
    placeholders_dir = vis_dir / "_placeholders"
    if placeholders_dir.exists():
        shutil.rmtree(placeholders_dir, ignore_errors=True)
        visual_prompts_reset = True

    render_dir = pdir / "06_render"
    render_reset = render_dir.exists()
    shutil.rmtree(render_dir, ignore_errors=True)

    reset_project_stages(
        slug,
        ["script_edit", "factcheck", "tts", "flow_pack", "assemble", "publish"],
    )
    return {
        "factcheck_reset": factcheck_reset,
        "voiceover_reset": voiceover_reset,
        "visual_prompts_reset": visual_prompts_reset,
        "render_reset": render_reset,
    }


def _gather_brief_fact_evidence(
    brief: EssenceBrief,
    max_queries: int = 6,
) -> list[dict[str, Any]]:
    """Pre-check key brief claims and quotes via free public web APIs before drafting."""
    queries: list[tuple[str, str]] = []
    for beat in brief.real_story_beats[:2]:
        clean = (beat or "").strip()
        if clean:
            queries.append((clean, "historical_fact"))
    for theory in brief.supporting_theories[:3]:
        parts = [theory.name, theory.researcher_and_year, theory.key_result_or_number]
        q_txt = " ".join(p.strip() for p in parts if (p or "").strip())
        if q_txt:
            queries.append((q_txt, "empirical_study"))
    if (brief.high_stakes_real_example or "").strip():
        queries.append((brief.high_stakes_real_example.strip(), "historical_fact"))

    collected: list[dict[str, Any]] = []
    for claim_text, category in queries[:max_queries]:
        try:
            hits = gather_claim_evidence(claim_text, category)
        except Exception as exc:
            logger.debug("Pre-draft fact evidence lookup failed for %r: %s", claim_text, exc)
            continue
        seen_urls: set[str] = set()
        for rec in hits:
            url = str(rec.get("url") or "").strip()
            if url and url in seen_urls:
                continue
            if url:
                seen_urls.add(url)
            collected.append(
                {
                    "claim": claim_text,
                    "source": str(rec.get("source") or "web"),
                    "title": str(rec.get("title") or ""),
                    "url": url,
                    "snippet": str(rec.get("snippet") or "")[:450],
                    "has_misattributed_section": str(rec.get("has_misattributed_section") or ""),
                }
            )
            if len(seen_urls) >= 2:
                break
    return collected


def _run_integrated_factcheck(slug: str, ctx: RunContext | None = None):
    """Lazily invoke Stage 3 web fact-check from expansion/regeneration without circular imports."""
    from .factcheck import run_factcheck

    return run_factcheck(slug, ctx=ctx)


def expand_from_bank(
    video_ids: list[str],
    slug: str | None = None,
    model: str | None = None,
    ctx: RunContext | None = None,
    fact_sheet: str | None = None,
    sources_override: list[dict[str, Any]] | None = None,
    auto_factcheck: bool = True,
    pre_draft_factcheck: bool | None = None,
) -> tuple[Path, ExpandedScript]:
    """Run the 5-step psychology/philosophy research, expansion, self-check rewrite, and optional combined fact-check."""
    root_ctx = ctx or NOOP_CTX
    use_pre_factcheck = auto_factcheck if pre_draft_factcheck is None else pre_draft_factcheck
    run_ctx = root_ctx.sub_context(0.0, 68.0) if (auto_factcheck or pre_draft_factcheck) else root_ctx
    run_ctx.progress(8, "Loading source transcript(s)...")
    sources: list[dict[str, Any]] = []
    if sources_override is not None:
        for row in sources_override:
            run_ctx.check_cancelled()
            if not (row.get("transcript") or "").strip():
                raise ValueError(f"Source '{row.get('video_id', '?')}' has an empty transcript.")
            sources.append(dict(row))
    else:
        saved_by_id: dict[str, dict[str, Any]] = {}
        if slug:
            saved_source_path = project_dir(slug) / "01_source" / "source.json"
            if saved_source_path.exists():
                for item in json.loads(saved_source_path.read_text(encoding="utf-8")):
                    if item.get("video_id"):
                        saved_by_id[str(item["video_id"])] = item
        for vid in video_ids:
            run_ctx.check_cancelled()
            row = get_video(vid) or saved_by_id.get(vid)
            if not row:
                raise ValueError(f"Video ID '{vid}' not found in transcript bank.")
            if not (row.get("transcript") or "").strip():
                raise ValueError(f"Video ID '{vid}' has an empty transcript.")
            sources.append(row)

    guide = load_channel_guide()
    if not fact_sheet:
        guide = re.sub(
            r"^- \*\*Fact Sheet Rule:\*\*.*$",
            "- **Verification Discipline (`verify_list`):** Rely on verifiable primary studies, published books, and documented historical records, and log every concrete claim, date, study number, or quote in `verify_list` (marked `new` or `medium`/`high` as appropriate) for downstream `factcheck.py` verification.",
            guide,
            flags=re.MULTILINE,
        )
    style = load_style_bible()

    target_slug = slug or _slugify(sources[0].get("title") or sources[0]["video_id"])
    pdir = project_dir(target_slug)
    (pdir / "01_source").mkdir(parents=True, exist_ok=True)
    (pdir / "02_script").mkdir(parents=True, exist_ok=True)

    fact_sheet_path = pdir / "01_source" / "fact_sheet.md"
    if (fact_sheet or "").strip():
        active_fact_sheet = fact_sheet.strip()
        fact_sheet_path.write_text(active_fact_sheet, encoding="utf-8")
    elif fact_sheet_path.exists():
        active_fact_sheet = fact_sheet_path.read_text(encoding="utf-8").strip()
    else:
        active_fact_sheet = ""

    source_payload = [
        {
            "video_id": s.get("video_id", ""),
            "handle": s.get("handle", ""),
            "url": s.get("url", ""),
            "title": s.get("title", ""),
            "caption": s.get("caption", ""),
            "transcript": s["transcript"],
        }
        for s in sources
    ]
    (pdir / "01_source" / "source.json").write_text(
        json.dumps(source_payload, indent=2), encoding="utf-8"
    )

    # Step 1: Structured Research Brief & Upstream Packaging
    run_ctx.progress(20, "Step 1: Researching max 3 distinct theories, packaging & Fact Sheet...")
    brief = extract_essence_brief(source_payload, ctx=run_ctx, fact_sheet=active_fact_sheet)

    if model and model != "auto":
        model_chain = [model] + [m for m in MODEL_EXPAND_CHAIN if m != model]
    else:
        model_chain = list(MODEL_EXPAND_CHAIN)

    has_llm_title_candidates = bool(brief.title_candidates)
    selected_title, scored_titles = score_and_select_title(brief, model_chain=model_chain, ctx=run_ctx)
    update_project_section(
        target_slug,
        "packaging",
        {
            "named_concept": brief.named_concept,
            "counter_intuitive_twist": brief.counter_intuitive_twist,
            "signature_habit": brief.signature_habit,
            "selected_title": selected_title,
            "title_candidates": scored_titles,
            "thumbnail_concepts": list(brief.thumbnail_concepts[:3]),
        },
    )

    # Step 1b: Free external lookup via Wikipedia & Open Library (+ pre-draft claim grounding)
    run_ctx.progress(32, "Checking source books & studies on Wikipedia and Open Library...")
    lookup_terms = list(
        dict.fromkeys(
            brief.theories_and_source_books
            + brief.key_concepts_and_thinkers
            + [t.name for t in brief.supporting_theories]
        )
    )
    verified_references = lookup_books_and_theories(lookup_terms, max_terms=6)
    pre_draft_fact_evidence: list[dict[str, Any]] = []
    if use_pre_factcheck:
        run_ctx.progress(38, "Pre-checking brief dates, studies & quotes against public web sources...")
        pre_draft_fact_evidence = _gather_brief_fact_evidence(brief)

    # Step 1c: Autonomous 5-Hook Selection (deterministic gates + temp=0 rubric judge)
    run_ctx.progress(42, "Generating & judging 5 candidate opening hooks...")
    hook_selection = generate_and_select_hook(brief, active_fact_sheet, model_chain, ctx=run_ctx)
    update_project_section(target_slug, "hook_selection", hook_selection)
    winning_hook = hook_selection.get("selected_hook") or {}

    # Step 2–4: Draft the 1,250–1,350 word spoken-word script
    system_instruction = (
        "You write spoken-word YouTube scripts about psychology and philosophy for a general audience "
        f"on the channel '{style['brand_name']}'. Follow EVERY rule in the editorial guide:\n\n{guide}\n\n"
        "OUTPUT STRUCTURE & SCHEMA DISCIPLINE:\n"
        "1. Write 20 to 24 beats spanning clean numbered editorial sections (`01 · ...` through `06 · ...`). Set `beat_role` (`hook`, `story`, `body_1`..`body_4`, `tool`, `ending`) SEPARATELY from `chapter_display_title` (e.g. `01 · THE WARNING`). NEVER put raw draft labels (`STORY`, `BODY`, `TOOL`, `ENDING`, `TBD`) in `chapter_display_title`.\n"
        "2. BEAT 1 HOOK RULE: Beat 1 (0-15s) MUST use the selected winning hook opening with present-day tension, NEVER a chronological date/year.\n"
        "3. Every Body section MUST open with a 1-sentence spoken narrative bridge linking the previous section's tension to the next story (never open with a dry date). Never repeat case facts across paragraphs or beats in the same section.\n"
        "4. TARGET LENGTH: Total narration MUST be 1,250 to 1,350 words (~8.5 to 9.3 minutes at 145 wpm) — add concrete scenes, numbers, decision-makers, or outcomes; NEVER pad by restating a previous sentence.\n"
        "5. TOOL & HOOK/ENDING: Never refer to paper craft props ('paper dolls', 'paper figures', 'paper cutout', 'wooden desk') in narration; anchor the Hook and Ending in the story's real-world central object (e.g., Bonhoeffer's Christmas letter and pen). Tie the `Tool` section explicitly to the script's hopeful empirical turning point (e.g., Asch's single dissenting ally). Final line MUST be a plain statement under 15 words tied to the hook (NOT an imperative and NOT a question).\n"
        "6. VERIFY LIST: List EVERY name, date, number, and event in the script (including any factual claims in the opening hook) with confidence ('high' ONLY for FACT SHEET confirmed items; 'medium'/'low' for memory items; 'new' for anything added outside the Fact Sheet).\n"
        "7. FACTUAL GROUNDING: Cross-check every date, quote attribution, study year, percentage, and historical event against `fact_sheet`, `verified_references`, and `pre_draft_fact_evidence`; never repeat quotes flagged as misattributed/disputed, and never fabricate unverified precision."
    )

    prompt_payload: dict[str, Any] = {
        "target_project_slug": target_slug,
        "source_video_ids": video_ids,
        "selected_title": selected_title,
        "selected_hook": winning_hook,
        "fact_sheet": active_fact_sheet,
        "research_brief": brief.model_dump(),
        "verified_references": verified_references,
    }
    if pre_draft_fact_evidence:
        prompt_payload["pre_draft_fact_evidence"] = pre_draft_fact_evidence
    prompt = (
        "Write a complete 1,250-1,350 word spoken-word script strictly matching the Fact Sheet, Research Brief, Selected Hook, and Verified References "
        "(tell each dated event once in true order, name decision-makers and outcomes for every case, never pad by restating sentences):\n"
        + json.dumps(prompt_payload, indent=2)
    )

    run_ctx.progress(50, f"Drafting 1,250-1,350w spoken script ({model_chain[0]})...")
    script, model_used = generate_structured_with_fallback(
        models=model_chain,
        system_instruction=system_instruction,
        prompt=prompt,
        schema_cls=ExpandedScript,
        stage="expand",
        ctx=run_ctx,
        progress_pct=50,
    )

    # Ensure defaults before Step 5 audit
    if not script.verify_list:
        script.verify_list = _default_verify_items(brief)
    if not script.central_metaphor.strip():
        script.central_metaphor = brief.paper_collage_central_metaphor
    if not script.source_books_and_theories:
        script.source_books_and_theories = _format_source_books(brief, verified_references)

    if len(script.beats) >= 8 and sum(len(b.narration.split()) for b in script.beats) < 1250:
        script = _expand_short_beats(script, brief, active_fact_sheet, model_chain, run_ctx, guide=guide)

    # Step 5: Self-Check & up to 2 Targeted Beat-Expansion / Offending-Beat Fix Passes
    best_script = script
    best_audit = audit_script_quality(script, brief)
    for attempt in range(2):
        if best_audit["passed"]:
            break
        if len(best_script.beats) >= 8:
            cand_script = best_script
            if best_audit["word_count"] < 1250:
                run_ctx.progress(
                    72 + (attempt * 10),
                    f"Step 5 pass {attempt + 1}/2: expanding short beats toward 1,250-1,350w...",
                )
                cand_script = _expand_short_beats(cand_script, brief, active_fact_sheet, model_chain, run_ctx, guide=guide)
                cand_audit = audit_script_quality(cand_script, brief)
            else:
                cand_audit = best_audit
            if not cand_audit["passed"]:
                run_ctx.progress(
                    76 + (attempt * 10),
                    f"Step 5 pass {attempt + 1}/2: patching {len(cand_audit['issues'])} remaining audit note(s)...",
                )
                patched_script = _patch_offending_beats(
                    cand_script, cand_audit, brief, active_fact_sheet, model_chain, run_ctx, guide=guide
                )
                patched_audit = audit_script_quality(patched_script, brief)
                if not (cand_audit["word_count"] >= 1250 and patched_audit["word_count"] < 1250):
                    if (len(patched_audit["issues"]), abs(patched_audit["word_count"] - 1300)) <= (
                        len(cand_audit["issues"]),
                        abs(cand_audit["word_count"] - 1300),
                    ):
                        cand_script = patched_script
                        cand_audit = patched_audit
            if not (best_audit["word_count"] >= 1250 and cand_audit["word_count"] < 1250):
                if (
                    cand_audit["word_count"] >= 1250 > best_audit["word_count"]
                    or (len(cand_audit["issues"]), abs(cand_audit["word_count"] - 1300))
                    <= (len(best_audit["issues"]), abs(best_audit["word_count"] - 1300))
                ):
                    best_script = cand_script
                    best_audit = cand_audit
            continue
        run_ctx.progress(
            72 + (attempt * 10),
            f"Step 5 self-check pass {attempt + 1}/2 found {len(best_audit['issues'])} issue(s) — rewriting cleanly...",
        )
        rewrite_prompt = (
            "Your draft failed the Step 5 self-check audit on these exact points:\n"
            + "\n".join(f"- {iss}" for iss in best_audit["issues"])
            + "\n\nRewrite the script to fix EVERY issue above while following the Editorial Guide:\n"
            "- KEEP 20 to 24 beats totaling 1,250 to 1,350 words — NEVER pad by restating a previous sentence or repeating case facts within the same section.\n"
            "- Never mention paper craft props ('paper dolls', 'paper figures', 'paper cutout', 'wooden desk') in spoken narration.\n"
            "- Open every Body section with a 1-sentence spoken narrative bridge (no dry date openers, no consecutive-beat repetition).\n"
            "- Tie `Tool` explicitly to the script's hopeful empirical turning point.\n"
            "- End directly on a plain declarative statement UNDER 15 WORDS tied to the hook (NOT an imperative command, NOT a question, NO trailing tagline).\n\n"
            f"Fact Sheet:\n{active_fact_sheet}\n\n"
            f"Research Brief:\n{brief.model_dump_json(indent=2)}\n\n"
            f"Draft to rewrite:\n{best_script.model_dump_json(indent=2)}"
        )
        try:
            cand_script, cand_model = generate_structured_with_fallback(
                models=model_chain,
                system_instruction=system_instruction,
                prompt=rewrite_prompt,
                schema_cls=ExpandedScript,
                stage="expand",
                ctx=run_ctx,
                progress_pct=75 + (attempt * 10),
            )
            _scrub_em_dashes(cand_script)
            if not cand_script.verify_list:
                cand_script.verify_list = best_script.verify_list or _default_verify_items(brief)
            if not cand_script.source_books_and_theories:
                cand_script.source_books_and_theories = best_script.source_books_and_theories
            cand_wc = sum(len(b.narration.split()) for b in cand_script.beats)
            if len(cand_script.beats) >= 8 and cand_wc < 1250:
                cand_script = _expand_short_beats(cand_script, brief, active_fact_sheet, model_chain, run_ctx, guide=guide)
            cand_audit = audit_script_quality(cand_script, brief)
            # Never drop below 1250 words if best_script already met the floor; otherwise adopt fewer issues / closer to 1300
            if not (best_audit["word_count"] >= 1250 and cand_audit["word_count"] < 1250):
                if (len(cand_audit["issues"]), abs(cand_audit["word_count"] - 1300)) <= (
                    len(best_audit["issues"]),
                    abs(best_audit["word_count"] - 1300),
                ):
                    best_script = cand_script
                    best_audit = cand_audit
                    model_used = cand_model
        except Exception:
            break
    if len(best_script.beats) >= 8 and best_audit["word_count"] < 1250:
        topped_script = _expand_short_beats(best_script, brief, active_fact_sheet, model_chain, run_ctx, guide=guide)
        topped_audit = audit_script_quality(topped_script, brief)
        if topped_audit["word_count"] > best_audit["word_count"] and (
            len(topped_audit["issues"]) <= len(best_audit["issues"]) or topped_audit["word_count"] >= 1250
        ):
            best_script = topped_script
            best_audit = topped_audit
    script = best_script

    run_ctx.progress(92, "Running final audit, chapter guard, binge bridge & saving storyboard...")
    if selected_title and not script.working_title.strip():
        script.working_title = selected_title
    elif selected_title and has_llm_title_candidates:
        if selected_title not in script.alt_titles and script.working_title != selected_title:
            script.alt_titles = [script.working_title, *script.alt_titles][:2]
            script.working_title = selected_title
    script.selected_hook_claims = list(winning_hook.get("factual_claims") or [])
    enforce_clean_chapter_titles(script, target_slug, model_chain=model_chain, ctx=run_ctx)
    next_topic = _lookup_next_queued_topic(video_ids)
    append_binge_bridge(script, next_topic)
    _scrub_em_dashes(script)
    for b in script.beats:
        b.duration_est_sec = max(8, min(60, round((len(b.narration.split()) / SPOKEN_WPM) * 60.0) or 15))
    actual_words = sum(len(b.narration.split()) for b in script.beats)
    script.project_slug = target_slug
    script.source_video_ids = video_ids
    script.estimated_word_count = actual_words
    if not script.essence_summary.strip():
        script.essence_summary = brief.core_philosophical_thesis
    if not script.central_metaphor.strip():
        script.central_metaphor = brief.paper_collage_central_metaphor
    if not script.fresh_analogies_used:
        script.fresh_analogies_used = brief.fresh_story_angles[:2]
    if not script.source_books_and_theories:
        script.source_books_and_theories = _format_source_books(brief, verified_references)
    if not script.verify_list:
        script.verify_list = _default_verify_items(brief)

    quality_audit = audit_script_quality(script, brief)
    originality = check_originality([s["transcript"] for s in sources], brief, script)

    (pdir / "02_script" / "essence_brief.json").write_text(
        json.dumps(
            {
                "brief": brief.model_dump(),
                "verified_references": verified_references,
                "pre_draft_fact_evidence": pre_draft_fact_evidence,
                "originality": originality,
                "quality_audit": quality_audit,
                "model_used": model_used,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    write_script_outputs(
        pdir / "02_script",
        script,
        prefix="script",
        originality=originality,
        quality_audit=quality_audit,
    )

    for vid in video_ids:
        try:
            update_video_status(vid, "expanded")
        except Exception:
            if sources_override is None:
                raise

    expand_details: dict[str, Any] = {
        "source_video_ids": video_ids,
        "word_count": actual_words,
        "beats": len(script.beats),
        "working_title": script.working_title,
        "originality": originality,
        "quality_audit": quality_audit,
        "model_used": model_used,
    }
    update_project_state(target_slug, "expand", "done", expand_details)

    if not auto_factcheck:
        run_ctx.progress(
            100,
            f"Expanded {actual_words}w ({quality_audit['est_duration_label']} @ 145 wpm) using {model_used}",
        )
        return pdir, script

    run_ctx.progress(100, f"Draft ready ({actual_words}w); starting integrated Web Fact-Check...")
    try:
        _, verified_claims, verified_script = _run_integrated_factcheck(
            target_slug,
            ctx=root_ctx.sub_context(70.0, 99.0, "Fact-Check: "),
        )
        verified_audit = audit_script_quality(verified_script, brief)
        issues_found = sum(1 for r in verified_claims if r.verdict != "VERIFIED")
        issues_fixed = sum(1 for r in verified_claims if r.verdict != "VERIFIED" and getattr(r, "fixed", False))
        update_project_state(
            target_slug,
            "expand",
            "done",
            {
                **expand_details,
                "word_count": verified_script.estimated_word_count,
                "beats": len(verified_script.beats),
                "working_title": verified_script.working_title,
                "quality_audit": verified_audit,
                "factcheck_combined": True,
                "factcheck_total_claims": len(verified_claims),
                "factcheck_issues_found": issues_found,
                "factcheck_issues_fixed": issues_fixed,
            },
        )
        root_ctx.progress(
            100,
            f"Expanded {verified_script.estimated_word_count}w & fact-checked "
            f"({len(verified_claims)} claims, {issues_fixed}/{issues_found} issue(s) auto-fixed) using {model_used}",
        )
        return pdir, verified_script
    except JobCancelled:
        raise
    except Exception as exc:
        logger.warning("Combined fact-check failed for '%s': %s", target_slug, exc)
        update_project_state(
            target_slug,
            "expand",
            "done",
            {
                **expand_details,
                "factcheck_combined": False,
                "factcheck_error": str(exc),
            },
        )
        root_ctx.progress(
            100,
            f"Expanded {actual_words}w using {model_used} (auto fact-check skipped: {exc})",
        )
        return pdir, script


def regenerate_project_script(
    slug: str,
    model: str | None = None,
    ctx: RunContext | None = None,
    auto_factcheck: bool = True,
) -> tuple[Path, ExpandedScript, dict[str, Any]]:
    """Regenerate a project's script from its sources, reset stale downstream artifacts, and optionally run combined fact-check."""
    root_ctx = ctx or NOOP_CTX
    expand_ctx = root_ctx.sub_context(0.0, 68.0) if auto_factcheck else root_ctx
    pdir = project_dir(slug)
    source_path = pdir / "01_source" / "source.json"
    saved_sources: list[dict[str, Any]] | None = None
    video_ids: list[str] = []

    if source_path.exists():
        loaded = json.loads(source_path.read_text(encoding="utf-8"))
        if isinstance(loaded, list) and loaded:
            saved_sources = loaded
            video_ids = [str(item.get("video_id") or f"src_{idx + 1}") for idx, item in enumerate(loaded)]

    if not video_ids:
        raw_script_path = pdir / "02_script" / "script.json"
        if raw_script_path.exists():
            script_data = json.loads(raw_script_path.read_text(encoding="utf-8"))
            video_ids = [str(v) for v in (script_data.get("source_video_ids") or []) if v]
        if not video_ids:
            state = load_project_state(slug)
            video_ids = [str(v) for v in ((state.get("stages") or {}).get("expand", {}).get("source_video_ids") or []) if v]

    if not video_ids:
        raise FileNotFoundError(
            f"No source transcripts or source_video_ids found for project '{slug}'."
        )

    out_dir, script = expand_from_bank(
        video_ids=video_ids,
        slug=slug,
        model=model,
        ctx=expand_ctx,
        sources_override=saved_sources,
        auto_factcheck=False,
        pre_draft_factcheck=auto_factcheck,
    )
    reset_info = reset_downstream_after_script_regen(slug)

    if auto_factcheck:
        expand_stage = dict((load_project_state(slug).get("stages") or {}).get("expand") or {})
        expand_stage.pop("status", None)
        expand_stage.pop("updated_at", None)
        try:
            _, verified_claims, verified_script = _run_integrated_factcheck(
                slug,
                ctx=root_ctx.sub_context(70.0, 99.0, "Fact-Check: "),
            )
            issues_found = sum(1 for r in verified_claims if r.verdict != "VERIFIED")
            issues_fixed = sum(1 for r in verified_claims if r.verdict != "VERIFIED" and getattr(r, "fixed", False))
            script = verified_script
            reset_info["factcheck_rerun"] = True
            reset_info["factcheck_total_claims"] = len(verified_claims)
            reset_info["factcheck_issues_found"] = issues_found
            reset_info["factcheck_issues_fixed"] = issues_fixed
            update_project_state(
                slug,
                "expand",
                "done",
                {
                    **expand_stage,
                    "word_count": verified_script.estimated_word_count,
                    "beats": len(verified_script.beats),
                    "working_title": verified_script.working_title,
                    "factcheck_combined": True,
                    "factcheck_total_claims": len(verified_claims),
                    "factcheck_issues_found": issues_found,
                    "factcheck_issues_fixed": issues_fixed,
                },
            )
            root_ctx.progress(
                100,
                f"Regenerated {verified_script.estimated_word_count}w & fact-checked "
                f"({len(verified_claims)} claims, {issues_fixed}/{issues_found} issue(s) auto-fixed)",
            )
        except JobCancelled:
            raise
        except Exception as exc:
            logger.warning("Combined fact-check after regeneration failed for '%s': %s", slug, exc)
            reset_info["factcheck_rerun"] = False
            reset_info["factcheck_error"] = str(exc)
            update_project_state(
                slug,
                "expand",
                "done",
                {
                    **expand_stage,
                    "factcheck_combined": False,
                    "factcheck_error": str(exc),
                },
            )
            root_ctx.progress(
                100,
                f"Regenerated {script.estimated_word_count}w (auto fact-check skipped: {exc})",
            )

    return out_dir, script, reset_info


def write_script_outputs(
    out_dir: Path,
    script: ExpandedScript,
    prefix: str = "script",
    originality: dict[str, Any] | None = None,
    quality_audit: dict[str, Any] | None = None,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{prefix}.json").write_text(script.model_dump_json(indent=2), encoding="utf-8")

    audit = quality_audit or audit_script_quality(script)
    est_min = round(script.estimated_word_count / SPOKEN_WPM, 2)

    orig_line = ""
    if originality:
        orig_line = (
            f"- **Originality Check:** {'PASSED' if originality.get('passed') else 'REVIEW'} "
            f"(5-gram overlap: {originality.get('ngram_overlap_pct')}%, "
            f"flagged examples: {len(originality.get('flagged_examples', []))})"
        )

    audit_line = (
        f"- **Step-5 Quality Audit:** {'PASSED' if audit.get('passed') else 'NOTES'} "
        f"(Duration @ 145 wpm: {audit.get('est_duration_label')}, "
        f"Em dashes: {audit.get('em_dash_count')}, "
        f"Verify items: {audit.get('verify_items_count')})"
    )

    lines = [
        f"# {script.working_title}",
        "",
        f"- **Slug:** `{script.project_slug}`",
        f"- **Source TikTok IDs:** {', '.join(script.source_video_ids)}",
        f"- **Word Count:** {script.estimated_word_count} (~{est_min:.1f} min / {audit.get('est_duration_label')} at 145 wpm)",
        f"- **Short Title:** {script.short_title}",
        f"- **Core Thesis:** {script.essence_summary or '_See brief_'}",
        f"- **Central Metaphor:** {script.central_metaphor or '_See brief_'}",
        f"- **Theory & Source Books:** {' | '.join(script.source_books_and_theories) if script.source_books_and_theories else '_None listed_'}",
        f"- **Real Cases / Anchors:** {' | '.join(script.fresh_analogies_used) if script.fresh_analogies_used else '_None listed_'}",
        f"- **Hook Rationale:** {script.new_hook_rationale}",
        f"- **Alt Titles:** {' | '.join(script.alt_titles)}",
        audit_line,
    ]
    if orig_line:
        lines.append(orig_line)
    if audit.get("issues"):
        lines.append(f"- **Audit Notes:** {' ; '.join(audit['issues'])}")
    lines.extend(["", "---", ""])

    # Group beats sequentially by section to compute timestamps and word counts cleanly
    sections: list[tuple[str, list[VisualBeat]]] = []
    for beat in script.beats:
        if not sections or sections[-1][0] != beat.chapter:
            sections.append((beat.chapter, [beat]))
        else:
            sections[-1][1].append(beat)

    cursor_sec = 0.0
    for section_name, sec_beats in sections:
        sec_words = sum(len(b.narration.split()) for b in sec_beats)
        sec_dur = (sec_words / SPOKEN_WPM) * 60.0 if sec_words else sum(b.duration_est_sec for b in sec_beats)
        lines.append(
            f"## {section_name} [{_format_mmss(cursor_sec)} - {_format_mmss(cursor_sec + sec_dur)}] ({sec_words} words)\n"
        )
        for beat in sec_beats:
            b_words = len(beat.narration.split())
            b_dur = (b_words / SPOKEN_WPM) * 60.0 if b_words else float(beat.duration_est_sec)
            short_badge = " **[SHORT HIGHLIGHT]**" if beat.is_short_highlight else ""
            narrator_badge = " `[Narrator]`" if beat.narrator_present else ""
            lines.append(
                f"### {beat.beat_id} [{_format_mmss(cursor_sec)} - {_format_mmss(cursor_sec + b_dur)}] "
                f"({beat.asset_type.upper()}, {b_words}w){short_badge}{narrator_badge}\n"
                f"**[VISUAL — Paper Cut-Out]:** {beat.subject}. {beat.action} "
                f"(Props: {', '.join(beat.props)}; Framing: {beat.framing})\n\n"
                f"> {beat.narration}\n"
            )
            cursor_sec += b_dur

    if script.verify_list:
        lines.extend(["---", "", "## VERIFY List", ""])
        for idx, item in enumerate(script.verify_list, start=1):
            lines.append(
                f"{idx}. **[{item.confidence.upper()}]** {item.claim} *(Check: {item.source_to_check})*"
            )
        lines.append("")

    (out_dir / f"{prefix}.md").write_text("\n".join(lines), encoding="utf-8")


_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*\})\s*```", re.DOTALL | re.IGNORECASE)


def _extract_json_object(raw_text: str) -> dict[str, Any]:
    """Extract and parse a JSON object from raw text or Markdown code fences."""
    text = (raw_text or "").strip()
    if not text:
        raise ValueError("Empty JSON response.")
    fenced = _JSON_FENCE_RE.search(text)
    if fenced:
        candidate = fenced.group(1).strip()
    else:
        start = text.find("{")
        end = text.rfind("}")
        if start == -1 or end == -1 or end < start:
            raise ValueError("Could not find a JSON object `{...}` in the response.")
        candidate = text[start : end + 1]
    try:
        parsed = json.loads(candidate)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON payload: {exc}") from exc
    if not isinstance(parsed, dict):
        raise ValueError("Parsed JSON root must be an object.")
    return parsed


def _load_expand_sources(
    video_ids: list[str],
    slug: str | None = None,
    sources_override: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    sources: list[dict[str, Any]] = []
    if sources_override is not None:
        for row in sources_override:
            if not (row.get("transcript") or "").strip():
                raise ValueError(f"Source '{row.get('video_id', '?')}' has an empty transcript.")
            sources.append(dict(row))
        return sources

    saved_by_id: dict[str, dict[str, Any]] = {}
    if slug:
        for fname in ("source_transcripts.json", "source.json"):
            saved_source_path = project_dir(slug) / "01_source" / fname
            if saved_source_path.exists():
                for item in json.loads(saved_source_path.read_text(encoding="utf-8")):
                    if isinstance(item, dict) and item.get("video_id"):
                        saved_by_id[str(item["video_id"])] = item
    for vid in video_ids:
        row = get_video(vid) or saved_by_id.get(vid)
        if not row:
            raise ValueError(f"Video ID '{vid}' not found in transcript bank.")
        if not (row.get("transcript") or "").strip():
            raise ValueError(f"Video ID '{vid}' has an empty transcript.")
        sources.append(row)
    return sources


def build_gemini_web_expand_prompt(
    video_ids: list[str],
    slug: str | None = None,
    sources_override: list[dict[str, Any]] | None = None,
    include_web_fact_sheet: bool = False,
) -> dict[str, Any]:
    """Build a self-contained prompt for expanding + hooking + packaging in Gemini Web."""
    sources = _load_expand_sources(video_ids, slug=slug, sources_override=sources_override)
    project_slug = _slugify(slug) if slug else _slugify(sources[0].get("title") or sources[0]["video_id"])
    pdir = project_dir(project_slug)
    (pdir / "01_source").mkdir(parents=True, exist_ok=True)
    (pdir / "02_script").mkdir(parents=True, exist_ok=True)

    source_payload = [
        {
            "video_id": str(s.get("video_id", "")),
            "handle": s.get("handle", ""),
            "url": s.get("url", ""),
            "title": s.get("title", ""),
            "caption": s.get("caption", ""),
            "transcript": s["transcript"],
        }
        for s in sources
    ]
    (pdir / "01_source" / "source_transcripts.json").write_text(
        json.dumps(source_payload, indent=2), encoding="utf-8"
    )
    (pdir / "01_source" / "source.json").write_text(
        json.dumps(source_payload, indent=2), encoding="utf-8"
    )

    fact_sheet_path = pdir / "01_source" / "fact_sheet.md"
    fact_sheet = fact_sheet_path.read_text(encoding="utf-8").strip() if fact_sheet_path.exists() else ""
    if include_web_fact_sheet and not fact_sheet:
        try:
            topic_terms = [str(s.get("title") or "").strip() for s in source_payload if s.get("title")]
            if topic_terms:
                refs = lookup_books_and_theories(topic_terms[:3])
                if refs:
                    fact_sheet = "\n".join(
                        f"- {r.get('title', '')} ({r.get('author', '')} {r.get('year', '')}): {r.get('summary', '')}"
                        for r in refs[:6]
                    )
                    fact_sheet_path.write_text(fact_sheet, encoding="utf-8")
        except Exception as exc:
            logger.debug("Optional web fact sheet lookup skipped: %s", exc)

    guide = load_channel_guide()
    if not fact_sheet:
        guide = re.sub(
            r"^- \*\*Fact Sheet Rule:\*\*.*$",
            "- **Verification Discipline (`verify_list`):** Rely on verifiable primary studies, published books, and documented historical records, and log every concrete claim, date, study number, or quote in `verify_list` (marked `new` or `medium`/`high` as appropriate) for downstream `factcheck.py` verification.",
            guide,
            flags=re.MULTILINE,
        )
    style = load_style_bible()
    palette = (style.get("palette") or style.get("colors") or {}) if isinstance(style, dict) else {}
    banned_tropes = [str(t).strip() for t in (style.get("banned_generic_tropes") or []) if str(t).strip()] if isinstance(style, dict) else []
    if not banned_tropes:
        banned_tropes = ["fountain pen", "wax seal", "figure on a pedestal", "abstract gray blocks"]
    next_topic = _clean_bridge_concept(_lookup_next_queued_topic(video_ids)) or "Paper Philosophy series"

    sections: list[str] = [
        "# Paper Philosophy — Gemini Web Expansion & Hook Generation Prompt",
        "",
        "Act as lead scriptwriter and researcher for **Paper Philosophy**.",
        "Write a complete, original, fact-grounded **8.6–10.5 minute** spoken essay from the source TikTok transcript(s) below.",
        "",
        "## 1. HARD LENGTH & DEPTH BUDGET (MANDATORY)",
        "- **STRICT MINIMUM:** `1,250 words` across all beats (`>= 8.6 min` @ `145 wpm`). Any draft under `1,250 words` FAILS.",
        "- **TARGET RANGE:** `1,300–1,500 words` (`9.0–10.3 min` @ `145 wpm`) across `22–26` beats. **HARD CAP:** `1,600 words` (`11.0 min`).",
        "- **PER-BEAT WORD BUDGET:** `B01` (Hook) = `25–40 words`. Body/story/analysis/tool/ending beats `B02..B25` MUST be **`55–68 words EACH`** (never thin `35–45 word` summaries).",
        "- **NO FLUFF / NO PADDING:** Reach `55–68 words` per beat using concrete biographical details, exact study setups and sample numbers, named real-world stakes, everyday workplace/life moments, and honest critic counterpoints.",
        "- **PRE-OUTPUT SELF-CHECK:** Before outputting JSON, sum the word counts of every `beats[i].spoken_text`. If total `< 1,250 words`, deepen every beat under `55 words` with concrete evidence until total reaches `1,300–1,500 words`.",
        "",
        "## 2. Editorial & Style Guidelines",
        guide.strip(),
        "",
        f"- **Brand Palette:** {json.dumps(palette) if palette else '#F3EBDD cream, #2B2B2B charcoal, #C4684A terracotta, #8FA88A sage, #D4A23C ochre'}",
        f"- **Strictly Banned Phrases:** {', '.join(BANNED_PHRASES[:30])}",
        f"- **Banned Generic Visual Tropes (UNLESS literally mentioned in that beat's narration):** {', '.join(banned_tropes)}",
        "- **Chapter Cards (`chapter_display_title`):** ALWAYS numbered editorial headings like `01 · THE WARNING`, `02 · THE EXPERIMENT`. NEVER output raw role names (`STORY`, `BODY`, `TOOL`, `ENDING`, `TBD`).",
        "- **Voice Register (`voice_style`):** Use one of `hook`, `story`, `stats`, `habit`.",
        "- **Spoken Text Only (`spoken_text`):** Output ONLY `spoken_text` per beat. Em-dashes `—` are allowed ONLY in `spoken_text` for natural TTS pauses; keep standard digits and symbols (`1951`, `32%`, `53°F`, `32% → 5%`) so derived `display_text` retains exact tokens for `flow_pack.py` `data_card` detection (Python runs `normalize_spoken_text()` only when building the TTS input). Do NOT duplicate text into `narration` or `display_text` — Python automatically generates scrubbed `display_text` and `narration` on import.",
        "- **Opening Hook Rules (`0–15s`):**",
        "  - Generate **5 distinct hook candidates** (`H1..H5`) across `paradox`, `modern_stakes`, and `unsettling_question`.",
        "  - Opening sentence MUST be <= 25 words, open with present-day tension/paradox with ZERO calendar years/dates in the first 15 seconds, never open with 'Imagine...' or 'Picture...', and create immediate curiosity tension.",
        "  - Score all 5 (`tension_score`, `clarity_score`, `novelty_score`, `groundedness_score` from 0-10) and place the winning hook in beat `B01`.",
        f"- **Closing & Binge Bridge (`binge_bridge_target`):** Close the Ending on a <15-word declarative hook callback, optionally followed by one 8–10s Binge Bridge sentence toward `{next_topic}`. Reuse the exact time and setting detail from the earlier everyday scene (no 11 p.m. vs. 2 a.m. drift).",
        "- **Titles (`working_title` & `alt_titles`):** At least 2 of the 3 titles (`working_title` plus `alt_titles`) MUST pair `packaging.named_concept` (or the central thinker's name) with curiosity tension.",
        "- **Visual Beats (`asset_type`, `subject`, `props`):** Use `asset_type` in `{\"video\", \"still\", \"data_card\"}`. Cap `\"video\"` at `3–5` hero beats, and tag numeric, percentage, or two-group experiment beats as `\"data_card\"`. Keep `beats[].subject` and `beats[].props` strictly text-free: NEVER include text-rendering directives (`titled`, `marked`, `stamped`, `labeled`, or printed numbers/words).",
        "",
        "## 3. Source Transcript(s)",
        "```json",
        json.dumps(source_payload, indent=2),
        "```",
        "",
    ]
    next_sec = 4
    if fact_sheet:
        sections.extend([f"## {next_sec}. Existing Fact Sheet", fact_sheet, ""])
        next_sec += 1

    sections.extend(
        [
            f"## {next_sec}. Required Output Format",
            "Return **ONLY** a single ```json fenced code block matching this exact structure (output ONLY `spoken_text` per beat — omit `narration` and `display_text` to keep JSON compact):",
            "```json",
            json.dumps(
                {
                    "packaging": {
                        "named_concept": "Short concrete name of the core psychological/philosophical mechanism",
                        "counter_intuitive_twist": "One-sentence reversal that breaks intuition",
                        "signature_habit": "One concrete daily habit the viewer can execute today",
                        "thumbnail_concepts": [
                            "Focal paper cutout concept 1",
                            "Focal paper cutout concept 2",
                            "Focal paper cutout concept 3",
                        ],
                    },
                    "hook_candidates": [
                        {
                            "hook_id": "H1",
                            "hook_type": "paradox",
                            "text": "Opening hook text (20-40 words, no year/date)",
                            "factual_claims": ["Any verifiable claim inside this hook"],
                        }
                    ],
                    "hook_scores": [
                        {
                            "hook_id": "H1",
                            "tension_score": 9.0,
                            "clarity_score": 9.0,
                            "novelty_score": 8.5,
                            "groundedness_score": 9.0,
                            "rationale": "Brief reason",
                        }
                    ],
                    "script": {
                        "project_slug": project_slug,
                        "source_video_ids": [str(v) for v in video_ids],
                        "working_title": "Curiosity-driven YouTube title pairing packaging.named_concept (or central thinker) with tension",
                        "alt_titles": [
                            "Alternative title 1 pairing packaging.named_concept (or thinker) with curiosity tension",
                            "Alternative title 2",
                        ],
                        "new_hook_rationale": "Why H1 wins",
                        "short_title": "Punchy #Shorts title",
                        "essence_summary": "2-3 sentence thesis in plain Grade 8 English",
                        "central_metaphor": "Single concrete physical object from the story (never generic paper dolls or ungrounded fountain pen/pedestal tropes)",
                        "source_books_and_theories": ["Thinker / Study / Primary Book (Year)"],
                        "fresh_analogies_used": ["High-stakes real case", "Everyday relatable case"],
                        "verify_list": [
                            {"claim": "Concrete verifiable claim", "confidence": "high", "source_to_check": "Primary book or paper"}
                        ],
                        "selected_hook_claims": ["Factual claim in winning hook"],
                        "binge_bridge_target": next_topic,
                        "estimated_word_count": 1350,
                        "beats": [
                            {
                                "beat_id": "B01",
                                "chapter": "01 · THE PARADOX",
                                "beat_role": "hook",
                                "chapter_display_title": "01 · THE PARADOX",
                                "voice_style": "hook",
                                "spoken_text": "Winning hook spoken text (~25-40 words; em-dashes allowed here only; no years/dates)",
                                "duration_est_sec": 16,
                                "asset_type": "video",
                                "subject": "1-2 literal physical nouns directly from this beat's spoken_text (e.g. brass key beside two locked wooden doors); NEVER generic fountain pen/wax seal/pedestal/abstract blocks unless spoken, and NEVER titled/marked/stamped/labeled or printed numbers/words",
                                "action": "2D lateral paper motion across the frame (never Z-axis 'slides forward')",
                                "props": ["text-free physical noun 1 from spoken_text", "text-free physical noun 2 (never titled/marked/stamped/labeled)"],
                                "framing": "overhead_medium",
                                "mood": "quietly urgent",
                                "narrator_present": False,
                                "is_short_highlight": True,
                            },
                            {
                                "beat_id": "B02",
                                "chapter": "01 · THE PARADOX",
                                "beat_role": "story",
                                "chapter_display_title": "01 · THE PARADOX",
                                "voice_style": "story",
                                "spoken_text": "Model body beat at 55-68 words — anchor the thinker, city, year, and human stakes with concrete physical detail rather than vague summary. Name the room, the decision on the table, and what went wrong when people stayed silent. Close the beat on a crisp turn that pulls directly into the next scene.",
                                "duration_est_sec": 25,
                                "asset_type": "still",
                                "subject": "1-2 literal text-free physical nouns named in this beat's spoken_text (no titled/marked/stamped/labeled directives; banned_generic_tropes forbidden unless mentioned)",
                                "action": "Slow 3% push or 2D lateral paper shift",
                                "props": ["text-free noun 1 from beat", "text-free noun 2 from beat"],
                                "framing": "overhead_wide",
                                "mood": "reflective tension",
                                "narrator_present": False,
                                "is_short_highlight": False,
                            },
                            {
                                "beat_id": "B03",
                                "chapter": "02 · THE EXPERIMENT",
                                "beat_role": "body",
                                "chapter_display_title": "02 · THE EXPERIMENT",
                                "voice_style": "stats",
                                "spoken_text": "Model numeric or two-group experiment beat at 55-68 words — cite exact percentages or two-group comparisons (e.g. 75% vs 25%, or Half the class... while the other half...) so Python renders a clean HyperFrames data_card.",
                                "duration_est_sec": 24,
                                "asset_type": "data_card",
                                "subject": "1-2 literal text-free physical nouns from this beat's spoken_text (no titled/marked/stamped/labeled)",
                                "action": "Static data card callout",
                                "props": ["text-free noun 1 from beat"],
                                "framing": "overhead_medium",
                                "mood": "analytical",
                                "narrator_present": False,
                                "is_short_highlight": False,
                            },
                        ],
                    },
                },
                indent=2,
            ),
            "```",
        ]
    )
    prompt_text = "\n".join(sections)
    prompt_path = pdir / "02_script" / "gemini_web_expand_prompt.md"
    prompt_path.write_text(prompt_text, encoding="utf-8")
    return {
        "slug": project_slug,
        "video_ids": [str(v) for v in video_ids],
        "prompt": prompt_text,
        "prompt_path": str(prompt_path),
        "gemini_web_url": get_gemini_web_url(),
    }


def build_gemini_web_expand_prompt_for_project(
    slug: str,
    include_web_fact_sheet: bool = False,
) -> dict[str, Any]:
    """Build Gemini Web expand prompt for an existing project folder (0w or script regen)."""
    pdir = project_dir(slug)
    saved_sources: list[dict[str, Any]] = []
    for fname in ("source.json", "source_transcripts.json"):
        sp = pdir / "01_source" / fname
        if sp.exists():
            try:
                loaded = json.loads(sp.read_text(encoding="utf-8"))
                if isinstance(loaded, list) and loaded:
                    saved_sources = [s for s in loaded if isinstance(s, dict)]
                    break
            except Exception:
                pass

    if saved_sources:
        video_ids = [str(s.get("video_id") or slug) for s in saved_sources]
        return build_gemini_web_expand_prompt(
            video_ids=video_ids,
            slug=slug,
            sources_override=saved_sources,
            include_web_fact_sheet=include_web_fact_sheet,
        )

    video_ids: list[str] = []
    raw_script_path = pdir / "02_script" / "script.json"
    if raw_script_path.exists():
        try:
            script_data = json.loads(raw_script_path.read_text(encoding="utf-8"))
            video_ids = [str(v) for v in (script_data.get("source_video_ids") or []) if v]
        except Exception:
            pass
    if not video_ids:
        state = load_project_state(slug)
        video_ids = [
            str(v)
            for v in ((state.get("stages") or {}).get("expand", {}).get("source_video_ids") or [])
            if v
        ]
    if not video_ids:
        raise FileNotFoundError(
            f"No source transcripts or source_video_ids found for project '{slug}'."
        )
    return build_gemini_web_expand_prompt(
        video_ids=video_ids,
        slug=slug,
        include_web_fact_sheet=include_web_fact_sheet,
    )


def import_gemini_web_expand_json(
    raw_text: str,
    video_ids: list[str] | None = None,
    slug: str | None = None,
) -> tuple[Path, ExpandedScript]:
    """Validate and import Gemini Web expand JSON with full autonomous Sprint 1 checks."""
    payload = _extract_json_object(raw_text)
    if isinstance(payload.get("script"), dict):
        script_dict = dict(payload["script"])
        packaging = dict(payload.get("packaging") or {})
        raw_hooks = list(payload.get("hook_candidates") or [])
        raw_scores = list(payload.get("hook_scores") or [])
    else:
        script_dict = dict(payload)
        packaging = dict(payload.get("packaging") or {})
        raw_hooks = []
        raw_scores = []

    raw_slug = slug or script_dict.get("project_slug") or script_dict.get("working_title") or "essay"
    project_slug = _slugify(str(raw_slug))
    pdir = project_dir(project_slug)

    saved_sources: list[dict[str, Any]] = []
    for fname in ("source_transcripts.json", "source.json"):
        sp = pdir / "01_source" / fname
        if sp.exists():
            try:
                loaded = json.loads(sp.read_text(encoding="utf-8"))
                if isinstance(loaded, list):
                    saved_sources = [s for s in loaded if isinstance(s, dict)]
                    break
            except Exception:
                pass

    resolved_video_ids = [
        str(v)
        for v in (
            video_ids
            or script_dict.get("source_video_ids")
            or [s.get("video_id") for s in saved_sources if s.get("video_id")]
        )
        if str(v).strip()
    ]

    script_dict["project_slug"] = project_slug
    script_dict["source_video_ids"] = resolved_video_ids or ["gemini_web"]
    script_dict.setdefault("alt_titles", [])
    script_dict.setdefault("new_hook_rationale", "Generated via Gemini Web and autonomously gated.")
    script_dict.setdefault("short_title", f"{script_dict.get('working_title', project_slug)} #Shorts")
    beats_raw = script_dict.get("beats") or []
    for b in beats_raw:
        if isinstance(b, dict) and not (b.get("narration") or "").strip():
            spoken_src = str(b.get("spoken_text") or b.get("display_text") or "").strip()
            if spoken_src:
                b["narration"] = scrub_display_text(spoken_src)
    if "estimated_word_count" not in script_dict or not script_dict.get("estimated_word_count"):
        script_dict["estimated_word_count"] = sum(
            len(str(b.get("narration") or b.get("display_text") or b.get("spoken_text") or "").split())
            for b in beats_raw
            if isinstance(b, dict)
        )

    script = ExpandedScript.model_validate(script_dict)

    hook_selection: dict[str, Any] = {}
    if raw_hooks:
        candidates = [HookCandidate.model_validate(h) for h in raw_hooks]
        score_map: dict[str, HookJudgeScore] = {}
        for item in raw_scores:
            js = HookJudgeScore.model_validate(item)
            score_map[js.hook_id] = js
        hook_selection = _evaluate_hook_candidates(
            candidates=candidates,
            score_by_id=score_map,
            gen_model="gemini-web",
            judge_model="gemini-web" if score_map else "deterministic-rubric",
        )
        selected = hook_selection.get("selected_hook") or {}
        if selected.get("text") and script.beats:
            script.beats[0].narration = str(selected["text"]).strip()
            script.beats[0].spoken_text = ""
            script.beats[0].display_text = ""
            script.selected_hook_claims = list(selected.get("factual_claims") or script.selected_hook_claims)
            if not script.new_hook_rationale:
                script.new_hook_rationale = f"Auto-selected {selected.get('hook_id')} (score {selected.get('total_score')})"

    enforce_clean_chapter_titles(script, slug=project_slug, model_chain=None)
    populate_beat_texts(script)
    _scrub_em_dashes(script)

    next_topic = script.binge_bridge_target or _lookup_next_queued_topic(script.source_video_ids)
    append_binge_bridge(script, next_topic)
    script.estimated_word_count = sum(len(b.narration.split()) for b in script.beats)

    source_texts = [str(s.get("transcript", "")) for s in saved_sources if s.get("transcript")]
    originality = check_originality(source_texts, None, script) if source_texts else None
    quality_audit = audit_script_quality(script)

    out_dir = pdir / "02_script"
    write_script_outputs(
        out_dir,
        script,
        originality=originality,
        quality_audit=quality_audit,
    )

    if packaging:
        update_project_section(project_slug, "packaging", packaging)
    if hook_selection:
        update_project_section(project_slug, "hook_selection", hook_selection)

    update_project_state(
        project_slug,
        "expand",
        "done",
        {
            "generation_mode": "gemini_web",
            "model_used": "gemini-web",
            "source_video_ids": script.source_video_ids,
            "word_count": script.estimated_word_count,
            "beats": len(script.beats),
            "working_title": script.working_title,
            "originality": originality,
            "quality_audit": quality_audit,
        },
    )

    for vid in script.source_video_ids:
        try:
            update_video_status(vid, "expanded")
        except Exception as exc:
            logger.warning("Could not update bank status for '%s': %s", vid, exc)

    try:
        from .flow_pack import generate_flow_pack

        generate_flow_pack(project_slug, use_llm=False)
    except Exception as exc:
        logger.warning("Auto-compile flow pack after Gemini Web import skipped for '%s': %s", project_slug, exc)

    return pdir, script
