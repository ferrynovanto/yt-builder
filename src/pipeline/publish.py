"""Stage 7: YouTube metadata generation & YouTube Data API v3 uploader (16:9 + Short)."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from .config import BRAND_DIR, MODEL_FAST_CHAIN, ROOT_DIR, project_dir
from .expand import ExpandedScript
from .gemini_client import generate_structured_with_fallback
from .progress import NOOP_CTX, RunContext
from .state import load_project_state, update_project_state

YOUTUBE_SCOPES = ["https://www.googleapis.com/auth/youtube.upload"]

ThumbnailMode = Literal["text_free", "baked_text"]

_STATIC_VERBS_RE = re.compile(
    r"\b(balancing|resting(?:\s+neatly)?|sitting\s+neatly|aligned(?:\s+evenly)?|placed\s+side\s+by\s+side|standing\s+calmly)\b",
    re.I,
)
_HUMAN_ANCHOR_RE = re.compile(r"\b(silhouettes?|figures?|persons?|people|humans?)\b", re.I)
_PCT_LAYOUT_RE = re.compile(r"\b\d+(?:\.\d+)?\s*(?:%|\bpercent\b)", re.I)
_CLICHE_PROPS_RE = re.compile(
    r"\b(stacks?\s+of\s+books|piles?\s+of\s+books|light\s*bulbs?|(?:glowing|floating)\s+brains?)\b",
    re.I,
)


class YouTubeMetadata(BaseModel):
    title: str
    description: str
    tags: list[str] = Field(description="5-15 relevant YouTube tags")
    short_title: str
    short_description: str
    chapter_titles: list[str] = Field(
        default_factory=list,
        description="Viewer-friendly 3-7 word YouTube chapter titles matching each numbered chapter segment in order",
    )
    thumbnail_mode: str = "text_free"
    thumbnail_hook: str = ""
    thumbnail_prompt: str = Field(
        default="",
        description="16:9 YouTube thumbnail image prompt generated from brand/prompts/thumbnail_planner.md",
    )
    short_thumbnail_hook: str = ""
    short_thumbnail_prompt: str = Field(
        default="",
        description="9:16 YouTube Short hookable cover thumbnail image prompt generated from brand/prompts/thumbnail_planner.md",
    )
    named_concept: str = ""
    title_variants: list[str] = Field(default_factory=list)
    thumbnail_variants: list[dict[str, str]] = Field(default_factory=list)
    category_id: str = "27"  # Education


class ThumbnailPlan(BaseModel):
    thumbnail_hook: str = Field(
        default="",
        description="Only for baked_text mode: crisp 2-to-4-word ALL CAPS contrast hook; empty string for text_free mode",
    )
    thumbnail_prompt: str = Field(
        description="Complete 16:9 Google Flow thumbnail image-generation prompt following brand/prompts/thumbnail_planner.md"
    )


def load_thumbnail_planner_prompt() -> str:
    path = BRAND_DIR / "prompts" / "thumbnail_planner.md"
    if path.exists():
        return path.read_text(encoding="utf-8")
    return (
        "Convert a YouTube title and theme into a high-CTR 16:9 hand-cut paper collage thumbnail prompt "
        "anchored on the left side opening naturally into wide uncluttered cream cardstock across the right half, "
        "with physical visual tension and a faceless paper human silhouette."
    )


def lint_thumbnail_prompt(
    prompt: str,
    mode: ThumbnailMode = "text_free",
    hook: str = "",
    working_title: str = "",
) -> list[str]:
    """Validate a generated thumbnail prompt against Paper Philosophy thumbnail rules."""
    issues: list[str] = []
    txt = (prompt or "").strip()
    low = txt.lower()
    if not txt:
        issues.append("Thumbnail prompt is empty.")
        return issues

    if "center-weighted" in low:
        issues.append("Forbidden 'center-weighted' layout; anchor visual subject on the left side instead.")
    if re.search(r"\bcentered\b", low) and ("right" in low or "negative space" in low):
        issues.append(
            "Conflict: 'centered' used alongside 'right' / 'negative space'; anchor subject on the left side opening naturally across the right half."
        )

    pct_match = _PCT_LAYOUT_RE.search(txt)
    if pct_match:
        issues.append(
            f"Forbidden percentage number '{pct_match.group(0)}' in layout phrasing; say 'anchored on the left side, opening naturally into wide uncluttered cream cardstock across the right half' so no vertical split seam is drawn."
        )

    cliche_match = _CLICHE_PROPS_RE.search(txt)
    if cliche_match:
        issues.append(
            f"Banned cliché prop '{cliche_match.group(0)}'; depict the episode's actual psychological mechanism instead."
        )

    static_match = _STATIC_VERBS_RE.search(txt)
    if static_match:
        issues.append(f"Banned static verb '{static_match.group(0)}'; use active visual tension verbs instead.")

    if not _HUMAN_ANCHOR_RE.search(txt):
        issues.append("Missing human psychological anchor (include a faceless paper human silhouette or figure).")

    if "left" not in low or "right" not in low:
        issues.append("Must explicitly specify asymmetric layout (anchored on left side, open cream/strips across right half).")

    if mode == "text_free":
        if "title of" in low or (len((working_title or "").strip()) >= 8 and working_title.strip().lower() in low):
            issues.append("text_free mode must output ONLY pure imagery (no 'Title of ...' or raw video title text).")
        if "strictly no text, no letters, no numbers, no faces" not in low:
            issues.append("text_free mode must end with 'Strictly no text, no letters, no numbers, no faces.'")
    else:
        clean_hook = re.sub(r'^[\'"\u201c\u201d\u2018\u2019]+|[\'"\u201c\u201d\u2018\u2019]+$', "", (hook or "").strip())
        words = [w for w in clean_hook.split() if w]
        if len(words) < 2 or len(words) > 4:
            issues.append(f"baked_text thumbnail_hook must be 2-4 words (got {len(words)} words: '{clean_hook}').")
        elif clean_hook.lower() not in low:
            issues.append(f"baked_text prompt must explicitly include thumbnail_hook text '{clean_hook.upper()}'.")

    return issues


def _derive_fallback_hook(working_title: str) -> str:
    stop = {"why", "how", "what", "when", "the", "a", "an", "that", "which", "who", "of", "to", "in", "for", "and", "it"}
    words = [re.sub(r"[^A-Za-z0-9'?]", "", w).upper() for w in (working_title or "").split()]
    sig = [w for w in words if w and w.lower() not in stop]
    chosen = (sig[:3] if len(sig) >= 2 else [w for w in words if w][:3]) or ["HIDDEN", "COST?"]
    return " ".join(chosen[:4])


def _fallback_thumbnail_prompt(
    script: ExpandedScript,
    mode: ThumbnailMode = "text_free",
    hook: str = "",
) -> tuple[str, str]:
    key_beat = next((b for b in script.beats if b.is_short_highlight), script.beats[0] if script.beats else None)
    motif = (key_beat.subject if key_beat else "an oversized tilted paper monolith").strip().rstrip(".")
    base = (
        f"16:9 YouTube thumbnail, mixed-media hand-cut paper collage editorial illustration, "
        f"anchored on the left side with heavy terracotta and charcoal paper elements towering and weighing down over {motif}, "
        f"looming over a small faceless sage-green paper human silhouette trapped beneath the shadow, "
        f"opening naturally across the right half with layered matte cardstock cut-outs featuring visible torn and scissor-cut edges, "
        f"subtle masking-tape corners, light halftone print grain, crisp top-left paper drop shadows, flat 2D straight-on craft composition, "
        f"clean warm cream paper base framed by bold terracotta, charcoal, mustard, and sage green torn cardstock borders. "
    )
    if mode == "baked_text":
        clean_hook = re.sub(r'^[\'"\u201c\u201d\u2018\u2019]+|[\'"\u201c\u201d\u2018\u2019]+$', "", (hook or "").strip()).upper()
        h_words = [w for w in clean_hook.split() if w]
        if len(h_words) < 2 or len(h_words) > 4:
            clean_hook = _derive_fallback_hook(script.working_title)
        prompt = (
            base
            + f"Across the right half of the frame, stack high-contrast torn mustard and charcoal cardstock strips bearing "
            f"bold sans-serif ALL CAPS headline text {clean_hook}, strictly no faces."
        )
        return clean_hook, prompt

    prompt = (
        base
        + "Opening naturally into wide uncluttered blank warm cream cardstock across the right half for external typography. "
        + "Strictly no text, no letters, no numbers, no faces."
    )
    return "", prompt


def _strip_title_from_text_free_prompt(prompt: str, working_title: str) -> str:
    """Remove accidental 'Title of ...' or raw video title leaks when generating text_free imagery."""
    out = re.sub(r'\bTitle\s+of\s+["\'\u201c\u2018]?[^,.;:]+["\'\u201d\u2019]?\s*[,.:;-]?\s*', "", prompt, flags=re.I)
    wt = (working_title or "").strip()
    if len(wt) >= 6:
        out = re.sub(
            rf'(?:\brepresenting\b|\bfor\b|\babout\b|\bdepicting\b)?\s*["\'\u201c\u2018]?{re.escape(wt)}["\'\u201d\u2019]?\s*',
            " ",
            out,
            flags=re.I,
        )
    return re.sub(r"\s+", " ", out).strip(" ,;")


def generate_thumbnail_prompt(
    script: ExpandedScript,
    thumbnail_mode: ThumbnailMode = "text_free",
    ctx: RunContext | None = None,
) -> tuple[str, str]:
    """Generate and lint-verify a Google Flow 16:9 thumbnail prompt using brand/prompts/thumbnail_planner.md."""
    rules_md = load_thumbnail_planner_prompt()
    beat_lines = "\n".join(
        f"- {b.beat_id} ({b.chapter}): {b.subject} — {b.action} [mood={b.mood}]"
        for b in script.beats[:6]
    )
    mode_note = (
        "Typography Mode = `text_free`: leave `thumbnail_hook` empty string `\"\"`, keep imagery anchored on the left side "
        "opening naturally into wide uncluttered cream cardstock across the right half (NEVER mention percentages or 'Title of' or the raw title inside `thumbnail_prompt`), "
        "and end `thumbnail_prompt` with: `Strictly no text, no letters, no numbers, no faces.`"
        if thumbnail_mode == "text_free"
        else "Typography Mode = `baked_text`: output a 2-to-4-word ALL CAPS contrast hook in `thumbnail_hook` (NEVER the full video title), "
        "anchor the visual tension on the left side opening naturally into stacked torn high-contrast cardstock strips across the right half bearing those exact words (no percentages)."
    )
    base_prompt = (
        f"YouTube Title (for concept/hook planning only): {script.working_title}\n"
        f"Core Hook Rationale: {script.new_hook_rationale}\n"
        f"Key Script Beats:\n{beat_lines or 'None'}\n\n"
        f"{mode_note}\n"
        "Remember: depict the episode's psychological mechanism (no stacks of books/lightbulbs/brains), "
        "NEVER use percentages like 45% or 55%, NEVER use 'center-weighted', "
        "use active physical tension verbs, and include a faceless warm-gray or sage-green human silhouette."
    )

    retry_feedback = ""
    last_hook = ""
    for attempt in range(2):
        full_prompt = base_prompt if not retry_feedback else f"{base_prompt}\n\nFix ALL linter errors from previous attempt:\n{retry_feedback}"
        try:
            plan, _ = generate_structured_with_fallback(
                models=MODEL_FAST_CHAIN,
                system_instruction=rules_md,
                prompt=full_prompt,
                schema_cls=ThumbnailPlan,
                stage="default",
                ctx=ctx,
                progress_pct=25 + attempt * 5,
            )
        except Exception:
            break

        cand_prompt = re.sub(r"\s+", " ", (plan.thumbnail_prompt or "").strip())
        if thumbnail_mode == "text_free":
            cand_hook = ""
            cand_prompt = _strip_title_from_text_free_prompt(cand_prompt, script.working_title)
            if cand_prompt and "strictly no text, no letters, no numbers, no faces" not in cand_prompt.lower():
                cand_prompt = cand_prompt.rstrip(" .") + ". Strictly no text, no letters, no numbers, no faces."
        else:
            cand_hook = re.sub(
                r'^[\'"\u201c\u201d\u2018\u2019]+|[\'"\u201c\u201d\u2018\u2019]+$',
                "",
                (plan.thumbnail_hook or "").strip(),
            ).upper()
            last_hook = cand_hook or last_hook

        issues = lint_thumbnail_prompt(
            cand_prompt,
            mode=thumbnail_mode,
            hook=cand_hook,
            working_title=script.working_title,
        )
        if not issues:
            return cand_hook, cand_prompt
        retry_feedback = "\n".join(f"- {msg}" for msg in issues)

    return _fallback_thumbnail_prompt(script, mode=thumbnail_mode, hook=last_hook)


def lint_short_thumbnail_prompt(
    prompt: str,
    mode: ThumbnailMode = "text_free",
    hook: str = "",
    working_title: str = "",
) -> list[str]:
    """Validate a generated 9:16 YouTube Short thumbnail prompt."""
    issues: list[str] = []
    txt = (prompt or "").strip()
    low = txt.lower()
    if not txt:
        issues.append("Short thumbnail prompt is empty.")
        return issues

    if "9:16" not in low:
        issues.append("Short thumbnail prompt must explicitly specify '9:16' vertical format.")
    pct_match = _PCT_LAYOUT_RE.search(txt)
    if pct_match:
        issues.append(f"Forbidden percentage number '{pct_match.group(0)}' in layout phrasing.")
    cliche_match = _CLICHE_PROPS_RE.search(txt)
    if cliche_match:
        issues.append(f"Banned cliché prop '{cliche_match.group(0)}'; use the psychological conflict instead.")
    static_match = _STATIC_VERBS_RE.search(txt)
    if static_match:
        issues.append(f"Banned static verb '{static_match.group(0)}'; use provocative physical tension verbs.")
    if not _HUMAN_ANCHOR_RE.search(txt):
        issues.append("Missing human psychological anchor (include a faceless paper human silhouette or figure).")

    if mode == "text_free":
        if "title of" in low or (len((working_title or "").strip()) >= 8 and working_title.strip().lower() in low):
            issues.append("text_free mode must output ONLY pure imagery (no 'Title of ...' or raw video title text).")
        if "strictly no text, no letters, no numbers, no faces" not in low:
            issues.append("text_free mode must end with 'Strictly no text, no letters, no numbers, no faces.'")
    else:
        clean_hook = re.sub(r'^[\'"\u201c\u201d\u2018\u2019]+|[\'"\u201c\u201d\u2018\u2019]+$', "", (hook or "").strip())
        words = [w for w in clean_hook.split() if w]
        if len(words) < 2 or len(words) > 4:
            issues.append(f"baked_text short thumbnail_hook must be 2-4 words (got {len(words)} words: '{clean_hook}').")
        elif clean_hook.lower() not in low:
            issues.append(f"baked_text prompt must explicitly include thumbnail_hook text '{clean_hook.upper()}'.")

    return issues


def _fallback_short_thumbnail_prompt(
    script: ExpandedScript,
    short_title: str,
    mode: ThumbnailMode = "text_free",
    hook: str = "",
) -> tuple[str, str]:
    key_beat = next((b for b in script.beats if b.is_short_highlight), script.beats[0] if script.beats else None)
    motif = (key_beat.subject if key_beat else "an imposing ring of identical crowd masks").strip().rstrip(".")
    base = (
        f"9:16 vertical YouTube Short cover, mixed-media hand-cut paper collage editorial illustration, "
        f"anchored across the center-lower frame with {motif} towering and closing in on a lone faceless warm-gray paper human silhouette "
        f"pulling away from the conformist shadow, sharp diagonal tension, layered matte cardstock cut-outs with visible torn and scissor-cut edges, "
        f"subtle masking-tape corners, light halftone print grain, crisp top-left paper drop shadows, flat 2D straight-on craft composition, "
        f"bold terracotta, charcoal, mustard, and sage green torn cardstock borders over warm cream cardstock. "
    )
    if mode == "baked_text":
        clean_hook = re.sub(r'^[\'"\u201c\u201d\u2018\u2019]+|[\'"\u201c\u201d\u2018\u2019]+$', "", (hook or "").strip()).upper()
        h_words = [w for w in clean_hook.split() if w]
        if len(h_words) < 2 or len(h_words) > 4:
            clean_hook = _derive_fallback_hook(short_title or script.working_title)
        prompt = (
            base
            + f"Across the upper third of the vertical frame, stack jagged torn high-contrast charcoal and mustard cardstock strips bearing "
            f"bold sans-serif ALL CAPS provocative hook text {clean_hook}, strictly no faces."
        )
        return clean_hook, prompt

    prompt = (
        base
        + "Opening upward naturally into wide uncluttered blank warm cream cardstock across the upper third for Short hook typography. "
        + "Strictly no text, no letters, no numbers, no faces."
    )
    return "", prompt


def generate_short_thumbnail_prompt(
    script: ExpandedScript,
    short_title: str = "",
    short_angle: str = "",
    short_narration: str = "",
    thumbnail_mode: ThumbnailMode = "text_free",
    ctx: RunContext | None = None,
) -> tuple[str, str]:
    """Generate and lint-verify a provocative 9:16 YouTube Short cover prompt."""
    rules_md = load_thumbnail_planner_prompt()
    effective_title = (short_title or script.short_title or script.working_title).strip()
    mode_note = (
        "Format = `9:16 vertical YouTube Short cover` (`text_free` mode): leave `thumbnail_hook` empty string `\"\"`, "
        "anchor dramatic visual tension in the center-lower frame with a faceless human silhouette opening upward into uncluttered cream cardstock across the upper third "
        "(NEVER include percentages or the raw title), and end with `Strictly no text, no letters, no numbers, no faces.`"
        if thumbnail_mode == "text_free"
        else "Format = `9:16 vertical YouTube Short cover` (`baked_text` mode): output a sharp, slightly provocative/contrarian "
        "2-to-4-word ALL CAPS hook in `thumbnail_hook` (that creates instant curiosity or discomfort around the thesis, NEVER the full title), "
        "and render those exact words on stacked jagged torn high-contrast cardstock strips across the upper third above a center-lower dramatic conflict with a faceless human silhouette."
    )
    base_prompt = (
        f"YouTube Short Concept (for tension/hook planning only): {effective_title}\n"
        f"Main Essay Thesis: {script.working_title}\n"
        f"Provocative Angle: {short_angle or script.new_hook_rationale}\n"
        f"Short Narration Excerpt: {(short_narration or '')[:600] or 'None'}\n\n"
        f"{mode_note}\n"
        "Follow ## 9:16 YouTube Short Thumbnail Rules strictly: include '9:16', depict a sharp psychological conflict "
        "(never books/lightbulbs/brains, never percentages, never static verbs), and include a faceless human silhouette."
    )

    retry_feedback = ""
    last_hook = ""
    for attempt in range(2):
        full_prompt = base_prompt if not retry_feedback else f"{base_prompt}\n\nFix ALL linter errors from previous attempt:\n{retry_feedback}"
        try:
            plan, _ = generate_structured_with_fallback(
                models=MODEL_FAST_CHAIN,
                system_instruction=rules_md,
                prompt=full_prompt,
                schema_cls=ThumbnailPlan,
                stage="default",
                ctx=ctx,
                progress_pct=35 + attempt * 5,
            )
        except Exception:
            break

        cand_prompt = re.sub(r"\s+", " ", (plan.thumbnail_prompt or "").strip())
        if thumbnail_mode == "text_free":
            cand_hook = ""
            cand_prompt = _strip_title_from_text_free_prompt(cand_prompt, effective_title)
            cand_prompt = _strip_title_from_text_free_prompt(cand_prompt, script.working_title)
            if cand_prompt and "strictly no text, no letters, no numbers, no faces" not in cand_prompt.lower():
                cand_prompt = cand_prompt.rstrip(" .") + ". Strictly no text, no letters, no numbers, no faces."
        else:
            cand_hook = re.sub(
                r'^[\'"\u201c\u201d\u2018\u2019]+|[\'"\u201c\u201d\u2018\u2019]+$',
                "",
                (plan.thumbnail_hook or "").strip(),
            ).upper()
            last_hook = cand_hook or last_hook

        issues = lint_short_thumbnail_prompt(
            cand_prompt,
            mode=thumbnail_mode,
            hook=cand_hook,
            working_title=effective_title,
        )
        if not issues:
            return cand_hook, cand_prompt
        retry_feedback = "\n".join(f"- {msg}" for msg in issues)

    return _fallback_short_thumbnail_prompt(script, effective_title, mode=thumbnail_mode, hook=last_hook)


def _fmt_timestamp(seconds: float) -> str:
    total = max(0, int(seconds))
    m, s = divmod(total, 60)
    return f"{m}:{s:02d}"


_STRUCTURAL_CHAPTER_RE = re.compile(
    r"^(?:hook|story|intro(?:duction)?|tool|ending|outro|conclusion|body\s*\d*)$",
    re.I,
)


def _clean_spoken_line(text: str) -> str:
    txt = re.sub(r"\[[^\]]+\]", " ", text or "")
    txt = re.sub(r"[`*_]+", "", txt)
    return re.sub(r"\s+", " ", txt).strip()


def build_clean_subtitle_script(slug: str, branch: Literal["main", "short"] = "main") -> str:
    """Build pure spoken English (US) script paragraphs without timestamps/headings for YouTube auto-sync."""
    pdir = project_dir(slug)
    if branch == "short":
        spath = pdir / "short" / "01_script" / "short_script.json"
        if not spath.exists():
            raise FileNotFoundError(f"Missing Short script for '{slug}'.")
        payload = json.loads(spath.read_text(encoding="utf-8"))
        beats = payload.get("beats") or []
    else:
        verified = pdir / "03_factcheck" / "verified_script.json"
        raw = pdir / "02_script" / "script.json"
        spath = verified if verified.exists() else raw
        if not spath.exists():
            raise FileNotFoundError(f"Missing script for '{slug}'.")
        payload = json.loads(spath.read_text(encoding="utf-8"))
        beats = payload.get("beats") or []

    paragraphs = [_clean_spoken_line(str(b.get("narration") or "")) for b in beats if isinstance(b, dict)]
    return "\n\n".join(p for p in paragraphs if p) + ("\n" if paragraphs else "")


def _clean_fallback_chapter_title(raw_name: str, subject: str, excerpt: str) -> str:
    stripped = re.sub(r"^Body\s*\d+\s*[—:\-]\s*", "", (raw_name or "").strip(), flags=re.I).strip()
    if stripped and not _STRUCTURAL_CHAPTER_RE.match(stripped):
        return stripped
    subj = re.sub(r"\s+", " ", (subject or "").strip()).rstrip(".")
    if subj:
        words = subj.split()[:7]
        return " ".join(words).title() if len(" ".join(words)) <= 52 else " ".join(words[:5]).title()
    words = [re.sub(r"^[^A-Za-z0-9']+|[^A-Za-z0-9']+$", "", w) for w in (excerpt or "").split()[:7]]
    words = [w for w in words if w]
    return " ".join(words) if words else "Section"


def build_metadata(
    slug: str,
    thumbnail_mode: ThumbnailMode = "text_free",
    ctx: RunContext | None = None,
) -> tuple[Path, YouTubeMetadata]:
    """Generate YouTube + Shorts metadata with content-specific chapter timestamps, citations, clean subtitle script, and thumbnails."""
    pdir = project_dir(slug)
    verified = pdir / "03_factcheck" / "verified_script.json"
    raw = pdir / "02_script" / "script.json"
    script_path = verified if verified.exists() else raw
    if not script_path.exists():
        raise FileNotFoundError(f"Missing script for '{slug}'.")
    script = ExpandedScript.model_validate_json(script_path.read_text(encoding="utf-8"))
    beat_subj = {b.beat_id: b.subject for b in script.beats}
    beat_narr = {b.beat_id: b.narration for b in script.beats}
    state = load_project_state(slug)
    packaging = dict(state.get("packaging") or {})
    pkg_named_concept = str(packaging.get("named_concept") or "").strip()
    pkg_selected_title = str(packaging.get("selected_title") or "").strip()
    pkg_title_candidates = [
        str(c.get("candidate_title") or c.get("title") or "").strip()
        for c in (packaging.get("title_candidates") or [])
        if isinstance(c, dict) and str(c.get("candidate_title") or c.get("title") or "").strip()
    ]
    pkg_thumb_concepts = [
        str(tc).strip()
        for tc in (packaging.get("thumbnail_concepts") or [])
        if str(tc).strip()
    ]

    timings_path = pdir / "04_audio" / "beat_timings.json"
    chapter_segments: list[dict[str, Any]] = []
    if timings_path.exists():
        timings = json.loads(timings_path.read_text(encoding="utf-8"))
        by_ch: dict[str, dict[str, Any]] = {}
        for b in timings.get("beats", []):
            ch = str(b.get("chapter") or "").strip()
            if not ch:
                continue
            bid = str(b.get("beat_id") or "")
            narr = str(b.get("narration") or beat_narr.get(bid) or "").strip()
            if ch not in by_ch:
                entry = {
                    "ts": _fmt_timestamp(b["start_sec"]),
                    "raw": ch,
                    "subject": beat_subj.get(bid, ""),
                    "excerpt": narr,
                }
                by_ch[ch] = entry
                chapter_segments.append(entry)
            elif len(by_ch[ch]["excerpt"]) < 260 and narr:
                by_ch[ch]["excerpt"] = f"{by_ch[ch]['excerpt']} {narr}".strip()

    chapters_prompt_block = (
        "\n".join(
            f"{idx + 1}. [{seg['ts']}] ({seg['raw']}) — {seg['excerpt'][:260]}"
            for idx, seg in enumerate(chapter_segments)
        )
        or "1. [0:00] (Hook) — Opening thesis"
    )

    citations_text = ""
    fc_path = pdir / "03_factcheck" / "factcheck_report.json"
    if fc_path.exists():
        fc = json.loads(fc_path.read_text(encoding="utf-8"))
        cits = fc.get("citations", [])[:8]
        if cits:
            citations_text = "\n".join(f"- {c['title']}: {c['url']}" for c in cits)

    pub_dir = pdir / "07_publish"
    pub_dir.mkdir(parents=True, exist_ok=True)
    clean_main_sub = build_clean_subtitle_script(slug, branch="main")
    if clean_main_sub.strip():
        (pub_dir / "english_us_subtitles_clean.txt").write_text(clean_main_sub, encoding="utf-8")

    short_branch_block = ""
    short_title_ctx = script.short_title
    short_angle_ctx = ""
    short_narr_ctx = ""
    short_json = pdir / "short" / "01_script" / "short_script.json"
    if short_json.exists():
        try:
            sb = json.loads(short_json.read_text(encoding="utf-8"))
            sb_lines = " ".join(b.get("narration", "") for b in (sb.get("beats") or []))
            short_title_ctx = str(sb.get("short_title") or script.short_title)
            short_angle_ctx = str(sb.get("hook_angle") or "")
            short_narr_ctx = sb_lines[:900]
            short_branch_block = (
                f"\nStandalone Short Script Title: {short_title_ctx}\n"
                f"Standalone Short Angle: {short_angle_ctx}\n"
                f"Standalone Short Narration: {short_narr_ctx}\n"
                f"Short Hashtags: {' '.join(sb.get('hashtags') or [])}\n"
            )
            clean_short_sub = build_clean_subtitle_script(slug, branch="short")
            if clean_short_sub.strip():
                (pub_dir / "short_english_us_subtitles_clean.txt").write_text(clean_short_sub, encoding="utf-8")
        except Exception:
            short_branch_block = ""

    meta, _ = generate_structured_with_fallback(
        models=MODEL_FAST_CHAIN,
        system_instruction=(
            "Write YouTube SEO metadata for an 8-minute philosophy video essay and its companion YouTube Short. "
            "For `description`, write ONLY a compelling 2-3 sentence essay summary paragraph — do NOT include timestamps, chapters, or reading list URLs "
            "(those are appended cleanly on separate lines automatically). "
            "For `chapter_titles`, provide one specific, viewer-friendly 3-to-7-word title per numbered chapter segment below "
            "describing the actual historical figure, experiment, event, or insight in that segment (e.g. `Bonhoeffer's 1942 Warning`, `Solomon Asch's 1951 Line Experiment`). "
            "NEVER return generic structure labels like `Hook`, `Story`, `Body 1`, `Tool`, or `Ending` in `chapter_titles`. "
            "If standalone Short narration is provided, tailor Short title/description to it with #Shorts. "
            "Leave thumbnail_prompt, thumbnail_hook, short_thumbnail_prompt, and short_thumbnail_hook empty "
            "(generated separately by the dedicated thumbnail planner)."
        ),
        prompt=(
            f"Working Title: {pkg_selected_title or script.working_title}\n"
            + (f"Named Concept: {pkg_named_concept}\n" if pkg_named_concept else "")
            + f"Short Title: {script.short_title}\n"
            f"Hook Rationale: {script.new_hook_rationale}\n\n"
            f"Numbered Chapter Segments ({len(chapter_segments) or 1} total — return exact matching count in `chapter_titles`):\n"
            f"{chapters_prompt_block}\n"
            f"{short_branch_block}"
        ),
        schema_cls=YouTubeMetadata,
        stage="default",
        ctx=ctx,
        progress_pct=18,
    )

    resolved_titles: list[str] = []
    chapters_lines: list[str] = []
    for idx, seg in enumerate(chapter_segments):
        cand = str(meta.chapter_titles[idx] if idx < len(meta.chapter_titles) else "").strip()
        cand = re.sub(r"^\d+:\d{2}\s+", "", cand).strip()
        if not cand or _STRUCTURAL_CHAPTER_RE.match(cand):
            cand = _clean_fallback_chapter_title(seg["raw"], seg["subject"], seg["excerpt"])
        resolved_titles.append(cand)
        chapters_lines.append(f"{seg['ts']} {cand}")
    meta.chapter_titles = resolved_titles
    chapters_text = "\n".join(chapters_lines)

    meta.tags = [t.strip() for t in meta.tags if t.strip()][:20]
    meta.description = _format_youtube_description(meta.description, chapters_text, citations_text)
    mode: ThumbnailMode = "baked_text" if thumbnail_mode == "baked_text" else "text_free"
    thumb_hook, thumb_prompt = generate_thumbnail_prompt(script, thumbnail_mode=mode, ctx=ctx)
    short_thumb_hook, short_thumb_prompt = generate_short_thumbnail_prompt(
        script,
        short_title=short_title_ctx,
        short_angle=short_angle_ctx,
        short_narration=short_narr_ctx,
        thumbnail_mode=mode,
        ctx=ctx,
    )
    meta.thumbnail_mode = mode
    meta.thumbnail_hook = thumb_hook
    meta.thumbnail_prompt = thumb_prompt
    meta.short_thumbnail_hook = short_thumb_hook
    meta.short_thumbnail_prompt = short_thumb_prompt
    meta.named_concept = pkg_named_concept
    if pkg_selected_title:
        meta.title = pkg_selected_title
    raw_title_variants = pkg_title_candidates or [meta.title, *script.alt_titles]
    seen_titles: list[str] = []
    for t in [meta.title, *raw_title_variants]:
        clean_t = str(t or "").strip()
        if clean_t and clean_t not in seen_titles:
            seen_titles.append(clean_t)
    meta.title_variants = seen_titles[:3]

    brand_palette_note = "cream #F3EBDD, charcoal #2B2B2B, terracotta #C4684A, sage #8FA88A, ochre #D4A23C"
    concepts = pkg_thumb_concepts[:3]
    while len(concepts) < 3:
        concepts.append(f"Focal paper cutout variant {len(concepts) + 1} for '{meta.title}'")
    meta.thumbnail_variants = [
        {
            "variant": f"thumb_{idx + 1}",
            "concept": concept,
            "prompt": (
                f"16:9 hand-cut paper collage focal cutout thumbnail ({brand_palette_note}): "
                f"{concept}. Anchored left with uncluttered #F3EBDD cream negative space on right."
            ),
        }
        for idx, concept in enumerate(concepts)
    ]
    out_path = pub_dir / "youtube_metadata.json"
    out_path.write_text(meta.model_dump_json(indent=2), encoding="utf-8")
    return out_path, meta


def _format_youtube_description(raw_summary: str, chapters_text: str, citations_text: str) -> str:
    """Ensure clean YouTube description paragraphs with line-by-line chapters and reading list links."""
    summary = re.split(
        r"\s*(?:Timestamps|Chapters|Verified Reading List|Reading List|Sources(?:\s*&\s*Reading List)?)\s*:",
        (raw_summary or "").strip(),
        maxsplit=1,
        flags=re.I,
    )[0].strip()
    sections: list[str] = []
    if summary:
        sections.append(summary)
    if chapters_text.strip():
        sections.append(f"Chapters:\n{chapters_text.strip()}")
    if citations_text.strip():
        sections.append(f"Verified Reading List:\n{citations_text.strip()}")
    return "\n\n".join(sections)


def _upload_video_file(
    youtube_service: Any,
    file_path: Path,
    title: str,
    description: str,
    tags: list[str],
    category_id: str,
    privacy_status: str = "private",
) -> str:
    from googleapiclient.http import MediaFileUpload

    body = {
        "snippet": {
            "title": title[:100],
            "description": description[:5000],
            "tags": tags,
            "categoryId": category_id,
        },
        "status": {
            "privacyStatus": privacy_status,
            "selfDeclaredMadeForKids": False,
            "containsSyntheticMedia": True,
        },
    }
    media = MediaFileUpload(str(file_path), chunksize=8 * 1024 * 1024, resumable=True)
    req = youtube_service.videos().insert(part="snippet,status", body=body, media_body=media)
    resp = None
    while resp is None:
        _, resp = req.next_chunk()
    return str(resp["id"])


def publish_project(
    slug: str,
    dry_run: bool = True,
    privacy: str = "private",
    thumbnail_mode: ThumbnailMode = "text_free",
    client_secret_path: Path | None = None,
    ctx: RunContext | None = None,
) -> dict[str, Any]:
    """Generate metadata and upload 16:9 + 9:16 Short to YouTube (default private)."""
    run_ctx = ctx or NOOP_CTX
    run_ctx.progress(15, "Generating SEO metadata, thumbnail prompt & chapter timestamps...")
    pdir = project_dir(slug)
    meta_path, meta = build_metadata(slug, thumbnail_mode=thumbnail_mode, ctx=run_ctx)

    main_mp4 = pdir / "06_render" / "final_16x9.mp4"
    short_mp4 = pdir / "06_render" / "short_9x16.mp4"
    if not main_mp4.exists() or not short_mp4.exists():
        raise FileNotFoundError(
            f"Missing rendered MP4s in {pdir / '06_render'}. Run assemble first."
        )

    if dry_run:
        result = {
            "slug": slug,
            "dry_run": True,
            "metadata_path": str(meta_path),
            "privacy": privacy,
            "main_video": str(main_mp4),
            "short_video": str(short_mp4),
        }
        update_project_state(slug, "publish", "dry_run", result)
        run_ctx.progress(100, "Generated metadata (dry run)")
        return result

    run_ctx.check_cancelled()
    run_ctx.progress(35, "Authenticating YouTube OAuth...")

    secret_file = client_secret_path or (ROOT_DIR / "client_secret.json")
    if not secret_file.exists():
        raise FileNotFoundError(
            f"Missing YouTube OAuth client_secret.json at {secret_file}. "
            "Download a Desktop OAuth2 client from Google Cloud Console with YouTube Data API v3 enabled, "
            "or run with --dry-run to generate metadata only."
        )

    from google.auth.transport.requests import Request
    from google.oauth2.credentials import Credentials
    from google_auth_oauthlib.flow import InstalledAppFlow
    from googleapiclient.discovery import build

    token_file = ROOT_DIR / "token.json"
    creds: Credentials | None = None
    if token_file.exists():
        creds = Credentials.from_authorized_user_file(str(token_file), YOUTUBE_SCOPES)
    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        else:
            flow = InstalledAppFlow.from_client_secrets_file(str(secret_file), YOUTUBE_SCOPES)
            creds = flow.run_local_server(port=0)
        token_file.write_text(creds.to_json(), encoding="utf-8")

    youtube = build("youtube", "v3", credentials=creds)

    run_ctx.check_cancelled()
    run_ctx.progress(55, "Uploading 16:9 master to YouTube...")
    main_id = _upload_video_file(
        youtube,
        main_mp4,
        meta.title,
        meta.description,
        meta.tags,
        meta.category_id,
        privacy_status=privacy,
    )
    run_ctx.check_cancelled()
    run_ctx.progress(85, "Uploading 9:16 Short to YouTube...")
    short_desc = f"{meta.short_description}\n\nFull 8-minute essay: https://youtu.be/{main_id}"
    short_id = _upload_video_file(
        youtube,
        short_mp4,
        meta.short_title,
        short_desc,
        meta.tags,
        meta.category_id,
        privacy_status=privacy,
    )

    result = {
        "slug": slug,
        "dry_run": False,
        "privacy": privacy,
        "main_video_id": main_id,
        "main_url": f"https://youtu.be/{main_id}",
        "short_video_id": short_id,
        "short_url": f"https://youtube.com/shorts/{short_id}",
        "note": "Link the Short's 'Related Video' to the main video inside YouTube Studio before setting public.",
    }
    (pdir / "07_publish" / "upload_result.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    update_project_state(slug, "publish", "uploaded", result)
    run_ctx.progress(100, "Uploaded 16:9 & Short privately to YouTube")
    return result
