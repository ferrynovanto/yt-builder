"""Stage 5: VisualPromptBuilder-aligned Paper Cut-Out shot planner, strict linter, and Google Flow exporter."""

from __future__ import annotations

import csv
import hashlib
import json
import logging
import math
import re
import shutil
from pathlib import Path
from typing import Any, Literal

logger = logging.getLogger(__name__)

from pydantic import BaseModel, Field

from .config import BRAND_DIR, MODEL_VISUAL_CHAIN, get_gemini_web_url, load_style_bible, load_visual_planner_prompt, project_dir
from .expand import ExpandedScript, _extract_json_object, _sentence_overlap_ratio, validate_chapter_display_title
from .gemini_client import embed_text, generate_structured_with_fallback
from .media import probe_dimensions, probe_duration
from .progress import NOOP_CTX, RunContext
from .state import append_editorial_patch, update_project_state

ASSET_LIB_DIR = BRAND_DIR / "asset_library"
ASSET_INDEX_PATH = ASSET_LIB_DIR / "index.json"

VISUAL_TRACKS: tuple[str, ...] = ("flow_hero", "cutout_still", "data_card")
MAX_FLOW_HERO = 10
MAX_STATIC_HOLD_SEC = 6.0
BANNED_ABSTRACT_FILLERS_RE = re.compile(
    r"\b(?:empty\s+staircases?|sunglasses|generic\s+abstract\s+shapes?|floating\s+geometric\s+blobs?)\b",
    re.IGNORECASE,
)
_DATA_CARD_NUMERIC_RE = re.compile(
    r"(?:\d{1,3}(?:,\d{3})*(?:\.\d+)?\s*(?:%|°\s*[FC]\b|\bpercent\b)|\d+(?:\.\d+)?\s*(?:%|°\s*[FC]\b|\bpercent\b)|→|->|\bvs\.?\b|\b\d{2,4}(?:,\d{3})*\s+(?:participants?|students?|subjects?|shoppers?|people|voters?|patients?|jars?|trials?)\b|\bsatisfaction\b)",
    re.IGNORECASE,
)
_TWO_GROUP_EXPERIMENT_RE = re.compile(
    r"(?:\bhalf\s+the\s+class\b|\bthe\s+other\s+half\b|\btwo\s+groups\b|\bcontrol\s+group\b|\bexperimental\s+group\b|\bswap(?:ped|ping)?\b)",
    re.IGNORECASE,
)
_LITERAL_NOUN_PHRASE_RE = re.compile(
    r"\b(?:(?:one|two|three|four|five|six|24|6|several|a|an|the)\s+)?"
    r"(?:(?:brass|wooden|locked|open|closed|black-and-white|black and white|vintage|ceramic|glass|folded|handwritten|dark|torn|small|old|heavy|iron|gold|silver|cream|paper|printed|yellow|engagement|wall|darkroom|steam)\s+){0,2}"
    r"(?:brass\s+key|engagement\s+ring|jam\s+jars?|yellow\s+notepad|wall\s+calendar|darkroom\s+prints?|steamship|keys?|wooden\s+doors?|doors?|rings?|jars?|notepads?|calendars?|prints?|photographs?|photos?|darkroom|cameras?|lenses?|letters?|envelopes?|notebooks?|diaries?|mugs?|cups?|tables?|chairs?|desks?|lamps?|clocks?|watches?|mirrors?|books?|cards?|scales?|bridges?|gates?|walls?|windows?|chalkboards?|frames?|folders?|files?|coins?|tickets?|bells?|bottles?)\b",
    re.IGNORECASE,
)
_Z_AXIS_FORWARD_RE = re.compile(
    r"\b(slides?|moves?|shifts?|steps?)\s+((?:slightly|gently|steadily|slowly)\s+)?forward\b",
    re.IGNORECASE,
)
_DEFAULT_BANNED_GENERIC_TROPES: tuple[str, ...] = (
    "fountain pen",
    "wax seal",
    "figure on a pedestal",
    "abstract gray blocks",
)

FRAMING_PREFIX: dict[str, str] = {
    "wide": "Overhead wide shot",
    "medium": "Overhead medium shot",
    "close": "Overhead close shot",
}
DEFAULT_THEME = "paper-philosophy-editorial"
_DEFAULT_BACKGROUND_TAIL = "on a warm cream paper background."
_DEFAULT_AVOID_LINE = (
    "clean text-free paper surfaces, printed editorial cut-outs without photorealistic faces, "
    "concrete script-grounded props only."
)
LAYOUT_TAXONOMY: tuple[str, ...] = (
    "split_comparison",
    "macro_detail",
    "wide_isolation",
    "diagonal_tension",
    "layered_stack",
    "cast_shadow_metaphor",
)
LAYOUT_FRAMING_PHRASES: dict[str, str] = {
    "split_comparison": "split-screen left-right paper comparison layout",
    "macro_detail": "tight macro cutout detail composition",
    "wide_isolation": "wide negative-space isolation composition",
    "diagonal_tension": "dynamic diagonal tension composition",
    "layered_stack": "stepped overlapping cardstock stack layout",
    "cast_shadow_metaphor": "angled directional cast-shadow editorial layout",
}
DEFAULT_MOTION_VERB_BANK: dict[str, dict[str, str]] = {
    "hinge_pivot": {"description": "rigid paper piece hinges cleanly on one corner pin and stops level", "sfx": "page_turn"},
    "peel_reveal": {"description": "top cardstock layer lifts sideways to reveal underneath and settles still", "sfx": "paper_slide"},
    "stamp_settle": {"description": "cutout lowers firmly onto cardstock with crisp shadow and holds still", "sfx": "stamp_thud"},
    "unfold_open": {"description": "folded paper crease opens flat across the surface and holds level", "sfx": "page_turn"},
    "part_split": {"description": "paired paper silhouettes slide apart left and right and stop clean", "sfx": "paper_slide"},
    "shadow_sweep": {"description": "cast paper element drifts sideways across cardstock and stops clean", "sfx": "toggle_click"},
    "drawer_pull": {"description": "cardstock tab slides outward along one track and stops cleanly", "sfx": "paper_slide"},
    "pendulum_tilt": {"description": "balanced paper piece tilts gently to one side and settles level", "sfx": "toggle_click"},
    "card_tuck": {"description": "paper slip slides neatly beneath the top layer and stops", "sfx": "paper_slide"},
    "dial_turn": {"description": "circular paper dial rotates a quarter turn clockwise and holds still", "sfx": "page_turn"},
}
HERO_CAMERA_MOVES: dict[str, str] = {
    "hinge_pivot": "locked_overhead_hinge",
    "peel_reveal": "locked_overhead_peel",
    "stamp_settle": "locked_overhead_stamp",
    "unfold_open": "locked_overhead_unfold",
    "part_split": "locked_overhead_split",
    "shadow_sweep": "locked_overhead_sweep",
    "drawer_pull": "locked_overhead_drawer",
    "pendulum_tilt": "locked_overhead_tilt",
    "card_tuck": "locked_overhead_tuck",
    "dial_turn": "locked_overhead_dial",
}
STILL_MOTION_PRESETS: tuple[str, str] = ("camera_push_3pct", "stepped_jitter_10fps")
_DEFAULT_STYLE_SUFFIX = (
    "Mixed-media hand-cut paper collage editorial illustration, layered matte cardstock cut-outs "
    "with visible torn and scissor-cut edges, full-bleed 16:9 edge-to-edge cardstock composition, light halftone print grain, "
    "and real top-left paper drop shadows. Printed archival texture, flat 2D straight-on craft composition, "
    "clean text-free paper surfaces."
)
_DEFAULT_MOTION_PREFIX = "Animate this flat 2D hand-cut paper collage illustration with gentle rigid-paper motion."
_DEFAULT_MOTION_TAIL_TRANSLATE = (
    "while layered foreground and midground paper cut-outs drift with subtle 2.5D depth parallax across the flat paper surface. "
    "Keep flat straight-on 2D paper craft textures, torn edges, and crisp paper silhouettes completely rigid and stable "
    "in one smooth continuous shot with soft paper rustle audio only."
)
_DEFAULT_MOTION_TAIL_ROTATE = (
    "while layered foreground and midground paper cut-outs hold subtle 2.5D depth parallax over the flat paper surface. "
    "Keep flat straight-on 2D paper craft textures, torn edges, and crisp paper silhouettes completely rigid and stable "
    "in one smooth continuous shot with soft paper rustle audio only."
)
_DEFAULT_CHAPTER_BACKGROUNDS: dict[str, str] = {
    "default": "warm cream paper",
    "tension": "aged parchment paper",
    "authority": "muted warm-stone paper",
    "resolution": "soft pale-sage paper",
}


def max_custom_shots() -> int:
    """Return configured max literal custom shots per episode from brand/style_bible.yaml."""
    try:
        ratios = (load_style_bible() or {}).get("ratios") or {}
        val = int(ratios.get("max_custom_shots", 28))
        return max(8, val)
    except Exception:
        return 28


MAX_CUSTOM_SHOTS = max_custom_shots()


def get_available_themes() -> dict[str, dict[str, Any]]:
    """Return available curated visual theme presets from brand/style_bible.yaml."""
    try:
        bible = load_style_bible() or {}
        themes = bible.get("themes") or {}
        if isinstance(themes, dict):
            return {
                str(k): dict(v)
                for k, v in themes.items()
                if isinstance(v, dict)
            }
    except Exception:
        pass
    return {}


def resolve_theme(theme: str | None = None) -> tuple[str, dict[str, Any]]:
    """Resolve requested theme ID (or style_bible default_theme) to (theme_id, theme_cfg)."""
    try:
        bible = load_style_bible() or {}
    except Exception:
        bible = {}
    themes = bible.get("themes") or {}
    if not isinstance(themes, dict):
        themes = {}
    default_id = str(bible.get("default_theme") or DEFAULT_THEME).strip() or DEFAULT_THEME
    if theme and theme.strip() in themes and isinstance(themes[theme.strip()], dict):
        tid = theme.strip()
        return tid, dict(themes[tid])
    if default_id in themes and isinstance(themes[default_id], dict):
        return default_id, dict(themes[default_id])
    if themes:
        first_id = next(iter(themes))
        if isinstance(themes[first_id], dict):
            return str(first_id), dict(themes[first_id])
    return default_id, {}


def _style_fixed(theme: str | None = None) -> dict[str, Any]:
    """Load live fixed-text visual prompt constants (optionally themed) from brand/style_bible.yaml."""
    try:
        bible = load_style_bible() or {}
        fixed = bible.get("fixed_text") or {}
    except Exception:
        fixed = {}
    theme_id, theme_cfg = resolve_theme(theme)
    tail_fallback = theme_cfg.get("motion_tail") or fixed.get("motion_tail") or _DEFAULT_MOTION_TAIL_TRANSLATE
    mot_translate = str(theme_cfg.get("motion_tail_translate") or fixed.get("motion_tail_translate") or tail_fallback).strip()
    mot_rotate = str(theme_cfg.get("motion_tail_rotate") or fixed.get("motion_tail_rotate") or tail_fallback).strip()
    raw_ch_bgs = theme_cfg.get("chapter_backgrounds") or _DEFAULT_CHAPTER_BACKGROUNDS
    ch_bgs = {str(k): str(v).strip() for k, v in raw_ch_bgs.items() if str(v).strip()} if isinstance(raw_ch_bgs, dict) else dict(_DEFAULT_CHAPTER_BACKGROUNDS)
    return {
        "theme_id": theme_id,
        "background_tail": str(theme_cfg.get("background_tail") or fixed.get("background_tail") or _DEFAULT_BACKGROUND_TAIL).strip(),
        "avoid_line": str(fixed.get("avoid_line") or _DEFAULT_AVOID_LINE).strip(),
        "style_suffix": str(theme_cfg.get("style_suffix") or fixed.get("style_suffix") or _DEFAULT_STYLE_SUFFIX).strip(),
        "motion_prefix": str(theme_cfg.get("motion_prefix") or fixed.get("motion_prefix") or _DEFAULT_MOTION_PREFIX).strip(),
        "motion_tail_translate": mot_translate,
        "motion_tail_rotate": mot_rotate,
        "motion_tail": mot_translate,
        "chapter_backgrounds": ch_bgs,
    }


def _format_background_tail(bg_name: str) -> str:
    clean = re.sub(r"\s+", " ", (bg_name or "").strip()).rstrip(".")
    if not clean:
        return _DEFAULT_BACKGROUND_TAIL
    if clean.lower().startswith("on "):
        return f"{clean}."
    art = "an" if clean[0].lower() in "aeiou" else "a"
    return f"on {art} {clean} background."


def _chapter_background_tail(
    chapter: str,
    accent: str,
    theme_cfg: dict[str, Any],
    is_callback: bool = False,
) -> str:
    """Map narrative chapter + symbolic accent to a cohesive chapter paper background within the active theme."""
    ch_bgs = theme_cfg.get("chapter_backgrounds") or {}
    if not isinstance(ch_bgs, dict) or not ch_bgs:
        return str(theme_cfg.get("background_tail") or _DEFAULT_BACKGROUND_TAIL).strip()
    ch_low = (chapter or "").strip().lower()
    acc_low = (accent or "").strip().lower()
    if is_callback or ch_low.startswith("hook"):
        key = "default"
    elif ch_low.startswith("ending") or ch_low.startswith("tool") or acc_low == "sage green":
        key = "resolution"
    elif acc_low == "charcoal" or any(
        k in ch_low for k in ("prison", "authority", "bureaucr", "court", "trial", "crisis", "disaster", "consequence")
    ):
        key = "authority"
    elif acc_low == "terracotta" or any(
        k in ch_low for k in ("crowd", "conform", "pressure", "conflict", "echo", "story")
    ):
        key = "tension"
    else:
        key = "default"
    bg_val = str(ch_bgs.get(key) or ch_bgs.get("default") or "").strip()
    if not bg_val:
        return str(theme_cfg.get("background_tail") or _DEFAULT_BACKGROUND_TAIL).strip()
    return _format_background_tail(bg_val)


def _valid_background_tails(theme: str | None = None) -> tuple[str, ...]:
    """Return all valid background_tail clauses accepted by lint_flow_plan for a theme."""
    fixed = _style_fixed(theme)
    tails: list[str] = [fixed["background_tail"]]
    for bg in (fixed.get("chapter_backgrounds") or {}).values():
        tails.append(_format_background_tail(str(bg)))
    if not theme or theme == DEFAULT_THEME:
        tails.extend([_DEFAULT_BACKGROUND_TAIL, "on a clean cream paper background."])
    return tuple(dict.fromkeys(t for t in tails if t))


_INIT_FIXED = _style_fixed()
BACKGROUND_TAIL = _INIT_FIXED["background_tail"]
STYLE_SUFFIX = _INIT_FIXED["style_suffix"]
# Backwards-compatible aliases
STYLE_LINE = STYLE_SUFFIX
FRAMING_LINE = BACKGROUND_TAIL
AVOID_LINE = _INIT_FIXED["avoid_line"]
MOTION_PREFIX = _INIT_FIXED["motion_prefix"]
MOTION_TAIL_TRANSLATE = _INIT_FIXED["motion_tail_translate"]
MOTION_TAIL_ROTATE = _INIT_FIXED["motion_tail_rotate"]
MOTION_TAIL = _INIT_FIXED["motion_tail"]

ACCENTS: tuple[str, ...] = ("terracotta", "mustard", "sage green", "charcoal")
DISTANCES: tuple[str, ...] = ("wide", "medium", "close")
DISTANCE_LABEL: dict[str, str] = dict(FRAMING_PREFIX)

MOTIFS: tuple[str, ...] = (
    "pedestal",
    "step_down",
    "spotlight",
    "scale",
    "mask",
    "speech_bubble",
    "shadow_figure",
    "doors",
    "pillars",
    "island",
    "pile",
    "sprout",
    "crowd_one",
    "table_row",
    "shield",
    "stamp",
    "lever_panel",
    "round_table",
    "desk_pen",
    "bars",
    "wave_saucer",
    "phone_bubbles",
    "bridge",
    "custom",
)
# Backwards-compatible alias
MOTIF_LIBRARY = MOTIFS

# Required subject keywords per named motif (prevents hiding unrelated scenes under fake motif tags)
MOTIF_SUBJECT_KEYWORDS: dict[str, tuple[str, ...]] = {
    "pedestal": ("pedestal", "pedestals", "plinth", "podium"),
    "step_down": ("step", "steps", "stepped", "tier", "tiers", "stair", "staircase", "stairs", "ledge", "riser", "risers"),
    "spotlight": ("spotlight", "beam", "beams", "cone", "wedge", "lantern"),
    "scale": ("scale", "scales", "balance", "beam", "pan", "pans", "tray", "trays", "weight", "weights"),
    "mask": ("mask", "masks", "disguise", "disguises", "facade", "visor"),
    "speech_bubble": ("bubble", "bubbles", "speech", "megaphone", "balloon", "balloons"),
    "shadow_figure": ("shadow", "towering", "oversized", "looming", "charcoal cutout", "charcoal silhouette", "tall charcoal", "dark silhouette", "dark figure", "tall silhouette", "tall figure", "large silhouette"),
    "doors": ("door", "doors", "doorway", "doorways", "threshold"),
    "pillars": ("pillar", "pillars", "column", "columns"),
    "island": ("island", "islands", "isle", "shore"),
    "pile": ("pile", "piles", "stack", "stacks", "heap", "folder", "folders", "slips", "files"),
    "sprout": ("sprout", "sprouts", "seedling", "seedlings"),
    "crowd_one": ("crowd", "group", "huddled", "clustered", "figures", "silhouettes", "cutouts", "people", "citizens", "mob", "row", "apart", "lone", "solitary"),
    "table_row": ("table", "row", "rows", "paper line", "comparison line", "comparison lines", "line card", "line cards", "line board", "bench", "board", "chairs", "seats"),
    "shield": ("shield", "shields", "barrier", "armor"),
    "stamp": ("stamp", "stamps", "seal", "press"),
    "lever_panel": ("lever", "levers", "panel", "console", "switch", "dial"),
    "round_table": ("table", "tables", "roundtable"),
    "desk_pen": ("pen", "pens", "nib", "quill", "inkwell", "desk", "letter", "letters", "manuscript", "page", "pages", "note", "notes", "folio", "journal", "parchment", "sheet"),
    "bars": ("bar", "bars"),
    "wave_saucer": ("wave", "waves", "saucer"),
    "phone_bubbles": ("phone", "phones", "smartphone", "smartphones", "handset"),
    "bridge": ("bridge", "bridges", "arch", "arches", "span"),
}


def _subject_matches_motif(subject: str, motif: str) -> bool:
    """Return True if a shot's subject literally depicts the named motif (always True for 'custom')."""
    if not motif or motif == "custom":
        return True
    kws = MOTIF_SUBJECT_KEYWORDS.get(motif)
    if not kws:
        return True
    subj_low = (subject or "").lower()
    pat = r"\b(?:" + "|".join(re.escape(k) for k in kws) + r")\b"
    return bool(re.search(pat, subj_low))

# Frozen silhouette-only matte paper cut-out presets (zero anatomy, zero filler, zero kinetic verbs in STILL)
MOTIF_PRESETS: dict[str, dict[str, Any]] = {
    "crowd_one": {
        "accent": "terracotta",
        "motion": "The isolated figure steps slowly back from the group",
        "variants": [
            ("one faceless warm-gray paper figure facing three clustered terracotta figures", "standing apart on empty cream cardstock", "wide"),
            ("three huddled gray paper cutouts leaning forward toward a lone upright figure", "facing the solitary cutout across open cream", "medium"),
            ("one sage green faceless figure standing apart from three huddled gray figures", "a fourth gray figure beside the group facing it", "wide"),
        ],
    },
    "pedestal": {
        "accent": "mustard",
        "motion": "The tall mustard pedestal slides slightly left beneath the figure",
        "variants": [
            ("a tall mustard paper pedestal supporting one faceless warm-gray figure", "standing upright above the cream ring", "medium"),
            ("a layered mustard pedestal beneath one solitary warm-gray figure above two gray blocks", "facing away from the background", "wide"),
            ("a narrow mustard pedestal supporting one figure beside two shorter blocks", "tilted slightly at center", "close"),
        ],
    },
    "step_down": {
        "accent": "sage green",
        "motion": "The lone paper figure steps down toward the open table",
        "variants": [
            ("one faceless warm-gray figure poised atop three sage green paper tiers", "facing toward empty cream paper", "medium"),
            ("a lone warm-gray figure positioned halfway down a sage green stepped strip", "angled outward from the grouped block", "wide"),
            ("one warm-gray figure resting beside a tall sage green staircase", "standing apart beside the last tier", "close"),
        ],
    },
    "spotlight": {
        "accent": "mustard",
        "motion": "The mustard beam strip slides gently across the cream slip",
        "variants": [
            ("a flat wedge-shaped mustard beam framing one faceless warm-gray figure", "standing at center inside the angled cone", "wide"),
            ("a narrow mustard paper beam crossing charcoal cardstock onto one blank card", "resting alone on open cream paper", "close"),
            ("an overhead triangular mustard beam isolating one seated faceless cutout", "facing forward inside the lit wedge", "medium"),
        ],
    },
    "scale": {
        "accent": "mustard",
        "motion": "The balance beam tilts gently toward the heavier tray",
        "variants": [
            ("a flat mustard balance beam holding three terracotta weights against one strip", "tilted toward the heavier tray", "medium"),
            ("a layered mustard balance beam with two flat balance pans beside one warm-gray figure", "angled unevenly at center", "wide"),
            ("the center mustard beam and trays of a matte paper scale", "tilted slightly over stacked cream slips", "close"),
        ],
    },
    "mask": {
        "accent": "terracotta",
        "motion": "The terracotta mask lifts gently clear of the blank figure",
        "variants": [
            ("a curved blank terracotta mask poised beside a smooth faceless figure", "facing away from the paper cutout", "close"),
            ("one blank curved terracotta disguise resting beside three identical silhouettes", "laid flat beneath the upright figures", "medium"),
            ("two faceless silhouettes beside a tilted matte terracotta paper mask", "standing apart from the fallen shape", "wide"),
        ],
    },
    "speech_bubble": {
        "accent": "terracotta",
        "motion": "The hollow bubble ring slides slightly forward",
        "variants": [
            ("two hollow ringed terracotta speech bars arranged beside one faceless cutout", "angled toward the larger outer ring", "medium"),
            ("three empty ringed terracotta speech bubbles stacked along the center strip", "resting together without inner marks", "wide"),
            ("one large hollow terracotta bubble over a seated warm-gray figure", "facing away on open cream paper", "close"),
        ],
    },
    "shadow_figure": {
        "accent": "charcoal",
        "motion": "The charcoal figure slowly turns away from the smaller cutout",
        "variants": [
            ("a small faceless warm-gray figure facing a towering charcoal cutout silhouette", "leaning forward across open cream paper", "wide"),
            ("two small gray figures standing beside one oversized charcoal paper silhouette", "facing toward the towering shape", "medium"),
            ("a flat charcoal cutout silhouette laid beside one small warm-gray figure", "angled diagonally toward center", "close"),
        ],
    },
    "doors": {
        "accent": "sage green",
        "motion": "The sage green door panel turns gently ajar",
        "variants": [
            ("two arched mustard paper door panels placed side by side on cream", "one closed and one slightly ajar", "wide"),
            ("one faceless warm-gray figure poised between two tall sage green door frames", "facing toward the sage green threshold", "medium"),
            ("a pair of tall flat sage green doors with tiny round cutouts", "standing side by side on cream cardstock", "close"),
        ],
    },
    "pillars": {
        "accent": "charcoal",
        "motion": "The middle pillar tilts slowly to the right",
        "variants": [
            ("three upright charcoal cardstock pillars supporting one flat paper beam", "standing across a wide gap on cream", "wide"),
            ("two straight charcoal pillars flanking a notched tilted center pillar", "leaning slightly under the horizontal bar", "medium"),
            ("a cracked charcoal pillar joint resting beside one straight column", "tilted slightly below the flat slab", "close"),
        ],
    },
    "island": {
        "accent": "sage green",
        "motion": "The small sage green island slides slowly away from the bank",
        "variants": [
            ("one oval sage green paper island separated from a long paper shore", "resting isolated across clean cream paper", "wide"),
            ("one solitary faceless figure standing alone on a sage green island", "facing open space away from shore", "medium"),
            ("a sage green island patch divided by a gap from gray shore", "resting apart without any bridge strip", "close"),
        ],
    },
    "pile": {
        "accent": "mustard",
        "motion": "One paper slip slides sideways onto the stack",
        "variants": [
            ("a tilted stack of blank cream paper slips marked with squiggle strokes", "leaning diagonally across the cream base", "medium"),
            ("three folded mustard slips tucked beneath two angled cream folders", "resting neatly near the center strip", "close"),
            ("one heavy stack of layered mustard folders beside two thin slips", "angled away from the upright stack", "wide"),
        ],
    },
    "sprout": {
        "accent": "sage green",
        "motion": "The sage green sprout lifts slowly from the fold",
        "variants": [
            ("a single sage green sprout upright between two thick cardstock slabs", "positioned cleanly along the center crease", "close"),
            ("three tiny sage green sprouts positioned beside a flat charcoal strip", "standing apart along the dark bar", "medium"),
            ("one small sage green sprout standing beside a heavy cream paper block", "facing open space at center", "wide"),
        ],
    },
    "table_row": {
        "accent": "terracotta",
        "motion": "The single warm-gray silhouette turns to align with the three terracotta silhouettes",
        "variants": [
            ("three terracotta human silhouettes angled toward a short white paper line", "beside one hesitant warm-gray silhouette seated apart", "medium"),
            ("three crisp white comparison lines laid across a terracotta paper board", "facing one hesitant warm-gray silhouette seated apart", "close"),
            ("three huddled terracotta silhouettes leaned left across a narrow line board", "beside one solitary warm-gray silhouette", "wide"),
        ],
    },
    "shield": {
        "accent": "sage green",
        "motion": "The three pointed slivers slide gently backward from the shield",
        "variants": [
            ("a sage green cardstock shield placed before one faceless warm-gray figure", "standing upright against three terracotta slivers", "medium"),
            ("three narrow terracotta slivers stopped outside a curved sage green shield", "resting short of the outer curve", "close"),
            ("one faceless warm-gray cutout braced behind an upright sage green shield", "standing apart from three angled arrows", "wide"),
        ],
    },
    "stamp": {
        "accent": "charcoal",
        "motion": "The paper stamp lifts cleanly above the blank slip",
        "variants": [
            ("a charcoal paper stamp block poised above one blank cream slip", "suspended just above the circular ink mark", "close"),
            ("three blank white paper slips lined beside a charcoal stamp block", "arranged in a neat diagonal row", "medium"),
            ("an upright charcoal cardstock stamp press poised over two flat blank cards", "suspended cleanly above the center card", "wide"),
        ],
    },
    "lever_panel": {
        "accent": "charcoal",
        "motion": "One charcoal lever slowly tilts downward on the panel",
        "variants": [
            ("a flat charcoal control panel holding three unlabeled levers and tick marks", "one lever tilted downward while two stay upright", "close"),
            ("one seated faceless warm-gray figure facing a flat charcoal three-lever console", "leaning slightly toward the console row", "medium"),
            ("a charcoal lever panel flanked by one taller upright figure silhouette", "standing close behind the seated operator", "wide"),
        ],
    },
    "round_table": {
        "accent": "terracotta",
        "motion": "One figure steps slowly back from the round paper table",
        "variants": [
            ("three faceless gray figures seated closely around one flat terracotta table", "all figures facing inward toward center", "wide"),
            ("one terracotta figure seated around a round table with three closed folders", "arranged neatly around the center circle", "medium"),
            ("three huddled terracotta figures leaned inward around a round table rim", "facing close across the curved seam", "close"),
        ],
    },
    "desk_pen": {
        "accent": "mustard",
        "motion": "The folded pen slides slowly along the blank slip",
        "variants": [
            ("a folded mustard paper pen nib resting across a blank cream slip", "angled diagonally beside abstract horizontal squiggles", "close"),
            ("an unruled folded cardstock sheet beside a sharp mustard pen cutout", "laid flat at center", "medium"),
            ("one seated faceless figure leaning over a blank sheet and mustard pen", "facing away from three background shapes", "wide"),
        ],
    },
    "bars": {
        "accent": "charcoal",
        "motion": "One vertical bar slides slowly aside across the folded sheet",
        "variants": [
            ("three vertical charcoal paper bars laid across one blank folded sheet", "spaced across the center cream square", "medium"),
            ("one seated faceless silhouette framed behind three vertical charcoal bars", "facing straight toward the open gap", "wide"),
            ("three charcoal paper bars laid across a flat cream window cutout", "resting neatly across the inner frame", "close"),
        ],
    },
    "wave_saucer": {
        "accent": "mustard",
        "motion": "The round paper saucer tilts gently along the curved wave",
        "variants": [
            ("a flat round mustard saucer poised atop three layered curved waves", "tilted slightly sideways on the crest", "wide"),
            ("two curved paper waves beneath one round mustard saucer cutout", "angled below the curved rim", "medium"),
            ("a clean round mustard saucer cutout balanced atop one smooth paper wave", "poised near the curved apex", "close"),
        ],
    },
    "phone_bubbles": {
        "accent": "terracotta",
        "motion": "One hollow terracotta circle lifts beside the charcoal slab",
        "variants": [
            ("a flat charcoal phone slab flanked by three hollow terracotta circles", "resting diagonally beside the outer circles", "close"),
            ("one faceless warm-gray figure seated facing a charcoal phone slab", "leaning slightly toward three hollow terracotta rings", "medium"),
            ("three empty terracotta bubbles arranged outward from one charcoal phone slab", "spaced neatly at center", "wide"),
        ],
    },
    "bridge": {
        "accent": "sage green",
        "motion": "The sage green bridge slides smoothly into place",
        "variants": [
            ("two faceless warm-gray silhouettes linked across a gap by one curved sage green bridge", "standing apart on opposite blocks", "wide"),
            ("two faceless warm-gray figures facing one another atop a sage green bridge", "standing apart near the midpoint span", "medium"),
            ("two sage green silhouettes poised beside a curved bridge spanning a cream gap", "standing cleanly across opposite cardstock", "close"),
        ],
    },
    "custom": {
        "accent": "mustard",
        "motion": "The sealed mustard envelope slides steadily left",
        "variants": [
            ("one seated faceless gray figure beside a sealed mustard envelope at a desk", "angled over a blank study folio", "close"),
            ("two warm-gray silhouettes facing across a long archive table", "poised over one closed charcoal folder", "medium"),
            ("one solitary warm-gray silhouette poised beside a closed courtroom folder", "standing apart from three tall charcoal files", "wide"),
        ],
    },
}

MOTIF_SUPPORTING_LAYERS: dict[str, str] = {
    "crowd_one": "layered muted cardstock backdrop strips and torn paper strip",
    "pedestal": "torn blank archival paper strip and matte plinth base cutout",
    "step_down": "layered warm-gray floor cardstock strip and torn cream border",
    "spotlight": "dark matte framing paper strips and subtle torn cardstock border",
    "scale": "layered blank archive slip and torn parchment scrap",
    "mask": "torn blank paper strip and small matte ribbon cutout",
    "speech_bubble": "layered cardstock backdrop strip and torn unmarked clipping",
    "shadow_figure": "layered slate-gray wall paper strip and torn dark cardstock scrap",
    "doors": "layered matte threshold strip and small brass latch cutout",
    "pillars": "layered cardstock lintel scrap and small torn slate-gray strip",
    "island": "layered pale cardstock contour strips and small paper divider",
    "pile": "torn blank parchment scrap and small paperclip cutout",
    "sprout": "layered folded cardstock seam and torn pale-sage strip",
    "table_row": "layered blank testing card strip and small charcoal pencil cutout",
    "shield": "torn matte cardstock scraps and small pointed arrow slivers",
    "stamp": "layered blank ink-pad rectangle and torn parchment strip",
    "lever_panel": "layered charcoal console base strip and small dial indicator cutouts",
    "round_table": "layered closed folder cutouts and torn parchment strip",
    "desk_pen": "torn blank parchment scrap and blank archive strip",
    "bars": "layered slate-gray wall strips, torn dark paper strip, and iron latch cutout",
    "wave_saucer": "layered curved cardstock wave strips and torn matte scrap",
    "phone_bubbles": "layered muted cardstock mat and torn cream strip",
    "bridge": "layered opposite cardstock ledge strips and torn matte scrap",
    "custom": "torn blank archival paper strip and layered cream cardstock",
}


# Topic-agnostic literal human-silhouette & real-prop scene bank (0 filler, 100% unique, frozen STILL poses)
# Entry format: (subject, pose, accent, distance, motion, motion_type) or 7-tuple with supporting_layers
SEMANTIC_SCENE_BANK: dict[str, list[tuple[str, ...]]] = {
    "home_everyday": [
        ("terracotta family home facade cutout with arched doorway beside one solitary charcoal pastor silhouette", "arranged neatly at center", "terracotta", "wide", "The charcoal pastor silhouette steps toward the doorway", "translate", "torn blank parchment scrap and warm porch lamp cutout"),
        ("warm-gray residential study desk with brass lamp cutout beside one seated solitary silhouette", "poised cleanly at center", "mustard", "medium", "The study lamp shade tilts gently over the desk", "rotate", "torn blank stationery sheet and layered cream cardstock"),
        ("row of three cream neighborhood house cutouts along a muted slate street strip", "spaced cleanly side by side", "charcoal", "wide", "One front door panel opens gently inward", "rotate", "layered blank postal envelope cutout and torn cardstock border"),
        ("kitchen table cutout holding two ceramic mug silhouettes between two facing figures", "aligned symmetrically at center", "sage green", "medium", "One ceramic mug cutout slides gently across the table", "translate", "torn blank recipe card strip and layered cream cardstock"),
    ],
    "classroom_academic": [
        ("row of three charcoal silhouettes wearing mustard scholar cap cutouts beside a blank chalkboard frame", "spaced neatly in a line", "mustard", "wide", "One charcoal silhouette steps sideways beside the chalkboard", "translate", "rolled paper diploma cutouts and torn archival cardstock strips"),
        ("three seated warm-gray silhouettes at a curved medical clinic bench beside a mustard stethoscope cutout", "arranged neatly at center", "mustard", "medium", "The mustard stethoscope cutout lifts gently beside the bench", "translate", "blank folded patient folder cutout and torn archival cardstock strip"),
        ("tall cream lecture podium facing four seated charcoal silhouettes across long lecture benches", "aligned across open paper at center", "charcoal", "wide", "One charcoal silhouette turns slightly away from the podium", "rotate", "torn blank lecture note strips and layered cream cardstock"),
        ("layered stack of mustard bound thesis folios beside one solitary sage green magnifying lens", "resting together at center", "sage green", "close", "The sage green magnifying lens slides smoothly across the folio", "translate", "torn blank index card scrap and layered cream cardstock"),
    ],
    "vulnerability_conformity": [
        ("one small mustard compass resting beside a warm-gray figure", "tilted toward three charcoal cutouts", "charcoal", "close", "The mustard compass rotates gently toward the cutout", "rotate"),
        ("three tall charcoal silhouettes arranged around one cream cutout", "leaning inward from opposite sides", "charcoal", "wide", "One charcoal silhouette steps closer toward center", "translate"),
        ("a lowered terracotta paper gate beside one solitary gray figure", "laid flat across an open cream path", "terracotta", "medium", "The terracotta paper gate lowers gently flat", "rotate"),
        ("a matte charcoal paper blindfold strip across one cream figure", "standing unguarded before a cluster of dark silhouettes", "charcoal", "close", "The charcoal strip slides across the cream figure", "translate"),
        ("one warm-gray ticket resting between a small figure and a tall silhouette", "angled across an open cream corridor", "terracotta", "medium", "The warm-gray ticket slides toward the tall silhouette", "translate"),
        ("four small gray cutouts queued beside one looming charcoal wall", "standing along an open cream strip", "charcoal", "wide", "The nearest charcoal wall tilts gently inward", "rotate"),
        ("one unguarded cream figure facing a steep row of terracotta silhouettes", "standing open at center", "terracotta", "medium", "The unguarded cream figure steps slowly backward", "translate"),
        ("one isolated warm-gray figure standing beside three clustered terracotta silhouettes", "facing away from the grouped cutouts", "terracotta", "close", "The isolated warm-gray figure steps slowly back", "translate"),
    ],
    "social_pressure_crowd": [
        ("five terracotta silhouettes angled together toward one short card", "facing away from tilted bar strips", "terracotta", "wide", "One terracotta silhouette turns slightly toward the card", "rotate"),
        ("four clustered terracotta figures around one off-center mustard marker", "tilted away from the upright center line", "terracotta", "medium", "The crowded terracotta figures step closer together", "translate"),
        ("four leaning terracotta silhouettes seated in a row at a long table", "turned away from one solitary upright figure beside them", "terracotta", "medium", "One solitary upright figure steps slowly back from the table", "translate"),
        ("three huddled gray cutouts aligned behind one slanted terracotta leader", "arranged together along a narrow conference strip", "terracotta", "wide", "The slanted terracotta leader steps sideways across center", "translate"),
        ("four terracotta cutouts seated tightly around an oblong meeting table", "leaning inward toward one closed folder", "terracotta", "close", "The closed folder slides slightly outward", "translate"),
        ("three tall terracotta silhouettes flanking one hesitant gray figure", "facing the solitary cutout across open cardstock", "terracotta", "medium", "The hesitant gray figure turns gently toward the crowd", "rotate"),
        ("five uniform gray silhouettes behind one raised terracotta megaphone", "angled together at center", "terracotta", "wide", "The terracotta megaphone turns slowly toward center", "rotate"),
        ("two tall charcoal silhouettes flanking one seated gray figure at a desk", "leaning inward over the narrow table", "charcoal", "close", "One tall charcoal silhouette steps closer beside the desk", "translate"),
    ],
    "evidence_inquiry": [
        ("one seated gray figure facing two standing charcoal silhouettes across a meeting table", "angled across opposite sides of the table", "charcoal", "medium", "One standing charcoal silhouette steps back from the table", "translate"),
        ("a slatted charcoal shutter closed tightly over three neat fact cards", "arranged cleanly at center", "charcoal", "close", "The slatted charcoal shutter opens slightly aside", "translate"),
        ("three mustard clue cards fanned beside a balanced paper scale", "resting cleanly before an upright charcoal silhouette", "mustard", "medium", "One mustard clue card slides left beside the scale", "translate"),
        ("a circular mustard magnifying lens poised over an open folio", "angled over one sharp terracotta mark inside center", "mustard", "close", "The magnifying lens slides slowly across the folio", "translate"),
        ("two crisp cream evidence cards beside a thick immovable charcoal block", "arranged flat along an uncluttered cream center", "charcoal", "wide", "One cream evidence card slides clear of the charcoal block", "translate"),
        ("one warm-gray silhouette poised beside a straight mustard ruler and three terracotta cards", "separated cleanly on open cream paper", "mustard", "close", "The straight mustard ruler slides closer to center", "translate"),
        ("an open correspondence folio beside a mustard inkwell silhouette", "resting flat near a folded paper pen", "mustard", "medium", "The folded paper pen slides across the folio", "translate"),
        ("four folded cream envelopes tied loosely with a mustard paper ribbon", "arranged neatly beside an open study folio", "mustard", "wide", "One cream envelope slides free beneath the ribbon", "translate"),
    ],
    "authority_institution": [
        ("a stepped paper courtroom bench with one seated charcoal cutout and folded cream file", "two warm-gray cutouts seated across on cream", "charcoal", "wide", "One folded cream file opens slowly atop the bench", "rotate"),
        ("three tall charcoal filing cabinets packed with cream index trays", "lined cleanly beside one tiny stamped tag", "charcoal", "medium", "One cream index tray slides smoothly out from center", "translate"),
        ("four interlocking charcoal cogwheels beside one flat paper conveyor", "lined cleanly with blank administrative folders", "charcoal", "wide", "The largest charcoal cogwheel rotates smoothly clockwise", "rotate"),
        ("one heavy locked charcoal gate inside a thick gray wall", "closed sharply across an open cream corridor", "charcoal", "wide", "The heavy charcoal gate slides shut inside the wall", "translate"),
        ("four stacked charcoal corridor arches leading to a barred door", "arranged neatly along an open cream path", "charcoal", "medium", "The barred charcoal door opens slightly at center", "translate"),
        ("three looming charcoal executive cards above one smaller gray card", "arranged neatly at center", "terracotta", "wide", "The three charcoal cards slide toward the gray card", "translate"),
        ("a crisp charcoal stamp block poised over three carbon-copy sheets", "resting flat beside one empty ink tray", "charcoal", "close", "The charcoal stamp lowers firmly onto the sheet", "translate"),
        ("one seated charcoal bureaucrat behind a tall wall of paper folders", "framed cleanly at center", "charcoal", "medium", "One paper folder tilts slowly forward on the stack", "rotate"),
    ],
    "consequence_crisis": [
        ("a grounded cream paper rocket inside a charcoal launch tower", "two tall charcoal cutouts beside one small gray figure", "charcoal", "wide", "The small gray figure steps backward from the tower", "translate"),
        ("a charcoal and cream rocket separated into jagged paper fragments", "arranged around a small terracotta burst between the pieces", "terracotta", "wide", "The separated rocket fragments slide slowly outward", "translate"),
        ("a split circular charcoal ring resting atop cold frost triangles", "framed between two crossed mustard technical pins", "charcoal", "close", "The split charcoal ring turns gently beside the pins", "rotate"),
        ("a flat cream pressure gauge inside crisp charcoal notches", "angled cleanly beside a grounded technical card", "charcoal", "close", "The cream pressure gauge lowers along the notches", "translate"),
        ("a diagonal terracotta warning strip across a cream technical drawing", "pinned firmly beside one grounded steel block", "terracotta", "medium", "The terracotta warning strip turns diagonally across the drawing", "rotate"),
        ("two cracked cardstock bridge halves separated above an empty gap", "tilted slightly below an unbroken horizon strip", "terracotta", "wide", "Both cracked bridge halves slide slowly apart", "translate"),
    ],
    "clarity_ally_tool": [
        ("two sage green silhouettes standing apart outside a clustered gray crowd", "angled slightly toward an uncluttered cream horizon", "sage green", "wide", "Both sage green silhouettes step cleanly past the crowd", "translate"),
        ("a bright sage green compass needle aimed at a true north notch", "poised clear of three terracotta magnets", "sage green", "close", "The sage green compass needle turns onto the north notch", "rotate"),
        ("one bright sage green wedge braced between two charcoal doors", "keeping an open cream passage steadily clear", "sage green", "medium", "One charcoal door eases slowly back from the wedge", "translate"),
        ("two balanced sage green weights atop a level mustard scale", "poised beside four smaller scattered gray counters", "sage green", "wide", "The tipped mustard scale settles smoothly level", "rotate"),
        ("two upright sage green cutouts flanking one shared checklist card", "standing cleanly together facing an approaching gray row", "sage green", "medium", "The shared checklist card settles cleanly between both cutouts", "translate"),
        ("one small sage green lantern cone over two figures beside dark blocks", "laid cleanly across open cream paper", "sage green", "close", "Both figures turn slowly inside the pale wedge", "rotate"),
        ("a stepped sage green staircase beside three crooked gray tiers", "framing two paired cutouts poised near center", "sage green", "wide", "Two paired cutouts move steadily down the staircase", "translate"),
        ("two sage green silhouettes standing side by side beside an open checklist card", "anchored cleanly across the center fold", "sage green", "medium", "Both sage green silhouettes step closer beside the card", "translate"),
        ("one open sage green folder held upright between two facing silhouettes", "standing visibly clear of a leaning row of stamps", "sage green", "close", "Both silhouettes step closer beside the open folder", "translate"),
        ("two sage green silhouettes seated across a clear table from three gray figures", "forming a clear open gap across the tabletop", "sage green", "wide", "One sage green silhouette turns gently toward the three figures", "rotate"),
    ],
}

BANNED_RE = re.compile(
    r"\b(text|lettering|alphabet(?:\s+letters?)?|printed\s+letters?|handwritten|handwriting|numbers?|numbered|typography|words?|captions?|labels?|labeled|newspapers?|signs?|"
    r"human\s+faces?|facial|faces|blue|red|yellow|orange|purple|pink|wood|wooden|kraft|watercolor|sticker|photo\w*|gradients?|neon|glossy|3d|"
    r"pan|panning|zoom\w*|dolly|camera|12\s?fps|wiggle\w*|stop-?motion|paper\s*sage|somber|tragic|scene:|action:|props:|mood:|"
    r"fountain\s+phone|bridge\s+lines?|crowd_one|step_down|speech_bubble|shadow_figure|table_row|lever_panel|round_table|desk_pen|wave_saucer|phone_bubbles)\b",
    re.IGNORECASE,
)
FILLER_RE = re.compile(
    r"\b(quiet|quietly|peacefully|calmly|evenly|stillness|half an inch|zero gaps|glowing|sleek|shiny|stone|wood)\b",
    re.IGNORECASE,
)
GENERIC_FILLER_OBJECT_RE = re.compile(
    r"\b(folded blank paper slip|blank cream cardstock slip|folded blank notebook|solid mustard circle|clean cardstock slip|blank paper slip|isolated circle|blank notebook|random geometric shapes)\b",
    re.IGNORECASE,
)
ABSTRACT_RIDDLE_RE = re.compile(
    r"\b(?:stacked\s+wedges?|cracked\s+tile|tight\s+rings?\s+circling|bent\s+rod|"
    r"hollow\s+cones?|jammed\s+gears?|unequal\s+hanging\s+trays?|"
    r"opposing\s+(?:\w+\s+)?clamps?|jagged\s+(?:\w+\s+)?wedge|"
    r"crooked\s+(?:\w+\s+)?strips?|floating\s+(?:shapes?|blocks?|spheres?|cubes?|triangles?|polygons?|in\s+empty\s+space)|"
    r"abstract\s+(?:shapes?|forms?|patterns?|blobs?|geometry|lines?|elements?)|"
    r"minimalist\s+(?:polygons?|shapes?|geometry)|"
    r"symbolic\s+(?:orb|sphere|cube|prism|void|vortex)|"
    r"glowing\s+(?:orb|sphere|cube)|"
    r"empty\s+geometric|"
    r"random\s+(?:shapes?|scraps?)|"
    r"circular\s+shapes?|geometric)\b",
    re.IGNORECASE,
)
ANATOMY_RE = re.compile(
    r"\b(hands?|arms?|knees?|shoulders?|head|fingers?|clasped|hunched|bowed)\b",
    re.IGNORECASE,
)
ZERO_TEXT_RE = re.compile(
    r"(?:%|"
    r"\b(?:lettering|percentage\s*signs?|percent(?:age)?\s*(?:symbol|mark|sign)s?|headlines?|"
    r"written\s+bullet\s+points?|bullet\s+points?|written\s+words?|printed\s+words?|"
    r"month\s+of\s+[a-z]+|january|february|march|april|may|june|july|august|september|october|november|december|"
    r"calendar\s+dates?|equations?|slogans?)\b)",
    re.IGNORECASE,
)
OFF_PALETTE_RE = re.compile(r"\b(red|blue|yellow|orange|purple|pink|neon)\b", re.IGNORECASE)
STILL_MOTION_VERB_RE = re.compile(
    r"\b(sliding|drifting|spinning|falling|rising|growing|floating|flickering|reversing|splitting|cracking|breaking|snapping|melting|burning|shattering|swirling|waving|"
    r"zooming|panning|flying|walking|running|crumbling|exploding|dropping|lifting|pulling|pushing|moving|gliding|pivoting|"
    r"descending|emerging|parting|stepping\s+(?:off|out|outward|forward|backward|crisply|slowly)|"
    r"turning\s+slowly|turns?\s+(?:slowly|toward|away)|"
    r"slides?\s+(?:slowly|smoothly|across|aside|shut|open)|"
    r"drifts?\s+(?:slowly|outward|upward))\b",
    re.IGNORECASE,
)
POSITIONAL_RE = re.compile(
    r"\b(?:upper|lower|margin|edges?|corners?|top|bottom|half|thirds?)\b",
    re.IGNORECASE,
)
BANNED_PROPS_RE = re.compile(
    r"\b(?:graphs?|charts?|grids?|question\s+marks?|thermometers?|clocks?|books?|manuals?|ledgers?|screens?|dark\s+backgrounds?|cardboard)\b",
    re.IGNORECASE,
)
ANIMATE_BANNED_RE = re.compile(r"\b(?:glid\w*|shadows?|stop-?motion)\b", re.IGNORECASE)
PLAIN_MOTION_VERBS_RE = re.compile(
    r"\b(?:slide|slides|sliding|rotate|rotates|rotating|tilt|tilts|tilting|step|steps|stepping|"
    r"lift|lifts|lifting|lower|lowers|lowering|turn|turns|turning|open|opens|opening|"
    r"settle|settles|settling|drift|drifts|drifting|flutter|flutters|fluttering|fan|fans|fanning)\b",
    re.IGNORECASE,
)
CAMERA_RE = re.compile(r"\b(pan|panning|zoom\w*|dolly|tracking|camera|push-?in|pull-?out)\b", re.IGNORECASE)
MOTION_BAD_VERBS_RE = re.compile(r"\b(shadows?|light|lights|lighting|shrink\w*|grow\w*|fade\w*|shorter|larger)\b", re.IGNORECASE)
ROTATE_VERBS_RE = re.compile(r"\b(rotat\w*|pivot\w*|tilt\w*|spin\w*|turn\w*|swing\w*|flex\w*|open\w*)\b", re.IGNORECASE)
HEX_RE = re.compile(r"#[0-9a-fA-F]{3,8}\b")
_ANY_COLOR_WORD_RE = re.compile(
    r"\b(?:terracotta|mustard|sage[- ]?green|charcoal|warm[- ]?gray|gray|grey|cream|white|black|"
    r"ivory|beige|tan|brown|silver|gold|brass|red|blue|yellow|orange|purple|pink|green)\b",
    re.IGNORECASE,
)
_TRAILING_PAPER_SURFACE_RE = re.compile(
    r"(?:,|\s)*\b(?:on|across|over|along)\s+(?:the\s+)?(?:(?:open|flat|clean|empty)\s+)?(?:(?:cream|theme|aged|linen|parchment)\s+)?(?:paper|cardstock|sheet|surface|background)\b\s*$",
    re.IGNORECASE,
)
_STEP_VERB_RE = re.compile(r"\b(?:step|steps|stepping)\b", re.IGNORECASE)
_STEPPING_AGENT_RE = re.compile(
    r"\b(?:figure|figures|silhouette|silhouettes|cutout|cutouts|person|people|ally|allies|leader|leaders|narrator|operator|worker|workers|citizen|citizens|speaker|speakers|pastor)\b",
    re.IGNORECASE,
)
_INANIMATE_STEP_NOUN_RE = re.compile(
    r"\b(?:rocket|shuttle|car|ship|boat|plane|vessel|pen|nib|quill|door|doors|card|cards|pedestal|lever|stamp|envelope|block|folder|folio|table|scale|beam|mask|bubble|pillar|island|sprout|shield|saucer|bridge|arch|wheel|cogwheel|lens|ruler|gauge|compass|needle|slip)\b",
    re.IGNORECASE,
)
MOVING_NOUNS_RE = re.compile(
    r"\b(figure|cutout|silhouette|lever|arrow|strip|door|bar|shield|scale|mask|bubble|rocket|shuttle|pillar|stack|"
    r"pedestal|beam|island|sprout|pen|slip|card|circle|saucer|arch|bridge|notebook|folder|folio|wedge|gear|cogwheel|"
    r"ring|gate|compass|needle|shutter|frame|lens|block|track|tray|clamp|shard|envelope|panel|tile|marker|cone|disc|"
    r"funnel|tower|ticket|ribbon|sliver|calendar|wall|stamp|tab|flap|ruler|pin|gauge|ledger|corner|weight|paperweight|"
    r"halves|grid|car|booklet|note|token|sheet|page|fragment|fragments|burst|pad|scaffold|bench|cabinet|booth|line|lines|"
    r"manuscript|shoot|message|inkwell|megaphone|checklist|staircase|file|house|home|window|lamp|chair|table|clock|watch|"
    r"clipping|scrap|tape|seal|photo|banner|desk|building|gavel|judge|crowd|classroom|board|doorway|letter|journal|"
    r"stethoscope|diploma|cap|facade|porch|chalkboard|mug|shade|pastor|key|jar|print|notepad|darkroom|steamship)s?\b",
    re.IGNORECASE,
)


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").lower()).strip()


def _clean_frag(text: str) -> str:
    """Normalize whitespace, trailing punctuation, hex codes, and leaked snake_case keys."""
    clean = re.sub(r"#[0-9a-fA-F]{3,8}", "", (text or "").strip())
    clean = _RAW_MOTION_KEY_RE.sub("", clean)
    return re.sub(r"\s+", " ", clean).strip(" .,:;")


_FILLER_ADVERB_RE = re.compile(r"\b(?:quietly|peacefully|calmly|squarely|evenly|quiet)\b", re.IGNORECASE)


def _strip_filler_adverbs(text: str) -> str:
    """Drop purely decorative adverbs (squarely, evenly, quietly...) that carry no visual meaning."""
    cleaned = _FILLER_ADVERB_RE.sub("", text or "")
    cleaned = re.sub(r"\s+([,.;:])", r"\1", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip(" ,")


def _lower_leading_word(text: str) -> str:
    """Lowercase the leading word unless it is an acronym (NASA) or hyphenated technical token (O-ring)."""
    if not text:
        return text
    first = re.split(r"[\s,;]+", text, maxsplit=1)[0]
    if (len(first) > 1 and first.isupper()) or re.match(r"^[A-Z]-[a-z]", first):
        return text
    return text[0].lower() + text[1:]


_DANGLING_POSE_MAP: dict[str, str] = {
    "resting beside": "resting cleanly at center",
    "arranged across": "arranged neatly at center",
    "seated around": "arranged neatly at center",
    "angled toward": "angled cleanly toward center",
    "poised above": "poised cleanly at center",
    "facing toward": "facing toward center",
    "leaning toward": "leaning slightly toward center",
    "placed beside": "placed cleanly at center",
    "standing beside": "standing cleanly at center",
}


def _strip_phantom_pose_boilerplate(subject: str, pose: str) -> str:
    """Replace canned pose clauses when the object they reference is absent from subject."""
    subj_low = (subject or "").lower()
    out = pose
    if re.search(r"\b(?:beside|near|by)\s+(?:the|an?)\s+open\s+ledger\b", out, flags=re.IGNORECASE) and "ledger" not in subj_low:
        out = "resting flat at center"
    elif re.search(r"\btoward\s+the\s+lone\s+silhouette\b", out, flags=re.IGNORECASE) and not any(
        k in subj_low for k in ("silhouette", "figure", "cutout")
    ):
        out = "angled cleanly toward center"
    elif re.search(r"\baround\s+the\s+conference\s+table\b", out, flags=re.IGNORECASE) and "table" not in subj_low:
        out = "arranged neatly at center"
    return out


def _fix_dangling_pose(pose: str) -> str:
    """Complete bare 2-word dangling prepositional poses without touching complete phrases like 'standing apart'."""
    clean = _clean_frag(pose)
    low = clean.lower()
    if low in _DANGLING_POSE_MAP:
        return _DANGLING_POSE_MAP[low]
    if re.match(
        r"^[a-z]+\s+(?:beside|around|toward|above|across|against|beneath|behind|between|inside|onto|over|under)$",
        low,
    ):
        verb = clean.split()[0]
        return f"{verb} cleanly at center"
    return clean


def _infer_symbolic_accent(
    text: str,
    chapter: str = "",
    mood: str = "",
    is_final: bool = False,
) -> str:
    """Assign 1 symbolic palette accent from style_bible.yaml instead of defaulting to mustard."""
    low = f"{chapter} {text} {mood}".lower()
    chap_low = (chapter or "").lower()
    if is_final or "ending" in chap_low or "tool" in chap_low:
        return "sage green"
    scores: dict[str, int] = {
        "charcoal": sum(
            1
            for k in (
                "prison", "arrest", "cell", "bars", "authority", "bureaucr", "court", "institution",
                "threat", "danger", "tower", "gate", "shutter", "dark", "tense", "charcoal", "stamp",
                "lever", "warning", "risk", "fear", "rule", "system",
            )
            if k in low
        ),
        "terracotta": sum(
            1
            for k in (
                "crowd", "pressure", "conform", "meeting", "conflict", "nodding", "group",
                "burst", "overruled", "disaster", "explosion", "shards", "terracotta", "megaphone",
                "mask", "bubble", "regret", "freeze", "tension",
            )
            if k in low
        ),
        "mustard": sum(
            1
            for k in (
                "spotlight", "insight", "evidence", "scale", "letter", "study", "desk",
                "question", "curious", "reflective", "magnifying", "compass", "mustard", "idea",
                "history", "experiment",
            )
            if k in low
        ),
        "sage green": sum(
            1
            for k in (
                "ally", "truth", "clarity", "resolve", "resolution", "sage", "independent",
                "shield", "bridge", "sprout", "habit", "calm", "relief",
            )
            if k in low
        ),
    }
    if "story" in chap_low:
        scores["terracotta"] += 4
    top_score = max(scores.values())
    if top_score == 0:
        return "terracotta"
    for acc in ("charcoal", "terracotta", "mustard", "sage green"):
        if scores[acc] == top_score:
            return acc
    return "terracotta"


def _load_motion_verb_bank() -> dict[str, dict[str, str]]:
    """Load motion_verb_bank from brand/style_bible.yaml merged with safe 10-verb defaults."""
    bank: dict[str, dict[str, str]] = {k: dict(v) for k, v in DEFAULT_MOTION_VERB_BANK.items()}
    try:
        sb = load_style_bible()
        raw = sb.get("motion_verb_bank") if isinstance(sb, dict) else None
        if isinstance(raw, dict) and raw:
            for k, v in raw.items():
                if isinstance(v, dict):
                    bank[str(k)] = {
                        "description": str(v.get("description") or "").strip(),
                        "sfx": str(v.get("sfx") or "paper_slide").strip(),
                    }
    except Exception:
        pass
    return bank


def _infer_dominant_accent(seg_txt: str, chapter: str = "") -> str:
    """Map emotional beat content to one dominant palette accent (terracotta, ochre, sage, charcoal)."""
    low = f"{chapter} {seg_txt}".lower()
    if any(k in low for k in ("habit", "relief", "tool", "pause", "ally", "ending", "hope", "question", "calm")):
        return "sage"
    if any(k in low for k in ("contrast", "final", "prison", "verdict", "bureaucrat", "rules", "institution")):
        return "charcoal"
    if any(k in low for k in ("history", "experiment", "study", "professor", "class", "print", "year", "research")):
        return "ochre"
    return "terracotta"


def _clean_anchor_noun(phrase: str) -> str:
    """Strip leading articles/quantifiers and trailing dangling prepositions/modifiers cleanly."""
    txt = re.sub(r"\s{2,}", " ", (phrase or "").strip(" ,.;:\"'"))
    if not txt:
        return ""
    for _ in range(3):
        stripped = re.sub(
            r"^(?:the|an?|one|a\s+pair\s+of|pair\s+of|set\s+of|pieces?\s+of)\s+",
            "",
            txt,
            flags=re.IGNORECASE,
        ).strip()
        stripped = re.sub(
            r"\s+(?:of|in|on|at|with|by|for|to|beside|from|the|an?|small|faceless|tall|short|old|new|layered|cardstock|paper)$",
            "",
            stripped,
            flags=re.IGNORECASE,
        ).strip()
        if stripped == txt:
            break
        txt = stripped
    return txt.strip(" ,.;:")


def _infer_visual_tension(anchor_noun: str, seg_txt: str, dominant_accent: str) -> str:
    """Generate 1 concise phrase describing the physical psychological conflict in paper craft."""
    noun = _clean_anchor_noun(anchor_noun) or "cutout object"
    low = (seg_txt or "").lower()
    if any(k in low for k in ("swap", "half", "choice", "two ", "doors", "vs", "either", "jars")):
        raw = f"divergent separation straining across the {noun}"
    elif any(k in low for k in ("pressure", "crowd", "silence", "conform", "regret", "freeze")):
        raw = f"crowded pressure closing around the isolated {noun}"
    elif dominant_accent == "sage":
        raw = f"balanced counterweight easing tension beside the {noun}"
    elif dominant_accent == "charcoal":
        raw = f"hard-edged contrast pinning down the {noun}"
    else:
        raw = f"unbalanced physical weight pulling at the {noun}"
    return re.sub(r"\bthe\s+(?:a|an|the)\s+", "the ", raw, flags=re.IGNORECASE)


def _extract_primary_anchor(
    seg_txt: str,
    fallback_subj: str = "",
    props: list[str] | None = None,
) -> str:
    nouns = _extract_literal_noun_phrases(seg_txt)
    if nouns:
        cleaned = _clean_anchor_noun(nouns[0])
        if cleaned:
            return cleaned
    for pr in (props or []):
        cand = _clean_anchor_noun(str(pr))
        if cand and not BANNED_ABSTRACT_FILLERS_RE.search(cand):
            return cand
    cleaned = re.sub(
        r"\b(?:layered|cardstock|paper|cutout|terracotta|mustard|charcoal|sage green|warm-gray|small|faceless|one|two|three)\b",
        "",
        fallback_subj or "",
        flags=re.IGNORECASE,
    )
    cleaned = re.sub(r"\b(?:beside|near|across|above|beneath|with)\b.*$", "", cleaned, flags=re.IGNORECASE)
    cleaned = _clean_anchor_noun(cleaned)
    if cleaned:
        return " ".join(cleaned.split()[:4])
    return "paper piece"


def still_prompt(
    subject: str,
    pose: str,
    accent: str,
    distance: str,
    mode: Literal["direct", "agent"] = "direct",
    shot_id: str = "S01",
    supporting_layers: str = "",
    theme: str | None = None,
    background_tail: str | None = None,
    layout_type: str = "",
    visual_tension: str = "",
) -> str:
    """Assemble an exact Subject-First, Style-Last Google Flow STILL prompt using live style_bible.yaml text."""
    fixed = _style_fixed(theme)
    clean_subj = _strip_filler_adverbs(_clean_frag(subject)) or "one faceless warm-gray paper silhouette"
    clean_layers = _strip_filler_adverbs(_clean_frag(supporting_layers))
    if clean_layers and _norm(clean_layers) in _norm(clean_subj):
        clean_layers = ""
    clean_pose = _strip_phantom_pose_boilerplate(
        clean_subj,
        _fix_dangling_pose(_strip_filler_adverbs(pose)),
    ) or "standing apart in center"
    clean_pose = (
        re.sub(
            r"\bon (?:a clean cream paper background|empty cream(?: cardstock| paper)?)\b",
            "",
            clean_pose,
            flags=re.IGNORECASE,
        ).strip(" ,.;:")
        or "standing apart in center"
    )
    if _norm(clean_pose) == _norm(clean_subj):
        clean_pose = "poised cleanly at center"
    clean_pose = _lower_leading_word(clean_pose)
    if "clean text-free paper surfaces" in fixed["style_suffix"].lower():
        _text_dir_re = re.compile(r"\b(?:titled|marked|stamped|labeled)\s+(?:with\s+)?[^,.;]+", re.IGNORECASE)
        _text_word_re = re.compile(r"\b(?:titled|marked|stamped|labeled)\b", re.IGNORECASE)
        clean_subj = _text_word_re.sub("", _text_dir_re.sub("", clean_subj)).strip(" ,.;:") or "one faceless warm-gray paper silhouette"
        clean_layers = _text_word_re.sub("", _text_dir_re.sub("", clean_layers)).strip(" ,.;:")
        clean_pose = _text_word_re.sub("", _text_dir_re.sub("", clean_pose)).strip(" ,.;:") or "standing apart in center"
    clean_subj = _dedupe_adjacent_words(clean_subj)
    clean_layers = _dedupe_adjacent_words(clean_layers)
    acc = accent.strip().lower()
    if acc not in ACCENTS:
        acc = "terracotta"
    dist_raw = (distance or "").strip().lower()
    dist = {
        "overhead_wide": "wide",
        "wide": "wide",
        "overhead_medium": "medium",
        "medium": "medium",
        "closeup_cutout": "close",
        "close": "close",
    }.get(dist_raw, "medium")

    combined_low = f"{clean_subj} {clean_layers} {clean_pose}".lower()
    has_any_color = bool(_ANY_COLOR_WORD_RE.search(clean_subj))
    has_accent_in_combined = any(
        re.search(rf"\b{re.escape(c).replace(r'\ ', r'[- ]')}\b", combined_low) for c in ACCENTS
    )
    if not has_any_color and not has_accent_in_combined:
        det_match = re.match(r"^(an?|one|two|three|four|five|the)\s+(.+)$", clean_subj, flags=re.IGNORECASE)
        if det_match:
            det, rest = det_match.group(1).lower(), _lower_leading_word(det_match.group(2))
            if det == "an":
                det = "a"
            clean_subj = f"{det} {acc} {rest}"
        else:
            clean_subj = f"{acc} {_lower_leading_word(clean_subj)}"

    clean_subj = re.sub(r"^a\s+", "", clean_subj, flags=re.IGNORECASE).strip()
    clean_subj = _lower_leading_word(clean_subj)
    clean_layers_inner = re.sub(
        r"^(?:layered\s+with\s+|layered\s+)",
        "",
        _lower_leading_word(clean_layers),
        flags=re.IGNORECASE,
    ).strip(" ,.;:")
    layers_clause = f", layered with {clean_layers_inner}" if clean_layers_inner else ""
    bg_tail = (background_tail or "").strip() or fixed["background_tail"]
    clean_suffix = re.sub(
        r",?\s*(?:subtle\s+)?(?:masking-tape\s+corners|taped\s+card|center-weighted\s+(?:layout|composition))\s*",
        " ",
        fixed["style_suffix"],
        flags=re.IGNORECASE,
    )
    clean_suffix = re.sub(r"\s{2,}", " ", clean_suffix).strip()
    layout_clause = f", {LAYOUT_FRAMING_PHRASES[layout_type]}" if layout_type in LAYOUT_FRAMING_PHRASES else ""
    tension_clause = f", {visual_tension.strip()}" if visual_tension and visual_tension.strip() else ""
    scene = f"{FRAMING_PREFIX[dist]} of {clean_subj}{layers_clause}, {clean_pose}{tension_clause}{layout_clause}, {bg_tail} {clean_suffix}"
    scene = re.sub(r"\blayered\s+with\s+layered\b", "layered with", scene, flags=re.IGNORECASE)
    scene = re.sub(r"\bthe\s+(?:a|an|the)\s+", "the ", scene, flags=re.IGNORECASE)
    scene = re.sub(r"\s{2,}", " ", scene).strip()
    if mode == "agent":
        return f"STILL {shot_id}: {scene}"
    return scene


def _load_banned_generic_tropes() -> tuple[str, ...]:
    """Load banned_generic_tropes from brand/style_bible.yaml with safe defaults."""
    try:
        sb = load_style_bible()
        raw = sb.get("banned_generic_tropes") if isinstance(sb, dict) else None
        if isinstance(raw, list) and raw:
            items = tuple(str(x).strip().lower() for x in raw if str(x).strip())
            if items:
                return items
    except Exception:
        pass
    return _DEFAULT_BANNED_GENERIC_TROPES


def _trope_permitted_for_line(trope: str, script_line: str) -> bool:
    """Permit a trope ONLY when the beat's narration literally mentions matching objects."""
    low = (script_line or "").lower()
    t = trope.lower().strip()
    if not low:
        return True
    if t in ("fountain pen", "wax seal"):
        return bool(re.search(r"\b(?:write|writing|written|letter|letters|pen|fountain\s+pen|envelope|note|diary|seal)\b", low))
    if t == "figure on a pedestal":
        return bool(re.search(r"\b(?:pedestal|plinth|statue)\b", low))
    if t == "abstract gray blocks":
        return "gray blocks" in low
    return all(w in low for w in t.split() if len(w) >= 4)


def _extract_literal_noun_phrases(text: str) -> list[str]:
    """Extract 1-2 concrete physical object phrases directly from beat text."""
    seen: set[str] = set()
    out: list[str] = []
    for m in _LITERAL_NOUN_PHRASE_RE.finditer(text or ""):
        phrase = re.sub(r"^(?:a|an|the)\s+", "", m.group(0).strip(), flags=re.IGNORECASE).strip()
        norm_p = phrase.lower()
        if not phrase or norm_p in seen:
            continue
        seen.add(norm_p)
        out.append(phrase)
        if len(out) >= 2:
            break
    return out


def _enforce_2d_lateral_motion(text: str) -> str:
    """Replace Z-axis 'slides forward' phrasing with 2D lateral motion ('slides gently sideways')."""
    if not text:
        return text
    return _Z_AXIS_FORWARD_RE.sub(
        lambda m: f"{m.group(1)} gently sideways",
        text,
    )


def _dedupe_motion_verb(action: str, motion_type: Literal["translate", "rotate"]) -> str:
    """Normalize disallowed motion verbs ('glides' -> 'slides', 'pivots' -> 'turns') to plain v3 verbs."""
    action = re.sub(r"\bglides\b", "slides", action, flags=re.IGNORECASE)
    action = re.sub(r"\bglide\b", "slide", action, flags=re.IGNORECASE)
    action = re.sub(r"\bgliding\b", "sliding", action, flags=re.IGNORECASE)
    if motion_type == "rotate":
        action = re.sub(r"\bpivots\b", "turns", action, flags=re.IGNORECASE)
        action = re.sub(r"\bpivot\b", "turn", action, flags=re.IGNORECASE)
        action = re.sub(r"\bpivoting\b", "turning", action, flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", action).strip(" .,:;")


_MOTION_VERB_CLAUSES: dict[str, tuple[str, Literal["translate", "rotate"]]] = {
    "hinge_pivot": ("turns cleanly on one corner pin and stops level", "rotate"),
    "peel_reveal": ("lifts sideways to reveal underneath and settles still", "translate"),
    "stamp_settle": ("lowers firmly onto the cardstock and holds still", "translate"),
    "unfold_open": ("opens flat across the surface and holds level", "rotate"),
    "part_split": ("slides apart left and right and stops clean", "translate"),
    "shadow_sweep": ("drifts sideways across the cardstock and stops clean", "translate"),
    "drawer_pull": ("slides outward along one track and stops cleanly", "translate"),
    "pendulum_tilt": ("tilts gently to one side and settles level", "rotate"),
    "card_tuck": ("slides neatly beneath the top layer and stops", "translate"),
    "dial_turn": ("rotates a quarter turn clockwise and holds still", "rotate"),
}
_RAW_SNAKE_KEY_RE = re.compile(r"\b[a-z]+_[a-z0-9_]+\s*:", re.IGNORECASE)
_RAW_MOTION_KEY_RE = re.compile(
    r"(?:\(\s*[a-z]+_[a-z0-9_]+\s*:[^)]*\)?|\b[a-z]+_[a-z0-9_]+\s*:)",
    re.IGNORECASE,
)
_STOP_POINT_RE = re.compile(r"\b(?:stops?|holds?|settles?|rests?)\b", re.IGNORECASE)


def _dedupe_adjacent_words(text: str) -> str:
    """Collapse consecutive duplicate or singular/plural word pairs and double 'beside' clauses."""
    words = (text or "").split()
    if not words:
        return ""
    deduped: list[str] = []
    for w in words:
        if deduped:
            prev_low = re.sub(r"[^a-z0-9]", "", deduped[-1].lower())
            cur_low = re.sub(r"[^a-z0-9]", "", w.lower())
            if prev_low and cur_low and (
                prev_low == cur_low
                or f"{prev_low}s" == cur_low
                or prev_low == f"{cur_low}s"
            ):
                if len(cur_low) > len(prev_low):
                    deduped[-1] = w
                continue
        deduped.append(w)
    out = " ".join(deduped)
    # Prevent double 'beside X ... beside Y' or 'X beside X' in a single subject clause
    parts = re.split(r"\bbeside\b", out, flags=re.IGNORECASE)
    if len(parts) == 2:
        left, right = parts[0].strip(), parts[1].strip()
        if right and (left.lower() == right.lower() or left.lower().endswith(" " + right.lower())):
            out = left
    elif len(parts) > 2:
        out = f"{parts[0].rstrip()} beside {parts[1].strip()} paired with {' paired with '.join(p.strip() for p in parts[2:])}"
    return re.sub(r"\s+", " ", out).strip(" ,.;:")


def motion_prompt(
    action: str | None,
    mode: Literal["direct", "agent"] = "direct",
    shot_id: str = "S01",
    motion_type: Literal["translate", "rotate"] | None = None,
    theme: str | None = None,
    motion_verb: str = "",
) -> str | None:
    """Assemble an exact Google Flow ANIMATE motion prompt (clean complete English motion clause + physics-matched tail)."""
    if not action or action == "no":
        return None
    fixed = _style_fixed(theme)
    clean_act = _RAW_MOTION_KEY_RE.sub("", _clean_frag(action)).strip(" ,.:;()")
    for _ in range(2):
        stripped = _TRAILING_PAPER_SURFACE_RE.sub("", clean_act).strip(" .,:;")
        if stripped == clean_act:
            break
        clean_act = stripped
    if not clean_act:
        clean_act = "The central paper piece moves gently"

    verb_mtype: Literal["translate", "rotate"] | None = None
    if motion_verb and motion_verb in _MOTION_VERB_CLAUSES:
        clause, verb_mtype = _MOTION_VERB_CLAUSES[motion_verb]
        vm = PLAIN_MOTION_VERBS_RE.search(clean_act)
        subj_phrase = clean_act[: vm.start()].strip(" ,.:;") if vm and vm.start() > 0 else "The central paper piece"
        if not subj_phrase:
            subj_phrase = "The central paper piece"
        max_subj_words = max(2, 15 - len(clause.split()))
        subj_words = subj_phrase.split()
        if len(subj_words) > max_subj_words:
            subj_phrase = " ".join(subj_words[:max_subj_words]).rstrip(".,;:(")
        clean_act = f"{subj_phrase} {clause}"
    elif not _STOP_POINT_RE.search(clean_act) and len(clean_act.split()) <= 12:
        clean_act = f"{clean_act} and holds still"

    words = clean_act.split()
    if len(words) > 15:
        clean_act = " ".join(words[:15]).rstrip(".,;:(")
    mtype: Literal["translate", "rotate"] = motion_type or verb_mtype or (
        "rotate" if ROTATE_VERBS_RE.search(clean_act) else "translate"
    )
    clean_act = _enforce_2d_lateral_motion(_dedupe_motion_verb(clean_act, mtype))
    if clean_act and clean_act[0].islower() and not re.match(r"^[a-z]-[a-z]", clean_act):
        clean_act = clean_act[0].upper() + clean_act[1:]
    tail = fixed["motion_tail_rotate"] if mtype == "rotate" else fixed["motion_tail_translate"]
    body = _enforce_2d_lateral_motion(f"{fixed['motion_prefix']} {clean_act}, {tail}")
    return f"ANIMATE {shot_id}: {body}" if mode == "agent" else body


_CLAUSE_STARTERS: frozenset[str] = frozenset(
    {
        "and", "but", "or", "so", "yet", "because", "while", "when", "where",
        "until", "unless", "before", "after", "although", "though", "that",
        "which", "who", "if", "as", "than", "without", "instead",
    }
)
_NO_BREAK_BEFORE: frozenset[str] = frozenset(
    {
        "along", "away", "out", "up", "down", "off", "back", "apart", "in",
        "on", "over", "through", "forward", "aside", "around", "into", "onto",
        "of", "to", "for", "with", "at", "by", "from",
    }
)
_NO_BREAK_AFTER: frozenset[str] = frozenset(
    {
        "the", "a", "an", "this", "that", "these", "those", "my", "your",
        "his", "her", "its", "our", "their", "of", "to", "for", "with", "in",
        "on", "at", "by", "from", "and", "or", "but",
    }
)


def _split_long_clause(words: list[str], max_words: int = 19) -> list[str]:
    """Split an over-long unpunctuated clause without breaking verb+particle or determiner+noun pairs."""
    if len(words) <= max_words:
        return [" ".join(words)]
    lo = max(4, len(words) // 3)
    hi = min(len(words) - 4, (2 * len(words)) // 3)
    if lo > hi:
        lo, hi = 1, len(words) - 1
    mid = len(words) / 2.0
    best_idx = len(words) // 2
    best_score = -1e9
    for i in range(lo, hi + 1):
        prev_tok = re.sub(r"[^a-z]", "", words[i - 1].lower())
        next_tok = re.sub(r"[^a-z]", "", words[i].lower())
        score = -abs(i - mid) * 0.5
        if next_tok in _CLAUSE_STARTERS:
            score += 12.0
        if next_tok in _NO_BREAK_BEFORE:
            score -= 15.0
        if prev_tok in _NO_BREAK_AFTER:
            score -= 10.0
        if score > best_score:
            best_score = score
            best_idx = i
    left = words[:best_idx]
    right = words[best_idx:]
    out: list[str] = []
    out.extend(_split_long_clause(left, max_words=max_words) if len(left) > max_words else [" ".join(left)])
    out.extend(_split_long_clause(right, max_words=max_words) if len(right) > max_words else [" ".join(right)])
    return out


def _segment_text_into_shots(text: str, target_words: int = 27) -> list[str]:
    """Split narration ONLY at sentence boundaries, merging short sentences into 7-14s (~18-35w) shots."""
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]
    if not sentences:
        return []
    chunks: list[str] = []
    cur: list[str] = []
    for sent in sentences:
        sw = sent.split()
        if not cur:
            cur = list(sw)
            continue
        if len(cur) + len(sw) <= 35 and (len(cur) < 18 or len(cur) + len(sw) <= max(28, target_words + 7)):
            cur.extend(sw)
        else:
            chunks.append(" ".join(cur))
            cur = list(sw)
    if cur:
        if chunks and len(cur) < 16 and len(chunks[-1].split()) + len(cur) <= 38:
            chunks[-1] = chunks[-1] + " " + " ".join(cur)
        else:
            chunks.append(" ".join(cur))
    return chunks


def _short_quote(text: str, max_words: int = 11) -> str:
    words = text.strip().split()
    if len(words) <= max_words:
        return " ".join(words)
    return " ".join(words[:max_words]) + "..."


def _take_bank_scene(
    buckets: list[str],
    used_subjects: set[str],
    used_bank_keys: set[tuple[str, int]],
) -> tuple[str, str, str, str, str, str, str] | None:
    """Return the first unused concrete scene (with supporting_layers) from ordered semantic buckets."""
    for bucket in buckets:
        items = SEMANTIC_SCENE_BANK.get(bucket, [])
        for idx, entry in enumerate(items):
            key = (bucket, idx)
            if key in used_bank_keys or _norm(entry[0]) in used_subjects:
                continue
            used_bank_keys.add(key)
            layers = entry[6] if len(entry) >= 7 else MOTIF_SUPPORTING_LAYERS.get("custom", "")
            return (entry[0], entry[1], entry[2], entry[3], entry[4], entry[5], layers)
    return None


def _sanitize_visual_phrase(text: str) -> str:
    """Convert or strip lint-forbidden words while preserving concrete script nouns."""
    txt = _strip_filler_adverbs(_clean_frag(text or ""))
    if not txt:
        return ""
    replacements = (
        (r"\bwooden\b", "cardstock"),
        (r"\bwood\b", "cardstock"),
        (r"\byellow\b", "mustard"),
        (r"\bphotographs?\b", "prints"),
        (r"\bphotos?\b", "prints"),
        (r"\bstone\b", "paper"),
        (r"\bred\b", "terracotta"),
        (r"\borange\b", "terracotta"),
        (r"\bblue\b", "charcoal"),
        (r"\bpurple\b", "charcoal"),
        (r"\bpink\b", "terracotta"),
    )
    for pat, rep in replacements:
        txt = re.sub(pat, rep, txt, flags=re.IGNORECASE)
    for bad_re in (
        HEX_RE,
        ZERO_TEXT_RE,
        OFF_PALETTE_RE,
        BANNED_RE,
        FILLER_RE,
        ANATOMY_RE,
        CAMERA_RE,
        POSITIONAL_RE,
        STILL_MOTION_VERB_RE,
        BANNED_ABSTRACT_FILLERS_RE,
        BANNED_PROPS_RE,
    ):
        txt = bad_re.sub("", txt)
    txt = re.sub(r"\s+", " ", txt).strip(" ,.;:-")
    return txt


def _is_clean_visual_phrase(text: str, seg_low: str = "") -> bool:
    """Return True if a candidate subject/layer/pose passes all lint safety regexes and trope gates."""
    low = (text or "").strip().lower()
    if not low:
        return False
    for bad_re in (
        HEX_RE,
        ZERO_TEXT_RE,
        OFF_PALETTE_RE,
        BANNED_RE,
        FILLER_RE,
        GENERIC_FILLER_OBJECT_RE,
        ABSTRACT_RIDDLE_RE,
        ANATOMY_RE,
        CAMERA_RE,
        POSITIONAL_RE,
        STILL_MOTION_VERB_RE,
        BANNED_ABSTRACT_FILLERS_RE,
        BANNED_PROPS_RE,
    ):
        if bad_re.search(low):
            return False
    if re.search(r"\b(?:pastor|stethoscope|control\s+panel|pedestal|staircase)\b", low):
        if not any(w in seg_low for w in ("pastor", "stethoscope", "control panel", "pedestal", "staircase")):
            return False
    if re.search(r"\b(?:fountain\s+pen|wax\s+seal|pen\s+nib|quill)\b", low):
        if not re.search(r"\b(?:fountain\s+pen|wax\s+seal|letter|letters|pen|diary)\b", seg_low):
            return False
    return True


def _clean_props_layers(props: list[str] | None, exclude_text: str = "", seg_low: str = "") -> str:
    """Build a neutral warm-gray supporting_layers phrase from concrete script props without leading 'layered'."""
    excl_low = (exclude_text or "").lower()
    cleaned: list[str] = []
    seen: set[str] = set()
    for raw in (props or []):
        item = _clean_anchor_noun(_sanitize_visual_phrase(str(raw)))
        item_low = item.lower()
        if not item or item_low in seen or item_low in excl_low:
            continue
        if not _is_clean_visual_phrase(item, seg_low=seg_low):
            continue
        # Strip extra accent words from layers so used_accents stays <= 2 per shot
        item = re.sub(r"\b(?:terracotta|mustard|sage\s+green|charcoal)\b", "", item, flags=re.IGNORECASE)
        item = re.sub(r"\s+", " ", item).strip(" ,.;:-")
        if not item:
            continue
        seen.add(item_low)
        cleaned.append(item)
        if len(cleaned) >= 2:
            break
    if len(cleaned) >= 2:
        return f"trimmed warm-gray cardstock {cleaned[0]} beside {cleaned[1]}"
    if len(cleaned) == 1:
        return f"trimmed warm-gray cardstock {cleaned[0]} and torn parchment strip"
    return "cutout warm-gray paper strips with soft contact shadows"


_POSTURE_PREFIX_RE = re.compile(
    r"^(?:resting\s+flat|poised\s+cleanly|standing\s+upright|angled\s+diagonally)\b[,:\s]*",
    re.IGNORECASE,
)


def _strip_posture_words(text: str) -> str:
    out = re.sub(
        r"\b(?:resting\s+flat|poised\s+cleanly|standing\s+upright|angled\s+diagonally)\b",
        "",
        text or "",
        flags=re.IGNORECASE,
    )
    return re.sub(r"\s+", " ", out).strip(" ,.;:-")


def _extract_script_fallback_nouns(seg_txt: str, chapter: str = "") -> list[str]:
    """Extract clean concrete nouns from narration/chapter without falling back to unrelated Episode 1 archetypes."""
    nouns = [_clean_anchor_noun(_sanitize_visual_phrase(n)) for n in _extract_literal_noun_phrases(seg_txt)]
    nouns = [n for n in nouns if n and _is_clean_visual_phrase(n, seg_low=(seg_txt or "").lower())]
    if nouns:
        return nouns[:2]
    stop = {
        "that", "this", "with", "from", "into", "about", "when", "what", "which", "there", "their",
        "they", "them", "your", "have", "been", "were", "will", "would", "could", "should", "just",
        "than", "then", "also", "only", "more", "most", "some", "many", "each", "both", "very",
        "because", "while", "before", "after", "under", "over", "between", "without", "never",
    }
    words = re.findall(r"\b[a-z][a-z-]{3,15}\b", f"{seg_txt} {chapter}".lower())
    picked: list[str] = []
    for w in words:
        if w in stop or w in picked:
            continue
        cand = _clean_anchor_noun(_sanitize_visual_phrase(w))
        if cand and _is_clean_visual_phrase(cand, seg_low=(seg_txt or "").lower()) and cand.lower() not in {"paper", "cardstock", "cream"}:
            picked.append(cand)
        if len(picked) >= 2:
            break
    return picked or ["editorial sheet"]


def _pick_motion_noun_from_subject(subj: str, props_clean: list[str]) -> str:
    """Find a MOVING_NOUNS_RE token actually present in subj so ANIMATE matches STILL."""
    subj_low = _norm(subj)
    found = MOVING_NOUNS_RE.findall(subj_low)
    for tok in found:
        tok_s = tok.rstrip("s")
        if tok_s and tok_s not in ("figure", "silhouette", "cutout") or tok_s in subj_low:
            return tok_s
    for pr in props_clean:
        for tok in pr.lower().split():
            if len(tok) >= 3 and tok in subj_low:
                return tok
    return "cutout"


def _build_script_grounded_scene(
    seg_txt: str,
    chapter: str,
    beat_visual_hint: dict[str, Any] | None,
    literal_nouns: list[str],
    used_subjects: set[str],
    pos: int,
    accent_override: str | None = None,
) -> tuple[str, str, str, str, str, str, str, str]:
    """Build a unique script-grounded paper collage scene directly from beat subject, props, action, and literal nouns."""
    hint = beat_visual_hint or {}
    seg_low = (seg_txt or "").lower()
    acc_pick = accent_override or _infer_symbolic_accent(
        seg_txt,
        chapter=chapter,
        mood=str(hint.get("mood") or ""),
    )

    raw_props = list(hint.get("props") or [])
    clean_props: list[str] = []
    for p in raw_props + list(literal_nouns):
        cp = _clean_anchor_noun(_sanitize_visual_phrase(str(p)))
        if cp and cp.lower() not in {x.lower() for x in clean_props} and _is_clean_visual_phrase(cp, seg_low=seg_low):
            clean_props.append(cp)

    subj_idea = _clean_anchor_noun(_sanitize_visual_phrase(_strip_posture_words(str(hint.get("subject_idea") or ""))))
    if subj_idea and not _is_clean_visual_phrase(subj_idea, seg_low=seg_low):
        subj_idea = ""

    fallback_nouns = _extract_script_fallback_nouns(seg_txt, chapter=chapter)
    lead_noun = clean_props[0] if clean_props else fallback_nouns[0]
    second_noun = clean_props[1] if len(clean_props) >= 2 else (fallback_nouns[1] if len(fallback_nouns) >= 2 else "archival card")

    editorial_extras = (
        "folded archival folio",
        "warm-gray index tab",
        "notched parchment marker",
        "torn divider strip",
        "comparison card",
        "creased drafting sheet",
        "slotted tally slip",
        "beveled frame mat",
        "matte docket band",
        "pinned envelope flap",
        "accordion fold strip",
        "clipped parcel tag",
    )

    primary_cands: list[str] = []
    if subj_idea:
        if len(subj_idea.split()) <= 12 and lead_noun.lower() not in subj_idea.lower():
            primary_cands.append(f"layered cardstock {subj_idea} beside {lead_noun}")
        primary_cands.append(f"layered cardstock {subj_idea}")
    if clean_props and len(clean_props) >= 2:
        primary_cands.append(f"layered cardstock {clean_props[0]} beside {clean_props[1]}")
    primary_cands.append(f"layered cardstock {lead_noun} beside {second_noun}")

    rotated_cands: list[str] = []
    n_ext = len(editorial_extras)
    for idx_e in range(n_ext):
        e1 = editorial_extras[(idx_e + pos) % n_ext]
        e2 = editorial_extras[(idx_e + pos + 3) % n_ext]
        e3 = editorial_extras[(idx_e + pos + 5) % n_ext]
        rotated_cands.extend(
            (
                f"cutout {acc_pick} {lead_noun} facing {e1}",
                f"matte {acc_pick} {e1} paired with {second_noun}",
                f"trimmed {acc_pick} {second_noun} framing {e2}",
                f"creased {acc_pick} {e1} beside {e2}",
                f"scored {acc_pick} {e2} across from {e3}",
                f"beveled {acc_pick} {e3} aligned near {lead_noun}",
            )
        )
    candidates = primary_cands + rotated_cands

    chosen_subj = ""
    for cand in candidates:
        c = _dedupe_adjacent_words(re.sub(r"\s+", " ", cand).strip(" ,.;:"))
        # Ensure lead accent color appears cleanly when no accent yet
        if not any(re.search(rf"\b{re.escape(a).replace(r'\ ', r'[- ]')}\b", c.lower()) for a in ACCENTS):
            c = f"{acc_pick} {c}"
        c = _dedupe_adjacent_words(c)
        words = c.split()
        if len(words) > 27:
            c = " ".join(words[:27]).rstrip(" ,.;:-")
        if _norm(c) in used_subjects:
            continue
        if any(_sentence_overlap_ratio(prev, c) >= 0.72 for prev in used_subjects if len(prev.split()) >= 5):
            continue
        if _is_clean_visual_phrase(c, seg_low=seg_low):
            chosen_subj = c
            break

    if not chosen_subj:
        for i_ext, e1 in enumerate(editorial_extras):
            e2 = editorial_extras[(i_ext + 4) % len(editorial_extras)]
            e3 = editorial_extras[(i_ext + 7) % len(editorial_extras)]
            fb = f"embossed {acc_pick} {e1} with {e2} and {e3}"
            if _norm(fb) not in used_subjects and not any(
                _sentence_overlap_ratio(prev, fb) >= 0.72 for prev in used_subjects if len(prev.split()) >= 5
            ) and _is_clean_visual_phrase(fb, seg_low=seg_low):
                chosen_subj = fb
                break
    if not chosen_subj:
        idx_num = len(used_subjects) + 1
        chosen_subj = f"folded {acc_pick} cutout {idx_num} beside archival folio"
        chosen_subj = _sanitize_visual_phrase(chosen_subj) or f"{acc_pick} cutout beside archival folio"

    pose_opts = (
        "arranged cleanly on open cream paper",
        "spaced neatly side by side",
        "positioned cleanly across open paper",
        "aligned thoughtfully along open cardstock",
    )
    pose = pose_opts[pos % len(pose_opts)]

    dist_raw = str(hint.get("framing") or "").strip().lower()
    dist_map = {"overhead_wide": "wide", "wide": "wide", "overhead_medium": "medium", "medium": "medium", "closeup_cutout": "close", "close": "close"}
    dist = dist_map.get(dist_raw, DISTANCES[pos % len(DISTANCES)])

    layers = _clean_props_layers(raw_props or clean_props, exclude_text=chosen_subj, seg_low=seg_low)

    mov_noun = _pick_motion_noun_from_subject(chosen_subj, clean_props or [lead_noun])
    action_idea = _sanitize_visual_phrase(str(hint.get("motion_idea_for_animate_only") or ""))
    # Use action_idea only when it uses a plain allowed verb, stays <= 12 words, doesn't step an inanimate noun, and references a STILL element
    action_ok = (
        bool(action_idea)
        and len(action_idea.split()) <= 12
        and bool(PLAIN_MOTION_VERBS_RE.search(action_idea))
        and not CAMERA_RE.search(action_idea)
        and not ANIMATE_BANNED_RE.search(action_idea)
        and not MOTION_BAD_VERBS_RE.search(action_idea)
        and not _Z_AXIS_FORWARD_RE.search(action_idea)
        and not (_STEP_VERB_RE.search(action_idea) and not _STEPPING_AGENT_RE.search(action_idea))
        and any(n.rstrip("s") in _norm(f"{chosen_subj} {layers} {pose}") for n in MOVING_NOUNS_RE.findall(_norm(action_idea)))
    )
    if action_ok:
        motion = action_idea
    else:
        verb = "tilts" if pos % 3 == 1 else "slides"
        motion = f"The cardstock {mov_noun} {verb} gently left"
    mtype = "rotate" if ROTATE_VERBS_RE.search(motion) else "translate"
    return "custom", chosen_subj, pose, acc_pick, dist, motion, mtype, layers


def _select_shot_visual(
    seg_txt: str,
    chapter: str,
    used_counts: dict[str, int],
    used_subjects: set[str],
    used_bank_keys: set[tuple[str, int]],
    prev_motif: str,
    pos: int,
    total_shots: int,
    full_script_lower: str,
    hook_shot_info: tuple[str, str, str, str] | None = None,
    beat_visual_hint: dict[str, Any] | None = None,
) -> tuple[str, str, str, str, str, str, str, str]:
    """Choose unique script-grounded paper cut-out scene with layered props, polarity alignment, and zero legacy trope leakage."""
    seg_low = seg_txt.lower()
    hint = beat_visual_hint or {}
    hint_low = f"{hint.get('subject_idea') or ''} {' '.join(hint.get('props') or [])}".lower()
    strict_ref_low = f"{seg_low} {hint_low}"
    max_custom = max_custom_shots()

    literal_nouns = [
        _clean_anchor_noun(_sanitize_visual_phrase(n))
        for n in _extract_literal_noun_phrases(seg_txt)
        if _clean_anchor_noun(_sanitize_visual_phrase(n))
    ]
    has_script_visuals = bool(
        (hint.get("subject_idea") or "").strip()
        or (hint.get("props") or [])
        or literal_nouns
    )

    # 1. Hook first shot, Penultimate hopeful resolution, & Ending callback shot
    if pos == 0:
        if any(k in strict_ref_low for k in ("bonhoeffer", "christmas")) or (
            any(k in seg_low for k in ("fountain pen", "letter", "wrote", "diary"))
            and not (hint.get("props") or literal_nouns)
        ):
            subj, pose, dist = MOTIF_PRESETS["desk_pen"]["variants"][0]
            return "desk_pen", subj, pose, "mustard", dist, MOTIF_PRESETS["desk_pen"]["motion"], "translate", MOTIF_SUPPORTING_LAYERS["desk_pen"]
        if has_script_visuals:
            return _build_script_grounded_scene(
                seg_txt, chapter, hint, literal_nouns, used_subjects, pos, accent_override="mustard"
            )
        if any(k in strict_ref_low for k in ("crowd", "conform", "consensus", "clustered figures")):
            subj, pose, dist = MOTIF_PRESETS["crowd_one"]["variants"][0]
            return "crowd_one", subj, pose, "terracotta", dist, "The clustered terracotta figures turn closer toward the paper figure", "rotate", MOTIF_SUPPORTING_LAYERS["crowd_one"]
        return _build_script_grounded_scene(
            seg_txt, chapter, hint, literal_nouns, used_subjects, pos, accent_override="mustard"
        )

    if total_shots >= 6 and pos == total_shots - 2:
        if has_script_visuals and used_counts.get("custom", 0) < max_custom:
            return _build_script_grounded_scene(
                seg_txt, chapter, hint, literal_nouns, used_subjects, pos, accent_override="sage green"
            )
        for res_motif, res_acc in (("bridge", "sage green"), ("sprout", "sage green")):
            if used_counts.get(res_motif, 0) < 3 and res_motif != prev_motif:
                preset = MOTIF_PRESETS[res_motif]
                for subj, pose, dist in preset["variants"]:
                    if _norm(subj) not in used_subjects:
                        mtype = "rotate" if ROTATE_VERBS_RE.search(preset["motion"]) else "translate"
                        return res_motif, subj, pose, res_acc, dist, preset["motion"], mtype, MOTIF_SUPPORTING_LAYERS.get(res_motif, "")

    if pos == total_shots - 1:
        if hook_shot_info is not None:
            h_motif, h_subj, h_pose, h_dist = hook_shot_info
            cb_subj = re.sub(
                r"\b(?:terracotta|mustard|charcoal|warm-gray)\b",
                "sage green",
                h_subj,
                count=1,
                flags=re.IGNORECASE,
            )
            if "sage green" not in cb_subj.lower():
                cb_subj = f"sage green {cb_subj}"
            return h_motif, cb_subj, h_pose, "sage green", h_dist, "The central paper piece slides calmly", "translate", MOTIF_SUPPORTING_LAYERS.get(h_motif, "")
        return _build_script_grounded_scene(
            seg_txt, chapter, hint, literal_nouns, used_subjects, pos, accent_override="sage green"
        )

    # Polarity & cue flags
    has_ally = bool(re.search(r"\b(?:ally|allies|companion|partner|friend|trust|trusted|together)\b", seg_low))
    is_surrender_line = any(
        k in seg_low for k in ("surrender", "stripped", "bypass", "blindly", "hand over", "outsource", "sleepwalk", "vulnerable", "stops thinking", "stop thinking")
    ) and not any(k in seg_low for k in ("defend", "protect", "resist"))
    is_conflict_line = any(
        k in seg_low
        for k in (
            "flawed", "wrong consensus", "overruled", "conform", "foolish", "catastrophe", "disaster",
            "bias", "pressure", "killing", "stiffen", "fail", "objections", "rupturing", "broke apart",
        )
    ) and not has_ally

    # 2. Primary source of truth: script-grounded scene from beat subject, props, action, & literal nouns
    if used_counts.get("custom", 0) < max_custom and has_script_visuals:
        return _build_script_grounded_scene(
            seg_txt, chapter, hint, literal_nouns, used_subjects, pos
        )

    # 3. Strictly-gated semantic scenes (ONLY when the exact real-world nouns appear in this beat)
    if used_counts.get("custom", 0) < max_custom and any(k in strict_ref_low for k in ("rocket", "launch", "shuttle", "o-ring", "booster")):
        picked = _take_bank_scene(["consequence_crisis"], used_subjects, used_bank_keys)
        if picked:
            return "custom", picked[0], picked[1], picked[2], picked[3], picked[4], picked[5], picked[6]

    if used_counts.get("custom", 0) < max_custom and re.search(
        r"\b(?:courtroom|verdict|bureaucrat|eichmann|jerusalem trial)\b", strict_ref_low
    ):
        picked = _take_bank_scene(["authority_institution"], used_subjects, used_bank_keys)
        if picked:
            return "custom", picked[0], picked[1], picked[2], picked[3], picked[4], picked[5], picked[6]

    if used_counts.get("custom", 0) < max_custom and re.search(
        r"\b(?:pastor|church)\b", strict_ref_low
    ):
        picked = _take_bank_scene(["home_everyday"], used_subjects, used_bank_keys)
        if picked:
            return "custom", picked[0], picked[1], picked[2], picked[3], picked[4], picked[5], picked[6]

    if used_counts.get("custom", 0) < max_custom and re.search(
        r"\b(?:stethoscope|doctor|doctors|medical\s+clinic)\b", strict_ref_low
    ):
        picked = _take_bank_scene(["classroom_academic"], used_subjects, used_bank_keys)
        if picked:
            return "custom", picked[0], picked[1], picked[2], picked[3], picked[4], picked[5], picked[6]

    # 4. Strictly-gated motif candidates (never inject unrelated legacy tropes)
    allow_wave = ("flood" in full_script_lower) or ("saucer" in full_script_lower)

    candidate_motifs: list[tuple[str, str | None]] = []
    if any(k in strict_ref_low for k in ("line length", "comparison line", "matching line", "tally")):
        candidate_motifs.append(("table_row", "terracotta" if not has_ally else "sage green"))
    if any(k in strict_ref_low for k in ("lever", "volt", "control panel", "console")):
        candidate_motifs.append(("lever_panel", "charcoal"))
    if any(k in strict_ref_low for k in ("committee", "meeting", "conference", "boardroom", "roundtable")):
        candidate_motifs.append(("round_table", "terracotta"))
    if any(k in strict_ref_low for k in ("prison", "arrest", "cell", "executed", "bars", "prison bars")):
        candidate_motifs.append(("bars", "charcoal"))
    if any(k in strict_ref_low for k in ("letter", "wrote", "penned", "fountain pen", "diary")):
        candidate_motifs.append(("desk_pen", "mustard"))
    if any(k in strict_ref_low for k in ("phone", "online", "social media", "feed", "digital", "scroll", "screen")):
        candidate_motifs.append(("phone_bubbles", "terracotta"))
    if has_ally:
        candidate_motifs.append(("bridge", "sage green"))
    if not is_surrender_line and re.search(r"\b(?:shield|defend|protect|armor)\b", strict_ref_low):
        candidate_motifs.append(("shield", "sage green"))
    if any(k in strict_ref_low for k in ("evidence", "scale", "weigh")):
        candidate_motifs.append(("scale", "mustard"))
    if re.search(r"\b(?:pedestal|plinth|statue)\b", strict_ref_low):
        candidate_motifs.append(("pedestal", "mustard"))
    if any(k in strict_ref_low for k in ("shadow", "thoughtless")):
        candidate_motifs.append(("shadow_figure", "charcoal"))
    if re.search(r"\b(?:mask|disguise)\b", strict_ref_low):
        candidate_motifs.append(("mask", "terracotta"))
    if re.search(r"\b(?:rubber\s+stamp|stamp)\b", strict_ref_low):
        candidate_motifs.append(("stamp", "charcoal"))
    if any(k in strict_ref_low for k in ("island", "isolated", "disconnected")):
        candidate_motifs.append(("island", "sage green"))
    if not is_conflict_line and any(k in strict_ref_low for k in ("connect", "support", "uniting", "reunite")):
        candidate_motifs.append(("bridge", "sage green"))
    if any(k in strict_ref_low for k in ("door", "doors", "doorway", "threshold")):
        candidate_motifs.append(("doors", "mustard"))
    if any(k in strict_ref_low for k in ("spotlight", "exposure")):
        candidate_motifs.append(("spotlight", "mustard"))
    if any(k in strict_ref_low for k in ("speech bubble", "slogan", "shouting")):
        candidate_motifs.append(("speech_bubble", "terracotta"))
    if not is_conflict_line and any(k in strict_ref_low for k in ("sprout", "seedling")):
        candidate_motifs.append(("sprout", "sage green"))
    if allow_wave and any(k in strict_ref_low for k in ("flood", "saucer", "wave")):
        candidate_motifs.append(("wave_saucer", "mustard"))
    if any(k in strict_ref_low for k in ("crowd", "conform", "consensus", "clustered figures")):
        candidate_motifs.append(("crowd_one", "terracotta"))

    hook_motif = hook_shot_info[0] if hook_shot_info else ""
    for cand, acc_override in candidate_motifs:
        if cand == prev_motif:
            continue
        if is_surrender_line and cand in ("shield", "bridge"):
            continue
        if is_conflict_line and cand in ("bridge", "sprout"):
            continue
        cap = 2 if ((hook_motif and cand == hook_motif) or (total_shots >= 6 and cand == "bridge")) and pos < total_shots - 2 else (2 if hook_motif and cand == hook_motif and pos < total_shots - 1 else 3)
        if used_counts.get(cand, 0) >= cap:
            continue
        preset = MOTIF_PRESETS[cand]
        mtype = "rotate" if ROTATE_VERBS_RE.search(preset["motion"]) else "translate"
        for subj, pose, dist in preset["variants"]:
            if "staircase" in subj.lower() and "staircase" not in strict_ref_low:
                continue
            if _norm(subj) not in used_subjects:
                return cand, subj, pose, (acc_override or preset["accent"]), dist, preset["motion"], mtype, MOTIF_SUPPORTING_LAYERS.get(cand, "")

    # 5. Structured script-grounded fallback (never inject unrelated legacy Episode 1 archetypes)
    return _build_script_grounded_scene(
        seg_txt, chapter, hint, literal_nouns, used_subjects, pos
    )


def _reconcile_hold_times(
    hold_secs: list[int],
    target_sec: float,
    is_anim_flags: list[bool] | None = None,
) -> list[int]:
    """Keep holds strictly in [7, 14] seconds within 5% of target_sec."""
    if not hold_secs or target_sec <= 0:
        return hold_secs
    adjusted = list(hold_secs)
    total = sum(adjusted)
    max_diff = target_sec * 0.04
    idx = 0
    while abs(total - target_sec) > max_diff and idx < len(adjusted) * 6:
        pos = idx % len(adjusted)
        if total > target_sec and adjusted[pos] > 7:
            adjusted[pos] -= 1
            total -= 1
        elif total < target_sec and adjusted[pos] < 14:
            adjusted[pos] += 1
            total += 1
        idx += 1
    return adjusted


def _pick_animate_indices(segments: list[dict[str, Any]]) -> set[int]:
    """Select ONLY 4 to 6 key narrative shots (hook letter, Asch turn, mask lift, liftoff, ending ally)."""
    n = len(segments)
    if n == 0:
        return set()
    min_anim = min(4, n)
    max_anim = min(6, n)
    target_anim = min(5, max_anim)

    chosen: list[int] = [0]

    def _add_if_free(idx: int | None) -> bool:
        if idx is None or not (0 <= idx < n) or idx in chosen:
            return False
        if len(chosen) >= max_anim:
            return False
        if (idx - 1 in chosen or idx + 1 in chosen) and n >= 10:
            return False
        chosen.append(idx)
        return True

    # 1. Ending ally shot right before final callback shot (n - 2 if available, else n - 1)
    if n >= 4:
        _add_if_free(n - 2 if n >= 6 else n - 1)

    # 2. Key narrative beats (Asch turn, mask lift, rocket liftoff)
    for cues in (
        ("experiment", "line", "asch", "conform", "ally"),
        ("mask", "disguise", "bureaucrat", "eichmann"),
        ("liftoff", "rocket", "launch", "shuttle", "broke apart"),
        ("tool", "test", "habit", "pause"),
    ):
        hit = next(
            (
                i
                for i, s in enumerate(segments)
                if s.get("orig_asset_type") != "data_card"
                and any(k in s["full_text"].lower() for k in cues)
                and i not in chosen
                and (i - 1 not in chosen and i + 1 not in chosen)
            ),
            None,
        )
        if len(chosen) < target_anim:
            _add_if_free(hit)

    # 3. Guarantee >= 1 hero animated shot inside the Short highlight window, and prioritize Short highlights if under min_anim
    short_idxs = [i for i, s in enumerate(segments) if s.get("is_short_highlight") and s.get("orig_asset_type") != "data_card"]
    if short_idxs and not any(i in chosen for i in short_idxs):
        added = False
        for cand in short_idxs:
            if len(chosen) < target_anim and _add_if_free(cand):
                added = True
                break
        if not added and len(chosen) >= 2:
            chosen[-1] = short_idxs[0]
    for cand in short_idxs:
        if len(chosen) >= target_anim:
            break
        _add_if_free(cand)

    # 4. Guarantee early, middle, and late act coverage first, then fill evenly
    if n >= 12:
        third = n // 3
        for a, b in ((0, third), (third, 2 * third), (2 * third, n)):
            if not any(a <= i < b for i in chosen):
                _add_if_free((a + b) // 2)
    if len(chosen) < min_anim:
        step = max(2, n // max(1, min_anim))
        for cand in range(step, n, step):
            if len(chosen) >= min_anim:
                break
            _add_if_free(cand)
        for cand in range(1, n):
            if len(chosen) >= min_anim:
                break
            _add_if_free(cand)

    return set(sorted(chosen)[:max_anim])


def _reconcile_beat_holds(seg_holds: list[int], beat_target_sec: float, is_anim_flags: list[bool]) -> list[int]:
    """Adjust shot holds inside a single audio-measured beat in [7, 14] seconds."""
    if not seg_holds:
        return seg_holds
    adjusted = list(seg_holds)
    target_int = max(len(adjusted) * 7, round(beat_target_sec))
    total = sum(adjusted)
    for _ in range(len(adjusted) * 6):
        if total == target_int:
            break
        changed = False
        for i in range(len(adjusted)):
            if total < target_int and adjusted[i] < 14:
                adjusted[i] += 1
                total += 1
                changed = True
            elif total > target_int and adjusted[i] > 7:
                adjusted[i] -= 1
                total -= 1
                changed = True
            if total == target_int:
                break
        if not changed:
            break
    return adjusted


def plan_flow_shots(
    script: ExpandedScript,
    durations: dict[str, float] | None = None,
    audio_synced: bool = False,
    theme: str | None = None,
) -> list[dict[str, Any]]:
    """Plan synced shot list from the locked script (7-14s STILL holds, 4-6 ANIMATE shots, layered Vox collage, 0 duplicate scenes)."""
    full_script = " ".join((getattr(b, "display_text", "") or b.narration or "").strip() for b in script.beats)
    total_words = len(full_script.split())
    full_mode = total_words >= 150

    raw_segments: list[dict[str, Any]] = []
    for beat in script.beats:
        beat_text = (getattr(beat, "display_text", "") or beat.narration or "").strip()
        beat_hint = {
            "subject_idea": beat.subject,
            "motion_idea_for_animate_only": beat.action,
            "props": list(beat.props),
            "framing": beat.framing,
            "mood": beat.mood,
        }
        if full_mode:
            segs = _segment_text_into_shots(beat_text, target_words=16)
            beat_words = max(1, sum(len(s.split()) for s in segs))
            beat_dur = (durations or {}).get(beat.beat_id) if audio_synced else None
            for seg_txt in segs:
                wc = len(seg_txt.split())
                if beat_dur and beat_dur > 0:
                    prop_sec = beat_dur * (wc / beat_words)
                    hold_s = max(7, min(14, int(round(prop_sec))))
                else:
                    hold_s = max(7, min(14, round(wc / 2.5)))
                raw_segments.append(
                    {
                        "beat_id": beat.beat_id,
                        "chapter": beat.chapter,
                        "full_text": seg_txt,
                        "script_line": _short_quote(seg_txt),
                        "hold_s": hold_s,
                        "is_short_highlight": beat.is_short_highlight,
                        "orig_asset_type": beat.asset_type,
                        "beat_visual_hint": beat_hint,
                        "beat_dur": beat_dur,
                    }
                )
        else:
            dur = round((durations or {}).get(beat.beat_id, float(beat.duration_est_sec)), 2)
            raw_segments.append(
                {
                    "beat_id": beat.beat_id,
                    "chapter": beat.chapter,
                    "full_text": beat_text,
                    "script_line": _short_quote(beat_text),
                    "hold_s": max(7, min(14, int(round(dur)))),
                    "is_short_highlight": beat.is_short_highlight,
                    "orig_asset_type": beat.asset_type,
                    "beat_visual_hint": beat_hint,
                    "beat_dur": dur if audio_synced else None,
                }
            )

    animate_indices = _pick_animate_indices(raw_segments) if len(raw_segments) >= 10 else {
        i for i, s in enumerate(raw_segments) if s["orig_asset_type"] == "video"
    }
    if len(raw_segments) < 10:
        short_non_data = [
            i for i, s in enumerate(raw_segments)
            if s.get("is_short_highlight")
            and s.get("orig_asset_type") != "data_card"
            and detect_data_card_spec(s["full_text"], s["chapter"]) is None
        ]
        if short_non_data and not any(i in animate_indices for i in short_non_data):
            animate_indices.add(short_non_data[0])

    if full_mode and raw_segments:
        if audio_synced and durations:
            # First reconcile per beat against measured TTS duration
            beat_groups: dict[str, list[int]] = {}
            for i, s in enumerate(raw_segments):
                beat_groups.setdefault(s["beat_id"], []).append(i)
            for bid, idxs in beat_groups.items():
                bdur = raw_segments[idxs[0]].get("beat_dur")
                if bdur and bdur > 0:
                    reconciled_beat = _reconcile_beat_holds(
                        [raw_segments[i]["hold_s"] for i in idxs],
                        bdur,
                        [i in animate_indices for i in idxs],
                    )
                    for i, h in zip(idxs, reconciled_beat):
                        raw_segments[i]["hold_s"] = h
            target_sec = sum(float(durations.get(b.beat_id, b.duration_est_sec)) for b in script.beats)
        else:
            target_sec = total_words / 2.5
        is_anim_flags = [i in animate_indices for i in range(len(raw_segments))]
        reconciled = _reconcile_hold_times(
            [s["hold_s"] for s in raw_segments],
            target_sec,
            is_anim_flags=is_anim_flags,
        )
        for seg, h in zip(raw_segments, reconciled):
            seg["hold_s"] = h

    used_counts: dict[str, int] = {}
    used_subjects: set[str] = set()
    used_bank_keys: set[tuple[str, int]] = set()
    used_motions: set[str] = set()
    used_hero_verbs: set[str] = set()
    verb_bank = _load_motion_verb_bank()
    hero_verb_keys = list(verb_bank.keys())
    shots: list[dict[str, Any]] = []
    last_distances: list[str] = []
    prev_motif = ""
    prev_layout = ""
    prev_motion_verb = ""
    recent_anchors: list[str] = []
    full_lower = full_script.lower()
    fixed = _style_fixed(theme)
    active_theme = fixed["theme_id"]

    hook_shot_info: tuple[str, str, str, str] | None = None
    for idx, seg in enumerate(raw_segments):
        sid = f"S{idx + 1:02d}"
        motif, subj, pose, accent, dist, default_mot, default_mtype, layers = _select_shot_visual(
            seg["full_text"],
            seg["chapter"],
            used_counts,
            used_subjects,
            used_bank_keys,
            prev_motif,
            idx,
            len(raw_segments),
            full_lower,
            hook_shot_info=hook_shot_info,
            beat_visual_hint=seg.get("beat_visual_hint"),
        )
        if idx == 0:
            hook_shot_info = (motif, subj, pose, dist)
        used_counts[motif] = used_counts.get(motif, 0) + 1
        used_subjects.add(_norm(subj))
        prev_motif = motif
        if last_distances and dist == last_distances[-1]:
            dist = DISTANCES[(DISTANCES.index(dist) + 1) % len(DISTANCES)]
        if len(last_distances) >= 2 and last_distances[-2] == last_distances[-1] == dist:
            dist = DISTANCES[(DISTANCES.index(dist) + 1) % len(DISTANCES)]
        last_distances.append(dist)

        is_anim = idx in animate_indices
        asset_type = "video" if is_anim else "still"
        ext = ".mp4" if is_anim else ".png"
        is_cb = idx == len(raw_segments) - 1 and len(raw_segments) >= 2
        bg_tail = _chapter_background_tail(seg["chapter"], accent, fixed, is_callback=is_cb)

        layout_type = LAYOUT_TAXONOMY[idx % len(LAYOUT_TAXONOMY)]
        if layout_type == prev_layout:
            layout_type = LAYOUT_TAXONOMY[(LAYOUT_TAXONOMY.index(layout_type) + 1) % len(LAYOUT_TAXONOMY)]
        prev_layout = layout_type

        beat_props = (seg.get("beat_visual_hint") or {}).get("props")
        anchor_noun = _extract_primary_anchor(_sanitize_visual_phrase(seg["full_text"]), subj, props=beat_props)
        recent_set = {a.lower() for a in recent_anchors[-3:]}
        if not is_cb and anchor_noun.lower() in recent_set:
            alt_pool: list[str] = []
            alt_pool.extend(_extract_literal_noun_phrases(_sanitize_visual_phrase(seg["full_text"])))
            alt_pool.extend(str(p) for p in (beat_props or []))
            for part in re.split(
                r"\b(?:beside|across\s+from|paired\s+with|flanked\s+by|aligned\s+near|facing|framing|flanking|with)\b",
                subj,
                flags=re.IGNORECASE,
            ):
                p_clean = re.sub(
                    r"\b(?:layered|cardstock|paper|cutout|matte|trimmed|creased|scored|beveled|embossed|terracotta|mustard|charcoal|sage\s+green|warm-gray|warm|folded|torn|notched|slotted|pinned)\b",
                    "",
                    part,
                    flags=re.IGNORECASE,
                )
                alt_pool.append(p_clean)
            alt_pool.extend(
                ("archival folio", "index tab", "parchment marker", "divider strip", "comparison card", "drafting sheet", "docket band", "envelope flap")
            )
            alt = next(
                (
                    _clean_anchor_noun(_sanitize_visual_phrase(cand))
                    for cand in alt_pool
                    if _clean_anchor_noun(_sanitize_visual_phrase(cand))
                    and _clean_anchor_noun(_sanitize_visual_phrase(cand)).lower() not in recent_set
                ),
                None,
            )
            if alt:
                anchor_noun = alt
        recent_anchors.append(anchor_noun)

        dominant_accent = "sage" if is_cb else _infer_dominant_accent(seg["full_text"], seg["chapter"])
        visual_tension = _infer_visual_tension(anchor_noun, seg["full_text"], dominant_accent)

        sfx_cue = ""
        if is_anim:
            chosen_verb = next((k for k in hero_verb_keys if k not in used_hero_verbs and k != prev_motion_verb), None)
            if not chosen_verb and hero_verb_keys:
                chosen_verb = next((k for k in hero_verb_keys if k != prev_motion_verb), hero_verb_keys[0])
            motion_verb = chosen_verb or "hinge_pivot"
            used_hero_verbs.add(motion_verb)
            sfx_cue = str((verb_bank.get(motion_verb) or {}).get("sfx") or "paper_slide")
        else:
            motion_verb = STILL_MOTION_PRESETS[idx % 2]
            if motion_verb == prev_motion_verb:
                motion_verb = STILL_MOTION_PRESETS[1] if motion_verb == STILL_MOTION_PRESETS[0] else STILL_MOTION_PRESETS[0]
        prev_motion_verb = motion_verb

        still = still_prompt(
            subj,
            pose,
            accent,
            dist,
            mode="direct",
            shot_id=sid,
            supporting_layers=layers,
            theme=active_theme,
            background_tail=bg_tail,
            layout_type=layout_type,
            visual_tension=visual_tension,
        )
        anim = "no"
        motion_clean: str | None = None
        mtype_val: str | None = None
        if is_anim:
            cand_mot = default_mot
            mtype_val = default_mtype if default_mtype in ("translate", "rotate") else "translate"
            for suffix in ("", " steadily", " gently", " gradually", " cleanly"):
                trial_mot = f"{cand_mot.rstrip('.')}{suffix}"
                trial_anim = motion_prompt(
                    trial_mot,
                    mode="direct",
                    shot_id=sid,
                    motion_type=mtype_val,
                    theme=active_theme,
                    motion_verb=motion_verb,
                ) or "no"
                tail = fixed["motion_tail_rotate"] if mtype_val == "rotate" else fixed["motion_tail_translate"]
                trial_clean = trial_anim.removeprefix(fixed["motion_prefix"]).removesuffix(tail).strip(" ,.")
                if _norm(trial_clean) not in used_motions:
                    anim = trial_anim
                    motion_clean = trial_clean
                    used_motions.add(_norm(trial_clean))
                    break
            if not motion_clean:
                anim = motion_prompt(
                    cand_mot,
                    mode="direct",
                    shot_id=sid,
                    motion_type=mtype_val,
                    theme=active_theme,
                    motion_verb=motion_verb,
                ) or "no"
                tail = fixed["motion_tail_rotate"] if mtype_val == "rotate" else fixed["motion_tail_translate"]
                motion_clean = anim.removeprefix(fixed["motion_prefix"]).removesuffix(tail).strip(" ,.")
                used_motions.add(_norm(motion_clean))

        shots.append(
            {
                "shot_id": sid,
                "id": sid,
                "beat_id": seg["beat_id"],
                "target_filename": f"{sid}_{asset_type}{ext}",
                "asset_type": asset_type,
                "orig_asset_type": seg.get("orig_asset_type", "still"),
                "visual_track": "data_card" if seg.get("orig_asset_type") == "data_card" else ("flow_hero" if is_anim else "cutout_still"),
                "chapter": seg["chapter"],
                "script_line": seg["script_line"],
                "covered_text": seg["full_text"],
                "full_text": seg["full_text"],
                "callback_of": "S01" if is_cb else None,
                "beat_visual_hint": seg["beat_visual_hint"],
                "motif": motif,
                "anchor_noun": anchor_noun,
                "visual_tension": visual_tension,
                "layout_type": layout_type,
                "dominant_accent": dominant_accent,
                "motion_verb": motion_verb,
                "camera_move": (
                    HERO_CAMERA_MOVES.get(motion_verb, f"locked_overhead_{motion_verb}")
                    if is_anim
                    else ("data_card_anim" if seg.get("orig_asset_type") == "data_card" else f"static_{motion_verb}")
                ),
                "sfx_cue": sfx_cue,
                "hold_s": seg["hold_s"],
                "hold_sec": seg["hold_s"],
                "duration_sec": float(seg["hold_s"]),
                "subject": _clean_frag(subj),
                "supporting_layers": _clean_frag(layers),
                "pose": _clean_frag(pose),
                "accent": accent,
                "accent_color": accent,
                "distance": dist,
                "theme": active_theme,
                "background_tail": bg_tail,
                "animate": is_anim,
                "motion_type": mtype_val,
                "motion": motion_clean,
                "still_prompt": still,
                "animate_prompt": anim,
                "prompt": anim if is_anim else still,
                "ingredients": ["CreamCardstockSurface", "PaperCutoutStyleAnchor"],
                "is_short_highlight": seg["is_short_highlight"],
            }
        )
    return shots


class _LLMShotItem(BaseModel):
    id: str
    motif: Literal[
        "pedestal", "step_down", "spotlight", "scale", "mask", "speech_bubble",
        "shadow_figure", "doors", "pillars", "island", "pile", "sprout",
        "crowd_one", "table_row", "shield", "stamp", "lever_panel", "round_table",
        "desk_pen", "bars", "wave_saucer", "phone_bubbles", "bridge", "custom",
    ]
    subject: str = Field(description="Concrete script-grounded layered paper cut-out focal scene, max 28 words, no text/faces/anatomy/abstract shapes")
    supporting_layers: str = Field(
        default="",
        description="Optional 1-2 secondary concrete paper cut-out layers or text-free craft scraps (<= 22 words), e.g. 'torn blank parchment scrap and layered cream cardstock'",
    )
    pose: str = Field(description="Frozen centered spatial arrangement ONLY, max 20 words, no hands/arms/knees/shoulders/head")
    accent: Literal["terracotta", "mustard", "sage green", "charcoal"]
    distance: Literal["wide", "medium", "close"]
    animate: bool
    motion_type: Literal["translate", "rotate"] = Field(
        default="translate",
        description="Physics type when animate=true: 'translate' (2D lateral move across paper: left/right/up/down, NEVER 'forward') or 'rotate' (turning/pivoting in place)",
    )
    motion: str = Field(
        default="",
        description="Required if animate=true (1-2 concrete elements from STILL + 2D lateral/rotational verb: slides left/right/up/down, rotates/tilts/turns/opens/lifts/lowers, max 15 words, NEVER 'slides forward', NO 'glides', NO 'shadow'); empty if false",
    )
    callback_of: str | None = Field(
        default=None,
        description="Set to 'S01' ONLY on the final shot to call back to the hook object with sage green accent.",
    )
    anchor_noun: str = Field(
        default="",
        description="1-2 literal physical nouns extracted directly from this shot's display_text/spoken_text.",
    )
    visual_tension: str = Field(
        default="",
        description="1 concrete phrase showing the psychological conflict physically in paper craft.",
    )
    layout_type: str = Field(
        default="",
        description="One of: split_comparison, macro_detail, wide_isolation, diagonal_tension, layered_stack, cast_shadow_metaphor (never repeat adjacent shot).",
    )
    dominant_accent: str = Field(
        default="",
        description="One dominant emotional color: terracotta (tension/stakes), ochre (history/insight), sage (habit/relief), charcoal (contrast/finality).",
    )
    motion_verb: str = Field(
        default="",
        description="For flow_hero: one unused verb from hinge_pivot, peel_reveal, stamp_settle, unfold_open, part_split, shadow_sweep; for cutout_still: camera_push_3pct or stepped_jitter_10fps.",
    )


class _LLMShotBatch(BaseModel):
    shots: list[_LLMShotItem]


def _apply_llm_item_to_shot(
    sh: dict[str, Any],
    item: _LLMShotItem,
    theme: str | None = None,
) -> dict[str, Any]:
    """Build a fresh shot dict applying an LLM item onto a timing-locked base shot."""
    updated = dict(sh)
    eff_theme = theme or updated.get("theme")
    fixed = _style_fixed(eff_theme)
    active_theme = fixed["theme_id"]
    updated["theme"] = active_theme
    updated["motif"] = item.motif
    updated["callback_of"] = item.callback_of or updated.get("callback_of")
    updated["subject"] = _lower_leading_word(_strip_filler_adverbs(_clean_frag(item.subject)))
    raw_layers = getattr(item, "supporting_layers", "") or ""
    clean_layers = _lower_leading_word(_strip_filler_adverbs(_clean_frag(raw_layers)))
    if not clean_layers:
        clean_layers = MOTIF_SUPPORTING_LAYERS.get(item.motif, "")
    updated["supporting_layers"] = clean_layers
    updated["pose"] = _lower_leading_word(
        _strip_phantom_pose_boilerplate(
            updated["subject"],
            _fix_dangling_pose(_strip_filler_adverbs(item.pose)),
        )
    )
    updated["accent"] = item.accent if item.accent in ACCENTS else updated["accent"]
    updated["accent_color"] = updated["accent"]
    updated["distance"] = item.distance if item.distance in DISTANCES else updated["distance"]
    anchor_noun = (getattr(item, "anchor_noun", "") or "").strip() or _extract_primary_anchor(
        str(updated.get("full_text") or ""), updated["subject"]
    )
    dominant_accent = (getattr(item, "dominant_accent", "") or "").strip().lower() or _infer_dominant_accent(
        str(updated.get("full_text") or ""), str(updated.get("chapter") or "")
    )
    layout_type = (getattr(item, "layout_type", "") or "").strip()
    if layout_type not in LAYOUT_TAXONOMY:
        layout_type = str(updated.get("layout_type") or LAYOUT_TAXONOMY[0])
    visual_tension = (getattr(item, "visual_tension", "") or "").strip() or _infer_visual_tension(
        anchor_noun, str(updated.get("full_text") or ""), dominant_accent
    )
    explicit_mv = (getattr(item, "motion_verb", "") or "").strip()
    motion_verb = explicit_mv or str(updated.get("motion_verb") or "")
    verb_bank = _load_motion_verb_bank()
    if item.animate and item.motion.strip():
        if not explicit_mv or motion_verb not in verb_bank:
            hero_keys = list(verb_bank.keys())
            if hero_keys:
                m_idx = re.search(r"(\d+)", str(updated.get("shot_id") or ""))
                pick_idx = (int(m_idx.group(1)) - 1) % len(hero_keys) if m_idx else 0
                motion_verb = hero_keys[pick_idx]
        updated["visual_track"] = "flow_hero"
    elif motion_verb in verb_bank or not motion_verb:
        m_idx = re.search(r"(\d+)", str(updated.get("shot_id") or ""))
        pick_idx = (int(m_idx.group(1)) - 1) % 2 if m_idx else 0
        motion_verb = STILL_MOTION_PRESETS[pick_idx]
        updated["visual_track"] = "data_card" if updated.get("orig_asset_type") == "data_card" else "cutout_still"
    updated["anchor_noun"] = anchor_noun
    updated["visual_tension"] = visual_tension
    updated["layout_type"] = layout_type
    updated["dominant_accent"] = dominant_accent
    if motion_verb:
        updated["motion_verb"] = motion_verb
        if motion_verb in verb_bank:
            updated["sfx_cue"] = str((verb_bank.get(motion_verb) or {}).get("sfx") or "paper_slide")
            updated["camera_move"] = HERO_CAMERA_MOVES.get(motion_verb, f"locked_overhead_{motion_verb}")
        else:
            updated["camera_move"] = f"static_{motion_verb}"
    bg_tail = _chapter_background_tail(
        updated.get("chapter", ""),
        updated["accent"],
        fixed,
        is_callback=bool(updated.get("callback_of")),
    )
    updated["background_tail"] = bg_tail
    updated["still_prompt"] = still_prompt(
        updated["subject"],
        updated["pose"],
        updated["accent"],
        updated["distance"],
        mode="direct",
        shot_id=updated["shot_id"],
        supporting_layers=updated["supporting_layers"],
        theme=active_theme,
        background_tail=bg_tail,
        layout_type=layout_type,
        visual_tension=visual_tension,
    )
    if item.animate and item.motion.strip():
        mtype: Literal["translate", "rotate"] = item.motion_type if item.motion_type in ("translate", "rotate") else "translate"
        mp = motion_prompt(
            item.motion,
            mode="direct",
            shot_id=updated["shot_id"],
            motion_type=mtype,
            theme=active_theme,
            motion_verb=motion_verb,
        )
        if mp:
            tail = fixed["motion_tail_rotate"] if mtype == "rotate" else fixed["motion_tail_translate"]
            updated["animate"] = True
            updated["asset_type"] = "video"
            updated["target_filename"] = f"{updated['shot_id']}_video.mp4"
            updated["motion_type"] = mtype
            updated["motion"] = mp.removeprefix(fixed["motion_prefix"]).removesuffix(tail).strip(" ,.")
            updated["animate_prompt"] = mp
            updated["prompt"] = mp
            return updated
    updated["animate"] = False
    updated["asset_type"] = "still"
    updated["target_filename"] = f"{updated['shot_id']}_still.png"
    updated["motion_type"] = None
    updated["motion"] = None
    updated["animate_prompt"] = "no"
    updated["prompt"] = updated["still_prompt"]
    return updated


_DIST_CYCLE: dict[str, str] = {"wide": "medium", "medium": "close", "close": "wide"}


def _fix_framing_streaks(
    shots: list[dict[str, Any]],
    prev_distances: list[str] | None = None,
) -> int:
    """Cycle the 3rd consecutive identical framing deterministically without failing LLM batches."""
    recent = [d for d in (prev_distances or [])[-2:] if d in _DIST_CYCLE]
    fixed_count = 0
    for sh in shots:
        dist = _norm(sh.get("distance", ""))
        if dist not in _DIST_CYCLE:
            dist = "medium"
        if len(recent) >= 2 and recent[-2] == recent[-1] == dist:
            dist = _DIST_CYCLE[dist]
            sh["distance"] = dist
            sh["still_prompt"] = still_prompt(
                sh.get("subject", ""),
                sh.get("pose", ""),
                sh.get("accent", "terracotta"),
                dist,
                mode="direct",
                shot_id=sh["shot_id"],
                supporting_layers=sh.get("supporting_layers", ""),
                theme=sh.get("theme"),
                background_tail=sh.get("background_tail"),
            )
            if not sh.get("animate"):
                sh["prompt"] = sh["still_prompt"]
            fixed_count += 1
        elif sh.get("distance") != dist:
            sh["distance"] = dist
        recent.append(dist)
    return fixed_count


def _normalize_motif_tags(
    shots: list[dict[str, Any]],
    prior_motif_counts: dict[str, int] | None = None,
    prev_motif: str = "",
    hook_motif: str = "",
    max_custom: int | None = None,
) -> int:
    """Enforce motif <= 3, custom <= max_custom, and no consecutive named duplicates WITHOUT fabricating fake motif tags."""
    custom_limit = max_custom if max_custom is not None else max_custom_shots()
    counts = dict(prior_motif_counts or {})
    total_counts = dict(counts)
    for sh in shots:
        tm = sh.get("motif", "custom")
        total_counts[tm] = total_counts.get(tm, 0) + 1
    safe_named = [m for m in MOTIFS if m not in ("custom", "wave_saucer")]

    def _cap_for(tag: str) -> int:
        return 2 if (hook_motif and tag == hook_motif) else 3

    def _pick_matching_named(subj: str, last_tag: str) -> str | None:
        under_cap = [
            cand
            for cand in safe_named
            if cand != last_tag
            and total_counts.get(cand, 0) < _cap_for(cand)
            and _subject_matches_motif(subj, cand)
        ]
        if under_cap:
            return min(under_cap, key=lambda c: total_counts.get(c, 0))
        return None

    last_m = prev_motif
    changed = 0
    for sh in shots:
        orig_m = sh.get("motif", "custom")
        m = orig_m
        subj = sh.get("subject", "")
        is_protected = (sh.get("shot_id") == "S01") or bool(sh.get("callback_of"))
        if not is_protected:
            if m == "custom":
                if counts.get("custom", 0) >= custom_limit:
                    cand = _pick_matching_named(subj, last_m)
                    if cand:
                        m = cand
            else:
                if not _subject_matches_motif(subj, m):
                    cand = _pick_matching_named(subj, last_m)
                    if cand:
                        m = cand
                    elif total_counts.get("custom", 0) < custom_limit:
                        m = "custom"
                elif counts.get(m, 0) >= _cap_for(m) or m == last_m:
                    if total_counts.get("custom", 0) < custom_limit:
                        m = "custom"
                    else:
                        cand = _pick_matching_named(subj, last_m)
                        if cand:
                            m = cand
            if m != orig_m:
                sh["motif"] = m
                total_counts[orig_m] = max(0, total_counts.get(orig_m, 0) - 1)
                total_counts[m] = total_counts.get(m, 0) + 1
                changed += 1
        counts[m] = counts.get(m, 0) + 1
        last_m = m
    return changed


def _available_named_motifs_map(
    counts: dict[str, int],
    hook_motif: str = "",
    full_script_lower: str = "",
) -> dict[str, str]:
    """Return remaining capacity and required subject keywords for each active named motif."""
    out: dict[str, str] = {}
    allow_phone = any(
        k in full_script_lower for k in ("phone", "smartphone", "online", "social media", "digital", "viral", "screen")
    )
    for m in MOTIFS:
        if m in ("custom", "wave_saucer"):
            continue
        if m == "phone_bubbles" and full_script_lower and not allow_phone:
            continue
        cap = 2 if (hook_motif and m == hook_motif) else 3
        rem = cap - counts.get(m, 0)
        if rem > 0:
            kws = ", ".join(MOTIF_SUBJECT_KEYWORDS[m][:3])
            out[m] = f"{rem} left — subject MUST include one of: {kws}"
    return out


def _lint_batch_items(
    batch_shots: list[dict[str, Any]],
    full_script: str,
    prior_subjects: set[str],
    prior_motions: set[str],
    prior_motif_counts: dict[str, int],
    is_final_batch: bool = False,
    hook_motif: str = "",
    max_custom_in_batch: int | None = None,
    penultimate_shot_id: str = "",
) -> list[str]:
    """Lint a single batch including cross-batch subject/motion uniqueness and motif caps."""
    errs = lint_flow_plan(
        batch_shots,
        full_script,
        min_animate=0,
        max_animate=len(batch_shots),
        is_batch=True,
        check_final_accent=is_final_batch,
        check_framing_streaks=False,
        penultimate_shot_id=penultimate_shot_id,
    )
    temp_counts = dict(prior_motif_counts)
    batch_custom_count = 0
    effective_hook_motif = hook_motif or (
        batch_shots[0].get("motif", "")
        if batch_shots and (batch_shots[0].get("shot_id") or batch_shots[0].get("id")) == "S01"
        else ""
    )
    for pos, sh in enumerate(batch_shots):
        sid = sh["shot_id"]
        subj_raw = sh.get("subject", "")
        sn = _norm(subj_raw)
        is_final_callback_slot = is_final_batch and pos == len(batch_shots) - 1
        if sn and sn in prior_subjects:
            errs.append(f"{sid}: subject '{subj_raw}' duplicates a prior batch shot")
        elif sn and not is_final_callback_slot and len(subj_raw.split()) >= 5:
            for ps in prior_subjects:
                if len(ps.split()) >= 5 and _sentence_overlap_ratio(ps, subj_raw) >= 0.72:
                    errs.append(f"{sid}: subject '{subj_raw}' duplicates a prior batch shot (near-duplicate of '{ps}')")
                    break
        if sh.get("animate") and sh.get("motion"):
            mk = _norm(sh["motion"])
            if mk in prior_motions:
                errs.append(f"{sid}: motion '{sh['motion']}' duplicates a prior batch animation")
        m = sh.get("motif", "")
        temp_counts[m] = temp_counts.get(m, 0) + 1
        if m == "custom":
            batch_custom_count += 1
        cap = 2 if (effective_hook_motif and effective_hook_motif != "custom" and m == effective_hook_motif and not is_final_callback_slot) else 3
        if m != "custom" and temp_counts[m] > cap:
            errs.append(
                f"{sid}: motif '{m}' exceeds max {cap} before final S01 callback"
                if cap == 2
                else f"{sid}: motif '{m}' exceeds max 3 across batches"
            )
        elif m == "custom":
            max_custom = max_custom_shots()
            if temp_counts[m] > max_custom:
                errs.append(f"{sid}: custom motif exceeds max {max_custom} across batches")
            elif max_custom_in_batch is not None and not is_final_batch and batch_custom_count > max_custom_in_batch:
                errs.append(
                    f"{sid}: custom motif exceeds this batch's budget ({max_custom_in_batch}) — switch to an available named motif"
                )
    return errs


def _extract_failing_shot_ids(
    errs: list[str],
    batch_id_set: set[str],
) -> tuple[list[str], list[str]]:
    """Partition batch lint errors into ordered failing shot IDs and batch-level errors."""
    failing_ids: list[str] = []
    seen: set[str] = set()
    batch_level: list[str] = []
    for e in errs:
        if ":" in e:
            sid = e.split(":", 1)[0].strip()
            if sid in batch_id_set:
                if sid not in seen:
                    seen.add(sid)
                    failing_ids.append(sid)
                continue
        batch_level.append(e)
    return failing_ids, batch_level


def _build_shot_fix_instruction(shot: dict[str, Any], errs: list[str]) -> str:
    """Format concrete before/after retry guidance naming the exact offending field and phrase."""
    sid = shot["shot_id"]
    subj = shot.get("subject", "")
    layers = shot.get("supporting_layers", "")
    pose = shot.get("pose", "")
    mot = shot.get("motion") or ""
    shot_errs = [e for e in errs if e.startswith(f"{sid}:")]
    tips: list[str] = []
    seen: set[str] = set()
    for e in shot_errs:
        msg = ""
        m_kin = re.search(r"STILL (subject|supporting_layers|pose) contains kinetic motion verb '([^']+)'", e)
        if m_kin:
            fld, word = m_kin.group(1), m_kin.group(2)
            cur_val = shot.get(fld, "")
            msg = (
                f"Replace '{word}' in {sid} {fld} ('{cur_val}') with a static pose like "
                "'poised cleanly above center', 'resting flat in center', or 'standing apart'"
            )
        elif m_ban := re.search(r"contains banned word '([^']+)'", e):
            word = m_ban.group(1)
            msg = f"Replace banned word '{word}' in {sid} (subject='{subj}', supporting_layers='{layers}', pose='{pose}') cleanly without banned words"
        elif m_col := re.search(r"contains off-palette color '([^']+)'", e):
            word = m_col.group(1)
            msg = f"Replace off-palette color '{word}' in {sid} with symbolic accent (terracotta, charcoal, mustard, or sage green)"
        elif m_txt := re.search(r"contains forbidden text/date/symbol '([^']+)'", e):
            word = m_txt.group(1)
            msg = (
                f"Replace '{word}' in {sid} with a zero-text substitute "
                "(blank speech bars, plain tilted paper strip, abstract horizontal squiggle lines, or single unmarked paper square)"
            )
        elif m_ana := re.search(r"contains anatomy word '([^']+)'", e):
            word = m_ana.group(1)
            msg = (
                f"Remove anatomy word '{word}' from ALL fields of {sid} "
                f"(subject='{subj}', supporting_layers='{layers}', pose='{pose}', motion='{mot}') — NEVER use hands/arms/fingers/head/shoulders/knees "
                "(describe silhouette shapes or paper props without body parts)"
            )
        elif m_abs := re.search(r"uses abstract geometric riddle '([^']+)'", e):
            word = m_abs.group(1)
            msg = f"Replace abstract geometry '{word}' in {sid} with literal human silhouettes or concrete props from the narration"
        elif "mismatched abstract motif" in e.lower():
            msg = (
                f"{e} — switch `motif` to `'custom'` and depict the concrete people, buildings, or everyday props "
                "explicitly spoken in this shot's `full_text`, plus concrete `supporting_layers`"
            )
        elif "fake motif tag" in e.lower():
            msg = (
                f"{e} — either rewrite `subject` so it literally depicts that motif's physical object, "
                "or set `motif` to the true matching motif from available_named_motifs (or `custom` for concrete script scenes)"
            )
        elif "custom motif exceeds" in e.lower() or "exceeds max" in e.lower():
            msg = (
                f"In {sid}, do NOT use '{shot.get('motif', 'custom')}'; pick an unused motif from `available_named_motifs` "
                "and include one of its required object nouns directly inside `subject`"
            )
        elif "inanimate object cannot use 'steps'" in e.lower():
            msg = (
                f"In {sid}, replace 'steps' in motion ('{mot}') with 'lifts', 'slides', 'lowers', or 'tilts' "
                "(only human figures/silhouettes may 'step')"
            )
        elif "pose repeats subject" in e.lower():
            msg = (
                f"In {sid}, `pose` ('{pose}') repeats `subject` ('{subj}') — rewrite `pose` as a short spatial arrangement ONLY "
                "(e.g. 'angled diagonally at center', 'spaced neatly side by side', 'resting flat at center')"
            )
        elif "duplicates posture" in e.lower():
            msg = (
                f"In {sid}, `subject` already contains a posture phrase duplicated in `pose` — remove the posture phrase "
                "('resting flat', 'poised cleanly', 'standing upright') from `subject` and describe ONLY spatial orientation in `pose`"
            )
        elif "smuggles 'desk_pen'" in e.lower():
            msg = (
                f"In {sid}, do NOT depict a fountain pen/quill/pen nib under `motif='custom'` — choose a distinct non-pen scene "
                "from this shot's exact spoken line (or pick an available named motif)"
            )
        elif "penultimate shot must" in e.lower():
            msg = (
                f"{e} — set `accent='sage green'`, include `'sage green'` explicitly inside `subject`, "
                "and use a hopeful resolution motif (`crowd_one`, `bridge`, `step_down`, `doors`, `sprout`, `pillars`, or ally `custom`) with `animate=true`"
            )
        elif "duplicate still subject" in e.lower() or "duplicates a prior batch shot" in e.lower():
            msg = (
                f"Shot {sid} duplicates another shot's subject ('{subj}') — invent a completely distinct "
                "concrete prop or silhouette arrangement matching this shot's exact spoken line (never copy a sibling sub-shot)"
            )
        else:
            msg = f"{e} (current subject='{subj}', supporting_layers='{layers}', pose='{pose}', motion='{mot}')"
        msg = msg.replace(":\n", "; ")
        if msg not in seen:
            seen.add(msg)
            tips.append(msg)
    return "; ".join(tips) if tips else f"{sid}: rewrite visual fields cleanly"


def _force_final_sage_green(
    sh: dict[str, Any],
    used_motions: set[str] | None = None,
    hook_shot: dict[str, Any] | None = None,
) -> None:
    """Enforce final-shot resolution rules: sage green callback_of S01 when hook_shot is provided."""
    eff_theme = sh.get("theme")
    fixed = _style_fixed(eff_theme)
    subj_low = (sh.get("subject") or "").lower()
    is_blank_filler = bool(
        re.search(r"\b(?:blank\s+(?:sheet|paper)|white\s+paper|sheet\s+of\s+(?:white\s+)?paper)\b", subj_low)
    )
    if hook_shot is not None:
        h_sid = hook_shot.get("shot_id") or hook_shot.get("id") or "S01"
        h_motif = hook_shot.get("motif") or "desk_pen"
        h_subj = hook_shot.get("subject") or ""
        h_layers = hook_shot.get("supporting_layers") or MOTIF_SUPPORTING_LAYERS.get(h_motif, "")
        h_pose = hook_shot.get("pose") or "poised cleanly at center"
        h_dist = hook_shot.get("distance") or "close"
        sh["callback_of"] = h_sid
        sh["accent"] = "sage green"
        sh["accent_color"] = "sage green"
        cur_motif = sh.get("motif") or ""
        matches_hook = (cur_motif == h_motif) and bool(subj_low.strip()) and not is_blank_filler and _subject_matches_motif(sh.get("subject", ""), h_motif)
        if not matches_hook:
            sh["motif"] = h_motif
            cb_subj = re.sub(
                r"\b(?:terracotta|mustard|charcoal|warm-gray|black)\b",
                "sage green",
                h_subj,
                count=1,
                flags=re.IGNORECASE,
            )
            if "sage green" not in cb_subj.lower():
                cb_subj = f"sage green {cb_subj}"
            sh["subject"] = cb_subj
            sh["supporting_layers"] = h_layers
            sh["pose"] = h_pose
            sh["distance"] = h_dist
        elif "sage green" not in f"{sh.get('subject', '')} {sh.get('pose', '')}".lower():
            cb_subj = re.sub(
                r"\b(?:terracotta|mustard|charcoal|warm-gray|black)\b",
                "sage green",
                sh.get("subject", ""),
                count=1,
                flags=re.IGNORECASE,
            )
            if "sage green" not in cb_subj.lower():
                cb_subj = f"sage green {cb_subj}".strip()
            sh["subject"] = cb_subj
        if not sh.get("supporting_layers"):
            sh["supporting_layers"] = h_layers
        bg_tail = sh.get("background_tail")
        if eff_theme and not bg_tail:
            bg_tail = _chapter_background_tail(sh.get("chapter", "Ending"), "sage green", fixed, is_callback=True)
            sh["background_tail"] = bg_tail
        sh["still_prompt"] = still_prompt(
            sh.get("subject", ""),
            sh.get("pose", ""),
            "sage green",
            sh.get("distance", "close"),
            mode="direct",
            shot_id=sh["shot_id"],
            supporting_layers=sh.get("supporting_layers", ""),
            theme=eff_theme,
            background_tail=bg_tail,
        )
        _clear_shot_animation(sh)
        return

    is_callback = bool(sh.get("callback_of"))
    has_silhouette = bool(re.search(r"\b(?:silhouette|figure|cutout)\b", subj_low))

    if is_callback and subj_low.strip() and not is_blank_filler:
        sh["accent"] = "sage green"
        sh["accent_color"] = "sage green"
        sh["still_prompt"] = still_prompt(
            sh.get("subject", ""),
            sh.get("pose", ""),
            "sage green",
            sh.get("distance", "wide"),
            mode="direct",
            shot_id=sh["shot_id"],
            supporting_layers=sh.get("supporting_layers", ""),
            theme=eff_theme,
            background_tail=sh.get("background_tail"),
        )
        sh["prompt"] = sh.get("animate_prompt") if sh.get("animate") else sh["still_prompt"]
        return

    if not has_silhouette or is_blank_filler:
        sh["subject"] = "one sage green faceless human silhouette standing apart from three clustered gray silhouettes"
        sh["pose"] = "poised cleanly at center"
        sh["distance"] = "wide"

    sh["accent"] = "sage green"
    sh["accent_color"] = "sage green"
    sh["still_prompt"] = still_prompt(
        sh.get("subject", ""),
        sh.get("pose", ""),
        "sage green",
        sh.get("distance", "wide"),
        mode="direct",
        shot_id=sh["shot_id"],
        supporting_layers=sh.get("supporting_layers", ""),
        theme=eff_theme,
        background_tail=sh.get("background_tail"),
    )

    if not sh.get("animate") or not (sh.get("motion") or "").strip():
        cur_low = (sh.get("subject") or "").lower()
        noun = "silhouette" if "silhouette" in cur_low else ("figure" if "figure" in cur_low else "cutout")
        cand_mot = f"The sage green {noun} steps cleanly apart"
        if used_motions and _norm(cand_mot) in used_motions:
            cand_mot = f"The sage green {noun} steps firmly clear of the gray crowd"
        mp = motion_prompt(
            cand_mot,
            mode="direct",
            shot_id=sh["shot_id"],
            motion_type="translate",
            theme=eff_theme,
        ) or ""
        tail = fixed["motion_tail_translate"]
        sh["animate"] = True
        sh["asset_type"] = "video"
        sh["target_filename"] = f"{sh['shot_id']}_video.mp4"
        sh["motion_type"] = "translate"
        sh["motion"] = mp.removeprefix(fixed["motion_prefix"]).removesuffix(tail).strip(" ,.") if mp else cand_mot
        sh["animate_prompt"] = mp
        sh["prompt"] = mp
    else:
        sh["prompt"] = sh.get("animate_prompt") or sh["still_prompt"]


def _clear_shot_animation(sh: dict[str, Any]) -> None:
    """Convert a shot back to STILL in place without touching its STILL composition."""
    sh["animate"] = False
    sh["asset_type"] = "still"
    sh["visual_track"] = "data_card" if sh.get("orig_asset_type") == "data_card" else "cutout_still"
    sh["target_filename"] = f"{sh['shot_id']}_still.png"
    sh["motion_type"] = None
    sh["motion"] = None
    sh["animate_prompt"] = "no"
    sh["prompt"] = sh["still_prompt"]


def _rebalance_animation_budget(
    merged: list[dict[str, Any]],
    base_by_id: dict[str, dict[str, Any]],
) -> int:
    """Deterministically enforce minimalist 4-6 ANIMATE shots overall, keeping AI visuals."""
    n = len(merged)
    if n < 10:
        return 0
    lo = 4
    hi = min(6, n)
    changed = 0
    third = n // 3

    def anim_idx() -> list[int]:
        return [i for i, s in enumerate(merged) if s.get("animate")]

    def _third_of(i: int) -> int:
        if third <= 0:
            return 0
        if i < third:
            return 0
        if i < 2 * third:
            return 1
        return 2

    has_callback_end = n >= 6 and bool(merged[-1].get("callback_of"))

    def demote_score(i: int) -> tuple[int, int, int, int]:
        cur = anim_idx()
        others = [j for j in cur if j != i]
        my_act = _third_of(i)
        act_sole = 1 if (third >= 1 and not any(_third_of(j) == my_act for j in others)) else 0
        gap = min((abs(i - j) for j in others), default=99)
        protected = 1 if (i == 0 or (i == n - 2 if has_callback_end else i == n - 1)) else 0
        return (
            protected,
            act_sole,
            1 if merged[i].get("is_short_highlight") else 0,
            gap,
        )

    # 1. Break adjacent animated pairs (protect S01 and penultimate hopeful resolution when callback_of is on final shot)
    for i in range(1, n):
        if merged[i].get("animate") and merged[i - 1].get("animate"):
            if has_callback_end and i == n - 1:
                victim = n - 1
            elif i == n - 1:
                victim = i - 1
            else:
                victim = i if demote_score(i) <= demote_score(i - 1) else i - 1
            _clear_shot_animation(merged[victim])
            changed += 1

    # 2. Trim excess animations down to 6 max
    while len(anim_idx()) > hi:
        protected_set = {0, n - 2} if has_callback_end else {n - 1}
        pool = [idx for idx in anim_idx() if idx not in protected_set] or anim_idx()
        victim = min(pool, key=demote_score)
        _clear_shot_animation(merged[victim])
        changed += 1

    # 3. Promote base-planned animations where the moving noun exists in the AI STILL
    if len(anim_idx()) < lo:
        for i, sh in enumerate(merged):
            if len(anim_idx()) >= lo:
                break
            base = base_by_id.get(sh["shot_id"])
            if sh.get("animate") or not base or not base.get("animate") or not base.get("motion"):
                continue
            if (i > 0 and merged[i - 1].get("animate")) or (i + 1 < n and merged[i + 1].get("animate")):
                continue
            nouns = MOVING_NOUNS_RE.findall(_norm(base["motion"]))
            still_sp = _norm(f"{sh.get('subject', '')} {sh.get('supporting_layers', '')} {sh.get('pose', '')}")
            if not nouns or not any(nn.rstrip("s") in still_sp for nn in nouns):
                continue
            mtype = base.get("motion_type") or "translate"
            mp = motion_prompt(base["motion"], mode="direct", shot_id=sh["shot_id"], motion_type=mtype, theme=sh.get("theme"))
            if not mp or _norm(base["motion"]) in {_norm(s.get("motion") or "") for s in merged if s.get("animate")}:
                continue
            sh["animate"] = True
            sh["asset_type"] = "video"
            sh["target_filename"] = f"{sh['shot_id']}_video.mp4"
            sh["motion_type"] = mtype
            sh["motion"] = base["motion"]
            sh["animate_prompt"] = mp
            sh["prompt"] = mp
            changed += 1
    return changed


def plan_flow_shots_llm(
    script: ExpandedScript,
    durations: dict[str, float] | None = None,
    audio_synced: bool = False,
    strict_llm: bool = False,
    model: str | None = None,
    theme: str | None = None,
    ctx: RunContext | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Use MODEL_VISUAL_CHAIN (or explicit model override) + brand/prompts/visual_planner.md with cross-batch state."""
    run_ctx = ctx or NOOP_CTX
    fixed = _style_fixed(theme)
    active_theme = fixed["theme_id"]
    base_shots = plan_flow_shots(script, durations=durations, audio_synced=audio_synced, theme=active_theme)
    full_script = " ".join(b.narration.strip() for b in script.beats)
    sys_inst = load_visual_planner_prompt()
    max_custom = max_custom_shots()

    if model and model != "auto":
        model_chain = [model] + [m for m in MODEL_VISUAL_CHAIN if m != model]
    else:
        model_chain = list(MODEL_VISUAL_CHAIN)

    n_total = len(base_shots)
    global_min_anim = max(4, math.ceil(n_total * 0.15)) if n_total >= 10 else sum(1 for s in base_shots if s["animate"])
    global_max_anim = max(global_min_anim, math.floor(n_total * 0.25)) if n_total >= 10 else n_total

    merged: list[dict[str, Any]] = []
    fallback_batches: list[dict[str, Any]] = []
    prior_motif_counts: dict[str, int] = {}
    prior_used_subjects: list[str] = []
    prior_subject_set: set[str] = set()
    prior_motion_set: set[str] = set()

    batch_size = 24
    total_batches = max(1, math.ceil(n_total / batch_size))
    for b_idx, start in enumerate(range(0, n_total, batch_size), start=1):
        run_ctx.check_cancelled()
        batch = base_shots[start : start + batch_size]
        shot_range = f"{batch[0]['shot_id']}-{batch[-1]['shot_id']}"
        batch_ids = [s["shot_id"] for s in batch]
        pct = 12 + int(((b_idx - 1) / total_batches) * 76)
        run_ctx.progress(
            pct,
            f"Planning Google Flow shots batch {b_idx}/{total_batches} ({shot_range}) with {model_chain[0]}...",
        )

        short_in_batch = [s["shot_id"] for s in batch if s.get("is_short_highlight")]
        target_anim = max(1, min(5, round(6 * len(batch) / max(1, n_total))))
        short_target_anim = 1 if short_in_batch else 0

        hook_s01_ref = merged[0] if merged else None
        hook_motif_known = (hook_s01_ref or {}).get("motif", "")
        remaining_custom = max(0, max_custom - prior_motif_counts.get("custom", 0))
        remaining_batches = total_batches - b_idx + 1
        max_custom_this_batch = (
            min(remaining_custom, max(2, math.ceil(remaining_custom / remaining_batches)))
            if remaining_custom > 0
            else 0
        )
        payload = {
            "batch_index": b_idx,
            "total_batches": total_batches,
            "theme": active_theme,
            "global_animate_budget": "4 to 6 key shots total across the entire episode (never consecutive)",
            "target_animate_count": target_anim,
            "max_custom_this_batch": max_custom_this_batch,
            "act_distribution_hint": "Spread animated shots evenly across the early, middle, and late portions of this batch (never adjacent).",
            "object_streak_rule": (
                "Treat beat_visual_hint ONLY as rough context — it contains raw words ('spinning', 'rising', 'hand', 'blue', 'thermometer') "
                "that you MUST rewrite into frozen matte paper-cutout nouns (never copy kinetic verbs or banned words into subject/supporting_layers/pose). "
                "Never repeat the same core object for >2 consecutive shots, and match ONLY this sub-shot's exact spoken clause."
            ),
            "motif_honesty_rule": (
                "Extract 1-2 literal physical nouns directly from each shot's `full_text` / `display_text` (e.g., brass key, locked wooden doors, prints, darkroom) "
                "as the primary `subject` (motif='custom' up to max_custom_this_batch). "
                "NEVER inject generic tropes (`fountain pen`, `wax seal`, `figure on a pedestal`, `abstract gray blocks`) unless that beat literally mentions them; "
                "NEVER include outer-border `masking-tape corners` or `taped card` phrasing, and use ONLY 2D lateral/rotational motion (never Z-axis `slides forward`)."
            ),
            "bookend_rule": (
                "S01 (is_first_shot=true) MUST depict the Hook's central object (desk_pen if hook mentions letter/essay/pen/desk/Bonhoeffer) with animate=true, "
                "and reserve 1 slot of S01's motif for the final callback (use S01's motif at most 2 times total across S01..penultimate); "
                "never smuggle fountain pen/quill/pen nib under motif='custom'; "
                "penultimate shot (is_penultimate_shot=true) MUST animate (animate=true) a hopeful resolution (never island/bars/shadow_figure/mask/stamp) and visibly include 'sage green' in subject; "
                "final shot (is_final_shot=true) MUST set callback_of='S01' returning to S01's hook object/motif with sage green accent and animate=false."
            ),
            "available_named_motifs": _available_named_motifs_map(
                prior_motif_counts,
                hook_motif=hook_motif_known,
                full_script_lower=full_script.lower(),
            ),
            "short_highlight_shot_ids": short_in_batch,
            "short_highlight_target_animate": short_target_anim,
            "prior_motif_counts": prior_motif_counts,
            "prior_used_subjects": prior_used_subjects[-60:],
            "layout_taxonomy": list(LAYOUT_TAXONOMY),
            "motion_verb_bank": list(_load_motion_verb_bank().keys()),
            "recent_4_shots": [
                {
                    "id": s.get("shot_id"),
                    "layout_type": s.get("layout_type", ""),
                    "anchor_noun": s.get("anchor_noun", ""),
                    "dominant_accent": s.get("dominant_accent", ""),
                    "motion_verb": s.get("motion_verb", ""),
                }
                for s in merged[-4:]
            ],
            "shots": [
                {
                    "id": s["shot_id"],
                    "chapter": s["chapter"],
                    "full_text": s["full_text"],
                    "hold_s": s["hold_s"],
                    "is_short_highlight": bool(s.get("is_short_highlight")),
                    "is_first_shot": s["shot_id"] == base_shots[0]["shot_id"],
                    "is_penultimate_shot": len(base_shots) >= 2 and s["shot_id"] == base_shots[-2]["shot_id"],
                    "is_final_shot": s["shot_id"] == base_shots[-1]["shot_id"],
                    "beat_visual_hint": s.get("beat_visual_hint", {}),
                }
                for s in batch
            ],
        }
        if hook_s01_ref is not None:
            payload["hook_s01_shot"] = {
                "id": hook_s01_ref["shot_id"],
                "motif": hook_s01_ref.get("motif", "desk_pen"),
                "subject": hook_s01_ref.get("subject", ""),
                "pose": hook_s01_ref.get("pose", ""),
                "distance": hook_s01_ref.get("distance", "close"),
            }

        accepted_batch: list[dict[str, Any]] | None = None
        current_batch: list[dict[str, Any]] | None = None
        batch_errs: list[str] = []
        last_reason = ""
        base_by_id = {s["shot_id"]: s for s in batch}
        prev_distances = [s.get("distance", "") for s in merged[-2:]]
        prev_motif_before_batch = merged[-1].get("motif", "") if merged else ""
        prompt_text = "Plan visual fields for these pre-timed shots:\n" + json.dumps(payload, indent=2)

        for attempt in range(3):
            run_ctx.check_cancelled()
            is_targeted_repair = False
            failing_ids: list[str] = []
            before_map: dict[str, dict[str, Any]] = {}
            call_prompt = prompt_text

            if attempt > 0 and current_batch is not None and batch_errs:
                failing_ids, batch_level_errs = _extract_failing_shot_ids(batch_errs, set(batch_ids))
                if failing_ids and not batch_level_errs:
                    is_targeted_repair = True
                    failing_set = set(failing_ids)
                    before_map = {sh["shot_id"]: dict(sh) for sh in current_batch if sh["shot_id"] in failing_set}
                    fix_lines = [_build_shot_fix_instruction(before_map[sid], batch_errs) for sid in failing_ids]
                    for sid in failing_ids:
                        b_sh = before_map[sid]
                        logger.info(
                            "Flow planner retry %d targeting %s (before: subject=%r, pose=%r, motion=%r | errs=%s)",
                            attempt + 1,
                            sid,
                            b_sh.get("subject", ""),
                            b_sh.get("pose", ""),
                            b_sh.get("motion") or "",
                            [e for e in batch_errs if e.startswith(f"{sid}:")],
                        )
                    valid_batch_subjects = [
                        sh["subject"]
                        for sh in current_batch
                        if sh["shot_id"] not in failing_set and sh.get("subject")
                    ]
                    repair_motif_counts = dict(prior_motif_counts)
                    for sh in current_batch:
                        if sh["shot_id"] not in failing_set:
                            rm = sh.get("motif", "custom")
                            repair_motif_counts[rm] = repair_motif_counts.get(rm, 0) + 1
                    repair_hook_motif = (
                        merged[0].get("motif", "")
                        if merged
                        else (current_batch[0].get("motif", "") if current_batch else "")
                    )
                    repair_payload = {
                        "batch_index": b_idx,
                        "total_batches": total_batches,
                        "max_custom_this_batch": max_custom_this_batch,
                        "available_named_motifs": _available_named_motifs_map(
                            repair_motif_counts,
                            hook_motif=repair_hook_motif,
                            full_script_lower=full_script.lower(),
                        ),
                        "prior_motif_counts": repair_motif_counts,
                        "prior_used_subjects": (prior_used_subjects + valid_batch_subjects)[-80:],
                        "shots": [
                            {
                                "id": before_map[sid]["shot_id"],
                                "chapter": before_map[sid]["chapter"],
                                "full_text": before_map[sid]["full_text"],
                                "hold_s": before_map[sid]["hold_s"],
                                "is_short_highlight": bool(before_map[sid].get("is_short_highlight")),
                                "is_first_shot": sid == base_shots[0]["shot_id"],
                                "is_penultimate_shot": len(base_shots) >= 2 and sid == base_shots[-2]["shot_id"],
                                "is_final_shot": sid == base_shots[-1]["shot_id"],
                                "current_draft": {
                                    "motif": before_map[sid].get("motif", "custom"),
                                    "subject": before_map[sid].get("subject", ""),
                                    "supporting_layers": before_map[sid].get("supporting_layers", ""),
                                    "pose": before_map[sid].get("pose", ""),
                                    "accent": before_map[sid].get("accent", "terracotta"),
                                    "distance": before_map[sid].get("distance", "medium"),
                                    "animate": bool(before_map[sid].get("animate")),
                                    "motion_type": before_map[sid].get("motion_type") or "translate",
                                    "motion": before_map[sid].get("motion") or "",
                                },
                                "fix_instructions": _build_shot_fix_instruction(before_map[sid], batch_errs),
                            }
                            for sid in failing_ids
                        ],
                    }
                    call_prompt = (
                        "The following visual shot(s) failed linter checks. Keep all other shots unchanged.\n"
                        + "\n".join(f"- {inst}" for inst in fix_lines)
                        + "\n\nFix EVERY issue above and return ONLY the repaired shot(s) JSON:\n"
                        + json.dumps(repair_payload, indent=2)
                    )
                else:
                    call_prompt = (
                        "Your previous visual batch failed these linter checks.\n"
                        + "\n".join(f"- {e}" for e in batch_errs)
                        + "\n\nFix EVERY issue above and return the full batch JSON:\n"
                        + json.dumps(payload, indent=2)
                    )

            try:
                res, used_model = generate_structured_with_fallback(
                    models=model_chain,
                    system_instruction=sys_inst,
                    prompt=call_prompt,
                    schema_cls=_LLMShotBatch,
                    stage="flow_pack",
                    ctx=run_ctx,
                    progress_pct=pct,
                )
            except Exception as exc:
                last_reason = f"API/schema error: {exc}"
                break

            item_map = {it.id: it for it in res.shots}
            if is_targeted_repair and current_batch is not None:
                failing_set = set(failing_ids)
                for pos, cur_sh in enumerate(current_batch):
                    sid = cur_sh["shot_id"]
                    if sid not in failing_set or sid not in item_map:
                        continue
                    repaired = _apply_llm_item_to_shot(cur_sh, item_map[sid], theme=active_theme)
                    repaired["model_used"] = used_model
                    if not cur_sh.get("animate") and repaired.get("animate"):
                        # Keep repaired STILL shots as STILL so targeted repairs never inflate the batch animation budget or break spacing.
                        _clear_shot_animation(repaired)
                    logger.info(
                        "Flow planner repaired %s (after: subject='%s' -> '%s' | pose='%s' -> '%s' | motion='%s' -> '%s')",
                        sid,
                        cur_sh.get("subject", ""),
                        repaired.get("subject", ""),
                        cur_sh.get("pose", ""),
                        repaired.get("pose", ""),
                        cur_sh.get("motion") or "",
                        repaired.get("motion") or "",
                    )
                    current_batch[pos] = repaired
            else:
                built: list[dict[str, Any]] = []
                for sh in batch:
                    if sh["shot_id"] in item_map:
                        applied_sh = _apply_llm_item_to_shot(sh, item_map[sh["shot_id"]], theme=active_theme)
                        applied_sh["model_used"] = used_model
                        built.append(applied_sh)
                    else:
                        built.append(dict(sh))
                current_batch = built

            # Ensure no two flow_hero shots across merged + current_batch repeat motion_verb / camera_move
            _vb = _load_motion_verb_bank()
            _vb_keys = list(_vb.keys())
            _used_hv: set[str] = {
                str(s.get("motion_verb") or "").strip()
                for s in merged
                if s.get("visual_track") == "flow_hero" or bool(s.get("animate"))
            }
            for _sh in current_batch:
                if _sh.get("visual_track") == "flow_hero" or bool(_sh.get("animate")):
                    _mv = str(_sh.get("motion_verb") or "").strip()
                    if _mv in _used_hv or _mv not in _vb:
                        _alt = next((k for k in _vb_keys if k not in _used_hv), None)
                        if _alt:
                            _sh["motion_verb"] = _alt
                            _sh["camera_move"] = HERO_CAMERA_MOVES.get(_alt, f"locked_overhead_{_alt}")
                            _sh["sfx_cue"] = str((_vb.get(_alt) or {}).get("sfx") or "paper_slide")
                            if _sh.get("animate_prompt") and _sh.get("animate_prompt") != "no":
                                _rebuilt = motion_prompt(
                                    _sh.get("motion") or _sh.get("subject") or "The central paper piece moves",
                                    mode="direct",
                                    shot_id=_sh.get("shot_id", "S01"),
                                    motion_type=_sh.get("motion_type") if _sh.get("motion_type") in ("translate", "rotate") else None,
                                    theme=active_theme,
                                    motion_verb=_alt,
                                )
                                if _rebuilt:
                                    _sh["animate_prompt"] = _rebuilt
                                    _sh["prompt"] = _rebuilt
                            _mv = _alt
                    if _mv:
                        _used_hv.add(_mv)

            hook_ref = merged[0] if merged else (current_batch[0] if current_batch else None)
            if current_batch and current_batch[-1]["shot_id"] == base_shots[-1]["shot_id"]:
                _force_final_sage_green(current_batch[-1], used_motions=prior_motion_set, hook_shot=hook_ref)
            hook_motif_ref = (hook_ref or {}).get("motif", "")
            _normalize_motif_tags(
                current_batch,
                prior_motif_counts,
                prev_motif=prev_motif_before_batch,
                hook_motif=hook_motif_ref,
            )
            _fix_framing_streaks(current_batch, prev_distances=prev_distances)

            batch_errs = _lint_batch_items(
                current_batch,
                full_script,
                prior_subject_set,
                prior_motion_set,
                prior_motif_counts,
                is_final_batch=(start + batch_size >= n_total),
                hook_motif=hook_motif_ref,
                max_custom_in_batch=(max_custom_this_batch if total_batches > 1 and start + batch_size < n_total else None),
                penultimate_shot_id=(base_shots[-2]["shot_id"] if (start + batch_size >= n_total and len(base_shots) >= 6) else ""),
            )
            if not batch_errs:
                accepted_batch = current_batch
                break
            last_reason = f"linter retry exhausted ({'; '.join(batch_errs[:3])})"

        if accepted_batch is None:
            if strict_llm:
                raise RuntimeError(f"Strict LLM visual planner failed on batch {b_idx} ({shot_range}): {last_reason}")
            if current_batch is not None and batch_errs:
                rem_failing_ids, _ = _extract_failing_shot_ids(batch_errs, set(batch_ids))
                if rem_failing_ids and len(rem_failing_ids) < len(current_batch):
                    rem_set = set(rem_failing_ids)
                    cand_fallback = [dict(s) for s in current_batch]
                    for pos, sh in enumerate(cand_fallback):
                        sid = sh["shot_id"]
                        if sid in rem_set and sid in base_by_id:
                            fb_sh = dict(base_by_id[sid])
                            if fb_sh.get("animate"):
                                prev_anim = (
                                    cand_fallback[pos - 1].get("animate")
                                    if pos > 0
                                    else (merged[-1].get("animate") if merged else False)
                                )
                                next_anim = (
                                    cand_fallback[pos + 1].get("animate")
                                    if pos + 1 < len(cand_fallback)
                                    else False
                                )
                                if prev_anim or next_anim:
                                    _clear_shot_animation(fb_sh)
                            cand_fallback[pos] = fb_sh
                    if cand_fallback and cand_fallback[-1]["shot_id"] == base_shots[-1]["shot_id"]:
                        fb_hook_ref = merged[0] if merged else cand_fallback[0]
                        _force_final_sage_green(cand_fallback[-1], used_motions=prior_motion_set, hook_shot=fb_hook_ref)
                    _normalize_motif_tags(
                        cand_fallback,
                        prior_motif_counts,
                        prev_motif=prev_motif_before_batch,
                        hook_motif=(merged[0] if merged else cand_fallback[0]).get("motif", ""),
                    )
                    _fix_framing_streaks(cand_fallback, prev_distances=prev_distances)
                    _prev_lt_fb = ""
                    _prev_mv_fb = ""
                    for _fb_s in cand_fallback:
                        _lt_fb = str(_fb_s.get("layout_type") or "").strip()
                        if _lt_fb and _lt_fb == _prev_lt_fb:
                            _lt_i = LAYOUT_TAXONOMY.index(_lt_fb) if _lt_fb in LAYOUT_TAXONOMY else 0
                            _lt_fb = LAYOUT_TAXONOMY[(_lt_i + 1) % len(LAYOUT_TAXONOMY)]
                            _fb_s["layout_type"] = _lt_fb
                        _prev_lt_fb = _lt_fb
                        _mv_fb = str(_fb_s.get("motion_verb") or "").strip()
                        if not _fb_s.get("animate") and _mv_fb and _mv_fb == _prev_mv_fb:
                            _mv_fb = STILL_MOTION_PRESETS[1] if _mv_fb == STILL_MOTION_PRESETS[0] else STILL_MOTION_PRESETS[0]
                            _fb_s["motion_verb"] = _mv_fb
                            _fb_s["camera_move"] = f"static_{_mv_fb}"
                        _prev_mv_fb = _mv_fb
                    fallback_errs = _lint_batch_items(
                        cand_fallback,
                        full_script,
                        prior_subject_set,
                        prior_motion_set,
                        prior_motif_counts,
                        is_final_batch=(start + batch_size >= n_total),
                        hook_motif=(merged[0] if merged else cand_fallback[0]).get("motif", ""),
                    )
                    if not fallback_errs:
                        accepted_batch = cand_fallback
                        fallback_batches.append(
                            {
                                "batch": b_idx,
                                "shot_range": ", ".join(rem_failing_ids),
                                "shot_ids": rem_failing_ids,
                                "reason": f"per-shot fallback on {len(rem_failing_ids)}/{len(current_batch)} shot(s) ({'; '.join(batch_errs[:3])})",
                            }
                        )
            if accepted_batch is None:
                fallback_batches.append(
                    {
                        "batch": b_idx,
                        "shot_range": shot_range,
                        "shot_ids": batch_ids,
                        "reason": last_reason or "LLM response unavailable",
                    }
                )
                accepted_batch = [dict(s) for s in batch]
                _vb_fb = _load_motion_verb_bank()
                _vb_fb_keys = list(_vb_fb.keys())
                _used_fb_hv = {
                    str(s.get("motion_verb") or "").strip()
                    for s in merged
                    if s.get("visual_track") == "flow_hero" or bool(s.get("animate"))
                }
                for _fb_sh in accepted_batch:
                    if _fb_sh.get("visual_track") == "flow_hero" or bool(_fb_sh.get("animate")):
                        _mv = str(_fb_sh.get("motion_verb") or "").strip()
                        if _mv in _used_fb_hv or _mv not in _vb_fb:
                            _alt = next((k for k in _vb_fb_keys if k not in _used_fb_hv), None)
                            if _alt:
                                _fb_sh["motion_verb"] = _alt
                                _fb_sh["camera_move"] = HERO_CAMERA_MOVES.get(_alt, f"locked_overhead_{_alt}")
                                _fb_sh["sfx_cue"] = str((_vb_fb.get(_alt) or {}).get("sfx") or "paper_slide")
                                if _fb_sh.get("animate_prompt") and _fb_sh.get("animate_prompt") != "no":
                                    _reb = motion_prompt(
                                        _fb_sh.get("motion") or _fb_sh.get("subject") or "The central paper piece moves",
                                        mode="direct",
                                        shot_id=_fb_sh.get("shot_id", "S01"),
                                        motion_type=_fb_sh.get("motion_type") if _fb_sh.get("motion_type") in ("translate", "rotate") else None,
                                        theme=active_theme,
                                        motion_verb=_alt,
                                    )
                                    if _reb:
                                        _fb_sh["animate_prompt"] = _reb
                                        _fb_sh["prompt"] = _reb
                                _mv = _alt
                        if _mv:
                            _used_fb_hv.add(_mv)
                _fix_framing_streaks(accepted_batch, prev_distances=prev_distances)

        for sh in accepted_batch:
            m = sh.get("motif", "")
            prior_motif_counts[m] = prior_motif_counts.get(m, 0) + 1
            sn = _norm(sh.get("subject", ""))
            if sn and sn not in prior_subject_set:
                prior_subject_set.add(sn)
                prior_used_subjects.append(sh["subject"])
            if sh.get("animate") and sh.get("motion"):
                prior_motion_set.add(_norm(sh["motion"]))
        merged.extend(accepted_batch)

    # Global reconciliation if cross-batch animation density or Short highlight density drifted
    if merged and len(merged) >= 2:
        _force_final_sage_green(merged[-1], used_motions=prior_motion_set, hook_shot=merged[0])
    _fix_framing_streaks(merged)
    _rebalance_animation_budget(merged, {s["shot_id"]: s for s in base_shots})
    target_sec = sum(float(s.get("hold_s", 6)) for s in base_shots)
    global_errs = lint_flow_plan(merged, full_script, target_sec_override=target_sec if audio_synced else None)
    if global_errs:
        # Repair global animation spacing / Short highlight density / budget using base_shots animation selection before full fallback
        if strict_llm:
            raise RuntimeError(f"Strict LLM visual planner failed global audit: {'; '.join(global_errs[:4])}")
        base_by_id = {s["shot_id"]: s for s in base_shots}
        bad_ids = {e.split(":", 1)[0].strip() for e in global_errs if ":" in e}
        # Also resolve motif cap overruns surgically (e.g. motif 'desk_pen' used 4 times) instead of dropping all batches
        for ge in global_errs:
            m_cap = re.match(r"(?:motif '([^']+)'|custom motif) used \d+ times", ge)
            if m_cap:
                over_m = m_cap.group(1) or "custom"
                hits = [
                    sh["shot_id"]
                    for sh in merged
                    if sh.get("motif") == over_m and sh.get("shot_id") != merged[0]["shot_id"] and not sh.get("callback_of")
                ]
                if hits:
                    bad_ids.add(hits[-1])
        for i, sh in enumerate(merged):
            if sh["shot_id"] in bad_ids and sh["shot_id"] in base_by_id:
                merged[i] = dict(base_by_id[sh["shot_id"]])
        if merged and len(merged) >= 2:
            _force_final_sage_green(merged[-1], used_motions=prior_motion_set, hook_shot=merged[0])
        _normalize_motif_tags(merged, {}, hook_motif=merged[0].get("motif", "") if merged else "")
        _fix_framing_streaks(merged)
        _rebalance_animation_budget(merged, base_by_id)
        still_bad = lint_flow_plan(merged, full_script, target_sec_override=target_sec if audio_synced else None)
        if still_bad:
            fallback_batches = [
                {
                    "batch": "global",
                    "shot_range": f"{base_shots[0]['shot_id']}-{base_shots[-1]['shot_id']}",
                    "shot_ids": [s["shot_id"] for s in base_shots],
                    "reason": f"global reconciliation ({'; '.join(still_bad[:3])})",
                }
            ]
            return base_shots, fallback_batches
        fallback_batches.append(
            {
                "batch": "global",
                "shot_range": ", ".join(sorted(bad_ids)) or f"{base_shots[0]['shot_id']}-{base_shots[-1]['shot_id']}",
                "shot_ids": sorted(bad_ids),
                "reason": f"partial global reconciliation ({len(bad_ids)} shot(s))",
            }
        )

    return merged, fallback_batches


def lint_flow_plan(
    shots: list[dict[str, Any]],
    full_script: str,
    min_animate: int | None = None,
    max_animate: int | None = None,
    target_sec_override: float | None = None,
    is_batch: bool = False,
    check_final_accent: bool = True,
    check_framing_streaks: bool = True,
    penultimate_shot_id: str = "",
) -> list[str]:
    """Return a list of problems. Empty list means every prompt, sync, motif, dedup, polarity, Short highlight, and motion rule passes."""
    errs: list[str] = []
    fixed = _style_fixed()
    norm_script = _norm(full_script)
    total_words = len(full_script.split())
    full_mode = (is_batch or len(shots) >= 10) and total_words >= 150

    seen_ids: set[str] = set()
    motif_counts: dict[str, int] = {}
    animate_count = 0
    seen_motions: set[str] = set()
    seen_subjects: set[str] = set()
    seen_subject_raw: list[str] = []
    seen_stills: set[str] = set()
    anim_indices: list[int] = []
    short_indices: list[int] = []
    recent_distances: list[str] = []
    prev_motif = ""
    prev_dist = ""
    prev_subj = ""
    prev_layout = ""
    prev_motion_verb = ""
    seen_hero_verbs: set[str] = set()
    seen_hero_camera_moves: set[str] = set()
    recent_anchors: list[str] = []

    total_hold_s = 0
    for idx, s in enumerate(shots):
        sid = s.get("shot_id") or s.get("id") or s.get("beat_id", "S??")
        if sid in seen_ids:
            errs.append(f"{sid}: duplicate id")
        seen_ids.add(sid)

        if s.get("is_short_highlight"):
            short_indices.append(idx)

        motif = s.get("motif", "")
        if motif not in MOTIFS:
            errs.append(f"{sid}: unknown motif '{motif}'")
        motif_counts[motif] = motif_counts.get(motif, 0) + 1

        if motif == "wave_saucer" and not ("flood" in norm_script or "saucer" in norm_script):
            errs.append(f"{sid}: wave_saucer used when script never mentions flood or saucer")
        if motif == "phone_bubbles" and norm_script and not any(
            k in norm_script for k in ("phone", "smartphone", "online", "social media", "digital", "viral", "screen")
        ):
            errs.append(f"{sid}: phone_bubbles used when script never mentions phone, screen, or online media")

        is_anim = bool(s.get("animate")) or s.get("asset_type") == "video"
        hold_s = int(s.get("hold_s") or s.get("hold_sec") or 6)
        total_hold_s += hold_s
        is_sub_or_data = bool(s.get("sub_beat_of")) or s.get("visual_track") == "data_card"
        if full_mode and not is_sub_or_data:
            if not (7 <= hold_s <= 14):
                errs.append(f"{sid}: hold_s {hold_s} outside 7 to 14s range")
        elif not (2 <= hold_s <= 14):
            errs.append(f"{sid}: hold_s {hold_s} outside 2 to 14")

        # Sprint 2 gates: max static hold <= 6.0s, banned abstract fillers, and draft-label guard
        if float(s.get("hold_s") or s.get("hold_sec") or 0) > MAX_STATIC_HOLD_SEC and s.get("motion_mode") == "static":
            errs.append(f"{sid}: static hold {hold_s}s exceeds {MAX_STATIC_HOLD_SEC}s without motion shift or sub-beat")
        banned_tropes = _load_banned_generic_tropes()
        beat_ref_line = str(s.get("full_text") or s.get("script_line") or "")
        ref_low = (beat_ref_line or full_script).lower()
        reported_tropes: set[str] = set()
        for field_name in ("subject", "supporting_layers", "still_prompt", "prompt"):
            fval = str(s.get(field_name) or "")
            if not fval:
                continue
            fval_low = fval.lower()
            if re.search(r"\bthe\s+(?:a|an|the)\b", fval_low):
                errs.append(f"{sid}: broken duplicate article grammar in {field_name}")
            if "layered with layered" in fval_low:
                errs.append(f"{sid}: duplicate 'layered with layered' wording in {field_name}")
            if BANNED_ABSTRACT_FILLERS_RE.search(fval):
                errs.append(f"{sid}: banned abstract filler metaphor in {field_name}")
                break
            if re.search(r"\b(?:masking-tape\s+corners|taped\s+card)\b", fval_low):
                errs.append(f"{sid}: outer-border masking-tape corners/taped card banned in {field_name}")
                break
            if "center-weighted layout" in fval_low:
                errs.append(f"{sid}: hardcoded 'center-weighted layout' banned in {field_name}")
                break
            if re.search(r"\bstaircases?\b", fval_low) and "staircase" not in ref_low:
                if "staircase" not in reported_tropes:
                    errs.append(f"{sid}: banned generic trope 'staircase' not mentioned in beat narration")
                    reported_tropes.add("staircase")
            if re.search(r"\bpedestals?\b", fval_low) and not _trope_permitted_for_line(
                "figure on a pedestal", beat_ref_line or full_script
            ):
                if "pedestal" not in reported_tropes:
                    errs.append(f"{sid}: banned generic trope 'pedestal' not mentioned in beat narration")
                    reported_tropes.add("pedestal")
            if re.search(r"\bsunglasses\b", fval_low) and "sunglasses" not in ref_low:
                if "sunglasses" not in reported_tropes:
                    errs.append(f"{sid}: banned generic trope 'sunglasses' not mentioned in beat narration")
                    reported_tropes.add("sunglasses")
            for trope in banned_tropes:
                if trope in reported_tropes:
                    continue
                if re.search(rf"\b{re.escape(trope)}\b", fval_low) and not _trope_permitted_for_line(
                    trope, beat_ref_line or full_script
                ):
                    errs.append(f"{sid}: banned generic trope '{trope}' not mentioned in beat narration")
                    reported_tropes.add(trope)
        anim_check = str(s.get("animate_prompt") or s.get("motion") or "")
        if anim_check and anim_check.lower() != "no" and _Z_AXIS_FORWARD_RE.search(anim_check):
            errs.append(f"{sid}: Z-axis forward motion banned (use 2D lateral/rotational slide)")

        layout_t = str(s.get("layout_type") or "").strip()
        if layout_t:
            if prev_layout and layout_t == prev_layout:
                errs.append(f"{sid}: adjacent duplicate layout_type '{layout_t}'")
            prev_layout = layout_t
        else:
            prev_layout = ""

        m_verb = str(s.get("motion_verb") or "").strip()
        cam_move = str(s.get("camera_move") or "").strip()
        is_hero = s.get("visual_track") == "flow_hero" or is_anim
        if m_verb:
            if prev_motion_verb and m_verb == prev_motion_verb:
                errs.append(f"{sid}: adjacent duplicate motion_verb '{m_verb}'")
            if is_hero and m_verb in seen_hero_verbs:
                errs.append(f"{sid}: flow_hero reuses motion_verb '{m_verb}'")
            if is_hero:
                seen_hero_verbs.add(m_verb)
            prev_motion_verb = m_verb
        else:
            prev_motion_verb = ""
        if is_hero and cam_move:
            if cam_move in seen_hero_camera_moves:
                errs.append(f"{sid}: flow_hero repeats camera_move '{cam_move}'")
            seen_hero_camera_moves.add(cam_move)

        anchor_n = str(s.get("anchor_noun") or "").strip().lower()
        is_ending_cb = bool(s.get("callback_of")) or "ending" in str(s.get("chapter") or "").lower()
        if anchor_n:
            if not is_ending_cb and anchor_n in recent_anchors[-3:]:
                errs.append(f"{sid}: reuses primary anchor_noun '{anchor_n}' within 3-shot window")
            recent_anchors.append(anchor_n)
        else:
            recent_anchors.append("")
        for lbl_key in ("chapter_display_title", "on_screen_text"):
            lbl_val = str(s.get(lbl_key) or "").strip()
            if lbl_val:
                ok_lbl, lbl_err = validate_chapter_display_title(lbl_val)
                if not ok_lbl:
                    errs.append(f"{sid}: draft label rejected in {lbl_key} ({lbl_err})")

        sline = s.get("script_line", "")
        if full_script.strip() and sline.strip():
            head = _norm(sline).removesuffix("...").strip()[:40]
            if head and head not in norm_script:
                errs.append(f"{sid}: script_line '{head}' not found in script")

        still = s.get("still_prompt") or s.get("prompt") or ""
        shot_theme = s.get("theme")
        shot_fixed = _style_fixed(shot_theme)
        valid_bgs = _valid_background_tails(shot_theme)
        if not re.match(r"^Overhead\s+(?:wide|medium|close)\s+shot\s+of\s+", still):
            errs.append(f"{sid}: STILL must use Subject-First prefix ('Overhead wide/medium/close shot of ...'), not style-first")
        expected_suffix = f"{shot_fixed['background_tail']} {shot_fixed['style_suffix']}"
        matched_bg: str | None = None
        if still.endswith(shot_fixed["style_suffix"]):
            before_style = still[: -len(shot_fixed["style_suffix"])].rstrip()
            matched_bg = next(
                (bg for bg in sorted(valid_bgs, key=len, reverse=True) if before_style.endswith(bg)),
                None,
            )
            if matched_bg is None:
                errs.append(f"{sid}: STILL missing exact '{expected_suffix}' suffix")
        else:
            errs.append(f"{sid}: STILL missing exact '{expected_suffix}' suffix")
        if "cream, terracotta, charcoal, sage green and mustard" in still.lower():
            errs.append(f"{sid}: STILL lists all 5 palette colors instead of 1-2 symbolic accents")

        subj = s.get("subject", "")
        layers = s.get("supporting_layers", "")
        pose = s.get("pose", "")
        mot = s.get("motion") or ""
        dist = _norm(s.get("distance", ""))

        if motif != "custom" and motif in MOTIF_SUBJECT_KEYWORDS and not _subject_matches_motif(subj, motif):
            errs.append(
                f"{sid}: fake motif tag '{motif}' does not match subject '{subj}' "
                f"(subject must contain {', '.join(MOTIF_SUBJECT_KEYWORDS[motif][:3])} or use motif='custom')"
            )
        if len(subj.split()) > 28:
            errs.append(f"{sid}: subject over 28 words")
        if len(layers.split()) > 22:
            errs.append(f"{sid}: supporting_layers over 22 words")
        if len(pose.split()) > 20:
            errs.append(f"{sid}: pose over 20 words")

        var_still = still
        if var_still.endswith(shot_fixed["style_suffix"]):
            var_still = var_still[: -len(shot_fixed["style_suffix"])].rstrip()
        if matched_bg and var_still.endswith(matched_bg):
            var_still = var_still[: -len(matched_bg)].rstrip()
        elif shot_fixed["background_tail"] in var_still:
            var_still = var_still.replace(shot_fixed["background_tail"], "")
        var_still = re.sub(r"^Overhead\s+(?:wide|medium|close)\s+shot\s+of\s+", "", var_still, flags=re.IGNORECASE).strip()
        used_accents = [c for c in ACCENTS if re.search(rf"\b{re.escape(c).replace(r'\ ', r'[- ]')}\b", var_still.lower())]
        if len(used_accents) > 2:
            errs.append(f"{sid}: STILL uses {len(used_accents)} symbolic accent colors ({', '.join(used_accents)}); max 2 allowed")
        for field_name, val in (("still", var_still), ("subject_pose", f"{subj} {layers} {pose}"), ("supporting_layers", layers), ("motion", mot)):
            if not val.strip():
                continue
            m_ban = BANNED_RE.search(val)
            if m_ban:
                errs.append(f"{sid}: {field_name} contains banned word '{m_ban.group(0)}'; rewrite cleanly without banned words")
            m_fil = FILLER_RE.search(val)
            if m_fil:
                errs.append(f"{sid}: {field_name} contains filler or non-matte word '{m_fil.group(0)}'")
            m_gen = GENERIC_FILLER_OBJECT_RE.search(val)
            if m_gen:
                errs.append(f"{sid}: {field_name} contains generic filler object '{m_gen.group(0)}'")
            m_ana = ANATOMY_RE.search(val)
            if m_ana:
                errs.append(f"{sid}: {field_name} contains anatomy word '{m_ana.group(0)}'; describe silhouette/object without anatomy")
            m_txt = ZERO_TEXT_RE.search(val)
            if m_txt:
                errs.append(
                    f"{sid}: {field_name} contains forbidden text/date/symbol '{m_txt.group(0)}'; "
                    "replace with zero-text substitute (blank speech bars, plain tilted paper strip, abstract horizontal squiggle lines, or single unmarked paper square)"
                )
            m_col = OFF_PALETTE_RE.search(val)
            if m_col:
                errs.append(
                    f"{sid}: {field_name} contains off-palette color '{m_col.group(0)}'; use only terracotta, charcoal, mustard, sage green, cream, or warm-gray"
                )
            if HEX_RE.search(val):
                errs.append(f"{sid}: {field_name} contains hex code")

        for field_name, val in (("subject", subj), ("supporting_layers", layers), ("pose", pose)):
            if not val.strip():
                continue
            m_cam = CAMERA_RE.search(val)
            if m_cam:
                errs.append(f"{sid}: {field_name} contains camera word '{m_cam.group(0)}'")
            m_mov = STILL_MOTION_VERB_RE.search(val)
            if m_mov:
                errs.append(
                    f"{sid}: STILL {field_name} contains kinetic motion verb '{m_mov.group(0)}'; "
                    "STILL must describe a frozen composition, move movement verbs to ANIMATE"
                )
            seen_abs: set[str] = set()
            for m_abs in ABSTRACT_RIDDLE_RE.finditer(val):
                abs_phrase = m_abs.group(0)
                if abs_phrase.lower() in seen_abs:
                    continue
                seen_abs.add(abs_phrase.lower())
                errs.append(
                    f"{sid}: {field_name} uses abstract geometric riddle '{abs_phrase}'; "
                    "replace with literal human silhouettes or concrete props from the narration"
                )
            m_pos = POSITIONAL_RE.search(val)
            if m_pos:
                errs.append(
                    f"{sid}: {field_name} uses positional word '{m_pos.group(0)}'; center the subject without positional words"
                )
            m_prop = BANNED_PROPS_RE.search(val)
            if m_prop:
                errs.append(
                    f"{sid}: {field_name} uses banned prop/material '{m_prop.group(0)}'; use allowed literal paper props instead"
                )

        if len(pose.split()) >= 4 and subj.strip():
            if _norm(pose) == _norm(subj) or _norm(pose) in _norm(subj) or _sentence_overlap_ratio(subj, pose) >= 0.70:
                errs.append(
                    f"{sid}: pose repeats subject ('{pose}'); describe ONLY spatial arrangement/orientation "
                    "(e.g. 'angled diagonally at center', 'spaced neatly side by side')"
                )
        if subj.strip() and pose.strip():
            subj_posture_m = re.search(
                r"\b(resting\s+flat|poised\s+cleanly|standing\s+upright|angled\s+diagonally)\b",
                subj,
                re.IGNORECASE,
            )
            pose_starts_posture = bool(
                re.match(r"^(?:resting|poised|standing|angled|placed|positioned|centered)\b", pose.strip(), re.IGNORECASE)
            )
            shared_two_word = any(
                ph in subj.lower() and ph in pose.lower()
                for ph in ("resting flat", "poised cleanly", "standing upright", "angled diagonally")
            )
            if shared_two_word or (subj_posture_m and pose_starts_posture):
                errs.append(
                    f"{sid}: pose duplicates posture already stated in subject ('{pose}'); "
                    "describe ONLY spatial orientation in pose and remove posture words from subject"
                )
        if motif == "custom" and re.search(r"\b(?:fountain\s+pen|pen\s+nib|quill)\b", subj, re.IGNORECASE):
            errs.append(
                f"{sid}: custom shot smuggles 'desk_pen' object ('{subj}') to bypass motif cap — depict a distinct non-pen scene from this spoken line"
            )
        subj_norm = _norm(subj)
        still_norm = _norm(var_still)
        is_valid_callback = (
            idx == len(shots) - 1
            and len(shots) >= 2
            and s.get("callback_of") == (shots[0].get("shot_id") or shots[0].get("id"))
        )
        if full_mode and not is_valid_callback and not s.get("sub_beat_of"):
            if subj_norm and subj_norm in seen_subjects:
                errs.append(f"{sid}: duplicate STILL subject composition '{subj}'")
            elif len(subj.split()) >= 5:
                for ps in seen_subject_raw:
                    if len(ps.split()) >= 5 and _sentence_overlap_ratio(ps, subj) >= 0.72:
                        errs.append(
                            f"{sid}: duplicate STILL subject composition (too similar to '{ps}') — depict a distinct object or layout"
                        )
                        break
            if still_norm and still_norm in seen_stills:
                errs.append(f"{sid}: duplicate STILL prompt wording")
        if subj.strip():
            seen_subject_raw.append(subj.strip())
        if subj_norm:
            seen_subjects.add(subj_norm)
        if still_norm:
            seen_stills.add(still_norm)

        if full_mode and motif != "custom" and motif == prev_motif:
            if not (dist and prev_dist and dist != prev_dist and subj_norm != prev_subj):
                errs.append(f"{sid}: consecutive identical motif '{motif}' without framing/state progression")
        if dist:
            recent_distances.append(dist)
            if check_framing_streaks and full_mode and len(recent_distances) >= 3 and recent_distances[-3] == recent_distances[-2] == recent_distances[-1]:
                errs.append(f"{sid}: three consecutive shots share '{dist}' framing")
        prev_motif = motif
        prev_dist = dist
        prev_subj = subj_norm

        line_low = _norm(s.get("full_text") or sline)
        scene_low = _norm(f"{subj} {layers} {pose} {mot}")
        if line_low:
            if (
                motif in ("scale", "pedestal", "step_down", "island", "sprout")
                and re.search(r"\b(?:family\s+home|living\s+as\s+a\s+free|kitchen|neighborhood|household)\b", line_low)
                and not re.search(r"\b(?:home|house|doorway|porch|desk|table|kitchen|room|mug|lamp)\b", scene_low)
            ):
                errs.append(
                    f"{sid}: mismatched abstract motif '{motif}' on home/everyday narration — use motif='custom' with concrete home/desk/doorway props"
                )
            if (
                motif in ("scale", "pedestal", "step_down", "island", "sprout")
                and re.search(r"\b(?:doctor|doctors|judge|judges|teacher|teachers|advanced\s+degrees|university|medical\s+clinic)\b", line_low)
                and not re.search(r"\b(?:stethoscope|diploma|cap|chalkboard|courtroom|bench|clinic|folio|podium|degree)\b", scene_low)
            ):
                errs.append(
                    f"{sid}: mismatched abstract motif '{motif}' on profession/academic narration — use motif='custom' with concrete clinic/courtroom/classroom props"
                )
            if (
                motif in ("scale", "pedestal", "step_down", "island", "sprout")
                and re.search(r"\b(?:rocket|shuttle|o-ring|booster|liftoff)\b", line_low)
                and not re.search(r"\b(?:rocket|shuttle|tower|ring|gauge|booster|launch)\b", scene_low)
            ):
                errs.append(
                    f"{sid}: mismatched abstract motif '{motif}' on rocket/shuttle narration — depict concrete rocket/tower/O-ring cutouts"
                )
            if (
                motif == "shield"
                and any(k in line_low for k in ("surrender", "stripped", "bypass", "hand over", "outsource", "sleepwalk"))
                and not any(k in line_low for k in ("defend", "protect", "resist"))
            ):
                errs.append(f"{sid}: polarity contradiction ('shield' used on surrender/vulnerability narration)")
            if (
                motif == "bridge"
                and any(k in line_low for k in ("flawed", "wrong consensus", "overruled", "catastrophe"))
                and not any(k in line_low for k in ("ally", "partner", "connect", "restore", "bridge"))
            ):
                errs.append(f"{sid}: polarity contradiction ('bridge' used on conflict/false-consensus narration)")
            if (
                motif == "bars"
                and any(k in line_low for k in ("shuttle", "rocket", "o-ring", "liftoff", "florida sky", "challenger"))
                and not any(k in line_low for k in ("prison", "arrest", "cell", "locked", "trapped"))
            ):
                errs.append(f"{sid}: context mismatch ('bars' prison motif used on rocket/shuttle narration)")
            if (
                motif == "sprout"
                and any(
                    k in line_low
                    for k in (
                        "arrest", "prison", "gallows", "executed", "concentration camp",
                        "broke apart", "killing", "tape recorder", "recordings", "catastrophe", "paid with his life",
                    )
                )
            ):
                errs.append(f"{sid}: polarity contradiction ('sprout' used on death/prison/catastrophe/archive narration)")
            if (
                any(k in scene_low for k in ("rocket", "shuttle"))
                and any(k in scene_low for k in ("rising", "upward", "ascending", "breaking", "shards"))
                and not any(k in line_low for k in ("liftoff", "broke apart", "midair", "seventy-three", "73", "exploded", "catastrophe", "disaster"))
            ):
                errs.append(f"{sid}: chronology contradiction (rocket ascending/breaking before liftoff narration)")

        anim_full = s.get("animate_prompt", "no")
        if _RAW_SNAKE_KEY_RE.search(str(s.get("still_prompt") or s.get("prompt") or "")):
            errs.append(f"{sid}: raw snake_case key leaked into still_prompt")
        if is_anim:
            if _RAW_SNAKE_KEY_RE.search(anim_full):
                errs.append(f"{sid}: raw snake_case key leaked into animate_prompt")
            animate_count += 1
            anim_indices.append(idx)
            tail_t = shot_fixed["motion_tail_translate"]
            tail_r = shot_fixed["motion_tail_rotate"]
            valid_tail = tail_t if anim_full.endswith(tail_t) else (tail_r if anim_full.endswith(tail_r) else None)
            if not anim_full.startswith(shot_fixed["motion_prefix"]) or valid_tail is None:
                errs.append(f"{sid}: animate prompt missing exact MOTION_PREFIX and translate/rotate MOTION_TAIL")
            mot_clean = mot or anim_full.removeprefix(shot_fixed["motion_prefix"]).removesuffix(valid_tail or tail_t).strip(" ,.")
            if not mot_clean:
                errs.append(f"{sid}: animate=true but motion empty")
            else:
                if len(mot_clean.split()) > 15:
                    errs.append(f"{sid}: motion exceeds 15 words")
                if CAMERA_RE.search(mot_clean):
                    errs.append(f"{sid}: ANIMATE contains banned camera word")
                if ANIMATE_BANNED_RE.search(mot_clean):
                    errs.append(f"{sid}: ANIMATE contains banned word (glides/shadow/stop-motion)")
                if anim_full.lower().count("cream paper") > 1:
                    errs.append(f"{sid}: ANIMATE repeats 'cream paper' multiple times; remove surface phrase from motion")
                if not PLAIN_MOTION_VERBS_RE.search(mot_clean):
                    errs.append(f"{sid}: motion must use one plain verb (slides/rotates/tilts/steps/lifts/lowers/turns/opens/settles/drifts/flutters/fans)")
                if MOTION_BAD_VERBS_RE.search(mot_clean):
                    errs.append(f"{sid}: motion shifts shadow/light or shrinks/grows")
                if re.search(r"\bhead\b", mot_clean, re.IGNORECASE):
                    errs.append(f"{sid}: head motion on faceless figure")
                norm_still_sp = _norm(f"{subj} {layers} {pose}" if (subj or layers or pose) else var_still)
                verb_match = PLAIN_MOTION_VERBS_RE.search(mot_clean)
                subject_clause = mot_clean[: verb_match.start()].strip() if verb_match else mot_clean
                if verb_match and not subject_clause:
                    errs.append(f"{sid}: motion '{mot_clean}' must name the moving object from the STILL before the verb")
                if _STEP_VERB_RE.search(mot_clean) and (
                    not _STEPPING_AGENT_RE.search(subject_clause) or _INANIMATE_STEP_NOUN_RE.search(subject_clause)
                ):
                    errs.append(
                        f"{sid}: inanimate object cannot use 'steps' in motion ('{mot_clean}'); use 'lifts', 'slides', 'lowers', or 'tilts'"
                    )
                subj_nouns = MOVING_NOUNS_RE.findall(_norm(subject_clause))
                nouns = subj_nouns if subj_nouns else MOVING_NOUNS_RE.findall(_norm(mot_clean))
                if nouns and not any(n.rstrip("s") in norm_still_sp for n in nouns):
                    errs.append(f"{sid}: motion moves an element ({', '.join(nouns)}) not present in the STILL")
                mot_key = _norm(mot_clean)
                if mot_key in seen_motions:
                    errs.append(f"{sid}: duplicate animation motion '{mot_clean}'")
                seen_motions.add(mot_key)
        elif anim_full != "no":
            errs.append(f"{sid}: animate=false but animate_prompt is set")

    if full_mode:
        if not is_batch:
            eff_min = min_animate if min_animate is not None else min(4, len(shots))
            eff_max = max_animate if max_animate is not None else min(6, len(shots))
            if not (eff_min <= animate_count <= eff_max):
                errs.append(f"animated shots = {animate_count}, expected {eff_min} to {eff_max} (4-6 key shots)")
        if min_animate is None and len(shots) >= 10 and any((b - a) == 1 for a, b in zip(anim_indices, anim_indices[1:])):
            errs.append("adjacent animated shots detected (ANIMATE shots must not be consecutive)")
        if not is_batch and min_animate is None and len(shots) >= 12 and anim_indices:
            third = len(shots) // 3
            has_early = any(i < third for i in anim_indices)
            has_mid = any(third <= i < 2 * third for i in anim_indices)
            has_late = any(i >= 2 * third for i in anim_indices)
            if not (has_early and has_mid and has_late):
                errs.append("animated shots must be distributed across early, middle, and late acts")
        if not is_batch:
            target_sec = target_sec_override if (target_sec_override and target_sec_override > 0) else (total_words / 2.5)
            if target_sec > 0 and abs(total_hold_s - target_sec) / target_sec > 0.08:
                errs.append(f"total hold {total_hold_s}s deviates >8% from target {target_sec:.1f}s")
        if not is_batch:
            max_custom = max_custom_shots()
            if (motif_counts.get("crowd_one") or 0) > 3:
                errs.append(f"crowd_one used {motif_counts['crowd_one']} times (max 3)")
            if (motif_counts.get("custom") or 0) > max_custom:
                errs.append(f"custom motif used {motif_counts['custom']} times (max {max_custom})")
            for m, cnt in motif_counts.items():
                if m != "custom" and cnt > 3:
                    errs.append(f"motif '{m}' used {cnt} times (max 3)")
        if shots and (shots[0].get("shot_id") or shots[0].get("id")) == "S01":
            s01 = shots[0]
            s01_line = _norm(s01.get("full_text") or s01.get("script_line") or "")
            hook_open = _norm(" ".join(full_script.split()[:90]))
            if any(k in s01_line or k in hook_open for k in ("letter", "essay", "wrote", "pen", "desk", "christmas", "bonhoeffer")):
                s01_subj_low = (s01.get("subject") or "").lower()
                if s01.get("motif") != "desk_pen" and not any(
                    k in s01_subj_low for k in ("pen", "nib", "quill", "letter", "desk", "sheet", "folio", "envelope", "inkwell")
                ):
                    errs.append(
                        f"{s01.get('shot_id', 'S01')}: S01 must depict the Hook's central object "
                        f"(desk_pen / pen / letter), not '{s01.get('motif')}' / '{s01.get('subject')}'"
                    )
        if check_final_accent and shots:
            end_sh = shots[-1]
            if (end_sh.get("accent") or end_sh.get("accent_color") or "").lower() != "sage green" or (
                "sage green" not in _norm(end_sh.get("still_prompt") or "")
            ):
                errs.append("ending shot must use 'sage green' accent")
            if len(shots) >= 2:
                expected_cb = "S01" if is_batch else (shots[0].get("shot_id") or shots[0].get("id") or "S01")
                if end_sh.get("callback_of") != expected_cb:
                    errs.append(
                        f"{end_sh.get('shot_id', 'S??')}: final shot must set callback_of='{expected_cb}' returning to S01's hook object"
                    )
                if not is_batch:
                    s01_motif = shots[0].get("motif", "")
                    if s01_motif and s01_motif != "custom" and end_sh.get("motif") != s01_motif:
                        errs.append(
                            f"{end_sh.get('shot_id', 'S??')}: final callback shot motif '{end_sh.get('motif')}' must match S01 motif '{s01_motif}'"
                        )
            if not is_batch and min_animate is None and len(shots) >= 6:
                pen_sh = shots[-2]
                if not (bool(pen_sh.get("animate")) or pen_sh.get("asset_type") == "video"):
                    errs.append(
                        f"{pen_sh.get('shot_id', 'S??')}: penultimate shot must animate the hopeful resolution before final S01 callback"
                    )
        pen_sh_target: dict[str, Any] | None = None
        if check_final_accent and len(shots) >= 6:
            pen_sh_target = shots[-2]
        elif check_final_accent and is_batch and len(shots) >= 2:
            pen_sh_target = shots[-2]
        elif penultimate_shot_id:
            pen_sh_target = next(
                (sh for sh in shots if (sh.get("shot_id") or sh.get("id")) == penultimate_shot_id),
                None,
            )
        if pen_sh_target is not None:
            p_sid = pen_sh_target.get("shot_id") or pen_sh_target.get("id") or "S??"
            p_acc = (pen_sh_target.get("accent") or pen_sh_target.get("accent_color") or "").lower()
            p_still = _norm(pen_sh_target.get("still_prompt") or pen_sh_target.get("prompt") or "")
            if p_acc != "sage green" or "sage green" not in p_still:
                errs.append(
                    f"{p_sid}: penultimate shot must visibly include 'sage green' accent in STILL for hopeful resolution"
                )
            if pen_sh_target.get("motif") in ("island", "bars", "shadow_figure", "mask", "stamp"):
                errs.append(
                    f"{p_sid}: penultimate shot must depict hopeful resolution "
                    "(e.g. crowd_one, bridge, step_down, doors, sprout, pillars, or ally custom), "
                    f"not '{pen_sh_target.get('motif')}'"
                )

    if any(s.get("visual_track") == "flow_hero" for s in shots):
        hero_cnt = sum(1 for s in shots if s.get("visual_track") == "flow_hero")
        if hero_cnt > MAX_FLOW_HERO:
            errs.append(f"flow_hero track count {hero_cnt} exceeds max {MAX_FLOW_HERO}")

    return errs


def audit_flow_shot_plan(
    shots: list[dict[str, Any]],
    full_script: str = "",
    target_sec_override: float | None = None,
) -> dict[str, Any]:
    """Structured wrapper around lint_flow_plan returning counts, Short metrics, dedup metrics, and error list."""
    issues = lint_flow_plan(shots, full_script, target_sec_override=target_sec_override)
    motif_counts: dict[str, int] = {}
    animate_count = 0
    short_shot_count = 0
    short_animate_count = 0
    seen_subjects: set[str] = set()
    dup_subjects = 0
    for sh in shots:
        m = sh.get("motif", "")
        if m:
            motif_counts[m] = motif_counts.get(m, 0) + 1
        is_anim = bool(sh.get("animate") or sh.get("asset_type") == "video")
        if is_anim:
            animate_count += 1
        if sh.get("is_short_highlight"):
            short_shot_count += 1
            if is_anim:
                short_animate_count += 1
        sn = _norm(sh.get("subject", ""))
        if sn:
            if sn in seen_subjects:
                dup_subjects += 1
            seen_subjects.add(sn)
    max_motif = max(
        (cnt for m, cnt in motif_counts.items() if m != "custom"),
        default=0,
    )
    total = len(shots)
    anim_pct = round((100.0 * animate_count / total), 1) if total else 0.0
    short_anim_pct = round((100.0 * short_animate_count / short_shot_count), 1) if short_shot_count else 0.0
    return {
        "passed": len(issues) == 0,
        "total_shots": total,
        "total_hold_sec": sum(int(s.get("hold_s") or s.get("hold_sec") or 0) for s in shots),
        "animate_count": animate_count,
        "still_count": total - animate_count,
        "animate_pct": anim_pct,
        "short_shot_count": short_shot_count,
        "short_animate_count": short_animate_count,
        "short_animate_pct": short_anim_pct,
        "unique_still_subjects": len(seen_subjects),
        "duplicate_subjects_count": dup_subjects,
        "max_motif_count": max_motif,
        "motif_counts": motif_counts,
        "issues": issues,
    }


def _script_sha256(script: ExpandedScript) -> str:
    joined = "\n".join(b.narration.strip() for b in script.beats)
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()


def _load_script_and_timings(slug: str) -> tuple[ExpandedScript, dict[str, float], bool]:
    pdir = project_dir(slug)
    verified = pdir / "03_factcheck" / "verified_script.json"
    raw = pdir / "02_script" / "script.json"
    script_path = verified if verified.exists() else raw
    if not script_path.exists():
        raise FileNotFoundError(f"Missing script for '{slug}'.")
    script = ExpandedScript.model_validate_json(script_path.read_text(encoding="utf-8"))

    durations: dict[str, float] = {b.beat_id: float(b.duration_est_sec) for b in script.beats}
    timings_path = pdir / "04_audio" / "beat_timings.json"
    audio_synced = False
    if timings_path.exists():
        timings = json.loads(timings_path.read_text(encoding="utf-8"))
        for b in timings.get("beats", []):
            durations[b["beat_id"]] = float(b["duration_sec"])
        audio_synced = bool(timings.get("beats"))
    return script, durations, audio_synced


def _load_asset_index() -> list[dict[str, Any]]:
    if not ASSET_INDEX_PATH.exists():
        return []
    return json.loads(ASSET_INDEX_PATH.read_text(encoding="utf-8"))


def _cosine(a: list[float], b: list[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na > 0 and nb > 0 else 0.0


def register_asset(
    file_path: Path,
    tags: list[str],
    description: str,
    use_embeddings: bool = True,
    remove_bg: bool = False,
) -> dict[str, Any]:
    """Copy a Google Flow still/clip into brand/asset_library/ and index it for reuse."""
    if not file_path.exists():
        raise FileNotFoundError(f"Asset file not found: {file_path}")
    ASSET_LIB_DIR.mkdir(parents=True, exist_ok=True)
    dest = ASSET_LIB_DIR / file_path.name
    if dest.resolve() != file_path.resolve():
        shutil.copy2(file_path, dest)

    cutout_path_str = ""
    asset_type = "video" if dest.suffix.lower() in {".mp4", ".mov", ".webm"} else "still"
    if remove_bg and asset_type == "still":
        cutout_dest = ASSET_LIB_DIR / f"{dest.stem}_cutout.png"
        produced = remove_background_if_available(dest, cutout_dest)
        if produced is not None:
            cutout_path_str = str(produced)

    emb: list[float] | None = None
    if use_embeddings:
        try:
            emb = embed_text(f"{description} | tags: {', '.join(tags)}")
        except Exception:
            emb = None

    items = _load_asset_index()
    entry = {
        "filename": dest.name,
        "path": str(dest),
        "cutout_path": cutout_path_str,
        "asset_type": asset_type,
        "tags": [t.strip().lower() for t in tags if t.strip()],
        "description": description.strip(),
        "embedding": emb,
    }
    items = [it for it in items if it["filename"] != dest.name]
    items.append(entry)
    ASSET_INDEX_PATH.write_text(json.dumps(items, indent=2), encoding="utf-8")
    return entry


def find_reusable_asset(subject: str, props: list[str], asset_type: str) -> dict[str, Any] | None:
    """Return a matching reusable asset from brand/asset_library if one clears threshold."""
    items = [it for it in _load_asset_index() if it.get("asset_type") == asset_type]
    if not items:
        return None
    query_tokens = {w.lower() for w in (subject + " " + " ".join(props)).split() if len(w) > 3}
    best: tuple[float, dict[str, Any]] | None = None
    for it in items:
        item_tags = set(it.get("tags", []))
        overlap = len(query_tokens & item_tags)
        if overlap >= 2:
            score = float(overlap)
            if best is None or score > best[0]:
                best = (score, it)
    return best[1] if best else None


def compile_beat_prompt(
    beat: dict[str, Any],
    style: dict[str, Any],
    attach_reference_image: bool = False,
) -> dict[str, Any]:
    """Deterministically compile a single beat prompt with symbolic accent & separated STILL/ANIMATE."""
    ingredients = style["ingredients"]
    attached_ingredients = [
        ingredients["surface_cream"],
        ingredients["style_anchor"],
    ]
    if attach_reference_image and beat.get("narrator_present"):
        attached_ingredients.append(ingredients["narrator_cutout"])

    preset = MOTIF_PRESETS["custom"]
    raw_subj = _clean_frag(beat.get("subject", "")) or preset["variants"][0][0]
    framing = str(beat.get("framing", "medium")).strip().lower()
    frozen_pose = {
        "overhead_wide": "spaced cleanly on open cream paper",
        "wide": "spaced cleanly on open cream paper",
        "closeup_cutout": "centered tightly on clean cream cardstock",
        "close": "centered tightly on clean cream cardstock",
    }.get(framing, "arranged cleanly at center")
    accent = _infer_symbolic_accent(
        f"{raw_subj} {beat.get('narration', '')}",
        chapter=str(beat.get("chapter", "")),
        mood=str(beat.get("mood", "")),
        is_final=str(beat.get("chapter", "")).strip().lower().startswith("ending"),
    )
    still = still_prompt(raw_subj, frozen_pose, accent, framing, mode="direct", shot_id=beat["beat_id"])
    anim = "no"
    if beat.get("asset_type") == "video":
        raw_act = _clean_frag(beat.get("action", ""))
        if not raw_act or CAMERA_RE.search(raw_act) or ANATOMY_RE.search(raw_act):
            raw_act = preset["motion"]
        anim = motion_prompt(raw_act, mode="direct", shot_id=beat["beat_id"]) or "no"

    ext = ".mp4" if beat.get("asset_type") == "video" else ".png"
    return {
        "beat_id": beat["beat_id"],
        "target_filename": f"{beat['beat_id']}_{beat['asset_type']}{ext}",
        "asset_type": beat["asset_type"],
        "ingredients": attached_ingredients,
        "motif": "custom",
        "accent": accent,
        "accent_color": accent,
        "still_prompt": still,
        "animate_prompt": anim,
        "prompt": anim if beat.get("asset_type") == "video" else still,
    }


def build_style_bakeoff(
    s01_shot: dict[str, Any],
    active_theme: str | None = None,
) -> list[dict[str, str]]:
    """Render S01 across 3 curated themes (active theme + 2 contrasting themes) for quick Google Flow comparison."""
    themes = get_available_themes()
    active_id, _ = resolve_theme(active_theme)
    if not themes:
        return [
            {
                "theme": active_id,
                "label": active_id,
                "description": "",
                "still_prompt": s01_shot.get("still_prompt") or s01_shot.get("prompt") or "",
            }
        ]
    ordered_ids = ([active_id] if active_id in themes else []) + [tid for tid in themes if tid != active_id]
    bakeoff: list[dict[str, str]] = []
    for tid in ordered_ids[:3]:
        t_fixed = _style_fixed(tid)
        bg_tail = _chapter_background_tail(
            s01_shot.get("chapter", "Hook"),
            s01_shot.get("accent", "mustard"),
            t_fixed,
            is_callback=False,
        )
        prompt = still_prompt(
            s01_shot.get("subject", ""),
            s01_shot.get("pose", ""),
            s01_shot.get("accent", "mustard"),
            s01_shot.get("distance", "close"),
            mode="direct",
            shot_id=s01_shot.get("shot_id", "S01"),
            supporting_layers=s01_shot.get("supporting_layers", ""),
            theme=tid,
            background_tail=bg_tail,
        )
        t_cfg = themes.get(tid, {})
        bakeoff.append(
            {
                "theme": tid,
                "label": str(t_cfg.get("label") or tid),
                "description": str(t_cfg.get("description") or ""),
                "still_prompt": prompt,
            }
        )
    return bakeoff


def remove_background_if_available(src_path: Path, out_path: Path) -> Path | None:
    """Optionally run rembg to produce a transparent PNG cutout; gracefully return None if rembg is absent."""
    try:
        from rembg import remove  # type: ignore[import-not-found]
    except Exception:
        return None
    try:
        raw_bytes = src_path.read_bytes()
        cutout_bytes = remove(raw_bytes)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(cutout_bytes)
        return out_path
    except Exception as exc:
        logger.warning("rembg cutout extraction failed for %s: %s", src_path.name, exc)
        return None


def detect_data_card_spec(script_line: str, chapter: str = "") -> tuple[str, dict[str, Any]] | None:
    """Route numeric comparisons, percentages, temperatures, or direct quotes to a HyperFrames data_card component."""
    text = (script_line or "").strip()
    if not text:
        return None

    # 1. Exact comparison / range / percentage / temperature patterns
    range_match = re.search(
        r"(\d+(?:\.\d+)?\s*%)\s*(?:→|->|to)\s*(\d+(?:\.\d+)?\s*%)",
        text,
        flags=re.IGNORECASE,
    )
    if range_match:
        v1, v2 = range_match.group(1).replace(" ", ""), range_match.group(2).replace(" ", "")
        n1 = float(re.sub(r"[^0-9.]", "", v1) or 0)
        n2 = float(re.sub(r"[^0-9.]", "", v2) or 0)
        return (
            "PaperBarChart",
            {
                "title": (chapter or "Empirical Comparison").strip(),
                "bars": [
                    {"label": "Baseline", "value": n1, "display": v1, "accent": "terracotta"},
                    {"label": "With Ally", "value": n2, "display": v2, "accent": "sage"},
                ],
            },
        )

    vs_match = re.search(
        r"(\d+(?:\.\d+)?\s*(?:%|°[FC])?)\s*\bvs\.?\b\s*(\d+(?:\.\d+)?\s*(?:%|°[FC])?)",
        text,
        flags=re.IGNORECASE,
    )
    if vs_match:
        a_lbl, b_lbl = vs_match.group(1).strip(), vs_match.group(2).strip()
        return (
            "StatCounter",
            {
                "value": f"{a_lbl} vs {b_lbl}",
                "label": text[:110],
                "sublabel": (chapter or "").strip(),
            },
        )

    # 2. Line-comparison / A-B-C choice test OR Two-group experiment comparison
    if re.search(r"\b(?:choices?\s+a\s*,?\s*b|options?\s+a\s*,?\s*b|reference\s+line)\b", text, flags=re.IGNORECASE):
        return (
            "ComparisonDiagram",
            {
                "title": (chapter or "Line Judgment Test").strip(),
                "reference_label": "Standard",
                "reference_len": 0.65,
                "choices": [
                    {"label": "A", "len": 0.45},
                    {"label": "B", "len": 0.65},
                    {"label": "C", "len": 0.85},
                ],
                "highlight_index": 1,
            },
        )
    if _TWO_GROUP_EXPERIMENT_RE.search(text):
        return (
            "ComparisonDiagram",
            {
                "title": (chapter or "Two-Group Experiment").strip(),
                "reference_label": "Group Comparison",
                "reference_len": 0.55,
                "choices": [
                    {"label": "Group A", "len": 0.55},
                    {"label": "Group B", "len": 0.80},
                ],
                "highlight_index": 1,
            },
        )

    # 3. Single stat / percentage / temperature / sample count
    stat_match = re.search(
        r"\b(\d{1,3}(?:,\d{3})*(?:\.\d+)?\s*(?:%|°\s*[FC]\b|\bpercent\b)|\d+(?:\.\d+)?\s*(?:%|°\s*[FC]\b|\bpercent\b))",
        text,
        flags=re.IGNORECASE,
    )
    if stat_match or _DATA_CARD_NUMERIC_RE.search(text):
        num_m = re.search(r"\b\d{1,3}(?:,\d{3})*(?:\.\d+)?\b", text)
        val = stat_match.group(1).strip() if stat_match else (num_m.group(0) if num_m else "KEY STAT")
        val = re.sub(r"\s*percent\b", "%", val, flags=re.IGNORECASE).replace(" ", "")
        return (
            "StatCounter",
            {
                "value": val,
                "label": text[:110],
                "sublabel": (chapter or "").strip(),
            },
        )

    # 4. Direct quoted line (>= 5 words inside quotes)
    q_match = re.search(r"[\"“]([^\"”]{18,160})[\"”]", text)
    if q_match:
        return (
            "QuoteCard",
            {
                "quote": q_match.group(1).strip(),
                "author": (chapter or "Primary Source").strip(),
                "source": "",
            },
        )

    return None


def assign_visual_tracks_and_autofix(
    shots: list[dict[str, Any]],
    full_script: str = "",
    slug: str | None = None,
    split_static_holds: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Enforce 3-track routing (flow_hero <= MAX_FLOW_HERO, cutout_still, data_card), max 6s static hold, and draft-label ban."""
    patches: list[dict[str, Any]] = []
    updated: list[dict[str, Any]] = [dict(s) for s in shots]

    # 1. Draft-label ban + data_card routing
    for idx, sh in enumerate(updated):
        sid = str(sh.get("shot_id") or f"S{idx + 1:02d}")
        ch_title = str(sh.get("chapter_display_title") or sh.get("chapter") or "").strip()
        if ch_title:
            ok_ch, reason = validate_chapter_display_title(ch_title)
            if not ok_ch:
                new_ch = f"{idx + 1:02d} · EDITORIAL SCENE"
                sh["chapter_display_title"] = new_ch
                sh["chapter"] = new_ch
                patches.append({"type": "draft_label_fix", "shot_id": sid, "old": ch_title, "new": new_ch, "reason": reason})
        overlay_txt = str(sh.get("on_screen_text") or "").strip()
        if overlay_txt:
            ok_ov, ov_reason = validate_chapter_display_title(overlay_txt)
            if not ok_ov:
                sh["on_screen_text"] = ""
                patches.append({"type": "draft_label_overlay_cleared", "shot_id": sid, "old": overlay_txt, "reason": ov_reason})

        spec = detect_data_card_spec(str(sh.get("script_line") or ""), str(sh.get("chapter") or ""))
        if not spec and (sh.get("covered_text") or sh.get("full_text")):
            spec = detect_data_card_spec(str(sh.get("covered_text") or sh.get("full_text") or ""), str(sh.get("chapter") or ""))
        is_upstream_data_card = sh.get("orig_asset_type") == "data_card" or sh.get("asset_type") == "data_card"
        if spec is not None or sh.get("visual_track") == "data_card" or is_upstream_data_card:
            comp_name, comp_props = spec if spec is not None else (
                str(sh.get("component_name") or "StatCounter"),
                dict(sh.get("component_props") or {"value": "", "label": str(sh.get("script_line") or "")}),
            )
            sh["visual_track"] = "data_card"
            sh["component_name"] = comp_name
            sh["component_props"] = comp_props
            sh["motion_mode"] = "data_card_anim"
            sh["animate"] = False
            sh["asset_type"] = "still"
            sh["animate_prompt"] = "no"
            sh["target_filename"] = f"{sid}_still.png"

    # 2. Enforce flow_hero <= MAX_FLOW_HERO across remaining non-data_card shots
    hero_indices = [
        i
        for i, sh in enumerate(updated)
        if sh.get("visual_track") != "data_card"
        and (sh.get("visual_track") == "flow_hero" or bool(sh.get("animate")) or sh.get("asset_type") == "video")
    ]
    if len(hero_indices) > MAX_FLOW_HERO:
        # Keep S01 (idx 0) and turning-point/penultimate shots first, demote lowest-priority extras
        keep_order = sorted(
            hero_indices,
            key=lambda i: (
                0 if i == 0 else (1 if i >= len(updated) - 2 else 2),
                0 if updated[i].get("is_short_highlight") else 1,
                i,
            ),
        )
        demote_set = set(keep_order[MAX_FLOW_HERO:])
        for i in sorted(demote_set):
            sh = updated[i]
            sid = str(sh.get("shot_id") or f"S{i + 1:02d}")
            _clear_shot_animation(sh)
            sh["visual_track"] = "cutout_still"
            sh["motion_mode"] = "camera_push_3pct" if i % 2 == 0 else "stepped_jitter_10fps"
            patches.append({"type": "hero_cap_demotion", "shot_id": sid, "reason": f"Exceeded max {MAX_FLOW_HERO} flow_hero clips"})

    # 3. Assign final visual_track + motion_mode + anti-repetition layout/motion_verb + sub-beat split if > 6.0s static
    verb_bank = _load_motion_verb_bank()
    hero_verbs = list(verb_bank.keys())
    used_hero_verbs: set[str] = set()
    prev_layout_type = ""
    prev_motion_verb = ""

    final_shots: list[dict[str, Any]] = []
    for idx, sh in enumerate(updated):
        sid = str(sh.get("shot_id") or f"S{idx + 1:02d}")
        if sh.get("visual_track") == "data_card":
            sh.setdefault("motion_mode", "data_card_anim")
        elif bool(sh.get("animate")) or sh.get("asset_type") == "video":
            sh["visual_track"] = "flow_hero"
            sh["motion_mode"] = "veo_motion"
            cur_mv = str(sh.get("motion_verb") or "").strip()
            cur_cm = str(sh.get("camera_move") or "").strip()
            if cur_mv and (cur_mv in used_hero_verbs or cur_mv == prev_motion_verb):
                alt_mv = next((v for v in hero_verbs if v not in used_hero_verbs and v != prev_motion_verb), None)
                if alt_mv:
                    sh["motion_verb"] = alt_mv
                    sh["camera_move"] = HERO_CAMERA_MOVES.get(alt_mv, f"locked_overhead_{alt_mv}")
                    sh["sfx_cue"] = str((verb_bank.get(alt_mv) or {}).get("sfx") or "paper_slide")
                    if sh.get("animate_prompt") and sh.get("animate_prompt") != "no":
                        rebuilt = motion_prompt(
                            sh.get("motion") or sh.get("subject") or "The central paper piece moves",
                            mode="direct",
                            shot_id=sid,
                            motion_type=sh.get("motion_type") if sh.get("motion_type") in ("translate", "rotate") else None,
                            theme=sh.get("theme"),
                            motion_verb=alt_mv,
                        )
                        if rebuilt:
                            sh["animate_prompt"] = rebuilt
                            sh["prompt"] = rebuilt
                    patches.append({"type": "motion_verb_dedup", "shot_id": sid, "old": cur_mv, "new": alt_mv})
                    cur_mv = alt_mv
            elif cur_mv and not cur_cm:
                sh["camera_move"] = HERO_CAMERA_MOVES.get(cur_mv, f"locked_overhead_{cur_mv}")
            if cur_mv:
                used_hero_verbs.add(cur_mv)
                prev_motion_verb = cur_mv
            else:
                prev_motion_verb = ""
        else:
            sh["visual_track"] = "cutout_still"
            if not sh.get("motion_mode"):
                sh["motion_mode"] = STILL_MOTION_PRESETS[idx % 2]
            cur_mv = str(sh.get("motion_verb") or "").strip()
            if cur_mv and cur_mv == prev_motion_verb:
                alt_mv = STILL_MOTION_PRESETS[1] if cur_mv == STILL_MOTION_PRESETS[0] else STILL_MOTION_PRESETS[0]
                sh["motion_verb"] = alt_mv
                sh["motion_mode"] = alt_mv
                patches.append({"type": "still_motion_verb_dedup", "shot_id": sid, "old": cur_mv, "new": alt_mv})
                prev_motion_verb = alt_mv
            else:
                prev_motion_verb = cur_mv

        cur_lt = str(sh.get("layout_type") or "").strip()
        if cur_lt:
            if prev_layout_type and cur_lt == prev_layout_type:
                lt_idx = LAYOUT_TAXONOMY.index(cur_lt) if cur_lt in LAYOUT_TAXONOMY else 0
                alt_lt = LAYOUT_TAXONOMY[(lt_idx + 1) % len(LAYOUT_TAXONOMY)]
                sh["layout_type"] = alt_lt
                patches.append({"type": "layout_type_dedup", "shot_id": sid, "old": cur_lt, "new": alt_lt})
                cur_lt = alt_lt
            prev_layout_type = cur_lt
        else:
            prev_layout_type = ""

        hold_val = float(sh.get("hold_s") or sh.get("hold_sec") or sh.get("duration_sec") or 6.0)
        needs_split = (
            hold_val > MAX_STATIC_HOLD_SEC
            and sh.get("visual_track") != "flow_hero"
            and (split_static_holds or sh.get("motion_mode") == "static")
        )
        if needs_split:
            parts = max(2, math.ceil(hold_val / MAX_STATIC_HOLD_SEC))
            part_dur = round(hold_val / parts, 3)
            part_hold = max(2, min(6, int(round(part_dur))))
            for p_idx in range(parts):
                sub = dict(sh)
                sub_id = f"{sid}_{chr(97 + p_idx)}"
                sub["shot_id"] = sub_id
                sub["id"] = sub_id
                sub["sub_beat_of"] = sid
                sub["hold_s"] = part_hold
                sub["hold_sec"] = part_hold
                sub["duration_sec"] = part_dur
                sub["motion_mode"] = "camera_push_3pct" if p_idx % 2 == 0 else "stepped_jitter_10fps"
                sub["target_filename"] = f"{sub_id}_still.png"
                final_shots.append(sub)
            patches.append({"type": "max_hold_sub_beat_split", "shot_id": sid, "hold_sec": hold_val, "parts": parts})
        else:
            sh["sub_beat_sec"] = round(min(MAX_STATIC_HOLD_SEC, hold_val), 2)
            final_shots.append(sh)

    if slug and patches:
        for p in patches:
            append_editorial_patch(slug, p)
    return final_shots, patches


def _export_flow_pack_outputs(
    slug: str,
    script: ExpandedScript,
    shots: list[dict[str, Any]],
    durations: dict[str, float],
    audio_synced: bool,
    use_llm: bool,
    model: str | None,
    llm_fallback_batches: list[dict[str, Any]],
    run_ctx: RunContext,
    theme: str | None = None,
) -> Path:
    """Apply library reuse, run final audit, write shot sheet/CSV/JSON, and update project state."""
    vis_dir = project_dir(slug) / "05_visuals"
    vis_dir.mkdir(parents=True, exist_ok=True)
    full_script = " ".join(b.narration.strip() for b in script.beats)
    shots, track_patches = assign_visual_tracks_and_autofix(
        shots,
        full_script=full_script,
        slug=slug,
        split_static_holds=True,
    )
    active_theme, _ = resolve_theme(theme or (shots[0].get("theme") if shots else None))
    available_themes = {
        tid: {
            "label": str(cfg.get("label") or tid),
            "description": str(cfg.get("description") or ""),
        }
        for tid, cfg in get_available_themes().items()
    }
    style_bakeoff = build_style_bakeoff(shots[0], active_theme) if shots else []

    reused_count = 0
    for sh in shots:
        match = find_reusable_asset(sh["motif"], [sh["accent_color"]], sh["asset_type"])
        sh["reused_from"] = match["filename"] if match else ""
        if match:
            src_asset = Path(match["path"])
            dest_asset = vis_dir / sh["target_filename"]
            if src_asset.exists() and not dest_asset.exists():
                shutil.copy2(src_asset, dest_asset)
                reused_count += 1

    target_sec_override = (
        sum(float(durations.get(b.beat_id, b.duration_est_sec)) for b in script.beats)
        if audio_synced
        else None
    )
    audit = audit_flow_shot_plan(shots, full_script=full_script, target_sec_override=target_sec_override)
    script_hash = _script_sha256(script)

    verify_items = [
        {
            "claim": v.claim,
            "confidence": v.confidence,
            "source_to_check": v.source_to_check,
        }
        for v in getattr(script, "verify_list", [])
    ]

    cleaned_fallbacks = [fb for fb in (llm_fallback_batches or []) if fb.get("shot_ids")]
    fallback_id_set = {sid for fb in cleaned_fallbacks for sid in (fb.get("shot_ids") or [])}
    for sh in shots:
        sh["is_fallback"] = sh["shot_id"] in fallback_id_set

    shots_payload = {
        "slug": slug,
        "working_title": script.working_title,
        "script_sha256": script_hash,
        "theme": active_theme,
        "available_themes": available_themes,
        "style_bakeoff": style_bakeoff,
        "use_llm": use_llm,
        "model": model or "auto",
        "models_used": sorted({s["model_used"] for s in shots if s.get("model_used")}),
        "audio_synced": audio_synced,
        "llm_fallback_batches": cleaned_fallbacks,
        "audit": audit,
        "verify_list": verify_items,
        "shots": shots,
    }
    run_ctx.progress(92, "Writing flow_shots.json, flow_prompts.csv & flow_shot_sheet.md...")
    (vis_dir / "flow_shots.json").write_text(json.dumps(shots_payload, indent=2), encoding="utf-8")

    csv_path = vis_dir / "flow_prompts.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "shot_id",
                "beat_id",
                "target_filename",
                "asset_type",
                "visual_track",
                "component_name",
                "motion_mode",
                "hold_sec",
                "motif",
                "accent",
                "distance",
                "script_line",
                "still_prompt",
                "animate_prompt",
                "is_short_highlight",
                "reused_from",
                "supporting_layers",
                "theme",
            ],
        )
        writer.writeheader()
        for r in shots:
            writer.writerow(
                {
                    k: r.get(k, "")
                    for k in (
                        "shot_id",
                        "beat_id",
                        "target_filename",
                        "asset_type",
                        "visual_track",
                        "component_name",
                        "motion_mode",
                        "hold_sec",
                        "motif",
                        "accent",
                        "distance",
                        "script_line",
                        "still_prompt",
                        "animate_prompt",
                        "is_short_highlight",
                        "reused_from",
                        "supporting_layers",
                        "theme",
                    )
                }
            )

    if use_llm:
        if cleaned_fallbacks:
            batch_desc = ", ".join(f"{fb['batch']} ({fb['shot_range']}): {fb['reason']}" for fb in cleaned_fallbacks)
            llm_status_line = f"- **LLM Planner Status:** WARNING — Fallback used on batches [{batch_desc}]"
        else:
            llm_status_line = "- **LLM Planner Status:** OK (All batches AI-planned)"
    else:
        llm_status_line = "- **LLM Planner Status:** DISABLED (Deterministic mode)"

    sync_note = ", audio-synced" if audio_synced else ""
    md_lines = [
        f"# Google Flow Shot Sheet — {script.working_title}",
        "",
        f"- **Visual Theme:** {active_theme}",
        f"- **Shots:** {audit['total_shots']} ({audit['still_count']} STILL / {audit['animate_count']} ANIMATE [{audit['animate_pct']}%], total hold: {audit['total_hold_sec']}s{sync_note})",
        f"- **Short Highlight Window:** {audit['short_shot_count']} shots ({audit['short_animate_count']} ANIMATE [{audit['short_animate_pct']}%])",
        llm_status_line,
        f"- **Self-Check:** {'PASSED' if audit['passed'] else 'NOTES'} (Max motif reuse: {audit['max_motif_count']}, Unique STILL subjects: {audit['unique_still_subjects']}/{audit['total_shots']}, Duplicate subjects: {audit['duplicate_subjects_count']})",
        f"- **Auto-Reused From Library:** {reused_count}",
        "",
    ]
    for r in shots:
        md_lines.extend(
            [
                f"{r['shot_id']} | {r['script_line']} | visual_track: {r.get('visual_track', 'cutout_still')} | {r['motif']} | hold {r['hold_sec']}s",
                f"STILL: {r['still_prompt']}",
                f"ANIMATE: {r['animate_prompt']}",
                "",
            ]
        )

    if style_bakeoff:
        md_lines.extend(["---", "", "## Style Bake-Off (S01 — Compare 3 Themes in Google Flow)", ""])
        for opt in style_bakeoff:
            md_lines.extend(
                [
                    f"### {opt['label']} (`{opt['theme']}`)",
                    f"STILL: {opt['still_prompt']}",
                    "",
                ]
            )

    if verify_items:
        md_lines.extend(["---", "", "## VERIFY List", ""])
        for idx, v in enumerate(verify_items, start=1):
            md_lines.append(
                f"{idx}. [{v['confidence'].upper()}] {v['claim']} (Check: {v['source_to_check']})"
            )
        md_lines.append("")

    sheet_path = vis_dir / "flow_shot_sheet.md"
    sheet_path.write_text("\n".join(md_lines), encoding="utf-8")

    update_project_state(
        slug,
        "flow_pack",
        "done",
        {
            "theme": active_theme,
            "total_shots": audit["total_shots"],
            "stills": audit["still_count"],
            "videos": audit["animate_count"],
            "short_animate_count": audit["short_animate_count"],
            "reused": reused_count,
            "audio_synced": audio_synced,
            "llm_fallback_batches": cleaned_fallbacks,
            "audit_passed": audit["passed"],
        },
    )
    run_ctx.progress(
        100,
        f"Compiled {audit['total_shots']} shots ({audit['still_count']} STILL / {audit['animate_count']} ANIMATE) [{active_theme}].",
    )
    return sheet_path


def generate_flow_pack(
    slug: str,
    use_llm: bool = True,
    strict_llm: bool = False,
    model: str | None = None,
    theme: str | None = None,
    ctx: RunContext | None = None,
) -> Path:
    """Plan synced shot-by-shot Google Flow prompts from the locked script, lint, and export."""
    run_ctx = ctx or NOOP_CTX
    run_ctx.check_cancelled()
    run_ctx.progress(5, "Loading script and audio beat timings...")

    script, durations, audio_synced = _load_script_and_timings(slug)
    active_theme, _ = resolve_theme(theme)
    vis_dir = project_dir(slug) / "05_visuals"
    vis_dir.mkdir(parents=True, exist_ok=True)
    placeholders_dir = vis_dir / "_placeholders"
    if placeholders_dir.exists():
        shutil.rmtree(placeholders_dir, ignore_errors=True)

    llm_fallback_batches: list[dict[str, Any]] = []
    if use_llm:
        shots, llm_fallback_batches = plan_flow_shots_llm(
            script,
            durations=durations,
            audio_synced=audio_synced,
            strict_llm=strict_llm,
            model=model,
            theme=active_theme,
            ctx=run_ctx,
        )
    else:
        run_ctx.progress(45, "Planning deterministic sub-beat shots...")
        shots = plan_flow_shots(script, durations=durations, audio_synced=audio_synced, theme=active_theme)

    return _export_flow_pack_outputs(
        slug=slug,
        script=script,
        shots=shots,
        durations=durations,
        audio_synced=audio_synced,
        use_llm=use_llm,
        model=model,
        llm_fallback_batches=llm_fallback_batches,
        run_ctx=run_ctx,
        theme=active_theme,
    )


def regenerate_flow_shots(
    slug: str,
    shot_ids: list[str],
    use_llm: bool = True,
    strict_llm: bool = False,
    model: str | None = None,
    instruction: str | None = None,
    theme: str | None = None,
    ctx: RunContext | None = None,
) -> Path:
    """Regenerate only the requested shot_id(s) (single or bulk), preserving all other shots cleanly."""
    run_ctx = ctx or NOOP_CTX
    run_ctx.check_cancelled()
    target_ids = list(dict.fromkeys(s.strip().upper() for s in shot_ids if s and s.strip()))
    if not target_ids:
        raise ValueError("At least one shot_id must be provided.")

    run_ctx.progress(5, f"Loading project shots for selective regeneration ({len(target_ids)} shot(s))...")
    script, durations, audio_synced = _load_script_and_timings(slug)
    full_script = " ".join(b.narration.strip() for b in script.beats)
    vis_dir = project_dir(slug) / "05_visuals"
    vis_dir.mkdir(parents=True, exist_ok=True)
    placeholders_dir = vis_dir / "_placeholders"
    if placeholders_dir.exists():
        shutil.rmtree(placeholders_dir, ignore_errors=True)

    shots_path = vis_dir / "flow_shots.json"
    existing_fallbacks: list[dict[str, Any]] = []
    inherited_theme: str | None = None
    if shots_path.exists():
        raw_payload = json.loads(shots_path.read_text(encoding="utf-8"))
        inherited_theme = raw_payload.get("theme")
        active_theme, _ = resolve_theme(theme or inherited_theme)
        existing_shots = raw_payload.get("shots") or plan_flow_shots(
            script, durations=durations, audio_synced=audio_synced, theme=active_theme
        )
        existing_fallbacks = list(raw_payload.get("llm_fallback_batches") or [])
        audio_synced = bool(raw_payload.get("audio_synced", audio_synced))
    else:
        active_theme, _ = resolve_theme(theme)
        existing_shots = plan_flow_shots(script, durations=durations, audio_synced=audio_synced, theme=active_theme)

    shots = [dict(s) for s in existing_shots]
    pos_by_id = {s["shot_id"]: i for i, s in enumerate(shots)}
    ci_id_map = {s["shot_id"].upper(): s["shot_id"] for s in shots}
    target_ids = [ci_id_map.get(sid.upper(), sid) for sid in target_ids]
    unknown = [sid for sid in target_ids if sid not in pos_by_id]
    if unknown:
        raise ValueError(f"Unknown shot_id(s): {', '.join(unknown)}")

    target_set = set(target_ids)
    base_shots = plan_flow_shots(script, durations=durations, audio_synced=audio_synced, theme=active_theme)
    base_by_id = {s["shot_id"]: s for s in base_shots}

    other_subjects: set[str] = set()
    other_motions: set[str] = set()
    other_motif_counts: dict[str, int] = {}
    for sh in shots:
        if sh["shot_id"] in target_set:
            continue
        sn = _norm(sh.get("subject", ""))
        if sn:
            other_subjects.add(sn)
        if sh.get("animate") and sh.get("motion"):
            other_motions.add(_norm(sh["motion"]))
        m = sh.get("motif", "custom")
        other_motif_counts[m] = other_motif_counts.get(m, 0) + 1

    orig_animate = {sid: bool(shots[pos_by_id[sid]].get("animate")) for sid in target_ids}
    orig_subjects = {sid: shots[pos_by_id[sid]].get("subject", "") for sid in target_ids}
    new_fallbacks: list[dict[str, Any]] = []
    fixed = _style_fixed(active_theme)

    def _apply_deterministic_single(sid: str, used_bank_keys: set[tuple[str, int]]) -> dict[str, Any]:
        pos = pos_by_id[sid]
        cur = shots[pos]
        avoid_subjects = set(other_subjects)
        if _norm(orig_subjects[sid]):
            avoid_subjects.add(_norm(orig_subjects[sid]))
        prev_motif = shots[pos - 1].get("motif", "") if pos > 0 else ""
        motif, subj, pose, acc, dist, raw_mot, mtype, layers = _select_shot_visual(
            cur.get("full_text") or cur.get("script_line") or "",
            cur.get("chapter", ""),
            other_motif_counts,
            avoid_subjects,
            used_bank_keys,
            prev_motif,
            pos,
            len(shots),
            _norm(full_script),
        )
        if _norm(subj) == _norm(orig_subjects[sid]):
            alt = _take_bank_scene(
                ["clarity_ally_tool"] if pos == len(shots) - 1 else ["social_pressure_crowd", "evidence_inquiry", "home_everyday", "classroom_academic"],
                avoid_subjects,
                used_bank_keys,
            )
            if alt:
                motif, subj, pose, acc, dist, raw_mot, mtype, layers = "custom", alt[0], alt[1], alt[2], alt[3], alt[4], alt[5], alt[6]
        if sid == shots[-1]["shot_id"]:
            acc = "sage green"
        updated = dict(cur)
        updated["theme"] = active_theme
        updated["motif"] = motif
        updated["subject"] = _clean_frag(subj)
        updated["supporting_layers"] = _clean_frag(layers)
        updated["pose"] = _fix_dangling_pose(pose)
        updated["accent"] = acc
        updated["accent_color"] = acc
        updated["distance"] = dist
        bg_tail = _chapter_background_tail(
            updated.get("chapter", ""),
            acc,
            fixed,
            is_callback=bool(updated.get("callback_of")),
        )
        updated["background_tail"] = bg_tail
        updated["still_prompt"] = still_prompt(
            updated["subject"],
            updated["pose"],
            acc,
            dist,
            mode="direct",
            shot_id=sid,
            supporting_layers=updated["supporting_layers"],
            theme=active_theme,
            background_tail=bg_tail,
        )
        if orig_animate[sid]:
            mot_clean = raw_mot
            if _norm(mot_clean) in other_motions:
                mot_clean = f"The {acc} element moves steadily in {sid}"
            mp = motion_prompt(
                mot_clean,
                mode="direct",
                shot_id=sid,
                motion_type=mtype,
                theme=active_theme,
            ) or "no"
            if mp != "no":
                tail = fixed["motion_tail_rotate"] if mtype == "rotate" else fixed["motion_tail_translate"]
                updated["animate"] = True
                updated["asset_type"] = "video"
                updated["target_filename"] = f"{sid}_video.mp4"
                updated["motion_type"] = mtype
                updated["motion"] = mp.removeprefix(fixed["motion_prefix"]).removesuffix(tail).strip(" ,.")
                updated["animate_prompt"] = mp
                updated["prompt"] = mp
            else:
                _clear_shot_animation(updated)
        else:
            _clear_shot_animation(updated)
        return updated

    used_bank_keys_det: set[tuple[str, int]] = set()
    if not use_llm:
        run_ctx.progress(45, f"Regenerating {len(target_ids)} shot(s) deterministically...")
        for sid in target_ids:
            updated = _apply_deterministic_single(sid, used_bank_keys_det)
            shots[pos_by_id[sid]] = updated
            if _norm(updated.get("subject", "")):
                other_subjects.add(_norm(updated["subject"]))
            if updated.get("animate") and updated.get("motion"):
                other_motions.add(_norm(updated["motion"]))
            m = updated.get("motif", "custom")
            other_motif_counts[m] = other_motif_counts.get(m, 0) + 1
    else:
        if model and model != "auto":
            model_chain = [model] + [m for m in MODEL_VISUAL_CHAIN if m != model]
        else:
            model_chain = list(MODEL_VISUAL_CHAIN)
        sys_inst = load_visual_planner_prompt()
        chunk_size = 24
        total_chunks = max(1, math.ceil(len(target_ids) / chunk_size))

        for c_idx, start in enumerate(range(0, len(target_ids), chunk_size), start=1):
            run_ctx.check_cancelled()
            chunk_ids = target_ids[start : start + chunk_size]
            chunk_set = set(chunk_ids)
            pct = 15 + int(((c_idx - 1) / total_chunks) * 72)
            preview = ", ".join(chunk_ids[:5]) + ("..." if len(chunk_ids) > 5 else "")
            run_ctx.progress(pct, f"Regenerating {len(chunk_ids)} shot(s) ({preview}) with {model_chain[0]}...")

            used_subj_list = [orig_subjects[sid] for sid in chunk_ids if orig_subjects[sid]] + [
                sh["subject"] for sh in shots if sh["shot_id"] not in target_set and sh.get("subject")
            ]
            hook_motif_ref = shots[0].get("motif", "") if shots else ""
            pen_sid_ref = shots[-2]["shot_id"] if len(shots) >= 6 else ""
            avail_motifs_map = _available_named_motifs_map(
                other_motif_counts,
                hook_motif=hook_motif_ref,
                full_script_lower=full_script.lower(),
            )
            payload: dict[str, Any] = {
                "batch_index": c_idx,
                "total_batches": total_chunks,
                "available_named_motifs": avail_motifs_map,
                "bookend_rule": (
                    "S01 MUST depict the Hook's central object with animate=true; "
                    "never smuggle fountain pen/quill/pen nib under motif='custom'; "
                    "keep spatial posture ONLY in pose (never in subject); "
                    "penultimate shot (is_penultimate_shot=true) MUST visibly include 'sage green' inside subject "
                    "and depict a hopeful resolution (never island/bars/shadow_figure/mask/stamp) with animate=true; "
                    "final shot (is_final_shot=true) MUST set callback_of='S01' with sage green accent and animate=false."
                ),
                "prior_motif_counts": other_motif_counts,
                "prior_used_subjects": used_subj_list[-80:],
                "shots": [
                    {
                        "id": sid,
                        "chapter": shots[pos_by_id[sid]].get("chapter", ""),
                        "full_text": shots[pos_by_id[sid]].get("full_text") or shots[pos_by_id[sid]].get("script_line") or "",
                        "hold_s": shots[pos_by_id[sid]].get("hold_s", 6),
                        "is_short_highlight": bool(shots[pos_by_id[sid]].get("is_short_highlight")),
                        "is_penultimate_shot": bool(pen_sid_ref and sid == pen_sid_ref),
                        "is_final_shot": sid == shots[-1]["shot_id"],
                        "required_animate": orig_animate[sid],
                        "previous_subject": orig_subjects[sid],
                        "previous_pose": shots[pos_by_id[sid]].get("pose", ""),
                    }
                    for sid in chunk_ids
                ],
            }
            if (instruction or "").strip():
                payload["user_direction"] = instruction.strip()

            base_prompt = (
                "Regenerate fresh, literal paper cut-out visual fields ONLY for these selected shot(s). "
                "Produce a distinct composition different from previous_subject, match required_animate strictly "
                "(if required_animate is true, set animate=true with a valid motion; if false, set animate=false), "
                "and honor user_direction if provided:\n"
                + json.dumps(payload, indent=2)
            )

            accepted_chunk = False
            chunk_errs: list[str] = []
            last_reason = ""
            saved_before = {sid: dict(shots[pos_by_id[sid]]) for sid in chunk_ids}

            for attempt in range(3):
                run_ctx.check_cancelled()
                failing_ids: list[str] = []
                call_prompt = base_prompt
                if attempt > 0 and chunk_errs:
                    failing_ids, batch_level_errs = _extract_failing_shot_ids(chunk_errs, chunk_set)
                    repair_ids = failing_ids if (failing_ids and not batch_level_errs) else chunk_ids
                    fix_lines = [_build_shot_fix_instruction(shots[pos_by_id[sid]], chunk_errs) for sid in repair_ids]
                    repair_payload: dict[str, Any] = {
                        "batch_index": c_idx,
                        "total_batches": total_chunks,
                        "available_named_motifs": avail_motifs_map,
                        "prior_motif_counts": other_motif_counts,
                        "prior_used_subjects": used_subj_list[-80:],
                        "shots": [
                            {
                                "id": sid,
                                "chapter": shots[pos_by_id[sid]].get("chapter", ""),
                                "full_text": shots[pos_by_id[sid]].get("full_text") or shots[pos_by_id[sid]].get("script_line") or "",
                                "hold_s": shots[pos_by_id[sid]].get("hold_s", 6),
                                "is_short_highlight": bool(shots[pos_by_id[sid]].get("is_short_highlight")),
                                "is_penultimate_shot": bool(pen_sid_ref and sid == pen_sid_ref),
                                "is_final_shot": sid == shots[-1]["shot_id"],
                                "required_animate": orig_animate[sid],
                                "current_draft": {
                                    "motif": shots[pos_by_id[sid]].get("motif", "custom"),
                                    "subject": shots[pos_by_id[sid]].get("subject", ""),
                                    "pose": shots[pos_by_id[sid]].get("pose", ""),
                                    "accent": shots[pos_by_id[sid]].get("accent", "terracotta"),
                                    "distance": shots[pos_by_id[sid]].get("distance", "medium"),
                                    "animate": bool(shots[pos_by_id[sid]].get("animate")),
                                    "motion_type": shots[pos_by_id[sid]].get("motion_type") or "translate",
                                    "motion": shots[pos_by_id[sid]].get("motion") or "",
                                },
                                "fix_instructions": _build_shot_fix_instruction(shots[pos_by_id[sid]], chunk_errs),
                            }
                            for sid in repair_ids
                        ],
                    }
                    if (instruction or "").strip():
                        repair_payload["user_direction"] = instruction.strip()
                    call_prompt = (
                        "The following regenerated shot(s) failed linter checks. Keep all other shots unchanged.\n"
                        + "\n".join(f"- {inst}" for inst in fix_lines)
                        + "\n\nFix EVERY issue above and return ONLY the repaired shot(s) JSON:\n"
                        + json.dumps(repair_payload, indent=2)
                    )

                try:
                    res, used_model = generate_structured_with_fallback(
                        models=model_chain,
                        system_instruction=sys_inst,
                        prompt=call_prompt,
                        schema_cls=_LLMShotBatch,
                        stage="flow_pack",
                        ctx=run_ctx,
                        progress_pct=pct,
                    )
                except Exception as exc:
                    last_reason = f"API/schema error: {exc}"
                    break

                item_map = {it.id: it for it in res.shots}
                target_apply_ids = set(failing_ids) if (attempt > 0 and failing_ids) else chunk_set
                req_anim_errs: list[str] = []
                for sid in chunk_ids:
                    if sid not in target_apply_ids or sid not in item_map:
                        continue
                    cur_sh = shots[pos_by_id[sid]]
                    updated = _apply_llm_item_to_shot(cur_sh, item_map[sid], theme=active_theme)
                    updated["model_used"] = used_model
                    if not orig_animate[sid] and updated.get("animate"):
                        _clear_shot_animation(updated)
                    elif orig_animate[sid] and not updated.get("animate"):
                        req_anim_errs.append(f"{sid}: animate=true required to preserve video budget")
                    if sid == shots[-1]["shot_id"]:
                        _force_final_sage_green(updated, used_motions=other_motions, hook_shot=shots[0])
                    shots[pos_by_id[sid]] = updated

                cand_subset = [shots[pos_by_id[sid]] for sid in chunk_ids]
                _normalize_motif_tags(cand_subset, other_motif_counts, hook_motif=shots[0].get("motif", ""))
                _fix_framing_streaks(shots)
                chunk_errs = _lint_batch_items(
                    cand_subset,
                    full_script,
                    other_subjects,
                    other_motions,
                    other_motif_counts,
                    is_final_batch=(shots[-1]["shot_id"] in chunk_set),
                    hook_motif=hook_motif_ref,
                    penultimate_shot_id=(pen_sid_ref if pen_sid_ref in chunk_set else ""),
                ) + req_anim_errs
                if not chunk_errs:
                    accepted_chunk = True
                    break
                last_reason = f"linter retry exhausted ({'; '.join(chunk_errs[:3])})"

            if not accepted_chunk:
                if strict_llm:
                    raise RuntimeError(f"Strict LLM selective shot regeneration failed ({', '.join(chunk_ids)}): {last_reason}")
                rem_ids, _ = _extract_failing_shot_ids(chunk_errs, chunk_set)
                fallback_ids = rem_ids if rem_ids else list(chunk_ids)
                for sid in fallback_ids:
                    pos = pos_by_id[sid]
                    if sid in base_by_id and _norm(base_by_id[sid].get("subject", "")) not in other_subjects:
                        fb_sh = dict(base_by_id[sid])
                        if not orig_animate[sid] and fb_sh.get("animate"):
                            _clear_shot_animation(fb_sh)
                        elif orig_animate[sid] and not fb_sh.get("animate"):
                            fb_sh = _apply_deterministic_single(sid, used_bank_keys_det)
                        shots[pos] = fb_sh
                    else:
                        shots[pos] = _apply_deterministic_single(sid, used_bank_keys_det)
                new_fallbacks.append(
                    {
                        "batch": "partial",
                        "shot_range": ", ".join(fallback_ids),
                        "shot_ids": fallback_ids,
                        "reason": last_reason or f"selective regeneration fallback ({', '.join(fallback_ids)})",
                    }
                )
            else:
                for sid in chunk_ids:
                    after_sh = shots[pos_by_id[sid]]
                    logger.info(
                        "Selectively regenerated %s: subject '%s' -> '%s'",
                        sid,
                        saved_before[sid].get("subject", ""),
                        after_sh.get("subject", ""),
                    )

            for sid in chunk_ids:
                fin_sh = shots[pos_by_id[sid]]
                if _norm(fin_sh.get("subject", "")):
                    other_subjects.add(_norm(fin_sh["subject"]))
                if fin_sh.get("animate") and fin_sh.get("motion"):
                    other_motions.add(_norm(fin_sh["motion"]))
                m = fin_sh.get("motif", "custom")
                other_motif_counts[m] = other_motif_counts.get(m, 0) + 1

    # Prune regenerated shot IDs from prior fallback warnings before appending any new ones
    pruned_fallbacks: list[dict[str, Any]] = []
    for fb in existing_fallbacks:
        rem = [sid for sid in (fb.get("shot_ids") or []) if sid not in target_set]
        if rem:
            updated_fb = dict(fb)
            updated_fb["shot_ids"] = rem
            updated_fb["shot_range"] = ", ".join(rem)
            pruned_fallbacks.append(updated_fb)
    merged_fallbacks = pruned_fallbacks + new_fallbacks

    _normalize_motif_tags(shots, {}, hook_motif=shots[0].get("motif", "") if shots else "")
    _fix_framing_streaks(shots)
    _rebalance_animation_budget(shots, base_by_id)

    return _export_flow_pack_outputs(
        slug=slug,
        script=script,
        shots=shots,
        durations=durations,
        audio_synced=audio_synced,
        use_llm=use_llm,
        model=model,
        llm_fallback_batches=merged_fallbacks,
        run_ctx=run_ctx,
        theme=active_theme,
    )


def validate_visuals(slug: str) -> dict[str, Any]:
    """Validate that expected Google Flow files exist in 05_visuals/ and check dimensions."""
    vis_dir = project_dir(slug) / "05_visuals"
    shots_path = vis_dir / "flow_shots.json"
    if shots_path.exists():
        items = json.loads(shots_path.read_text(encoding="utf-8")).get("shots", [])
    else:
        script, durations, audio_synced = _load_script_and_timings(slug)
        items = plan_flow_shots(script, durations=durations, audio_synced=audio_synced)

    present: list[dict[str, Any]] = []
    missing: list[str] = []

    for it in items:
        key_id = it.get("shot_id") or it.get("beat_id")
        atype = it["asset_type"]
        ext = ".mp4" if atype == "video" else ".png"
        expected = vis_dir / f"{key_id}_{atype}{ext}"
        found = expected if expected.exists() else None
        if not found:
            for alt_ext in ((".jpg", ".jpeg", ".webp") if atype == "still" else (".mov", ".webm")):
                cand = vis_dir / f"{key_id}_{atype}{alt_ext}"
                if cand.exists():
                    found = cand
                    break
        if found:
            w, h = probe_dimensions(found)
            dur = probe_duration(found) if atype == "video" else 0.0
            present.append(
                {
                    "shot_id": key_id,
                    "file": found.name,
                    "width": w,
                    "height": h,
                    "clip_duration_sec": round(dur, 2),
                    "target_duration_sec": float(it.get("duration_sec", 8)),
                }
            )
        else:
            missing.append(expected.name)

    return {
        "slug": slug,
        "total": len(items),
        "present_count": len(present),
        "missing_count": len(missing),
        "present": present,
        "missing": missing,
    }


def build_gemini_web_visuals_prompt(
    slug: str,
    theme: str | None = None,
) -> dict[str, Any]:
    """Build a self-contained prompt so Gemini Web can plan 3-track Paper Cut-Out visuals."""
    script, durations, audio_synced = _load_script_and_timings(slug)
    active_theme, theme_cfg = resolve_theme(theme)
    vis_dir = project_dir(slug) / "05_visuals"
    vis_dir.mkdir(parents=True, exist_ok=True)

    base_shots = plan_flow_shots(
        script,
        durations=durations,
        audio_synced=audio_synced,
        theme=active_theme,
    )
    compact_shots = [
        {
            "shot_id": sh["shot_id"],
            "beat_id": sh["beat_id"],
            "chapter": sh.get("chapter_display_title") or sh.get("chapter") or "",
            "script_line": sh.get("script_line", ""),
            "hold_s": sh.get("hold_sec", 6),
            "visual_track": sh.get("visual_track", "cutout_still"),
            "asset_type": sh.get("asset_type", "still"),
            "subject": sh.get("subject", ""),
            "still_prompt": sh.get("still_prompt", ""),
            "animate_prompt": sh.get("animate_prompt", "no"),
        }
        for sh in base_shots
    ]

    guide_text = load_visual_planner_prompt()
    prompt_text = "\n".join(
        [
            f"# Paper Philosophy — Gemini Web Google Flow Visual Planner ({script.working_title})",
            "",
            f"Upgrade every shot below for theme `{active_theme}` ({theme_cfg.get('label', active_theme)}).",
            "",
            "## 1. Visual Track & Prompt Rules",
            guide_text.strip(),
            "",
            f"- **Palette:** `#F3EBDD` cream, `#2B2B2B` charcoal, `#C4684A` terracotta, `#8FA88A` sage, `#D4A23C` ochre.",
            f"- **`flow_hero` Budget:** Select **up to {MAX_FLOW_HERO} shots** (aim for 8–10 key hook/turning-point hero clips) with `\"visual_track\": \"flow_hero\"`, `\"asset_type\": \"video\"`, `\"animate\": true`, and a specific physical paper-motion `animate_prompt`.",
            "- **`cutout_still`:** For narrative/supporting shots, keep `\"asset_type\": \"still\"`, `\"animate_prompt\": \"no\"`, concrete paper cut-out `subject`, and a full 2D paper-collage `still_prompt`.",
            "- **`data_card`:** For numeric stats, percentages, quotes, or two-group experiments (`half the class`, `the other half`, `two groups`, `control group`, `swap`), use `\"visual_track\": \"data_card\"`, `\"asset_type\": \"still\"`, `\"animate_prompt\": \"no\"`.",
            "- **LITERAL NOUNS & HARD BANS:** Extract 1–2 concrete physical nouns from each shot's `script_line` as the primary `subject`. Every `hold_s` MUST stay `<= 6.0`. ZERO abstract filler (`empty staircases`, `sunglasses`), ZERO unprompted generic tropes (`fountain pen`, `wax seal`, `figure on a pedestal`, `abstract gray blocks`), ZERO outer-border `masking-tape corners` / `taped card` framing, and use ONLY 2D lateral/rotational motion (never Z-axis `slides forward`).",
            "",
            "## 2. Baseline Shots to Upgrade",
            "```json",
            json.dumps(compact_shots, indent=2),
            "```",
            "",
            "## 3. Required Output Format",
            "Return **ONLY** a single ```json fenced code block containing `{\"shots\": [...]}` with EVERY `shot_id` preserved:",
            "```json",
            json.dumps(
                {
                    "shots": [
                        {
                            "shot_id": compact_shots[0]["shot_id"] if compact_shots else "S01",
                            "visual_track": "flow_hero",
                            "asset_type": "video",
                            "animate": True,
                            "subject": "Concrete physical paper collage scene matching the narration line",
                            "still_prompt": "Full Paper Philosophy mixed-media cut-out prompt...",
                            "animate_prompt": "Animate this flat 2D hand-cut paper collage...",
                            "accent": "terracotta",
                        }
                    ]
                },
                indent=2,
            ),
            "```",
        ]
    )

    prompt_path = vis_dir / "gemini_web_visuals_prompt.md"
    prompt_path.write_text(prompt_text, encoding="utf-8")
    return {
        "slug": slug,
        "theme": active_theme,
        "shot_count": len(base_shots),
        "prompt": prompt_text,
        "prompt_path": str(prompt_path),
        "gemini_web_url": get_gemini_web_url(),
    }


def import_gemini_web_visuals_json(
    slug: str,
    raw_text: str,
    theme: str | None = None,
) -> Path:
    """Import Gemini Web shot plan JSON, merge onto synced baseline, lint, and export flow_shots.json."""
    payload = _extract_json_object(raw_text)
    raw_shots = payload.get("shots")
    if not isinstance(raw_shots, list) or not raw_shots:
        raise ValueError("JSON must include a non-empty 'shots' array.")

    script, durations, audio_synced = _load_script_and_timings(slug)
    active_theme, _ = resolve_theme(theme)
    base_shots = plan_flow_shots(
        script,
        durations=durations,
        audio_synced=audio_synced,
        theme=active_theme,
    )
    overrides: dict[str, dict[str, Any]] = {}
    for idx, item in enumerate(raw_shots):
        if isinstance(item, dict):
            sid = str(item.get("shot_id") or f"S{idx + 1:02d}").strip().upper()
            overrides[sid] = item

    merged_shots: list[dict[str, Any]] = []
    for base in base_shots:
        sid = str(base["shot_id"]).upper()
        merged = dict(base)
        ov = overrides.get(sid)
        if ov:
            track = str(ov.get("visual_track") or "").strip()
            if track in VISUAL_TRACKS:
                merged["visual_track"] = track
            if ov.get("subject"):
                merged["subject"] = str(ov["subject"]).strip()
            if ov.get("still_prompt"):
                cleaned_still = re.sub(
                    r",?\s*(?:subtle\s+)?(?:masking-tape\s+corners|taped\s+card)\s*",
                    " ",
                    str(ov["still_prompt"]).strip(),
                    flags=re.IGNORECASE,
                )
                merged["still_prompt"] = re.sub(r"\s{2,}", " ", cleaned_still).strip()
            if ov.get("motion_mode") is not None:
                merged["motion_mode"] = str(ov["motion_mode"]).strip()
            if ov.get("accent"):
                merged["accent"] = str(ov["accent"]).strip()
            if ov.get("on_screen_text") is not None:
                merged["on_screen_text"] = str(ov["on_screen_text"]).strip()
            if ov.get("component_name"):
                merged["component_name"] = str(ov["component_name"]).strip()
            if isinstance(ov.get("component_props"), dict):
                merged["component_props"] = dict(ov["component_props"])

            want_video = (
                track == "flow_hero"
                or str(ov.get("asset_type") or "").lower() == "video"
                or bool(ov.get("animate"))
            )
            if track == "data_card":
                want_video = False
            merged["asset_type"] = "video" if want_video else "still"
            merged["animate"] = want_video
            merged["target_filename"] = f"{sid}_{merged['asset_type']}{'.mp4' if want_video else '.png'}"
            anim_prompt = str(ov.get("animate_prompt") or "").strip()
            if want_video:
                raw_anim = (
                    anim_prompt
                    if anim_prompt and anim_prompt.lower() != "no"
                    else (base.get("animate_prompt") if base.get("animate_prompt") != "no" else _DEFAULT_MOTION_PREFIX)
                )
                merged["animate_prompt"] = _enforce_2d_lateral_motion(raw_anim)
            else:
                merged["animate_prompt"] = "no"
            merged["model_used"] = "gemini-web"
        merged_shots.append(merged)

    return _export_flow_pack_outputs(
        slug=slug,
        script=script,
        shots=merged_shots,
        durations=durations,
        audio_synced=audio_synced,
        use_llm=False,
        model="gemini-web",
        llm_fallback_batches=[],
        run_ctx=NOOP_CTX,
        theme=active_theme,
    )
