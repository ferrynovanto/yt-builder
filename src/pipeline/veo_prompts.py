"""Compact shot-director Veo 3.1 prompt builder for optional HeroVideoInsert clips."""

from __future__ import annotations

import re

_CAMERA_VERB_RE = re.compile(
    r"\b(?:pan(?:ning)?|tracking|dolly(?:ing)?|tilt(?:ing)?|crane|zoom(?:ing)?|push(?:ing)?|pull(?:ing)?|glid(?:e|ing)|handheld|static)\b",
    re.IGNORECASE,
)


def build_veo_hero_prompt(
    subject: str,
    camera_move: str = "dolly_in",
    mood: str = "warm tactile archival daylight",
) -> str:
    """Format a shot-director Veo prompt without overriding existing camera motion or injecting double periods."""
    clean_subj = re.sub(r"^\s*(?:subject|prompt|image|visual)\s*:\s*", "", (subject or "").strip(), flags=re.IGNORECASE)
    clean_subj = clean_subj.rstrip(" .")
    if not clean_subj:
        clean_subj = "archival study interior"

    if _CAMERA_VERB_RE.search(clean_subj):
        lead = clean_subj[0].upper() + clean_subj[1:]
    else:
        lead = f"Cinematic slow steady shot of {clean_subj}"

    return (
        f"{lead}. "
        f"Style: tactile mixed-media documentary cinematography, {mood}, "
        f"rich warm parchment and sepia tones, shallow depth of field, "
        f"strictly no on-screen text, no captions, no watermarks, 24fps filmic motion."
    )
