"""Compact shot-director Veo 3.1 prompt builder for optional HeroVideoInsert clips."""

from __future__ import annotations

_CAMERA_MOVES = {
    "dolly_in": "Slow dolly-in push toward the central subject on an editorial desk.",
    "dolly_out": "Gentle dolly-out pull revealing the surrounding archival workspace.",
    "pan_right": "Smooth lateral pan right across layered paper artifacts and brass tools.",
    "pan_left": "Smooth lateral pan left across vintage documents and ink drawings.",
    "tilt_up": "Controlled tilt up from desk surface to the framed historical subject.",
    "static_drift": "Locked-off tripod frame with subtle micro-breathing light and dust motes.",
}


def build_veo_hero_prompt(
    subject: str,
    camera_move: str = "dolly_in",
    mood: str = "warm tactile archival daylight",
) -> str:
    """Format a shot-director Veo prompt with clear camera move, lighting, and no text."""
    move_desc = _CAMERA_MOVES.get(camera_move, _CAMERA_MOVES["dolly_in"])
    return (
        f"{move_desc} Subject: {subject.strip()}. "
        f"Style: tactile mixed-media documentary cinematography, {mood}, "
        f"rich warm parchment and sepia tones, shallow depth of field, "
        f"strictly no on-screen text, no captions, no watermarks, 24fps filmic motion."
    )
