# Paper Philosophy — Vox + Tactile Evidence Desk Style Target

This specification locks the visual, motion, and sound-design grammar for Paper Philosophy's HyperFrames engine (`src/pipeline/vox_engine.py`).

## 1. 3-Layer Editorial Backdrop
Never render flat solid cream. Every desk composition uses a 3-layer tactile stack:
1. **Base Warm Parchment**: `#EFE6D3` (or `brand/assets/textures/parchment.jpg` / `paper.jpg` tinted warm).
2. **Archival Underlay (10–14% opacity)**: Tinted archival newsprint, ruled/grid paper, or vintage map (`brand/assets/textures/grid_paper.jpg`, `newsprint.jpg`, `vintage_map.jpg`, or crisp procedural SVG grid/newsprint fallback).
3. **Subtle Drifting Halftone & Paper Grain**: Light halftone dot matrix + fine paper fiber overlay with subtle vignette.

## 2. Continuous Desk-Pan Chapter Boards
- Treat each chapter/sequence as a connected physical evidence desk rather than disconnected flat slides.
- Pan and dolly smoothly between pinned clusters (`EditorialNotebook` → `SplitVerdict` → `RapidEvidenceStack` → `ParallaxPortrait`).
- **Zero overlapping dual title banners** on the hook or any scene.

## 3. Tactile Collage Language
- **Torn-Paper Stickers**: `#FAF6EE` organic jagged paper-tear borders around isolated props (`prep_cutouts.py`), with live CSS drop shadows (`drop-shadow(...)`) rather than baked-in shadows.
- **Physical Fasteners**: Translucent masking tape strips, pinned index cards, and tilted paper slips.
- **Editorial Annotations**:
  - Terracotta `#C4684A`: pointer arrows, torn-tape `X` marks, rubber stamps, and underlines.
  - Ochre `#D4A23C`: highlighter sweeps and archival callouts.
  - Charcoal `#2B2B2B`: ink lines, rejected/dimmed card states, and body copy.
- **Typography**: `Playfair Display` / `Lora` serif for editorial headings and nameplates; crisp condensed sans/mono for stamps and evidence tags.

## 4. Frame-Synced Foley SFX
Every major physical motion emits a timed `{time_sec, sfx_type, gain}` event mixed onto the narration track:
- `paper_tear`: torn-paper label or tape strip snap
- `paper_slide`: card or sheet sliding onto the desk
- `card_slap`: prop or notebook landing sharply on the desk
- `stamp_thud`: rubber stamp or terracotta `X` impact
- `marker_swoosh`: ink line draw, circle, or highlighter sweep
- `camera_whoosh_soft`: smooth desk-pan transition between clusters
