# Paper Philosophy — Vox + Tactile Evidence Desk Style Target

This specification locks the visual, motion, and sound-design grammar for Paper Philosophy's unified HyperFrames engine (`src/pipeline/vox_engine.py`).

## 1. 4 Color-World Backdrops & Diagonal Torn-Paper Wipes
Never render flat solid cream or leave consecutive scenes stuck on the same world. Every scene declares one of 4 Color Worlds:
- **`warm_map`**: `brand/assets/textures/world_warm_map.jpg` with subtle `blur(0.8px)` + `brightness(0.82)` + warm overhead spotlight + dark corner vignette (`rgba(15,10,6,0.45)`).
- **`noir_charcoal`**: `brand/assets/textures/world_noir_archival.jpg` with subtle `blur(1.0px)` + `brightness(0.62)` + dramatic spotlight vignette so light manila dossiers and red tape pop.
- **`editorial_crimson`**: `brand/assets/textures/world_crimson_halftone.jpg` with mandatory **`scale(1.08)` overscan** + edge vignette so its white outer rim never enters frame.
- **`full_bleed_plate`**: Full-bleed archival engraving/photo plate (`05_visuals/scenes/`) for 3D `ParallaxPortrait`.

Between Color Worlds, transition with a `0.35s` **diagonal torn-paper wipe** (deterministic `10 fps` stepped jagged reveal + `paper_tear` SFX).

## 2. Photographic Tactile Kit Assets (`brand/assets/kit/`)
Use real photographic collage elements instead of sterile CSS boxes:
- `legal_pad.png` (78% viewport height, dark-ink entries directly on ruled lines)
- `manila_folder.png` (dossier cards rotated ±2.5° with clipped `pushpin_red.png`)
- `gaffer_tape_red.png` (rotated crinkled `X` slams & fasteners)
- `pushpin_red.png` (mask/clip bottom ~45% of needle, angled ~22°, tight contact shadow at entry point)
- Torn paper mattes: `matte_grid_torn.png`, `matte_black_torn.png`, `matte_ochre_torn.png`

## 3. 4-Layer Z-Sandwiching & Red Investigation Strings
Featured cutouts sit at **50–60% viewport height** inside 4-layer sandwiches:
1. `z-index: 10`: Low-opacity (`14–18%`) giant condensed display headline (`bg_headline`) + SVG red investigation string drawing strictly as the target prop enters.
2. `z-index: 20`: Torn paper backing matte rotated oppositely to the prop.
3. `z-index: 30`: Torn-paper cutout prop (`props_cut/`) with physical drop shadow.
4. `z-index: 40`: Foreground `gaffer_tape_red.png` / clipped `pushpin_red.png` / typewriter stamp + `#D4A23C` ochre punch-phrase highlight.

## 4. Offline-Safe 3-Font System & Deterministic Physics
- **Display**: `Impact, 'Arial Black', sans-serif` (2–4 word kinetic punches & giant background headlines).
- **Stamp / Dossier**: `'Courier New', Courier, monospace` (`CASE 01`, `WRONG TURN?`, `FUTURE A/B`).
- **Editorial Serif**: `Georgia, 'Times New Roman', serif` (`SØREN KIERKEGAARD · 1843` with full Unicode `Ø` and archival quotes).
- **Motion**: Drop-from-height landings (`scale 1.20 -> 1.0`, `back.out(1.35)`), `3–5px` impact micro-shake (`0.16s` decay) on heavy slams, deterministic `8–10 fps` stepped boil on dedicated inner wrappers, and continuous `1.00 -> 1.045` ambient drift. Zero `Math.random()`, zero CSS `@keyframes`.

## 5. Frame-Synced Foley SFX & Looping BGM
- Emit `{time_sec, sfx_type, gain}` for every slap, draw, tear, stamp, pin, and pan (`brand/sfx/`).
- Auto-mix any `.mp3`/`.wav` in `brand/audio/` looped seamlessly (`-stream_loop -1`) at `-23 dB` with fade-in/out and `alimiter=limit=0.95`.
