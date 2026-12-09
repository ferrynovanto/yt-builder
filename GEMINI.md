# Paper Philosophy — Antigravity Workspace Rules

## 1. Locked Tech Stack & Paths
- Stay strictly on Python (`.\.venv`), FFmpeg, and the HyperFrames Vox engine (`src/pipeline/vox_engine.py`).
- Tunable audio, motion, visual, and gate parameters live in `brand/vox_config.yaml` (overridable per-project via `projects/<slug>/vox_override.yaml`).
- Keep all temp, cache, and model paths on `D:`:
  - `TEMP` / `TMP`: `D:\hyperframes-tmp`
  - HyperFrames frames cache: `D:\hyperframes-cache` (`--workers 2` default)
  - Models (`u2net`, `whisper`): `D:\hf-cache`

## 2. Autonomous Vox Pipeline CLI (5-Command Runbook)
End-to-end episode generation requires zero manual UI gates, using the global shared asset library under `brand/assets/` (`props_raw/`, `props_cut/`, `scenes/`, `hero/`):
1. `.\.venv\Scripts\python.exe -m src.pipeline word-align <slug>` → `word_timestamps.json`
2. `.\.venv\Scripts\python.exe -m src.pipeline choreograph <slug>` → `05_visuals/choreography.json`, `prop_sheet.md`, `asset_checklist.md`
3. `.\.venv\Scripts\python.exe -m src.pipeline prep-cutouts` → `brand/assets/props_raw/` → `brand/assets/props_cut/` (incremental; `<slug>` optional)
4. `.\.venv\Scripts\python.exe -m src.pipeline check-assets <slug>` → verify 0 missing & 0 uncut shared props
5. `.\.venv\Scripts\python.exe -m src.pipeline assemble <slug> --engine vox` → `06_render/final_16x9.mp4`

## 3. Brand & Editorial Invariants
- Style Spec: Follow `brand/style_target.md` (4 Color Worlds, diagonal torn-paper wipes, photographic Tactile Kit assets, 4-layer Z-sandwiching, frame-synced foley SFX + sidechain-ducked BGM).
- Typography: Offline-safe `Arial` (900), `Courier New`, `Georgia` serif.
- Long-form (`16:9`): Never burn in word-by-word karaoke captions.
