# Paper Philosophy — Antigravity Workspace Rules

## 1. Locked Tech Stack & Paths
- Stay strictly on Python (`.\.venv`), FFmpeg, and the HyperFrames Vox engine (`src/pipeline/vox_engine.py`).
- Do NOT introduce Remotion, Next.js, or manual NLE assembly steps.
- Keep all temp, cache, and model paths on `D:`:
  - `TEMP` / `TMP`: `D:\hyperframes-tmp`
  - HyperFrames frames cache: `D:\hyperframes-cache` (`--workers 2` default)
  - Models (`u2net`, `whisper`): `D:\hf-cache`

## 2. Autonomous Vox Pipeline CLI
End-to-end episode generation requires zero manual UI gates:
1. `.\.venv\Scripts\python.exe -m src.pipeline word-align <slug>` → `word_timestamps.json`
2. `.\.venv\Scripts\python.exe -m src.pipeline choreograph <slug>` → `05_visuals/choreography.json` + `05_visuals/prop_sheet.md`
3. `.\.venv\Scripts\python.exe -m src.pipeline prep-cutouts <slug>` → `05_visuals/props_raw/` → `05_visuals/props_cut/`
4. `.\.venv\Scripts\python.exe -m src.pipeline assemble <slug> --engine vox` → `06_render/final_16x9.mp4`

## 3. Brand & Editorial Invariants
- Style Spec: Follow `brand/style_target.md` (3-layer `#EFE6D3` archival editorial backdrop, continuous desk-pan boards, `#FAF6EE` torn-paper cutouts with live CSS drop shadows, `#C4684A` terracotta arrows/tape-X/stamps, `#D4A23C` ochre highlighter sweeps, frame-synced foley SFX).
- Typography: `Playfair Display` / `Georgia` serif for editorial headings and nameplates; `Courier New` monospace for archival kickers/stamps.
- Long-form (`16:9`): Never burn in word-by-word karaoke captions.
- Audio: `faster-whisper` (`small.en`) word alignment + FFmpeg foley SFX mix (`brand/sfx/`) with `alimiter` safety.
- Publishing: `publish.py` defaults to `--dry-run` (metadata + 3 thumbnail variants).
