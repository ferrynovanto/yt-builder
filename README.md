# Paper Philosophy — TikTok-to-YouTube Automation Pipeline

End-to-end pipeline that mirrors `@philosophyminis` into a local SQLite Transcript Bank, paraphrases & adds a brand-new YouTube retention hook into an 8-minute essay, fact-checks claims & quote attributions via Google Search grounding, synthesizes free TTS voiceover, compiles visually consistent **Paper Cut-Out / Collage** prompts for Google Flow, and renders/publishes both **16:9 YouTube** and **9:16 YouTube Shorts**.

## Local Web Studio (Recommended)

Double-click `run_studio.bat` or run:

```powershell
.\.venv\Scripts\python -m pipeline ui
```

Then open `http://127.0.0.1:8765` in your browser for **Paper Philosophy Studio** (Transcript Bank, Script Editor, Fact-Check Viewer, Free TTS Player, Google Flow Drag-and-Drop Visual Board, 16:9 + 9:16 Video Previews, and Brand Studio).

## Quick Start (CLI)

```powershell
# 1. Verify tools, paper-grain overlay, and Gemini API auth
.\.venv\Scripts\python -m pipeline check

# 2. Mirror @philosophyminis into bank/transcript_bank.db (use --cookies cookies.txt if TikTok throttles)
.\.venv\Scripts\python -m pipeline bank sync --handle @philosophyminis --limit 10
.\.venv\Scripts\python -m pipeline bank list

# 3. Paraphrase + invent new hook + expand into ~1,250-word 8-min storyboard
.\.venv\Scripts\python -m pipeline expand <VIDEO_ID> --slug stoic-control

# 4. Fact-check claims & historical quote attributions
.\.venv\Scripts\python -m pipeline factcheck stoic-control

# 5. Generate free TTS voiceover (Gemini 3.8 Flash TTS with automatic edge-tts fallback)
.\.venv\Scripts\python -m pipeline tts stoic-control --provider gemini

# 6. Compile locked Paper Cut-Out Google Flow shot sheet & CSV
.\.venv\Scripts\python -m pipeline flow-pack stoic-control
# Drop generated files (B01_video.mp4, B02_still.png, ...) into projects/stoic-control/05_visuals/
.\.venv\Scripts\python -m pipeline validate-visuals stoic-control

# 7. Assemble 16:9 essay + 9:16 captioned Short (use --preview-placeholders to preview pacing early)
.\.venv\Scripts\python -m pipeline assemble stoic-control

# 8. Generate metadata & upload as PRIVATE (pass --dry-run to skip upload)
.\.venv\Scripts\python -m pipeline publish stoic-control --dry-run
```

## Visual Consistency Kit (`brand/`)
- `brand/style_bible.yaml`: Locked palette, Paper Sage narrator cutout, medium prefix, Veo tabletop motion rules, and negative constraints.
- `brand/ingredients/README.md`: Guide for the 4 reusable Google Flow Ingredients.
- `brand/overlays/paper_grain.png`: Seamless paper texture overlay blended across every rendered video segment.
- `brand/asset_library/`: Reusable tagged Flow stills/clips auto-matched across future videos via `register-asset`.
