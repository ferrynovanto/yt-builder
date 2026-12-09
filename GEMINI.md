# Paper Philosophy — Antigravity Workspace Rules

## 1. Locked Tech Stack
- Stay strictly on the existing Python (`.\.venv`), FFmpeg, and HyperFrames pipeline in `src/pipeline/`.
- Do NOT introduce Remotion, Next.js, or manual NLE (DaVinci Resolve / Kdenlive) assembly steps.
- Preserve backward compatibility with `projects/<slug>/pipeline.json` (use `schema_version`, optional new fields with defaults, and a migration helper).

## 2. Autonomous AI Decision Policy
- Do NOT build manual human-approval UI gates in `app.py` for hooks, scripts, or visual plans.
- The AI pipeline autonomously generates, scores, and selects the winning hook, script structure, and visual shot plan.
- Enforce quality via silent programmatic hard-fail checks and log all candidates, scores, and patches to `pipeline.json`.

## 3. Brand & Editorial Invariants
- Palette: Cream `#F3EBDD`, Charcoal `#2B2B2B`, Terracotta `#C4684A`, Sage `#8FA88A`, Ochre `#D4A23C`.
- Typography: Playfair Display or Lora (serif) for all headings, chapter cards, and editorial callouts.
- Long-form (`16:9`): NEVER burn in word-by-word karaoke captions. On-screen text is restricted to numbered chapter cards (`01 · THE WARNING`), dates, thinker names, and stats. Target length: 8–11 minutes (zero padding).
- Short-form (`9:16`): 3 distinct standalone Shorts per long episode (`paradox`, `experiment`, `habit`), 30–40s each, frame-1 hook with zero fade-in and zero leading silence, verified claims only, paper-styled kinetic captions allowed.
- Hard text ban: Never render internal beat roles (`STORY`, `BODY`, `TOOL`, `ENDING`, `TBD`) as standalone/leading draft labels.
- Spoken vs. display text: Preserve em-dashes and normalize numbers/dates/units in `spoken_text`; scrub em-dashes only in `display_text` and captions.

## 4. Audio & TTS Rules
- Default `tts_granularity = "chapter"` to protect daily TTS quotas (optional `"scene"` mode); degrade through the fallback model chain rather than hard-failing.
- Use `faster-whisper` per chapter WAV for word-level alignment (with 95% word-coverage check and proportional fallback), snap 400ms inter-scene cuts to lowest-energy frames (±80ms) with 15–20ms fades, and finish with two-pass FFmpeg `loudnorm` (`-14 LUFS`, `48 kHz`).

## 5. Visual Track Budget & Pacing Rules
- Every shot in `flow_shots.json` must declare a track:
  - `flow_hero`: Max 8–10 per episode (Google Flow Veo clips for hook & key turning points).
  - `cutout_still`: Reusable/layered transparent PNGs (`rembg`) with subtle 2–4% camera push or stepped 8–12fps stop-motion jitter.
  - `data_card`: Programmatic HyperFrames HTML/CSS/SVG components for charts, line tests, stats, and quotes (never ask Flow to generate exact data diagrams).
- No shot may hold statically for more than 6.0 seconds without a sub-beat, motion shift, or callout.

## 6. Render Safety & Performance Rules
- Always override `TEMP` and `TMP` to `D:\AI Projects\Youtube\.tmp` in all FFmpeg and HyperFrames subprocesses. Never spill temp buffers onto `C:`.
- Use Hybrid Rendering: HyperFrames (`--workers 1 --fps 24`) ONLY for `data_card` clips; parallel FFmpeg + content-hash shot caching + GPU encoding (`h264_nvenc`/`qsv`/`amf` fallback `libx264`) + `-c copy` concatenation for full assembly.
- Keep `publish.py` defaulting to `--dry-run` (metadata + 3 thumbnail variants generated, manual YouTube Studio upload for native A/B testing).