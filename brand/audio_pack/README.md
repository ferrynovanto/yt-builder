# Brand Audio Pack (`brand/audio_pack/`)

Drop royalty-free background music and paper foley SFX here so `assemble` automatically adds channel-wide polish:

- **Background Music:** Place one or more `.mp3` / `.wav` tracks in `brand/audio_pack/music/` (e.g., `ambient_piano.mp3`). The assembler automatically picks the first track, loops it gently to match video length, and ducks it to `-20 dB` underneath the narration.
- **Paper Foley SFX (Optional):** Place short `.wav` / `.mp3` clips in `brand/audio_pack/sfx/` (e.g., `paper_tear.wav`, `page_flip.wav`, `scissors_snip.wav`).

*Tip:* You also have `Lyria Realtime` quota in `available_models_and_quotas.md` if you want to generate original ambient background loops later.
