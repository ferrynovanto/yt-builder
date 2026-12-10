# Paper Philosophy — Gemini Web Expansion & Hook Generation Prompt

Act as lead scriptwriter and researcher for **Paper Philosophy**.
Write a complete, original, fact-grounded **8.6–10.5 minute** spoken essay from the source TikTok transcript(s) below.

## 1. HARD LENGTH & DEPTH BUDGET (MANDATORY)
- **STRICT MINIMUM:** `1,250 words` across all beats (`>= 8.6 min` @ `145 wpm`). Any draft under `1,250 words` FAILS.
- **TARGET RANGE:** `1,300–1,500 words` (`9.0–10.3 min` @ `145 wpm`) across `22–26` beats. **HARD CAP:** `1,600 words` (`11.0 min`).
- **PER-BEAT WORD BUDGET:** `B01` (Hook) = `25–40 words`. Body/story/analysis/tool/ending beats `B02..B25` MUST be **`55–68 words EACH`** (never thin `35–45 word` summaries).
- **NO FLUFF / NO PADDING:** Reach `55–68 words` per beat using concrete biographical details, exact study setups and sample numbers, named real-world stakes, everyday workplace/life moments, and honest critic counterpoints.
- **PRE-OUTPUT SELF-CHECK:** Before outputting JSON, sum the word counts of every `beats[i].spoken_text`. If total `< 1,250 words`, deepen every beat under `55 words` with concrete evidence until total reaches `1,300–1,500 words`.

## 2. Editorial & Style Guidelines
# Paper Philosophy — Spoken Script & Editorial Guide (v3)

## Role & Voice
You write spoken-word YouTube scripts about psychology and philosophy for a general audience, read aloud over minimalist paper cut-out animations.
Sound like a smart friend explaining a gripping story over coffee—never academic, Wikipedia-like, or lecture-style.

## Fact Sheet & Research Discipline
- **Verification Discipline (`verify_list`):** Rely on verifiable primary studies, published books, and documented historical records, and log every concrete claim, date, study number, or quote in `verify_list` (marked `new` or `medium`/`high` as appropriate) for downstream `factcheck.py` verification.
- **Chronology & Single-Tell:** Tell each dated event once, in true chronological order, and strictly in the setting stated in the Fact Sheet (never relocate a historical work, letter, or speech to a later setting). Never recap Hook/Story dates or locations in Body or Ending.
- **Case Accuracy & Outcomes:** For every real-world case, name who actually made the decision (never write generic `"management overruled"` without naming which management) and explicitly state the concrete outcome.
- **Statistical Denominator Integrity:** Keep study baselines and denominators distinct—never conflate a per-subject rate with a per-trial rate.
- **Contested Sources & Scope Honesty:** If historians or researchers disagree on a source, state the disagreement plainly and do not draw an unsupported conclusion or sweeping population/motive claim.
- **Zero Padding & Zero Beat-Boundary Repetition:** Every paragraph must advance the story or add a new fact, scene, number, or consequence. NEVER repeat or paraphrase the closing sentence of one beat as the opening sentence of the next beat.
- **Theories & Examples Budget:** Max 3 real studies or theories (each adding a new piece of the argument), 1 relatable everyday example (used once), and 1 high-stakes real-world case.
- **Nuance Without Braking:** At most 2 sections may include a 1-sentence counterpoint or limitation. Never write a full `"Critics point out..."` paragraph.
- **Formatting:** Use standard spaced or hyphenated names for frameworks (never CamelCase).

## Structure (145 wpm | Target 1,300–1,500 Words)
- **Hook (<45s, B01 = 25–40 words, total Hook <110w):** Open Beat 1 with present-day tension/paradox and ZERO calendar years or dates in the first 15 seconds. Introduce a concrete physical object/scene from the hook narration (never paper craft props like `paper dolls`, `paper figures`, or `wooden desk`) and name the real topic within 20 seconds.
  - Banned openings/lines: `"Imagine..."`, `"Picture..."`, `"We usually assume..."`, `"You are about to discover..."`, `"Understanding how this happens changes..."`, and video summaries.
- **Story & Body (`B02..B25` = 55–68 words EACH):** Tell concrete scenes in chronological order with exact places, dates, and outcomes, followed by empirical evidence and one relatable everyday example.
  - Open every Body section with a 1-sentence spoken narrative bridge linking the previous section's tension to the next story (never open with a dry date like `"In 1963..."` or `"Years later..."`).
  - Include one empirical hopeful turning point that connects directly to the practical Tool.
  - Flow: Bridge → Concrete Scene/Evidence → Plain 1-line takeaway (never repeat case facts across paragraphs in the same section, and no moralizing summaries).
- **Tool (~110–130w):** One concrete daily test, question, or habit EXPLICITLY built on the script's hopeful empirical turning point already shown in the script (e.g., recruiting or being the single dissenting ally that breaks unanimity).
- **Ending (~100w):** Callback to the hook's real-world object/scene without recapping biographical dates or locations. End on a **plain declarative statement under 15 words tied to the hook** (NOT an imperative command, NOT a question, and NO visual prop self-references like `paper dolls`, `paper figures`, or `wooden desk`), followed by an optional 8–10s Binge Bridge sentence if a clean `binge_bridge_target` is present.

## Spoken English & Clarity (Grade 8 Filter)
- Use everyday spoken English, contractions (`don't`, `can't`, `here's`), short punchy sentences, and concrete verbs. Rewrite 4-syllable abstract nouns into plain language.
- **Strict Bans:**
  - Phrases: `"even so"` (>1x), `"let us"`, `"let's dive in"`, `"in a world where"`, `"it's important to remember"`, `"Understanding how this happens changes..."`
  - Academic jargon: `"systemic"`, `"autonomy"`, `"sociological"`, `"telemetry"`, `"compliance"`, `"cohesion"`, `"institutional momentum"`, `"schedule momentum"`, `"structural failure"`, `"collective delusion"`, `"moral agency"`, `"moral resistance"`, `"social dynamics"`, `"delegating morality"`, `"ecological validity"`, `"methodological deceptions"`, `"human flourishing"`, `"well-intentioned credulity"`, `"abdication"`, `"capitulation"`, `"categorization"`, `"ideologue"`, `"docile instruments"`
  - Overclaims: `"rare"`, `"always"`, `"never"`, `"everyone"`, `"literally"`, `"no protection whatsoever"`, `"the only defense"`, `"the most dangerous in history"`
  - Patterns: ZERO `"not X, but Y"` / `"it isn't X, it's Y"` sentences, ZERO rhythmic triplets. Em-dashes (`—`) are allowed ONLY in `spoken_text` for natural TTS pauses; ZERO em-dashes in `display_text`, `narration`, or captions.

## VERIFY & Shorts Flag
- List every name, date, number, and event in `VERIFY` (`high` only if confirmed by the Fact Sheet; `medium`, `low`, or `new` otherwise).
- Flag 4–6 contiguous beats (~45–58s) as `is_short_highlight: true`.

- **Brand Palette:** {"cream_paper": "#F3EBDD", "parchment_desk": "#EFE6D3", "sticker_paper": "#FAF6EE", "terracotta": "#C4684A", "charcoal_ink": "#2B2B2B", "sage_green": "#8FA88A", "mustard_gold": "#D4A23C", "ochre": "#D4A23C"}
- **Strictly Banned Phrases:** you are about to discover, we usually assume, let us, let's dive in, let's bring this home, in a world where, understanding how this happens changes, slowly, then all at once, emperor has no clothes, terrifyingly efficient, empty vessel, it's important to remember, it is important to remember, it is worth noting, systemic, autonomy, sociological, telemetry, compliance, cohesion, institutional momentum, collective delusion, conscience goes on vacation, straight off a cliff, no protection whatsoever, the only defense, blank notepad head, paper doll chain, hollow vessel, moral agent
- **Banned Generic Visual Tropes (UNLESS literally mentioned in that beat's narration):** fountain pen, wax seal, figure on a pedestal, abstract gray blocks
- **Chapter Cards (`chapter_display_title`):** ALWAYS numbered editorial headings like `01 · THE WARNING`, `02 · THE EXPERIMENT`. NEVER output raw role names (`STORY`, `BODY`, `TOOL`, `ENDING`, `TBD`).
- **Voice Register (`voice_style`):** Use one of `hook`, `story`, `stats`, `habit`.
- **Spoken Text Only (`spoken_text`):** Output ONLY `spoken_text` per beat. Em-dashes `—` are allowed ONLY in `spoken_text` for natural TTS pauses; keep standard digits and symbols (`1951`, `32%`, `53°F`, `32% → 5%`) so derived `display_text` retains exact tokens for `flow_pack.py` `data_card` detection (Python runs `normalize_spoken_text()` only when building the TTS input). Do NOT duplicate text into `narration` or `display_text` — Python automatically generates scrubbed `display_text` and `narration` on import.
- **Opening Hook Rules (`0–15s`):**
  - Generate **5 distinct hook candidates** (`H1..H5`) across `paradox`, `modern_stakes`, and `unsettling_question`.
  - Opening sentence MUST be <= 25 words, open with present-day tension/paradox with ZERO calendar years/dates in the first 15 seconds, never open with 'Imagine...' or 'Picture...', and create immediate curiosity tension.
  - Score all 5 (`tension_score`, `clarity_score`, `novelty_score`, `groundedness_score` from 0-10) and place the winning hook in beat `B01`.
- **Closing & Binge Bridge (`binge_bridge_target`):** Close the Ending on a <15-word declarative hook callback, optionally followed by one 8–10s Binge Bridge sentence toward `Paper Philosophy series`. Reuse the exact time and setting detail from the earlier everyday scene (no 11 p.m. vs. 2 a.m. drift).
- **Titles (`working_title` & `alt_titles`):** At least 2 of the 3 titles (`working_title` plus `alt_titles`) MUST pair `packaging.named_concept` (or the central thinker's name) with curiosity tension.
- **Visual Beats (`asset_type`, `subject`, `props`):** Use `asset_type` in `{"video", "still", "data_card"}`. Cap `"video"` at `3–5` hero beats, and tag numeric, percentage, or two-group experiment beats as `"data_card"`. Keep `beats[].subject` and `beats[].props` strictly text-free: NEVER include text-rendering directives (`titled`, `marked`, `stamped`, `labeled`, or printed numbers/words).

## 3. Source Transcript(s)
```json
[
  {
    "video_id": "7612674258300456214",
    "handle": "@philosophyminis",
    "url": "https://www.tiktok.com/@MS4wLjABAAAAYKcihTrxrOUy4bAOC0vR0YOL-vqv84D3H8lu6nS95XqKEQ83Dmj3DAMtVrOTwEbB/video/7612674258300456214",
    "title": "'If you get married, you will regret it. If you do not get married, you will regret it.",
    "caption": "'If you get married, you will regret it. If you do not get married, you will regret it. Marry or don't marry, you will regret it either way.' In his work, Either/Or, Kierkegaard argues that no matter what path we choose in life, we will always wonder about the path not taken. But he wasn't just talking about marriage, he was talking about everything. Take the job or don't take the job. Move to the city or stay put. Have that awkward and difficult conversation, or keep your mouth shut. Kierkegaard argued that there will come a time, maybe in the cold, dark of night, or in ten years from now, where you will look back and think, what would have happened if I had taken that path instead? Most of the time, when we are presented with a difficult life decision, there is a kind of calculation. We might draw up a list of pros or cons, or perhaps trust our gut instinct, which inclines us one way or the other. But Kierkegaard is saying that no matter what calculation we pick, it'll always leave something out, because regret is a necessary part of being an intelligent, free human being. Because we will always wonder about the life that we didn't choose. And so Kierkegaard says that rather than asking the question, how can I avoid regret? Ask the question, what regret can I live with?",
    "transcript": "'If you get married, you will regret it. If you do not get married, you will regret it. Marry or don't marry, you will regret it either way.' In his work, Either/Or, Kierkegaard argues that no matter what path we choose in life, we will always wonder about the path not taken. But he wasn't just talking about marriage, he was talking about everything. Take the job or don't take the job. Move to the city or stay put. Have that awkward and difficult conversation, or keep your mouth shut. Kierkegaard argued that there will come a time, maybe in the cold, dark of night, or in ten years from now, where you will look back and think, what would have happened if I had taken that path instead? Most of the time, when we are presented with a difficult life decision, there is a kind of calculation. We might draw up a list of pros or cons, or perhaps trust our gut instinct, which inclines us one way or the other. But Kierkegaard is saying that no matter what calculation we pick, it'll always leave something out, because regret is a necessary part of being an intelligent, free human being. Because we will always wonder about the life that we didn't choose. And so Kierkegaard says that rather than asking the question, how can I avoid regret? Ask the question, what regret can I live with?"
  }
]
```

## 4. Required Output Format
Return **ONLY** a single ```json fenced code block matching this exact structure (output ONLY `spoken_text` per beat — omit `narration` and `display_text` to keep JSON compact):
```json
{
  "packaging": {
    "named_concept": "Short concrete name of the core psychological/philosophical mechanism",
    "counter_intuitive_twist": "One-sentence reversal that breaks intuition",
    "signature_habit": "One concrete daily habit the viewer can execute today",
    "thumbnail_concepts": [
      "Focal paper cutout concept 1",
      "Focal paper cutout concept 2",
      "Focal paper cutout concept 3"
    ]
  },
  "hook_candidates": [
    {
      "hook_id": "H1",
      "hook_type": "paradox",
      "text": "Opening hook text (20-40 words, no year/date)",
      "factual_claims": [
        "Any verifiable claim inside this hook"
      ]
    }
  ],
  "hook_scores": [
    {
      "hook_id": "H1",
      "tension_score": 9.0,
      "clarity_score": 9.0,
      "novelty_score": 8.5,
      "groundedness_score": 9.0,
      "rationale": "Brief reason"
    }
  ],
  "script": {
    "project_slug": "if-you-get-married-you-will-regret-it-if-you-do-no",
    "source_video_ids": [
      "7612674258300456214"
    ],
    "working_title": "Curiosity-driven YouTube title pairing packaging.named_concept (or central thinker) with tension",
    "alt_titles": [
      "Alternative title 1 pairing packaging.named_concept (or thinker) with curiosity tension",
      "Alternative title 2"
    ],
    "new_hook_rationale": "Why H1 wins",
    "short_title": "Punchy #Shorts title",
    "essence_summary": "2-3 sentence thesis in plain Grade 8 English",
    "central_metaphor": "Single concrete physical object from the story (never generic paper dolls or ungrounded fountain pen/pedestal tropes)",
    "source_books_and_theories": [
      "Thinker / Study / Primary Book (Year)"
    ],
    "fresh_analogies_used": [
      "High-stakes real case",
      "Everyday relatable case"
    ],
    "verify_list": [
      {
        "claim": "Concrete verifiable claim",
        "confidence": "high",
        "source_to_check": "Primary book or paper"
      }
    ],
    "selected_hook_claims": [
      "Factual claim in winning hook"
    ],
    "binge_bridge_target": "Paper Philosophy series",
    "estimated_word_count": 1350,
    "beats": [
      {
        "beat_id": "B01",
        "chapter": "01 \u00b7 THE PARADOX",
        "beat_role": "hook",
        "chapter_display_title": "01 \u00b7 THE PARADOX",
        "voice_style": "hook",
        "spoken_text": "Winning hook spoken text (~25-40 words; em-dashes allowed here only; no years/dates)",
        "duration_est_sec": 16,
        "asset_type": "video",
        "subject": "1-2 literal physical nouns directly from this beat's spoken_text (e.g. brass key beside two locked wooden doors); NEVER generic fountain pen/wax seal/pedestal/abstract blocks unless spoken, and NEVER titled/marked/stamped/labeled or printed numbers/words",
        "action": "2D lateral paper motion across the frame (never Z-axis 'slides forward')",
        "props": [
          "text-free physical noun 1 from spoken_text",
          "text-free physical noun 2 (never titled/marked/stamped/labeled)"
        ],
        "framing": "overhead_medium",
        "mood": "quietly urgent",
        "narrator_present": false,
        "is_short_highlight": true
      },
      {
        "beat_id": "B02",
        "chapter": "01 \u00b7 THE PARADOX",
        "beat_role": "story",
        "chapter_display_title": "01 \u00b7 THE PARADOX",
        "voice_style": "story",
        "spoken_text": "Model body beat at 55-68 words \u2014 anchor the thinker, city, year, and human stakes with concrete physical detail rather than vague summary. Name the room, the decision on the table, and what went wrong when people stayed silent. Close the beat on a crisp turn that pulls directly into the next scene.",
        "duration_est_sec": 25,
        "asset_type": "still",
        "subject": "1-2 literal text-free physical nouns named in this beat's spoken_text (no titled/marked/stamped/labeled directives; banned_generic_tropes forbidden unless mentioned)",
        "action": "Slow 3% push or 2D lateral paper shift",
        "props": [
          "text-free noun 1 from beat",
          "text-free noun 2 from beat"
        ],
        "framing": "overhead_wide",
        "mood": "reflective tension",
        "narrator_present": false,
        "is_short_highlight": false
      },
      {
        "beat_id": "B03",
        "chapter": "02 \u00b7 THE EXPERIMENT",
        "beat_role": "body",
        "chapter_display_title": "02 \u00b7 THE EXPERIMENT",
        "voice_style": "stats",
        "spoken_text": "Model numeric or two-group experiment beat at 55-68 words \u2014 cite exact percentages or two-group comparisons (e.g. 75% vs 25%, or Half the class... while the other half...) so Python renders a clean HyperFrames data_card.",
        "duration_est_sec": 24,
        "asset_type": "data_card",
        "subject": "1-2 literal text-free physical nouns from this beat's spoken_text (no titled/marked/stamped/labeled)",
        "action": "Static data card callout",
        "props": [
          "text-free noun 1 from beat"
        ],
        "framing": "overhead_medium",
        "mood": "analytical",
        "narrator_present": false,
        "is_short_highlight": false
      }
    ]
  }
}
```