"""Unit and local end-to-end smoke tests for the pipeline."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from pipeline.assemble import assemble_project
from pipeline.bank import add_manual_transcript, get_video, list_bank, search_bank, update_video_status
from pipeline.config import load_style_bible, project_dir
from pipeline.expand import ExpandedScript, VisualBeat, write_script_outputs
from pipeline.flow_pack import compile_beat_prompt, generate_flow_pack
from pipeline.media import probe_dimensions, probe_duration
from pipeline.tts import generate_voiceover, synthesize_edge_clip


def test_prompt_compiler_determinism_and_brand_tokens():
    from pipeline.flow_pack import (
        BACKGROUND_TAIL,
        MOTION_PREFIX,
        MOTION_TAIL_ROTATE,
        MOTION_TAIL_TRANSLATE,
        STYLE_SUFFIX,
        motion_prompt,
    )

    style = load_style_bible()
    beat_still = {
        "beat_id": "B01",
        "chapter": "Hook",
        "narration": "A crowd pressures one quiet speaker at a table.",
        "duration_est_sec": 15,
        "asset_type": "still",
        "subject": "An hourglass resting on an open study book",
        "action": "Hourglass rotates gently across the center line",
        "props": ["hourglass", "study book"],
        "framing": "Medium",
        "mood": "calm",
        "narrator_present": True,
        "is_short_highlight": True,
    }
    res1 = compile_beat_prompt(beat_still, style)
    res2 = compile_beat_prompt(beat_still, style)
    assert res1 == res2
    assert res1["target_filename"] == "B01_still.png"
    assert "NarratorSilhouetteReference" not in res1["ingredients"]  # off unless reference image attached
    assert res1["still_prompt"].startswith("Overhead medium shot of ")
    assert res1["still_prompt"].endswith(f"{BACKGROUND_TAIL} {STYLE_SUFFIX}")
    assert "rotates" not in res1["still_prompt"].lower()  # STILL must stay frozen, not copy action
    assert "arranged cleanly at center" in res1["still_prompt"]
    assert res1["accent"] == "terracotta"
    assert "cream, terracotta, charcoal, sage green and mustard" not in res1["still_prompt"]
    assert "#" not in res1["still_prompt"]
    assert res1["animate_prompt"] == "no"

    res_prison = compile_beat_prompt({**beat_still, "narration": "Locked behind prison bars by authority", "subject": "Iron prison gate"}, style)
    assert res_prison["accent"] == "charcoal"
    res_ending = compile_beat_prompt({**beat_still, "chapter": "Ending", "narration": "One ally breaks silence."}, style)
    assert res_ending["accent"] == "sage green"

    res_ref = compile_beat_prompt(beat_still, style, attach_reference_image=True)
    assert "NarratorSilhouetteReference" in res_ref["ingredients"]

    beat_video = {**beat_still, "beat_id": "B02", "asset_type": "video", "narrator_present": False}
    res_vid = compile_beat_prompt(beat_video, style)
    assert res_vid["target_filename"] == "B02_video.mp4"
    assert res_vid["animate_prompt"].startswith(MOTION_PREFIX)
    assert MOTION_TAIL_ROTATE in res_vid["animate_prompt"]
    assert "12fps" not in res_vid["prompt"]

    # Verify translate/rotate physics and plain v3 motion verbs (no 'glides')
    m_trans = motion_prompt("The charcoal bar slides gently across center", motion_type="translate")
    assert MOTION_TAIL_TRANSLATE in m_trans
    assert "slides" in m_trans.lower() and "glides" not in m_trans.lower()

    m_rot = motion_prompt("The brass needle pivots toward north", motion_type="rotate")
    assert MOTION_TAIL_ROTATE in m_rot
    assert "pivots" not in m_rot.lower() and "turns" in m_rot.lower()


def test_transcript_bank_crud_and_search(tmp_path: Path):
    db_path = tmp_path / "test_bank.db"
    add_manual_transcript(
        video_id="tt_001",
        title="Marcus Aurelius on Morning Resistance",
        transcript="At dawn, when you have trouble getting out of bed, remember you are meant to act as a human being.",
        use_embeddings=False,
        db_path=db_path,
    )
    add_manual_transcript(
        video_id="tt_002",
        title="Camus and the Absurd",
        transcript="The absurd arises from the confrontation between human need and the silent universe.",
        use_embeddings=False,
        db_path=db_path,
    )
    # Dedup / upsert check
    add_manual_transcript(
        video_id="tt_001",
        title="Marcus Aurelius on Morning Resistance (Updated)",
        transcript="At dawn, remember your duty as a human being.",
        use_embeddings=False,
        db_path=db_path,
    )

    rows = list_bank(db_path=db_path)
    assert len(rows) == 2
    row = get_video("tt_001", db_path=db_path)
    assert row is not None
    assert "Updated" in row["title"]

    update_video_status("tt_001", "expanded", db_path=db_path)
    assert get_video("tt_001", db_path=db_path)["status"] == "expanded"

    hits = search_bank("absurd", use_embeddings=False, db_path=db_path)
    assert len(hits) == 1
    assert hits[0]["video_id"] == "tt_002"


def test_edge_tts_and_ffmpeg_assemble_e2e(tmp_path: Path):
    # Test single edge-tts clip synthesis
    sample_wav = tmp_path / "sample.wav"
    dur = synthesize_edge_clip("Philosophy begins in wonder.", sample_wav)
    assert sample_wav.exists()
    assert dur > 0.5

    # Build a tiny 3-beat mock project in projects/_pytest_smoke and run flow-pack + edge tts + assemble
    slug = "_pytest_smoke"
    pdir = project_dir(slug)
    beats = [
        VisualBeat(
            beat_id="B01",
            chapter="Chapter 1 — Hook",
            narration="Why do we suffer more in imagination than in reality?",
            duration_est_sec=10,
            asset_type="video",
            subject="Paper cutout mind maze with tiny clock gears",
            action="Gears turning slowly while paper clouds drift",
            props=["clock gears", "paper clouds"],
            framing="overhead_medium",
            mood="curious",
            narrator_present=True,
            is_short_highlight=True,
        ),
        VisualBeat(
            beat_id="B02",
            chapter="Chapter 1 — Hook",
            narration="Seneca wrote those words nearly two thousand years ago.",
            duration_est_sec=10,
            asset_type="still",
            subject="Vintage parchment scroll with Seneca quill cutout",
            action="Static tabletop composition",
            props=["parchment scroll", "ink bottle"],
            framing="closeup_cutout",
            mood="reflective",
            narrator_present=False,
            is_short_highlight=True,
        ),
        VisualBeat(
            beat_id="B03",
            chapter="Chapter 2 — Synthesis",
            narration="Separating present fact from imagined catastrophe restores calm.",
            duration_est_sec=10,
            asset_type="still",
            subject="Balanced brass scale holding paper sun and storm cloud",
            action="Static tabletop composition",
            props=["brass scale", "paper sun"],
            framing="overhead_wide",
            mood="calm",
            narrator_present=True,
            is_short_highlight=False,
        ),
    ]
    script = ExpandedScript(
        project_slug=slug,
        source_video_ids=["tt_001"],
        working_title="Why Seneca Said Imagination Hurts More Than Reality",
        alt_titles=["Seneca's Cure for Overthinking", "Stoic Mental Clarity"],
        new_hook_rationale="Opens with Seneca's central paradox.",
        short_title="Seneca on Overthinking #Shorts",
        estimated_word_count=sum(len(b.narration.split()) for b in beats),
        beats=beats,
    )
    write_script_outputs(pdir / "02_script", script, prefix="script")

    sheet = generate_flow_pack(slug, use_llm=False)
    assert sheet.exists()
    assert (pdir / "05_visuals" / "flow_prompts.csv").exists()

    tts_res = generate_voiceover(slug, provider="edge")
    assert tts_res["provider"] == "edge"
    assert (pdir / "04_audio" / "narration.wav").exists()
    assert (pdir / "04_audio" / "short_subtitles.srt").exists()

    asm_res = assemble_project(slug, preview_placeholders=True)
    main_mp4 = Path(asm_res["final_16x9"])
    short_mp4 = Path(asm_res["short_9x16"])
    assert main_mp4.exists()
    assert short_mp4.exists()
    assert probe_dimensions(main_mp4) == (1920, 1080)
    assert probe_dimensions(short_mp4) == (1080, 1920)
    assert probe_duration(main_mp4) > 3.0
    assert probe_duration(short_mp4) > 2.0


def test_profile_target_and_description_fast_path(monkeypatch, tmp_path: Path):
    from pipeline import bank as bank_mod

    handle, target = bank_mod.build_profile_target("@philosophyminis")
    assert handle == "@philosophyminis"
    assert target.startswith("tiktokuser:")

    long_desc = " ".join(["philosophy"] * 95)
    fake_entries = [
        {
            "id": "fast_001",
            "title": "Test Stoic Essay",
            "description": long_desc,
            "webpage_url": "https://www.tiktok.com/@philosophyminis/video/fast_001",
            "upload_date": "20261129",
            "duration": 90,
            "view_count": 1000,
            "like_count": 100,
        }
    ]
    monkeypatch.setattr(bank_mod, "discover_profile_videos", lambda *a, **kw: fake_entries)

    db_path = tmp_path / "fast_bank.db"
    raw_dir = tmp_path / "raw"
    res = bank_mod.sync_account(
        handle="@philosophyminis",
        limit=1,
        transcriber="auto",
        db_path=db_path,
        raw_dir=raw_dir,
    )
    assert res["added"] == 1
    row = bank_mod.get_video("fast_001", db_path=db_path)
    assert row is not None
    assert row["transcriber"] == "tiktok_description"
    assert row["status"] == "transcribed"
    assert row["performance_score"] > 0
    assert (raw_dir / "fast_001" / "transcript.md").exists()

    # Re-sync with duplicate entry + updated views: must skip transcription and refresh stats
    fake_entries_2 = [
        {**fake_entries[0], "view_count": 50000, "like_count": 4000},
        {**fake_entries[0], "view_count": 50000, "like_count": 4000},  # intra-run duplicate
    ]
    monkeypatch.setattr(bank_mod, "discover_profile_videos", lambda *a, **kw: fake_entries_2)
    res2 = bank_mod.sync_account(
        handle="@philosophyminis",
        limit=2,
        transcriber="auto",
        db_path=db_path,
        raw_dir=raw_dir,
    )
    assert res2["added"] == 0
    assert res2["skipped"] == 1
    assert res2["refreshed_stats"] == 1
    refreshed = bank_mod.get_video("fast_001", db_path=db_path)
    assert refreshed["view_count"] == 50000


def test_pagination_facets_clusters_and_related(tmp_path: Path):
    import json
    from pipeline import bank as bank_mod

    db_path = tmp_path / "intel.db"
    conn = bank_mod.get_conn(db_path)
    rows = [
        ("v1", "Stoic Mornings", "Marcus Aurelius dawn duty", 200000, 15000, "Stoicism", "Concept Breakdown", "Calm", 8, ["stoicism", "morning", "duty"], ["Marcus Aurelius"], "Stoic Daily Habits"),
        ("v2", "Seneca on Time", "Seneca short life letter", 120000, 9000, "Stoicism", "Thinker Story", "Urgency", 9, ["stoicism", "time", "mortality"], ["Seneca", "Marcus Aurelius"], "Stoic Daily Habits"),
        ("v3", "Camus Absurd", "Sisyphus boulder meaning", 80000, 6000, "Existentialism", "Thought Experiment", "Awe", 10, ["absurd", "meaning"], ["Camus"], "Facing the Absurd"),
    ]
    for vid, title, txt, views, likes, cat, ctype, emo, anim, themes, thinkers, cluster in rows:
        bank_mod.upsert_video(
            conn,
            {
                "video_id": vid,
                "handle": "@philosophyminis",
                "url": f"https://tiktok.com/{vid}",
                "title": title,
                "caption": txt,
                "upload_date": "20261129",
                "duration_sec": 60.0,
                "view_count": views,
                "like_count": likes,
                "audio_path": "",
                "transcript": txt,
                "transcriber": "tiktok_description",
                "embedding_json": None,
                "status": "transcribed",
                "created_at": "2026-12-01T00:00:00Z",
                "updated_at": "2026-12-01T00:00:00Z",
            },
        )
        conn.execute(
            """UPDATE tiktok_videos SET category=?, content_type=?, emotion=?, animation_score=?,
               themes_json=?, thinkers_json=?, combo_cluster=?, enriched_at='2026-12-01' WHERE video_id=?""",
            (cat, ctype, emo, anim, json.dumps(themes), json.dumps(thinkers), cluster, vid),
        )
    conn.commit()
    conn.close()

    page1 = bank_mod.query_bank(sort_by="animation", page=1, page_size=2, db_path=db_path)
    assert page1["total"] == 3
    assert page1["total_pages"] == 2
    assert len(page1["items"]) == 2
    assert page1["items"][0]["video_id"] == "v3"  # anim=10

    facets = bank_mod.get_bank_facets(db_path=db_path)
    assert facets["counts"]["enriched"] == 3
    assert "Stoicism" in facets["categories"]

    clusters = bank_mod.get_combo_clusters(min_size=2, db_path=db_path)
    assert len(clusters) == 1
    assert clusters[0]["cluster"] == "Stoic Daily Habits"
    assert clusters[0]["count"] == 2

    related = bank_mod.find_related_videos("v1", top_k=2, db_path=db_path)
    assert related[0]["video_id"] == "v2"
    assert related[0]["similarity_score"] > 0.5


def test_expand_essence_isolation_and_originality_check(monkeypatch, tmp_path: Path):
    from pipeline import expand as expand_mod
    from pipeline import state as state_mod

    source_transcript = (
        "Imagine a woman called Maya who tells her partner Tom that it hurt her when he shared her secret at a dinner party. "
        "Tom denies it, attacks Maya for being too sensitive, and reverses victim and offender."
    )
    fake_source = {
        "video_id": "_essence_src_01",
        "handle": "@philosophyminis",
        "url": "https://tiktok.com/@philosophyminis/video/_essence_src_01",
        "title": "DARVO Manipulation",
        "caption": source_transcript,
        "transcript": source_transcript,
    }

    def _tmp_project_dir(slug: str) -> Path:
        d = tmp_path / "projects" / slug
        d.mkdir(parents=True, exist_ok=True)
        return d

    monkeypatch.setattr(expand_mod, "get_video", lambda vid: fake_source if vid == "_essence_src_01" else None)
    monkeypatch.setattr(expand_mod, "update_video_status", lambda *a, **kw: None)
    monkeypatch.setattr(expand_mod, "project_dir", _tmp_project_dir)
    monkeypatch.setattr(state_mod, "project_dir", _tmp_project_dir)
    monkeypatch.setattr(
        expand_mod,
        "lookup_books_and_theories",
        lambda terms, max_terms=6: [
            {
                "source": "openlibrary",
                "title": "Blind to Betrayal",
                "authors": "Jennifer Freyd, Pamela Birrell",
                "year": "2013",
                "url": "https://openlibrary.org/works/OL1699999W",
                "snippet": "Blind to Betrayal by Jennifer Freyd, Pamela Birrell (2013)",
            }
        ],
    )

    recorded_calls: list[dict] = []

    def _compliant_narration(idx: int) -> str:
        beats_copy = [
            "In 1997, Jennifer Freyd asked why smart people blame the messenger instead of facing a clear mistake right away? Pride drives people to protect reputation when caught off guard in public settings.",
            "Every time an awkward mistake surfaces at work, the instinct to deflect grows stronger than the urge to check records calmly.",
            "Office audits often expose small billing gaps that managers rush to pin on junior analysts instead of reading dates.",
            "Whistleblowers who stay late checking shipping invoices frequently get labeled overly sensitive before anyone opens the raw ledger.",
            "Senior leads sometimes bury embarrassing warehouse delays beneath complaints about tone, turning a routine delivery question into personal drama.",
            "Eyewitnesses begin doubting their own handwritten notes when four colleagues insist nothing unusual happened during Tuesday morning rounds.",
            "Board members skimming past red warning memos prefer blaming an anxious messenger rather than halting a profitable quarter early.",
            "Seminar teachers notice students hiding weak citations behind confident speeches whenever classmates reward certainty over honest curiosity.",
            "Neighbors pass along dramatic rumors across backyard fences without once checking original dates or asking the person involved directly.",
            "Surgical teams reviewing pre-op checklists aloud cut avoidable errors because junior nurses can pause the room without fear.",
            "Cockpit crews calling out altitude drift during final descent save lives only when captains listen without wounded ego.",
            "Cold-morning engineers measuring rubber seals on steel joints rely on hard numbers even when supervisors press for fast launches.",
            "Investigative reporters comparing archived court transcripts side by side catch quiet contradictions that polished press briefings try to smooth over.",
            "Trial jurors weighing timestamped camera footage against confident testimony learn how easily memory bends around social pressure.",
            "Corner grocers admitting pricing errors at the register keep loyal regulars far longer than defensive excuses ever could.",
            "Basketball coaches replaying fourth-quarter turnovers on Monday morning point straight at missed screens instead of blaming referees.",
            "Strict parents owning up to unfair curfews teach teenagers more about steady character than rigid lectures about respect.",
            "Public accountants flagging missing travel receipts inside municipal ledgers protect taxpayers when city officials would rather look away.",
            "Careful readers opening primary essays before sharing viral clips spot twisted quotes within thirty seconds of checking context.",
            "Steady friends build lasting trust by welcoming uncomfortable corrections early. Honest records outlast silent pride.",
        ]
        base = beats_copy[(idx - 1) % len(beats_copy)]
        extras = [
            "Real numbers settle arguments quickly.",
            "Small habits reshape daily judgment.",
            "Calm questions uncover hidden blind spots.",
            "Honest records outlast loud excuses.",
            "Clear timelines prevent costly confusion.",
            "Measured voices steady anxious rooms.",
            "Plain evidence beats clever spin.",
            "Written logs preserve exact truth.",
            "Direct answers earn lasting respect.",
            "Slowing down sharpens every choice.",
            "Shared standards guard against bias.",
            "Open review catches subtle flaws.",
            "Fresh eyes spot missing links.",
            "Grounded peers keep debates fair.",
            "Simple checks stop runaway errors.",
            "Patient listening defuses tense pride.",
            "Verified sources anchor sound reasoning.",
            "Quiet courage breaks silent denial.",
            "Fairness starts with owning mistakes.",
            "Plain facts still outlast pride.",
        ]
        filler_extra = f"Step {idx} notes how {extras[idx - 1]} " + " ".join(f"detail_{idx}_{k}" for k in range(1, 40))
        if idx == 20:
            return filler_extra + " " + base
        return base + " " + filler_extra

    def fake_generate_structured_with_fallback(
        models, system_instruction, prompt, schema_cls, stage="default", ctx=None, progress_pct=None
    ):
        if schema_cls in (expand_mod.HookCandidateBatch, expand_mod.HookJudgeBatch, expand_mod.ChapterTitlePatchList):
            raise RuntimeError("Mock skips hook/chapter helper")
        recorded_calls.append({"models": list(models), "prompt": prompt, "schema": schema_cls.__name__})
        if schema_cls is expand_mod.EssenceBrief:
            return (
                expand_mod.EssenceBrief(
                    core_philosophical_thesis="When confronted with wrongdoing, defensive actors deflect accountability by attacking the accuser's tone.",
                    key_concepts_and_thinkers=["Jennifer Freyd (1997)", "Accountability deflection"],
                    theories_and_source_books=["Betrayal Trauma Theory / Blind to Betrayal (Jennifer Freyd, 2013)"],
                    forbidden_source_examples=["Maya", "Tom", "shared her secret", "dinner party", "Jennifer Freyd"],
                    fresh_story_angles=[
                        "1997 clinical cases on betrayal trauma and institutional denial.",
                        "An everyday workplace manager blaming a junior analyst who spotted a billing error.",
                    ],
                    paper_collage_central_metaphor="A tipping brass balance scale shifting paper weights from a cracked ship onto a compass",
                ),
                models[0],
            )
        # First ExpandedScript draft intentionally has a flaw to verify Step 5 rewrite trigger
        script_calls = sum(1 for c in recorded_calls if c["schema"] == "ExpandedScript")
        if script_calls == 1:
            return (
                expand_mod.ExpandedScript(
                    project_slug="darvo-fresh-test",
                    source_video_ids=["_essence_src_01"],
                    working_title="Why Defensive Minds Flip the Blame",
                    alt_titles=["The Blame Flip"],
                    new_hook_rationale="Starts with counterintuitive truth.",
                    short_title="Blame Flip #Shorts",
                    essence_summary="Accountability deflection shifts scrutiny from the deed to the whistleblower.",
                    source_books_and_theories=["Betrayal Trauma Theory — Blind to Betrayal (Jennifer Freyd, 2013)"],
                    fresh_analogies_used=["Workplace manager blaming analyst"],
                    estimated_word_count=20,
                    beats=[
                        expand_mod.VisualBeat(
                            beat_id="B01",
                            chapter="Hook",
                            narration="Imagine an eighteenth-century shipwright whose hull leaks — let's dive in.",
                            duration_est_sec=15,
                            asset_type="video",
                            subject="Paper cut-out wooden ship hull in drydock",
                            action="Paper water droplets seeping",
                            props=["ship hull", "brass compass"],
                            framing="overhead_medium",
                            mood="tense",
                            narrator_present=True,
                            is_short_highlight=True,
                        )
                    ],
                ),
                models[0],
            )
        # Step 5 rewrite pass returns a fully compliant ~1,200w storyboard
        beats = [
            expand_mod.VisualBeat(
                beat_id=f"B{i:02d}",
                chapter="Hook" if i <= 2 else ("Ending" if i >= 19 else "Body 1 — Evidence"),
                narration=_compliant_narration(i),
                duration_est_sec=24,
                asset_type="video" if i in {1, 5, 10, 15, 20} else "still",
                subject="Tipping brass balance scale on cream paper",
                action="Brass arm tilts slightly",
                props=["brass scale", "paper weights"],
                framing="overhead_medium",
                mood="curious",
                narrator_present=(i in {1, 20}),
                is_short_highlight=(3 <= i <= 6),
            )
            for i in range(1, 21)
        ]
        return (
            expand_mod.ExpandedScript(
                project_slug="darvo-fresh-test",
                source_video_ids=["_essence_src_01"],
                working_title="Why Defensive Minds Flip the Blame",
                alt_titles=["The Blame Flip Psychology"],
                new_hook_rationale="Opens with a sharp everyday paradox inside 20 seconds.",
                short_title="The Blame Flip #Shorts",
                essence_summary="When confronted with harm, people flip blame onto the whistleblower.",
                central_metaphor="A tipping brass balance scale holding paper weights",
                source_books_and_theories=["Betrayal Trauma Theory / Blind to Betrayal (Jennifer Freyd, 2013)"],
                fresh_analogies_used=["Workplace billing audit denial"],
                verify_list=[
                    expand_mod.VerifyItem(
                        claim="Jennifer Freyd coined DARVO in 1997.",
                        confidence="high",
                        source_to_check="Freyd (1997), Journal of Aggression, Maltreatment & Trauma",
                    )
                ],
                estimated_word_count=sum(len(b.narration.split()) for b in beats),
                beats=beats,
            ),
            models[0],
        )

    monkeypatch.setattr(expand_mod, "generate_structured_with_fallback", fake_generate_structured_with_fallback)

    pdir, script = expand_mod.expand_from_bank(["_essence_src_01"], slug="darvo-fresh-test", auto_factcheck=False)
    assert len(recorded_calls) == 3
    assert [c["schema"] for c in recorded_calls] == ["EssenceBrief", "ExpandedScript", "ExpandedScript"]
    # Critical check: raw TikTok character names/prose must NOT be passed to Step B
    assert "Imagine a woman called Maya" not in recorded_calls[1]["prompt"]
    assert "forbidden_source_examples" in recorded_calls[1]["prompt"]
    assert "Blind to Betrayal" in recorded_calls[1]["prompt"]

    brief_file = pdir / "02_script" / "essence_brief.json"
    assert brief_file.exists()
    eb_data = json.loads(brief_file.read_text(encoding="utf-8"))
    # Real thinker accidentally placed in forbidden_source_examples must be stripped
    assert "Jennifer Freyd" not in eb_data["brief"]["forbidden_source_examples"]
    assert eb_data["verified_references"][0]["source"] == "openlibrary"
    assert eb_data["quality_audit"]["passed"] is True
    assert eb_data["quality_audit"]["em_dash_count"] == 0
    orig_data = eb_data["originality"]
    assert orig_data["passed"] is True
    assert orig_data["ngram_overlap_pct"] == 0.0
    assert orig_data["flagged_examples"] == []

    saved_script = json.loads((pdir / "02_script" / "script.json").read_text(encoding="utf-8"))
    assert "Blind to Betrayal" in saved_script["source_books_and_theories"][0]
    md_text = (pdir / "02_script" / "script.md").read_text(encoding="utf-8")
    assert "[00:00 -" in md_text
    assert "**[VISUAL — Paper Cut-Out]:**" in md_text
    assert "## VERIFY List" in md_text

    # Verify check_originality catches copied example/text
    copied_script = script.model_copy(deep=True)
    for b in copied_script.beats:
        b.narration = source_transcript
    bad_orig = expand_mod.check_originality(
        [source_transcript],
        expand_mod.EssenceBrief(
            core_philosophical_thesis="x",
            key_concepts_and_thinkers=[],
            forbidden_source_examples=["Maya", "shared her secret"],
            fresh_story_angles=["a", "b", "c"],
            paper_collage_central_metaphor="m",
        ),
        copied_script,
    )
    assert bad_orig["passed"] is False
    assert bad_orig["ngram_overlap_pct"] > 50.0
    assert "Maya" in bad_orig["flagged_examples"]


def test_model_fallback_chain_and_cooldown(monkeypatch):
    from pydantic import BaseModel
    from pipeline import gemini_client as gc
    from pipeline.progress import RunContext

    class DummyOut(BaseModel):
        value: str

    gc._UNAVAILABLE_UNTIL.clear()
    attempts: list[str] = []
    progress_events: list[tuple[int, str]] = []

    def fake_gen(model, system_instruction, prompt, schema_cls, stage="default", ctx=None):
        attempts.append(model)
        if model in {"gemini-4-hydrogen", "gemini-3.8-flash"}:
            raise RuntimeError(f"Error code: 503 - {{'error': {{'message': '{model} is currently experiencing high demand', 'code': 'service_unavailable'}}}}")
        return DummyOut(value=f"ok-from-{model}")

    monkeypatch.setattr(gc, "generate_structured", fake_gen)
    ctx = RunContext(on_progress=lambda pct, msg: progress_events.append((pct, msg)))

    res, used_model = gc.generate_structured_with_fallback(
        models=["gemini-4-hydrogen", "gemini-3.8-flash", "gemini-3.5-flash-lite"],
        system_instruction="sys",
        prompt="hi",
        schema_cls=DummyOut,
        ctx=ctx,
        progress_pct=55,
    )
    assert used_model == "gemini-3.5-flash-lite"
    assert res.value == "ok-from-gemini-3.5-flash-lite"
    assert attempts == ["gemini-4-hydrogen", "gemini-3.8-flash", "gemini-3.5-flash-lite"]
    assert any("switching to" in msg for _, msg in progress_events)

    # Next call should skip cooled-down 503 models immediately
    attempts.clear()
    res2, used2 = gc.generate_structured_with_fallback(
        models=["gemini-4-hydrogen", "gemini-3.8-flash", "gemini-3.5-flash-lite"],
        system_instruction="sys",
        prompt="hi again",
        schema_cls=DummyOut,
        ctx=ctx,
    )
    assert used2 == "gemini-3.5-flash-lite"
    assert attempts == ["gemini-3.5-flash-lite"]
    gc._UNAVAILABLE_UNTIL.clear()


def test_transient_503_short_cooldown_and_multi_round_recovery(monkeypatch):
    from pydantic import BaseModel
    from pipeline import gemini_client as gc
    from pipeline.progress import RunContext

    class DummyOut(BaseModel):
        value: str

    gc._UNAVAILABLE_UNTIL.clear()
    gc._QUOTA_UNAVAILABLE_UNTIL.clear()

    attempts: list[str] = []
    sleeps: list[float] = []
    calls_to_b = 0

    def fake_gen(model, system_instruction, prompt, schema_cls, stage="default", ctx=None):
        nonlocal calls_to_b
        attempts.append(model)
        if model == "gemini-4-hydrogen":
            raise RuntimeError("Error code: 429 - RESOURCE_EXHAUSTED quota exceeded")
        if model == "gemini-3.5-flash-lite":
            calls_to_b += 1
            if calls_to_b == 1:
                raise RuntimeError("Error code: 503 - service_unavailable high demand")
            return DummyOut(value="recovered-from-503")
        raise AssertionError(f"Unexpected model {model}")

    monkeypatch.setattr(gc, "generate_structured", fake_gen)
    ctx = RunContext()
    monkeypatch.setattr(ctx, "sleep", lambda s: sleeps.append(float(s)))

    try:
        res, used = gc.generate_structured_with_fallback(
            models=["gemini-4-hydrogen", "gemini-3.5-flash-lite"],
            system_instruction="sys",
            prompt="hi",
            schema_cls=DummyOut,
            ctx=ctx,
            progress_pct=40,
        )
        assert used == "gemini-3.5-flash-lite"
        assert res.value == "recovered-from-503"
        assert attempts == [
            "gemini-4-hydrogen",
            "gemini-3.5-flash-lite",
            "gemini-3.5-flash-lite",
        ]
        assert sleeps == [6.0]
        assert (
            gc._UNAVAILABLE_UNTIL["gemini-4-hydrogen"]
            > gc._UNAVAILABLE_UNTIL["gemini-3.5-flash-lite"] + 100.0
        )
    finally:
        gc._UNAVAILABLE_UNTIL.clear()
        gc._QUOTA_UNAVAILABLE_UNTIL.clear()


def test_simplify_json_schema_strips_fsm_constraints():
    from pipeline.expand import EssenceBrief, ExpandedScript
    from pipeline.gemini_client import _STRIP_SCHEMA_KEYS, _simplify_json_schema

    for model_cls in (EssenceBrief, ExpandedScript):
        raw = model_cls.model_json_schema()
        cleaned = _simplify_json_schema(raw)
        dumped = json.dumps(cleaned)
        for bad_key in ("minItems", "maxItems", "minimum", "maximum", '"title"', '"default"'):
            assert bad_key not in dumped
        assert "properties" in cleaned
        assert _STRIP_SCHEMA_KEYS  # sanity check


def test_web_sources_research_and_book_lookup(monkeypatch):
    import httpx
    from pipeline import web_sources as ws

    class FakeResponse:
        def __init__(self, status_code: int, payload: dict):
            self.status_code = status_code
            self._payload = payload

        def raise_for_status(self):
            if self.status_code >= 400:
                raise RuntimeError(f"HTTP {self.status_code}")

        def json(self):
            return self._payload

    def fake_get(self, url, params=None, **kwargs):
        url_str = str(url)
        if "en.wikipedia.org/w/api.php" in url_str:
            return FakeResponse(200, {"query": {"search": [{"title": "Dietrich Bonhoeffer", "snippet": "German <b>theologian</b>"}]}})
        if "en.wikipedia.org/api/rest_v1/page/summary" in url_str:
            return FakeResponse(
                200,
                {
                    "extract": "Dietrich Bonhoeffer was a German Lutheran pastor and theologian.",
                    "content_urls": {"desktop": {"page": "https://en.wikipedia.org/wiki/Dietrich_Bonhoeffer"}},
                },
            )
        if "en.wikiquote.org/w/api.php" in url_str:
            p = params or {}
            if p.get("list") == "search":
                return FakeResponse(200, {"query": {"search": [{"title": "Dietrich Bonhoeffer", "snippet": "Quotes"}]}})
            if p.get("prop") == "sections":
                return FakeResponse(200, {"parse": {"sections": [{"line": "Quotes"}, {"line": "Misattributed"}]}})
            return FakeResponse(200, {"query": {"pages": {"1": {"extract": "Stupidity is a more dangerous enemy of the good than malice."}}}})
        if "openlibrary.org/search.json" in url_str:
            return FakeResponse(
                200,
                {
                    "docs": [
                        {
                            "title": "Letters and Papers from Prison",
                            "author_name": ["Dietrich Bonhoeffer"],
                            "first_publish_year": 1951,
                            "key": "/works/OL12345W",
                        }
                    ]
                },
            )
        if "api.crossref.org/works" in url_str:
            return FakeResponse(
                200,
                {
                    "message": {
                        "items": [
                            {
                                "title": ["Betrayal Trauma Study"],
                                "author": [{"family": "Freyd"}],
                                "issued": {"date-parts": [[1997]]},
                                "DOI": "10.1000/test-doi",
                            }
                        ]
                    }
                },
            )
        return FakeResponse(404, {})

    monkeypatch.setattr(httpx.Client, "get", fake_get)

    quote_ev = ws.gather_claim_evidence("Dietrich Bonhoeffer said stupidity is more dangerous than evil", "quote_attribution")
    assert any(r["source"] == "wikipedia" and "wikipedia.org" in r["url"] for r in quote_ev)
    wq_hits = [r for r in quote_ev if r["source"] == "wikiquote"]
    assert wq_hits and wq_hits[0]["has_misattributed_section"] == "true"

    study_ev = ws.gather_claim_evidence("Jennifer Freyd 1997 betrayal study", "empirical_study")
    assert any(r["source"] == "crossref" and "doi.org" in r["url"] for r in study_ev)

    refs = ws.lookup_books_and_theories(["Dietrich Bonhoeffer"])
    assert any(r["source"] == "openlibrary" and "1951" in r["snippet"] for r in refs)

    # Network errors must fail gracefully to empty list
    def broken_get(self, url, **kwargs):
        raise RuntimeError("Network down")

    monkeypatch.setattr(httpx.Client, "get", broken_get)
    assert ws.search_wikipedia("Bonhoeffer") == []
    assert ws.search_open_library("Bonhoeffer") == []


def test_factcheck_outsourced_web_and_beat_patches(monkeypatch, tmp_path: Path):
    from pipeline import factcheck as fc_mod
    from pipeline import state as state_mod

    def _tmp_project_dir(slug: str) -> Path:
        d = tmp_path / "projects" / slug
        d.mkdir(parents=True, exist_ok=True)
        return d

    monkeypatch.setattr(fc_mod, "project_dir", _tmp_project_dir)
    monkeypatch.setattr(state_mod, "project_dir", _tmp_project_dir)
    monkeypatch.setattr(fc_mod, "update_video_status", lambda *a, **kw: None)

    slug = "fc-public-web-test"
    pdir = _tmp_project_dir(slug)
    beats = [
        VisualBeat(
            beat_id="B01",
            chapter="Chapter 1 — Hook",
            narration="Untouched opening story beat about a harbor lighthouse.",
            duration_est_sec=18,
            asset_type="video",
            subject="Paper lighthouse",
            action="Beam turning",
            props=["lighthouse"],
            framing="overhead_medium",
            mood="curious",
            narrator_present=True,
            is_short_highlight=True,
        ),
        VisualBeat(
            beat_id="B02",
            chapter="Chapter 2 — Source Book",
            narration="Dietrich Bonhoeffer wrote this in Berlin in 1960.",
            duration_est_sec=20,
            asset_type="still",
            subject="Paper letter on desk",
            action="Static cutout",
            props=["letter"],
            framing="closeup_cutout",
            mood="reflective",
            narrator_present=False,
            is_short_highlight=False,
        ),
    ]
    script = ExpandedScript(
        project_slug=slug,
        source_video_ids=["v_fc_1"],
        working_title="Bonhoeffer on Foolishness",
        alt_titles=["Alt 1"],
        new_hook_rationale="Harbor hook",
        short_title="Harbor Hook #Shorts",
        source_books_and_theories=["Letters and Papers from Prison (Dietrich Bonhoeffer, 1951)"],
        estimated_word_count=sum(len(b.narration.split()) for b in beats),
        beats=beats,
    )
    write_script_outputs(pdir / "02_script", script, prefix="script")

    monkeypatch.setattr(
        fc_mod,
        "gather_claim_evidence",
        lambda claim_text, category: [
            {
                "source": "wikipedia",
                "title": "Dietrich Bonhoeffer",
                "url": "https://en.wikipedia.org/wiki/Dietrich_Bonhoeffer",
                "snippet": "Bonhoeffer wrote After Ten Years in late 1942 and died in 1945.",
            }
        ],
    )

    schemas_called: list[str] = []

    def fake_structured(models, system_instruction, prompt, schema_cls, stage="default", ctx=None, progress_pct=None):
        schemas_called.append(schema_cls.__name__)
        if schema_cls is fc_mod.ClaimExtractionResult:
            return (
                fc_mod.ClaimExtractionResult(
                    claims=[
                        fc_mod.ExtractedClaim(
                            claim_id="C01",
                            beat_id="B02",
                            claim_text="Dietrich Bonhoeffer wrote this in Berlin in 1960.",
                            category="historical_fact",
                        )
                    ]
                ),
                models[0],
            )
        if schema_cls is fc_mod.FactCheckBatchReport:
            return (
                fc_mod.FactCheckBatchReport(
                    results=[
                        fc_mod.VerifiedClaim(
                            claim_id="C01",
                            beat_id="B02",
                            claim_text="Dietrich Bonhoeffer wrote this in Berlin in 1960.",
                            verdict="DISPUTED",
                            explanation="Bonhoeffer died in 1945; he wrote After Ten Years at the end of 1942.",
                            suggested_correction="Dietrich Bonhoeffer wrote those words at the end of 1942 in Nazi Germany.",
                            source_urls=["https://en.wikipedia.org/wiki/Dietrich_Bonhoeffer"],
                        )
                    ]
                ),
                models[0],
            )
        if schema_cls is fc_mod.BeatPatchList:
            return (
                fc_mod.BeatPatchList(
                    patches=[
                        fc_mod.BeatPatch(
                            beat_id="B02",
                            revised_narration="Dietrich Bonhoeffer wrote those words at the end of 1942, three years before he was killed.",
                        )
                    ]
                ),
                models[0],
            )
        raise AssertionError(f"Unexpected schema {schema_cls}")

    monkeypatch.setattr(fc_mod, "generate_structured_with_fallback", fake_structured)
    # Also ensure factcheck module no longer even holds google-search grounding symbol
    assert not hasattr(fc_mod, "generate_grounded_with_fallback")

    fc_dir, verified_claims, verified_script = fc_mod.run_factcheck(slug)
    assert schemas_called == ["ClaimExtractionResult", "FactCheckBatchReport", "BeatPatchList"]
    report = json.loads((fc_dir / "factcheck_report.json").read_text(encoding="utf-8"))
    assert report["verification_method"] == "public_web_apis"
    assert report["issues_found"] == 1
    assert report["issues_fixed"] == 1
    assert report["remaining_unfixed"] == 0
    assert verified_claims[0].fixed is True
    assert verified_claims[0].source_urls == ["https://en.wikipedia.org/wiki/Dietrich_Bonhoeffer"]
    # B01 must be byte-for-byte untouched while B02 gets patched
    assert verified_script.beats[0].narration == beats[0].narration
    assert "end of 1942" in verified_script.beats[1].narration


def test_audit_script_quality_catches_banned_patterns_and_rules():
    from pipeline.expand import VerifyItem, audit_script_quality

    flawed = ExpandedScript(
        project_slug="flawed",
        source_video_ids=["v1"],
        working_title="Flawed Script",
        alt_titles=[],
        new_hook_rationale="test",
        short_title="Short",
        verify_list=[VerifyItem(claim="Claim in 1961.", confidence="high", source_to_check="x")],
        estimated_word_count=60,
        beats=[
            VisualBeat(
                beat_id="B01",
                chapter="Hook",
                narration="Imagine a quiet room — you are about to discover systemic autonomy and an ideologue.",
                duration_est_sec=15,
                asset_type="video",
                subject="Desk",
                action="Static",
                props=["desk"],
                framing="overhead_medium",
                mood="calm",
                narrator_present=False,
                is_short_highlight=True,
            ),
            VisualBeat(
                beat_id="B01b",
                chapter="Story",
                narration="In May 1961, researchers walked into a bright laboratory to test obedience under pressure.",
                duration_est_sec=15,
                asset_type="still",
                subject="Desk",
                action="Static",
                props=["desk"],
                framing="overhead_medium",
                mood="calm",
                narrator_present=False,
                is_short_highlight=False,
            ),
            VisualBeat(
                beat_id="B02",
                chapter="Body 1",
                narration="In May 1961 they saw docile instruments and structural failure. People acted without hatred. In our meeting room let us pause. Critics say X. Even so, it is rare.",
                duration_est_sec=15,
                asset_type="still",
                subject="Desk",
                action="Static",
                props=["desk"],
                framing="overhead_medium",
                mood="calm",
                narrator_present=False,
                is_short_highlight=False,
            ),
            VisualBeat(
                beat_id="B02b",
                chapter="Body 1",
                narration="In May 1961 they saw docile instruments and structural failure. People acted without hatred in the meeting room.",
                duration_est_sec=15,
                asset_type="still",
                subject="Desk",
                action="Static",
                props=["desk"],
                framing="overhead_medium",
                mood="calm",
                narrator_present=False,
                is_short_highlight=False,
            ),
            VisualBeat(
                beat_id="B03",
                chapter="Body 2",
                narration="At the meeting again critics argue Y about schedule momentum and categorization. Use the SingleAlly Test. Even so it holds. It isn't smarts, it's habit.",
                duration_est_sec=15,
                asset_type="still",
                subject="Desk",
                action="Static",
                props=["desk"],
                framing="overhead_medium",
                mood="calm",
                narrator_present=False,
                is_short_highlight=False,
            ),
            VisualBeat(
                beat_id="B03b",
                chapter="Body 3",
                narration="Pushback from scholars argue another counterpoint limit about moral resistance.",
                duration_est_sec=15,
                asset_type="still",
                subject="Desk",
                action="Static",
                props=["desk"],
                framing="overhead_medium",
                mood="calm",
                narrator_present=False,
                is_short_highlight=False,
            ),
            VisualBeat(
                beat_id="B04",
                chapter="Ending",
                narration="Let's bring this home. Our opening image proves the only defense is silence. Would you ever dare to question the crowd around your dinner table right now today?",
                duration_est_sec=15,
                asset_type="still",
                subject="Desk",
                action="Static",
                props=["desk"],
                framing="overhead_medium",
                mood="calm",
                narrator_present=False,
                is_short_highlight=False,
            ),
        ],
    )
    bad = audit_script_quality(flawed)
    assert bad["passed"] is False
    assert bad["em_dash_count"] >= 1
    assert bad["hook_starts_with_imagine"] is True
    for phrase in (
        "you are about to discover",
        "systemic",
        "autonomy",
        "ideologue",
        "docile instruments",
        "structural failure",
        "schedule momentum",
        "categorization",
        "moral resistance",
        "let us",
        "let's bring this home",
        "our opening image",
        "the only defense",
    ):
        assert phrase in bad["banned_phrases_found"]
    assert "rare" in bad["overclaims_found"]
    assert bad["even_so_count"] == 2
    assert "acted without hatred" in bad["blanket_motives_found"]
    assert bad["critics_beat_count"] >= 3
    assert bad["meeting_chapters_count"] >= 2
    assert len(bad["timeline_recap_errors"]) >= 1
    assert len(bad["adjacent_overlap_errors"]) >= 1
    assert "SingleAlly" in bad["camelcase_tokens"]
    assert bad["not_x_but_y_count"] == 1
    assert bad["ending_ends_question"] is True
    assert bad["ending_last_words"] >= 15

    unique_topics = [
        "city councils voting on bridge budgets",
        "pilots scanning instrument dials at dusk",
        "nurses double-checking medication charts",
        "students comparing tallies in small rooms",
        "editors verifying quotes before press",
        "mechanics inspecting brake lines carefully",
        "jurors reviewing timestamps from cameras",
        "architects testing load tolerances early",
        "captains reading weather buoys offshore",
        "analysts auditing quarterly ledger columns",
        "teachers grading anonymous science papers",
        "climbers checking rope knots before ascent",
        "cashiers counting register receipts nightly",
        "founders debating product safety delays",
        "coaches studying defensive film footage",
        "pharmacists reading dosage labels aloud",
        "dispatchers confirming street intersections",
        "chefs tasting broth before dinner service",
        "inspectors checking scaffolding bolts daily",
        "neighbors verifying facts before reacting",
    ]
    compliant_beats = [
        VisualBeat(
            beat_id=f"B{i:02d}",
            chapter="Hook" if i == 1 else ("Ending" if i == 20 else f"Body {(i - 2) // 5 + 1}"),
            narration=(
                f"In 1951, researcher {chr(64 + i)} studied {unique_topics[i - 1]}. "
                + " ".join(f"item{chr(96 + i)}{chr(96 + (k % 26) + 1)}{chr(96 + ((k // 26) % 26) + 1)}" for k in range(1, 49))
                + (". A written note still outlasts silent agreement." if i == 20 else f". Case {i} highlights {unique_topics[i - 1]}.")
            ),
            duration_est_sec=22,
            asset_type="still",
            subject="Scale",
            action="Static",
            props=["scale"],
            framing="overhead_medium",
            mood="calm",
            narrator_present=False,
            is_short_highlight=(i <= 4),
        )
        for i in range(1, 21)
    ]
    clean = ExpandedScript(
        project_slug="clean",
        source_video_ids=["v1"],
        working_title="Clean Script",
        alt_titles=[],
        new_hook_rationale="Question hook",
        short_title="Clean #Shorts",
        verify_list=[VerifyItem(claim="Asch 1951", confidence="high", source_to_check="Asch (1951)")],
        estimated_word_count=sum(len(b.narration.split()) for b in compliant_beats),
        beats=compliant_beats,
    )
    good = audit_script_quality(clean)
    assert 1250 <= good["word_count"] <= 1350
    assert good["passed"] is True
    assert good["issues"] == []


def test_flow_shot_planner_55_to_70_shots_and_self_check(monkeypatch, tmp_path: Path):
    from pipeline import flow_pack as fp_mod
    from pipeline import state as state_mod
    from pipeline.expand import VerifyItem

    def _tmp_project_dir(slug: str) -> Path:
        d = tmp_path / "projects" / slug
        d.mkdir(parents=True, exist_ok=True)
        return d

    monkeypatch.setattr(fp_mod, "project_dir", _tmp_project_dir)
    monkeypatch.setattr(state_mod, "project_dir", _tmp_project_dir)

    sections = [
        ("Hook", "In December 1942 Dietrich Bonhoeffer asked why intelligent crowds stop checking plain truth in front of them."),
        ("Story", "Bonhoeffer wrote to close friends before his April 1943 arrest at Tegel military prison near Berlin."),
        ("Body 1 — Asch Conformity", "Solomon Asch 1951 asked people to match line lengths on cards, and one ally cut conformity sharply."),
        ("Body 2 — Arendt Thoughtlessness", "Hannah Arendt reported on Eichmann in the Jerusalem courtroom in 1961 and wrote her book in 1963."),
        ("Body 3 — Challenger Launch", "On January 28 1986 Challenger booster engineers objected to the cold-weather rocket launch and managers overruled them."),
        ("Tool", "Write down your honest reasons on paper away from your phone before agreeing in a meeting today."),
        ("Ending", "Bring back one trusted ally from the start, test the facts first, and step out of line."),
    ]
    beats = []
    idx = 1
    for ch, line in sections:
        repeat = 4 if ch.startswith("Body") else 3
        for _ in range(repeat):
            beats.append(
                VisualBeat(
                    beat_id=f"B{idx:02d}",
                    chapter=ch,
                    narration=(
                        f"{line} People watch neighbors around them, weigh personal comfort against honest facts, "
                        f"pause before nodding along, and notice how one steady partner breaks silent consensus in a room."
                    ),
                    duration_est_sec=22,
                    asset_type="still",
                    subject="Paper cutout",
                    action="standing apart",
                    props=["paper"],
                    framing="overhead_medium",
                    mood="flat",
                    narrator_present=False,
                    is_short_highlight=(3 <= idx <= 6),
                )
            )
            idx += 1

    slug = "flow-shot-planner-test"
    pdir = _tmp_project_dir(slug)
    script = ExpandedScript(
        project_slug=slug,
        source_video_ids=["v_flow"],
        working_title="Flow 60 Shot Test",
        alt_titles=["Alt"],
        new_hook_rationale="Hook",
        short_title="Short",
        verify_list=[VerifyItem(claim="Asch 1951 reported 75% conformed once.", confidence="medium", source_to_check="Asch 1951")],
        estimated_word_count=sum(len(b.narration.split()) for b in beats),
        beats=beats,
    )
    write_script_outputs(pdir / "02_script", script, prefix="script")

    sheet_path = fp_mod.generate_flow_pack(slug, use_llm=False)
    assert sheet_path.exists()
    shots_data = json.loads((pdir / "05_visuals" / "flow_shots.json").read_text(encoding="utf-8"))
    shots = shots_data["shots"]
    audit = shots_data["audit"]

    assert 24 <= len(shots) <= 110
    assert 4 <= audit["animate_count"] <= 6
    parent_subjs = [s["subject"].lower() for s in shots if not s.get("sub_beat_of") or s["shot_id"].endswith("_a")]
    assert len(parent_subjs) == len(set(parent_subjs))
    assert audit["motif_counts"].get("crowd_one", 0) <= 3
    parent_custom = sum(
        1 for s in shots
        if s.get("motif") == "custom" and (not s.get("sub_beat_of") or s["shot_id"].endswith("_a"))
    )
    assert parent_custom <= fp_mod.max_custom_shots()
    assert audit["motif_counts"].get("wave_saucer", 0) == 0
    assert audit["max_motif_count"] <= 3
    assert shots[-1]["accent"] == "sage green"
    assert shots[-1]["callback_of"] == "S01"
    assert all(2 <= s["hold_s"] <= 14 for s in shots)
    assert all(not fp_mod.GENERIC_FILLER_OBJECT_RE.search(s["still_prompt"]) for s in shots)
    assert any(
        k in s["subject"].lower() or k in s.get("script_line", "").lower()
        for s in shots
        for k in ("rocket", "shuttle", "booster", "challenger")
    )
    assert len(shots_data.get("style_bakeoff") or []) == 3
    critical_issues = [
        iss for iss in audit["issues"]
        if any(
            k in iss.lower()
            for k in ("banned", "anatomy", "camera word", "raw snake_case", "off-palette", "forbidden text")
        )
    ]
    assert critical_issues == []
    assert isinstance(audit["passed"], bool)

    md_text = sheet_path.read_text(encoding="utf-8")
    assert "S01 |" in md_text
    assert "STILL: Overhead " in md_text
    assert fp_mod.STYLE_SUFFIX in md_text
    assert "ANIMATE: " + fp_mod.MOTION_PREFIX in md_text
    assert fp_mod.MOTION_TAIL_TRANSLATE in md_text or fp_mod.MOTION_TAIL_ROTATE in md_text
    assert "**Short Highlight Window:**" in md_text
    assert "**LLM Planner Status:** DISABLED (Deterministic mode)" in md_text
    assert "## Style Bake-Off" in md_text
    assert "## VERIFY List" in md_text


def test_lint_flow_plan_catches_sync_filler_anatomy_and_motion_bugs():
    from pipeline import flow_pack as fp_mod

    script = (
        "In 1942 a writer drafted a letter. A researcher tested line cards in 1951. "
        + " ".join(["plain spoken word"] * 65)
    )
    shots = [
        {
            "shot_id": f"S{i:02d}",
            "script_line": "wrong sentence not in script" if i == 1 else "In 1942 a writer drafted a letter",
            "hold_s": 5,
            "motif": "wave_saucer" if i == 2 else "shield",
            "subject": "one faceless figure on stone wood shelf" if i == 3 else "folded blank paper slip with hands clasping",
            "pose": "standing quietly with shoulders hunched",
            "accent": "terracotta",
            "distance": "wide",
            "is_short_highlight": i in {5, 6, 7, 8, 9},
            "still_prompt": (
                "Handmade paper cut-out collage style first, a terracotta mustard charcoal figure"
                if i == 1
                else fp_mod.still_prompt("a figure with hands" if i == 3 else "folded blank paper slip", "standing quietly", "terracotta", "wide")
            ),
            "animate": i in {1, 2, 3, 4},
            "asset_type": "video" if i in {1, 2, 3, 4} else "still",
            "animate_prompt": (
                fp_mod.motion_prompt("The rocket slowly glides upward")
                if i == 1
                else "The lone figure slowly turns its head away"
                if i == 2
                else fp_mod.motion_prompt("The shadow shrinks shorter")
                if i in {3, 4}
                else "no"
            ),
            "motion": (
                "The rocket slowly glides upward"
                if i == 1
                else "The lone figure slowly turns its head away"
                if i == 2
                else "The shadow shrinks shorter"
                if i in {3, 4}
                else None
            ),
        }
        for i in range(1, 12)
    ]
    errs = fp_mod.lint_flow_plan(shots, script)
    joined = "\n".join(errs)
    assert "STILL must use Subject-First prefix" in joined
    assert "max 2 allowed" in joined
    assert "not found in script" in joined
    assert "wave_saucer used" in joined
    assert "filler or non-matte word" in joined
    assert "generic filler object" in joined
    assert "duplicate STILL subject composition" in joined
    assert "three consecutive shots share 'wide' framing" in joined
    assert "outside 7 to 14s range" in joined
    assert "anatomy word" in joined
    assert "head motion on faceless figure" in joined
    assert "not present in the STILL" in joined
    assert "shifts shadow/light or shrinks/grows" in joined
    assert "duplicate animation motion" in joined
    assert "must use 'sage green' accent" in joined


def test_clause_aware_splitting_and_audio_synced_holds(monkeypatch, tmp_path: Path):
    from pipeline import flow_pack as fp_mod
    from pipeline import state as state_mod

    text = (
        "People watch everyone nod along to a flawed proposal inside a crowded conference room every single week. "
        "Nobody wants to speak first when social pressure rises quickly around the long table. "
        "One honest written note breaks the silence and shifts the whole room toward plain truth."
    )
    chunks = fp_mod._segment_text_into_shots(text, target_words=27)
    assert len(chunks) >= 2
    assert " ".join(chunks) == text
    assert all(ch.endswith((".", "!", "?")) for ch in chunks)

    def _tmp_project_dir(slug: str) -> Path:
        d = tmp_path / "projects" / slug
        d.mkdir(parents=True, exist_ok=True)
        return d

    monkeypatch.setattr(fp_mod, "project_dir", _tmp_project_dir)
    monkeypatch.setattr(state_mod, "project_dir", _tmp_project_dir)

    slug = "audio-sync-test"
    pdir = _tmp_project_dir(slug)
    beats = [
        VisualBeat(
            beat_id=f"B{i:02d}",
            chapter="Hook" if i <= 2 else ("Ending" if i >= 11 else f"Body {(i - 2) // 3 + 1}"),
            narration=f"Beat {i} describes how people react under quiet room pressure and compare plain evidence carefully across the table.",
            duration_est_sec=10,
            asset_type="still",
            subject="Table row",
            action="standing apart",
            props=["table"],
            framing="overhead_medium",
            mood="flat",
            narrator_present=False,
            is_short_highlight=(3 <= i <= 6),
        )
        for i in range(1, 13)
    ]
    script = ExpandedScript(
        project_slug=slug,
        source_video_ids=["v_sync"],
        working_title="Audio Sync Test",
        alt_titles=[],
        new_hook_rationale="Hook",
        short_title="Sync #Shorts",
        estimated_word_count=sum(len(b.narration.split()) for b in beats),
        beats=beats,
    )
    write_script_outputs(pdir / "02_script", script, prefix="script")
    (pdir / "04_audio").mkdir(parents=True, exist_ok=True)
    (pdir / "04_audio" / "beat_timings.json").write_text(
        json.dumps(
            {
                "beats": [
                    {"beat_id": b.beat_id, "duration_sec": 12.0 if i % 2 == 0 else 7.0}
                    for i, b in enumerate(beats)
                ]
            }
        ),
        encoding="utf-8",
    )

    fp_mod.generate_flow_pack(slug, use_llm=False)
    shots_payload = json.loads((pdir / "05_visuals" / "flow_shots.json").read_text(encoding="utf-8"))
    assert shots_payload["audio_synced"] is True
    assert "audio-synced" in (pdir / "05_visuals" / "flow_shot_sheet.md").read_text(encoding="utf-8")


def test_llm_visual_planner_cross_batch_fallback_warning_and_strict(monkeypatch, tmp_path: Path):
    from pipeline import flow_pack as fp_mod
    from pipeline import state as state_mod

    def _tmp_project_dir(slug: str) -> Path:
        d = tmp_path / "projects" / slug
        d.mkdir(parents=True, exist_ok=True)
        return d

    monkeypatch.setattr(fp_mod, "project_dir", _tmp_project_dir)
    monkeypatch.setattr(state_mod, "project_dir", _tmp_project_dir)

    slug = "llm-planner-test"
    pdir = _tmp_project_dir(slug)
    beats = [
        VisualBeat(
            beat_id=f"B{i:02d}",
            chapter="Hook" if i <= 2 else ("Ending" if i >= 27 else f"Body {(i - 2) // 6 + 1}"),
            narration=(
                f"Beat {i} tells a concrete story about workers testing safety gauges before dawn, checking archive numbers carefully, and weighing honest risk in plain view."
            ),
            duration_est_sec=20,
            asset_type="still",
            subject=f"Safety gauge number {i} on workbench",
            action="Gauge needle resting cleanly",
            props=["gauge"],
            framing="overhead_medium",
            mood="focused",
            narrator_present=False,
            is_short_highlight=(3 <= i <= 6),
        )
        for i in range(1, 29)
    ]
    script = ExpandedScript(
        project_slug=slug,
        source_video_ids=["v_llm"],
        working_title="LLM Visual Planner Test",
        alt_titles=[],
        new_hook_rationale="Hook",
        short_title="LLM #Shorts",
        estimated_word_count=sum(len(b.narration.split()) for b in beats),
        beats=beats,
    )
    write_script_outputs(pdir / "02_script", script, prefix="script")

    seen_prompts: list[str] = []
    seen_sys: list[str] = []

    def fake_llm_ok(models, system_instruction, prompt, schema_cls, stage="flow_pack", ctx=None, progress_pct=None):
        seen_sys.append(system_instruction)
        seen_prompts.append(prompt)
        raw_json = prompt.split(":\n", 1)[1]
        payload = json.loads(raw_json)
        batch_shots = payload["shots"]
        assert "beat_visual_hint" in batch_shots[0]
        assert "is_short_highlight" in batch_shots[0]
        assert "prior_motif_counts" in payload
        assert "prior_used_subjects" in payload

        items = []
        anim_budget = payload["target_animate_count"]
        short_ids = set(payload["short_highlight_shot_ids"])
        chosen_anim: list[int] = []
        for idx, sh in enumerate(batch_shots):
            if sh["id"] in short_ids and (not chosen_anim or idx - chosen_anim[-1] > 1) and len(chosen_anim) < 2:
                chosen_anim.append(idx)
        step = max(2, len(batch_shots) // max(1, anim_budget))
        for idx in range(0, len(batch_shots), step):
            if len(chosen_anim) >= anim_budget:
                break
            if idx not in chosen_anim and all(abs(idx - c) > 1 for c in chosen_anim):
                chosen_anim.append(idx)
        for idx in range(len(batch_shots)):
            if len(chosen_anim) >= anim_budget:
                break
            if idx not in chosen_anim and all(abs(idx - c) > 1 for c in chosen_anim):
                chosen_anim.append(idx)
        chosen_set = set(chosen_anim)

        dists = ("wide", "medium", "close")
        motifs_cycle = ("desk_pen", "scale", "bars", "mask", "stamp", "pillars", "shield", "doors", "pedestal", "step_down", "spotlight", "crowd_one")
        motif_objs = {
            "desk_pen": "pen", "scale": "scale", "bars": "bars", "mask": "mask",
            "stamp": "stamp", "pillars": "pillars", "shield": "shield", "doors": "doors",
            "pedestal": "pedestal", "step_down": "tiers", "spotlight": "beam", "crowd_one": "figures",
        }
        uniq_scenes = []
        scene_pool_a = (
            "brass pocket compass",
            "tall paper lantern",
            "thick canvas binder",
            "layered stepped platform",
            "angled paper lens",
            "folded parchment folio",
            "stiff cream envelope",
            "flat wedge tile",
            "matte token tray",
            "deep funnel cone",
            "upright gate latch",
            "long narrow tower",
            "terracotta clip clasp",
            "charcoal archive drawer",
            "mustard balance weight",
            "gray notebook sleeve",
            "terracotta signal flag",
            "charcoal iron bolt",
            "mustard paper megaphone",
            "warm-gray measuring tape",
            "terracotta ticket stub",
            "charcoal bench rail",
            "mustard brass clasp",
            "warm-gray drafting triangle",
            "terracotta ribbon roll",
            "charcoal metal hinge",
            "mustard string spool",
            "warm-gray file tab",
            "terracotta inkwell jar",
            "charcoal paper weight",
        )
        scene_pool_b = (
            "dark ticket",
            "heavy cabinet",
            "studio bench",
            "gray ribbon",
            "ruler strip",
            "metal clamp",
            "round disc",
            "tiny pin",
            "square flap",
            "thin frame",
            "wide gate",
            "hollow tube",
            "slate coaster",
            "cream slip",
            "iron bracket",
            "folded sheet",
            "curved hook",
            "tall shelf",
            "brass dial",
            "linen folder",
            "stamped card",
            "double latch",
            "flat pebble",
            "slender dowel",
            "narrow strip",
            "stiff collar",
            "small button",
            "short block",
            "clean tray",
            "wide panel",
        )
        for idx, sh in enumerate(batch_shots):
            is_final = sh["is_final_shot"]
            is_pen = bool(sh.get("is_penultimate_shot")) and not is_final
            is_anim = bool(sh.get("required_animate")) if "required_animate" in sh else (idx in chosen_set or is_pen)
            if is_final:
                is_anim = False
            m_tag = "desk_pen" if is_final else ("bridge" if is_pen else motifs_cycle[idx % len(motifs_cycle)])
            if m_tag == "pedestal":
                m_tag = "custom"
            obj_word = motif_objs.get(m_tag, "block")
            s_idx = (int(sh["id"][1:]) - 1) if sh["id"][1:].isdigit() else idx
            pa = scene_pool_a[s_idx % len(scene_pool_a)]
            pb = scene_pool_b[s_idx % len(scene_pool_b)]
            if is_final:
                subj = f"sage green {obj_word} card beside checklist {sh['id']}"
            elif is_pen:
                subj = f"sage green bridge arch beside {pa} and {pb} {sh['id']}"
            elif is_anim:
                subj = f"one mustard gauge marker beside {obj_word} and {pa} {sh['id']}"
            else:
                subj = f"{pa} facing {obj_word} near {pb} {sh['id']}"
            pose = "standing apart on open cardstock" if is_final else "angled toward center strip"
            items.append(
                fp_mod._LLMShotItem(
                    id=sh["id"],
                    motif=m_tag,
                    subject=subj,
                    pose=pose,
                    accent="sage green" if (is_final or is_pen) else "terracotta",
                    distance=dists[idx % 3],
                    anchor_noun=f"prop_{sh['id'].lower()}",
                    animate=is_anim,
                    motion_type="rotate" if is_anim else "translate",
                    motion=(
                        (f"The sage green bridge arch {sh['id']} turns toward center" if is_pen else f"The mustard gauge marker {sh['id']} turns toward center")
                        if (is_anim and not is_final)
                        else ""
                    ),
                    callback_of="S01" if is_final else None,
                )
            )
        return fp_mod._LLMShotBatch(shots=items), models[0]

    monkeypatch.setattr(fp_mod, "generate_structured_with_fallback", fake_llm_ok)
    sheet_ok = fp_mod.generate_flow_pack(slug, use_llm=True)
    assert "Visual Literalism" in seen_sys[0]
    assert len(seen_prompts) >= 2
    second_payload = json.loads(seen_prompts[1].split(":\n", 1)[1])
    assert len(second_payload["prior_used_subjects"]) >= 1
    shots_ok = json.loads((pdir / "05_visuals" / "flow_shots.json").read_text(encoding="utf-8"))
    assert shots_ok["llm_fallback_batches"] == []
    assert any(s.get("motion_type") == "rotate" and fp_mod.MOTION_TAIL_ROTATE in s["animate_prompt"] for s in shots_ok["shots"] if s["animate"])
    assert "**LLM Planner Status:** OK (All batches AI-planned)" in sheet_ok.read_text(encoding="utf-8")

    call_counter = {"n": 0}

    def fake_llm_batch2_fail(models, system_instruction, prompt, schema_cls, stage="flow_pack", ctx=None, progress_pct=None):
        call_counter["n"] += 1
        raw_p = prompt.split(":\n", 1)[1] if ":\n" in prompt else prompt
        if json.loads(raw_p).get("batch_index") == 2:
            raise RuntimeError("Schema error on batch 2")
        return fake_llm_ok(models, system_instruction, prompt, schema_cls, stage=stage, ctx=ctx)

    monkeypatch.setattr(fp_mod, "generate_structured_with_fallback", fake_llm_batch2_fail)
    sheet_warn = fp_mod.generate_flow_pack(slug, use_llm=True, strict_llm=False)
    shots_warn = json.loads((pdir / "05_visuals" / "flow_shots.json").read_text(encoding="utf-8"))
    assert any(fb["batch"] == 2 for fb in shots_warn["llm_fallback_batches"]), shots_warn["llm_fallback_batches"]
    assert "**LLM Planner Status:** WARNING — Fallback used on batches" in sheet_warn.read_text(encoding="utf-8")

    call_counter["n"] = 0
    with pytest.raises(RuntimeError, match="Strict LLM visual planner failed on batch 2"):
        fp_mod.generate_flow_pack(slug, use_llm=True, strict_llm=True)


def test_brand_ingredients_v2_hygiene():
    import re
    from pipeline.config import BRAND_DIR

    readme = (BRAND_DIR / "ingredients" / "README.md").read_text(encoding="utf-8").lower()
    for banned in ("watercolor", "kraft", "halftone", "sticker", "paper sage", "spectacles"):
        assert banned not in readme
    assert not re.search(r"#[0-9a-f]{3,8}\b", readme)
    for req in ("creamcardstocksurface", "creammattetabletop", "papercutoutstyleanchor", "narratorsilhouettereference"):
        assert req in readme


def test_regenerate_project_script_resets_voiceover_and_visual_prompts(monkeypatch, tmp_path: Path):
    from pipeline import expand as expand_mod
    from pipeline import state as state_mod

    def _tmp_project_dir(slug: str) -> Path:
        d = tmp_path / "projects" / slug
        d.mkdir(parents=True, exist_ok=True)
        return d

    monkeypatch.setattr(expand_mod, "project_dir", _tmp_project_dir)
    monkeypatch.setattr(state_mod, "project_dir", _tmp_project_dir)
    monkeypatch.setattr(expand_mod, "lookup_books_and_theories", lambda terms, max_terms=6: [])

    slug = "regen-reset-test"
    pdir = _tmp_project_dir(slug)
    (pdir / "01_source").mkdir(parents=True, exist_ok=True)
    (pdir / "01_source" / "source.json").write_text(
        json.dumps(
            [
                {
                    "video_id": "v_src_1",
                    "handle": "@philosophyminis",
                    "url": "https://tiktok.com/v_src_1",
                    "title": "Source Title",
                    "caption": "Source caption",
                    "transcript": "Original source transcript about calm judgment under social pressure.",
                }
            ]
        ),
        encoding="utf-8",
    )

    for folder, fname, content in (
        ("03_factcheck", "verified_script.json", "{}"),
        ("04_audio", "narration.wav", "RIFFDATA"),
        ("04_audio", "beat_timings.json", "{}"),
        ("05_visuals", "flow_shots.json", "{}"),
        ("05_visuals", "flow_prompts.csv", "shot_id\nS01\n"),
        ("05_visuals", "flow_shot_sheet.md", "# Old Sheet"),
        ("05_visuals", "S01_still.png", "PNGDATA"),
        ("06_render", "final_16x9.mp4", "MP4DATA"),
    ):
        (pdir / folder).mkdir(parents=True, exist_ok=True)
        (pdir / folder / fname).write_text(content, encoding="utf-8")

    for st in ("expand", "factcheck", "tts", "flow_pack", "assemble", "publish"):
        state_mod.update_project_state(slug, st, "done", {"source_video_ids": ["v_src_1"]})

    # 1. Failure must NOT wipe existing voiceover or visual prompts
    monkeypatch.setattr(
        expand_mod,
        "generate_structured_with_fallback",
        lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("Simulated LLM failure")),
    )
    with pytest.raises(RuntimeError, match="Simulated LLM failure"):
        expand_mod.regenerate_project_script(slug, auto_factcheck=False)
    assert (pdir / "04_audio" / "narration.wav").exists()
    assert (pdir / "05_visuals" / "flow_shots.json").exists()

    # 2. Successful regeneration overwrites script and resets voiceover, visual prompts, factcheck & render
    def fake_regen_llm(models, system_instruction, prompt, schema_cls, stage="expand", ctx=None, progress_pct=None):
        if schema_cls is expand_mod.EssenceBrief:
            return (
                expand_mod.EssenceBrief(
                    core_philosophical_thesis="Fresh thesis about calm judgment.",
                    key_concepts_and_thinkers=["Solomon Asch (1951)"],
                    theories_and_source_books=["Asch (1951)"],
                    forbidden_source_examples=[],
                    fresh_story_angles=["Fresh everyday case"],
                    paper_collage_central_metaphor="One balanced scale",
                ),
                models[0],
            )
        beats = [
            expand_mod.VisualBeat(
                beat_id=f"B{i:02d}",
                chapter="Hook" if i == 1 else ("Ending" if i == 20 else f"Body {(i - 2) // 5 + 1}"),
                narration=(
                    f"In 1951, Solomon Asch measured honest group judgment on scene {i}. "
                    + " ".join(f"fresh{chr(96 + i)}{chr(96 + (k % 26) + 1)}{chr(96 + ((k // 26) % 26) + 1)}" for k in range(1, 46))
                    + (". Trust clear evidence." if i == 20 else f". Beat {i} adds concrete context.")
                ),
                duration_est_sec=20,
                asset_type="still",
                subject="Balanced scale",
                action="Static cutout",
                props=["scale"],
                framing="overhead_medium",
                mood="calm",
                narrator_present=False,
                is_short_highlight=(i <= 4),
            )
            for i in range(1, 21)
        ]
        return (
            expand_mod.ExpandedScript(
                project_slug=slug,
                source_video_ids=["v_src_1"],
                working_title="Regenerated Fresh Essay",
                alt_titles=[],
                new_hook_rationale="Fresh hook",
                short_title="Fresh #Shorts",
                verify_list=[expand_mod.VerifyItem(claim="Asch 1951", confidence="high", source_to_check="Asch 1951")],
                estimated_word_count=sum(len(b.narration.split()) for b in beats),
                beats=beats,
            ),
            models[0],
        )

    monkeypatch.setattr(expand_mod, "generate_structured_with_fallback", fake_regen_llm)
    out_dir, new_script, reset_info = expand_mod.regenerate_project_script(slug, auto_factcheck=False)
    assert out_dir == pdir
    assert new_script.working_title == "Regenerated Fresh Essay"
    assert reset_info == {
        "factcheck_reset": True,
        "voiceover_reset": True,
        "visual_prompts_reset": True,
        "render_reset": True,
    }
    assert (pdir / "02_script" / "script.json").exists()
    assert not (pdir / "03_factcheck").exists()
    assert not (pdir / "04_audio").exists()
    assert not (pdir / "06_render").exists()
    assert not (pdir / "05_visuals" / "flow_shots.json").exists()
    assert not (pdir / "05_visuals" / "flow_prompts.csv").exists()
    assert not (pdir / "05_visuals" / "flow_shot_sheet.md").exists()
    assert (pdir / "05_visuals" / "S01_still.png").exists()

    stages = state_mod.load_project_state(slug)["stages"]
    assert stages["expand"]["status"] == "done"
    for cleared in ("factcheck", "tts", "flow_pack", "assemble", "publish"):
        assert cleared not in stages


def test_no_blind_regex_swaps_and_linter_rejects_bad_phrases(monkeypatch, tmp_path: Path):
    from pipeline import flow_pack as fp_mod
    from pipeline import state as state_mod

    # 1. _clean_frag must NOT silently corrupt camera/hand words into "edge"/"silhouette"
    cleaned = fp_mod._clean_frag("Clock hand with camera zooming in #C85A32")
    assert "edge" not in cleaned.lower()
    assert "silhouette" not in cleaned.lower()
    assert "clock hand with camera zooming in" == cleaned.lower()

    # 2. Linter rejects zero-text violations, off-palette red, anatomy, camera, and kinetic STILL verbs
    script = "Plain spoken test script. " * 20
    bad_shots = [
        {
            "shot_id": "S01",
            "script_line": "Plain spoken test script",
            "hold_s": 6,
            "motif": "custom",
            "subject": "A red clock hand with percentage sign lettering and headline",
            "pose": "sliding across written bullet points from the month of April with camera zooming",
            "accent": "sage green",
            "distance": "medium",
            "animate": False,
            "asset_type": "still",
            "animate_prompt": "no",
            "still_prompt": fp_mod.still_prompt(
                "A red clock hand with percentage sign lettering and headline",
                "sliding across written bullet points from the month of April with camera zooming",
                "sage green",
                "medium",
            ),
        }
    ]
    errs = fp_mod.lint_flow_plan(bad_shots, script)
    joined = "\n".join(errs).lower()
    assert "forbidden text/date/symbol" in joined
    assert "off-palette color 'red'" in joined
    assert "anatomy word 'hand'" in joined
    assert "camera word 'camera'" in joined
    assert "kinetic motion verb 'sliding'" in joined

    # 3. plan_flow_shots_llm rejects bad attempt 1 and accepts clean LLM rewrite on attempt 2
    def _tmp_project_dir(slug: str) -> Path:
        d = tmp_path / "projects" / slug
        d.mkdir(parents=True, exist_ok=True)
        return d

    monkeypatch.setattr(fp_mod, "project_dir", _tmp_project_dir)
    monkeypatch.setattr(state_mod, "project_dir", _tmp_project_dir)

    beats = [
        VisualBeat(
            beat_id=f"B{i:02d}",
            chapter="Hook" if i <= 2 else ("Ending" if i >= 11 else f"Body {(i - 2) // 3 + 1}"),
            narration=f"Beat {i} tells a concrete story about workers testing pressure gauges in plain view and checking honest archive records carefully before answering.",
            duration_est_sec=20,
            asset_type="still",
            subject=f"Gauge card {i}",
            action="Gauge needle spins rapidly",
            props=["gauge"],
            framing="overhead_medium",
            mood="focused",
            narrator_present=False,
            is_short_highlight=(3 <= i <= 6),
        )
        for i in range(1, 13)
    ]
    exp_script = ExpandedScript(
        project_slug="retry-rewrite-test",
        source_video_ids=["v_retry"],
        working_title="Retry Rewrite Test",
        alt_titles=[],
        new_hook_rationale="Hook",
        short_title="Retry #Shorts",
        estimated_word_count=sum(len(b.narration.split()) for b in beats),
        beats=beats,
    )

    calls = {"n": 0}

    def fake_retry_llm(models, system_instruction, prompt, schema_cls, stage="flow_pack", ctx=None, progress_pct=None):
        calls["n"] += 1
        marker = "return the full batch JSON:\n"
        raw_json = prompt.split(marker, 1)[1] if marker in prompt else prompt.split(":\n", 1)[1]
        payload = json.loads(raw_json)
        batch_shots = payload["shots"]
        items = []
        dists = ("wide", "medium", "close")
        motifs_cycle = ("desk_pen", "scale", "bars", "mask", "stamp", "pillars", "shield", "doors", "pedestal", "step_down", "spotlight", "crowd_one")
        motif_objs = {
            "desk_pen": "pen", "scale": "scale", "bars": "bars", "mask": "mask",
            "stamp": "stamp", "pillars": "pillars", "shield": "shield", "doors": "doors",
            "pedestal": "pedestal", "step_down": "tiers", "spotlight": "beam", "crowd_one": "figures",
        }
        distinct_extras = (
            "brass compass dial",
            "plain tilted bar strip",
            "heavy studio cabinet",
            "folded parchment folio",
            "layered platform step",
            "warm ceramic pitcher",
            "stiff cream envelope",
            "narrow metal clamp",
            "thick canvas binder",
            "terracotta ticket stub",
            "sage green ally ribbon",
            "wide slate tray",
        )
        for idx, sh in enumerate(batch_shots):
            is_final = sh["is_final_shot"]
            is_pen = bool(sh.get("is_penultimate_shot")) and not is_final
            m_tag = "desk_pen" if is_final else ("bridge" if is_pen else motifs_cycle[idx % len(motifs_cycle)])
            if m_tag == "pedestal":
                m_tag = "custom"
            obj_word = "bridge" if m_tag == "bridge" else motif_objs.get(m_tag, "block")
            s_idx = (int(sh["id"][1:]) - 1) if sh["id"][1:].isdigit() else idx
            extra = distinct_extras[s_idx % len(distinct_extras)]
            if calls["n"] == 1 and idx == 1:
                # Bad attempt 1: off-palette red + percentage sign + kinetic STILL
                subj = f"red percentage sign and clock hand {sh['id']}"
                pose = "sliding across headline lettering"
            elif is_final:
                subj = f"sage green {obj_word} beside checklist card {sh['id']}"
                pose = "standing apart on open cream"
            elif is_pen:
                subj = f"sage green {obj_word} arch near {extra} charcoal block {sh['id']}"
                pose = "arranged cleanly at center"
            elif idx == 1:
                subj = f"one plain tilted bar strip {obj_word} beside charcoal block {sh['id']}"
                pose = "arranged cleanly at center"
            else:
                subj = f"{extra} beside {obj_word} and charcoal block {sh['id']}"
                pose = "arranged cleanly at center"
            is_anim = idx in {0, 3, 5, 10} and not is_final
            items.append(
                fp_mod._LLMShotItem(
                    id=sh["id"],
                    motif=m_tag,
                    subject=subj,
                    pose=pose,
                    accent="sage green" if (is_final or is_pen) else ("charcoal" if idx % 2 == 0 else "terracotta"),
                    distance=dists[idx % 3],
                    anchor_noun=f"prop_{sh['id'].lower()}",
                    animate=is_anim,
                    motion_type="translate",
                    motion=(f"The charcoal block {sh['id']} slides slightly aside" if is_anim else ""),
                    callback_of="S01" if is_final else None,
                )
            )
        return fp_mod._LLMShotBatch(shots=items), models[0]

    monkeypatch.setattr(fp_mod, "generate_structured_with_fallback", fake_retry_llm)
    shots, fallbacks = fp_mod.plan_flow_shots_llm(exp_script)
    assert calls["n"] == 2
    assert fallbacks == []
    import re

    assert not re.search(r"\bred\b", shots[1]["still_prompt"], re.IGNORECASE)
    assert "percentage sign" not in shots[1]["still_prompt"].lower()
    assert "plain tilted bar strip" in shots[1]["still_prompt"].lower()


def test_sub_beat_splitting_produces_65_to_80_shots_with_symbolic_accents():
    from pipeline import flow_pack as fp_mod

    beats = [
        VisualBeat(
            beat_id=f"B{i:02d}",
            chapter="Hook" if i <= 2 else ("Story" if i <= 5 else ("Tool" if i in {21, 22} else ("Ending" if i >= 23 else f"Body {(i - 6) // 4 + 1}"))),
            narration=(
                f"In scene {i}, people gather around a long conference table, and one quiet speaker weighs plain evidence. "
                f"Managers rush past a clear warning memo while prison gates shut. "
                f"Soon one steady ally breaks the room silence."
            ),
            duration_est_sec=20,
            asset_type="still",
            subject=f"Conference table and warning memo {i}",
            action=f"Memo slides across table {i}",
            props=["table", "memo"],
            framing="overhead_medium",
            mood="tense",
            narrator_present=False,
            is_short_highlight=(3 <= i <= 6),
        )
        for i in range(1, 25)
    ]
    script = ExpandedScript(
        project_slug="sub-beat-split-test",
        source_video_ids=["v_split"],
        working_title="Sub-Beat Split Test",
        alt_titles=[],
        new_hook_rationale="Hook",
        short_title="Split #Shorts",
        estimated_word_count=sum(len(b.narration.split()) for b in beats),
        beats=beats,
    )
    shots = fp_mod.plan_flow_shots(script)
    assert 24 <= len(shots) <= 55
    assert all(7 <= s["hold_s"] <= 14 for s in shots)
    assert 4 <= sum(1 for s in shots if s["animate"]) <= 6
    accents_used = {s["accent"] for s in shots}
    assert len(accents_used) >= 3  # never defaults every shot to mustard
    assert shots[-1]["accent"] == "sage green"
    hint = shots[0]["beat_visual_hint"]
    assert "subject_idea" in hint and "motion_idea_for_animate_only" in hint
    errs = fp_mod.lint_flow_plan(shots, " ".join(b.narration for b in beats))
    assert errs == []


def test_banned_word_boundaries_allow_physical_letter_and_face_compounds():
    from pipeline import flow_pack as fp_mod

    script = "In 1943 a prisoner sealed a folded letter beside a desk. " * 20
    # Valid physical letter + safe face compounds MUST pass without banned-word errors
    clean_shots = [
        {
            "shot_id": "S01",
            "script_line": "In 1943 a prisoner sealed a folded letter",
            "hold_s": 8,
            "motif": "custom",
            "subject": "one faceless warm-gray silhouette facing a folded paper letter and prison letters",
            "pose": "poised cleanly on a smooth cardstock surface interface",
            "accent": "mustard",
            "distance": "medium",
            "animate": False,
            "asset_type": "still",
            "animate_prompt": "no",
            "still_prompt": fp_mod.still_prompt(
                "one faceless warm-gray silhouette facing a folded paper letter and prison letters",
                "poised cleanly on a smooth cardstock surface interface",
                "mustard",
                "medium",
            ),
        }
    ]
    assert fp_mod.lint_flow_plan(clean_shots, script) == []

    # Typography terms, anatomical faces, and abstract riddles MUST be rejected
    bad_phrases = [
        ("lettering on folded paper", "poised in center", "banned word 'lettering'"),
        ("alphabet strip beside desk", "resting flat", "banned word 'alphabet'"),
        ("printed letters on envelope", "resting flat", "banned word 'printed letters'"),
        ("handwritten note on desk", "resting flat", "banned word 'handwritten'"),
        ("human face cutout in frame", "poised at center", "banned word 'human face'"),
        ("facial profile of cutout", "poised at center", "banned word 'facial'"),
        ("two crowd faces on paper", "poised at center", "banned word 'faces'"),
        ("stacked wedges bracing pedestal", "resting cleanly", "abstract geometric riddle 'stacked wedges'"),
        ("jammed gears inside corner", "resting cleanly", "abstract geometric riddle 'jammed gears'"),
        ("scale with unequal hanging trays", "tilted aside", "abstract geometric riddle 'unequal hanging trays'"),
        ("Geometric paper blocks scattered on card", "poised at center", "abstract geometric riddle 'geometric'"),
        ("Geometric paper tiles beside ruler", "poised at center", "abstract geometric riddle 'geometric'"),
    ]
    for subj, pose, expected in bad_phrases:
        bad_shot = [
            {
                **clean_shots[0],
                "subject": subj,
                "pose": pose,
                "still_prompt": fp_mod.still_prompt(subj, pose, "mustard", "medium"),
            }
        ]
        errs = fp_mod.lint_flow_plan(bad_shot, script)
        joined = "\n".join(errs).lower()
        assert expected in joined, f"Expected {expected!r} in {errs}"


def test_framing_streak_autofix_never_fails_llm_batch(monkeypatch, tmp_path: Path):
    from pipeline import flow_pack as fp_mod
    from pipeline import state as state_mod

    def _tmp_project_dir(slug: str) -> Path:
        d = tmp_path / "projects" / slug
        d.mkdir(parents=True, exist_ok=True)
        return d

    monkeypatch.setattr(fp_mod, "project_dir", _tmp_project_dir)
    monkeypatch.setattr(state_mod, "project_dir", _tmp_project_dir)

    beats = [
        VisualBeat(
            beat_id=f"B{i:02d}",
            chapter="Hook" if i <= 2 else ("Ending" if i >= 11 else f"Body {(i - 2) // 3 + 1}"),
            narration=f"Beat {i} shows citizens checking plain evidence at a long conference table before answering carefully in front of everyone.",
            duration_est_sec=20,
            asset_type="still",
            subject=f"Conference table {i}",
            action="Static cutout",
            props=["table"],
            framing="overhead_medium",
            mood="focused",
            narrator_present=False,
            is_short_highlight=(3 <= i <= 6),
        )
        for i in range(1, 13)
    ]
    script = ExpandedScript(
        project_slug="framing-autofix-test",
        source_video_ids=["v_frame"],
        working_title="Framing Autofix Test",
        alt_titles=[],
        new_hook_rationale="Hook",
        short_title="Framing #Shorts",
        estimated_word_count=sum(len(b.narration.split()) for b in beats),
        beats=beats,
    )

    calls = {"n": 0}

    def fake_all_medium_llm(models, system_instruction, prompt, schema_cls, stage="flow_pack", ctx=None, progress_pct=None):
        calls["n"] += 1
        payload = json.loads(prompt.split(":\n", 1)[1])
        batch_shots = payload["shots"]
        items = []
        dists_iter = 0
        motifs_cycle = ("desk_pen", "scale", "bars", "mask", "stamp", "pillars", "shield", "doors", "pedestal", "step_down", "spotlight", "crowd_one")
        motif_objs = {
            "desk_pen": "pen", "scale": "scale", "bars": "bars", "mask": "mask",
            "stamp": "stamp", "pillars": "pillars", "shield": "shield", "doors": "doors",
            "pedestal": "pedestal", "step_down": "tiers", "spotlight": "beam", "crowd_one": "figures",
        }
        medium_extras = (
            "inkwell glass bottle",
            "brass balance ruler",
            "heavy prison hinge",
            "folded theater cape",
            "wax administrative seal",
            "marble facade column",
            "stitched armor breastplate",
            "arched pine frame",
            "tall marble plinth",
            "stepped plaster terrace",
            "sage green spanning bridge",
            "clustered bench crowd",
        )
        for idx, sh in enumerate(batch_shots):
            is_final = sh["is_final_shot"]
            is_pen = bool(sh.get("is_penultimate_shot")) and not is_final
            is_anim = idx in {0, 3, 5, 10} and not is_final
            m_tag = "desk_pen" if is_final else ("bridge" if is_pen else motifs_cycle[idx % len(motifs_cycle)])
            if m_tag == "pedestal":
                m_tag = "custom"
            obj_word = "bridge" if m_tag == "bridge" else motif_objs.get(m_tag, "block")
            extra = medium_extras[idx % len(medium_extras)]
            if is_final:
                subj = f"sage green {obj_word} beside checklist card {sh['id']}"
            elif is_pen:
                subj = f"one sage green figure beside {obj_word} and {extra} {sh['id']}"
            elif is_anim:
                subj = f"one terracotta figure beside {obj_word} and {extra} {sh['id']}"
            else:
                subj = f"{extra} facing {obj_word} cutout {sh['id']}"
            items.append(
                fp_mod._LLMShotItem(
                    id=sh["id"],
                    motif=m_tag,
                    subject=subj,
                    pose="standing apart on open cream" if is_final else "angled toward center",
                    accent="sage green" if (is_final or is_pen) else "terracotta",
                    distance="medium",  # Every single shot repeats 'medium'
                    anchor_noun=f"prop_{sh['id'].lower()}",
                    animate=is_anim,
                    motion_type="translate",
                    motion=(
                        (f"The sage green figure {sh['id']} steps slightly aside" if is_pen else f"The terracotta figure {sh['id']} steps slightly aside")
                        if is_anim
                        else ""
                    ),
                    callback_of="S01" if is_final else None,
                )
            )
        return fp_mod._LLMShotBatch(shots=items), models[0]

    monkeypatch.setattr(fp_mod, "generate_structured_with_fallback", fake_all_medium_llm)
    shots, fallbacks = fp_mod.plan_flow_shots_llm(script)
    assert calls["n"] == 1
    assert fallbacks == []
    for i in range(2, len(shots)):
        assert not (shots[i - 2]["distance"] == shots[i - 1]["distance"] == shots[i]["distance"])
    assert fp_mod.lint_flow_plan(shots, " ".join(b.narration for b in beats)) == []


def test_single_shot_repair_and_per_shot_fallback_preserve_valid_llm_shots(monkeypatch, tmp_path: Path):
    from pipeline import flow_pack as fp_mod
    from pipeline import state as state_mod

    def _tmp_project_dir(slug: str) -> Path:
        d = tmp_path / "projects" / slug
        d.mkdir(parents=True, exist_ok=True)
        return d

    monkeypatch.setattr(fp_mod, "project_dir", _tmp_project_dir)
    monkeypatch.setattr(state_mod, "project_dir", _tmp_project_dir)

    beats = [
        VisualBeat(
            beat_id=f"B{i:02d}",
            chapter="Hook" if i <= 2 else ("Ending" if i >= 11 else f"Body {(i - 2) // 3 + 1}"),
            narration=f"Beat {i} tells how engineers weighed written warnings before a cold morning launch and reported facts honestly to everyone.",
            duration_est_sec=20,
            asset_type="still",
            subject=f"Launch card {i}",
            action="Static cutout",
            props=["card"],
            framing="overhead_medium",
            mood="tense",
            narrator_present=False,
            is_short_highlight=(3 <= i <= 6),
        )
        for i in range(1, 13)
    ]
    script = ExpandedScript(
        project_slug="single-repair-test",
        source_video_ids=["v_rep"],
        working_title="Single Shot Repair Test",
        alt_titles=[],
        new_hook_rationale="Hook",
        short_title="Repair #Shorts",
        estimated_word_count=sum(len(b.narration.split()) for b in beats),
        beats=beats,
    )

    # Case A: Only S03 fails on attempt 1 ('rising' in STILL); Attempt 2 must target ONLY S03 with before/after hint
    prompts_a: list[str] = []
    motif_objs = {
        "desk_pen": "pen", "scale": "scale", "bars": "bars", "mask": "mask",
        "stamp": "stamp", "pillars": "pillars", "shield": "shield", "doors": "doors",
        "pedestal": "pedestal", "step_down": "tiers", "spotlight": "beam", "crowd_one": "figures",
    }

    repair_extras = (
        "oak bureau inkwell",
        "weighted brass tray",
        "cold launch gantry",
        "folded disguise cloth",
        "official registry seal",
        "tall gallery facade",
        "curved defensive plate",
        "arched hallway portal",
        "tiered studio platform",
        "narrow plaster ramp",
        "sage green spanning bridge",
        "huddled civic forum",
    )

    def fake_repair_s03(models, system_instruction, prompt, schema_cls, stage="flow_pack", ctx=None, progress_pct=None):
        prompts_a.append(prompt)
        payload = json.loads(prompt.split(":\n", 1)[1])
        batch_shots = payload["shots"]
        dists = ("wide", "medium", "close")
        motifs_cycle = ("desk_pen", "scale", "bars", "mask", "stamp", "pillars", "shield", "doors", "pedestal", "step_down", "spotlight", "crowd_one")
        items = []
        for idx, sh in enumerate(batch_shots):
            sid = sh["id"]
            is_final = sh["is_final_shot"]
            is_pen = bool(sh.get("is_penultimate_shot")) and not is_final
            m_tag = "desk_pen" if is_final else ("bridge" if is_pen else motifs_cycle[idx % len(motifs_cycle)])
            if m_tag == "pedestal":
                m_tag = "custom"
            obj_word = "bridge" if m_tag == "bridge" else motif_objs.get(m_tag, "block")
            s_idx = (int(sid[1:]) - 1) if sid[1:].isdigit() else idx
            extra = repair_extras[s_idx % len(repair_extras)]
            if len(prompts_a) == 1 and sid == "S03":
                subj = f"terracotta rocket rising above charcoal {obj_word} {sid}"
                pose = "angled upward at center"
            elif len(prompts_a) > 1:
                assert [s["id"] for s in batch_shots] == ["S03"]
                assert "rising" in prompt and "S03" in prompt
                m_tag = "bars"
                obj_word = motif_objs[m_tag]
                subj = f"terracotta rocket poised above charcoal {obj_word} {sid}"
                pose = "resting cleanly at center"
            elif sid == "S01":
                subj = f"custom ai charcoal cutout beside {obj_word} {sid}"
                pose = "poised cleanly at center"
            elif is_final:
                subj = f"sage green {obj_word} beside checklist card {sid}"
                pose = "standing apart on open cream"
            elif is_pen:
                subj = f"sage green cutout beside {obj_word} and {extra} {sid}"
                pose = "poised cleanly at center"
            else:
                subj = f"{extra} near charcoal cutout and {obj_word} {sid}"
                pose = "poised cleanly at center"
            is_anim = (len(prompts_a) == 1 and idx in {0, 3, 5, 10}) and not is_final
            items.append(
                fp_mod._LLMShotItem(
                    id=sid,
                    motif=m_tag,
                    subject=subj,
                    pose=pose,
                    accent="sage green" if (is_final or is_pen) else "charcoal",
                    distance=dists[idx % 3],
                    anchor_noun=f"prop_{sid.lower()}",
                    animate=is_anim,
                    motion_type="translate",
                    motion=(f"The sage green cutout {sid} steps toward the {obj_word}" if (is_anim and is_pen) else (f"The charcoal cutout {sid} steps toward the {obj_word}" if is_anim else "")),
                    callback_of="S01" if is_final else None,
                )
            )
        return fp_mod._LLMShotBatch(shots=items), models[0]

    monkeypatch.setattr(fp_mod, "generate_structured_with_fallback", fake_repair_s03)
    shots_a, fb_a = fp_mod.plan_flow_shots_llm(script)
    assert len(prompts_a) == 2
    assert fb_a == []
    assert "rising" not in shots_a[2]["still_prompt"].lower()
    assert "poised above charcoal bars s03" in shots_a[2]["still_prompt"].lower()
    assert "custom ai charcoal cutout beside pen s01" in shots_a[0]["still_prompt"].lower()

    # Case B: S03 fails on ALL 3 attempts; valid AI shots must be preserved and only S03 falls back
    prompts_b: list[str] = []

    def fake_persistent_bad_s03(models, system_instruction, prompt, schema_cls, stage="flow_pack", ctx=None, progress_pct=None):
        prompts_b.append(prompt)
        payload = json.loads(prompt.split(":\n", 1)[1])
        batch_shots = payload["shots"]
        dists = ("wide", "medium", "close")
        motifs_cycle = ("desk_pen", "scale", "bars", "mask", "stamp", "pillars", "shield", "doors", "pedestal", "step_down", "spotlight", "crowd_one")
        items = []
        for idx, sh in enumerate(batch_shots):
            sid = sh["id"]
            is_final = sh["is_final_shot"]
            is_pen = bool(sh.get("is_penultimate_shot")) and not is_final
            m_tag = "desk_pen" if is_final else ("bridge" if is_pen else motifs_cycle[idx % len(motifs_cycle)])
            if m_tag == "pedestal":
                m_tag = "custom"
            obj_word = "bridge" if m_tag == "bridge" else motif_objs.get(m_tag, "block")
            s_idx = (int(sid[1:]) - 1) if sid[1:].isdigit() else idx
            extra = repair_extras[s_idx % len(repair_extras)]
            if sid == "S03":
                m_tag = "bars"
                obj_word = motif_objs[m_tag]
                subj = f"terracotta rocket rising above charcoal {obj_word} {sid}"
                pose = "angled upward at center"
            elif sid == "S01":
                subj = f"custom ai charcoal cutout beside {obj_word} {sid}"
                pose = "poised cleanly at center"
            elif is_final:
                subj = f"sage green {obj_word} beside checklist card {sid}"
                pose = "standing apart on open cream"
            elif is_pen:
                subj = f"sage green cutout beside {obj_word} and {extra} {sid}"
                pose = "poised cleanly at center"
            else:
                subj = f"{extra} near charcoal cutout and {obj_word} {sid}"
                pose = "poised cleanly at center"
            is_anim = (len(prompts_b) == 1 and idx in {0, 3, 5, 10}) and not is_final
            items.append(
                fp_mod._LLMShotItem(
                    id=sid,
                    motif=m_tag,
                    subject=subj,
                    pose=pose,
                    accent="sage green" if (is_final or is_pen) else "charcoal",
                    distance=dists[idx % 3],
                    anchor_noun=f"prop_{sid.lower()}",
                    animate=is_anim,
                    motion_type="translate",
                    motion=(f"The sage green cutout {sid} steps toward the {obj_word}" if (is_anim and is_pen) else (f"The charcoal cutout {sid} steps toward the {obj_word}" if is_anim else "")),
                    callback_of="S01" if is_final else None,
                )
            )
        return fp_mod._LLMShotBatch(shots=items), models[0]

    monkeypatch.setattr(fp_mod, "generate_structured_with_fallback", fake_persistent_bad_s03)
    shots_b, fb_b = fp_mod.plan_flow_shots_llm(script)
    assert len(prompts_b) == 3
    assert len(fb_b) == 1
    assert fb_b[0]["shot_ids"] == ["S03"]
    assert "custom ai charcoal cutout beside pen s01" in shots_b[0]["still_prompt"].lower()
    assert "rising" not in shots_b[2]["still_prompt"].lower()
    assert fp_mod.lint_flow_plan(shots_b, " ".join(b.narration for b in beats)) == []


def test_motif_normalization_and_dangling_pose_autofix(monkeypatch, tmp_path: Path):
    from pipeline import flow_pack as fp_mod
    from pipeline import state as state_mod

    assert fp_mod._fix_dangling_pose("resting beside") == "resting cleanly at center"
    assert fp_mod._fix_dangling_pose("arranged across") == "arranged neatly at center"
    assert fp_mod._fix_dangling_pose("standing apart") == "standing apart"

    def _tmp_project_dir(slug: str) -> Path:
        d = tmp_path / "projects" / slug
        d.mkdir(parents=True, exist_ok=True)
        return d

    monkeypatch.setattr(fp_mod, "project_dir", _tmp_project_dir)
    monkeypatch.setattr(state_mod, "project_dir", _tmp_project_dir)

    beats = [
        VisualBeat(
            beat_id=f"B{i:02d}",
            chapter="Hook" if i <= 2 else ("Ending" if i >= 11 else f"Body {(i - 2) // 3 + 1}"),
            narration=f"Beat {i} shows an author drafting a careful note at a study desk beside an archive folder before evening.",
            duration_est_sec=20,
            asset_type="still",
            subject=f"Desk envelope {i}",
            action="Static cutout",
            props=["envelope"],
            framing="overhead_medium",
            mood="reflective",
            narrator_present=False,
            is_short_highlight=(3 <= i <= 6),
        )
        for i in range(1, 11)
    ]
    script = ExpandedScript(
        project_slug="motif-norm-test",
        source_video_ids=["v_motif"],
        working_title="Motif Norm Test",
        alt_titles=[],
        new_hook_rationale="Hook",
        short_title="Motif #Shorts",
        estimated_word_count=sum(len(b.narration.split()) for b in beats),
        beats=beats,
    )

    calls = {"n": 0}

    def fake_reused_motif_llm(models, system_instruction, prompt, schema_cls, stage="flow_pack", ctx=None, progress_pct=None):
        calls["n"] += 1
        payload = json.loads(prompt.split(":\n", 1)[1])
        batch_shots = payload["shots"]
        dists = ("wide", "medium", "close")
        items = []
        norm_extras = (
            "under oak inkwell stamp bottle",
            "near brass wax ribbon seal",
            "above slate folio document tray",
            "around linen archive string binder",
            "by amber ceramic lamp shade",
            "inside matte studio folder clasp",
            "beneath wide stitched cream envelope",
            "beyond tall ribbed column tile",
            "beside sage green spanning ally bridge",
            "along heavy metal ruler dock",
        )
        for idx, sh in enumerate(batch_shots):
            is_final = sh["is_final_shot"]
            is_pen = bool(sh.get("is_penultimate_shot")) and not is_final
            is_anim = idx in {0, 3, 5, 8}
            extra = norm_extras[idx % len(norm_extras)]
            items.append(
                fp_mod._LLMShotItem(
                    id=sh["id"],
                    motif="desk_pen",  # Repeated consecutively on every shot (>3 total)
                    subject=(
                        f"two sage green silhouettes beside study envelope {sh['id']}"
                        if is_final
                        else f"paper pen beside folded letter {extra} {sh['id']}"
                    ),
                    pose="standing apart on open cream" if is_final else "resting beside",
                    accent="sage green" if (is_final or is_pen) else "charcoal",
                    distance=dists[idx % 3],
                    anchor_noun=f"prop_{sh['id'].lower()}",
                    animate=is_anim,
                    motion_type="translate",
                    motion=(
                        f"One sage green silhouette {sh['id']} steps toward the envelope"
                        if (is_anim and is_final)
                        else (f"The paper pen {sh['id']} slides across the desk" if is_anim else "")
                    ),
                )
            )
        return fp_mod._LLMShotBatch(shots=items), models[0]

    monkeypatch.setattr(fp_mod, "generate_structured_with_fallback", fake_reused_motif_llm)
    shots, fallbacks = fp_mod.plan_flow_shots_llm(script)
    assert calls["n"] == 1
    assert fallbacks == []
    desk_pen_count = sum(1 for s in shots if s["motif"] == "desk_pen")
    assert desk_pen_count <= 3
    assert all("paper pen beside folded letter" in s["still_prompt"].lower() for s in shots[:-1])
    assert all(", resting beside, on a clean cream paper background" not in s["still_prompt"].lower() for s in shots)
    assert all("resting cleanly at center" in s["still_prompt"].lower() for s in shots[:-1])
    assert fp_mod.lint_flow_plan(shots, " ".join(b.narration for b in beats)) == []


def test_regenerate_flow_shots_single_and_bulk_preserves_other_shots_and_clears_fallback(monkeypatch, tmp_path: Path):
    from pipeline import flow_pack as fp_mod
    from pipeline import state as state_mod

    def _tmp_project_dir(slug: str) -> Path:
        d = tmp_path / "projects" / slug
        d.mkdir(parents=True, exist_ok=True)
        return d

    monkeypatch.setattr(fp_mod, "project_dir", _tmp_project_dir)
    monkeypatch.setattr(state_mod, "project_dir", _tmp_project_dir)

    slug = "selective-regen-test"
    pdir = _tmp_project_dir(slug)
    beats = [
        VisualBeat(
            beat_id=f"B{i:02d}",
            chapter="Hook" if i <= 2 else ("Ending" if i >= 11 else f"Body {(i - 2) // 3 + 1}"),
            narration=f"Beat {i} shows citizens checking ledger facts beside a courtroom bench before answering.",
            duration_est_sec=16,
            asset_type="still",
            subject=f"Courtroom ledger {i}",
            action="Static cutout",
            props=["ledger"],
            framing="overhead_medium",
            mood="focused",
            narrator_present=False,
            is_short_highlight=(3 <= i <= 6),
        )
        for i in range(1, 13)
    ]
    script = ExpandedScript(
        project_slug=slug,
        source_video_ids=["v_sel"],
        working_title="Selective Regen Test",
        alt_titles=[],
        new_hook_rationale="Hook",
        short_title="Selective #Shorts",
        estimated_word_count=sum(len(b.narration.split()) for b in beats),
        beats=beats,
    )
    write_script_outputs(pdir / "02_script", script, prefix="script")

    fp_mod.generate_flow_pack(slug, use_llm=False)
    shots_file = pdir / "05_visuals" / "flow_shots.json"
    init_data = json.loads(shots_file.read_text(encoding="utf-8"))
    init_data["llm_fallback_batches"] = [{"batch": 2, "shot_range": "S03", "shot_ids": ["S03"], "reason": "test fallback"}]
    shots_file.write_text(json.dumps(init_data, indent=2), encoding="utf-8")
    before_shots = {s["shot_id"]: dict(s) for s in init_data["shots"]}

    # 1. Single-shot LLM regeneration of S03 with instruction
    seen_prompts: list[str] = []

    def fake_selective_llm(models, system_instruction, prompt, schema_cls, stage="flow_pack", ctx=None, progress_pct=None):
        seen_prompts.append(prompt)
        payload = json.loads(prompt.split(":\n", 1)[1])
        items = []
        for sh in payload["shots"]:
            sid = sh["id"]
            req_anim = bool(sh.get("required_animate"))
            if sid == "S03":
                subj = f"charcoal courtroom bench with two warm-gray silhouettes {sid}"
                m_tag = "custom"
                acc = "charcoal"
                mot = f"One warm-gray silhouette {sid} steps beside the bench" if req_anim else ""
            elif sid.startswith("S02"):
                subj = f"terracotta tall gavel beside courtroom bench rail {sid}"
                m_tag = "custom"
                acc = "terracotta"
                mot = f"One terracotta gavel {sid} tilts beside the rail" if req_anim else ""
            else:
                subj = f"mustard archive folder stack beneath courtroom bench ledge {sid}"
                m_tag = "custom"
                acc = "mustard"
                mot = f"One archive folder {sid} slides across the ledge" if req_anim else ""
            items.append(
                fp_mod._LLMShotItem(
                    id=sid,
                    motif=m_tag,
                    subject=subj,
                    pose="seated cleanly across the center line",
                    accent="sage green" if sh.get("is_final_shot") else acc,
                    distance="medium",
                    anchor_noun=f"prop_{sid.lower()}",
                    animate=req_anim,
                    motion_type="translate",
                    motion=mot,
                )
            )
        return fp_mod._LLMShotBatch(shots=items), models[0]

    monkeypatch.setattr(fp_mod, "generate_structured_with_fallback", fake_selective_llm)
    sheet_path = fp_mod.regenerate_flow_shots(slug, ["S03"], use_llm=True, instruction="show courtroom bench")
    assert len(seen_prompts) == 1
    assert "show courtroom bench" in seen_prompts[0]
    p1 = json.loads(seen_prompts[0].split(":\n", 1)[1])
    assert [s["id"] for s in p1["shots"]] == ["S03"]

    after_single = json.loads(shots_file.read_text(encoding="utf-8"))
    assert after_single["llm_fallback_batches"] == []
    after_by_id = {s["shot_id"]: s for s in after_single["shots"]}
    assert "charcoal courtroom bench with two warm-gray silhouettes s03" in after_by_id["S03"]["still_prompt"].lower()
    for sid, orig_s in before_shots.items():
        if sid != "S03":
            assert after_by_id[sid]["subject"] == orig_s["subject"]
            assert after_by_id[sid]["still_prompt"] == orig_s["still_prompt"]
    assert "S03 |" in sheet_path.read_text(encoding="utf-8")
    assert (pdir / "05_visuals" / "flow_prompts.csv").exists()

    # 2. Bulk LLM regeneration of split S02 and S05 shots preserves S01, S03, and untouched shots
    seen_prompts.clear()
    s02_id = next(sid for sid in before_shots if sid.startswith("S02"))
    s05_id = next(sid for sid in before_shots if sid.startswith("S05"))
    fp_mod.regenerate_flow_shots(slug, [s02_id, s05_id], use_llm=True)
    p2 = json.loads(seen_prompts[0].split(":\n", 1)[1])
    assert [s["id"] for s in p2["shots"]] == [s02_id, s05_id]
    after_bulk = {s["shot_id"]: s for s in json.loads(shots_file.read_text(encoding="utf-8"))["shots"]}
    assert "courtroom bench" in after_bulk[s02_id]["still_prompt"].lower()
    assert "courtroom bench" in after_bulk[s05_id]["still_prompt"].lower()
    assert after_bulk["S01"]["still_prompt"] == before_shots["S01"]["still_prompt"]
    assert after_bulk["S03"]["still_prompt"] == after_by_id["S03"]["still_prompt"]
    for sid, orig_s in before_shots.items():
        if sid not in {s02_id, "S03", s05_id}:
            assert after_bulk[sid]["still_prompt"] == orig_s["still_prompt"]


def test_cleanup_fixes_casing_phantom_pose_squarely_and_final_shot():
    from pipeline import flow_pack as fp_mod

    # 1. Casing, redundant 'a ' strip, and phantom pose removal when noun absent from subject
    s1 = fp_mod.still_prompt("A single paper stamp", "Resting flat beside the open ledger", "charcoal", "close")
    assert "of A " not in s1 and "of a " not in s1
    assert "of charcoal single paper stamp, resting flat at center," in s1
    assert "open ledger" not in s1

    # When noun IS in subject, keep the reference while lowercasing leading word
    s2 = fp_mod.still_prompt("A paper stamp above an open ledger", "Resting flat beside the open ledger", "charcoal", "close")
    assert "beside the open ledger" in s2
    assert ", resting flat beside the open ledger," in s2

    # Technical token O-ring keeps capitalization
    s3 = fp_mod.still_prompt("O-ring seal in cutaway", "Poised flat cleanly at center", "charcoal", "close")
    assert "of charcoal O-ring seal in cutaway, poised flat cleanly at center," in s3

    # 2. 'squarely' stripped silently without failing linter
    s4 = fp_mod.still_prompt("Laid squarely on tray", "Positioned squarely across center", "mustard", "medium")
    assert "squarely" not in s4.lower()
    shot_sq = [
        {
            "shot_id": "S01",
            "script_line": "Plain spoken test script",
            "hold_s": 6,
            "motif": "custom",
            "subject": "one terracotta figure laid squarely beside table",
            "pose": "poised squarely across center",
            "accent": "terracotta",
            "distance": "medium",
            "animate": False,
            "asset_type": "still",
            "animate_prompt": "no",
            "still_prompt": fp_mod.still_prompt("one terracotta figure laid squarely beside table", "poised squarely across center", "terracotta", "medium"),
        }
    ]
    errs_sq = fp_mod.lint_flow_plan(shot_sq, "Plain spoken test script. " * 20)
    assert not any("squarely" in e.lower() for e in errs_sq)

    # 3. Final shot enforces animate=True + sage-green human silhouette standing apart (never blank/white sheet)
    end_shot = {
        "shot_id": "S12",
        "subject": "A single blank sheet of white paper resting alone",
        "pose": "poised cleanly in center",
        "accent": "mustard",
        "accent_color": "mustard",
        "distance": "close",
        "animate": False,
        "asset_type": "still",
        "motion": None,
        "animate_prompt": "no",
        "still_prompt": "old",
        "prompt": "old",
    }
    fp_mod._force_final_sage_green(end_shot)
    assert end_shot["accent"] == "sage green"
    assert end_shot["animate"] is True
    assert end_shot["asset_type"] == "video"
    assert "blank sheet" not in end_shot["still_prompt"].lower()
    assert "white paper" not in end_shot["still_prompt"].lower()
    assert "silhouette" in end_shot["still_prompt"].lower()
    assert "sage green" in end_shot["still_prompt"].lower()

    # 4. _rebalance_animation_budget protects final shot animation while trimming excess
    pool = [
        {
            "shot_id": f"S{i:02d}",
            "subject": f"silhouette {i}",
            "pose": "standing apart",
            "still_prompt": fp_mod.still_prompt(f"silhouette {i}", "standing apart", "terracotta", "wide"),
            "animate": i in {1, 4, 6, 8, 12},
            "asset_type": "video" if i in {1, 4, 6, 8, 12} else "still",
            "motion": f"silhouette {i} moves" if i in {1, 4, 6, 8, 12} else None,
            "animate_prompt": fp_mod.motion_prompt(f"silhouette {i} moves") if i in {1, 4, 6, 8, 12} else "no",
            "is_short_highlight": i in {3, 4, 5, 6},
        }
        for i in range(1, 13)
    ]
    fp_mod._rebalance_animation_budget(pool, {})
    assert pool[-1]["animate"] is True
    assert 4 <= sum(1 for s in pool if s["animate"]) <= 6


def test_beat_boundary_overlap_audit_and_flow_status_disabled(monkeypatch, tmp_path: Path):
    from pipeline import expand as expand_mod
    from pipeline import flow_pack as fp_mod
    from pipeline import state as state_mod

    # 1. Cross-beat boundary sentence duplication & intra-beat paragraph duplication (>60% non-stopword overlap)
    beats = [
        expand_mod.VisualBeat(
            beat_id="B01",
            chapter="Hook",
            narration=(
                "In 1943 Dietrich Bonhoeffer sealed a warning letter inside his family floorboards. "
                "The quiet crowd followed every order without asking a single question."
            ),
            duration_est_sec=15,
            asset_type="still",
            subject="Folded letter",
            action="Static cutout",
            props=["letter"],
            framing="overhead_medium",
            mood="tense",
            narrator_present=False,
            is_short_highlight=False,
        ),
        expand_mod.VisualBeat(
            beat_id="B02",
            chapter="Story",
            narration=(
                "The quiet crowd followed every order without asking any question. "
                "Later that spring, investigators knocked on the wooden door.\n\n"
                "Investigators knocked on the wooden door later that spring. "
                "He handed over the keys calmly."
            ),
            duration_est_sec=15,
            asset_type="still",
            subject="Wooden door",
            action="Static cutout",
            props=["door"],
            framing="overhead_medium",
            mood="tense",
            narrator_present=False,
            is_short_highlight=False,
        ),
        expand_mod.VisualBeat(
            beat_id="B03",
            chapter="Ending",
            narration="Stop letting the room decide for you.",
            duration_est_sec=10,
            asset_type="still",
            subject="Folded letter",
            action="Static cutout",
            props=["letter"],
            framing="closeup_cutout",
            mood="calm",
            narrator_present=False,
            is_short_highlight=False,
        ),
    ]
    script = expand_mod.ExpandedScript(
        project_slug="overlap-audit-test",
        source_video_ids=["v_overlap"],
        working_title="Overlap Audit Test",
        alt_titles=[],
        new_hook_rationale="Hook",
        short_title="Overlap #Shorts",
        estimated_word_count=sum(len(b.narration.split()) for b in beats),
        beats=beats,
    )
    audit = expand_mod.audit_script_quality(script)
    overlap_joined = "\n".join(audit["adjacent_overlap_errors"])
    assert "B02 (Story) repeats closing sentence of B01" in overlap_joined
    assert "B02 (Story) repeats closing sentence across adjacent paragraphs" in overlap_joined
    assert audit["ending_is_imperative"] is True
    assert any("not an imperative" in iss.lower() for iss in audit["issues"])

    # 2. generate_flow_pack(..., use_llm=False) emits DISABLED (Deterministic mode)
    def _tmp_project_dir(slug: str) -> Path:
        d = tmp_path / "projects" / slug
        d.mkdir(parents=True, exist_ok=True)
        return d

    monkeypatch.setattr(fp_mod, "project_dir", _tmp_project_dir)
    monkeypatch.setattr(state_mod, "project_dir", _tmp_project_dir)
    pdir = _tmp_project_dir("det-status-test")
    write_script_outputs(pdir / "02_script", script, prefix="script")
    sheet = fp_mod.generate_flow_pack("det-status-test", use_llm=False)
    assert "- **LLM Planner Status:** DISABLED (Deterministic mode)" in sheet.read_text(encoding="utf-8")


def test_v3_audit_and_flow_linter_fixes():
    from pipeline import expand as expand_mod
    from pipeline import flow_pack as fp_mod

    # 1. audit_script_quality catches v3 gaps: 'we usually assume', banned word in chapter,
    # repeated December 1942 Hook->Story, non-adjacent duplicate Challenger sentences,
    # roomful of peers + corporate budget meeting, and generic 'overruled by management'.
    beats = [
        expand_mod.VisualBeat(
            beat_id="B01",
            chapter="Hook",
            narration="In December 1942 Dietrich Bonhoeffer picked up a pen. We usually assume evil needs monsters.",
            duration_est_sec=15,
            asset_type="still",
            subject="Pen and letter",
            action="Static cutout",
            props=["pen", "letter"],
            framing="overhead_medium",
            mood="tense",
            narrator_present=False,
            is_short_highlight=False,
        ),
        expand_mod.VisualBeat(
            beat_id="B02",
            chapter="Story",
            narration="In December 1942 while still free, Bonhoeffer wrote After Ten Years.",
            duration_est_sec=15,
            asset_type="still",
            subject="Folded letter",
            action="Static cutout",
            props=["letter"],
            framing="overhead_medium",
            mood="tense",
            narrator_present=False,
            is_short_highlight=False,
        ),
        expand_mod.VisualBeat(
            beat_id="B03",
            chapter="Body 1 — The Mechanics of Compliance",
            narration="When a roomful of peers nods along to a bad proposal, people suppress honest doubts.",
            duration_est_sec=15,
            asset_type="still",
            subject="Seated group",
            action="Static cutout",
            props=["chairs"],
            framing="overhead_wide",
            mood="tense",
            narrator_present=False,
            is_short_highlight=False,
        ),
        expand_mod.VisualBeat(
            beat_id="B04",
            chapter="Body 3 — Echo Chamber",
            narration=(
                "During a corporate budget meeting nobody speaks up. "
                "On January 28, 1986, booster-contractor engineers at Morton Thiokol objected to launching Challenger in freezing temperatures."
            ),
            duration_est_sec=15,
            asset_type="still",
            subject="Meeting table",
            action="Static cutout",
            props=["table"],
            framing="overhead_wide",
            mood="tense",
            narrator_present=False,
            is_short_highlight=False,
        ),
        expand_mod.VisualBeat(
            beat_id="B04b",
            chapter="Body 4 — Disaster",
            narration="Cold weather stiffened the rubber seals along the tall booster joints.",
            duration_est_sec=15,
            asset_type="still",
            subject="Rubber ring",
            action="Static cutout",
            props=["ring"],
            framing="closeup_cutout",
            mood="tense",
            narrator_present=False,
            is_short_highlight=False,
        ),
        expand_mod.VisualBeat(
            beat_id="B05",
            chapter="Body 4 — Disaster",
            narration=(
                "Booster-contractor engineers at Morton Thiokol objected to launching Challenger in freezing temperatures on January 28, 1986. "
                "They were overruled by management before liftoff."
            ),
            duration_est_sec=15,
            asset_type="still",
            subject="Launch tower",
            action="Static cutout",
            props=["rocket"],
            framing="overhead_wide",
            mood="tense",
            narrator_present=False,
            is_short_highlight=False,
        ),
        expand_mod.VisualBeat(
            beat_id="B06",
            chapter="Ending",
            narration="The winter letter still warns every crowded room.",
            duration_est_sec=10,
            asset_type="still",
            subject="Pen and letter",
            action="Static cutout",
            props=["pen", "letter"],
            framing="closeup_cutout",
            mood="calm",
            narrator_present=False,
            is_short_highlight=False,
        ),
    ]
    script = expand_mod.ExpandedScript(
        project_slug="v3-audit-gaps",
        source_video_ids=["v_v3"],
        working_title="V3 Audit Gaps",
        alt_titles=[],
        new_hook_rationale="Hook",
        short_title="V3 #Shorts",
        estimated_word_count=sum(len(b.narration.split()) for b in beats),
        beats=beats,
    )
    audit = expand_mod.audit_script_quality(script)
    assert "we usually assume" in audit["banned_phrases_found"]
    assert "compliance" in audit["banned_phrases_found"]
    assert audit["meeting_chapters_count"] == 2
    assert any("december 1942" in e.lower() for e in audit["timeline_recap_errors"])
    assert any("january 28, 1986" in e.lower() for e in audit["timeline_recap_errors"])
    assert any("B05 (Body 4 — Disaster) repeats an earlier sentence from B04" in e for e in audit["adjacent_overlap_errors"])
    assert len(audit["generic_management_errors"]) == 1

    # 2. lint_flow_plan catches phantom moving subject noun ('file' missing while 'bench' exists)
    # and never suggests banned props ('bar graph', 'grid', 'clock') in fix hints.
    phantom_shot = [
        {
            "shot_id": "S01",
            "script_line": "Bonhoeffer faced the court bench while lettering appeared",
            "hold_s": 8,
            "motif": "custom",
            "subject": "a stepped charcoal courtroom bench with lettering",
            "pose": "poised cleanly at center",
            "accent": "charcoal",
            "distance": "wide",
            "animate": True,
            "asset_type": "video",
            "motion_type": "rotate",
            "motion": "One folded cream file opens slowly atop the bench",
            "still_prompt": fp_mod.still_prompt("a stepped charcoal courtroom bench with lettering", "poised cleanly at center", "charcoal", "wide"),
            "animate_prompt": fp_mod.motion_prompt("One folded cream file opens slowly atop the bench", motion_type="rotate"),
        }
    ]
    errs = fp_mod.lint_flow_plan(phantom_shot, "Bonhoeffer faced the court bench while lettering appeared. " * 10)
    joined_errs = "\n".join(errs).lower()
    assert "not present in the still" in joined_errs
    assert "bar graph" not in joined_errs and "grid" not in joined_errs and "clock" not in joined_errs

    # 3. _force_final_sage_green preserves valid callback_of hook pen & letter and never emits 'margin'
    cb_shot = {
        "shot_id": "S49",
        "callback_of": "S01",
        "subject": "a brass fountain pen beside a folded cream letter",
        "pose": "resting together at center",
        "accent": "mustard",
        "accent_color": "mustard",
        "distance": "close",
        "animate": False,
        "asset_type": "still",
        "motion": None,
        "animate_prompt": "no",
        "still_prompt": "old",
        "prompt": "old",
    }
    fp_mod._force_final_sage_green(cb_shot)
    assert cb_shot["accent"] == "sage green"
    assert "fountain pen beside a folded cream letter" in cb_shot["still_prompt"].lower()
    assert cb_shot["animate"] is False

    non_cb_shot = {
        "shot_id": "S49",
        "subject": "a blank sheet of white paper",
        "pose": "poised at center",
        "accent": "mustard",
        "accent_color": "mustard",
        "distance": "close",
        "animate": False,
        "asset_type": "still",
        "motion": None,
        "animate_prompt": "no",
        "still_prompt": "old",
        "prompt": "old",
    }
    fp_mod._force_final_sage_green(non_cb_shot)
    assert "margin" not in (non_cb_shot.get("motion") or "").lower()
    assert non_cb_shot["animate"] is True


def test_motif_cap_pile_preset_and_selective_fallback_clearing(monkeypatch, tmp_path: Path):
    from pipeline import flow_pack as fp_mod
    from pipeline import state as state_mod

    # 1. _normalize_motif_tags keeps custom <= 8, named <= 3, no consecutive named duplicates, visuals untouched,
    # and NEVER fabricates fake motif tags when subject does not match
    many_shots = [
        {
            "shot_id": f"S{i:02d}",
            "motif": "custom" if i % 2 == 0 else "desk_pen",
            "subject": f"unique paper pen scale bars mask stamp shield cutout {i}",
            "still_prompt": f"Overhead medium shot of unique paper pen scale bars mask stamp shield cutout {i}, poised at center, on a clean cream paper background.",
        }
        for i in range(1, 20)
    ]
    assert fp_mod.max_custom_shots() >= 20
    fp_mod._normalize_motif_tags(many_shots, {}, max_custom=8)
    motif_counts: dict[str, int] = {}
    for idx, sh in enumerate(many_shots):
        m = sh["motif"]
        motif_counts[m] = motif_counts.get(m, 0) + 1
        assert sh["subject"] == f"unique paper pen scale bars mask stamp shield cutout {idx + 1}"
        if idx > 0 and m != "custom":
            assert m != many_shots[idx - 1]["motif"]
        assert fp_mod._subject_matches_motif(sh["subject"], m)
    assert motif_counts.get("custom", 0) <= 8
    for m, cnt in motif_counts.items():
        if m != "custom":
            assert cnt <= 3

    # 2. MOTIF_PRESETS["pile"] variants 1, 2, 3 all pass lint_flow_plan with pile's motion
    pile = fp_mod.MOTIF_PRESETS["pile"]
    for idx, (subj, pose, dist) in enumerate(pile["variants"], start=1):
        shot = [
            {
                "shot_id": f"S0{idx}",
                "script_line": "Paper folders pile up quickly",
                "hold_s": 8,
                "motif": "pile",
                "subject": subj,
                "pose": pose,
                "accent": pile["accent"],
                "distance": dist,
                "animate": True,
                "asset_type": "video",
                "motion_type": "translate",
                "motion": pile["motion"],
                "still_prompt": fp_mod.still_prompt(subj, pose, pile["accent"], dist),
                "animate_prompt": fp_mod.motion_prompt(pile["motion"], motion_type="translate"),
            }
        ]
        assert fp_mod.lint_flow_plan(shot, "Paper folders pile up quickly. " * 10) == []

    # 3. Selective regeneration clears is_fallback on regenerated shots and preserves remaining fallbacks
    def _tmp_project_dir(slug: str) -> Path:
        d = tmp_path / "projects" / slug
        d.mkdir(parents=True, exist_ok=True)
        return d

    monkeypatch.setattr(fp_mod, "project_dir", _tmp_project_dir)
    monkeypatch.setattr(state_mod, "project_dir", _tmp_project_dir)

    slug = "clear-fallback-test"
    pdir = _tmp_project_dir(slug)
    beats = [
        VisualBeat(
            beat_id=f"B{i:02d}",
            chapter="Hook" if i <= 2 else ("Ending" if i >= 11 else f"Body {(i - 2) // 3 + 1}"),
            narration=f"Beat {i} shows citizens checking archive records beside a quiet desk before speaking.",
            duration_est_sec=16,
            asset_type="still",
            subject=f"Archive desk {i}",
            action="Static cutout",
            props=["desk"],
            framing="overhead_medium",
            mood="focused",
            narrator_present=False,
            is_short_highlight=(3 <= i <= 6),
        )
        for i in range(1, 13)
    ]
    script = ExpandedScript(
        project_slug=slug,
        source_video_ids=["v_fb"],
        working_title="Clear Fallback Test",
        alt_titles=[],
        new_hook_rationale="Hook",
        short_title="Fallback #Shorts",
        estimated_word_count=sum(len(b.narration.split()) for b in beats),
        beats=beats,
    )
    write_script_outputs(pdir / "02_script", script, prefix="script")
    fp_mod.generate_flow_pack(slug, use_llm=False)

    shots_file = pdir / "05_visuals" / "flow_shots.json"
    init_data = json.loads(shots_file.read_text(encoding="utf-8"))
    s04_id = next(s["shot_id"] for s in init_data["shots"] if s["shot_id"].startswith("S04"))
    init_data["llm_fallback_batches"] = [
        {"batch": 1, "shot_range": f"S03, {s04_id}", "shot_ids": ["S03", s04_id], "reason": "simulated fallback"}
    ]
    for sh in init_data["shots"]:
        sh["is_fallback"] = sh["shot_id"] in {"S03", s04_id}
    shots_file.write_text(json.dumps(init_data, indent=2), encoding="utf-8")

    def fake_regen_llm(models, system_instruction, prompt, schema_cls, stage="flow_pack", ctx=None, progress_pct=None):
        payload = json.loads(prompt.split(":\n", 1)[1])
        items = []
        for sh in payload["shots"]:
            sid = sh["id"]
            req_anim = bool(sh.get("required_animate"))
            if sid == s04_id:
                subj = f"mustard brass magnifying lens over folded parchment card {sid}"
                mot = f"The mustard magnifying lens {sid} slides over the card" if req_anim else ""
                acc = "mustard"
            else:
                subj = f"charcoal archive folder with two cream slips {sid}"
                mot = f"One cream slip {sid} slides beside the folder" if req_anim else ""
                acc = "charcoal"
            items.append(
                fp_mod._LLMShotItem(
                    id=sid,
                    motif="custom",
                    subject=subj,
                    pose="poised cleanly at center",
                    accent="sage green" if sh.get("is_final_shot") else acc,
                    distance="medium",
                    animate=req_anim,
                    motion_type="translate",
                    motion=mot,
                )
            )
        return fp_mod._LLMShotBatch(shots=items), models[0]

    monkeypatch.setattr(fp_mod, "generate_structured_with_fallback", fake_regen_llm)

    # Regenerate only S03: S03 clears is_fallback=False, S04_a stays is_fallback=True
    fp_mod.regenerate_flow_shots(slug, ["S03"], use_llm=True)
    mid_data = json.loads(shots_file.read_text(encoding="utf-8"))
    mid_by_id = {s["shot_id"]: s for s in mid_data["shots"]}
    assert mid_by_id["S03"]["is_fallback"] is False
    assert mid_by_id[s04_id]["is_fallback"] is True
    assert [fb["shot_ids"] for fb in mid_data["llm_fallback_batches"]] == [[s04_id]]

    # Regenerate s04_id: all fallbacks cleared and sheet shows OK
    sheet_path = fp_mod.regenerate_flow_shots(slug, [s04_id], use_llm=True)
    fin_data = json.loads(shots_file.read_text(encoding="utf-8"))
    assert fin_data["llm_fallback_batches"] == []
    assert all(s["is_fallback"] is False for s in fin_data["shots"])
    assert "- **LLM Planner Status:** OK (All batches AI-planned)" in sheet_path.read_text(encoding="utf-8")


def test_script_and_flow_leak_fixes_regression():
    from pipeline import expand as expand_mod
    from pipeline import flow_pack as fp_mod

    # 1. Visual self-refs ban paper dolls / paper figures / wooden desk; same-section P1 vs P3 overlap;
    # spelled-out dates; and Tool turning-point tie-in
    beats = [
        expand_mod.VisualBeat(
            beat_id="B01",
            chapter="Hook",
            narration=(
                "In December 1942 Dietrich Bonhoeffer saw paper dolls and paper figures on a wooden desk. "
                "The quiet letter warned his closest allies."
            ),
            duration_est_sec=15,
            asset_type="still",
            subject="Pen and letter",
            action="Static cutout",
            props=["pen", "letter"],
            framing="closeup_cutout",
            mood="tense",
            narrator_present=False,
            is_short_highlight=True,
        ),
        expand_mod.VisualBeat(
            beat_id="B02",
            chapter="Body 1 — Asch",
            narration="Solomon Asch found that a single dissenting ally dropped conformity errors sharply to five percent.",
            duration_est_sec=15,
            asset_type="still",
            subject="Table row",
            action="Static cutout",
            props=["table"],
            framing="overhead_medium",
            mood="hopeful",
            narrator_present=False,
            is_short_highlight=False,
        ),
        expand_mod.VisualBeat(
            beat_id="B03",
            chapter="Body 3 — Challenger",
            narration=(
                "On January 28, 1986, Space Shuttle Challenger broke apart seventy-three seconds after liftoff because Morton Thiokol executives overruled booster engineers."
            ),
            duration_est_sec=15,
            asset_type="still",
            subject="Rocket",
            action="Static cutout",
            props=["rocket"],
            framing="overhead_wide",
            mood="tense",
            narrator_present=False,
            is_short_highlight=False,
        ),
        expand_mod.VisualBeat(
            beat_id="B04",
            chapter="Body 3 — Challenger",
            narration="Field managers prioritized launch deadlines ahead of cold weather warnings.",
            duration_est_sec=15,
            asset_type="still",
            subject="Stamp",
            action="Static cutout",
            props=["stamp"],
            framing="closeup_cutout",
            mood="tense",
            narrator_present=False,
            is_short_highlight=False,
        ),
        expand_mod.VisualBeat(
            beat_id="B05",
            chapter="Body 3 — Challenger",
            narration=(
                "On January twenty eighth nineteen eighty six, Space Shuttle Challenger broke apart seventy-three seconds after liftoff when Morton Thiokol executives overruled booster engineers."
            ),
            duration_est_sec=15,
            asset_type="still",
            subject="Pile",
            action="Static cutout",
            props=["pile"],
            framing="overhead_wide",
            mood="tense",
            narrator_present=False,
            is_short_highlight=False,
        ),
        expand_mod.VisualBeat(
            beat_id="B06",
            chapter="Tool",
            narration="Keep a quiet private journal every Sunday evening before bed and drink cold water.",
            duration_est_sec=15,
            asset_type="still",
            subject="Journal",
            action="Static cutout",
            props=["journal"],
            framing="closeup_cutout",
            mood="calm",
            narrator_present=False,
            is_short_highlight=False,
        ),
        expand_mod.VisualBeat(
            beat_id="B07",
            chapter="Ending",
            narration="Writing in December nineteen forty two, Bonhoeffer warned every room. A folded letter outlasts silence.",
            duration_est_sec=15,
            asset_type="still",
            subject="Pen and letter",
            action="Static cutout",
            props=["pen", "letter"],
            framing="closeup_cutout",
            mood="calm",
            narrator_present=False,
            is_short_highlight=False,
        ),
    ]
    script = expand_mod.ExpandedScript(
        project_slug="leak-regression",
        source_video_ids=["v_leak"],
        working_title="Leak Regression",
        alt_titles=[],
        new_hook_rationale="Hook",
        short_title="Leak #Shorts",
        verify_list=[expand_mod.VerifyItem(claim="Asch 1951", confidence="high", source_to_check="Asch 1951")],
        estimated_word_count=sum(len(b.narration.split()) for b in beats),
        beats=beats,
    )
    audit = expand_mod.audit_script_quality(script)
    for leaked in ("paper dolls", "paper figures", "wooden desk"):
        assert leaked in audit["visual_refs_found"]
    assert any("january 28" in e.lower() and "1986" in e.lower() for e in audit["timeline_recap_errors"])
    assert any("december 1942" in e.lower() for e in audit["timeline_recap_errors"])
    assert any("B05 (Body 3 — Challenger)" in e for e in audit["adjacent_overlap_errors"])
    assert len(audit["tool_turning_point_errors"]) == 1

    # When Tool explicitly ties to the empirical turning point (ally / Asch), tool_turning_point_errors is empty
    beats[5].narration = (
        "Like Solomon Asch's single ally who cut conformity to five percent, pair up with one trusted ally before a tough vote."
    )
    audit_fixed_tool = expand_mod.audit_script_quality(script)
    assert audit_fixed_tool["tool_turning_point_errors"] == []

    # 2. Double-color prevention in still_prompt & duplicate "cream paper" removal in motion_prompt
    s_chairs = fp_mod.still_prompt("five identical gray chairs", "arranged in a circle", "mustard", "wide")
    assert "mustard identical gray" not in s_chairs.lower()
    assert "five identical gray chairs" in s_chairs.lower()

    s_cream = fp_mod.still_prompt("three plain cream circular shapes", "stacked neatly at center", "terracotta", "medium")
    assert "terracotta plain cream" not in s_cream.lower()
    assert "three plain cream circular shapes" in s_cream.lower()

    m_clean = fp_mod.motion_prompt("The sage green silhouette steps cleanly apart across the open cream paper")
    assert "cream paper" not in m_clean.lower()
    assert m_clean.lower().count("flat paper surface") == 1

    # 3. Motif-to-Subject check rejects fake motif tags; _normalize_motif_tags never fabricates fake motifs
    fake_shots = [
        ("bridge", "one charcoal pillar collapsing against base"),
        ("doors", "a stepped courtroom bench with gray cutouts"),
        ("bars", "two faceless silhouettes beside a table"),
        ("phone_bubbles", "three hollow terracotta circles around a wall"),
        ("sprout", "one warm-gray figure atop three paper tiers"),
    ]
    for idx, (bad_motif, subj) in enumerate(fake_shots, start=1):
        sh = {
            "shot_id": f"S{idx:02d}",
            "script_line": "Citizens checked facts carefully",
            "hold_s": 8,
            "motif": bad_motif,
            "subject": subj,
            "pose": "poised cleanly at center",
            "accent": "charcoal",
            "distance": "medium",
            "animate": False,
            "asset_type": "still",
            "animate_prompt": "no",
            "still_prompt": fp_mod.still_prompt(subj, "poised cleanly at center", "charcoal", "medium"),
        }
        errs = fp_mod.lint_flow_plan([sh], "Citizens checked facts carefully. " * 20)
        assert any("fake motif tag" in e.lower() for e in errs), f"Expected fake motif tag error for {bad_motif}: {errs}"

    # _normalize_motif_tags must not assign a fake motif when custom exceeds 8
    overflow_custom = [
        {
            "shot_id": f"S{i:02d}",
            "motif": "custom",
            "subject": f"a solitary rocket launch tower {i}",
            "still_prompt": fp_mod.still_prompt(f"a solitary rocket launch tower {i}", "at center", "charcoal", "wide"),
        }
        for i in range(1, 12)
    ]
    fp_mod._normalize_motif_tags(overflow_custom, {})
    for sh in overflow_custom:
        assert fp_mod._subject_matches_motif(sh["subject"], sh["motif"])

    # 4. Ban "steps" on inanimate vehicles/objects while allowing human figures to step
    bad_step_shot = [
        {
            "shot_id": "S01",
            "script_line": "The shuttle broke apart seventy-three seconds after liftoff",
            "hold_s": 8,
            "motif": "custom",
            "subject": "one mustard paper shuttle shape above a charcoal line",
            "pose": "aligned horizontally at center",
            "accent": "mustard",
            "distance": "medium",
            "animate": True,
            "asset_type": "video",
            "motion_type": "translate",
            "motion": "the mustard shuttle steps rapidly downward",
            "still_prompt": fp_mod.still_prompt("one mustard paper shuttle shape above a charcoal line", "aligned horizontally at center", "mustard", "medium"),
            "animate_prompt": fp_mod.motion_prompt("the mustard shuttle steps rapidly downward", motion_type="translate"),
        }
    ]
    step_errs = fp_mod.lint_flow_plan(bad_step_shot, "The shuttle broke apart seventy-three seconds after liftoff. " * 20)
    assert any("inanimate object cannot use 'steps'" in e.lower() for e in step_errs)

    good_lift_shot = [{**bad_step_shot[0], "motion": "The mustard shuttle lifts cleanly upward", "animate_prompt": fp_mod.motion_prompt("The mustard shuttle lifts cleanly upward", motion_type="translate")}]
    assert fp_mod.lint_flow_plan(good_lift_shot, "The shuttle broke apart seventy-three seconds after liftoff. " * 20) == []

    # 5. Reject pose repeating subject, motif-slug leaks in motion, O-ring false-match on speech_bubble,
    # and ensure _force_final_sage_green replaces 'black' with 'sage green' in still_prompt
    dup_pose_shot = [
        {
            "shot_id": "S01",
            "script_line": "Citizens checked facts carefully",
            "hold_s": 8,
            "motif": "desk_pen",
            "subject": "vintage black fountain pen resting on a cream paper sheet",
            "pose": "vintage black fountain pen resting on a cream paper sheet",
            "accent": "mustard",
            "distance": "close",
            "animate": True,
            "asset_type": "video",
            "motion_type": "translate",
            "motion": "Desk_pen slides cleanly forward",
            "still_prompt": fp_mod.still_prompt("vintage black fountain pen resting on a cream paper sheet", "poised cleanly", "mustard", "close"),
            "animate_prompt": fp_mod.motion_prompt("Desk_pen slides cleanly forward", motion_type="translate"),
        }
    ]
    dup_errs = "\n".join(fp_mod.lint_flow_plan(dup_pose_shot, "Citizens checked facts carefully. " * 20)).lower()
    assert "pose repeats subject" in dup_errs
    assert "banned word 'desk_pen'" in dup_errs
    assert not fp_mod._subject_matches_motif("terracotta rubber O-ring paper gasket cutout", "speech_bubble")

    fin_cb = {
        "shot_id": "S53",
        "motif": "desk_pen",
        "subject": "vintage black fountain pen resting across a folded letter sheet",
        "pose": "angled diagonally at center",
        "accent": "sage green",
        "distance": "close",
        "animate": False,
        "asset_type": "still",
    }
    fp_mod._force_final_sage_green(fin_cb, hook_shot={"shot_id": "S01", "motif": "desk_pen", "subject": "vintage black fountain pen resting on a cream paper sheet", "pose": "angled at center", "distance": "close"})
    assert "sage green" in fin_cb["still_prompt"].lower()

    # 6. Additional real-audit leaks: table_row fracture-lines false match, flickering/reversing/splitting in STILL,
    # duplicate posture in subject+pose, custom fountain-pen smuggling, near-duplicate STILL subjects, and penultimate shot rules
    assert not fp_mod._subject_matches_motif("external fuel tank paper cutout with charcoal fracture lines", "table_row")

    leak_batch = [
        {
            "shot_id": "S01",
            "script_line": "Citizens checked facts carefully",
            "hold_s": 8,
            "motif": "desk_pen",
            "subject": "mustard study desk with a flickering candle and lamp",
            "pose": "resting flat at center",
            "accent": "mustard",
            "distance": "wide",
            "animate": True,
            "asset_type": "video",
            "motion_type": "translate",
            "motion": "The mustard lamp slides gently",
            "still_prompt": fp_mod.still_prompt("mustard study desk with a flickering candle and lamp", "resting flat at center", "mustard", "wide"),
            "animate_prompt": fp_mod.motion_prompt("The mustard lamp slides gently", motion_type="translate"),
        },
        {
            "shot_id": "S02",
            "script_line": "Citizens checked facts carefully",
            "hold_s": 8,
            "motif": "sprout",
            "subject": "sage green paper sprout resting flat in center",
            "pose": "resting flat without marks",
            "accent": "sage green",
            "distance": "close",
            "animate": False,
            "asset_type": "still",
            "animate_prompt": "no",
            "still_prompt": fp_mod.still_prompt("sage green paper sprout resting flat in center", "resting flat without marks", "sage green", "close"),
        },
        {
            "shot_id": "S03",
            "script_line": "Citizens checked facts carefully",
            "hold_s": 8,
            "motif": "custom",
            "subject": "vintage fountain pen with a sage green nib on a slip",
            "pose": "angled diagonally at center",
            "accent": "sage green",
            "distance": "medium",
            "animate": False,
            "asset_type": "still",
            "animate_prompt": "no",
            "still_prompt": fp_mod.still_prompt("vintage fountain pen with a sage green nib on a slip", "angled diagonally at center", "sage green", "medium"),
        },
        {
            "shot_id": "S04",
            "script_line": "Citizens checked facts carefully",
            "hold_s": 8,
            "motif": "pillars",
            "subject": "vintage fountain pen with a sage green nib on a slip",
            "pose": "angled diagonally at center",
            "accent": "sage green",
            "distance": "wide",
            "animate": False,
            "asset_type": "still",
            "animate_prompt": "no",
            "still_prompt": fp_mod.still_prompt("vintage fountain pen with a sage green nib on a slip", "angled diagonally at center", "sage green", "wide"),
        },
        {
            "shot_id": "S05",
            "script_line": "Citizens checked facts carefully",
            "hold_s": 8,
            "motif": "island",
            "subject": "charcoal isolated paper island beside shore",
            "pose": "spaced cleanly at center",
            "accent": "charcoal",
            "distance": "medium",
            "animate": True,
            "asset_type": "video",
            "motion_type": "translate",
            "motion": "The paper island slides slowly",
            "still_prompt": fp_mod.still_prompt("charcoal isolated paper island beside shore", "spaced cleanly at center", "charcoal", "medium"),
            "animate_prompt": fp_mod.motion_prompt("The paper island slides slowly", motion_type="translate"),
        },
        {
            "shot_id": "S06",
            "script_line": "Citizens checked facts carefully",
            "hold_s": 8,
            "motif": "desk_pen",
            "subject": "sage green fountain pen on a cream paper slip",
            "pose": "angled diagonally at center",
            "accent": "sage green",
            "distance": "wide",
            "animate": False,
            "asset_type": "still",
            "animate_prompt": "no",
            "callback_of": "S01",
            "still_prompt": fp_mod.still_prompt("sage green fountain pen on a cream paper slip", "angled diagonally at center", "sage green", "wide"),
        },
    ]
    batch_errs_6 = "\n".join(
        fp_mod.lint_flow_plan(
            leak_batch,
            "Citizens checked facts carefully. " * 45,
            is_batch=True,
            check_final_accent=True,
        )
    ).lower()
    assert "kinetic motion verb 'flickering'" in batch_errs_6
    assert "duplicates posture" in batch_errs_6
    assert "smuggles 'desk_pen'" in batch_errs_6
    assert "penultimate shot must visibly include 'sage green'" in batch_errs_6
    assert "not 'island'" in batch_errs_6
    assert "s06: duplicate still" not in batch_errs_6
    assert fp_mod.STILL_MOTION_VERB_RE.search("reversing expression")
    assert fp_mod.STILL_MOTION_VERB_RE.search("splitting apart")

    near_dup_shots = [
        {
            "shot_id": "S01",
            "script_line": "Citizens checked facts carefully",
            "hold_s": 8,
            "motif": "bridge",
            "subject": "sage green paper bridge arch spanning across two ledges",
            "pose": "anchored cleanly at center",
            "accent": "sage green",
            "distance": "wide",
            "animate": False,
            "asset_type": "still",
            "animate_prompt": "no",
            "still_prompt": fp_mod.still_prompt("sage green paper bridge arch spanning across two ledges", "anchored cleanly at center", "sage green", "wide"),
        },
        {
            "shot_id": "S02",
            "script_line": "Citizens checked facts carefully",
            "hold_s": 8,
            "motif": "bridge",
            "subject": "sage green paper bridge arch spanning across a wide ledges gap",
            "pose": "angled diagonally at center",
            "accent": "sage green",
            "distance": "close",
            "animate": False,
            "asset_type": "still",
            "animate_prompt": "no",
            "still_prompt": fp_mod.still_prompt("sage green paper bridge arch spanning across a wide ledges gap", "angled diagonally at center", "sage green", "close"),
        },
    ]
    near_dup_errs = "\n".join(fp_mod.lint_flow_plan(near_dup_shots, "Citizens checked facts carefully. " * 45, is_batch=True, check_final_accent=False)).lower()
    assert "duplicate still subject composition" in near_dup_errs


def test_hyperframes_html_builder_and_assemble_still_fallback(monkeypatch, tmp_path: Path):
    from pipeline import assemble as asm_mod
    from pipeline import hyperframes_render as hf_mod

    # 1. HTML / GSAP builders produce valid Paper Philosophy 16:9 and 9:16 compositions
    timeline_shots = [
        {
            "shot_id": "S01",
            "beat_id": "B01",
            "chapter": "Hook",
            "is_short_highlight": False,
            "start": 0.0,
            "duration": 10.0,
            "end": 10.0,
            "media_rel": "./assets/S01_still.jpg",
            "media_kind": "still",
            "animate": True,
            "motion": "The fountain pen slides across the cream letter sheet",
            "accent": "charcoal",
        },
        {
            "shot_id": "S02",
            "beat_id": "B02",
            "chapter": "Body 1 — First Proof",
            "is_short_highlight": True,
            "start": 10.0,
            "duration": 12.0,
            "end": 22.0,
            "media_rel": "./assets/S02_still.jpg",
            "media_kind": "still",
            "animate": False,
            "motion": "",
            "accent": "terracotta",
        },
    ]
    chapters = [
        {"id": "chap-1", "kicker": "BODY 1", "title": "First Proof", "start": 10.35, "duration": 3.4, "accent": "terracotta"}
    ]
    html_16x9 = hf_mod.build_hyperframes_16x9(
        working_title="Why Smart People Conform",
        timeline_shots=timeline_shots,
        chapters=chapters,
        total_duration_sec=22.0,
    )
    assert 'data-composition-id="root"' in html_16x9
    assert 'window.__timelines["root"] = tl;' in html_16x9
    assert 'id="shot-S01"' in html_16x9 and 'id="shot-S02"' in html_16x9
    assert 'id="chap-1"' in html_16x9 and "First Proof" in html_16x9
    assert '<audio class="clip" src="./assets/narration.wav"' in html_16x9

    srt_entries = hf_mod._parse_srt_entries("1\n00:00:00,000 --> 00:00:03,500\nFirst caption line.\n")
    assert len(srt_entries) == 1 and srt_entries[0]["text"] == "First caption line."
    html_short = hf_mod.build_hyperframes_short(
        short_title="Short Hook",
        timeline_shots=timeline_shots,
        short_start=10.0,
        short_dur=12.0,
        srt_entries=srt_entries,
    )
    assert 'data-composition-id="short"' in html_short
    assert 'window.__timelines["short"] = tl;' in html_short
    assert "First caption line." in html_short

    # 2. assemble_project falls back cleanly from missing *_video.mp4 to *_still.jpg
    def _tmp_project_dir(slug: str) -> Path:
        p = tmp_path / "projects" / slug
        p.mkdir(parents=True, exist_ok=True)
        return p

    monkeypatch.setattr(asm_mod, "project_dir", _tmp_project_dir)
    from pipeline import state as st_mod
    monkeypatch.setattr(st_mod, "project_dir", _tmp_project_dir)

    slug = "asm-fallback-test"
    pdir = _tmp_project_dir(slug)
    beats = [
        VisualBeat(
            beat_id="B01",
            chapter="Hook",
            narration="Opening line.",
            duration_est_sec=2,
            asset_type="video",
            subject="Pen",
            action="Pen slides",
            props=["pen"],
            framing="closeup_cutout",
            mood="calm",
            narrator_present=False,
            is_short_highlight=True,
        )
    ]
    script = ExpandedScript(
        project_slug=slug,
        source_video_ids=["v1"],
        working_title="Fallback Test",
        alt_titles=[],
        new_hook_rationale="Hook",
        short_title="Fallback",
        estimated_word_count=2,
        beats=beats,
    )
    write_script_outputs(pdir / "02_script", script, prefix="script")
    import wave

    audio_dir = pdir / "04_audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    with wave.open(str(audio_dir / "narration.wav"), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(24000)
        wf.writeframes(b"\x00\x00" * 48000)
    (audio_dir / "beat_timings.json").write_text(
        json.dumps(
            {
                "slug": slug,
                "total_duration_sec": 2.0,
                "beats": [
                    {
                        "beat_id": "B01",
                        "chapter": "Hook",
                        "start_sec": 0.0,
                        "end_sec": 2.0,
                        "duration_sec": 2.0,
                        "asset_type": "video",
                        "is_short_highlight": True,
                        "narration": "Opening line.",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    # Put ONLY a still asset B01_still.png even though B01 requested asset_type="video"
    from PIL import Image
    vis_dir = pdir / "05_visuals"
    vis_dir.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (640, 360), (245, 239, 230)).save(vis_dir / "B01_still.png")

    rendered_calls: list[tuple[str, str]] = []

    def fake_render_seg(asset_path, asset_type, duration_sec, grain_path, out_mp4, fps=24, ctx=None):
        rendered_calls.append((asset_path.name, asset_type))
        out_mp4.write_bytes(b"MP4")

    monkeypatch.setattr(asm_mod, "_render_segment_16x9", fake_render_seg)
    monkeypatch.setattr(asm_mod, "_concat_videos", lambda segs, out, ctx=None: out.write_bytes(b"MP4"))
    monkeypatch.setattr(asm_mod, "_mux_audio_and_music", lambda v, a, out, m, duck_db=-20.0, ctx=None: out.write_bytes(b"MP4"))
    monkeypatch.setattr(asm_mod, "run_ffmpeg", lambda args, ctx=None: Path(args[-1]).write_bytes(b"MP4"))
    monkeypatch.setattr(asm_mod, "probe_duration", lambda p: 2.0)

    res = asm_mod.assemble_project(slug, preview_placeholders=False)
    assert rendered_calls == [("B01_still.png", "still")]
    assert Path(res["final_16x9"]).exists()

    # 3. TikTok captions: Parakeet NDJSON parser, script-to-ASR word alignment, page grouping, and HTML injection
    from pipeline import captions as cap_mod

    ndjson_sample = "\n".join(
        [
            '{"type":"progress","phase":"transcription","status":"started"}',
            '{"type":"words","model":"parakeet-tdt-0.6b-v3","words":[{"text":"Dietrich","start":0.1,"end":0.5},{"text":"Bonheffer","start":0.5,"end":1.1},{"text":"wrote.","start":1.1,"end":1.6}]}',
            '{"type":"progress","phase":"transcription","status":"completed"}',
            '{"ok":true,"wordCount":3}',
        ]
    )
    parsed_words = cap_mod._extract_words_from_cli_json(ndjson_sample)
    assert [w["text"] for w in parsed_words] == ["Dietrich", "Bonheffer", "wrote."]
    aligned = cap_mod.align_script_words_to_asr(["Dietrich", "Bonhoeffer", "wrote", "now."], parsed_words)
    assert [w["text"] for w in aligned] == ["Dietrich", "Bonhoeffer", "wrote", "now."]
    assert aligned[1]["start"] == 0.5 and aligned[1]["end"] == 1.1

    pages = cap_mod.group_tiktok_pages(aligned, max_words=3)
    assert len(pages) >= 2
    assert all(1 <= len(p["words"]) <= 3 for p in pages)

    html_16x9_caps = hf_mod.build_hyperframes_16x9(
        working_title="Why Smart People Conform",
        timeline_shots=timeline_shots,
        chapters=chapters,
        total_duration_sec=22.0,
        caption_pages=pages,
    )
    # Sprint 2 / GEMINI.md Rule 3: 16:9 never burns karaoke captions even if caption_pages are supplied
    assert ".cap-page" not in html_16x9_caps and ".cw-h" not in html_16x9_caps
    assert "{{" not in html_16x9_caps

    html_short_caps = hf_mod.build_hyperframes_short(
        short_title="Short Hook",
        timeline_shots=timeline_shots,
        short_start=10.0,
        short_dur=12.0,
        srt_entries=srt_entries,
        caption_pages=pages,
    )
    assert ".cap-page" in html_short_caps and ".cw-h" in html_short_caps
    assert "{{" not in html_short_caps
    assert "First caption line." not in html_short_caps


def test_hyperframes_cli_uses_project_temp_dir(monkeypatch, tmp_path: Path):
    from pipeline import hyperframes_render as hf_mod

    captured: dict[str, object] = {}

    def fake_run(cmd, **kwargs):
        captured["cmd"] = cmd
        captured["env"] = kwargs.get("env") or {}
        return type("Completed", (), {"returncode": 0, "stdout": "", "stderr": ""})()

    monkeypatch.setattr(hf_mod.subprocess, "run", fake_run)
    hf_mod._run_hf_cli(["--version"], cwd=tmp_path)
    env = captured["env"]
    assert isinstance(env, dict)
    expected_tmp = str(hf_mod.default_hyperframes_tmp_dir())
    assert env["TEMP"] == expected_tmp
    assert env["TMP"] == expected_tmp
    assert env["TMPDIR"] == expected_tmp


def test_vox_editorial_themes_layered_prompts_and_bakeoff():
    from pipeline import flow_pack as fp_mod

    themes = fp_mod.get_available_themes()
    for tid in ("paper-philosophy-editorial", "newsprint-editorial", "swiss-modern", "wpa-propaganda"):
        assert tid in themes
        fixed = fp_mod._style_fixed(tid)
        bg_tail = fp_mod._chapter_background_tail("Body 1 — Crowd Pressure", "terracotta", fixed)
        still = fp_mod.still_prompt(
            "terracotta family home facade cutout beside one solitary charcoal pastor silhouette",
            "arranged neatly at center",
            "terracotta",
            "wide",
            supporting_layers="torn blank parchment scrap, porch lamp cutout, and small masking-tape tabs",
            theme=tid,
            background_tail=bg_tail,
        )
        assert still.startswith("Overhead wide shot of ")
        assert "layered with torn blank parchment scrap, porch lamp cutout, and small masking-tape tabs" in still
        assert still.endswith(f"{bg_tail} {fixed['style_suffix']}")

        anim = fp_mod.motion_prompt(
            "The charcoal pastor silhouette steps toward the doorway",
            motion_type="translate",
            theme=tid,
        )
        assert anim.startswith(fixed["motion_prefix"])
        assert anim.endswith(fixed["motion_tail_translate"])

        shot = {
            "shot_id": "S01",
            "chapter": "Body 1 — Crowd Pressure",
            "script_line": "He was living as a free citizen in his family home",
            "full_text": "He was living as a free citizen in his family home before the arrest.",
            "hold_s": 8,
            "motif": "custom",
            "subject": "terracotta family home facade cutout beside one solitary charcoal pastor silhouette",
            "supporting_layers": "torn blank parchment scrap, porch lamp cutout, and small masking-tape tabs",
            "pose": "arranged neatly at center",
            "accent": "terracotta",
            "distance": "wide",
            "theme": tid,
            "background_tail": bg_tail,
            "animate": True,
            "asset_type": "video",
            "motion_type": "translate",
            "motion": "The charcoal pastor silhouette steps toward the doorway",
            "still_prompt": still,
            "animate_prompt": anim,
        }
        assert fp_mod.lint_flow_plan([shot], "He was living as a free citizen in his family home before the arrest. " * 20) == []

    bakeoff = fp_mod.build_style_bakeoff(
        {
            "shot_id": "S01",
            "chapter": "Hook",
            "subject": "charcoal fountain pen beside a cream letter sheet",
            "supporting_layers": "torn blank parchment scrap and small masking-tape tabs",
            "pose": "angled diagonally at center",
            "accent": "mustard",
            "distance": "close",
        },
        active_theme="newsprint-editorial",
    )
    assert len(bakeoff) == 3
    assert bakeoff[0]["theme"] == "newsprint-editorial"
    assert len({item["still_prompt"] for item in bakeoff}) == 3


def test_anti_abstraction_and_script_match_linter():
    from pipeline import flow_pack as fp_mod

    script_text = (
        "He was living as a free citizen in his family home. "
        "Plenty of people following cruel slogans had advanced degrees and medical clinics. "
    ) * 12

    abstract_shots = [
        {
            "shot_id": "S01",
            "chapter": "Story",
            "script_line": "He was living as a free citizen in his family home",
            "full_text": "He was living as a free citizen in his family home.",
            "hold_s": 8,
            "motif": "scale",
            "subject": "charcoal balance scale beside symbolic orb and floating triangles",
            "supporting_layers": "abstract shapes",
            "pose": "poised cleanly at center",
            "accent": "charcoal",
            "distance": "medium",
            "animate": False,
            "asset_type": "still",
            "animate_prompt": "no",
            "still_prompt": fp_mod.still_prompt(
                "charcoal balance scale beside symbolic orb and floating triangles",
                "poised cleanly at center",
                "charcoal",
                "medium",
                supporting_layers="abstract shapes",
            ),
        },
        {
            "shot_id": "S02",
            "chapter": "Body 1",
            "script_line": "Plenty of people following cruel slogans had advanced degrees",
            "full_text": "Plenty of people following cruel slogans had advanced degrees and medical clinics.",
            "hold_s": 8,
            "motif": "pedestal",
            "subject": "charcoal pedestal standing upright",
            "pose": "resting flat at center",
            "accent": "charcoal",
            "distance": "wide",
            "animate": False,
            "asset_type": "still",
            "animate_prompt": "no",
            "still_prompt": fp_mod.still_prompt(
                "charcoal pedestal standing upright",
                "resting flat at center",
                "charcoal",
                "wide",
            ),
        },
    ]
    errs = fp_mod.lint_flow_plan(abstract_shots, script_text, is_batch=True, check_final_accent=False)
    joined = "\n".join(errs).lower()
    assert "abstract geometric riddle 'symbolic orb'" in joined
    assert "abstract geometric riddle 'floating triangles'" in joined
    assert "abstract geometric riddle 'abstract shapes'" in joined
    assert "mismatched abstract motif 'scale' on home/everyday narration" in joined
    assert "mismatched abstract motif 'pedestal' on profession/academic narration" in joined

    fix_hint = fp_mod._build_shot_fix_instruction(abstract_shots[0], errs).lower()
    assert "motif" in fix_hint and "custom" in fix_hint

    concrete_shot = [
        {
            "shot_id": "S01",
            "chapter": "Body 1",
            "script_line": "Plenty of people following cruel slogans had advanced degrees",
            "full_text": "Plenty of people following cruel slogans had advanced degrees and medical clinics.",
            "hold_s": 8,
            "motif": "custom",
            "subject": "row of three charcoal silhouettes with mustard stethoscope and scholar cap cutouts",
            "supporting_layers": "rolled paper diploma cutouts and torn archival cardstock strips",
            "pose": "spaced neatly in a line at center",
            "accent": "mustard",
            "distance": "wide",
            "animate": False,
            "asset_type": "still",
            "animate_prompt": "no",
            "still_prompt": fp_mod.still_prompt(
                "row of three charcoal silhouettes with mustard stethoscope and scholar cap cutouts",
                "spaced neatly in a line at center",
                "mustard",
                "wide",
                supporting_layers="rolled paper diploma cutouts and torn archival cardstock strips",
            ),
        }
    ]
    assert fp_mod.lint_flow_plan(concrete_shot, script_text, is_batch=True, check_final_accent=False) == []


def test_short_branch_script_tts_visuals_and_assemble_e2e(monkeypatch):
    import io
    import shutil
    import wave

    from pipeline import short_branch as sb_mod

    slug = "_pytest_short_branch"
    pdir = project_dir(slug)
    if pdir.exists():
        shutil.rmtree(pdir, ignore_errors=True)

    try:
        beats = [
            VisualBeat(
                beat_id="B01",
                chapter="Hook",
                narration="A single dissenting voice in an ordinary room can break a false consensus in seconds.",
                duration_est_sec=8,
                asset_type="still",
                subject="One gray paper figure standing apart from three terracotta figures",
                action="Static scene",
                props=["crowd", "figure"],
                framing="overhead_wide",
                mood="tense",
                narrator_present=True,
                is_short_highlight=False,
            ),
            VisualBeat(
                beat_id="B02",
                chapter="Body 1 — Experiment",
                narration="In Solomon Asch's conformity trials, people denied what their own eyes plainly measured.",
                duration_est_sec=8,
                asset_type="still",
                subject="Three terracotta cutouts beside paper comparison lines",
                action="Static scene",
                props=["table_row"],
                framing="overhead_medium",
                mood="curious",
                narrator_present=True,
                is_short_highlight=True,
            ),
            VisualBeat(
                beat_id="B03",
                chapter="Body 2 — Bureaucracy",
                narration="Hannah Arendt noted how unthinking conformity turns ordinary citizens into quiet rubber stamps.",
                duration_est_sec=8,
                asset_type="still",
                subject="Charcoal paper stamp block poised above blank cream slips",
                action="Static scene",
                props=["stamp"],
                framing="closeup_cutout",
                mood="tense",
                narrator_present=True,
                is_short_highlight=True,
            ),
            VisualBeat(
                beat_id="B04",
                chapter="Body 3 — Dissent",
                narration="Yet adding just one honest partner cut conformity errors dramatically in repeated trials.",
                duration_est_sec=8,
                asset_type="still",
                subject="Two silhouettes linked across a gap by a sage green bridge",
                action="Static scene",
                props=["bridge"],
                framing="overhead_wide",
                mood="hopeful",
                narrator_present=True,
                is_short_highlight=False,
            ),
            VisualBeat(
                beat_id="B05",
                chapter="Body 4 — Application",
                narration="Speak first when everyone nods too quickly in a meeting room or family dinner.",
                duration_est_sec=8,
                asset_type="still",
                subject="Faceless gray figure beside a round terracotta table",
                action="Static scene",
                props=["round_table"],
                framing="overhead_medium",
                mood="reflective",
                narrator_present=True,
                is_short_highlight=False,
            ),
            VisualBeat(
                beat_id="B06",
                chapter="Ending",
                narration="Independent judgment begins the moment one person refuses to echo an obvious error.",
                duration_est_sec=8,
                asset_type="still",
                subject="Single sage green sprout between cardstock slabs",
                action="Static scene",
                props=["sprout"],
                framing="closeup_cutout",
                mood="calm",
                narrator_present=True,
                is_short_highlight=False,
            ),
        ]
        main_script = ExpandedScript(
            project_slug=slug,
            source_video_ids=["tt_short_01"],
            working_title="Why One Honest Voice Breaks Conformity",
            alt_titles=["Asch and Arendt on Independent Thought"],
            new_hook_rationale="Distills Asch's conformity trials and Arendt's insight.",
            short_title="One Honest Voice Breaks Conformity",
            estimated_word_count=sum(len(b.narration.split()) for b in beats),
            beats=beats,
        )
        write_script_outputs(pdir / "03_factcheck", main_script, prefix="verified_script")
        generate_flow_pack(slug, use_llm=False)

        assert sb_mod.has_short_branch_ready(slug) is False

        # 0. LLM Short script path regression (load_channel_guide returns str, not dict)
        mock_draft = sb_mod._LLMShortDraft(
            short_title="One Voice Breaks Conformity",
            hook_angle="Asch conformity trials in 55 seconds",
            closing_cta="Watch the full 8-minute essay.",
            hashtags=["#Shorts", "#Philosophy"],
            source_citations_used=["Asch (1951)"],
            beats=[
                sb_mod._LLMShortBeat(role="hook", source_beat_id="B01", narration="One honest voice can shatter a false room consensus."),
                sb_mod._LLMShortBeat(role="setup", source_beat_id="B02", narration="Solomon Asch watched people deny what their eyes measured."),
                sb_mod._LLMShortBeat(role="twist", source_beat_id="B03", narration="Hannah Arendt warned how conformity numbs ordinary citizens."),
                sb_mod._LLMShortBeat(role="proof", source_beat_id="B04", narration="Yet one dissenting ally slashed error rates in repeated trials."),
                sb_mod._LLMShortBeat(role="payoff", source_beat_id="B05", narration="Speak up first when every voice in the room nods too fast."),
                sb_mod._LLMShortBeat(role="cta", source_beat_id="B06", narration="Watch the full breakdown on Paper Philosophy."),
            ],
        )
        with monkeypatch.context() as m:
            m.setattr(sb_mod, "generate_structured_with_fallback", lambda **kw: (mock_draft, "mock-gemini"))
            llm_res = sb_mod.generate_short_script(slug, target_duration_sec=55, use_llm=True)
            assert llm_res["model_used"] == "mock-gemini"
            assert llm_res["script"]["beats"][0]["beat_id"] == "SHB01"

        # 1. Standalone summarized Short script (deterministic)
        sc_res = sb_mod.generate_short_script(slug, target_duration_sec=55, use_llm=False)
        assert sc_res["script"]["word_count"] > 40
        assert len(sc_res["script"]["beats"]) >= 6
        assert sc_res["audit"]["ok"] is True
        assert (sb_mod.short_dir(slug) / "01_script" / "short_script.json").exists()

        # 2. Dedicated Short TTS (offline fake PCM WAV bytes via Gemini hook)
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(24000)
            wf.writeframes(b"\x00\x00" * 24000)  # 1.0s silence
        fake_wav_bytes = buf.getvalue()
        monkeypatch.setattr(sb_mod, "synthesize_tts", lambda **kwargs: fake_wav_bytes)

        tts_res = sb_mod.generate_short_voiceover(slug, provider="gemini")
        assert tts_res["branch"] == "short"
        assert tts_res["provider"] == "gemini"
        assert (sb_mod.short_dir(slug) / "02_audio" / "short_narration.wav").exists()
        assert (sb_mod.short_dir(slug) / "02_audio" / "short_subtitles.srt").exists()
        assert sb_mod.has_short_branch_ready(slug) is True

        # 3. Short Flow Pack (v4 Vox prompts + reuse links + 3-theme bakeoff)
        fp_res = sb_mod.generate_short_flow_pack(slug, theme="paper-philosophy-editorial", use_llm=False)
        assert fp_res["shot_count"] >= 6
        assert fp_res["shots"][0]["shot_id"] == "SH01"
        assert fp_res["shots"][-1]["accent_color"] == "sage green"
        assert any(sh["reuse_main_shot_id"] for sh in fp_res["shots"])
        assert len(fp_res["style_bakeoff"]) >= 1

        # 4. HyperFrames prep (with captions=True AND captions=False) + FFmpeg Short assembly + mirror to 06_render/short_9x16.mp4
        from pipeline.hyperframes_render import _parse_srt_entries

        srt_file = sb_mod._short_paths(slug)["srt"]
        parsed_from_path = _parse_srt_entries(srt_file)
        parsed_from_str = _parse_srt_entries(srt_file.read_text(encoding="utf-8"))
        assert parsed_from_path == parsed_from_str
        assert len(parsed_from_path) >= 1

        prep_cap = sb_mod.prepare_hyperframes_short_branch(slug, preview_placeholders=True, captions=True)
        hf_cap_html = Path(prep_cap["comp_path"]).read_text(encoding="utf-8")
        assert "./assets/short_narration.wav" in hf_cap_html
        assert 'id="short"' in hf_cap_html
        assert "cap-page" in hf_cap_html

        prep = sb_mod.prepare_hyperframes_short_branch(slug, preview_placeholders=True, captions=False)
        hf_html = Path(prep["comp_path"]).read_text(encoding="utf-8")
        assert "./assets/short_narration.wav" in hf_html
        assert 'id="short"' in hf_html

        asm_res = sb_mod.assemble_short_branch(
            slug,
            preview_placeholders=True,
            engine="ffmpeg",
            captions=False,
            mirror_to_main_render=True,
        )
        short_mp4 = Path(asm_res["short_9x16"])
        mirrored_mp4 = Path(asm_res["mirrored_short_9x16"])
        assert short_mp4.exists()
        assert mirrored_mp4.exists()
        assert probe_dimensions(short_mp4) == (1080, 1920)
        assert probe_dimensions(mirrored_mp4) == (1080, 1920)
        assert probe_duration(short_mp4) >= 0.8
    finally:
        shutil.rmtree(pdir, ignore_errors=True)


def test_expand_and_regenerate_combined_factcheck(monkeypatch, tmp_path: Path):
    import os
    import time as time_mod
    from pipeline import expand as expand_mod
    from pipeline import factcheck as fc_mod
    from pipeline import state as state_mod

    def _tmp_project_dir(slug: str) -> Path:
        d = tmp_path / "projects" / slug
        d.mkdir(parents=True, exist_ok=True)
        return d

    monkeypatch.setattr(expand_mod, "project_dir", _tmp_project_dir)
    monkeypatch.setattr(fc_mod, "project_dir", _tmp_project_dir)
    monkeypatch.setattr(state_mod, "project_dir", _tmp_project_dir)
    monkeypatch.setattr(expand_mod, "update_video_status", lambda *a, **kw: None)
    monkeypatch.setattr(fc_mod, "update_video_status", lambda *a, **kw: None)
    monkeypatch.setattr(expand_mod, "lookup_books_and_theories", lambda terms, max_terms=6: [])

    fake_source = {
        "video_id": "_combo_fc_src",
        "handle": "@philosophyminis",
        "url": "https://tiktok.com/@philosophyminis/video/_combo_fc_src",
        "title": "Bonhoeffer Stupidity Essay",
        "caption": "Bonhoeffer on stupidity and moral courage.",
        "transcript": "Dietrich Bonhoeffer argued in prison letters that stupidity is a dangerous tool for evil.",
    }
    monkeypatch.setattr(expand_mod, "get_video", lambda vid: fake_source if vid == "_combo_fc_src" else None)

    pre_evidence_calls: list[str] = []

    def fake_gather(claim_text: str, category: str):
        pre_evidence_calls.append(claim_text)
        return [
            {
                "source": "wikipedia",
                "title": "Dietrich Bonhoeffer",
                "url": "https://en.wikipedia.org/wiki/Dietrich_Bonhoeffer",
                "snippet": "Bonhoeffer wrote After Ten Years in late 1942 before his arrest in April 1943.",
            }
        ]

    monkeypatch.setattr(expand_mod, "gather_claim_evidence", fake_gather)
    monkeypatch.setattr(fc_mod, "gather_claim_evidence", fake_gather)

    expand_prompts: list[str] = []

    def fake_expand_llm(models, system_instruction, prompt, schema_cls, stage="expand", ctx=None, progress_pct=None):
        if schema_cls is expand_mod.EssenceBrief:
            return (
                expand_mod.EssenceBrief(
                    core_philosophical_thesis="Moral courage resists group foolishness.",
                    key_concepts_and_thinkers=["Dietrich Bonhoeffer (1942)"],
                    theories_and_source_books=["Letters and Papers from Prison (Bonhoeffer, 1951)"],
                    real_story_beats=["Bonhoeffer wrote After Ten Years in late 1942."],
                    supporting_theories=[
                        expand_mod.ResearchTheory(
                            name="Asch conformity experiment",
                            researcher_and_year="Solomon Asch (1951)",
                            key_result_or_number="75 percent conformed at least once",
                            honest_criticism="Laboratory line judgments simplify real social stakes.",
                        )
                    ],
                    high_stakes_real_example="1942 resistance letters in Berlin.",
                    forbidden_source_examples=[],
                    fresh_story_angles=["Berlin 1942 letter"],
                    paper_collage_central_metaphor="Bonhoeffer's folded Christmas letter",
                ),
                models[0],
            )
        if schema_cls in (expand_mod.HookCandidateBatch, expand_mod.HookJudgeBatch, expand_mod.ChapterTitlePatchList):
            raise RuntimeError("Mock skips hook/chapter helper")
        expand_prompts.append(prompt)
        beats = [
            expand_mod.VisualBeat(
                beat_id=f"B{i:02d}",
                chapter="Hook" if i == 1 else ("Ending" if i == 20 else f"Body {(i - 2) // 5 + 1}"),
                narration=(
                    "In 1945, Dietrich Bonhoeffer wrote After Ten Years inside prison walls. "
                    if i == 2
                    else f"In 1942, Solomon Asch tested honest judgment in scene {i}. "
                )
                + " ".join(
                    f"word{chr(96 + i)}{chr(96 + (k % 26) + 1)}{chr(96 + ((k // 26) % 26) + 1)}"
                    for k in range(1, 56)
                )
                + (". Courage starts with one ally." if i == 20 else f". Beat {i} adds verified context."),
                duration_est_sec=20,
                asset_type="still",
                subject="Folded letter on cream paper",
                action="Static cutout",
                props=["letter"],
                framing="overhead_medium",
                mood="calm",
                narrator_present=False,
                is_short_highlight=(i <= 4),
            )
            for i in range(1, 21)
        ]
        return (
            expand_mod.ExpandedScript(
                project_slug="combo-fc-test",
                source_video_ids=["_combo_fc_src"],
                working_title="Why Bonhoeffer Feared Foolishness",
                alt_titles=["Bonhoeffer's Warning"],
                new_hook_rationale="Starts with a concrete historical moment.",
                short_title="Bonhoeffer Warning #Shorts",
                verify_list=[
                    expand_mod.VerifyItem(
                        claim="Bonhoeffer wrote After Ten Years in late 1942.",
                        confidence="high",
                        source_to_check="Letters and Papers from Prison",
                    )
                ],
                estimated_word_count=sum(len(b.narration.split()) for b in beats),
                beats=beats,
            ),
            models[0],
        )

    fc_calls: list[str] = []

    def fake_fc_llm(models, system_instruction, prompt, schema_cls, stage="factcheck", ctx=None, progress_pct=None):
        fc_calls.append(schema_cls.__name__)
        if schema_cls is fc_mod.ClaimExtractionResult:
            return (
                fc_mod.ClaimExtractionResult(
                    claims=[
                        fc_mod.ExtractedClaim(
                            claim_id="C01",
                            beat_id="B02",
                            claim_text="Bonhoeffer wrote After Ten Years in 1945.",
                            category="historical_fact",
                        )
                    ]
                ),
                models[0],
            )
        if schema_cls is fc_mod.FactCheckBatchReport:
            return (
                fc_mod.FactCheckBatchReport(
                    results=[
                        fc_mod.VerifiedClaim(
                            claim_id="C01",
                            beat_id="B02",
                            claim_text="Bonhoeffer wrote After Ten Years in 1945.",
                            verdict="DISPUTED",
                            explanation="He wrote After Ten Years in late 1942, before his 1943 arrest.",
                            suggested_correction="In late 1942, Dietrich Bonhoeffer wrote After Ten Years before his arrest.",
                            source_urls=["https://en.wikipedia.org/wiki/Dietrich_Bonhoeffer"],
                        )
                    ]
                ),
                models[0],
            )
        return (
            fc_mod.BeatPatchList(
                patches=[
                    fc_mod.BeatPatch(
                        beat_id="B02",
                        revised_narration="In late 1942, Dietrich Bonhoeffer wrote After Ten Years before his arrest, and each detail stays grounded.",
                    )
                ]
            ),
            models[0],
        )

    monkeypatch.setattr(expand_mod, "generate_structured_with_fallback", fake_expand_llm)
    monkeypatch.setattr(fc_mod, "generate_structured_with_fallback", fake_fc_llm)

    # 1. Expand with combined Fact-Check enabled by default
    pdir, result_script = expand_mod.expand_from_bank(["_combo_fc_src"], slug="combo-fc-test")
    assert pre_evidence_calls  # pre-draft web grounding ran
    assert "pre_draft_fact_evidence" in expand_prompts[0]
    assert fc_calls == ["ClaimExtractionResult", "FactCheckBatchReport", "BeatPatchList"]
    assert (pdir / "03_factcheck" / "factcheck_report.json").exists()
    assert (pdir / "03_factcheck" / "verified_script.json").exists()
    assert "late 1942" in result_script.beats[1].narration

    st = state_mod.load_project_state("combo-fc-test")["stages"]
    assert st["expand"]["factcheck_combined"] is True
    assert st["expand"]["factcheck_total_claims"] == 1
    assert st["expand"]["factcheck_issues_found"] == 1
    assert st["factcheck"]["status"] == "done"

    # 2. Regenerate with combined Fact-Check enabled: resets stale audio/visuals AND creates fresh factcheck
    (pdir / "04_audio").mkdir(parents=True, exist_ok=True)
    (pdir / "04_audio" / "narration.wav").write_text("OLDWAV", encoding="utf-8")
    (pdir / "05_visuals").mkdir(parents=True, exist_ok=True)
    (pdir / "05_visuals" / "flow_shots.json").write_text("{}", encoding="utf-8")
    fc_calls.clear()

    _, regen_script, reset_info = expand_mod.regenerate_project_script("combo-fc-test")
    assert not (pdir / "04_audio").exists()
    assert not (pdir / "05_visuals" / "flow_shots.json").exists()
    assert reset_info["factcheck_rerun"] is True
    assert reset_info["factcheck_total_claims"] == 1
    assert (pdir / "03_factcheck" / "factcheck_report.json").exists()
    assert (pdir / "03_factcheck" / "verified_script.json").exists()
    assert "late 1942" in regen_script.beats[1].narration

    # 3. Editing verified_script.json (making it newer than script.json) & re-running run_factcheck checks the edited text
    vpath = pdir / "03_factcheck" / "verified_script.json"
    edited = expand_mod.ExpandedScript.model_validate_json(vpath.read_text(encoding="utf-8"))
    edited.beats[0].narration = "CUSTOM EDITED BEAT FOR RECHECK."
    vpath.write_text(edited.model_dump_json(indent=2), encoding="utf-8")
    now_t = time_mod.time() + 5
    os.utime(vpath, (now_t, now_t))

    seen_fc_prompts: list[str] = []

    def fake_fc_recheck(models, system_instruction, prompt, schema_cls, stage="factcheck", ctx=None, progress_pct=None):
        seen_fc_prompts.append(prompt)
        if schema_cls is fc_mod.ClaimExtractionResult:
            return fc_mod.ClaimExtractionResult(claims=[]), models[0]
        return fc_mod.FactCheckBatchReport(results=[]), models[0]

    monkeypatch.setattr(fc_mod, "generate_structured_with_fallback", fake_fc_recheck)
    fc_mod.run_factcheck("combo-fc-test")
    assert any("CUSTOM EDITED BEAT FOR RECHECK." in p for p in seen_fc_prompts)


def test_bank_active_project_marking_and_filtering(tmp_path: Path):
    from pipeline import bank as bank_mod

    db_path = tmp_path / "bank.db"
    proj_root = tmp_path / "projects"
    proj_a = proj_root / "alpha-essay"
    (proj_a / "01_source").mkdir(parents=True, exist_ok=True)
    (proj_a / "01_source" / "source.json").write_text(
        json.dumps([{"video_id": "v1", "title": "First", "transcript": "Text one"}]),
        encoding="utf-8",
    )
    (proj_a / "pipeline.json").write_text(
        json.dumps(
            {
                "slug": "alpha-essay",
                "updated_at": "2026-12-06T05:00:00Z",
                "stages": {
                    "expand": {"status": "done", "working_title": "Alpha Working Title"},
                    "factcheck": {"status": "done"},
                },
            }
        ),
        encoding="utf-8",
    )

    conn = bank_mod.get_conn(db_path)
    for vid, title, views in (("v1", "Video One", 10000), ("v2", "Video Two", 8000)):
        bank_mod.upsert_video(
            conn,
            {
                "video_id": vid,
                "handle": "@philosophyminis",
                "url": f"https://tiktok.com/{vid}",
                "title": title,
                "caption": title,
                "upload_date": "20261201",
                "duration_sec": 60.0,
                "view_count": views,
                "like_count": 500,
                "audio_path": "",
                "transcript": f"Transcript for {title}",
                "transcriber": "tiktok_description",
                "embedding_json": None,
                "status": "transcribed",
                "created_at": "2026-12-01T00:00:00Z",
                "updated_at": "2026-12-01T00:00:00Z",
            },
        )
        conn.execute(
            "UPDATE tiktok_videos SET category='Stoicism', combo_cluster='Stoic Cluster' WHERE video_id=?",
            (vid,),
        )
    conn.commit()
    conn.close()

    all_res = bank_mod.query_bank(db_path=db_path, projects_dir=proj_root)
    by_id = {it["video_id"]: it for it in all_res["items"]}
    assert by_id["v1"]["has_active_project"] is True
    assert by_id["v1"]["active_projects"][0]["slug"] == "alpha-essay"
    assert by_id["v1"]["active_projects"][0]["latest_stage"] == "factcheck"
    assert by_id["v2"]["has_active_project"] is False
    assert by_id["v2"]["active_projects"] == []

    only_active = bank_mod.query_bank(has_project="active", db_path=db_path, projects_dir=proj_root)
    assert [it["video_id"] for it in only_active["items"]] == ["v1"]

    only_unused = bank_mod.query_bank(has_project="unused", db_path=db_path, projects_dir=proj_root)
    assert [it["video_id"] for it in only_unused["items"]] == ["v2"]

    facets = bank_mod.get_bank_facets(db_path=db_path, projects_dir=proj_root)
    assert facets["counts"]["with_active_project"] == 1

    clusters = bank_mod.get_combo_clusters(min_size=2, db_path=db_path, projects_dir=proj_root)
    assert clusters[0]["active_project_count"] == 1

    rel = bank_mod.find_related_videos("v2", top_k=5, db_path=db_path, projects_dir=proj_root)
    assert rel[0]["video_id"] == "v1"
    assert rel[0]["has_active_project"] is True


def test_factcheck_fixes_unverified_and_false_claims_during_expand(monkeypatch, tmp_path: Path):
    from pipeline import expand as expand_mod
    from pipeline import factcheck as fc_mod
    from pipeline import state as state_mod

    def _tmp_project_dir(slug: str) -> Path:
        d = tmp_path / "projects" / slug
        d.mkdir(parents=True, exist_ok=True)
        return d

    monkeypatch.setattr(expand_mod, "project_dir", _tmp_project_dir)
    monkeypatch.setattr(fc_mod, "project_dir", _tmp_project_dir)
    monkeypatch.setattr(state_mod, "project_dir", _tmp_project_dir)
    monkeypatch.setattr(expand_mod, "update_video_status", lambda *a, **kw: None)
    monkeypatch.setattr(fc_mod, "update_video_status", lambda *a, **kw: None)
    monkeypatch.setattr(expand_mod, "lookup_books_and_theories", lambda terms, max_terms=6: [])

    fake_source = {
        "video_id": "_fix_all_src",
        "handle": "@philosophyminis",
        "url": "https://tiktok.com/@philosophyminis/video/_fix_all_src",
        "title": "Stoic Quotes & Studies",
        "caption": "Seneca and group judgment.",
        "transcript": "Seneca wrote on anger and modern groups conform easily.",
    }
    monkeypatch.setattr(expand_mod, "get_video", lambda vid: fake_source if vid == "_fix_all_src" else None)
    monkeypatch.setattr(
        expand_mod,
        "gather_claim_evidence",
        lambda claim_text, category: [
            {
                "source": "wikipedia",
                "title": "Seneca the Younger",
                "url": "https://en.wikipedia.org/wiki/Seneca_the_Younger",
                "snippet": "Seneca wrote Letters from a Stoic around 65 AD.",
            }
        ],
    )
    monkeypatch.setattr(
        fc_mod,
        "gather_claim_evidence",
        lambda claim_text, category: [
            {
                "source": "wikipedia",
                "title": "Seneca the Younger",
                "url": "https://en.wikipedia.org/wiki/Seneca_the_Younger",
                "snippet": "Seneca wrote Letters from a Stoic around 65 AD.",
            }
        ],
    )

    def fake_expand_llm(models, system_instruction, prompt, schema_cls, stage="expand", ctx=None, progress_pct=None):
        if schema_cls is expand_mod.EssenceBrief:
            return (
                expand_mod.EssenceBrief(
                    core_philosophical_thesis="Verify claims before repeating them.",
                    key_concepts_and_thinkers=["Seneca (65 AD)"],
                    theories_and_source_books=["Letters from a Stoic (Seneca)"],
                    real_story_beats=["Seneca wrote his moral letters near 65 AD."],
                    forbidden_source_examples=[],
                    fresh_story_angles=["Daily check habit"],
                    paper_collage_central_metaphor="Wax-sealed parchment scroll",
                ),
                models[0],
            )
        beats = [
            expand_mod.VisualBeat(
                beat_id=f"B{i:02d}",
                chapter="Hook" if i == 1 else ("Ending" if i == 20 else f"Body {(i - 2) // 5 + 1}"),
                narration=(
                    "Marcus Aurelius said this false quote in 1900. "
                    if i == 2
                    else (
                        "An obscure 1988 Berlin clinic reported 94 percent failed this test. "
                        if i == 3
                        else f"In 65 AD, Seneca wrote calmly in scene {i}. "
                    )
                )
                + " ".join(
                    f"tok{chr(96 + i)}{chr(96 + (k % 26) + 1)}{chr(96 + ((k // 26) % 26) + 1)}"
                    for k in range(1, 56)
                )
                + (". Clear facts outlast loud rumors." if i == 20 else f". Beat {i} moves forward."),
                duration_est_sec=20,
                asset_type="still",
                subject="Parchment scroll",
                action="Static cutout",
                props=["scroll"],
                framing="overhead_medium",
                mood="calm",
                narrator_present=False,
                is_short_highlight=(i <= 4),
            )
            for i in range(1, 21)
        ]
        return (
            expand_mod.ExpandedScript(
                project_slug="fix-all-fc-test",
                source_video_ids=["_fix_all_src"],
                working_title="Why False and Unverified Claims Break Trust",
                alt_titles=["Grounded Philosophy"],
                new_hook_rationale="Starts with a concrete scroll.",
                short_title="Grounded Philosophy #Shorts",
                verify_list=[
                    expand_mod.VerifyItem(claim="Seneca letters 65 AD", confidence="high", source_to_check="Wikipedia"),
                ],
                estimated_word_count=sum(len(b.narration.split()) for b in beats),
                beats=beats,
            ),
            models[0],
        )

    patch_prompts: list[str] = []

    def fake_fc_llm(models, system_instruction, prompt, schema_cls, stage="factcheck", ctx=None, progress_pct=None):
        if schema_cls is fc_mod.ClaimExtractionResult:
            return (
                fc_mod.ClaimExtractionResult(
                    claims=[
                        fc_mod.ExtractedClaim(
                            claim_id="C01",
                            beat_id="B02",
                            claim_text="Marcus Aurelius said this false quote in 1900.",
                            category="quote_attribution",
                        ),
                        fc_mod.ExtractedClaim(
                            claim_id="C02",
                            beat_id="B03",
                            claim_text="An obscure 1988 Berlin clinic reported 94 percent failed this test.",
                            category="empirical_study",
                        ),
                    ]
                ),
                models[0],
            )
        if schema_cls is fc_mod.FactCheckBatchReport:
            return (
                fc_mod.FactCheckBatchReport(
                    results=[
                        fc_mod.VerifiedClaim(
                            claim_id="C01",
                            beat_id="B02",
                            claim_text="Marcus Aurelius said this false quote in 1900.",
                            verdict="MISATTRIBUTED",
                            explanation="Marcus Aurelius died in 180 AD, not 1900.",
                            suggested_correction="Seneca wrote on anger in his moral letters around 65 AD.",
                            source_urls=["https://en.wikipedia.org/wiki/Seneca_the_Younger"],
                        ),
                        fc_mod.VerifiedClaim(
                            claim_id="C02",
                            beat_id="B03",
                            claim_text="An obscure 1988 Berlin clinic reported 94 percent failed this test.",
                            verdict="UNVERIFIED",
                            explanation="No study confirms a 1988 Berlin clinic 94 percent statistic.",
                            suggested_correction="Cannot be verified from the supplied texts.",
                            source_urls=[],
                        ),
                    ]
                ),
                models[0],
            )
        patch_prompts.append(prompt)
        return (
            fc_mod.BeatPatchList(
                patches=[
                    fc_mod.BeatPatch(
                        beat_id="B02",
                        revised_narration="Seneca wrote on anger in his moral letters around 65 AD.",
                    ),
                    fc_mod.BeatPatch(
                        beat_id="B03",
                        revised_narration="People routinely misremember sources when nobody checks the original page.",
                    ),
                ]
            ),
            models[0],
        )

    monkeypatch.setattr(expand_mod, "generate_structured_with_fallback", fake_expand_llm)
    monkeypatch.setattr(fc_mod, "generate_structured_with_fallback", fake_fc_llm)

    pdir, final_script = expand_mod.expand_from_bank(["_fix_all_src"], slug="fix-all-fc-test")
    assert len(patch_prompts) == 1
    assert "B02" in patch_prompts[0] and "B03" in patch_prompts[0]
    assert "UNVERIFIED" in patch_prompts[0]

    assert "Seneca wrote on anger" in final_script.beats[1].narration
    assert "1988 Berlin clinic" not in final_script.beats[2].narration
    assert "People routinely misremember sources" in final_script.beats[2].narration

    report = json.loads((pdir / "03_factcheck" / "factcheck_report.json").read_text(encoding="utf-8"))
    assert report["issues_found"] == 2
    assert report["issues_fixed"] == 2
    assert report["remaining_unfixed"] == 0
    assert all(c["fixed"] is True for c in report["claims"])

    st = state_mod.load_project_state("fix-all-fc-test")["stages"]
    assert st["expand"]["factcheck_issues_fixed"] == 2
    assert st["factcheck"]["issues_fixed"] == 2
    assert st["factcheck"]["remaining_unfixed"] == 0


def test_bgm_upload_looping_and_hyperframes_integration(monkeypatch, tmp_path: Path):
    import io
    import wave

    from pipeline import bgm as bgm_mod
    from pipeline import short_branch as sb_mod
    from pipeline import state as state_mod

    def _tmp_project_dir(slug: str) -> Path:
        d = tmp_path / "projects" / slug
        d.mkdir(parents=True, exist_ok=True)
        return d

    brand_dir = tmp_path / "brand"
    (brand_dir / "audio_pack" / "music").mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(bgm_mod, "project_dir", _tmp_project_dir)
    monkeypatch.setattr(bgm_mod, "BRAND_DIR", brand_dir)
    monkeypatch.setattr(state_mod, "project_dir", _tmp_project_dir)
    monkeypatch.setattr(sb_mod, "project_dir", _tmp_project_dir)

    slug = "bgm-upload-test"
    pdir = _tmp_project_dir(slug)
    beats = [
        VisualBeat(
            beat_id="B01",
            chapter="Hook",
            narration="Why quiet dissent matters in crowded rooms.",
            duration_est_sec=10,
            asset_type="still",
            subject="Scale on paper",
            action="Static",
            props=["scale"],
            framing="overhead_medium",
            mood="tense",
            narrator_present=False,
            is_short_highlight=True,
        )
    ]
    script = ExpandedScript(
        project_slug=slug,
        source_video_ids=["v_bgm"],
        working_title="Quiet Dissent",
        alt_titles=[],
        new_hook_rationale="Hook",
        short_title="Quiet Dissent #Shorts",
        estimated_word_count=7,
        beats=beats,
    )
    write_script_outputs(pdir / "03_factcheck", script, prefix="verified_script")

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(24000)
        wf.writeframes(b"\x00\x00" * 24000)
    wav_bytes = buf.getvalue()

    brand_track = brand_dir / "audio_pack" / "music" / "brand_default.wav"
    brand_track.write_bytes(wav_bytes)
    assert bgm_mod.resolve_bg_music(slug, "main") == brand_track

    # 1. Upload main project BGM -> Short inherits it when no dedicated Short BGM exists
    main_res = bgm_mod.save_uploaded_bgm(slug, "editorial_piano.wav", wav_bytes, branch="main")
    assert Path(main_res["file"]).exists()
    assert bgm_mod.resolve_bg_music(slug, "main") == Path(main_res["file"])
    assert bgm_mod.resolve_bg_music(slug, "short") == Path(main_res["file"])

    # 2. Upload Short BGM -> overrides main BGM for Short branch only
    short_res = bgm_mod.save_uploaded_bgm(slug, "short_pulse.wav", wav_bytes, branch="short")
    assert Path(short_res["file"]).exists()
    assert bgm_mod.resolve_bg_music(slug, "short") == Path(short_res["file"])
    assert bgm_mod.resolve_bg_music(slug, "main") == Path(main_res["file"])

    # 3. Looping & fading via FFmpeg for HyperFrames playback
    looped_mp3 = tmp_path / "looped_bgm.mp3"
    bgm_mod.prepare_looped_bgm(Path(short_res["file"]), 3.5, looped_mp3)
    assert looped_mp3.exists()
    assert probe_duration(looped_mp3) >= 3.2

    # 4. Short HyperFrames prep wires uploaded BGM into HTML composition
    sc_res = sb_mod.generate_short_script(slug, target_duration_sec=45, use_llm=False)
    assert sc_res["script"]["beats"]
    short_paths = sb_mod._short_paths(slug)
    short_paths["audio_dir"].mkdir(parents=True, exist_ok=True)
    short_paths["narration_wav"].write_bytes(wav_bytes)
    short_paths["timings_json"].write_text(
        json.dumps(
            {
                "slug": slug,
                "branch": "short",
                "total_duration_sec": 3.0,
                "beats": [
                    {
                        "beat_id": b["beat_id"],
                        "start_sec": 0.0,
                        "end_sec": 3.0,
                        "duration_sec": 3.0,
                        "narration": b["narration"],
                    }
                    for b in sc_res["script"]["beats"][:1]
                ],
            }
        ),
        encoding="utf-8",
    )
    sb_mod.generate_short_flow_pack(slug, use_llm=False)
    prep = sb_mod.prepare_hyperframes_short_branch(slug, preview_placeholders=True, captions=False)
    html_txt = Path(prep["comp_path"]).read_text(encoding="utf-8")
    assert 'id="bgm-audio"' in html_txt
    assert "./assets/bgm.mp3" in html_txt

    # 5. Delete Short BGM reverts Short resolution back to main project BGM
    del_short = bgm_mod.delete_project_bgm(slug, branch="short")
    assert del_short["deleted"] is True
    assert bgm_mod.resolve_bg_music(slug, "short") == Path(main_res["file"])


def test_render_speed_optimizations_hw_encoder_caching_and_dom_culling(monkeypatch, tmp_path: Path):
    import io
    import subprocess
    import wave
    from PIL import Image
    from pipeline import assemble as asm_mod
    from pipeline import bgm as bgm_mod
    from pipeline import hyperframes_render as hf_mod
    from pipeline import media as media_mod
    from pipeline import state as state_mod

    # 1. Encoder arg presets (hardware NVENC vs CPU libx264 across draft/standard/high)
    nv_draft = media_mod.h264_encoder_args("draft", encoder="h264_nvenc")
    nv_std = media_mod.h264_encoder_args("standard", encoder="h264_nvenc")
    nv_high = media_mod.h264_encoder_args("high", encoder="h264_nvenc")
    assert nv_draft[:2] == ["-c:v", "h264_nvenc"]
    assert "p2" in nv_draft and "p4" in nv_std and "p5" in nv_high

    cpu_draft = media_mod.h264_encoder_args("draft", encoder="libx264")
    cpu_std = media_mod.h264_encoder_args("standard", encoder="libx264")
    assert cpu_draft[:2] == ["-c:v", "libx264"]
    assert "ultrafast" in cpu_draft and "veryfast" in cpu_std

    # 2. HyperFrames DOM/GSAP culling, radial-gradient vignette, and async media hints
    sample_shots = [
        {
            "shot_id": "S01",
            "beat_id": "B01",
            "chapter": "Hook",
            "is_short_highlight": True,
            "media_rel": "./assets/S01.png",
            "media_kind": "still",
            "start": 0.0,
            "duration": 2.0,
            "end": 2.0,
            "animate": False,
            "motion": "Slow zoom",
            "accent": "terracotta",
        },
        {
            "shot_id": "S02",
            "beat_id": "B02",
            "chapter": "Part One: Silence",
            "is_short_highlight": True,
            "media_rel": "./assets/S02.mp4",
            "media_kind": "video",
            "start": 2.0,
            "duration": 2.0,
            "end": 4.0,
            "animate": True,
            "motion": "Gentle drift",
            "accent": "mustard",
        },
    ]
    chapters = [{"id": "chap-1", "kicker": "PART ONE", "title": "Silence", "start": 2.1, "duration": 1.2, "accent": "mustard"}]
    html_16x9 = hf_mod.build_hyperframes_16x9(
        working_title="Speed Test",
        timeline_shots=sample_shots,
        chapters=chapters,
        total_duration_sec=4.0,
        caption_pages=[{"text": "quiet room", "start": 0.0, "end": 1.5, "words": [{"text": "quiet", "start": 0.0, "end": 0.7}]}],
    )
    for token in ("visibility: hidden", "contain: layout style paint", "autoAlpha", "radial-gradient", 'decoding="async"', 'preload="metadata"'):
        assert token in html_16x9
    assert "inset 0 0 140px" not in html_16x9

    html_9x16 = hf_mod.build_hyperframes_short(
        short_title="Speed Short",
        timeline_shots=sample_shots,
        short_start=0.0,
        short_dur=4.0,
        srt_entries=[],
        caption_pages=[{"text": "quiet room", "start": 0.0, "end": 1.5, "words": [{"text": "quiet", "start": 0.0, "end": 0.7}]}],
    )
    for token in ("visibility: hidden", "contain: layout style paint", "autoAlpha", 'decoding="async"', 'preload="metadata"', "flex-wrap: wrap", "left: 64px; right: 64px", "column-gap: 21px", "row-gap: 6px"):
        assert token in html_9x16
    assert "white-space: nowrap" not in html_9x16

    # 3. _run_hf_render passes --video-frame-format jpg + --gpu and retries on CPU if GPU launch fails
    cli_calls: list[list[str]] = []

    def fake_hf_cli(args, cwd, ctx=None):
        cli_calls.append(list(args))
        if "--gpu" in args:
            raise RuntimeError("Chromium Vulkan/GPU init failed")
        return subprocess.CompletedProcess(args, 0, stdout="ok", stderr="")

    monkeypatch.setattr(hf_mod, "has_hw_h264_encoder", lambda: True)
    monkeypatch.setattr(hf_mod, "_run_hf_cli", fake_hf_cli)
    hf_mod._run_hf_render(["--output", "out.mp4"], cwd=tmp_path, use_gpu=True)
    assert len(cli_calls) == 2
    assert "--gpu" in cli_calls[0]
    assert "--video-frame-format" in cli_calls[0] and "jpg" in cli_calls[0]
    assert "--gpu" not in cli_calls[1]
    assert "--video-frame-format" in cli_calls[1] and "jpg" in cli_calls[1]

    # 4. FFmpeg assemble_project segment caching & invalidation on asset edit
    def _tmp_project_dir(slug: str) -> Path:
        d = tmp_path / "projects" / slug
        d.mkdir(parents=True, exist_ok=True)
        return d

    monkeypatch.setattr(asm_mod, "project_dir", _tmp_project_dir)
    monkeypatch.setattr(bgm_mod, "project_dir", _tmp_project_dir)
    monkeypatch.setattr(state_mod, "project_dir", _tmp_project_dir)

    slug = "render-cache-test"
    pdir = _tmp_project_dir(slug)
    (pdir / "04_audio").mkdir(parents=True, exist_ok=True)
    (pdir / "05_visuals").mkdir(parents=True, exist_ok=True)

    beats = [
        VisualBeat(
            beat_id="B01",
            chapter="Hook",
            narration="First beat.",
            duration_est_sec=1,
            asset_type="still",
            subject="Paper card one",
            action="Static",
            props=["card"],
            framing="overhead_medium",
            mood="calm",
            narrator_present=False,
            is_short_highlight=True,
        ),
        VisualBeat(
            beat_id="B02",
            chapter="Body",
            narration="Second beat.",
            duration_est_sec=1,
            asset_type="still",
            subject="Paper card two",
            action="Static",
            props=["card"],
            framing="overhead_medium",
            mood="calm",
            narrator_present=False,
            is_short_highlight=False,
        ),
    ]
    script = ExpandedScript(
        project_slug=slug,
        source_video_ids=["v_cache"],
        working_title="Cache Test",
        alt_titles=[],
        new_hook_rationale="Hook",
        short_title="Cache Test #Shorts",
        estimated_word_count=4,
        beats=beats,
    )
    write_script_outputs(pdir / "03_factcheck", script, prefix="verified_script")

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(24000)
        wf.writeframes(b"\x00\x00" * 48000)  # 2.0s silent WAV
    (pdir / "04_audio" / "narration.wav").write_bytes(buf.getvalue())
    (pdir / "04_audio" / "beat_timings.json").write_text(
        json.dumps(
            {
                "slug": slug,
                "total_duration_sec": 2.0,
                "beats": [
                    {
                        "beat_id": "B01",
                        "chapter": "Hook",
                        "narration": "First beat.",
                        "start_sec": 0.0,
                        "end_sec": 1.0,
                        "duration_sec": 1.0,
                        "asset_type": "still",
                    },
                    {
                        "beat_id": "B02",
                        "chapter": "Body",
                        "narration": "Second beat.",
                        "start_sec": 1.0,
                        "end_sec": 2.0,
                        "duration_sec": 1.0,
                        "asset_type": "still",
                    },
                ],
            }
        ),
        encoding="utf-8",
    )

    Image.new("RGB", (640, 360), (220, 210, 190)).save(pdir / "05_visuals" / "B01_still.png")
    Image.new("RGB", (640, 360), (200, 190, 170)).save(pdir / "05_visuals" / "B02_still.png")

    orig_render_seg = asm_mod._render_segment_16x9
    render_calls: list[Path] = []

    def spy_render_seg(*args, **kwargs):
        out_path = kwargs.get("out_mp4") if "out_mp4" in kwargs else args[4]
        render_calls.append(Path(out_path))
        return orig_render_seg(*args, **kwargs)

    spy_render_seg._is_builtin_renderer = True
    monkeypatch.setattr(asm_mod, "_render_segment_16x9", spy_render_seg)

    res1 = asm_mod.assemble_project(slug, engine="ffmpeg", quality="draft", include_short=False)
    assert Path(res1["final_16x9"]).exists()
    assert res1["cached_segments"] == 0
    assert res1["render_time_sec"] >= 0.0
    assert len(render_calls) == 2

    render_calls.clear()
    res2 = asm_mod.assemble_project(slug, engine="ffmpeg", quality="draft", include_short=False)
    assert res2["cached_segments"] == 2
    assert len(render_calls) == 0

    render_calls.clear()
    Image.new("RGB", (640, 360), (120, 90, 80)).save(pdir / "05_visuals" / "B01_still.png")
    res3 = asm_mod.assemble_project(slug, engine="ffmpeg", quality="draft", include_short=False)
    assert res3["cached_segments"] == 1
    assert len(render_calls) == 1


def test_publish_metadata_includes_thumbnail_prompt(monkeypatch, tmp_path: Path):
    from pipeline import publish as pub_mod

    def _tmp_project_dir(slug: str) -> Path:
        d = tmp_path / "projects" / slug
        d.mkdir(parents=True, exist_ok=True)
        return d

    monkeypatch.setattr(pub_mod, "project_dir", _tmp_project_dir)

    slug = "thumb-meta-test"
    pdir = _tmp_project_dir(slug)
    script = ExpandedScript(
        project_slug=slug,
        source_video_ids=["v_pub"],
        working_title="Why Logic Never Wins",
        alt_titles=[],
        new_hook_rationale="Test hook",
        short_title="Why Logic Loses #Shorts",
        estimated_word_count=5,
        beats=[
            VisualBeat(
                beat_id="B01",
                chapter="Hook",
                narration="Logic rarely sways a crowd.",
                duration_est_sec=8,
                asset_type="still",
                subject="Single figure facing crowd",
                action="Static",
                props=["figure"],
                framing="overhead_medium",
                mood="tense",
                narrator_present=False,
                is_short_highlight=True,
            )
        ],
    )
    write_script_outputs(pdir / "03_factcheck", script, prefix="verified_script")

    # 1. Decoupled thumbnail_planner.md rules load cleanly without percentage splits or book cliches
    rules = pub_mod.load_thumbnail_planner_prompt()
    assert "anchored on the left side" in rules
    assert "stacks of books" in rules
    assert "baked_text" in rules

    # 2. Linter catches forbidden center-weighted, centered+right, static verbs, missing human anchor, percentages, cliches, and >4w hooks
    bad_issues = pub_mod.lint_thumbnail_prompt(
        "Brass scale balancing evenly in a center-weighted layout on left 45% with stacks of books and negative space on the right 55%.",
        mode="text_free",
    )
    assert any("center-weighted" in i for i in bad_issues)
    assert any("static verb" in i.lower() for i in bad_issues)
    assert any("human" in i.lower() for i in bad_issues)
    assert any("percentage" in i.lower() for i in bad_issues)
    assert any("clich" in i.lower() for i in bad_issues)

    conflict_issues = pub_mod.lint_thumbnail_prompt(
        "Centered figure standing on left and negative space on right with Strictly no text, no letters, no numbers, no faces.",
        mode="text_free",
    )
    assert any("centered" in i.lower() for i in conflict_issues)

    hook_issues = pub_mod.lint_thumbnail_prompt(
        "Anchored on left crowd looming over silhouette, right half torn strip.",
        mode="baked_text",
        hook="WHY EXTREME FRUGALITY QUIETLY RUINS",
    )
    assert any("2-4 words" in i for i in hook_issues)

    title_leak_issues = pub_mod.lint_thumbnail_prompt(
        "Title of Why Logic Never Wins: left charcoal figure crushed by crowd opening across right half cream cardstock. Strictly no text, no letters, no numbers, no faces.",
        mode="text_free",
        working_title="Why Logic Never Wins",
    )
    assert any("pure imagery" in i.lower() for i in title_leak_issues)

    # 3. Auto-retry on linter failure & title-leak stripping during ThumbnailPlan generation
    calls: list[dict] = []

    def fake_gen(**kwargs):
        schema = kwargs["schema_cls"]
        calls.append({"schema": schema.__name__, "system": kwargs["system_instruction"], "prompt": kwargs["prompt"]})
        if schema is pub_mod.YouTubeMetadata:
            return (
                pub_mod.YouTubeMetadata(
                    title="Why Logic Never Wins",
                    description="In crowds, smart people fold. Timestamps: 00:00 Hook, 01:00 Story. Verified Reading List: Foo: https://example.com",
                    tags=["philosophy", "logic"],
                    short_title="Why Logic Loses #Shorts",
                    short_description="Short #Shorts",
                    chapter_titles=["Bonhoeffer's 1942 Warning", "Solomon Asch's 1951 Experiment"],
                ),
                "mock",
            )
        if "9:16" in kwargs["prompt"]:
            if "baked_text" in kwargs["prompt"]:
                return (
                    pub_mod.ThumbnailPlan(
                        thumbnail_hook="SMART PEOPLE OBEY",
                        thumbnail_prompt=(
                            "9:16 vertical YouTube Short cover, mixed-media hand-cut paper collage editorial illustration, "
                            "center-lower frame showing an imposing crowd looming over a lone faceless warm-gray paper human silhouette pulling away, "
                            "stacked torn charcoal and mustard strips across the upper third reading SMART PEOPLE OBEY, no faces."
                        ),
                    ),
                    "mock",
                )
            return (
                pub_mod.ThumbnailPlan(
                    thumbnail_hook="",
                    thumbnail_prompt=(
                        "9:16 vertical YouTube Short cover, mixed-media hand-cut paper collage editorial illustration, "
                        "center-lower frame showing heavy charcoal weights crushing a slumped faceless sage-green paper human silhouette, "
                        "opening upward into wide uncluttered warm cream cardstock across the upper third. "
                        "Strictly no text, no letters, no numbers, no faces."
                    ),
                ),
                "mock",
            )
        if "Fix ALL linter errors" not in kwargs["prompt"]:
            return (
                pub_mod.ThumbnailPlan(
                    thumbnail_hook="BAD",
                    thumbnail_prompt="A brass coin balancing on left 45% in center-weighted symmetry with stacks of books and right 55% negative space.",
                ),
                "mock",
            )
        if "baked_text" in kwargs["prompt"]:
            return (
                pub_mod.ThumbnailPlan(
                    thumbnail_hook="LOGIC NEVER WINS",
                    thumbnail_prompt=(
                        "16:9 YouTube thumbnail, mixed-media hand-cut paper collage editorial illustration, "
                        "anchored on the left side with crowded terracotta silhouettes looming over a trapped faceless sage-green paper human silhouette, "
                        "opening naturally across the right half into stacked torn mustard and charcoal cardstock strips reading LOGIC NEVER WINS, "
                        "flat 2D straight-on craft composition, no faces."
                    ),
                ),
                "mock",
            )
        return (
            pub_mod.ThumbnailPlan(
                thumbnail_hook="",
                thumbnail_prompt=(
                    "Title of 'Why Logic Never Wins': 16:9 YouTube thumbnail, mixed-media hand-cut paper collage editorial illustration, "
                    "anchored on the left side with a heavy charcoal scale tipped sharply, crushing a slumped faceless warm-gray paper human silhouette, "
                    "opening naturally into wide uncluttered cream cardstock across the right half. "
                    "Strictly no text, no letters, no numbers, no faces."
                ),
            ),
            "mock",
        )

    monkeypatch.setattr(pub_mod, "generate_structured_with_fallback", fake_gen)

    (pdir / "04_audio").mkdir(parents=True, exist_ok=True)
    (pdir / "04_audio" / "beat_timings.json").write_text(
        json.dumps({"beats": [{"chapter": "Hook", "start_sec": 0.0}, {"chapter": "Body 1", "start_sec": 52.0}]}),
        encoding="utf-8",
    )
    (pdir / "03_factcheck" / "factcheck_report.json").write_text(
        json.dumps({"citations": [{"title": "Asch Experiment", "url": "https://en.wikipedia.org/wiki/Asch_conformity_experiments"}]}),
        encoding="utf-8",
    )

    out_path, meta = pub_mod.build_metadata(slug, thumbnail_mode="text_free")
    assert out_path.exists()
    assert "Chapters:\n0:00 Bonhoeffer's 1942 Warning\n0:52 Solomon Asch's 1951 Experiment" in meta.description
    assert "00:00 Hook" not in meta.description
    assert "Verified Reading List:\n- Asch Experiment: https://en.wikipedia.org/wiki/Asch_conformity_experiments" in meta.description
    assert "Timestamps:" not in meta.description
    clean_sub = pub_mod.build_clean_subtitle_script(slug, branch="main")
    assert clean_sub.strip() == "Logic rarely sways a crowd."
    assert (pdir / "07_publish" / "english_us_subtitles_clean.txt").exists()
    assert meta.thumbnail_mode == "text_free"
    assert meta.thumbnail_hook == ""
    assert "Why Logic Never Wins" not in meta.thumbnail_prompt
    assert "Title of" not in meta.thumbnail_prompt
    assert not pub_mod.lint_thumbnail_prompt(meta.thumbnail_prompt, mode="text_free", working_title="Why Logic Never Wins")
    assert meta.short_thumbnail_hook == ""
    assert not pub_mod.lint_short_thumbnail_prompt(meta.short_thumbnail_prompt, mode="text_free", working_title="Why Logic Loses #Shorts")
    assert any("Fix ALL linter errors" in c["prompt"] for c in calls if c["schema"] == "ThumbnailPlan")

    calls.clear()
    _, meta_baked = pub_mod.build_metadata(slug, thumbnail_mode="baked_text")
    assert meta_baked.thumbnail_mode == "baked_text"
    assert meta_baked.thumbnail_hook == "LOGIC NEVER WINS"
    assert not pub_mod.lint_thumbnail_prompt(meta_baked.thumbnail_prompt, mode="baked_text", hook=meta_baked.thumbnail_hook)
    assert meta_baked.short_thumbnail_hook == "SMART PEOPLE OBEY"
    assert not pub_mod.lint_short_thumbnail_prompt(meta_baked.short_thumbnail_prompt, mode="baked_text", hook=meta_baked.short_thumbnail_hook)

    # 4. Deterministic fallbacks (16:9 and 9:16 Short) are lint-clean in both modes
    fh_tf, fp_tf = pub_mod._fallback_thumbnail_prompt(script, mode="text_free")
    assert fh_tf == ""
    assert not pub_mod.lint_thumbnail_prompt(fp_tf, mode="text_free", working_title=script.working_title)
    fh_bt, fp_bt = pub_mod._fallback_thumbnail_prompt(script, mode="baked_text")
    assert fh_bt
    assert not pub_mod.lint_thumbnail_prompt(fp_bt, mode="baked_text", hook=fh_bt)

    sh_tf, sp_tf = pub_mod._fallback_short_thumbnail_prompt(script, script.short_title, mode="text_free")
    assert sh_tf == ""
    assert not pub_mod.lint_short_thumbnail_prompt(sp_tf, mode="text_free", working_title=script.short_title)
    sh_bt, sp_bt = pub_mod._fallback_short_thumbnail_prompt(script, script.short_title, mode="baked_text")
    assert sh_bt
    assert not pub_mod.lint_short_thumbnail_prompt(sp_bt, mode="baked_text", hook=sh_bt)


def test_tiktok_ass_captions_and_hf_visual_fingerprint(tmp_path: Path):
    from pipeline import captions as cap_mod
    from pipeline import hyperframes_render as hf_mod

    pages = [
        {
            "text": "AND ERRORS PLUMMETED",
            "start": 0.0,
            "end": 1.2,
            "words": [
                {"text": "AND", "start": 0.0, "end": 0.3},
                {"text": "ERRORS", "start": 0.3, "end": 0.7},
                {"text": "PLUMMETED", "start": 0.7, "end": 1.2},
            ],
        }
    ]
    ass_short = cap_mod.build_tiktok_ass(pages, 1080, 1920)
    assert "ScriptType: v4.00+" in ass_short
    assert "PlayResX: 1080" in ass_short
    assert ",64,64,280,1" in ass_short
    assert r"{\c&H0041A4D9&}AND{\c&H00E6EFF5&} ERRORS PLUMMETED" in ass_short
    assert r"AND {\c&H0041A4D9&}ERRORS{\c&H00E6EFF5&} PLUMMETED" in ass_short

    assets = tmp_path / "assets"
    assets.mkdir()
    img = assets / "S01.png"
    img.write_bytes(b"PNG1")
    wav = assets / "narration.wav"
    wav.write_bytes(b"WAV1")
    bgm = assets / "bgm.mp3"
    bgm.write_bytes(b"MP31")

    html_a = '<div>shot1</div><audio src="./assets/bgm.mp3" data-volume="0.1"></audio>'
    html_b = '<div>shot1</div><audio src="./assets/bgm.mp3" data-volume="0.25"></audio>'
    html_c = '<div>shot2</div><audio src="./assets/bgm.mp3" data-volume="0.25"></audio>'

    fp_a = hf_mod._hf_visual_fingerprint(html_a, assets, 24, "standard")
    bgm.write_bytes(b"MP3_DIFFERENT_LENGTH")
    fp_b = hf_mod._hf_visual_fingerprint(html_b, assets, 24, "standard")
    assert fp_a == fp_b

    fp_c = hf_mod._hf_visual_fingerprint(html_c, assets, 24, "standard")
    assert fp_c != fp_a


def test_native_editorial_overlays_and_transparent_windows(tmp_path: Path):
    from PIL import Image
    from pipeline import overlays as ov_mod

    mat_p = ov_mod.ensure_editorial_mat_16x9(tmp_path / "mat.png")
    mat_im = Image.open(mat_p)
    assert mat_im.size == (1920, 1080)
    assert mat_im.mode == "RGBA"
    # Outer mat border is opaque cream, center window is nearly transparent grain
    assert mat_im.getpixel((5, 5))[3] == 255
    assert mat_im.getpixel((960, 540))[3] < 40

    short_p = ov_mod.render_editorial_short_frame(tmp_path / "short_frame.png", "Why Logic Never Wins an Argument")
    short_im = Image.open(short_p)
    assert short_im.size == (1080, 1920)
    assert short_im.mode == "RGBA"
    # Header area opaque cream; center square card window nearly transparent
    assert short_im.getpixel((540, 100))[3] == 255
    assert short_im.getpixel((540, 932))[3] < 40

    title_p = ov_mod.render_editorial_title_card_16x9(tmp_path / "title_card.png", "Why Logic Never Wins an Argument")
    title_im = Image.open(title_p)
    assert title_im.size == (1920, 1080)
    assert title_im.getpixel((74, 80))[3] == 255  # terracotta accent stripe
    assert title_im.getpixel((1800, 1000))[3] == 0  # rest of canvas transparent

    ch_p = ov_mod.render_editorial_chapter_card_16x9(tmp_path / "ch_card.png", "CHAPTER 1", "The Crowd")
    ch_im = Image.open(ch_p)
    assert ch_im.size == (1920, 1080)
    assert ch_im.getpixel((70, 80))[3] == 255
    assert ch_im.getpixel((1800, 1000))[3] == 0


def test_bank_repair_truncated_titles(tmp_path: Path):
    from pipeline import bank as bank_mod

    db = tmp_path / "bank.sqlite"
    conn = bank_mod.get_conn(db)
    def _base_row(**overrides):
        row = {
            "video_id": "v1",
            "handle": "@philosophyminis",
            "url": "https://www.tiktok.com/@philosophyminis/video/1",
            "title": "",
            "caption": "",
            "upload_date": "20260101",
            "duration_sec": 60.0,
            "view_count": 1000,
            "like_count": 100,
            "comment_count": 5,
            "repost_count": 2,
            "save_count": 10,
            "audio_path": "",
            "transcript": "",
            "transcriber": "manual",
            "embedding_json": None,
            "status": "transcribed",
            "created_at": "2026-01-01T00:00:00Z",
            "updated_at": "2026-01-01T00:00:00Z",
        }
        row.update(overrides)
        return row

    bank_mod.upsert_video(
        conn,
        _base_row(
            video_id="v_trunc",
            title="You're sitting at your desk three hours into the working day when sud...",
            caption="You're sitting at your desk three hours into the working day when suddenly you get the urge. #philosophy",
            transcript="Full spoken transcript.",
        ),
    )
    bank_mod.upsert_video(
        conn,
        _base_row(
            video_id="v_clean",
            url="https://www.tiktok.com/@philosophyminis/video/2",
            title="Clean Manual Title",
            caption="Different caption sentence.",
            transcript="Different transcript.",
        ),
    )
    conn.commit()
    conn.close()

    # Re-opening via get_conn automatically backfills truncated titles and leaves clean ones alone
    conn2 = bank_mod.get_conn(db)
    row_t = conn2.execute("SELECT title FROM tiktok_videos WHERE video_id='v_trunc'").fetchone()
    row_c = conn2.execute("SELECT title FROM tiktok_videos WHERE video_id='v_clean'").fetchone()
    conn2.close()

    assert row_t["title"] == "You're sitting at your desk three hours into the working day when suddenly you get the urge."
    assert not row_t["title"].endswith("...")
    assert row_c["title"] == "Clean Manual Title"












