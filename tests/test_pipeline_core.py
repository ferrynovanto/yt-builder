"""Unit and local end-to-end smoke tests for the pipeline."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from pipeline.assemble import assemble_project
from pipeline.bank import add_manual_transcript, get_video, list_bank, search_bank, update_video_status
from pipeline.config import load_style_bible, project_dir
from pipeline.expand import ExpandedScript, VisualBeat, write_script_outputs
from pipeline.media import probe_dimensions, probe_duration
from pipeline.tts import generate_voiceover, synthesize_edge_clip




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












