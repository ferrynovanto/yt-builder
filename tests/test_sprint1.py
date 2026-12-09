"""Offline Sprint 1 verification tests (mocked LLM, mocked TTS, real FFmpeg on synthetic WAVs)."""

from __future__ import annotations

import io
import json
import re
import wave
from pathlib import Path

import numpy as np
import pytest

from pipeline import config as cfg_mod
from pipeline import expand as expand_mod
from pipeline import factcheck as factcheck_mod
from pipeline import short_branch as short_mod
from pipeline import state as state_mod
from pipeline import tts as tts_mod
from pipeline.expand import (
    EssenceBrief,
    ExpandedScript,
    HookCandidate,
    HookCandidateBatch,
    HookJudgeBatch,
    HookJudgeScore,
    TitleCandidate,
    VerifyItem,
    VisualBeat,
    append_binge_bridge,
    apply_hook_gates,
    audit_script_quality,
    enforce_clean_chapter_titles,
    generate_and_select_hook,
    normalize_spoken_text,
    populate_beat_texts,
    score_and_select_title,
    scrub_display_text,
    validate_chapter_display_title,
)
from pipeline.media import probe_media, run_ffmpeg_capture
from pipeline.state import PIPELINE_SCHEMA_VERSION, load_project_state, migrate_project_state
from pipeline.tts import (
    align_chapter_words_to_beats,
    estimate_tts_requests,
    generate_voiceover,
    polish_narration_audio,
    slice_and_pad_chapter_audio,
)


def _make_synth_wav_bytes(
    duration_sec: float = 2.0,
    sample_rate: int = 24000,
    freq: float = 220.0,
    leading_silence_sec: float = 0.0,
    quiet_midpoint: bool = False,
) -> bytes:
    """Synthesize a clean mono PCM16 WAV in memory."""
    n = int(round(duration_sec * sample_rate))
    t = np.arange(n, dtype=np.float64) / float(sample_rate)
    sig = 0.25 * np.sin(2.0 * np.pi * freq * t)
    if quiet_midpoint and n > int(0.4 * sample_rate):
        mid = n // 2
        half_gap = int(0.025 * sample_rate)
        sig[max(0, mid - half_gap) : min(n, mid + half_gap)] *= 0.02
    if leading_silence_sec > 0.0:
        sil = np.zeros(int(round(leading_silence_sec * sample_rate)), dtype=np.float64)
        sig = np.concatenate([sil, sig])
    pcm = (np.clip(sig, -1.0, 1.0) * 32767.0).round().astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


@pytest.fixture()
def isolated_projects_dir(tmp_path: Path, monkeypatch):
    proj_root = tmp_path / "projects"
    proj_root.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(cfg_mod, "PROJECTS_DIR", proj_root)

    def _pdir(slug: str) -> Path:
        p = proj_root / slug
        p.mkdir(parents=True, exist_ok=True)
        return p

    monkeypatch.setattr(cfg_mod, "project_dir", _pdir)
    monkeypatch.setattr(state_mod, "project_dir", _pdir)
    monkeypatch.setattr(expand_mod, "project_dir", _pdir)
    monkeypatch.setattr(factcheck_mod, "project_dir", _pdir)
    monkeypatch.setattr(tts_mod, "project_dir", _pdir)
    monkeypatch.setattr(short_mod, "project_dir", _pdir)
    return proj_root


# 1. Schema + migration test against old pipeline.json fixture
def test_pipeline_json_schema_migration_preserves_old_fields(isolated_projects_dir: Path):
    slug = "legacy-project"
    pdir = isolated_projects_dir / slug
    pdir.mkdir(parents=True, exist_ok=True)
    old_fixture = {
        "slug": slug,
        "created_at": "2025-11-01T10:00:00+00:00",
        "updated_at": "2025-11-01T10:05:00+00:00",
        "custom_legacy_note": "keep-me",
        "stages": {
            "expand": {"status": "done", "word_count": 1290},
            "tts": {"status": "done", "provider": "gemini"},
        },
    }
    (pdir / "pipeline.json").write_text(json.dumps(old_fixture), encoding="utf-8")

    migrated = load_project_state(slug)
    assert migrated["schema_version"] == PIPELINE_SCHEMA_VERSION
    assert migrated["custom_legacy_note"] == "keep-me"
    assert migrated["stages"]["expand"]["word_count"] == 1290
    assert migrated["packaging"] == {}
    assert migrated["hook_selection"] == {}
    assert migrated["editorial_patches"] == []
    assert migrated["shorts"] == {}
    assert migrated["tts_log"] == {}

    # Pure helper migration on an in-memory legacy dict
    direct = migrate_project_state({"slug": "x", "stages": {"a": {"status": "done"}}})
    assert direct["schema_version"] == PIPELINE_SCHEMA_VERSION
    assert direct["stages"]["a"]["status"] == "done"


# 2. chapter_display_title validation + spoken/display em-dash split
def test_chapter_display_title_guard_and_spoken_display_split(isolated_projects_dir: Path):
    for bad in ("BODY 1", "BODY 1 — INTRO", "TOOL", "STORY", "ENDING", "TBD", "01 · TOOL", "02 - BODY 1", ""):
        ok, err = validate_chapter_display_title(bad)
        assert not ok, f"Expected '{bad}' to be blocked, got ok=True"
        assert err

    for good in ("01 · THE STORY OF CONFORMITY", "01 · THE WARNING", "02 · THE SILENT ROOM", "03 · ONE DISSENTING ALLY"):
        ok, err = validate_chapter_display_title(good)
        assert ok, f"Expected '{good}' to be allowed, got error: {err}"

    beats = [
        VisualBeat(
            beat_id="B01",
            chapter="Hook",
            chapter_display_title="01 · THE WARNING",
            narration="Why do smart teams agree to mistakes—even when the data drops 32% → 5% at 53°F?",
            duration_est_sec=15,
            asset_type="video",
            subject="Tabletop compass",
            action="Needle shakes",
            props=["compass"],
            framing="overhead_medium",
            mood="tense",
            narrator_present=True,
            is_short_highlight=True,
        ),
        VisualBeat(
            beat_id="B02",
            chapter="BODY 1",
            chapter_display_title="BODY 1",
            narration="Solomon Asch ran an experiment on visual line judgment in a quiet laboratory.",
            duration_est_sec=15,
            asset_type="still",
            subject="Line cards",
            action="Static",
            props=["cards"],
            framing="overhead_wide",
            mood="reflective",
            narrator_present=False,
            is_short_highlight=True,
        ),
    ]
    script = ExpandedScript(
        project_slug="guard-test",
        source_video_ids=["v1"],
        working_title="Conformity Test",
        alt_titles=["Alt 1", "Alt 2"],
        new_hook_rationale="Tension",
        short_title="Short",
        estimated_word_count=30,
        beats=beats,
    )
    patches = enforce_clean_chapter_titles(script, "guard-test", model_chain=None)
    assert len(patches) == 1
    assert patches[0]["old_title"] == "BODY 1"
    assert validate_chapter_display_title(script.beats[1].chapter_display_title)[0]

    populate_beat_texts(script)
    assert "—" in script.beats[0].spoken_text
    assert "53 degrees Fahrenheit" in script.beats[0].spoken_text
    assert "32 percent to 5 percent" in script.beats[0].spoken_text
    assert "—" not in script.beats[0].display_text
    assert "—" not in script.beats[0].narration

    audit = audit_script_quality(script)
    assert audit["em_dash_count"] == 0  # spoken_text em-dash does NOT trigger display em-dash failure

    state = load_project_state("guard-test")
    assert len(state["editorial_patches"]) == 1


# 3. Hook gates + autonomous 5-hook judge + hook factcheck + packaging + binge bridge + 3 distinct Shorts
def test_hook_gates_selection_factcheck_and_three_shorts(isolated_projects_dir: Path, monkeypatch):
    # Gate checks
    bad_date = HookCandidate(
        hook_id="H1",
        hook_type="paradox",
        text="In 1951, a quiet college student stared at three lines and wondered why everyone lied.",
    )
    ok_d, reasons_d = apply_hook_gates(bad_date)
    assert not ok_d and any("date" in r.lower() or "year" in r.lower() for r in reasons_d)

    bad_len = HookCandidate(
        hook_id="H2",
        hook_type="modern_stakes",
        text=" ".join(["word"] * 27) + " why nobody speaks up?",
    )
    ok_l, reasons_l = apply_hook_gates(bad_len)
    assert not ok_l and any("25" in r for r in reasons_l)

    good_hook = HookCandidate(
        hook_id="H3",
        hook_type="unsettling_question",
        text="Why do seven smart people stay silent when one wrong answer threatens the entire room?",
        factual_claims=["Asch line experiment unanimity effect"],
    )
    ok_g, reasons_g = apply_hook_gates(good_hook)
    assert ok_g and reasons_g == []

    # Packaging title selection
    brief = EssenceBrief(
        core_philosophical_thesis="Unanimity pressures smart people to doubt their own eyes.",
        named_concept="Manufactured Unanimity",
        counter_intuitive_twist="Just one ally drops conformity sharply.",
        signature_habit="Ask one calm clarifying question before any group vote.",
        title_candidates=[
            TitleCandidate(candidate_title="The Quiet Trap", angle="vague"),
            TitleCandidate(candidate_title="Why Manufactured Unanimity Silences Smart Rooms", angle="concept_tension"),
            TitleCandidate(candidate_title="Random Essay", angle="weak"),
        ],
        thumbnail_concepts=["Lone white cutout facing six dark silhouettes", "Broken chalk line", "Single raised hand"],
        key_concepts_and_thinkers=["Solomon Asch"],
        forbidden_source_examples=[],
        paper_collage_central_metaphor="Three black chalk lines on cream paper",
    )
    winner, scored = score_and_select_title(brief)
    assert winner == "Why Manufactured Unanimity Silences Smart Rooms"
    assert len(scored) == 3

    # Mocked 5-hook generation + temperature=0 judge
    temps_seen: list[float | None] = []

    def _fake_gen(models, system_instruction, prompt, schema_cls, stage="default", ctx=None, progress_pct=None, max_rounds=2, temperature=None):
        temps_seen.append(temperature)
        if schema_cls is HookCandidateBatch:
            return (
                HookCandidateBatch(
                    hooks=[
                        bad_date,
                        bad_len,
                        HookCandidate(
                            hook_id="H3",
                            hook_type="unsettling_question",
                            text="Why do seven smart people stay silent when one wrong answer threatens the entire room?",
                            factual_claims=["Asch observed conformity drops sharply with one ally"],
                        ),
                        HookCandidate(
                            hook_id="H4",
                            hook_type="paradox",
                            text="Your own eyes can show the truth, yet peer pressure still makes you doubt yourself.",
                            factual_claims=["Visual judgment bends under unanimous consensus"],
                        ),
                        HookCandidate(
                            hook_id="H5",
                            hook_type="modern_stakes",
                            text="Why do bad decisions pass unchallenged in rooms packed with experts?",
                            factual_claims=[],
                        ),
                    ]
                ),
                "mock-model",
            )
        if schema_cls is HookJudgeBatch:
            return (
                HookJudgeBatch(
                    scores=[
                        HookJudgeScore(hook_id="H3", tension_score=9.5, clarity_score=9.0, novelty_score=8.5, groundedness_score=9.0),
                        HookJudgeScore(hook_id="H4", tension_score=8.0, clarity_score=8.0, novelty_score=8.0, groundedness_score=8.5),
                        HookJudgeScore(hook_id="H5", tension_score=7.5, clarity_score=8.0, novelty_score=7.0, groundedness_score=7.5),
                    ]
                ),
                "mock-judge",
            )
        raise AssertionError(f"Unexpected schema {schema_cls}")

    monkeypatch.setattr(expand_mod, "generate_structured_with_fallback", _fake_gen)
    hook_res = generate_and_select_hook(brief, "Asch 1951 line experiment", ["mock-model"])
    assert 0.0 in temps_seen
    assert hook_res["selected_hook"]["hook_id"] == "H3"
    assert len(hook_res["candidates"]) == 5

    # Build verified_script + test factcheck hook claim inclusion + 3 Shorts suite
    slug = "asch-test"
    pdir = isolated_projects_dir / slug
    beats = [
        VisualBeat(
            beat_id="B01",
            chapter="01 · THE WARNING",
            beat_role="hook",
            chapter_display_title="01 · THE WARNING",
            voice_style="hook",
            narration="Why do seven smart people stay silent when one wrong answer threatens the entire room?",
            duration_est_sec=15,
            asset_type="video",
            subject="Meeting table",
            action="Chairs turn",
            props=["table"],
            framing="overhead_medium",
            mood="tense",
            narrator_present=True,
            is_short_highlight=True,
        ),
        VisualBeat(
            beat_id="B02",
            chapter="02 · THE EXPERIMENT",
            beat_role="body_1",
            chapter_display_title="02 · THE EXPERIMENT",
            voice_style="stats",
            narration="In Solomon Asch's 1951 line study, 75% of participants conformed at least once, and conformity fell from 32% to 5% with one ally.",
            duration_est_sec=20,
            asset_type="still",
            subject="Line cards",
            action="Static",
            props=["cards"],
            framing="overhead_wide",
            mood="curious",
            narrator_present=False,
            is_short_highlight=True,
        ),
        VisualBeat(
            beat_id="B03",
            chapter="03 · ONE DISSENTING ALLY",
            beat_role="tool",
            chapter_display_title="03 · ONE DISSENTING ALLY",
            voice_style="habit",
            narration="Before any group vote, ask one calm clarifying question out loud so a second voice can breathe.",
            duration_est_sec=18,
            asset_type="still",
            subject="Open notebook",
            action="Static",
            props=["notebook"],
            framing="closeup_cutout",
            mood="calm",
            narrator_present=True,
            is_short_highlight=False,
        ),
    ]
    script = ExpandedScript(
        project_slug=slug,
        source_video_ids=["v1"],
        working_title=winner,
        alt_titles=["Alt 1", "Alt 2"],
        new_hook_rationale="Opens with present-day tension.",
        short_title="Asch Conformity Short",
        selected_hook_claims=["Asch observed conformity drops sharply with one ally"],
        verify_list=[VerifyItem(claim="Asch 1951 conformity dropped from 32% to 5% with an ally", confidence="high", source_to_check="Asch 1951")],
        estimated_word_count=55,
        beats=beats,
    )
    append_binge_bridge(script, "Milgram Obedience Study")
    assert "Milgram Obedience Study" in script.beats[-1].narration
    assert script.binge_bridge_target == "Milgram Obedience Study"

    populate_beat_texts(script)
    (pdir / "02_script").mkdir(parents=True, exist_ok=True)
    (pdir / "02_script" / "script.json").write_text(script.model_dump_json(indent=2), encoding="utf-8")

    # Test factcheck passes hook_claims into extraction & verifies them
    captured_fc_prompts: list[str] = []

    def _fake_fc_llm(models, system_instruction, prompt, schema_cls, stage="factcheck", ctx=None, progress_pct=None):
        if schema_cls is factcheck_mod.ClaimExtractionResult:
            captured_fc_prompts.append(prompt)
            return (
                factcheck_mod.ClaimExtractionResult(
                    claims=[
                        factcheck_mod.ExtractedClaim(
                            claim_id="C01",
                            beat_id="B02",
                            claim_text="Asch 1951 conformity dropped from 32% to 5% with one ally",
                            category="empirical_study",
                        )
                    ]
                ),
                "mock-fc",
            )
        if schema_cls is factcheck_mod.FactCheckBatchReport:
            return (
                factcheck_mod.FactCheckBatchReport(
                    results=[
                        factcheck_mod.VerifiedClaim(
                            claim_id="C01",
                            beat_id="B02",
                            claim_text="Asch 1951 conformity dropped from 32% to 5% with one ally",
                            verdict="VERIFIED",
                            explanation="Confirmed in Asch 1951/1955.",
                        ),
                        factcheck_mod.VerifiedClaim(
                            claim_id="HK01",
                            beat_id="B01",
                            claim_text="Asch observed conformity drops sharply with one ally",
                            verdict="VERIFIED",
                            explanation="Confirmed.",
                        ),
                    ]
                ),
                "mock-fc",
            )
        raise AssertionError(f"Unexpected schema {schema_cls}")

    monkeypatch.setattr(factcheck_mod, "generate_structured_with_fallback", _fake_fc_llm)
    monkeypatch.setattr(factcheck_mod, "gather_claim_evidence", lambda *a, **kw: [])
    _, fc_claims, _ = factcheck_mod.run_factcheck(slug)
    assert any("Asch observed conformity drops sharply with one ally" in p for p in captured_fc_prompts)
    assert any(c.claim_id == "HK01" and c.beat_id == "B01" for c in fc_claims)

    # Generate 3 standalone Shorts (deterministic verified-only mode)
    suite = short_mod.generate_short_suite_scripts(slug, use_llm=False, require_verified=True)
    assert set(suite["variants"].keys()) == {"paradox", "experiment", "habit"}
    assert suite["hook_diversity"]["ok"] is True
    assert suite["hook_diversity"]["max_similarity"] <= short_mod.SHORT_SIMILARITY_CEILING
    for v in ("paradox", "experiment", "habit"):
        assert (pdir / "short" / v / "01_script" / "short_script.json").exists()
        assert suite["variants"][v]["slot_id"].startswith("short_0")
        assert 20 <= suite["variants"][v]["word_count"] <= 105


# 4. FFmpeg studio-polish chain (~-14 LUFS @ 48 kHz) & click-free padding
def test_ffmpeg_studio_polish_and_click_free_padding(tmp_path: Path):
    sr = 24000
    raw_wav = tmp_path / "synth.wav"
    raw_bytes = _make_synth_wav_bytes(duration_sec=3.0, sample_rate=sr, quiet_midpoint=True)
    raw_wav.write_bytes(raw_bytes)

    samples = np.frombuffer(raw_bytes[44:], dtype=np.int16).astype(np.float64) / 32768.0
    spans = [
        {"beat_id": "B01", "raw_start_sec": 0.0, "raw_end_sec": 1.5},
        {"beat_id": "B02", "raw_start_sec": 1.5, "raw_end_sec": 3.0},
    ]
    padded, rel = slice_and_pad_chapter_audio(samples, sr, spans, inter_scene_ms=400.0)
    assert len(rel) == 2
    # Expect ~400 ms gap between beat 1 end and beat 2 start
    gap_sec = rel[1]["start_sec"] - rel[0]["end_sec"]
    assert 0.39 <= gap_sec <= 0.41
    # Verify boundary near the cut has smooth fade-to-zero (no large discontinuity step)
    cut_end_idx = int(round(rel[0]["end_sec"] * sr))
    assert abs(float(padded[cut_end_idx - 1])) < 0.02

    polished_wav = tmp_path / "polished.wav"
    polish_stats = polish_narration_audio(raw_wav, polished_wav)
    assert polished_wav.exists()
    assert polish_stats["sample_rate"] == 48000
    assert polish_stats["linear"] is True

    info = probe_media(polished_wav)
    audio_stream = next(s for s in info["streams"] if s["codec_type"] == "audio")
    assert int(audio_stream["sample_rate"]) == 48000

    # Measure integrated LUFS of the polished WAV via FFmpeg loudnorm
    _, stderr = run_ffmpeg_capture(
        ["-i", str(polished_wav), "-af", "loudnorm=I=-14:TP=-1.5:LRA=9:print_format=json", "-f", "null", "-"],
        loglevel="info",
    )
    m = re.findall(r"\{[^{}]*\"input_i\"[^{}]*\}", stderr, flags=re.DOTALL)
    assert m
    measured_i = float(json.loads(m[-1])["input_i"])
    assert -15.5 <= measured_i <= -12.5


# 5. beat_timings.json accuracy with Whisper mocked (<95% retry) + clean proportional fallback
def test_tts_whisper_alignment_retry_and_proportional_fallback(isolated_projects_dir: Path, monkeypatch, capsys):
    slug = "tts-align-test"
    pdir = isolated_projects_dir / slug
    beats = [
        VisualBeat(
            beat_id="B01",
            chapter="01 · HOOK",
            beat_role="hook",
            chapter_display_title="01 · HOOK",
            voice_style="hook",
            narration="Why do crowds stay silent when everyone sees the same mistake?",
            spoken_text="Why do crowds stay silent when everyone sees the same mistake?",
            display_text="Why do crowds stay silent when everyone sees the same mistake?",
            duration_est_sec=10,
            asset_type="video",
            subject="Crowd",
            action="Stands",
            props=["chair"],
            framing="overhead_medium",
            mood="tense",
            narrator_present=True,
            is_short_highlight=True,
        ),
        VisualBeat(
            beat_id="B02",
            chapter="01 · HOOK",
            beat_role="story",
            chapter_display_title="01 · HOOK",
            voice_style="story",
            narration="One quiet voice changes the whole room.",
            spoken_text="One quiet voice changes the whole room.",
            display_text="One quiet voice changes the whole room.",
            duration_est_sec=10,
            asset_type="still",
            subject="Chair",
            action="Static",
            props=["chair"],
            framing="overhead_wide",
            mood="calm",
            narrator_present=False,
            is_short_highlight=False,
        ),
    ]
    script = ExpandedScript(
        project_slug=slug,
        source_video_ids=["v1"],
        working_title="Test",
        alt_titles=["A", "B"],
        new_hook_rationale="Hook",
        short_title="Short",
        estimated_word_count=19,
        beats=beats,
    )
    (pdir / "02_script").mkdir(parents=True, exist_ok=True)
    (pdir / "02_script" / "script.json").write_text(script.model_dump_json(indent=2), encoding="utf-8")

    # Quota estimator check
    est = estimate_tts_requests(script, granularity="chapter", short_count=3)
    assert est["long_calls"] == 1 and est["short_calls"] == 3 and est["total_calls"] == 4

    # Mock Gemini TTS to return 2.4s synthetic WAV (first attempt triggers <95% Whisper coverage, retry succeeds)
    synth_calls: list[dict] = []

    def _fake_synth(text, style="", voice="Charon", model="gemini-3.8-flash-tts", stage="tts", ctx=None):
        synth_calls.append({"model": model, "voice": voice, "style": style})
        return _make_synth_wav_bytes(duration_sec=2.4, sample_rate=24000, quiet_midpoint=True)

    monkeypatch.setattr(tts_mod, "synthesize_tts", _fake_synth)

    whisper_calls = {"n": 0}
    full_words = [
        {"word": w, "start": 0.1 * i, "end": 0.1 * i + 0.08, "prob": 0.95}
        for i, w in enumerate(
            "Why do crowds stay silent when everyone sees the same mistake One quiet voice changes the whole room".split()
        )
    ]

    def _fake_whisper(wav_path: Path):
        whisper_calls["n"] += 1
        if whisper_calls["n"] == 1:
            return full_words[:5]  # < 95% coverage -> triggers 1 retry
        return full_words

    monkeypatch.setattr(tts_mod, "_transcribe_chapter_words", _fake_whisper)
    res = generate_voiceover(slug, provider="gemini", voice="Charon", tts_granularity="chapter", polish_audio=True)
    out_stdout = capsys.readouterr().out
    assert "Estimated requests" in out_stdout
    assert len(synth_calls) == 2  # initial + 1 coverage retry
    assert res["alignment_mode"] == "whisper_aligned"
    assert len(res["coverage_retries"]) == 1
    assert res["polish"]["sample_rate"] == 48000
    assert res["beats"][0]["alignment_confidence"] >= 0.5

    # Now force Whisper to fail/unavailable -> verify clean proportional fallback
    monkeypatch.setattr(tts_mod, "_transcribe_chapter_words", lambda _p: None)
    res_fb = generate_voiceover(slug, provider="gemini", voice="Charon", tts_granularity="chapter", polish_audio=False)
    assert res_fb["alignment_mode"] == "proportional_fallback"
    assert res_fb["beats"][0]["fallback_reason"] == "faster_whisper_unavailable"
    assert len(res_fb["alignment_fallbacks"]) == 1
    # Verify align_chapter_words_to_beats directly handles empty words cleanly
    empty_align = align_chapter_words_to_beats([], beats, 2.4)
    assert empty_align["coverage"] == 0.0 and empty_align["confidence"] == 0.0


def test_short_suite_tts_zero_leading_silence(isolated_projects_dir: Path, monkeypatch):
    slug = "short-zero-lead"
    pdir = isolated_projects_dir / slug
    beats = [
        VisualBeat(
            beat_id="B01",
            chapter="01 · THE WARNING",
            narration="Why do seven smart people stay silent when one wrong answer threatens the room?",
            duration_est_sec=12,
            asset_type="video",
            subject="Table",
            action="Moves",
            props=["table"],
            framing="overhead_medium",
            mood="tense",
            narrator_present=True,
            is_short_highlight=True,
        ),
        VisualBeat(
            beat_id="B02",
            chapter="02 · THE EXPERIMENT",
            narration="Conformity fell from 32% to 5% the moment one ally agreed.",
            duration_est_sec=12,
            asset_type="still",
            subject="Cards",
            action="Static",
            props=["cards"],
            framing="overhead_wide",
            mood="curious",
            narrator_present=False,
            is_short_highlight=True,
        ),
        VisualBeat(
            beat_id="B03",
            chapter="03 · ONE QUESTION",
            narration="Ask one calm clarifying question before any vote happens.",
            duration_est_sec=12,
            asset_type="still",
            subject="Notebook",
            action="Static",
            props=["notebook"],
            framing="closeup_cutout",
            mood="calm",
            narrator_present=True,
            is_short_highlight=False,
        ),
    ]
    script = ExpandedScript(
        project_slug=slug,
        source_video_ids=["v1"],
        working_title="Conformity",
        alt_titles=["A", "B"],
        new_hook_rationale="Tension",
        short_title="Short",
        estimated_word_count=35,
        beats=beats,
    )
    (pdir / "03_factcheck").mkdir(parents=True, exist_ok=True)
    (pdir / "03_factcheck" / "verified_script.json").write_text(script.model_dump_json(indent=2), encoding="utf-8")

    short_mod.generate_short_suite_scripts(slug, use_llm=False, require_verified=True)
    monkeypatch.setattr(
        short_mod,
        "synthesize_tts",
        lambda **kwargs: _make_synth_wav_bytes(duration_sec=1.5, sample_rate=24000, leading_silence_sec=0.4),
    )
    suite_tts = short_mod.generate_short_suite_voiceover(slug, provider="gemini", voice="Charon", polish_audio=True)
    assert set(suite_tts["variants"].keys()) == {"paradox", "experiment", "habit"}
    for v in ("paradox", "experiment", "habit"):
        wav_p = pdir / "short" / v / "02_audio" / "short_narration.wav"
        assert wav_p.exists()
        samples, _sr = tts_mod._read_wav_pcm16(wav_p)
        # First 50 ms must contain immediate signal (zero 0.4s leading silence)
        assert float(np.max(np.abs(samples[: int(0.05 * 48000)]))) > 0.02


def test_ffmpeg_capture_large_stderr_does_not_deadlock():
    import subprocess
    import sys
    import time
    from pipeline.media import _communicate_with_cancel, ffmpeg_env
    from pipeline.progress import RunContext

    proc = subprocess.Popen(
        [sys.executable, "-c", "import sys; sys.stderr.write('x' * 131072); sys.stderr.flush()"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=ffmpeg_env(),
    )
    t0 = time.monotonic()
    stdout, stderr = _communicate_with_cancel(proc, RunContext())
    elapsed = time.monotonic() - t0
    assert proc.returncode == 0
    assert len(stderr) == 131072
    assert stdout == ""
    assert elapsed < 5.0


def test_whisper_numpy_resample_and_tts_quota_cooldown(monkeypatch, tmp_path):
    import numpy as np
    from pipeline import tts as tts_mod

    wav_24k = tmp_path / "sample_24k.wav"
    wav_24k.write_bytes(_make_synth_wav_bytes(duration_sec=1.0, sample_rate=24000))
    arr_16k = tts_mod._load_wav_16k_float32(wav_24k)
    assert arr_16k.ndim == 1
    assert arr_16k.dtype == np.float32
    assert 15950 <= len(arr_16k) <= 16050

    tts_mod._TTS_QUOTA_UNTIL.clear()
    calls: list[str] = []

    def _fake_synth(*, text, style, voice, model, ctx=None):
        calls.append(model)
        if model == "gemini-3.8-flash-tts":
            raise RuntimeError("Error code: 429 - too_many_requests rate limit exceeded")
        return b"WAV_OK"

    monkeypatch.setattr(tts_mod, "synthesize_tts", _fake_synth)
    monkeypatch.setattr(tts_mod, "get_tts_model_chain", lambda: ["gemini-3.8-flash-tts", "gemini-3.8-flash-lite-tts"])
    try:
        raw1, used1, _ = tts_mod._synthesize_gemini_with_chain("Hello", "story", "Charon")
        assert raw1 == b"WAV_OK"
        assert used1 == "gemini-3.8-flash-lite-tts"
        assert calls == ["gemini-3.8-flash-tts", "gemini-3.8-flash-lite-tts"]

        calls.clear()
        raw2, used2, _ = tts_mod._synthesize_gemini_with_chain("World", "story", "Charon")
        assert raw2 == b"WAV_OK"
        assert used2 == "gemini-3.8-flash-lite-tts"
        assert calls == ["gemini-3.8-flash-lite-tts"]
    finally:
        tts_mod._TTS_QUOTA_UNTIL.clear()


def test_binge_bridge_rejects_full_sentence_and_repeats(monkeypatch, tmp_path):
    import sqlite3
    from pipeline import expand as expand_mod
    from pipeline.expand import ExpandedScript, VisualBeat, _has_repeated_4gram, _lookup_next_queued_topic, append_binge_bridge

    db_path = tmp_path / "transcript_bank.db"
    conn = sqlite3.connect(db_path)
    try:
        conn.execute(
            "CREATE TABLE tiktok_videos (video_id TEXT PRIMARY KEY, title TEXT, status TEXT, performance_score REAL)"
        )
        conn.execute(
            "INSERT INTO tiktok_videos (video_id, title, status, performance_score) VALUES (?, ?, ?, ?)",
            ("v_bad", "In 1927, Sigmund Freud argued that religion is a system of wishful illusions", "transcribed", 99.0),
        )
        conn.commit()
    finally:
        conn.close()

    monkeypatch.setattr(expand_mod, "BANK_DIR", tmp_path)
    assert _lookup_next_queued_topic([]) is None

    for hook_opener in (
        "Imagine waking up alone",
        "Picture a quiet room",
        "What if silence wins",
        "Have you ever wondered",
    ):
        assert expand_mod._clean_bridge_concept(hook_opener) is None

    conn = sqlite3.connect(db_path)
    try:
        conn.execute(
            "INSERT INTO tiktok_videos (video_id, title, status, performance_score) VALUES (?, ?, ?, ?)",
            ("v_good", "the spotlight effect", "transcribed", 50.0),
        )
        conn.commit()
    finally:
        conn.close()
    assert _lookup_next_queued_topic([]) == "the spotlight effect"

    def _make_script():
        return ExpandedScript(
            project_slug="bridge-test",
            source_video_ids=["v1"],
            working_title="Bridge Test",
            alt_titles=["Alt"],
            new_hook_rationale="Hook",
            short_title="Short #Shorts",
            estimated_word_count=12,
            beats=[
                VisualBeat(
                    beat_id="B01",
                    chapter="01 · ONE QUESTION",
                    narration="Pause and ask what evidence would genuinely change your mind today.",
                    duration_est_sec=15,
                    asset_type="still",
                    subject="Open notebook on oak desk",
                    action="Slow push",
                    props=["notebook"],
                    framing="overhead_medium",
                    mood="grounded",
                    narrator_present=False,
                    is_short_highlight=False,
                )
            ],
        )

    s_bad = _make_script()
    target_bad = append_binge_bridge(
        s_bad,
        "In 1927, Sigmund Freud argued that religion is a system of wishful illusions",
    )
    assert target_bad == "Paper Philosophy series"
    assert s_bad.binge_bridge_target == "Paper Philosophy series"
    out_bad = s_bad.beats[-1].narration
    assert "how in 1927" not in out_bad.lower()
    assert "sigmund freud argued" not in out_bad.lower()
    assert not _has_repeated_4gram(out_bad)

    s_good = _make_script()
    target_good = append_binge_bridge(s_good, "the spotlight effect")
    assert target_good == "the spotlight effect"
    out_good = s_good.beats[-1].narration
    assert "how the spotlight effect shapes" in out_good.lower()
    assert not _has_repeated_4gram(out_good)


def test_gemini_web_prompt_consistency_and_spoken_text_only_import(monkeypatch, tmp_path):
    import json
    from pipeline import config as config_mod
    from pipeline import expand as expand_mod

    proj_root = tmp_path / "projects"
    monkeypatch.setattr(config_mod, "PROJECTS_DIR", proj_root)
    monkeypatch.setattr(expand_mod, "update_video_status", lambda *a, **k: None)

    sources = [
        {
            "video_id": "v_spoken",
            "handle": "@philosophyminis",
            "url": "https://example.com/v_spoken",
            "title": "Choice Architecture",
            "caption": "Why too many options backfire",
            "transcript": "When we have too many ways out, we end up hating the path we kept.",
        }
    ]
    res = expand_mod.build_gemini_web_expand_prompt(
        video_ids=["v_spoken"],
        slug="spoken-only-test",
        sources_override=sources,
    )
    prompt = res["prompt"]
    assert "## 1." in prompt and "## 2." in prompt and "## 3." in prompt and "## 4. Required Output Format" in prompt
    assert "## 5." not in prompt
    assert "1,300–1,500 words" in prompt
    assert "55–68 words" in prompt
    assert "1951" in prompt and "32%" in prompt and "53°F" in prompt and "32% → 5%" in prompt
    assert "provided Fact Sheet" not in prompt
    assert "verify_list" in prompt
    assert "Em-dashes (`—`) are allowed ONLY in `spoken_text`" in prompt
    assert '"narration":' not in prompt.split("Required Output Format")[1]

    # With fact_sheet.md present, the provided Fact Sheet rule IS kept
    (proj_root / "spoken-only-test" / "01_source" / "fact_sheet.md").write_text(
        "- Asch (1951): conformity 32% -> 5% with one ally.",
        encoding="utf-8",
    )
    res_fs = expand_mod.build_gemini_web_expand_prompt(
        video_ids=["v_spoken"],
        slug="spoken-only-test",
        sources_override=sources,
    )
    assert "provided Fact Sheet" in res_fs["prompt"]

    # Parse spoken_text-only beat JSON (omitting narration & display_text)
    payload = {
        "script": {
            "project_slug": "spoken-only-test",
            "source_video_ids": ["v_spoken"],
            "working_title": "The Hidden Cost of Keeping Every Door Open",
            "beats": [
                {
                    "beat_id": "B01",
                    "chapter": "01 · THE KEY",
                    "beat_role": "hook",
                    "chapter_display_title": "01 · THE KEY",
                    "voice_style": "hook",
                    "spoken_text": "Why does holding a brass key — right before two locked wooden doors — leave smart people paralyzed?",
                    "duration_est_sec": 14,
                    "asset_type": "video",
                    "subject": "Brass key beside two locked wooden doors",
                    "action": "Brass key slides gently left",
                    "props": ["brass key", "two locked wooden doors"],
                    "framing": "overhead_medium",
                    "mood": "tense",
                    "narrator_present": False,
                    "is_short_highlight": True,
                },
                {
                    "beat_id": "B02",
                    "chapter": "02 · THE EXPERIMENT",
                    "beat_role": "body_1",
                    "chapter_display_title": "02 · THE EXPERIMENT",
                    "voice_style": "stats",
                    "spoken_text": "In 1951 — conformity dropped from 32% → 5% as soon as one ally spoke up.",
                    "duration_est_sec": 18,
                    "asset_type": "still",
                    "subject": "Line cards on desk",
                    "action": "Static",
                    "props": ["line cards"],
                    "framing": "overhead_wide",
                    "mood": "analytical",
                    "narrator_present": False,
                    "is_short_highlight": False,
                },
            ],
        }
    }
    pdir, script = expand_mod.import_gemini_web_expand_json(
        "```json\n" + json.dumps(payload) + "\n```",
        video_ids=["v_spoken"],
        slug="spoken-only-test",
    )
    beat = script.beats[0]
    assert "\u2014" in beat.spoken_text
    assert "\u2014" not in beat.display_text
    assert "\u2014" not in beat.narration
    assert "brass key" in beat.narration.lower()
    stat_beat = script.beats[1]
    assert "32% → 5%" in stat_beat.display_text
    assert "32 percent to 5 percent" in stat_beat.spoken_text
    assert (pdir / "02_script" / "script.json").exists()


def test_gemini_web_prompt_schema_text_free_data_card_titles_and_continuity(isolated_projects_dir: Path):
    from pipeline import expand as expand_mod

    sources = [{"video_id": "v_schema", "title": "Choice Overload", "transcript": "24 jam jars vs 6 jam jars at 2 a.m."}]
    res = expand_mod.build_gemini_web_expand_prompt(
        video_ids=["v_schema"],
        slug="schema-audit-test",
        sources_override=sources,
    )
    prompt = res["prompt"]
    for forbidden_directive in ("titled", "marked", "stamped", "labeled"):
        assert forbidden_directive in prompt.lower()
    assert "data_card" in prompt
    assert "named_concept" in prompt
    assert "no 11 p.m. vs. 2 a.m. drift" in prompt

    payload = {
        "script": {
            "project_slug": "schema-audit-test",
            "source_video_ids": ["v_schema"],
            "working_title": "Option Paralysis: Why Keeping Doors Open Backfires",
            "alt_titles": ["Kierkegaard and Option Paralysis", "Why 24 Jam Jars Freeze Choice"],
            "beats": [
                {
                    "beat_id": "B01",
                    "chapter": "01 · THE STAT",
                    "beat_role": "body",
                    "chapter_display_title": "01 · THE STAT",
                    "voice_style": "stats",
                    "spoken_text": "Only 3% of shoppers bought jam from 24 jars compared with 30% from 6 jars.",
                    "duration_est_sec": 20,
                    "asset_type": "data_card",
                    "subject": "24 jam jars beside 6 jam jars",
                    "action": "Static data card",
                    "props": ["jam jars"],
                    "framing": "overhead_close",
                    "mood": "analytical",
                    "narrator_present": False,
                    "is_short_highlight": True,
                },
                {
                    "beat_id": "B02",
                    "chapter": "02 · THE EVIDENCE",
                    "beat_role": "evidence",
                    "chapter_display_title": "02 · THE EVIDENCE",
                    "voice_style": "story",
                    "spoken_text": "Shoppers spent minutes staring at twenty-four flavors and walked away empty-handed.",
                    "duration_est_sec": 20,
                    "asset_type": "still",
                    "subject": "Row of jam jars",
                    "action": "Static",
                    "props": ["jam jars"],
                    "framing": "medium_wide",
                    "mood": "curious",
                    "narrator_present": False,
                    "is_short_highlight": False,
                },
            ],
        }
    }
    _, script = expand_mod.import_gemini_web_expand_json(
        "```json\n" + json.dumps(payload) + "\n```",
        video_ids=["v_schema"],
        slug="schema-audit-test",
    )
    assert script.beats[0].asset_type == "data_card"
    assert script.beats[0].framing == "closeup_cutout"
    assert script.beats[1].framing == "overhead_medium"
    assert script.beats[1].beat_role == "evidence"


