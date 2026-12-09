"""Focused tests for the lean Vox + Tactile Evidence Desk pipeline."""

from __future__ import annotations

import json
import struct
import wave
from io import BytesIO
from pathlib import Path

from PIL import Image


def _make_solid_png_bytes(color: tuple[int, int, int, int] = (40, 40, 40, 255), size: tuple[int, int] = (80, 80)) -> bytes:
    img = Image.new("RGBA", size, (0, 0, 0, 0))
    for y in range(20, 60):
        for x in range(20, 60):
            img.putpixel((x, y), color)
    buf = BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _write_sine_wav(path: Path, dur_sec: float = 1.5, sr: int = 16000) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = int(dur_sec * sr)
    frames = bytearray()
    for i in range(n):
        val = int(0.15 * 32767 * ((i % 40) / 40.0 - 0.5))
        frames.extend(struct.pack("<h", val))
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(bytes(frames))


def test_prep_cutouts_trim_and_torn_border(monkeypatch, tmp_path: Path):
    from pipeline import prep_cutouts

    in_dir = tmp_path / "props_raw"
    out_dir = tmp_path / "props_cut"
    in_dir.mkdir()
    raw_png = _make_solid_png_bytes()
    (in_dir / "prop_key.jpg").write_bytes(raw_png)

    monkeypatch.setattr(prep_cutouts, "_create_rembg_session", lambda: object())
    monkeypatch.setattr(prep_cutouts, "remove", lambda b, session=None: raw_png)
    outs = prep_cutouts.process_directory(in_dir, out_dir, torn_edge=True, border_px=10)
    assert len(outs) == 1
    assert outs[0].name == "prop_key.png"
    with Image.open(outs[0]) as im:
        assert im.mode == "RGBA"
        assert im.width > 40 and im.height > 40


def test_word_align_json_schema(monkeypatch, tmp_path: Path):
    from pipeline import word_align

    class _FakeWord:
        def __init__(self, word: str, start: float, end: float):
            self.word = word
            self.start = start
            self.end = end

    class _FakeSeg:
        def __init__(self):
            self.words = [_FakeWord("Hello", 0.1, 0.4), _FakeWord("world.", 0.45, 0.9)]

    class _FakeInfo:
        duration = 1.25

    class _FakeModel:
        def __init__(self, *args, **kwargs):
            pass

        def transcribe(self, *args, **kwargs):
            return [_FakeSeg()], _FakeInfo()

    monkeypatch.setattr(word_align, "WhisperModel", _FakeModel)
    monkeypatch.setattr(word_align, "_load_audio_16k_mono", lambda p: [0.0] * 1600)

    wav = tmp_path / "narration.wav"
    wav.write_bytes(b"RIFF")
    out_json = tmp_path / "word_timestamps.json"
    res = word_align.align_audio(wav, out_json, download_root=str(tmp_path / "whisper"))
    assert res["duration"] == 1.25
    assert res["words"] == [
        {"word": "Hello", "start": 0.1, "end": 0.4},
        {"word": "world.", "start": 0.45, "end": 0.9},
    ]
    assert json.loads(out_json.read_text(encoding="utf-8")) == res


def test_choreography_schema_and_prop_sheet(monkeypatch, tmp_path: Path):
    from pipeline import choreography, config

    pdir = tmp_path / "projects" / "demo-ep"
    (pdir / "02_script").mkdir(parents=True)
    (pdir / "02_script" / "script.json").write_text(
        json.dumps({"working_title": "Demo Episode"}), encoding="utf-8"
    )
    (pdir / "word_timestamps.json").write_text(
        json.dumps({"duration": 10.0, "words": [{"word": "Test", "start": 0.0, "end": 0.5}]}),
        encoding="utf-8",
    )

    fake_plan = choreography.ChoreographyPlan(
        working_title="Demo Episode",
        total_duration_sec=10.0,
        scenes=[
            choreography.ChoreographyScene(
                scene_id="S01",
                template="editorial_notebook",
                start_sec=0.0,
                end_sec=5.0,
                title="OPENING LEDGER",
                sfx_cues=[choreography.SfxCueModel(time_sec=0.1, sfx_type="card_slap", gain=0.4)],
            ),
            choreography.ChoreographyScene(
                scene_id="S02",
                template="archival_quote",
                start_sec=5.0,
                end_sec=10.0,
                title="Freedom requires commitment.",
                subtitle="Kierkegaard, 1843",
            ),
        ],
        prop_prompts=[
            choreography.PropPromptSpec(filename="prop_ledger.png", subject_prompt="Vintage yellow legal pad.")
        ],
        scene_plates=[
            choreography.ScenePlateSpec(filename="bg_study.jpg", plate_prompt="19th century Copenhagen study engraving.")
        ],
        veo_clips=[
            choreography.VeoClipSpec(filename="hero_01.mp4", subject="Ink pen resting on parchment", camera_move="dolly_in")
        ],
    )

    monkeypatch.setattr(choreography, "project_dir", lambda slug: pdir)
    monkeypatch.setattr(choreography, "generate_structured_with_fallback", lambda **kwargs: fake_plan)

    res = choreography.generate_choreography("demo-ep")
    assert res["scene_count"] == 2
    saved = json.loads(Path(res["choreography_json"]).read_text(encoding="utf-8"))
    # Consecutive scenes must auto-alternate color worlds
    assert saved["scenes"][0]["color_world"] != saved["scenes"][1]["color_world"]
    sheet = Path(res["prop_sheet_md"]).read_text(encoding="utf-8")
    assert "#FFFFFF" in sheet
    assert "prop_ledger.png" in sheet
    assert "bg_study.jpg" in sheet
    assert "hero_01.mp4" in sheet


def test_vox_engine_compile_lint_and_sfx_mix(monkeypatch, tmp_path: Path):
    from pipeline import hyperframes_render, vox_engine

    pdir = tmp_path / "projects" / "vox-test"
    (pdir / "05_visuals" / "props_cut").mkdir(parents=True)
    (pdir / "05_visuals" / "scenes").mkdir(parents=True)
    (pdir / "04_audio").mkdir(parents=True)

    narr_wav = pdir / "04_audio" / "narration.wav"
    _write_sine_wav(narr_wav, dur_sec=2.0)

    choreo = {
        "working_title": "Vox Test",
        "total_duration_sec": 2.0,
        "scenes": [
            {
                "scene_id": "S01",
                "template": "stat_reveal",
                "start_sec": 0.0,
                "end_sec": 2.0,
                "title": "42%",
                "subtitle": "Measured shift",
                "sfx_cues": [{"time_sec": 0.1, "sfx_type": "stamp_thud", "gain": 0.4}],
            }
        ],
    }
    (pdir / "05_visuals" / "choreography.json").write_text(json.dumps(choreo), encoding="utf-8")

    monkeypatch.setattr(vox_engine, "project_dir", lambda slug: pdir)
    out_dir = tmp_path / "hf_out"
    res = vox_engine.compile_choreography_to_hyperframes("vox-test", out_dir=out_dir)
    assert res["scene_count"] == 1
    assert (out_dir / "index.html").exists()
    assert (out_dir / "hyperframes.json").exists()
    assert (out_dir / "sfx_events.json").exists()
    assert (out_dir / "mixed_audio.wav").exists()

    lint_out = hyperframes_render.lint_hyperframes(out_dir)
    assert "0 error(s)" in lint_out.lower() or "0 errors" in lint_out.lower()


def test_vox_config_deep_merge(monkeypatch, tmp_path: Path):
    from pipeline import choreography

    pdir = tmp_path / "projects" / "ov-ep"
    pdir.mkdir(parents=True)
    (pdir / "vox_override.yaml").write_text(
        "audio:\n  bgm_base_db: -18.0\nmotion:\n  shake_px: 2.5\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(choreography, "project_dir", lambda slug: pdir)
    cfg = choreography.load_vox_config("ov-ep")
    assert cfg.audio.bgm_base_db == -18.0
    assert cfg.audio.sfx_boost == 1.75
    assert cfg.motion.shake_px == 2.5


def test_lint_choreography_and_snap_timeline():
    from pipeline import choreography

    plan = choreography.ChoreographyPlan(
        working_title="Lint Test",
        total_duration_sec=10.0,
        scenes=[
            choreography.ChoreographyScene(
                scene_id="S01",
                template="editorial_notebook",
                start_sec=0.5,
                end_sec=7.0,
                color_world="warm_map",
                prop_labels=["one two three four five six seven"],
                card_a_note="Concrete, lived, irreversible.",
            ),
            choreography.ChoreographyScene(
                scene_id="S02",
                template="archival_quote",
                start_sec=7.0,
                end_sec=9.0,
                color_world="warm_map",
                transition_in="torn_wipe",
            ),
        ],
    )
    snapped = choreography.snap_choreography_timeline(plan, 10.0)
    assert snapped.scenes[0].start_sec == 0.0
    assert snapped.scenes[-1].end_sec == 10.0

    errs = choreography.lint_choreography(snapped, choreography.VoxConfig())
    assert any("exceeds" in e for e in errs)
    assert any("filler subtext" in e for e in errs)
    assert any("static hold" in e for e in errs)


def test_scan_assets_and_missing_only_checklist(tmp_path: Path):
    from pipeline import choreography

    pdir = tmp_path / "projects" / "inv-ep"
    (pdir / "05_visuals" / "props_cut").mkdir(parents=True)
    (pdir / "05_visuals" / "props_raw").mkdir(parents=True)
    (pdir / "05_visuals" / "scenes").mkdir(parents=True)
    (pdir / "05_visuals" / "props_cut" / "prop_existing.png").write_bytes(b"PNG")
    (pdir / "05_visuals" / "props_raw" / "prop_uncut.jpg").write_bytes(b"JPG")

    inv = choreography.scan_available_assets(pdir)
    assert "prop_existing.png" in inv["props_cut"]
    assert "prop_uncut.jpg" in inv["uncut_raw"]

    plan = choreography.ChoreographyPlan(
        working_title="Inv Test",
        total_duration_sec=5.0,
        scenes=[
            choreography.ChoreographyScene(
                scene_id="S01",
                template="rapid_evidence_stack",
                start_sec=0.0,
                end_sec=5.0,
                props=["prop_existing.png", "prop_missing.png"],
                background_asset="bg_missing.jpg",
            )
        ],
    )
    md, missing = choreography.render_asset_checklist_md(plan, pdir, inv)
    assert "prop_existing.png" in md
    assert "prop_missing.png" in missing["props"]
    assert "bg_missing.jpg" in missing["scenes"]


def test_mix_audio_200_sfx_stress(tmp_path: Path):
    from pipeline import vox_engine

    narr = tmp_path / "narration.wav"
    _write_sine_wav(narr, dur_sec=4.0)
    out_wav = tmp_path / "mixed.wav"
    events = [{"time_sec": (i * 0.018), "sfx_type": "card_slap", "gain": 0.2} for i in range(200)]
    res = vox_engine.mix_audio_with_sfx(narr, events, out_wav, duration_sec=4.0, bgm_path=None)
    assert res["sfx_count"] == 200
    assert out_wav.exists() and Path(res["foley_track"]).exists()


def test_all_8_templates_compile_and_lint(monkeypatch, tmp_path: Path):
    from pipeline import hyperframes_render, vox_engine

    pdir = tmp_path / "projects" / "all8"
    (pdir / "05_visuals" / "props_cut").mkdir(parents=True)
    (pdir / "05_visuals" / "scenes").mkdir(parents=True)
    (pdir / "04_audio").mkdir(parents=True)
    _write_sine_wav(pdir / "04_audio" / "narration.wav", dur_sec=8.0)

    png_bytes = _make_solid_png_bytes()
    (pdir / "05_visuals" / "props_cut" / "prop_a.png").write_bytes(png_bytes)
    (pdir / "05_visuals" / "scenes" / "bg_a.jpg").write_bytes(png_bytes)

    templates = [
        ("editorial_notebook", "warm_map"),
        ("split_verdict", "noir_charcoal"),
        ("rapid_evidence_stack", "editorial_crimson"),
        ("desk_pan_board", "warm_map"),
        ("parallax_portrait", "full_bleed_plate"),
        ("stat_reveal", "noir_charcoal"),
        ("archival_quote", "editorial_crimson"),
        ("hero_video_insert", "warm_map"),
    ]
    scenes = [
        {
            "scene_id": f"S{i+1:02d}",
            "template": t,
            "start_sec": float(i),
            "end_sec": float(i + 1),
            "color_world": cw,
            "title": f"Scene {i+1}",
            "props": ["prop_a.png"],
            "background_asset": "bg_a.jpg",
        }
        for i, (t, cw) in enumerate(templates)
    ]
    (pdir / "05_visuals" / "choreography.json").write_text(
        json.dumps({"working_title": "All 8", "total_duration_sec": 8.0, "scenes": scenes}),
        encoding="utf-8",
    )
    monkeypatch.setattr(vox_engine, "project_dir", lambda slug: pdir)
    out_dir = tmp_path / "hf8"
    res = vox_engine.compile_choreography_to_hyperframes("all8", out_dir=out_dir)
    assert res["scene_count"] == 8
    lint_out = hyperframes_render.lint_hyperframes(out_dir)
    assert "0 error(s)" in lint_out.lower() or "0 errors" in lint_out.lower()


def test_preflight_blocks_stale_timestamps(monkeypatch, tmp_path: Path):
    import os
    from pipeline import assemble, choreography

    pdir = tmp_path / "projects" / "gate-ep"
    (pdir / "04_audio").mkdir(parents=True)
    (pdir / "05_visuals").mkdir(parents=True)
    ts = pdir / "word_timestamps.json"
    narr = pdir / "04_audio" / "narration.wav"
    ts.write_text("{}", encoding="utf-8")
    narr.write_bytes(b"RIFF")
    os.utime(ts, (1000, 1000))
    os.utime(narr, (2000, 2000))

    monkeypatch.setattr(assemble, "project_dir", lambda slug: pdir)
    monkeypatch.setattr(choreography, "project_dir", lambda slug: pdir)
    pre = assemble.run_vox_preflight("gate-ep", allow_missing=False)
    assert pre["ok"] is False
    assert any(name == "word_timestamps.json (>= narration)" and not ok for name, ok, _ in pre["checks"])
