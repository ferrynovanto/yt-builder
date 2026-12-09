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

    monkeypatch.setattr(prep_cutouts, "_create_rembg_session", lambda *a, **kw: object())
    monkeypatch.setattr(prep_cutouts, "remove", lambda b, session=None, alpha_matting=False: raw_png)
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
            choreography.PropPromptSpec(
                filename="prop_ledger.png",
                subject_prompt=(
                    "Vintage yellow legal pad with brass spiral binding, aged ruled paper sheets, "
                    "top-down studio overhead angle, isolated centered on pure solid #FFFFFF white background, "
                    "flat even studio lighting, zero cast shadow, no text, no watermark."
                ),
            )
        ],
        scene_plates=[
            choreography.ScenePlateSpec(
                filename="bg_study.jpg",
                plate_prompt=(
                    "Nineteenth-century Copenhagen scholar study interior in detailed copperplate engraving style, "
                    "warm sepia archival paper tone, tall bookshelves and wooden desk, wide 16:9 editorial composition, "
                    "pure illustration only, strictly no text, no titles, no labels, no callout boxes, no borders."
                ),
            )
        ],
        veo_clips=[
            choreography.VeoClipSpec(filename="hero_01.mp4", subject="Ink pen resting on parchment", camera_move="dolly_in")
        ],
    )

    monkeypatch.setattr(choreography, "project_dir", lambda slug: pdir)
    monkeypatch.setattr(
        choreography,
        "generate_structured_with_fallback",
        lambda models, system_instruction, prompt, schema_cls, stage="choreography", ctx=None, **kwargs: (fake_plan, "gemini-4-hydrogen"),
    )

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


def test_lint_catches_over_recycled_stub_prompts_and_non_mp4_hero():
    from pipeline import choreography

    plan = choreography.ChoreographyPlan(
        working_title="Variety & Prompt Lint",
        total_duration_sec=600.0,
        scenes=[
            choreography.ChoreographyScene(
                scene_id="S01",
                template="rapid_evidence_stack",
                start_sec=0.0,
                end_sec=200.0,
                color_world="warm_map",
                props=["prop_ring.png"],
                word_triggers=[choreography.WordTriggerModel(word="ring", time_sec=5.0, action="prop_slap")],
            ),
            choreography.ChoreographyScene(
                scene_id="S02",
                template="rapid_evidence_stack",
                start_sec=200.0,
                end_sec=400.0,
                color_world="noir_charcoal",
                props=["prop_ring.png"],
                word_triggers=[choreography.WordTriggerModel(word="ring", time_sec=210.0, action="prop_slap")],
            ),
            choreography.ChoreographyScene(
                scene_id="S03",
                template="rapid_evidence_stack",
                start_sec=400.0,
                end_sec=500.0,
                color_world="editorial_crimson",
                props=["prop_ring.png"],
                word_triggers=[choreography.WordTriggerModel(word="ring", time_sec=410.0, action="prop_slap")],
            ),
            choreography.ChoreographyScene(
                scene_id="S04",
                template="hero_video_insert",
                start_sec=500.0,
                end_sec=600.0,
                color_world="warm_map",
                video_asset="bg_copenhagen.png",
                word_triggers=[choreography.WordTriggerModel(word="city", time_sec=510.0, action="show")],
            ),
        ],
        prop_prompts=[
            choreography.PropPromptSpec(filename="prop_ring.png", subject_prompt="Vintage editorial object for prop_ring.")
        ],
    )
    errs = choreography.lint_choreography(plan, choreography.VoxConfig())
    assert any("reused 3 times" in e for e in errs)
    assert any("insufficient visual variety" in e for e in errs)
    assert any("stub/short prop_prompts" in e for e in errs)
    assert any("must be an .mp4" in e for e in errs)


def test_stem_aware_scenes_matching_no_duplicates(tmp_path: Path):
    from pipeline import choreography

    pdir = tmp_path / "projects" / "stem-ep"
    (pdir / "05_visuals" / "scenes").mkdir(parents=True)
    (pdir / "05_visuals" / "props_cut").mkdir(parents=True)
    (pdir / "05_visuals" / "props_raw").mkdir(parents=True)
    (pdir / "05_visuals" / "scenes" / "bg_copenhagen.jpg").write_bytes(b"JPG")

    inv = choreography.scan_available_assets(pdir)
    plan = choreography.ChoreographyPlan(
        working_title="Stem Test",
        total_duration_sec=5.0,
        scenes=[
            choreography.ChoreographyScene(
                scene_id="S01",
                template="parallax_portrait",
                start_sec=0.0,
                end_sec=5.0,
                background_asset="bg_copenhagen.png",
                props=[],
            )
        ],
    )
    eval_res = choreography.evaluate_plan_assets(plan, pdir, inv)
    avail_scenes = [a["filename"] for a in eval_res["available"] if a["bucket"] == "scenes"]
    miss_scenes = [m["filename"] for m in eval_res["missing"] if m["bucket"] == "scenes"]
    assert avail_scenes == ["bg_copenhagen.jpg"]
    assert miss_scenes == []


def test_sanitize_prop_prompt_strips_contradictions_and_no_duplicate_suffix():
    from pipeline.choreography import sanitize_prop_prompt

    dirty = (
        "Vintage brass pocket watch resting against a dark wooden tabletop, "
        "casting a sharp editorial shadow, paper cutout style on a transparent background."
    )
    clean = sanitize_prop_prompt(dirty)
    low = clean.lower()
    assert "dark wooden tabletop" not in low
    assert "sharp editorial shadow" not in low
    assert "paper cutout" not in low
    assert "transparent background" not in low
    assert "#ffffff" in low

    # Calling again or passing a prompt that already has #FFFFFF must not duplicate the suffix
    twice = sanitize_prop_prompt(clean)
    assert twice.lower().count("#ffffff") == 1


def test_global_shared_library_discovery_across_two_projects(monkeypatch, tmp_path: Path):
    from pipeline import choreography

    shared_raw = tmp_path / "brand" / "assets" / "props_raw"
    shared_cut = tmp_path / "brand" / "assets" / "props_cut"
    shared_scenes = tmp_path / "brand" / "assets" / "scenes"
    shared_hero = tmp_path / "brand" / "assets" / "hero"
    for d in (shared_raw, shared_cut, shared_scenes, shared_hero):
        d.mkdir(parents=True)

    (shared_cut / "prop_compass.png").write_bytes(b"PNG")
    (shared_scenes / "bg_harbor.jpg").write_bytes(b"JPG")
    (shared_hero / "hero_fog.mp4").write_bytes(b"MP4")

    monkeypatch.setattr(choreography, "SHARED_PROPS_RAW_DIR", shared_raw)
    monkeypatch.setattr(choreography, "SHARED_PROPS_CUT_DIR", shared_cut)
    monkeypatch.setattr(choreography, "SHARED_SCENES_DIR", shared_scenes)
    monkeypatch.setattr(choreography, "SHARED_HERO_DIR", shared_hero)

    ep1 = tmp_path / "projects" / "ep-one"
    ep2 = tmp_path / "projects" / "ep-two"
    ep1.mkdir(parents=True)
    ep2.mkdir(parents=True)

    inv1 = choreography.scan_available_assets(ep1)
    inv2 = choreography.scan_available_assets(ep2)
    assert "prop_compass.png" in inv1["props_cut"] and "prop_compass.png" in inv2["props_cut"]
    assert "bg_harbor.jpg" in inv1["scenes"] and "bg_harbor.jpg" in inv2["scenes"]
    assert "hero_fog.mp4" in inv1["hero"] and "hero_fog.mp4" in inv2["hero"]


def test_sanitize_prop_prompt_signage_and_lighting_clashes():
    from pipeline.choreography import sanitize_prop_prompt

    raw = (
        "subject: weathered green street sign that reads 'Wall Street', "
        "cinematic lighting, isolated on white background, neutral studio void, "
        "appearing as a weathered metal cutout"
    )
    out = sanitize_prop_prompt(raw)
    low = out.lower()
    assert not low.startswith("subject:")
    assert out[0] == "W"
    assert "cinematic lighting" not in low
    assert "isolated on white background" not in low
    assert "neutral studio void" not in low
    assert "cutout" not in low
    assert "no extra text" in low
    assert "#ffffff" in low
    assert ".." not in out


def test_sanitize_scene_prompt_annotations_and_no_duplicate():
    from pipeline.choreography import sanitize_scene_prompt

    raw = "subject: 19th-century sepia human brain diagram with technical annotations."
    out = sanitize_scene_prompt(raw)
    low = out.lower()
    assert not low.startswith("subject:")
    assert "technical annotations" not in low
    assert "pure anatomical linework" in low
    assert "wide 16:9 editorial composition" in low
    assert ".." not in out

    twice = sanitize_scene_prompt(out)
    assert twice.lower().count("wide 16:9 editorial composition") == 1


def test_build_veo_hero_prompt_preserves_camera_motion_and_no_double_period():
    from pipeline.veo_prompts import build_veo_hero_prompt

    p_track = build_veo_hero_prompt(
        "Smooth tracking shot moving down a dim Victorian hallway with flickering gas lamps.",
        camera_move="dolly_in",
    )
    assert "editorial desk" not in p_track.lower()
    assert ".." not in p_track
    assert p_track.startswith("Smooth tracking shot moving down a dim Victorian hallway")

    p_pan = build_veo_hero_prompt("Slow pan across antique wooden bookstore shelves.")
    assert "editorial desk" not in p_pan.lower()
    assert p_pan.startswith("Slow pan across antique wooden bookstore shelves.")

    p_static = build_veo_hero_prompt("Rain streaks on an arched Copenhagen windowpane.")
    assert p_static.startswith("Cinematic slow steady shot of Rain streaks")
    assert ".." not in p_static


def test_cut_single_prop_fills_interior_holes_and_border_only(monkeypatch, tmp_path: Path):
    import numpy as np
    from PIL import Image
    from pipeline import prep_cutouts

    # Create a 100x100 white-bordered paper prop with a dark border and beige interior
    arr = np.full((100, 100, 3), 255, dtype=np.uint8)
    arr[20:80, 20:80] = (235, 225, 200)  # Paper body
    arr[20:24, 20:80] = (30, 30, 30)     # Dark header bar
    src = tmp_path / "prop_ledger.png"
    dst = tmp_path / "out" / "prop_ledger.png"
    Image.fromarray(arr, mode="RGB").save(src)

    # Mock rembg.remove to return an image with an interior transparent hole in the paper body
    def _fake_remove(pil_img, session=None, alpha_matting=False):
        rgba = np.zeros((100, 100, 4), dtype=np.uint8)
        rgba[..., :3] = np.array(pil_img)
        rgba[20:80, 20:80, 3] = 255
        rgba[35:65, 35:65, 3] = 0  # Interior hole defect
        return Image.fromarray(rgba, mode="RGBA")

    monkeypatch.setattr(prep_cutouts, "remove", _fake_remove)
    res = prep_cutouts.cut_single_prop(src, dst, force=True, mode="isnet", torn_edge=False, session=object())
    assert res["method"] == "isnet"
    with Image.open(dst) as out_im:
        out_arr = np.array(out_im)
        # Interior hole at center should be restored to opaque 255
        assert out_arr[out_arr.shape[0] // 2, out_arr.shape[1] // 2, 3] == 255

    # Subsequent call with force=False must skip in < 1s
    skip_res = prep_cutouts.cut_single_prop(src, dst, force=False, session=object())
    assert skip_res["status"] == "skipped"
    assert skip_res["elapsed_sec"] == 0.0

    # border_only mode keeps transparent corners and opaque interior
    b_res = prep_cutouts.cut_single_prop(src, dst, force=True, mode="border_only", torn_edge=False)
    assert b_res["method"] == "border_only"
