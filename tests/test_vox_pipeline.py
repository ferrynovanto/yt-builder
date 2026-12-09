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

    monkeypatch.setattr(prep_cutouts, "remove", lambda b: raw_png)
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
    assert "0 errors" in lint_out.lower()
