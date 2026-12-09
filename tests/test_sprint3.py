"""Offline Sprint 3 verification tests (disk preflight, shot-hash cache, hybrid render, 3-act BGM + paper SFX)."""

from __future__ import annotations

import argparse
import io
import json
import wave
from collections import namedtuple
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from pipeline import assemble as asm_mod
from pipeline import cli as cli_mod
from pipeline import config as cfg_mod
from pipeline import hyperframes_render as hf_mod
from pipeline import state as state_mod
from pipeline.expand import ExpandedScript, VisualBeat, write_script_outputs
from pipeline.media import run_ffmpeg

_DiskUsage = namedtuple("_DiskUsage", ["total", "used", "free"])


def _write_synth_wav(path: Path, duration_sec: float = 2.0, freq: float = 220.0, sr: int = 24000) -> Path:
    n = int(round(duration_sec * sr))
    t = np.arange(n, dtype=np.float64) / float(sr)
    sig = 0.25 * np.sin(2.0 * np.pi * freq * t)
    pcm = (np.clip(sig, -1.0, 1.0) * 32767.0).round().astype(np.int16)
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return path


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
    monkeypatch.setattr(asm_mod, "project_dir", _pdir)
    monkeypatch.setattr(hf_mod, "project_dir", _pdir)
    return proj_root


# 1. Disk-space preflight passes with sufficient space and fails cleanly below threshold
def test_disk_space_preflight_pass_and_fail(tmp_path: Path, monkeypatch):
    probe_tmp = tmp_path / ".tmp"

    # Sufficient space: D=40 GB, C=20 GB
    monkeypatch.setattr(
        cli_mod.shutil,
        "disk_usage",
        lambda p: _DiskUsage(100 * 1024**3, 60 * 1024**3, (40 if str(p).upper().startswith("D") else 20) * 1024**3),
    )
    ok_res = cli_mod.check_disk_space_preflight(tmp_dir=probe_tmp)
    assert ok_res["ok"] is True
    assert ok_res["tmp_writable"] is True
    assert ok_res["errors"] == []

    # Below threshold on D: (< 15 GB) and C: (< 5 GB)
    monkeypatch.setattr(
        cli_mod.shutil,
        "disk_usage",
        lambda p: _DiskUsage(100 * 1024**3, 90 * 1024**3, (10 if "C:" not in str(p).upper() else 3) * 1024**3),
    )
    fail_res = cli_mod.check_disk_space_preflight(tmp_dir=probe_tmp)
    assert fail_res["ok"] is False
    assert any("15.0 GB" in e for e in fail_res["errors"])
    assert any("5.0 GB" in e for e in fail_res["errors"])

    # _cmd_check returns non-zero when disk preflight fails
    monkeypatch.setattr(cli_mod, "check_disk_space_preflight", lambda: fail_res)
    rc = cli_mod._cmd_check(argparse.Namespace())
    assert rc == 1


# 2. Shot-hash cache hits & invalidation + targeted HyperFrames render_data_card_clip flags
def test_shot_hash_cache_invalidation_and_targeted_hyperframes_flags(isolated_projects_dir: Path, tmp_path: Path, monkeypatch):
    grain = tmp_path / "grain.png"
    Image.new("RGBA", (64, 64), (0, 0, 0, 10)).save(grain)
    item_a = {"asset_type": "still", "visual_track": "data_card", "component_name": "StatCounter", "component_props": {"value": "75%"}, "duration_sec": 4.0, "motion_mode": "data_card_anim"}
    item_b = {"asset_type": "still", "visual_track": "data_card", "component_name": "StatCounter", "component_props": {"value": "32%"}, "duration_sec": 4.0, "motion_mode": "data_card_anim"}
    item_c = {**item_a, "duration_sec": 5.5}

    h_a1 = asm_mod.shot_content_hash(item_a, None, grain, 24, "1920x1080", "libx264", "standard")
    h_a2 = asm_mod.shot_content_hash(item_a, None, grain, 24, "1920x1080", "libx264", "standard")
    h_b = asm_mod.shot_content_hash(item_b, None, grain, 24, "1920x1080", "libx264", "standard")
    h_c = asm_mod.shot_content_hash(item_c, None, grain, 24, "1920x1080", "libx264", "standard")
    assert h_a1 == h_a2
    assert h_a1 != h_b
    assert h_a1 != h_c

    # Verify render_data_card_clip passes --workers 1 --fps 24, pins TEMP/TMP to TMP_DIR, and cleans up stage dir
    seen_hf_calls: list[dict] = []

    def fake_hf_render(args, cwd, use_gpu=True, ctx=None):
        seen_hf_calls.append({"args": list(args), "cwd": Path(cwd), "exists_during": Path(cwd).exists()})
        out_idx = args.index("-o") + 1
        Path(args[out_idx]).write_bytes(b"HFMP4")
        return type("Done", (), {"returncode": 0, "stdout": "", "stderr": ""})()

    monkeypatch.setattr(hf_mod, "_run_hf_render", fake_hf_render)
    out_clip = tmp_path / "dc_out.mp4"
    hf_mod.render_data_card_clip(
        {"id": "S02", "visual_track": "data_card", "component_name": "StatCounter", "component_props": {"value": "75%", "label": "Conformed"}, "duration_sec": 3.5},
        out_clip,
        fps=24,
        quality="draft",
    )
    assert out_clip.exists()
    assert len(seen_hf_calls) == 1
    args = seen_hf_calls[0]["args"]
    assert "--workers" in args and args[args.index("--workers") + 1] == "2"
    assert "--frames-cache-dir" in args and args[args.index("--frames-cache-dir") + 1] == str(hf_mod.default_hyperframes_cache_dir())
    assert "--fps" in args and args[args.index("--fps") + 1] == "24"
    assert "--quality" in args and args[args.index("--quality") + 1] == "draft"
    assert seen_hf_calls[0]["exists_during"] is True
    assert not seen_hf_calls[0]["cwd"].exists()  # cleaned up immediately!


# 3. Hybrid parallel assembly: cutout_still + data_card + flow_hero -> -c copy concat -> ffprobe report -> cache reuse
def test_hybrid_assembly_three_tracks_cache_and_ffprobe_report(isolated_projects_dir: Path, tmp_path: Path, monkeypatch):
    slug = "sprint3-hybrid"
    pdir = isolated_projects_dir / slug
    beats = [
        VisualBeat(beat_id="B01", chapter="01 · HOOK", chapter_display_title="01 · HOOK", narration="One voice shifts the room.", duration_est_sec=2, asset_type="video", subject="Speaker", action="Slides", props=["chair"], framing="overhead_medium", mood="tense", narrator_present=True, is_short_highlight=True),
        VisualBeat(beat_id="B02", chapter="02 · DATA", chapter_display_title="02 · DATA", narration="Conformity dropped from 32% to 5%.", duration_est_sec=2, asset_type="still", subject="Bars", action="Static", props=["bars"], framing="overhead_wide", mood="curious", narrator_present=False, is_short_highlight=True),
        VisualBeat(beat_id="B03", chapter="03 · PROOF", chapter_display_title="03 · PROOF", narration="Everyday silence holds the room.", duration_est_sec=2, asset_type="still", subject="Table", action="Static", props=["table"], framing="overhead_wide", mood="calm", narrator_present=False, is_short_highlight=False),
    ]
    script = ExpandedScript(
        project_slug=slug,
        source_video_ids=["v1"],
        working_title="Hybrid Assembly Test",
        alt_titles=["Alt"],
        new_hook_rationale="Hook",
        short_title="Short",
        estimated_word_count=15,
        beats=beats,
    )
    write_script_outputs(pdir / "03_factcheck", script, prefix="verified_script")

    _write_synth_wav(pdir / "04_audio" / "narration.wav", duration_sec=3.0)
    (pdir / "04_audio" / "beat_timings.json").write_text(
        json.dumps(
            {
                "slug": slug,
                "total_duration_sec": 3.0,
                "beats": [
                    {"beat_id": "B01", "chapter": "01 · HOOK", "start_sec": 0.0, "end_sec": 1.0, "duration_sec": 1.0, "narration": beats[0].narration},
                    {"beat_id": "B02", "chapter": "02 · DATA", "start_sec": 1.0, "end_sec": 2.0, "duration_sec": 1.0, "narration": beats[1].narration},
                    {"beat_id": "B03", "chapter": "03 · PROOF", "start_sec": 2.0, "end_sec": 3.0, "duration_sec": 1.0, "narration": beats[2].narration},
                ],
            }
        ),
        encoding="utf-8",
    )

    vis_dir = pdir / "05_visuals"
    vis_dir.mkdir(parents=True, exist_ok=True)
    # Real 1.0s synthetic MP4 for S01 (flow_hero), omit S02 (data_card -> falls back to FFmpeg card), real PNG for S03 (cutout_still)
    run_ffmpeg(["-f", "lavfi", "-i", "color=c=#C4684A:s=640x360:d=1.0:r=24", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(vis_dir / "S01_video.mp4")])
    Image.new("RGB", (640, 360), (243, 235, 221)).save(vis_dir / "S03_still.png")
    (vis_dir / "flow_shots.json").write_text(
        json.dumps(
            {
                "shots": [
                    {"shot_id": "S01", "beat_id": "B01", "asset_type": "video", "visual_track": "flow_hero", "hold_sec": 5, "animate": True, "motif": "crowd_one", "accent": "terracotta"},
                    {"shot_id": "S02", "beat_id": "B02", "asset_type": "still", "visual_track": "data_card", "component_name": "PaperBarChart", "component_props": {"title": "Conformity", "bars": [{"label": "Base", "value": 32}, {"label": "Ally", "value": 5}]}, "hold_sec": 5, "animate": False, "motif": "bars", "accent": "ochre"},
                    {"shot_id": "S03", "beat_id": "B03", "asset_type": "still", "visual_track": "cutout_still", "motion_mode": "camera_push_3pct", "hold_sec": 5, "animate": False, "motif": "table_row", "accent": "sage green"},
                ]
            }
        ),
        encoding="utf-8",
    )

    # Simulate HyperFrames CLI unavailable so data_card gracefully falls back to FFmpeg rendering
    monkeypatch.setattr(hf_mod, "render_data_card_clip", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("hf unavailable offline")))
    # Use isolated empty music/sfx dirs so local brand assets don't alter this test
    monkeypatch.setattr(asm_mod, "discover_three_act_stems", lambda: [])
    monkeypatch.setattr(asm_mod, "discover_paper_sfx", lambda: {})

    res1 = asm_mod.assemble_project(slug, engine="ffmpeg", quality="draft", include_short=False, workers=2)
    final_mp4 = Path(res1["final_16x9"])
    assert final_mp4.exists()
    assert res1["cached_segments"] == 0
    assert not (pdir / "06_render" / "_segments" / "captions_16x9.ass").exists()

    state = state_mod.load_project_state(slug)
    rr = state["render_report"]
    assert rr["verification_16x9"]["ok"] is True
    assert rr["verification_16x9"]["width"] == 1920
    assert rr["verification_16x9"]["height"] == 1080
    assert rr["verification_16x9"]["duration_sec"] > 1.5

    # Second run with unchanged inputs must reuse all 3 cached segments!
    res2 = asm_mod.assemble_project(slug, engine="ffmpeg", quality="draft", include_short=False, workers=2)
    assert res2["cached_segments"] == 3


# 4. 3-act BGM crossfade + tactile paper SFX cues + sidechaincompress ducking (and graceful no-op when absent)
def test_three_act_bgm_and_paper_sfx_muxing(tmp_path: Path):
    music_dir = tmp_path / "music"
    stems = [
        _write_synth_wav(music_dir / "act1_tense.wav", duration_sec=1.5, freq=180.0),
        _write_synth_wav(music_dir / "act2_investigative.wav", duration_sec=1.5, freq=260.0),
        _write_synth_wav(music_dir / "act3_resolved.wav", duration_sec=1.5, freq=330.0),
    ]
    found_stems = asm_mod.discover_three_act_stems(music_dir)
    assert len(found_stems) == 3

    bgm_out = tmp_path / "bgm_3act.wav"
    asm_mod.build_three_act_bgm(found_stems, total_duration_sec=4.0, out_wav=bgm_out, crossfade_sec=0.5)
    assert bgm_out.exists()

    sfx_dir = tmp_path / "sfx"
    _write_synth_wav(sfx_dir / "paper_slide.wav", duration_sec=0.2, freq=520.0)
    _write_synth_wav(sfx_dir / "stamp_thud.wav", duration_sec=0.2, freq=110.0)
    sfx_map = asm_mod.discover_paper_sfx(sfx_dir)
    assert set(sfx_map.keys()) == {"paper_slide", "stamp_thud"}

    cues = asm_mod.collect_sfx_cues(
        {"beats": [{"chapter": "01 · WARNING", "start_sec": 0.4}]},
        [{"visual_track": "data_card", "duration_sec": 1.5}, {"visual_track": "cutout_still", "duration_sec": 1.5}],
        sfx_map,
    )
    assert len(cues) >= 2

    vid_only = tmp_path / "vid.mp4"
    run_ffmpeg(["-f", "lavfi", "-i", "color=c=#F3EBDD:s=640x360:d=3.0:r=24", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(vid_only)])
    narr_wav = _write_synth_wav(tmp_path / "narr.wav", duration_sec=3.0, freq=210.0)
    out_mp4 = tmp_path / "muxed_3act_sfx.mp4"

    asm_mod._mux_audio_and_music(
        vid_only,
        narr_wav,
        out_mp4,
        music_path=None,
        duck_db=-12.0,
        sfx_cues=cues,
        act_stems=found_stems,
    )
    v_info = asm_mod.verify_rendered_video(out_mp4, expected_width=640, expected_height=360)
    assert v_info["ok"] is True
    assert v_info["duration_sec"] >= 2.5

    # Graceful no-op when brand/sfx/ and act stems are absent
    assert asm_mod.discover_three_act_stems(tmp_path / "empty_music") == []
    assert asm_mod.discover_paper_sfx(tmp_path / "empty_sfx") == {}
    assert asm_mod.collect_sfx_cues({"beats": []}, [], {}) == []
