"""Offline Sprint 2 verification tests (style bible, 3-track flow_pack, HyperFrames components, caption decoupling, publish packaging)."""

from __future__ import annotations

import json
import shutil
import wave
from pathlib import Path

import pytest
from PIL import Image

from pipeline import assemble as asm_mod
from pipeline import config as cfg_mod
from pipeline import flow_pack as fp_mod
from pipeline import hyperframes_render as hf_mod
from pipeline import publish as pub_mod
from pipeline import state as state_mod
from pipeline.expand import ExpandedScript, VisualBeat, write_script_outputs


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
    monkeypatch.setattr(fp_mod, "project_dir", _pdir)
    monkeypatch.setattr(asm_mod, "project_dir", _pdir)
    monkeypatch.setattr(hf_mod, "project_dir", _pdir)
    monkeypatch.setattr(pub_mod, "project_dir", _pdir)
    return proj_root


# 1. style_bible.yaml + flow_pack 3-track routing, hero cap, >6s static split, data_card routing, draft-label ban & rembg graceful skip
def test_style_bible_and_flow_pack_three_tracks_and_autofixes(isolated_projects_dir: Path, tmp_path: Path, monkeypatch):
    style = cfg_mod.load_style_bible()
    pal = style["palette"]
    assert pal["cream_paper"] == "#F3EBDD"
    assert pal["charcoal_ink"] == "#2B2B2B"
    assert pal["terracotta"] == "#C4684A"
    assert pal["sage_green"] == "#8FA88A"
    assert pal["ochre"] == "#D4A23C"
    assert "Playfair Display" in style["typography"]["heading_font"]
    assert "Lora" in style["typography"]["body_serif_font"]
    assert "empty staircase" in style["banned_abstract_fillers"]
    assert "sunglasses" in style["banned_abstract_fillers"]

    slug = "sprint2-tracks"
    synthetic_shots = [
        {
            "shot_id": f"S{i:02d}",
            "beat_id": f"B{i:02d}",
            "chapter": "BODY 1" if i == 2 else f"0{min(6, i)} · THE TEST",
            "chapter_display_title": "BODY 1" if i == 2 else f"0{min(6, i)} · THE TEST",
            "script_line": (
                "Conformity dropped from 32% → 5% once one ally agreed."
                if i == 3
                else (
                    "The temperature was 53°F outside the hangar."
                    if i == 4
                    else "A lone speaker stood before the quiet room."
                )
            ),
            "motif": "crowd_one",
            "subject": "Empty staircase in fog" if i == 5 else "Single speaker before seven figures",
            "still_prompt": "Overhead shot of empty staircase" if i == 5 else "Overhead shot of paper cutout speaker",
            "animate": i in {1, 2, 6, 7, 8, 9, 10, 11, 12, 13, 14},  # 11 hero clips -> must cap to 10!
            "asset_type": "video" if i in {1, 2, 6, 7, 8, 9, 10, 11, 12, 13, 14} else "still",
            "hold_s": 10 if i == 5 else 6,
            "hold_sec": 10 if i == 5 else 6,
            "motion_mode": "static" if i == 5 else "",
            "accent": "sage green" if i == 10 else "terracotta",
            "on_screen_text": "TOOL" if i == 6 else "",
        }
        for i in range(1, 15)
    ]

    # Lint flags raw static >6s, hero >MAX_FLOW_HERO, banned abstract filler, and draft labels BEFORE autofix
    pre_errs = fp_mod.lint_flow_plan(synthetic_shots, "", check_final_accent=False, check_framing_streaks=False)
    assert any("flow_hero track count" in e or "exceeds max" in e or "static hold" in e or "banned abstract filler" in e for e in pre_errs)
    assert any("banned abstract filler" in e for e in pre_errs)
    assert any("draft label" in e for e in pre_errs)

    fixed_shots, patches = fp_mod.assign_visual_tracks_and_autofix(
        synthetic_shots, slug=slug, split_static_holds=True
    )
    assert sum(1 for s in fixed_shots if s["visual_track"] == "flow_hero") <= fp_mod.MAX_FLOW_HERO
    data_shots = [s for s in fixed_shots if s["visual_track"] == "data_card"]
    assert len(data_shots) == 2
    assert data_shots[0]["component_name"] == "PaperBarChart"
    assert data_shots[1]["component_name"] == "StatCounter"
    assert data_shots[1]["component_props"]["value"] == "53°F"

    # S05 (hold 10s static) was split into <= 6s sub-beats
    s05_subs = [s for s in fixed_shots if s.get("sub_beat_of") == "S05"]
    assert len(s05_subs) == 2
    assert all(s["hold_s"] <= 6 for s in s05_subs)
    assert patches  # logged demotions, splits, and draft-label fixes
    state = state_mod.load_project_state(slug)
    assert len(state["editorial_patches"]) >= len(patches)

    # Optional rembg helper gracefully skips when rembg is absent
    src_img = tmp_path / "sample.png"
    Image.new("RGB", (64, 64), (243, 235, 221)).save(src_img)
    monkeypatch.setattr(fp_mod, "ASSET_LIB_DIR", tmp_path / "asset_lib")
    monkeypatch.setattr(fp_mod, "ASSET_INDEX_PATH", tmp_path / "asset_lib" / "index.json")
    entry = fp_mod.register_asset(src_img, tags=["paper"], description="Sample", use_embeddings=False, remove_bg=True)
    assert entry["filename"] == "sample.png"
    assert "cutout_path" in entry


# 2. All 6 HyperFrames paper component templates render valid HTML/SVG with brand tokens
def test_hyperframes_six_paper_components_render_and_optional_cli_check(tmp_path: Path):
    components = [
        ("ChapterCard", {"chapter_display_title": "01 · THE WARNING"}),
        ("StatCounter", {"value": "32% → 5%", "label": "Conformity dropped with one ally", "sublabel": "Asch 1951"}),
        ("PaperBarChart", {"title": "Conformity Rate", "bars": [{"label": "Unanimous", "value": 32, "display": "32%"}, {"label": "One Ally", "value": 5, "display": "5%"}]}),
        ("ComparisonDiagram", {"title": "Line Judgment", "reference_label": "Standard", "reference_len": 0.65, "choices": [{"label": "A", "len": 0.45}, {"label": "B", "len": 0.65}, {"label": "C", "len": 0.85}], "highlight_index": 1}),
        ("QuoteCard", {"quote": "Folly is a more dangerous enemy of the good than malice.", "author": "Dietrich Bonhoeffer", "source": "1942"}),
        ("LayeredCutout", {"foreground_src": "./assets/fg.png", "background_src": "./assets/bg.png", "motion_mode": "stepped_jitter_10fps", "push_pct": 3.0}),
    ]
    for idx, (comp_name, props) in enumerate(components):
        doc = hf_mod.render_component_document(comp_name, props, duration_sec=4.0, fps=24)
        assert "#F3EBDD" in doc
        assert "#2B2B2B" in doc
        assert "Playfair Display" in doc
        assert "data-composition-id=\"root\"" in doc
        if comp_name == "ComparisonDiagram":
            assert "<svg" in doc and "<line" in doc
        if comp_name == "ChapterCard":
            assert "01" in doc and "THE WARNING" in doc
        if comp_name == "StatCounter":
            assert "32%" in doc
        if comp_name == "PaperBarChart":
            assert "Unanimous" in doc and "One Ally" in doc
        if comp_name == "QuoteCard":
            assert "Dietrich Bonhoeffer" in doc
        if comp_name == "LayeredCutout":
            assert "stepped_jitter_10fps" in doc

    # Optional hyperframes check --json if hyperframes CLI is directly installed
    if shutil.which("hyperframes") or shutil.which("hyperframes.cmd"):
        comp_dir = tmp_path / "hf_check"
        comp_dir.mkdir(parents=True, exist_ok=True)
        (comp_dir / "index.html").write_text(
            hf_mod.render_component_document("StatCounter", {"value": "75%", "label": "Test"}),
            encoding="utf-8",
        )
        res = hf_mod._run_hf_cli(["check", "--json"], cwd=comp_dir)
        assert res.returncode == 0


# 3. Caption decoupling: 16:9 omits karaoke captions; 9:16 retains kinetic captions; assemble handles all 3 tracks
def test_caption_decoupling_16x9_vs_9x16_and_three_track_assemble(isolated_projects_dir: Path, monkeypatch):
    slug = "sprint2-cap-decouple"
    pdir = isolated_projects_dir / slug
    beats = [
        VisualBeat(
            beat_id="B01",
            chapter="01 · THE WARNING",
            chapter_display_title="01 · THE WARNING",
            narration="Why do crowds go silent when one wrong answer spreads?",
            duration_est_sec=10,
            asset_type="video",
            subject="Speaker at table",
            action="Chair slides",
            props=["table"],
            framing="overhead_medium",
            mood="tense",
            narrator_present=True,
            is_short_highlight=True,
        ),
        VisualBeat(
            beat_id="B02",
            chapter="02 · THE NUMBERS",
            chapter_display_title="02 · THE NUMBERS",
            narration="Conformity fell from 32% → 5% with one honest ally.",
            duration_est_sec=10,
            asset_type="still",
            subject="Comparison bars",
            action="Static",
            props=["bars"],
            framing="overhead_wide",
            mood="curious",
            narrator_present=False,
            is_short_highlight=True,
        ),
    ]
    script = ExpandedScript(
        project_slug=slug,
        source_video_ids=["v1"],
        working_title="Why One Ally Breaks Silence",
        alt_titles=["One Ally"],
        new_hook_rationale="Tension",
        short_title="One Ally #Shorts",
        estimated_word_count=20,
        beats=beats,
    )
    write_script_outputs(pdir / "02_script", script, prefix="script")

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
                "total_duration_sec": 4.0,
                "beats": [
                    {"beat_id": "B01", "chapter": "01 · THE WARNING", "start_sec": 0.0, "end_sec": 2.0, "duration_sec": 2.0, "narration": beats[0].narration, "is_short_highlight": True},
                    {"beat_id": "B02", "chapter": "02 · THE NUMBERS", "start_sec": 2.0, "end_sec": 4.0, "duration_sec": 2.0, "narration": beats[1].narration, "is_short_highlight": True},
                ],
            }
        ),
        encoding="utf-8",
    )

    vis_dir = pdir / "05_visuals"
    vis_dir.mkdir(parents=True, exist_ok=True)
    # Provide S01_video.mp4 (flow_hero), omit S02 (data_card should auto-render without failing!)
    (vis_dir / "S01_video.mp4").write_bytes(b"MP4HERO")
    (vis_dir / "flow_shots.json").write_text(
        json.dumps(
            {
                "shots": [
                    {"shot_id": "S01", "beat_id": "B01", "asset_type": "video", "visual_track": "flow_hero", "hold_sec": 6, "animate": True, "motif": "crowd_one", "accent": "terracotta"},
                    {"shot_id": "S02", "beat_id": "B02", "asset_type": "still", "visual_track": "data_card", "component_name": "PaperBarChart", "component_props": {"title": "Conformity", "bars": [{"label": "Before", "value": 32}, {"label": "After", "value": 5}]}, "hold_sec": 6, "animate": False, "motif": "bars", "accent": "sage green"},
                ]
            }
        ),
        encoding="utf-8",
    )

    mux_ass_seen: list[object] = []

    def _fake_mux(video_only, narration_wav, out_mp4, music_path, duck_db=-12.0, ass_path=None, editorial_overlays=None, progress_bar_color=None, quality="standard", ctx=None):
        mux_ass_seen.append(ass_path)
        out_mp4.write_bytes(b"FINAL16X9")

    monkeypatch.setattr(asm_mod, "_render_segment_16x9", lambda **kw: kw["out_mp4"].write_bytes(b"SEG"))
    monkeypatch.setattr(asm_mod, "_concat_videos", lambda segs, out, ctx=None: out.write_bytes(b"VIDONLY"))
    monkeypatch.setattr(asm_mod, "_mux_audio_and_music", _fake_mux)
    monkeypatch.setattr(asm_mod, "probe_duration", lambda p: 4.0)

    # Even if captions=True is passed by legacy caller, 16:9 MUST NOT receive ASS karaoke captions
    res = asm_mod.assemble_project(slug, preview_placeholders=False, captions=True, include_short=False)
    assert Path(res["final_16x9"]).exists()
    assert mux_ass_seen == [None]
    assert not (pdir / "06_render" / "_segments" / "captions_16x9.ass").exists()

    # HyperFrames 16:9 omits karaoke captions; 9:16 retains kinetic captions
    prep = hf_mod.prepare_hyperframes_workspace(slug, captions=False)
    html_16x9 = prep["comp_path"].read_text(encoding="utf-8")
    html_short = prep["short_comp_path"].read_text(encoding="utf-8")
    assert "PaperBarChart" in html_16x9 or "Conformity" in html_16x9
    assert "cap-word" not in html_16x9
    assert "tt-box" in html_short or "cap-box" in html_short


# 4. publish.py pulls upstream packaging cleanly & stays backward-compatible with old pipeline.json
def test_publish_upstream_packaging_and_backward_compat(isolated_projects_dir: Path, monkeypatch):
    def _setup_proj(slug: str, with_packaging: bool) -> Path:
        pdir = isolated_projects_dir / slug
        beats = [
            VisualBeat(
                beat_id="B01",
                chapter="01 · THE WARNING",
                narration="Why do rooms go quiet when consensus feels expensive?",
                duration_est_sec=10,
                asset_type="video",
                subject="Table",
                action="Slides",
                props=["table"],
                framing="overhead_medium",
                mood="tense",
                narrator_present=True,
                is_short_highlight=True,
            )
        ]
        script = ExpandedScript(
            project_slug=slug,
            source_video_ids=["v1"],
            working_title="Original Script Title",
            alt_titles=["Alt One", "Alt Two"],
            new_hook_rationale="Tension",
            short_title="Short Title",
            estimated_word_count=10,
            beats=beats,
        )
        write_script_outputs(pdir / "02_script", script, prefix="script")
        (pdir / "06_render").mkdir(parents=True, exist_ok=True)
        (pdir / "06_render" / "final_16x9.mp4").write_bytes(b"MP4")
        (pdir / "06_render" / "short_9x16.mp4").write_bytes(b"MP4")
        if with_packaging:
            state_mod.update_project_section(
                slug,
                "packaging",
                {
                    "named_concept": "Manufactured Unanimity",
                    "selected_title": "Why Manufactured Unanimity Silences Smart Rooms",
                    "title_candidates": [
                        {"candidate_title": "Why Manufactured Unanimity Silences Smart Rooms"},
                        {"candidate_title": "The Manufactured Unanimity Trap"},
                        {"candidate_title": "How One Ally Breaks Manufactured Unanimity"},
                    ],
                    "thumbnail_concepts": [
                        "Lone white cutout facing six dark terracotta silhouettes",
                        "Single raised sage-green arm beside silent charcoal crowd",
                        "Chalk line snapping in two on warm cream cardstock",
                    ],
                },
            )
        else:
            # Legacy pipeline.json without schema_version or packaging
            (pdir / "pipeline.json").write_text(json.dumps({"slug": slug, "stages": {"assemble": {"status": "done"}}}), encoding="utf-8")
        return pdir

    def _fake_pub_llm(**kwargs):
        schema = kwargs["schema_cls"]
        if schema is pub_mod.YouTubeMetadata:
            return (
                pub_mod.YouTubeMetadata(
                    title="Placeholder Title",
                    description="Summary paragraph.",
                    tags=["philosophy"],
                    short_title="Short Title #Shorts",
                    short_description="Short desc #Shorts",
                    chapter_titles=["The Warning"],
                ),
                "mock",
            )
        return (
            pub_mod.ThumbnailPlan(
                thumbnail_hook="",
                thumbnail_prompt=(
                    "16:9 YouTube thumbnail, mixed-media hand-cut paper collage editorial illustration, "
                    "anchored on the left side with crowded terracotta silhouettes looming over a trapped faceless sage-green paper human silhouette, "
                    "opening naturally across the right half into uncluttered warm cream cardstock, no faces, no text."
                ),
            ),
            "mock",
        )

    monkeypatch.setattr(pub_mod, "generate_structured_with_fallback", _fake_pub_llm)

    # With packaging + verify publish_project defaults to dry_run=True
    _setup_proj("pub-packaged", with_packaging=True)
    res_pkg = pub_mod.publish_project("pub-packaged")  # default dry_run=True
    assert res_pkg["dry_run"] is True
    meta_pkg = json.loads((isolated_projects_dir / "pub-packaged" / "07_publish" / "youtube_metadata.json").read_text(encoding="utf-8"))
    assert meta_pkg["title"] == "Why Manufactured Unanimity Silences Smart Rooms"
    assert meta_pkg["named_concept"] == "Manufactured Unanimity"
    assert len(meta_pkg["title_variants"]) == 3
    assert len(meta_pkg["thumbnail_variants"]) == 3

    # Backward-compatible with old pipeline.json (no packaging)
    _setup_proj("pub-legacy", with_packaging=False)
    res_leg = pub_mod.publish_project("pub-legacy")
    assert res_leg["dry_run"] is True
    meta_leg = json.loads((isolated_projects_dir / "pub-legacy" / "07_publish" / "youtube_metadata.json").read_text(encoding="utf-8"))
    assert meta_leg["title"] == "Placeholder Title"
    assert len(meta_leg["thumbnail_variants"]) == 3


def test_literal_noun_anchoring_tropes_and_two_group_experiment_routing():
    from pipeline import flow_pack as fp_mod
    from pipeline.expand import ExpandedScript, VisualBeat

    script = ExpandedScript(
        project_slug="literal-anchoring-test",
        source_video_ids=["v1"],
        working_title="Locked Doors & Darkrooms",
        alt_titles=[],
        new_hook_rationale="Tension",
        short_title="Locked Doors #Shorts",
        estimated_word_count=26,
        beats=[
            VisualBeat(
                beat_id="B01",
                chapter="01 · THE DOORS",
                narration="Why does holding one brass key in front of two locked wooden doors freeze your judgment?",
                display_text="Why does holding one brass key in front of two locked wooden doors freeze your judgment?",
                duration_est_sec=10,
                asset_type="video",
                subject="Brass key before two locked wooden doors",
                action="Brass key slides left",
                props=["brass key", "wooden doors"],
                framing="overhead_medium",
                mood="tense",
                narrator_present=False,
                is_short_highlight=True,
            ),
            VisualBeat(
                beat_id="B02",
                chapter="02 · THE EXPERIMENT",
                narration="Half the class was told they could swap their print, while the other half had to keep theirs forever.",
                display_text="Half the class was told they could swap their print, while the other half had to keep theirs forever.",
                duration_est_sec=10,
                asset_type="still",
                subject="Two prints in a darkroom",
                action="Static",
                props=["prints"],
                framing="overhead_wide",
                mood="curious",
                narrator_present=False,
                is_short_highlight=False,
            ),
        ],
    )
    shots = fp_mod.plan_flow_shots(script)
    assert len(shots) == 2
    s1_low = f"{shots[0]['subject']} {shots[0]['still_prompt']}".lower()
    assert "brass key" in s1_low
    assert "doors" in s1_low
    assert "fountain pen" not in s1_low
    assert "pedestal" not in s1_low
    assert "masking-tape corners" not in s1_low
    assert "taped card" not in s1_low
    assert "slides forward" not in (shots[0].get("animate_prompt") or "").lower()

    # Two-group experiment detection -> ComparisonDiagram & data_card track
    spec = fp_mod.detect_data_card_spec(script.beats[1].display_text, script.beats[1].chapter)
    assert spec is not None and spec[0] == "ComparisonDiagram"
    fixed_shots, _ = fp_mod.assign_visual_tracks_and_autofix(shots, " ".join(b.narration for b in script.beats))
    assert fixed_shots[1]["visual_track"] == "data_card"
    assert fixed_shots[1]["component_name"] == "ComparisonDiagram"

    # Lint catches unprompted generic tropes when narration does not mention them
    bad_shot = dict(shots[0])
    bad_shot["subject"] = "a vintage fountain pen beside a figure on a pedestal"
    bad_shot["still_prompt"] = fp_mod.still_prompt(
        bad_shot["subject"],
        "resting calmly at center",
        "mustard",
        "medium",
    )
    errs = fp_mod.lint_flow_plan([bad_shot], bad_shot["full_text"], check_final_accent=False, check_framing_streaks=False)
    assert any("banned generic trope 'fountain pen'" in e for e in errs)
    assert any("banned generic trope 'figure on a pedestal'" in e for e in errs)


def test_dynamic_layouts_motion_verbs_and_anti_repetition_linter():
    from pipeline import config as cfg_mod
    from pipeline import flow_pack as fp_mod
    from pipeline.expand import ExpandedScript, VisualBeat

    style = cfg_mod.load_style_bible()
    assert style["layout_taxonomy"] == [
        "split_comparison",
        "macro_detail",
        "wide_isolation",
        "diagonal_tension",
        "layered_stack",
        "cast_shadow_metaphor",
    ]
    assert "hinge_pivot" in style["motion_verb_bank"]
    assert style["motion_verb_bank"]["stamp_settle"]["sfx"] == "stamp_thud"
    assert set(style["emotional_accent_arc"].keys()) == {"terracotta", "ochre", "sage", "charcoal"}
    assert "center-weighted layout" not in style["fixed_text"]["style_suffix"].lower()

    beats = [
        VisualBeat(
            beat_id="B01",
            chapter="01 · THE DOORS",
            narration="Why does holding one brass key in front of two locked wooden doors freeze your judgment?",
            display_text="Why does holding one brass key in front of two locked wooden doors freeze your judgment?",
            duration_est_sec=10,
            asset_type="video",
            subject="Brass key before wooden doors",
            action="Brass key slides left",
            props=["brass key"],
            framing="overhead_medium",
            mood="tense",
            narrator_present=False,
            is_short_highlight=True,
        ),
        VisualBeat(
            beat_id="B02",
            chapter="02 · THE CLOCK",
            narration="Three vintage clocks ticked beside an archive ledger as deadlines pressed down.",
            display_text="Three vintage clocks ticked beside an archive ledger as deadlines pressed down.",
            duration_est_sec=10,
            asset_type="video",
            subject="Three vintage clocks",
            action="Clock hand pivots",
            props=["clocks"],
            framing="overhead_wide",
            mood="analytical",
            narrator_present=False,
            is_short_highlight=False,
        ),
    ]
    script = ExpandedScript(
        project_slug="dynamic-layout-test",
        source_video_ids=["v1"],
        working_title="Dynamic Layout Test",
        alt_titles=[],
        new_hook_rationale="Tension",
        short_title="Short #Shorts",
        estimated_word_count=26,
        beats=beats,
    )
    shots = fp_mod.plan_flow_shots(script)
    assert len(shots) == 2
    for sh in shots:
        assert sh["anchor_noun"]
        assert sh["visual_tension"]
        assert sh["layout_type"] in fp_mod.LAYOUT_TAXONOMY
        assert sh["dominant_accent"] in {"terracotta", "ochre", "sage", "charcoal"}
        assert sh["motion_verb"] in style["motion_verb_bank"]
        assert "center-weighted layout" not in sh["still_prompt"].lower()
        assert fp_mod.LAYOUT_FRAMING_PHRASES[sh["layout_type"]].lower() in sh["still_prompt"].lower()
        assert sh["visual_tension"].lower() in sh["still_prompt"].lower()
        anim_p = sh["animate_prompt"] or ""
        assert not any(f"{k}:" in anim_p for k in style["motion_verb_bank"])
        assert "(" not in anim_p
    assert shots[0]["layout_type"] != shots[1]["layout_type"]
    assert shots[0]["motion_verb"] != shots[1]["motion_verb"]

    # Force duplicate layout_type, duplicate flow_hero motion_verb, 3-shot anchor repeat, & center-weighted layout
    bad_s1 = dict(shots[0])
    bad_s2 = dict(shots[1])
    bad_s2["callback_of"] = None
    bad_s2["layout_type"] = bad_s1["layout_type"]
    bad_s2["motion_verb"] = bad_s1["motion_verb"]
    bad_s2["anchor_noun"] = bad_s1["anchor_noun"]
    bad_s2["still_prompt"] = bad_s2["still_prompt"] + " center-weighted layout"

    errs = fp_mod.lint_flow_plan([bad_s1, bad_s2], " ".join(b.narration for b in beats), check_final_accent=False, check_framing_streaks=False)
    assert any("adjacent duplicate layout_type" in e for e in errs)
    assert any("adjacent duplicate motion_verb" in e for e in errs)
    assert any("flow_hero reuses motion_verb" in e for e in errs)
    assert any("anchor_noun" in e and "3-shot window" in e for e in errs)
    assert any("center-weighted layout" in e for e in errs)

    # Deliberate Ending callback exempts anchor_noun reuse within 3-shot window
    cb_s2 = dict(bad_s2, callback_of="S01")
    cb_errs = fp_mod.lint_flow_plan([bad_s1, cb_s2], " ".join(b.narration for b in beats), check_final_accent=False, check_framing_streaks=False)
    assert not any("anchor_noun" in e and "3-shot window" in e for e in cb_errs)

    fixed_shots, patches = fp_mod.assign_visual_tracks_and_autofix([bad_s1, bad_s2], " ".join(b.narration for b in beats))
    assert fixed_shots[0]["layout_type"] != fixed_shots[1]["layout_type"]
    assert fixed_shots[0]["motion_verb"] != fixed_shots[1]["motion_verb"]
    assert any(p["type"] == "layout_type_dedup" for p in patches)
    assert any(p["type"] == "motion_verb_dedup" for p in patches)


def test_kierkegaard_beats_no_legacy_archetypes_or_grammar_bugs():
    beats = [
        VisualBeat(
            beat_id="B01",
            chapter="01 · THE DOORS",
            narration="Imagine holding one brass key in front of two locked wooden doors.",
            display_text="Imagine holding one brass key in front of two locked wooden doors.",
            duration_est_sec=10,
            asset_type="video",
            subject="brass key before two locked wooden doors",
            action="Brass key slides gently left",
            props=["brass key", "two locked wooden doors"],
            framing="overhead_medium",
            mood="tense",
            narrator_present=False,
            is_short_highlight=True,
        ),
        VisualBeat(
            beat_id="B02",
            chapter="02 · COPENHAGEN",
            narration="He returned the engagement ring beside an unsigned desk letter.",
            display_text="He returned the engagement ring beside an unsigned desk letter.",
            duration_est_sec=10,
            asset_type="still",
            subject="engagement ring on cream table",
            action="Static",
            props=["engagement ring"],
            framing="closeup_cutout",
            mood="reflective",
            narrator_present=False,
            is_short_highlight=False,
        ),
        VisualBeat(
            beat_id="B03",
            chapter="03 · THE JAM STUDY",
            narration="Shoppers froze before 24 jam jars vs 6 jam jars on the shelf.",
            display_text="Shoppers froze before 24 jam jars vs 6 jam jars on the shelf.",
            duration_est_sec=10,
            asset_type="still",
            subject="24 jam jars vs 6 jam jars",
            action="Static",
            props=["24 jam jars", "6 jam jars"],
            framing="overhead_wide",
            mood="analytical",
            narrator_present=False,
            is_short_highlight=True,
        ),
        VisualBeat(
            beat_id="B04",
            chapter="04 · THE NOTEPAD",
            narration="At 2 a.m. a yellow notepad sits beside a wall calendar.",
            display_text="At 2 a.m. a yellow notepad sits beside a wall calendar.",
            duration_est_sec=10,
            asset_type="still",
            subject="yellow notepad beside wall calendar",
            action="Static",
            props=["yellow notepad", "wall calendar"],
            framing="overhead_medium",
            mood="tense",
            narrator_present=False,
            is_short_highlight=False,
        ),
        VisualBeat(
            beat_id="B05",
            chapter="05 · THE DARKROOM",
            narration="Participants compared two black-and-white darkroom prints in silence.",
            display_text="Participants compared two black-and-white darkroom prints in silence.",
            duration_est_sec=10,
            asset_type="video",
            subject="two black-and-white darkroom prints",
            action="Darkroom prints slide gently sideways",
            props=["darkroom prints"],
            framing="overhead_wide",
            mood="analytical",
            narrator_present=False,
            is_short_highlight=False,
        ),
        VisualBeat(
            beat_id="B06",
            chapter="Ending · THE KEY",
            narration="One quiet habit sets the brass key cleanly down.",
            display_text="One quiet habit sets the brass key cleanly down.",
            duration_est_sec=10,
            asset_type="still",
            subject="brass key resting cleanly",
            action="Static",
            props=["brass key"],
            framing="overhead_medium",
            mood="hopeful",
            narrator_present=False,
            is_short_highlight=False,
        ),
    ]
    script = ExpandedScript(
        project_slug="kierkegaard-regret-test",
        source_video_ids=["v1"],
        working_title="Kierkegaard Choice Regret",
        alt_titles=[],
        new_hook_rationale="Tension",
        short_title="Choice Regret #Shorts",
        estimated_word_count=65,
        beats=beats,
    )
    full_script = " ".join((b.display_text or b.narration) for b in beats)
    shots = fp_mod.plan_flow_shots(script)
    assert len(shots) == 6

    errs = fp_mod.lint_flow_plan(
        shots,
        full_script,
        check_final_accent=True,
        check_framing_streaks=False,
    )
    assert errs == []

    banned_leaks = (
        "pastor",
        "stethoscope",
        "control panel",
        "pedestal",
        "staircase",
        "the a ",
        "the an ",
        "the the ",
        "layered with layered",
    )
    for sh in shots:
        combined = " ".join(
            str(sh.get(k) or "")
            for k in ("subject", "supporting_layers", "still_prompt", "visual_tension", "animate_prompt")
        ).lower()
        for leak in banned_leaks:
            assert leak not in combined, f"{sh['shot_id']} leaked '{leak}': {combined}"

    by_beat = {sh["beat_id"]: sh for sh in shots}
    assert "brass key" in (by_beat["B01"]["still_prompt"] + " " + by_beat["B01"]["subject"]).lower()
    assert "ring" in (by_beat["B02"]["still_prompt"] + " " + by_beat["B02"]["subject"]).lower()
    assert "jam" in (by_beat["B03"]["still_prompt"] + " " + by_beat["B03"]["subject"]).lower()
    assert "notepad" in (by_beat["B04"]["still_prompt"] + " " + by_beat["B04"]["subject"]).lower()
    b05_txt = (by_beat["B05"]["still_prompt"] + " " + by_beat["B05"]["subject"]).lower()
    assert ("prints" in b05_txt) or ("darkroom" in b05_txt)

    # Final post-assembly gate catches synthetic trope / broken-grammar leaks even if injected after fallback
    for bad_phrase, expected_err in (
        ("a towering mustard pedestal at center", "pedestal"),
        ("a tall sage green staircase at center", "staircase"),
        ("straining across the a pair of doors", "broken duplicate article grammar"),
        ("layered with layered archival strips", "layered with layered"),
    ):
        bad_shot = dict(shots[1])
        bad_shot["subject"] = bad_phrase
        bad_shot["still_prompt"] = (
            bad_shot["still_prompt"].replace(shots[1]["subject"], bad_phrase)
            if shots[1]["subject"] in bad_shot["still_prompt"]
            else f"Overhead medium shot of {bad_phrase}, arranged cleanly on open cream paper."
        )
        gate_errs = fp_mod.lint_flow_plan(
            [bad_shot],
            full_script,
            check_final_accent=False,
            check_framing_streaks=False,
        )
        assert any(expected_err in e.lower() for e in gate_errs), f"Expected '{expected_err}' in {gate_errs}"


def test_flow_pack_clean_animate_sub6s_holds_data_cards_dedup_and_short_hero(isolated_projects_dir: Path):
    slug = "flow-pack-hardening"
    pdir = isolated_projects_dir / slug
    beats = [
        VisualBeat(
            beat_id="B01",
            chapter="01 · THE KEY",
            narration="Why does holding one brass key beside two doors freeze your judgment?",
            display_text="Why does holding one brass key beside two doors freeze your judgment?",
            duration_est_sec=10,
            asset_type="still",
            subject="brass key beside brass key",
            action="Brass key slides gently left",
            props=["brass key"],
            framing="overhead_medium",
            mood="tense",
            narrator_present=False,
            is_short_highlight=False,
        ),
        VisualBeat(
            beat_id="B02",
            chapter="02 · THE PRINT",
            narration="Participants compared two black-and-white darkroom prints stamped with dates.",
            display_text="Participants compared two black-and-white darkroom prints stamped with dates.",
            duration_est_sec=12,
            asset_type="still",
            subject="darkroom prints prints marked with dates beside tray beside lamp",
            action="Static",
            props=["darkroom prints"],
            framing="overhead_wide",
            mood="analytical",
            narrator_present=False,
            is_short_highlight=True,
        ),
        VisualBeat(
            beat_id="B03",
            chapter="03 · THE NUMBERS",
            narration="Satisfaction fell 75% while urgency jumped 2,300% across 77 participants.",
            display_text="Satisfaction fell 75% while urgency jumped 2,300% across 77 participants.",
            duration_est_sec=12,
            asset_type="data_card",
            subject="Comparison counter",
            action="Static",
            props=["counter"],
            framing="overhead_medium",
            mood="analytical",
            narrator_present=False,
            is_short_highlight=True,
        ),
        VisualBeat(
            beat_id="B04",
            chapter="04 · THE SWAP",
            narration="Half the class could swap prints while the other half kept theirs.",
            display_text="Half the class could swap prints while the other half kept theirs.",
            duration_est_sec=12,
            asset_type="still",
            subject="Two prints",
            action="Static",
            props=["prints"],
            framing="overhead_wide",
            mood="curious",
            narrator_present=False,
            is_short_highlight=False,
        ),
        VisualBeat(
            beat_id="B05",
            chapter="Ending · THE KEY",
            narration="One steady habit sets the brass key cleanly down.",
            display_text="One steady habit sets the brass key cleanly down.",
            duration_est_sec=10,
            asset_type="still",
            subject="brass key resting cleanly",
            action="Static",
            props=["brass key"],
            framing="overhead_medium",
            mood="hopeful",
            narrator_present=False,
            is_short_highlight=False,
        ),
    ]
    script = ExpandedScript(
        project_slug=slug,
        source_video_ids=["v1"],
        working_title="Flow Pack Hardening",
        alt_titles=[],
        new_hook_rationale="Tension",
        short_title="Hardening #Shorts",
        estimated_word_count=68,
        beats=beats,
    )
    write_script_outputs(pdir / "02_script", script, prefix="script")
    sheet_path = fp_mod.generate_flow_pack(slug, use_llm=False)
    payload = json.loads((pdir / "05_visuals" / "flow_shots.json").read_text(encoding="utf-8"))
    shots = payload["shots"]
    sheet_md = sheet_path.read_text(encoding="utf-8")

    # 1. Clean ANIMATE prompts (zero raw snake_case keys or unclosed '(')
    raw_keys = ("hinge_pivot:", "peel_reveal:", "stamp_settle:", "unfold_open:", "part_split:", "shadow_sweep:")
    for sh in shots:
        anim_p = str(sh.get("animate_prompt") or "")
        if anim_p and anim_p != "no":
            assert not any(k in anim_p for k in raw_keys), f"{sh['shot_id']} leaked raw key: {anim_p}"
            assert "(" not in anim_p, f"{sh['shot_id']} has parenthetical/unclosed '(': {anim_p}"

        # 2. Text-free surfaces & clean deduplicated string splicing
        still_p = str(sh.get("still_prompt") or "")
        if "clean text-free paper surfaces" in still_p.lower():
            for bad_dir in ("marked ", "stamped ", "titled ", "labeled "):
                assert bad_dir not in still_p.lower(), f"{sh['shot_id']} still has '{bad_dir}': {still_p}"
        assert "prints prints" not in still_p.lower()
        assert "brass key beside brass key" not in still_p.lower()

    # 3. Non-hero shots split <= 6.0s in exported JSON and markdown
    for sh in shots:
        if sh.get("visual_track") != "flow_hero":
            assert float(sh["hold_sec"]) <= 6.0, f"{sh['shot_id']} exceeded 6.0s: {sh['hold_sec']}"

    # 4. Data card routing for 75% / 2,300% / Half the class in flow_shots.json & flow_shot_sheet.md
    b03_shots = [s for s in shots if s["beat_id"] == "B03"]
    b04_shots = [s for s in shots if s["beat_id"] == "B04"]
    assert b03_shots and all(s["visual_track"] == "data_card" for s in b03_shots)
    assert b04_shots and all(s["visual_track"] == "data_card" for s in b04_shots)
    assert "visual_track: data_card" in sheet_md

    # 5. >= 1 animated flow_hero shot inside Short highlight window
    assert any(s.get("is_short_highlight") and s.get("animate") for s in shots)


def test_shot_director_upgrade_prompts_and_unique_hero_moves():
    from pipeline import flow_pack as fp_mod

    # 1. Raw snake_case keys are stripped from motion_prompt and flagged by lint_flow_plan
    p = fp_mod.motion_prompt("hinge_pivot: The brass needle pivots toward north", motion_verb="hinge_pivot")
    assert p is not None
    assert "hinge_pivot:" not in p
    assert "stops level" in p
    assert p.startswith(fp_mod.MOTION_PREFIX)
    assert fp_mod.MOTION_TAIL_ROTATE in p

    # 2. Custom motion without motion_verb gets an explicit stop point
    p_custom = fp_mod.motion_prompt("The charcoal bar slides gently across center", motion_type="translate")
    assert p_custom is not None
    assert "holds still" in p_custom

    # 3. Up to 10 hero verbs & camera moves are available with zero repetition
    bank = fp_mod._load_motion_verb_bank()
    assert len(bank) >= 10
    assert len(fp_mod.HERO_CAMERA_MOVES) >= 10

    # 4. Linter rejects duplicate camera_move on flow_hero shots and leaked snake_case keys
    base_still = fp_mod.still_prompt("brass needle", "poised cleanly at center", "terracotta", "medium")
    s1 = {
        "shot_id": "S01",
        "beat_id": "B01",
        "script_line": "Brass needle turns.",
        "hold_s": 5,
        "motif": "custom",
        "subject": "brass needle",
        "pose": "poised cleanly at center",
        "accent": "terracotta",
        "distance": "medium",
        "animate": True,
        "asset_type": "video",
        "visual_track": "flow_hero",
        "motion_verb": "hinge_pivot",
        "camera_move": "locked_overhead_hinge",
        "motion_type": "rotate",
        "animate_prompt": p,
        "still_prompt": base_still,
    }
    s2 = {
        **s1,
        "shot_id": "S02",
        "beat_id": "B02",
        "motion_verb": "dial_turn",
        "camera_move": "locked_overhead_hinge",  # duplicate camera_move
        "animate_prompt": fp_mod.motion_prompt("The brass needle rotates clockwise", motion_verb="dial_turn"),
    }
    errs = fp_mod.lint_flow_plan([s1, s2], "Brass needle turns. " * 20)
    assert any("repeats camera_move" in e for e in errs)

    s_leak = {**s1, "animate_prompt": f"{fp_mod.MOTION_PREFIX} hinge_pivot: needle turns, {fp_mod.MOTION_TAIL_ROTATE}"}
    errs_leak = fp_mod.lint_flow_plan([s_leak], "Brass needle turns. " * 20)
    assert any("raw snake_case key" in e for e in errs_leak)



