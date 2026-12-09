"""API and static UI tests for Paper Philosophy Studio."""

from __future__ import annotations

import io
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image

from pipeline.config import BRAND_DIR, project_dir
from pipeline.expand import ExpandedScript, VisualBeat, write_script_outputs
from pipeline.web.app import app

client = TestClient(app)


def _make_png_bytes() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), "#C85A32").save(buf, format="PNG")
    return buf.getvalue()


def test_index_and_health():
    resp = client.get("/")
    assert resp.status_code == 200
    assert "no-store" in resp.headers.get("cache-control", "")
    assert "/static/app.js?v=" in resp.text
    assert "/static/styles.css?v=" in resp.text
    assert "Paper Philosophy" in resp.text
    assert "Glossary &amp; Scoring" in resp.text
    assert "Philosophical Categories" in resp.text
    assert "Paper-Collage Animation Rank" in resp.text
    assert 'id="btn-copy-all-script"' in resp.text
    assert "Copy All Script" in resp.text
    assert 'id="btn-regenerate-script"' in resp.text
    assert 'id="regen-model"' in resp.text
    assert 'id="btn-copy-all-prompts"' in resp.text
    assert "Copy All Shot Prompts" in resp.text
    assert 'id="btn-regenerate-visuals"' in resp.text
    assert 'id="visuals-planner-mode"' in resp.text
    assert 'id="btn-regenerate-selected-visuals"' in resp.text
    assert 'id="btn-select-visible-shots"' in resp.text
    assert 'id="btn-select-fallback-shots"' in resp.text
    assert 'id="visuals-regen-note"' in resp.text
    assert 'id="bank-filter-project"' in resp.text
    assert 'id="expand-auto-factcheck"' in resp.text
    assert 'id="script-factcheck-bar"' in resp.text
    assert 'id="input-bgm-upload"' in resp.text
    assert 'id="btn-upload-bgm"' in resp.text
    assert 'id="input-short-bgm-upload"' in resp.text
    assert 'id="btn-short-upload-bgm"' in resp.text
    assert 'id="sel-assemble-quality"' in resp.text
    assert 'id="short-assemble-quality"' in resp.text
    assert 'id="sel-publish-thumb-mode"' in resp.text
    assert 'id="publish-videos-wrap"' in resp.text
    assert "acestep" not in resp.text.lower()
    assert 'data-step="factcheck"' not in resp.text
    assert 'id="step-factcheck"' not in resp.text
    assert 'id="gemini-web-url"' in resp.text
    assert 'id="btn-save-gemini-url"' in resp.text
    assert 'id="btn-expand-gemini-web"' in resp.text
    assert 'id="btn-studio-expand-gemini-web"' in resp.text
    assert 'id="btn-factcheck-gemini-web"' in resp.text
    assert 'id="btn-visuals-gemini-web"' in resp.text

    app_js = (Path(__file__).resolve().parents[1] / "src" / "pipeline" / "web" / "static" / "app.js").read_text(encoding="utf-8")
    assert "window.confirm" not in app_js
    assert "btn-run-factcheck" not in app_js
    assert "btn-copy-publish-tags" in app_js
    assert 'hashtagList.join(" ")' in app_js
    assert "btn-download-clean-script" in app_js
    assert "btn-copy-short-thumb-prompt" in app_js
    assert "btn-download-long" in app_js
    assert "btn-download-short" in app_js

    health = client.get("/api/health")
    assert health.status_code == 200
    data = health.json()
    assert data["ffmpeg"] is True
    assert data["ffprobe"] is True
    assert "video_encoder" in data
    assert data["paper_grain"] is True
    assert "acestep" not in data
    assert "keys" in data


def test_bank_manual_and_list():
    vid = "_web_test_vid"
    add_resp = client.post(
        "/api/bank/manual",
        json={
            "video_id": vid,
            "title": "Test Stoic Fragment",
            "transcript": "Waste no more time arguing what a good person should be. Be one.",
            "handle": "@philosophyminis",
        },
    )
    assert add_resp.status_code == 200
    assert add_resp.json()["item"]["video_id"] == vid

    list_resp = client.get("/api/bank", params={"q": "arguing", "page": 1, "page_size": 10})
    assert list_resp.status_code == 200
    payload = list_resp.json()
    assert "total_pages" in payload
    ids = [it["video_id"] for it in payload["items"]]
    assert vid in ids

    facets_resp = client.get("/api/bank/facets")
    assert facets_resp.status_code == 200
    assert "counts" in facets_resp.json()

    clusters_resp = client.get("/api/bank/clusters")
    assert clusters_resp.status_code == 200
    assert "clusters" in clusters_resp.json()

    rel_resp = client.get(f"/api/bank/{vid}/related")
    assert rel_resp.status_code == 200
    assert "items" in rel_resp.json()


def test_brand_validation():
    res = client.get("/api/brand")
    assert res.status_code == 200
    assert "style_bible_yaml" in res.json()

    bad = client.put("/api/brand/style-bible", json={"content": "just a string, not a mapping"})
    assert bad.status_code == 400


def test_project_studio_flow_upload_and_media_security():
    slug = "_pytest_web_proj"
    pdir = project_dir(slug)
    (pdir / "05_visuals" / "flow_shots.json").unlink(missing_ok=True)
    beats = [
        VisualBeat(
            beat_id="B01",
            chapter="Chapter 1",
            narration="Initial hook line for web UI test.",
            duration_est_sec=12,
            asset_type="still",
            subject="Paper sage holding a brass lantern",
            action="Static cutout",
            props=["brass lantern"],
            framing="overhead_medium",
            mood="curious",
            narrator_present=True,
            is_short_highlight=True,
        )
    ]
    script = ExpandedScript(
        project_slug=slug,
        source_video_ids=["_web_test_vid"],
        working_title="Web Studio Test Essay",
        alt_titles=["Alt 1"],
        new_hook_rationale="Hook rationale",
        short_title="Short Test #Shorts",
        estimated_word_count=7,
        beats=beats,
    )
    write_script_outputs(pdir / "02_script", script, prefix="script")

    detail = client.get(f"/api/projects/{slug}")
    assert detail.status_code == 200
    assert detail.json()["script"]["working_title"] == "Web Studio Test Essay"
    assert detail.json()["flow_uncompiled"] is True

    # Update script narration
    updated = detail.json()["script"]
    updated["beats"][0]["narration"] = "Updated narration text for testing word count recalculation."
    put_resp = client.put(f"/api/projects/{slug}/script", json=updated)
    assert put_resp.status_code == 200
    assert put_resp.json()["word_count"] == 8

    # Compile Flow pack (deterministic mode for offline test)
    fp_resp = client.post(f"/api/projects/{slug}/flow-pack?ai=false")
    assert fp_resp.status_code == 200
    assert "llm_fallback_batches" in fp_resp.json()
    assert (pdir / "05_visuals" / "flow_shot_sheet.md").exists()
    assert client.get(f"/api/projects/{slug}").json()["flow_uncompiled"] is False

    # Upload visual for B01
    up_resp = client.post(
        f"/api/projects/{slug}/visuals/B01",
        data={"asset_type": "still", "save_to_library": "false", "tags": "", "description": ""},
        files={"file": ("B01_still.png", _make_png_bytes(), "image/png")},
    )
    assert up_resp.status_code == 200
    media_url = up_resp.json()["media_url"]
    assert media_url == f"/api/projects/{slug}/media/05_visuals/B01_still.png"

    # Fetch uploaded media safely
    media_resp = client.get(media_url)
    assert media_resp.status_code == 200

    # Path traversal protection
    bad_media = client.get(f"/api/projects/{slug}/media/../../.env")
    assert bad_media.status_code in {400, 403, 404}


def test_job_progress_and_cancel_endpoint():
    import time
    from pipeline.progress import RunContext
    from pipeline.web.jobs import job_manager

    # 1. Normal job finishes at 100%
    def quick_fn(ctx: RunContext):
        ctx.progress(45, "Working...")
        return {"ok": True}

    job1 = job_manager.submit("test_quick", None, quick_fn)
    for _ in range(30):
        detail = client.get(f"/api/jobs/{job1['id']}").json()["job"]
        if detail["status"] == "done":
            break
        time.sleep(0.05)
    assert detail["status"] == "done"
    assert detail["progress"] == 100

    # 2. Slow job can be cancelled cleanly via POST /api/jobs/{id}/cancel
    def slow_fn(ctx: RunContext):
        ctx.progress(20, "Sleeping...")
        ctx.sleep(10.0)
        return {"ok": True}

    job2 = job_manager.submit("test_slow", None, slow_fn)
    time.sleep(0.15)
    cancel_resp = client.post(f"/api/jobs/{job2['id']}/cancel")
    assert cancel_resp.status_code == 200
    assert cancel_resp.json()["job"]["status"] in {"cancelling", "cancelled"}

    for _ in range(30):
        detail2 = client.get(f"/api/jobs/{job2['id']}").json()["job"]
        if detail2["status"] == "cancelled":
            break
        time.sleep(0.05)
    assert detail2["status"] == "cancelled"
    assert detail2["message"] == "Stopped by user"


def test_tts_and_assemble_endpoints_accept_slug_kwarg(monkeypatch):
    import time
    from pipeline.web import app as web_app

    called: dict[str, dict] = {}

    def fake_tts(slug: str, provider: str = "gemini", voice: str | None = None, ctx=None):
        called["tts"] = {"slug": slug, "provider": provider, "voice": voice}
        return {"slug": slug, "provider": provider, "total_duration_sec": 12.5}

    def fake_assemble(slug: str, preview_placeholders: bool = False, ctx=None):
        called["assemble"] = {"slug": slug, "preview_placeholders": preview_placeholders}
        return {"final_16x9": "dummy.mp4"}

    monkeypatch.setattr(web_app, "generate_voiceover", fake_tts)
    monkeypatch.setattr(web_app, "assemble_project", fake_assemble)

    tts_resp = client.post(
        "/api/projects/_pytest_web_proj/tts",
        json={"provider": "edge", "voice": None},
    )
    assert tts_resp.status_code == 200
    tts_job_id = tts_resp.json()["job"]["id"]

    asm_resp = client.post(
        "/api/projects/_pytest_web_proj/assemble",
        json={"preview_placeholders": True},
    )
    assert asm_resp.status_code == 200
    asm_job_id = asm_resp.json()["job"]["id"]

    for jid in (tts_job_id, asm_job_id):
        for _ in range(30):
            job = client.get(f"/api/jobs/{jid}").json()["job"]
            if job["status"] == "done":
                break
            time.sleep(0.05)
        assert job["status"] == "done"

    assert called["tts"] == {"slug": "_pytest_web_proj", "provider": "edge", "voice": None}
    assert called["assemble"] == {"slug": "_pytest_web_proj", "preview_placeholders": True}


def test_regenerate_endpoint_and_proactor_disconnect_filter(monkeypatch):
    import asyncio
    import time
    from types import SimpleNamespace
    from pipeline.web import app as web_app

    called: dict[str, str | None] = {}

    def fake_regen(slug: str, model: str | None = None, ctx=None):
        called["slug"] = slug
        called["model"] = model
        return (
            project_dir(slug),
            SimpleNamespace(project_slug=slug, working_title="Regenerated", estimated_word_count=1100, beats=[1, 2]),
            {"factcheck_reset": True, "voiceover_reset": True, "visual_prompts_reset": True, "render_reset": True},
        )

    monkeypatch.setattr(web_app, "regenerate_project_script", fake_regen)
    resp = client.post(
        "/api/projects/_pytest_web_proj/regenerate",
        json={"model": "gemini-4-hydrogen"},
    )
    assert resp.status_code == 200
    job_id = resp.json()["job"]["id"]
    for _ in range(30):
        job = client.get(f"/api/jobs/{job_id}").json()["job"]
        if job["status"] == "done":
            break
        time.sleep(0.05)
    assert job["status"] == "done"
    assert called == {"slug": "_pytest_web_proj", "model": "gemini-4-hydrogen"}
    assert job["result"]["voiceover_reset"] is True
    assert job["result"]["visual_prompts_reset"] is True

    # Windows Proactor WinError 10054 suppression check
    loop = asyncio.new_event_loop()
    try:
        forwarded: list[dict] = []
        loop.set_exception_handler(lambda l, ctx: forwarded.append(ctx))
        web_app._install_windows_proactor_exception_filter(loop, force=True)
        handler = loop.get_exception_handler()
        assert handler is not None

        err_10054 = ConnectionResetError(10054, "An existing connection was forcibly closed by the remote host")
        err_10054.winerror = 10054
        handler(
            loop,
            {
                "message": "Exception in callback _ProactorBasePipeTransport._call_connection_lost()",
                "exception": err_10054,
                "handle": "<Handle _ProactorBasePipeTransport._call_connection_lost()>",
            },
        )
        assert forwarded == []

        # Non-proactor or unrelated errors must still be forwarded
        other_err = RuntimeError("Unexpected failure")
        handler(loop, {"message": "Other error", "exception": other_err, "handle": "<Handle something_else()>"})
        assert len(forwarded) == 1
        assert forwarded[0]["exception"] is other_err
    finally:
        loop.close()


def test_regenerate_visuals_endpoint(monkeypatch):
    import json
    import time
    from pipeline.web import app as web_app

    pdir = project_dir("_pytest_web_proj")
    pdir.mkdir(parents=True, exist_ok=True)
    called: dict[str, object] = {}

    def fake_generate_flow_pack(
        slug: str,
        use_llm: bool = True,
        strict_llm: bool = False,
        model: str | None = None,
        ctx=None,
    ):
        called["slug"] = slug
        called["use_llm"] = use_llm
        called["strict_llm"] = strict_llm
        called["model"] = model
        vis_dir = project_dir(slug) / "05_visuals"
        vis_dir.mkdir(parents=True, exist_ok=True)
        (vis_dir / "flow_shots.json").write_text(
            json.dumps(
                {
                    "llm_fallback_batches": [],
                    "audio_synced": True,
                    "audit": {"total_shots": 12},
                    "shots": [],
                }
            ),
            encoding="utf-8",
        )
        sheet_path = vis_dir / "flow_shot_sheet.md"
        sheet_path.write_text("# Shot Sheet\n", encoding="utf-8")
        return sheet_path

    monkeypatch.setattr(web_app, "generate_flow_pack", fake_generate_flow_pack)
    resp = client.post(
        "/api/projects/_pytest_web_proj/visuals/regenerate",
        json={"ai": True, "strict_llm": True, "model": "gemini-4-hydrogen"},
    )
    assert resp.status_code == 200
    job_id = resp.json()["job"]["id"]
    for _ in range(30):
        job = client.get(f"/api/jobs/{job_id}").json()["job"]
        if job["status"] == "done":
            break
        time.sleep(0.05)
    assert job["status"] == "done"
    assert called == {
        "slug": "_pytest_web_proj",
        "use_llm": True,
        "strict_llm": True,
        "model": "gemini-4-hydrogen",
    }
    assert job["result"]["llm_fallback_batches"] == []
    assert job["result"]["shot_sheet_path"].endswith("flow_shot_sheet.md")
    assert job["result"]["audio_synced"] is True

    missing_resp = client.post(
        "/api/projects/_nonexistent_visuals_proj/visuals/regenerate",
        json={"ai": True, "strict_llm": False, "model": "auto"},
    )
    assert missing_resp.status_code == 404

    sel_called: dict[str, object] = {}

    def fake_regenerate_flow_shots(
        slug: str,
        shot_ids: list[str],
        use_llm: bool = True,
        strict_llm: bool = False,
        model: str | None = None,
        instruction: str | None = None,
        ctx=None,
    ):
        sel_called["slug"] = slug
        sel_called["shot_ids"] = shot_ids
        sel_called["use_llm"] = use_llm
        sel_called["strict_llm"] = strict_llm
        sel_called["model"] = model
        sel_called["instruction"] = instruction
        vis_dir = project_dir(slug) / "05_visuals"
        vis_dir.mkdir(parents=True, exist_ok=True)
        (vis_dir / "flow_shots.json").write_text(
            json.dumps(
                {
                    "llm_fallback_batches": [],
                    "audio_synced": True,
                    "audit": {"total_shots": 12},
                    "shots": [],
                }
            ),
            encoding="utf-8",
        )
        sheet_path = vis_dir / "flow_shot_sheet.md"
        sheet_path.write_text("# Selective Sheet\n", encoding="utf-8")
        return sheet_path

    monkeypatch.setattr(web_app, "regenerate_flow_shots", fake_regenerate_flow_shots)
    sel_resp = client.post(
        "/api/projects/_pytest_web_proj/visuals/regenerate",
        json={
            "ai": True,
            "model": "gemini-4-hydrogen",
            "shot_ids": ["S02", "S05"],
            "instruction": "show courtroom bench",
        },
    )
    assert sel_resp.status_code == 200
    sel_job_id = sel_resp.json()["job"]["id"]
    for _ in range(30):
        sel_job = client.get(f"/api/jobs/{sel_job_id}").json()["job"]
        if sel_job["status"] == "done":
            break
        time.sleep(0.05)
    assert sel_job["status"] == "done"
    assert sel_called == {
        "slug": "_pytest_web_proj",
        "shot_ids": ["S02", "S05"],
        "use_llm": True,
        "strict_llm": False,
        "model": "gemini-4-hydrogen",
        "instruction": "show courtroom bench",
    }
    assert sel_job["result"]["shot_ids"] == ["S02", "S05"]

    bad_shot_resp = client.post(
        "/api/projects/_pytest_web_proj/visuals/regenerate",
        json={"ai": True, "shot_ids": ["../bad"]},
    )
    assert bad_shot_resp.status_code == 400


def test_flow_project_url_dual_still_video_slots_and_bulk_attach(monkeypatch, tmp_path: Path):
    import json
    from fastapi.testclient import TestClient
    import pipeline.state as state_mod
    import pipeline.web.app as web_app

    def _tmp_project_dir(slug: str) -> Path:
        p = tmp_path / "projects" / slug
        p.mkdir(parents=True, exist_ok=True)
        return p

    monkeypatch.setattr(web_app, "PROJECTS_DIR", tmp_path / "projects")
    monkeypatch.setattr(web_app, "project_dir", _tmp_project_dir)
    monkeypatch.setattr(state_mod, "project_dir", _tmp_project_dir)

    slug = "flow-connect-test"
    pdir = _tmp_project_dir(slug)
    (pdir / "05_visuals").mkdir(parents=True, exist_ok=True)
    (pdir / "05_visuals" / "flow_shots.json").write_text(
        json.dumps(
            {
                "shots": [
                    {
                        "shot_id": "S01",
                        "beat_id": "B01",
                        "asset_type": "video",
                        "target_filename": "S01_video.mp4",
                        "hold_sec": 9,
                        "still_prompt": "Still S01",
                        "animate_prompt": "Animate S01",
                    },
                    {
                        "shot_id": "S02",
                        "beat_id": "B02",
                        "asset_type": "still",
                        "target_filename": "S02_still.png",
                        "hold_sec": 10,
                        "still_prompt": "Still S02",
                        "animate_prompt": "no",
                    },
                    {
                        "shot_id": "S03",
                        "beat_id": "B03",
                        "asset_type": "still",
                        "target_filename": "S03_still.png",
                        "hold_sec": 10,
                        "still_prompt": "Still S03",
                        "animate_prompt": "no",
                    },
                    {
                        "shot_id": "S04",
                        "beat_id": "B04",
                        "asset_type": "still",
                        "target_filename": "S04_still.png",
                        "hold_sec": 10,
                        "still_prompt": "Still S04",
                        "animate_prompt": "no",
                    },
                ]
            }
        ),
        encoding="utf-8",
    )

    client = TestClient(web_app.app)

    # 1. Save & persist Google Flow project URL
    flow_url = "https://flow.google.com/u/2/project/eb215823-df17-4ec7-97dd-03517f62a2c7"
    save_resp = client.put(f"/api/projects/{slug}/flow-project", json={"flow_project_url": flow_url})
    assert save_resp.status_code == 200
    assert save_resp.json()["flow_project_url"] == flow_url
    assert client.get(f"/api/projects/{slug}").json()["flow_project_url"] == flow_url

    # 2. Upload base STILL image onto ANIMATE (video) shot S01 -> dual still_file + video_file slots
    up_resp = client.post(
        f"/api/projects/{slug}/visuals/S01",
        data={"asset_type": "still", "save_to_library": "false"},
        files={"file": ("s01_base.png", b"\x89PNG\r\n\x1a\nBASE", "image/png")},
    )
    assert up_resp.status_code == 200
    assert up_resp.json()["filename"] == "S01_still.png"

    detail = client.get(f"/api/projects/{slug}").json()
    s01 = detail["visuals"][0]
    assert s01["still_file"] == "S01_still.png"
    assert s01["still_url"] == f"/api/projects/{slug}/media/05_visuals/S01_still.png"
    assert s01["video_file"] is None
    assert s01["video_url"] is None

    # 3. Bulk attach mixed named (S02) and unnamed PNGs (flow_a, flow_b -> S03, S04)
    bulk_resp = client.post(
        f"/api/projects/{slug}/visuals/bulk-attach",
        data={"asset_type": "still"},
        files=[
            ("files", ("my_shot_S02_v1.png", b"PNG2", "image/png")),
            ("files", ("flow_a.png", b"PNG3", "image/png")),
            ("files", ("flow_b.png", b"PNG4", "image/png")),
        ],
    )
    assert bulk_resp.status_code == 200
    bulk_data = bulk_resp.json()
    assert bulk_data["attached_count"] == 3
    assert [a["saved_filename"] for a in bulk_data["attached"]] == ["S02_still.png", "S03_still.png", "S04_still.png"]
    assert (pdir / "05_visuals" / "S02_still.png").read_bytes() == b"PNG2"
    assert (pdir / "05_visuals" / "S03_still.png").read_bytes() == b"PNG3"
    assert (pdir / "05_visuals" / "S04_still.png").read_bytes() == b"PNG4"


def test_visuals_theme_forwarding_and_bakeoff_exposure(monkeypatch):
    import json
    import time
    from pipeline.web import app as web_app

    slug = "_pytest_web_proj"
    pdir = project_dir(slug)
    pdir.mkdir(parents=True, exist_ok=True)
    called: dict[str, object] = {}

    def fake_generate_flow_pack(
        slug: str,
        use_llm: bool = True,
        strict_llm: bool = False,
        model: str | None = None,
        theme: str | None = None,
        ctx=None,
    ):
        called["slug"] = slug
        called["theme"] = theme
        vis_dir = project_dir(slug) / "05_visuals"
        vis_dir.mkdir(parents=True, exist_ok=True)
        (vis_dir / "flow_shots.json").write_text(
            json.dumps(
                {
                    "theme": theme or "paper-philosophy-editorial",
                    "style_bakeoff": [
                        {"theme": theme or "paper-philosophy-editorial", "label": "Custom", "still_prompt": "S01 bakeoff"}
                    ],
                    "llm_fallback_batches": [],
                    "audio_synced": True,
                    "audit": {"total_shots": 1},
                    "shots": [],
                }
            ),
            encoding="utf-8",
        )
        sheet_path = vis_dir / "flow_shot_sheet.md"
        sheet_path.write_text("# Themed Sheet\n", encoding="utf-8")
        return sheet_path

    monkeypatch.setattr(web_app, "generate_flow_pack", fake_generate_flow_pack)
    resp = client.post(
        f"/api/projects/{slug}/visuals/regenerate",
        json={"ai": True, "theme": "newsprint-editorial"},
    )
    assert resp.status_code == 200
    job_id = resp.json()["job"]["id"]
    for _ in range(30):
        job = client.get(f"/api/jobs/{job_id}").json()["job"]
        if job["status"] == "done":
            break
        time.sleep(0.05)
    assert job["status"] == "done"
    assert called == {"slug": slug, "theme": "newsprint-editorial"}
    assert job["result"]["theme"] == "newsprint-editorial"

    detail = client.get(f"/api/projects/{slug}").json()
    assert detail["flow_theme"] == "newsprint-editorial"
    assert "newsprint-editorial" in detail["available_themes"]
    assert len(detail["style_bakeoff"]) == 1


def test_short_branch_web_endpoints():
    import json
    import shutil
    import time

    from pipeline.expand import ExpandedScript, VisualBeat, write_script_outputs

    slug = "_pytest_short_web"
    pdir = project_dir(slug)
    if pdir.exists():
        shutil.rmtree(pdir, ignore_errors=True)

    try:
        beats = [
            VisualBeat(
                beat_id=f"B0{i}",
                chapter=f"Chapter {i}",
                narration=f"Thoughtful sentence {i} explaining why independent judgment matters in public life.",
                duration_est_sec=8,
                asset_type="still",
                subject="Faceless paper figure at center",
                action="Static scene",
                props=["crowd"],
                framing="overhead_medium",
                mood="calm",
                narrator_present=True,
                is_short_highlight=(i == 2),
            )
            for i in range(1, 7)
        ]
        script = ExpandedScript(
            project_slug=slug,
            source_video_ids=["tt_web_short"],
            working_title="Why Independent Judgment Matters",
            alt_titles=["Judgment in Groups"],
            new_hook_rationale="Distills group conformity pressure.",
            short_title="Judgment Under Pressure",
            estimated_word_count=sum(len(b.narration.split()) for b in beats),
            beats=beats,
        )
        write_script_outputs(pdir / "03_factcheck", script, prefix="verified_script")

        # 1. Project detail exposes short_branch even before generation
        detail0 = client.get(f"/api/projects/{slug}")
        assert detail0.status_code == 200
        assert detail0.json()["short_branch"]["ready"] is False

        # 2. Generate Short script (deterministic)
        r_sc = client.post(
            f"/api/projects/{slug}/short/script",
            json={"target_duration_sec": 55, "angle": "Group pressure", "ai": False},
        )
        assert r_sc.status_code == 200
        jid = r_sc.json()["job"]["id"]
        for _ in range(40):
            job = client.get(f"/api/jobs/{jid}").json()["job"]
            if job["status"] in ("done", "failed"):
                break
            time.sleep(0.05)
        assert job["status"] == "done"

        # 3. Fetch & PUT updated Short script
        sb_get = client.get(f"/api/projects/{slug}/short")
        assert sb_get.status_code == 200
        sc_payload = sb_get.json()["short_branch"]["script"]
        assert sc_payload and len(sc_payload["beats"]) >= 5
        sc_payload["beats"][0]["narration"] = "Edited punchy opening hook about group pressure."
        sb_put = client.put(f"/api/projects/{slug}/short/script", json=sc_payload)
        assert sb_put.status_code == 200
        assert sb_put.json()["ok"] is True
        assert "Edited punchy opening hook" in sb_put.json()["script"]["beats"][0]["narration"]

        # 4. Compile Short visuals & upload bespoke SH01 PNG
        r_vis = client.post(
            f"/api/projects/{slug}/short/visuals/generate",
            json={"theme": "newsprint-editorial", "ai": False},
        )
        assert r_vis.status_code == 200
        v_jid = r_vis.json()["job"]["id"]
        for _ in range(40):
            v_job = client.get(f"/api/jobs/{v_jid}").json()["job"]
            if v_job["status"] in ("done", "failed"):
                break
            time.sleep(0.05)
        assert v_job["status"] == "done"

        r_up = client.post(
            f"/api/projects/{slug}/short/visuals/SH01",
            data={"asset_type": "still"},
            files={"file": ("sh01_custom.png", b"\x89PNG\r\n\x1a\nSHORT", "image/png")},
        )
        assert r_up.status_code == 200
        assert r_up.json()["filename"] == "SH01_still.png"
        media_get = client.get(r_up.json()["media_url"])
        assert media_get.status_code == 200
        assert media_get.content.startswith(b"\x89PNG")
    finally:
        shutil.rmtree(pdir, ignore_errors=True)


def test_bank_active_project_api_and_filter(monkeypatch, tmp_path: Path):
    import json
    from pipeline import bank as bank_mod

    db_path = tmp_path / "web_bank.db"
    proj_root = tmp_path / "projects"
    pdir = proj_root / "stoic-active-proj"
    (pdir / "01_source").mkdir(parents=True, exist_ok=True)
    (pdir / "01_source" / "source.json").write_text(
        json.dumps([{"video_id": "_web_v_active", "title": "Active", "transcript": "Active text"}]),
        encoding="utf-8",
    )
    (pdir / "pipeline.json").write_text(
        json.dumps({"slug": "stoic-active-proj", "stages": {"expand": {"status": "done", "working_title": "Active Essay"}}}),
        encoding="utf-8",
    )

    conn = bank_mod.get_conn(db_path)
    for vid in ("_web_v_active", "_web_v_unused"):
        bank_mod.upsert_video(
            conn,
            {
                "video_id": vid,
                "handle": "@philosophyminis",
                "url": f"https://tiktok.com/{vid}",
                "title": f"Title {vid}",
                "caption": "",
                "upload_date": "20261201",
                "duration_sec": 45.0,
                "view_count": 5000,
                "like_count": 200,
                "audio_path": "",
                "transcript": f"Transcript {vid}",
                "transcriber": "manual",
                "embedding_json": None,
                "status": "transcribed",
                "created_at": "2026-12-01T00:00:00Z",
                "updated_at": "2026-12-01T00:00:00Z",
            },
        )
    conn.close()

    monkeypatch.setattr(bank_mod, "DB_PATH", db_path)
    monkeypatch.setattr(bank_mod, "PROJECTS_DIR", proj_root)

    res_all = client.get("/api/bank").json()
    by_id = {it["video_id"]: it for it in res_all["items"]}
    assert by_id["_web_v_active"]["has_active_project"] is True
    assert by_id["_web_v_active"]["active_projects"][0]["slug"] == "stoic-active-proj"
    assert by_id["_web_v_unused"]["has_active_project"] is False

    res_act = client.get("/api/bank", params={"has_project": "active"}).json()
    assert [it["video_id"] for it in res_act["items"]] == ["_web_v_active"]

    res_un = client.get("/api/bank", params={"has_project": "unused"}).json()
    assert [it["video_id"] for it in res_un["items"]] == ["_web_v_unused"]

    facets = client.get("/api/bank/facets").json()
    assert facets["counts"]["with_active_project"] == 1


def test_bgm_web_endpoints_upload_and_delete(monkeypatch, tmp_path: Path):
    import io
    import wave
    import pipeline.bgm as bgm_mod
    import pipeline.short_branch as sb_mod
    import pipeline.state as state_mod
    import pipeline.web.app as web_app

    def _tmp_project_dir(slug: str) -> Path:
        d = tmp_path / "projects" / slug
        d.mkdir(parents=True, exist_ok=True)
        return d

    monkeypatch.setattr(web_app, "PROJECTS_DIR", tmp_path / "projects")
    monkeypatch.setattr(web_app, "project_dir", _tmp_project_dir)
    monkeypatch.setattr(bgm_mod, "project_dir", _tmp_project_dir)
    monkeypatch.setattr(bgm_mod, "BRAND_DIR", tmp_path / "brand")
    monkeypatch.setattr(sb_mod, "project_dir", _tmp_project_dir)
    monkeypatch.setattr(state_mod, "project_dir", _tmp_project_dir)

    slug = "web-bgm-proj"
    pdir = _tmp_project_dir(slug)
    beats = [
        VisualBeat(
            beat_id="B01",
            chapter="Hook",
            narration="Why calm focus wins in noisy rooms.",
            duration_est_sec=10,
            asset_type="still",
            subject="Paper scale",
            action="Static",
            props=["scale"],
            framing="overhead_medium",
            mood="calm",
            narrator_present=False,
            is_short_highlight=True,
        )
    ]
    script = ExpandedScript(
        project_slug=slug,
        source_video_ids=["v1"],
        working_title="BGM Web Test",
        alt_titles=["Alt"],
        new_hook_rationale="Hook",
        short_title="BGM Web Short #Shorts",
        estimated_word_count=7,
        beats=beats,
    )
    write_script_outputs(pdir / "02_script", script, prefix="script")

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(24000)
        wf.writeframes(b"\x00\x00" * 12000)
    wav_bytes = buf.getvalue()

    bad_resp = client.post(
        f"/api/projects/{slug}/bgm/upload",
        data={"branch": "main"},
        files={"file": ("notes.txt", b"not audio", "text/plain")},
    )
    assert bad_resp.status_code == 400

    up_main = client.post(
        f"/api/projects/{slug}/bgm/upload",
        data={"branch": "main"},
        files={"file": ("ambient_piano.wav", wav_bytes, "audio/wav")},
    )
    assert up_main.status_code == 200
    assert up_main.json()["bgm"]["active_source"] == "project"
    assert up_main.json()["meta"]["original_filename"] == "ambient_piano.wav"

    detail = client.get(f"/api/projects/{slug}").json()
    assert detail["bgm"]["active_source"] == "project"
    assert detail["bgm"]["has_own_bgm"] is True
    # Short branch inherits Long BGM automatically when no dedicated Short BGM exists
    assert detail["short_branch"]["bgm"]["active_source"] == "project"
    assert detail["short_branch"]["bgm"]["has_own_bgm"] is False

    up_short = client.post(
        f"/api/projects/{slug}/bgm/upload",
        data={"branch": "short"},
        files={"file": ("short_pulse.wav", wav_bytes, "audio/wav")},
    )
    assert up_short.status_code == 200
    assert up_short.json()["bgm"]["active_source"] == "short"

    del_resp = client.delete(f"/api/projects/{slug}/bgm", params={"branch": "main"})
    assert del_resp.status_code == 200
    assert del_resp.json()["deleted"] is True

    detail2 = client.get(f"/api/projects/{slug}").json()
    assert detail2["bgm"]["active_source"] == "none"
    assert detail2["bgm"]["has_own_bgm"] is False
    assert detail2["short_branch"]["bgm"]["active_source"] == "short"


def test_gemini_web_settings_endpoints(monkeypatch, tmp_path):
    from pipeline import config as config_mod

    monkeypatch.setattr(config_mod, "STUDIO_SETTINGS_PATH", tmp_path / "studio_settings.json")
    monkeypatch.delenv("GEMINI_WEB_URL", raising=False)

    res0 = client.get("/api/settings")
    assert res0.status_code == 200
    assert res0.json()["gemini_web_url"] == "https://gemini.google.com/u/2/app"

    health = client.get("/api/health").json()
    assert health["gemini_web_url"] == "https://gemini.google.com/u/2/app"

    bad = client.put("/api/settings", json={"gemini_web_url": "ftp://invalid.example"})
    assert bad.status_code == 400

    custom_url = "https://gemini.google.com/u/1/app"
    saved = client.put("/api/settings", json={"gemini_web_url": custom_url})
    assert saved.status_code == 200
    assert saved.json()["gemini_web_url"] == custom_url
    assert client.get("/api/settings").json()["gemini_web_url"] == custom_url


def test_gemini_web_expand_and_factcheck_roundtrip(monkeypatch, tmp_path):
    import json
    from pipeline import config as config_mod
    from pipeline import expand as expand_mod
    from pipeline import factcheck as factcheck_mod
    from pipeline.web import app as web_app

    proj_root = tmp_path / "projects"
    monkeypatch.setattr(config_mod, "PROJECTS_DIR", proj_root)
    monkeypatch.setattr(config_mod, "STUDIO_SETTINGS_PATH", tmp_path / "studio_settings.json")
    monkeypatch.setattr(web_app, "PROJECTS_DIR", proj_root)
    monkeypatch.setattr(
        expand_mod,
        "get_video",
        lambda vid: {
            "video_id": vid,
            "handle": "@philosophyminis",
            "url": f"https://example.com/{vid}",
            "title": "Conformity Experiment",
            "caption": "Why we follow crowds",
            "transcript": "Why do intelligent people stay quiet when the entire room agrees on a mistake?",
        },
    )
    monkeypatch.setattr(expand_mod, "update_video_status", lambda *a, **k: None)
    monkeypatch.setattr(factcheck_mod, "update_video_status", lambda *a, **k: None)

    prompt_resp = client.post(
        "/api/projects/expand/web-prompt",
        json={"video_ids": ["vid_001"], "slug": "web-roundtrip"},
    )
    assert prompt_resp.status_code == 200
    pdata = prompt_resp.json()
    assert pdata["slug"] == "web-roundtrip"
    assert "Paper Philosophy" in pdata["prompt"]
    assert "1,250" in pdata["prompt"]
    assert "55–68 words" in pdata["prompt"]
    assert pdata["gemini_web_url"] == "https://gemini.google.com/u/2/app"

    proj_prompt_resp = client.post("/api/projects/web-roundtrip/expand/web-prompt")
    assert proj_prompt_resp.status_code == 200
    assert proj_prompt_resp.json()["slug"] == "web-roundtrip"
    assert "Conformity Experiment" in proj_prompt_resp.json()["prompt"]

    expand_payload = {
        "packaging": {
            "named_concept": "The Conformity Reflex",
            "counter_intuitive_twist": "Silence feels safe but spreads bad judgment.",
            "signature_habit": "Write your answer down before anyone speaks.",
            "thumbnail_concepts": ["Single red paper figure turned away from a grey line"],
        },
        "hook_candidates": [
            {
                "hook_id": "H1",
                "hook_type": "paradox",
                "text": "Why do bright people nod along with an obvious mistake just because the room agreed first?",
                "factual_claims": ["People often conform to clearly wrong group answers"],
            },
            {
                "hook_id": "H2",
                "hook_type": "modern_stakes",
                "text": "In 1951 a famous lab proved people lie when others watch them.",
                "factual_claims": [],
            },
        ],
        "hook_scores": [
            {"hook_id": "H1", "tension_score": 9.2, "clarity_score": 9.0, "novelty_score": 8.5, "groundedness_score": 9.0},
            {"hook_id": "H2", "tension_score": 8.0, "clarity_score": 8.0, "novelty_score": 7.0, "groundedness_score": 8.0},
        ],
        "script": {
            "project_slug": "web-roundtrip",
            "source_video_ids": ["vid_001"],
            "working_title": "The Conformity Reflex Explained",
            "alt_titles": ["Why Smart People Go Quiet"],
            "short_title": "The Conformity Reflex #Shorts",
            "essence_summary": "Social friction shapes private judgment.",
            "central_metaphor": "A handwritten index card kept face down on wood.",
            "beats": [
                {
                    "beat_id": "B01",
                    "chapter": "STORY",
                    "chapter_display_title": "STORY",
                    "voice_style": "hook",
                    "narration": "Placeholder hook text.",
                    "duration_est_sec": 18,
                    "asset_type": "video",
                    "subject": "Handwritten index card on oak desk",
                    "action": "Card turns slowly",
                    "props": ["index card"],
                    "framing": "overhead_medium",
                    "mood": "tense",
                    "narrator_present": False,
                    "is_short_highlight": True,
                },
                {
                    "beat_id": "B02",
                    "chapter": "02 · THE EXPERIMENT",
                    "chapter_display_title": "02 · THE EXPERIMENT",
                    "voice_style": "stats",
                    "narration": "In 1951 — Solomon Asch tested 75% of trials with card comparisons.",
                    "duration_est_sec": 20,
                    "asset_type": "still",
                    "subject": "Two comparison cards side by side",
                    "action": "Cards slide inward",
                    "props": ["line cards"],
                    "framing": "overhead_wide",
                    "mood": "analytical",
                    "narrator_present": False,
                    "is_short_highlight": False,
                },
            ],
        },
    }
    fenced_expand = "Here is the result:\n```json\n" + json.dumps(expand_payload) + "\n```"
    imp_resp = client.post(
        "/api/projects/expand/web-import",
        json={"raw_json": fenced_expand, "video_ids": ["vid_001"], "slug": "web-roundtrip"},
    )
    assert imp_resp.status_code == 200
    assert imp_resp.json()["slug"] == "web-roundtrip"
    assert imp_resp.json()["under_target_length"] is True
    assert "est_minutes" in imp_resp.json()
    assert (proj_root / "web-roundtrip" / "05_visuals" / "flow_shots.json").exists()

    script_file = proj_root / "web-roundtrip" / "02_script" / "script.json"
    saved_script = json.loads(script_file.read_text(encoding="utf-8"))
    assert "H1" in json.dumps((proj_root / "web-roundtrip" / "pipeline.json").read_text(encoding="utf-8"))
    assert saved_script["beats"][0]["narration"].startswith("Why do bright people nod along")
    # Invalid draft chapter label 'STORY' scrubbed autonomously
    assert saved_script["beats"][0]["chapter_display_title"].startswith("01")
    # Display text has em-dashes scrubbed; spoken text preserves em-dash & normalizes %
    assert "\u2014" not in saved_script["beats"][1]["display_text"]
    assert "\u2014" in saved_script["beats"][1]["spoken_text"]
    assert "75 percent" in saved_script["beats"][1]["spoken_text"].lower()

    pipe_state = json.loads((proj_root / "web-roundtrip" / "pipeline.json").read_text(encoding="utf-8"))
    assert pipe_state["stages"]["expand"]["generation_mode"] == "gemini_web"
    assert pipe_state["hook_selection"]["selected_hook"]["hook_id"] == "H1"

    # Now test Gemini Web Fact-Check prompt + import roundtrip
    fc_prompt_resp = client.post("/api/projects/web-roundtrip/factcheck/web-prompt")
    assert fc_prompt_resp.status_code == 200
    assert "Solomon Asch" in fc_prompt_resp.json()["prompt"]

    fc_payload = {
        "claims": [
            {
                "claim_id": "C01",
                "beat_id": "B02",
                "claim_text": "Solomon Asch tested line length judgment in 1951.",
                "verdict": "MISATTRIBUTED",
                "explanation": "Clarify original 1951 conformity group details.",
                "suggested_correction": "In 1951, psychologist Solomon Asch measured conformity using card comparisons.",
                "source_urls": ["https://en.wikipedia.org/wiki/Asch_conformity_experiments"],
            }
        ],
        "patches": [
            {
                "beat_id": "B02",
                "revised_narration": "In 1951, psychologist Solomon Asch asked small groups to match simple line cards.",
            }
        ],
    }
    fc_imp = client.post(
        "/api/projects/web-roundtrip/factcheck/web-import",
        json={"raw_json": "```json\n" + json.dumps(fc_payload) + "\n```"},
    )
    assert fc_imp.status_code == 200
    fc_res = fc_imp.json()
    assert fc_res["total_claims"] == 1
    assert fc_res["issues_found"] == 1
    assert fc_res["issues_fixed"] == 1

    fc_report = json.loads((proj_root / "web-roundtrip" / "03_factcheck" / "factcheck_report.json").read_text(encoding="utf-8"))
    assert fc_report["verification_method"] == "gemini_web"
    assert fc_report["claims"][0]["fixed"] is True

    verified_script = json.loads((proj_root / "web-roundtrip" / "03_factcheck" / "verified_script.json").read_text(encoding="utf-8"))
    assert "psychologist Solomon Asch asked small groups" in verified_script["beats"][1]["narration"]

    # Also test Gemini Web Visual Planner prompt + import roundtrip
    vis_prompt_resp = client.post(
        "/api/projects/web-roundtrip/visuals/web-prompt",
        json={"theme": "paper-philosophy-editorial"},
    )
    assert vis_prompt_resp.status_code == 200
    vdata = vis_prompt_resp.json()
    assert vdata["shot_count"] >= 2
    assert "8–10" in vdata["prompt"]

    flow_before = json.loads((proj_root / "web-roundtrip" / "05_visuals" / "flow_shots.json").read_text(encoding="utf-8"))
    first_sid = flow_before["shots"][0]["shot_id"]
    vis_imp = client.post(
        "/api/projects/web-roundtrip/visuals/web-import",
        json={
            "raw_json": "```json\n"
            + json.dumps(
                {
                    "shots": [
                        {
                            "shot_id": first_sid,
                            "visual_track": "flow_hero",
                            "asset_type": "video",
                            "animate": True,
                            "subject": "Handwritten index card on oak table",
                            "still_prompt": "Overhead medium shot of cream index card on warm oak table",
                            "animate_prompt": "Animate flat 2D card sliding slightly across warm cardstock",
                        }
                    ]
                }
            )
            + "\n```",
            "theme": "paper-philosophy-editorial",
        },
    )
    assert vis_imp.status_code == 200
    assert vis_imp.json()["ok"] is True
    flow_after = json.loads((proj_root / "web-roundtrip" / "05_visuals" / "flow_shots.json").read_text(encoding="utf-8"))
    assert flow_after["shots"][0]["visual_track"] == "flow_hero"
    assert flow_after["shots"][0]["model_used"] == "gemini-web"



