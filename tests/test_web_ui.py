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







def test_vox_studio_status_upload_config_and_gates(monkeypatch, tmp_path: Path):
    import json
    from pipeline import assemble as asm_mod
    from pipeline import choreography as ch_mod
    from pipeline.web import app as web_app

    proj_root = tmp_path / "projects"
    slug = "_pytest_vox_ui"
    pdir = proj_root / slug
    (pdir / "04_audio").mkdir(parents=True)
    (pdir / "05_visuals" / "props_cut").mkdir(parents=True)
    (pdir / "05_visuals" / "scenes").mkdir(parents=True)

    (pdir / "04_audio" / "narration.wav").write_bytes(b"RIFF")
    (pdir / "word_timestamps.json").write_text(
        json.dumps({"duration": 4.0, "words": [{"word": "Hello", "start": 0.0, "end": 0.5}]}),
        encoding="utf-8",
    )
    (pdir / "05_visuals" / "props_cut" / "prop_ready.png").write_bytes(b"PNG")
    (pdir / "05_visuals" / "choreography.json").write_text(
        json.dumps({
            "working_title": "Vox UI Test",
            "total_duration_sec": 4.0,
            "scenes": [
                {
                    "scene_id": "S01",
                    "template": "rapid_evidence_stack",
                    "start_sec": 0.0,
                    "end_sec": 4.0,
                    "color_world": "editorial_crimson",
                    "props": ["prop_ready.png", "prop_needed.png"],
                    "prop_labels": ["READY", "NEEDED"],
                }
            ],
            "prop_prompts": [
                {
                    "filename": "prop_needed.png",
                    "subject_prompt": (
                        "Antique brass pocket compass with weathered patina and aged glass face, "
                        "top-down studio angle, isolated centered on pure solid #FFFFFF white background, "
                        "flat even studio lighting, zero cast shadow, no text, no watermark."
                    ),
                }
            ],
        }),
        encoding="utf-8",
    )

    monkeypatch.setattr(web_app, "project_dir", lambda s: proj_root / s)
    monkeypatch.setattr(asm_mod, "project_dir", lambda s: proj_root / s)
    monkeypatch.setattr(ch_mod, "project_dir", lambda s: proj_root / s)

    shared_raw = tmp_path / "brand" / "assets" / "props_raw"
    shared_cut = tmp_path / "brand" / "assets" / "props_cut"
    shared_scenes = tmp_path / "brand" / "assets" / "scenes"
    shared_hero = tmp_path / "brand" / "assets" / "hero"
    for d in (shared_raw, shared_cut, shared_scenes, shared_hero):
        d.mkdir(parents=True, exist_ok=True)
    for mod in (web_app, ch_mod):
        monkeypatch.setattr(mod, "SHARED_PROPS_RAW_DIR", shared_raw, raising=False)
        monkeypatch.setattr(mod, "SHARED_PROPS_CUT_DIR", shared_cut, raising=False)
        monkeypatch.setattr(mod, "SHARED_SCENES_DIR", shared_scenes, raising=False)
        monkeypatch.setattr(mod, "SHARED_HERO_DIR", shared_hero, raising=False)

    # 1. GET /api/vox/<slug>/status (render PENDING when absent, STALE when older/missing assets)
    st = client.get(f"/api/vox/{slug}/status")
    assert st.status_code == 200
    body = st.json()
    assert body["steps"]["narration"]["status"] == "PASS"
    assert body["steps"]["word_align"]["status"] == "PASS"
    assert body["steps"]["choreograph"]["status"] == "PASS"
    assert body["steps"]["assets"]["status"] == "MISSING"
    assert body["steps"]["render"]["status"] == "PENDING"

    (pdir / "06_render").mkdir(parents=True, exist_ok=True)
    old_mp4 = pdir / "06_render" / "final_16x9.mp4"
    old_mp4.write_bytes(b"MP4")
    import os
    os.utime(old_mp4, (1000, 1000))
    st_stale = client.get(f"/api/vox/{slug}/status").json()
    assert st_stale["steps"]["render"]["status"] == "STALE"
    assert st_stale["steps"]["render"]["ok"] is False
    assert any(a["filename"] == "prop_ready.png" for a in body["steps"]["assets"]["available"])
    assert any(m["filename"] == "prop_needed.png" and m["bucket"] == "props_raw" for m in body["steps"]["assets"]["missing"])
    assert body["ready_to_render"] is False
    assert body["config"]["audio"]["bgm_base_db"] == -15.0

    # 2. Server-side pre-flight gate blocks assemble when missing assets exist
    blocked = client.post(f"/api/vox/{slug}/run/assemble", json={"quality": "draft", "allow_missing": False})
    assert blocked.status_code == 400
    assert "Pre-flight gate failed" in blocked.json()["detail"]

    # 3. POST /api/vox/<slug>/upload-asset auto-renames into props_raw & blocks path traversal
    bad_up = client.post(
        f"/api/vox/{slug}/upload-asset",
        data={"bucket": "props_raw", "target_filename": "../evil.png"},
        files={"file": ("flow.png", b"FAKEPNG", "image/png")},
    )
    assert bad_up.status_code == 400

    ok_up = client.post(
        f"/api/vox/{slug}/upload-asset",
        data={"bucket": "props_raw", "target_filename": "prop_needed.png"},
        files={"file": ("flow_download_123.png", b"FAKEPNG", "image/png")},
    )
    assert ok_up.status_code == 200
    assert (shared_raw / "prop_needed.png").read_bytes() == b"FAKEPNG"
    assert "prop_needed.png" in ok_up.json()["status"]["steps"]["assets"]["uncut_raw_files"]
    uncut_items = ok_up.json()["status"]["steps"]["assets"]["uncut_raw_items"]
    assert any(it["filename"] == "prop_needed.png" and "/api/vox/shared-asset/props_raw/prop_needed.png" in it["url"] for it in uncut_items)

    raw_fetch = client.get("/api/vox/shared-asset/props_raw/prop_needed.png")
    assert raw_fetch.status_code == 200
    assert raw_fetch.content == b"FAKEPNG"

    # 3b. POST /api/vox/<slug>/props/recut
    bad_recut = client.post(f"/api/vox/{slug}/props/recut", json={"filename": "../evil.png"})
    assert bad_recut.status_code == 400
    miss_recut = client.post(f"/api/vox/{slug}/props/recut", json={"filename": "prop_missing.png"})
    assert miss_recut.status_code == 404

    from PIL import Image
    import io
    buf = io.BytesIO()
    Image.new("RGB", (40, 40), (200, 180, 140)).save(buf, format="PNG")
    (shared_raw / "prop_needed.png").write_bytes(buf.getvalue())
    ok_recut = client.post(
        f"/api/vox/{slug}/props/recut",
        json={"filename": "prop_needed.png", "mode": "border_only"},
    )
    assert ok_recut.status_code == 200
    assert ok_recut.json()["method"] == "border_only"
    assert (shared_cut / "prop_needed.png").exists()

    ok_scene = client.post(
        f"/api/vox/{slug}/upload-asset",
        data={"bucket": "scenes", "target_filename": "bg_test.jpg"},
        files={"file": ("scene.jpg", b"FAKEJPG", "image/jpeg")},
    )
    assert ok_scene.status_code == 200
    assert (shared_scenes / "bg_test.jpg").read_bytes() == b"FAKEJPG"

    # 4. POST & DELETE /api/vox/<slug>/config
    bad_cfg = client.post(f"/api/vox/{slug}/config", json={"audio": {"bgm_base_db": "not-a-float"}})
    assert bad_cfg.status_code == 400

    ok_cfg = client.post(f"/api/vox/{slug}/config", json={"audio": {"bgm_base_db": -19.5}})
    assert ok_cfg.status_code == 200
    assert ok_cfg.json()["has_override"] is True
    assert ok_cfg.json()["config"]["audio"]["bgm_base_db"] == -19.5
    assert (pdir / "vox_override.yaml").exists()

    rst_cfg = client.delete(f"/api/vox/{slug}/config")
    assert rst_cfg.status_code == 200
    assert rst_cfg.json()["has_override"] is False
    assert rst_cfg.json()["config"]["audio"]["bgm_base_db"] == -15.0
    assert not (pdir / "vox_override.yaml").exists()
