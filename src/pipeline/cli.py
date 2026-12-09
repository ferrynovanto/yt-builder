"""CLI entrypoint for the Philosophy YouTube + Shorts pipeline."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.table import Table

from .assemble import assemble_project
from .bank import (
    add_manual_transcript,
    enrich_bank,
    find_related_videos,
    get_combo_clusters,
    list_bank,
    search_bank,
    sync_account,
)
from .config import ROOT_DIR, TMP_DIR, default_tiktok_handle, get_api_key, use_vertex_ai
from .expand import (
    build_gemini_web_expand_prompt,
    expand_from_bank,
    import_gemini_web_expand_json,
    regenerate_project_script,
)
from .factcheck import (
    build_gemini_web_factcheck_prompt,
    import_gemini_web_factcheck_json,
    run_factcheck,
)
from .gemini_client import ping_api
from .media import check_binary, detect_h264_encoder
from .overlays import ensure_paper_grain_overlay
from .publish import publish_project
from .short_branch import (
    assemble_short_branch,
    assemble_short_suite,
    generate_short_flow_pack,
    generate_short_script,
    generate_short_suite_flow_pack,
    generate_short_suite_scripts,
    generate_short_suite_voiceover,
    generate_short_voiceover,
)
from .state import load_project_state
from .tts import generate_voiceover

console = Console()


def check_disk_space_preflight(
    min_d_gb: float = 15.0,
    min_c_gb: float = 5.0,
    tmp_dir: Path | None = None,
) -> dict[str, Any]:
    """Verify free disk space on D: (>=15 GB) and C: (>=5 GB) and ensure TMP_DIR is writable."""
    target_tmp = tmp_dir or TMP_DIR
    errors: list[str] = []

    d_anchor = target_tmp.drive + "\\" if getattr(target_tmp, "drive", "") else str(target_tmp)
    try:
        d_usage = shutil.disk_usage(d_anchor)
        d_free_gb = round(d_usage.free / (1024 ** 3), 2)
    except OSError as exc:
        d_free_gb = 0.0
        errors.append(f"Could not inspect drive {d_anchor}: {exc}")

    c_anchor = "C:\\" if Path("C:\\").exists() else str(Path.home())
    try:
        c_usage = shutil.disk_usage(c_anchor)
        c_free_gb = round(c_usage.free / (1024 ** 3), 2)
    except OSError as exc:
        c_free_gb = 0.0
        errors.append(f"Could not inspect drive {c_anchor}: {exc}")

    if d_free_gb < min_d_gb:
        errors.append(f"Insufficient free space on {d_anchor}: {d_free_gb:.2f} GB free (< {min_d_gb:.1f} GB required)")
    if c_free_gb < min_c_gb:
        errors.append(f"Insufficient free space on {c_anchor}: {c_free_gb:.2f} GB free (< {min_c_gb:.1f} GB required)")

    tmp_writable = False
    try:
        target_tmp.mkdir(parents=True, exist_ok=True)
        probe = target_tmp / ".write_probe"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink(missing_ok=True)
        tmp_writable = True
    except OSError as exc:
        errors.append(f"TMP_DIR not writable ({target_tmp}): {exc}")

    return {
        "ok": len(errors) == 0,
        "d_drive": d_anchor,
        "d_free_gb": d_free_gb,
        "c_drive": c_anchor,
        "c_free_gb": c_free_gb,
        "tmp_dir": str(target_tmp),
        "tmp_writable": tmp_writable,
        "errors": errors,
    }


def detect_hyperframes_availability() -> str:
    """Return HyperFrames CLI resolution status ('hyperframes', 'npx --no-install hyperframes', 'npx hyperframes', or 'unavailable')."""
    if shutil.which("hyperframes") or shutil.which("hyperframes.cmd"):
        return "hyperframes"
    local_bin = ROOT_DIR / "node_modules" / ".bin"
    if (local_bin / "hyperframes.cmd").exists() or (local_bin / "hyperframes").exists():
        return "npx --no-install hyperframes"
    if shutil.which("npx") or shutil.which("npx.cmd"):
        return "npx hyperframes"
    return "unavailable"


def _cmd_check(_: argparse.Namespace) -> int:
    console.print("[bold]Environment & API Check[/bold]")
    disk = check_disk_space_preflight()
    console.print(f"- Disk ({disk['d_drive']}): {disk['d_free_gb']:.2f} GB free (min 15.0 GB)")
    console.print(f"- Disk ({disk['c_drive']}): {disk['c_free_gb']:.2f} GB free (min 5.0 GB)")
    console.print(f"- TMP_DIR ({disk['tmp_dir']}): {'WRITABLE' if disk['tmp_writable'] else 'ERROR'}")
    for tool in ("ffmpeg", "ffprobe"):
        path = check_binary(tool)
        console.print(f"- {tool}: {'OK (' + path + ')' if path else 'MISSING'}")
    console.print(f"- h264 encoder: {detect_h264_encoder()}")
    console.print(f"- hyperframes: {detect_hyperframes_availability()}")
    grain = ensure_paper_grain_overlay()
    console.print(f"- paper_grain.png: OK ({grain})")
    console.print(f"- GEMINI_USE_VERTEXAI: {use_vertex_ai()}")

    for stage in ("default", "factcheck", "tts"):
        key = get_api_key(stage)
        masked = f"{key[:6]}...{key[-4:]}" if len(key) > 10 else ("SET" if key else "MISSING")
        console.print(f"- API key ({stage}): {masked}")

    if not disk["ok"]:
        for err in disk["errors"]:
            console.print(f"[red]- Disk preflight failed: {err}[/red]")
        return 1

    try:
        reply = ping_api()
        console.print(f"[green]- Gemini API ping (gemini-3.5-flash-lite): {reply}[/green]")
        return 0
    except Exception as exc:
        console.print(f"[red]- Gemini API ping failed: {exc}[/red]")
        return 1


def _cmd_bank(args: argparse.Namespace) -> int:
    if args.bank_cmd == "sync":
        cookies = Path(args.cookies) if args.cookies else None
        res = sync_account(
            handle=args.handle,
            limit=args.limit,
            cookies_path=cookies,
            transcriber=args.transcriber,
            channel_id=args.channel_id,
            max_api_transcribe=args.max_api_transcribe,
        )
        console.print(res)
        return 0
    if args.bank_cmd == "enrich":
        res = enrich_bank(limit=args.limit, force=args.force)
        console.print(res)
        return 0
    if args.bank_cmd == "clusters":
        clusters = get_combo_clusters(min_size=args.min_size, limit=args.limit)
        for c in clusters:
            console.print(
                f"[cyan]{c['cluster']}[/cyan] ({c['count']} vids, {c['total_views']} views, "
                f"anim={c['avg_animation_score']}/10, {c['dominant_emotion']})"
            )
        return 0
    if args.bank_cmd == "related":
        items = find_related_videos(args.video_id, top_k=args.limit)
        for r in items:
            console.print(
                f"[cyan]{r['video_id']}[/cyan] score={r['similarity_score']} — {r.get('title')} "
                f"({'; '.join(r.get('match_reasons', []))})"
            )
        return 0
    if args.bank_cmd == "list":
        rows = list_bank(status=args.status, limit=args.limit)
        table = Table(title="TikTok Transcript Bank")
        table.add_column("ID", style="cyan")
        table.add_column("Handle")
        table.add_column("Status")
        table.add_column("Project")
        table.add_column("Transcriber")
        table.add_column("Title")
        for r in rows:
            proj_label = ", ".join(p["slug"] for p in r.get("active_projects", [])) or "-"
            table.add_row(
                r["video_id"],
                r["handle"],
                r["status"],
                proj_label,
                r.get("transcriber") or "-",
                (r.get("title") or "")[:55],
            )
        console.print(table)
        return 0
    if args.bank_cmd == "search":
        rows = search_bank(args.query, top_k=args.limit)
        for r in rows:
            console.print(f"[cyan]{r['video_id']}[/cyan] (score={r.get('score')}): {r.get('title')}")
        return 0
    if args.bank_cmd == "add":
        text = Path(args.file).read_text(encoding="utf-8")
        row = add_manual_transcript(
            video_id=args.video_id,
            title=args.title,
            transcript=text,
            handle=args.handle,
        )
        console.print(f"Added manual transcript: {row['video_id']}")
        return 0
    return 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ytpipe", description="Philosophy YouTube + Shorts pipeline")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("check", help="Check local tools, overlays, and Gemini API auth")

    # bank
    bank_p = sub.add_parser("bank", help="Manage @philosophyminis TikTok transcript bank")
    bank_sub = bank_p.add_subparsers(dest="bank_cmd", required=True)

    b_sync = bank_sub.add_parser("sync", help="Mirror new videos from TikTok account")
    b_sync.add_argument("--handle", default=default_tiktok_handle())
    b_sync.add_argument("--channel-id", default=None)
    b_sync.add_argument("--limit", type=int, default=50, help="0 = scan all videos")
    b_sync.add_argument("--max-api-transcribe", type=int, default=20)
    b_sync.add_argument("--cookies", default=None)
    b_sync.add_argument(
        "--transcriber",
        choices=["auto", "description", "captions", "gemini", "whisper"],
        default="auto",
    )

    b_enrich = bank_sub.add_parser("enrich", help="Classify category, emotion, animation rank & combo clusters")
    b_enrich.add_argument("--limit", type=int, default=60)
    b_enrich.add_argument("--force", action="store_true")

    b_clusters = bank_sub.add_parser("clusters", help="Show suggested multi-video combo clusters")
    b_clusters.add_argument("--min-size", type=int, default=2)
    b_clusters.add_argument("--limit", type=int, default=25)

    b_rel = bank_sub.add_parser("related", help="Find related/combinable transcripts")
    b_rel.add_argument("video_id")
    b_rel.add_argument("--limit", type=int, default=6)

    b_list = bank_sub.add_parser("list", help="List entries in transcript bank")
    b_list.add_argument("--status", default=None)
    b_list.add_argument("--limit", type=int, default=25)

    b_search = bank_sub.add_parser("search", help="Semantic search across transcript bank")
    b_search.add_argument("query")
    b_search.add_argument("--limit", type=int, default=5)

    b_add = bank_sub.add_parser("add", help="Manually add a local transcript text file")
    b_add.add_argument("--video-id", required=True)
    b_add.add_argument("--title", required=True)
    b_add.add_argument("--file", required=True)
    b_add.add_argument("--handle", default=default_tiktok_handle())

    # expand
    exp_p = sub.add_parser("expand", help="Paraphrase + add new hook + expand to 8-min storyboard (+ combined fact-check)")
    exp_p.add_argument("video_ids", nargs="+", help="One or more TikTok video_ids from the bank")
    exp_p.add_argument("--slug", default=None)
    exp_p.add_argument("--skip-factcheck", action="store_true", help="Skip combined web fact-check during expansion")
    exp_p.add_argument("--export-prompt", action="store_true", help="Export Gemini Web prompt (.md) instead of calling API")
    exp_p.add_argument("--import-json", default=None, help="Import Gemini Web JSON file (.json) into script.json")

    # regenerate
    reg_p = sub.add_parser("regenerate", help="Regenerate script and reset voiceover & visual prompts (+ combined fact-check)")
    reg_p.add_argument("slug")
    reg_p.add_argument("--model", default="auto")
    reg_p.add_argument("--skip-factcheck", action="store_true", help="Skip combined web fact-check after regeneration")

    # factcheck
    fc_p = sub.add_parser("factcheck", help="Extract & web-ground fact-check claims")
    fc_p.add_argument("slug")
    fc_p.add_argument("--export-prompt", action="store_true", help="Export Gemini Web fact-check prompt (.md)")
    fc_p.add_argument("--import-json", default=None, help="Import Gemini Web fact-check JSON file (.json)")

    # tts
    tts_p = sub.add_parser("tts", help="Generate free TTS voiceover + beat timings + SRT")
    tts_p.add_argument("slug")
    tts_p.add_argument("--provider", choices=["gemini", "edge"], default="gemini")
    tts_p.add_argument("--voice", default=None)
    tts_p.add_argument("--granularity", choices=["chapter", "scene"], default=None)

    # flow-pack / validate-visuals / register-asset
    fp_p = sub.add_parser("flow-pack", help="Compile Google Flow paper cut-out shot sheet & CSV")
    fp_p.add_argument("slug")
    fp_p.add_argument("--no-ai", action="store_true", help="Disable LLM visual planner and use deterministic scene matcher")
    fp_p.add_argument("--strict-llm", action="store_true", help="Abort instead of falling back if an LLM batch fails")
    fp_p.add_argument("--model", default="auto", help="Model override for LLM visual planner (default: auto)")
    fp_p.add_argument("--shots", default="", help="Optional comma-separated shot IDs (e.g. S43 or S12,S43) to regenerate selectively")
    fp_p.add_argument(
        "--theme",
        default=None,
        help="Optional visual collage theme preset (paper-philosophy-editorial, newsprint-editorial, swiss-modern, wpa-propaganda)",
    )

    vv_p = sub.add_parser("validate-visuals", help="Validate dropped Google Flow assets in 05_visuals/")
    vv_p.add_argument("slug")

    ra_p = sub.add_parser("register-asset", help="Save a Flow asset into reusable brand library")
    ra_p.add_argument("file_path")
    ra_p.add_argument("--tags", required=True, help="Comma-separated tags")
    ra_p.add_argument("--description", required=True)

    # word-align
    wa_p = sub.add_parser("word-align", help="Generate word_timestamps.json from 04_audio/narration.wav")
    wa_p.add_argument("slug")

    # choreograph
    ch_p = sub.add_parser("choreograph", help="Generate 05_visuals/choreography.json + prop_sheet.md via Vox Motion Director")
    ch_p.add_argument("slug")

    # prep-cutouts
    pc_p = sub.add_parser("prep-cutouts", help="Convert 05_visuals/props_raw -> transparent torn-paper PNGs in props_cut")
    pc_p.add_argument("slug")
    pc_p.add_argument("--border-px", type=int, default=14)
    pc_p.add_argument("--no-torn-edge", action="store_true")
    pc_p.add_argument("--force", action="store_true")

    # check-assets
    ca_p = sub.add_parser("check-assets", help="Scan disk against choreography.json and refresh asset_checklist.md")
    ca_p.add_argument("slug")

    # assemble
    asm_p = sub.add_parser("assemble", help="Render 16:9 YouTube MP4 and 9:16 Short MP4")
    asm_p.add_argument("slug")
    asm_p.add_argument("--preview-placeholders", action="store_true")
    asm_p.add_argument("--engine", choices=["ffmpeg", "hyperframes", "vox"], default="ffmpeg")
    asm_p.add_argument("--max-duration", type=float, default=None, help="Optional pilot render duration in seconds (HyperFrames)")
    asm_p.add_argument("--no-captions", action="store_true", help="Disable TikTok-style captions on HyperFrames renders")
    asm_p.add_argument("--fps", type=int, default=None, help="Optional output FPS override (e.g. 18 or 24)")
    asm_p.add_argument("--workers", type=int, default=None, help="Parallel FFmpeg workers for non-data-card shots (default: 3)")
    asm_p.add_argument("--quality", choices=["draft", "standard", "high"], default="standard", help="Render quality preset (draft is fastest)")
    asm_p.add_argument("--allow-missing", action="store_true", help="Allow assemble --engine vox even if assets are missing")

    # publish
    pub_p = sub.add_parser("publish", help="Generate metadata + 3 thumbnail variants (defaults to --dry-run)")
    pub_p.add_argument("slug")
    pub_p.add_argument("--dry-run", action="store_true", default=True, help="Generate metadata only (default)")
    pub_p.add_argument("--upload", action="store_true", help="Upload to YouTube instead of dry-run")
    pub_p.add_argument("--privacy", choices=["private", "unlisted", "public"], default="private")
    pub_p.add_argument("--thumbnail-mode", choices=["text_free", "baked_text"], default="text_free")

    # short branch
    sh_p = sub.add_parser("short", help="3-Short suite (paradox, experiment, habit) or legacy --legacy-single mode")
    sh_sub = sh_p.add_subparsers(dest="short_cmd", required=True)

    sh_sc = sh_sub.add_parser("script", help="Generate 3 standalone 30-40s Shorts (or legacy ~55s single Short)")
    sh_sc.add_argument("slug")
    sh_sc.add_argument("--duration", type=int, default=55)
    sh_sc.add_argument("--angle", default="")
    sh_sc.add_argument("--no-ai", action="store_true")
    sh_sc.add_argument("--legacy-single", action="store_true", help="Run legacy single ~55-60s Short mode")

    sh_tts = sh_sub.add_parser("tts", help="Synthesize Short voiceover WAV(s) + timings + SRT")
    sh_tts.add_argument("slug")
    sh_tts.add_argument("--provider", choices=["gemini", "edge"], default="gemini")
    sh_tts.add_argument("--voice", default=None)
    sh_tts.add_argument("--legacy-single", action="store_true", help="Run legacy single ~55-60s Short mode")

    sh_fp = sh_sub.add_parser("flow-pack", help="Compile v4 Vox visuals for Short branch (`SH01`, ...)")
    sh_fp.add_argument("slug")
    sh_fp.add_argument("--no-ai", action="store_true")
    sh_fp.add_argument("--model", default=None)
    sh_fp.add_argument("--theme", default=None)
    sh_fp.add_argument("--legacy-single", action="store_true", help="Run legacy single ~55-60s Short mode")

    sh_asm = sh_sub.add_parser("assemble", help="Render 9:16 Short MP4(s) and mirror paradox to 06_render/")
    sh_asm.add_argument("slug")
    sh_asm.add_argument("--preview-placeholders", action="store_true")
    sh_asm.add_argument("--engine", choices=["ffmpeg", "hyperframes"], default="ffmpeg")
    sh_asm.add_argument("--no-captions", action="store_true")
    sh_asm.add_argument("--fps", type=int, default=None)
    sh_asm.add_argument("--quality", choices=["draft", "standard", "high"], default="standard")
    sh_asm.add_argument("--no-mirror", action="store_true")
    sh_asm.add_argument("--legacy-single", action="store_true", help="Run legacy single ~55-60s Short mode")

    sh_run = sh_sub.add_parser("run", help="Run full Short suite (or legacy single Short): script -> tts -> flow-pack -> assemble")
    sh_run.add_argument("slug")
    sh_run.add_argument("--duration", type=int, default=55)
    sh_run.add_argument("--angle", default="")
    sh_run.add_argument("--no-ai", action="store_true")
    sh_run.add_argument("--provider", choices=["gemini", "edge"], default="gemini")
    sh_run.add_argument("--voice", default=None)
    sh_run.add_argument("--theme", default=None)
    sh_run.add_argument("--engine", choices=["ffmpeg", "hyperframes"], default="ffmpeg")
    sh_run.add_argument("--preview-placeholders", action="store_true")
    sh_run.add_argument("--no-captions", action="store_true")
    sh_run.add_argument("--fps", type=int, default=None)
    sh_run.add_argument("--quality", choices=["draft", "standard", "high"], default="standard")
    sh_run.add_argument("--legacy-single", action="store_true", help="Run legacy single ~55-60s Short mode")

    # status
    st_p = sub.add_parser("status", help="Show project stage status")
    st_p.add_argument("slug")

    # ui
    ui_p = sub.add_parser("ui", help="Launch Paper Philosophy Studio local web interface")
    ui_p.add_argument("--host", default="127.0.0.1")
    ui_p.add_argument("--port", type=int, default=8765)
    ui_p.add_argument("--no-browser", action="store_true")
    ui_p.add_argument("--reload", action="store_true")

    args = parser.parse_args(argv)

    if args.cmd == "check":
        return _cmd_check(args)
    if args.cmd == "bank":
        return _cmd_bank(args)
    if args.cmd == "expand":
        if args.export_prompt:
            info = build_gemini_web_expand_prompt(args.video_ids, slug=args.slug)
            console.print(f"[green]Exported Gemini Web prompt -> {info['prompt_path']}[/green]")
            console.print(f"[cyan]Open Gemini Web: {info['gemini_web_url']}[/cyan]")
            return 0
        if args.import_json:
            raw_json = Path(args.import_json).read_text(encoding="utf-8")
            pdir, script = import_gemini_web_expand_json(raw_json, video_ids=args.video_ids, slug=args.slug)
            console.print(
                f"[green]Imported Gemini Web script -> {pdir / '02_script' / 'script.md'} "
                f"({script.estimated_word_count} words, {len(script.beats)} beats)[/green]"
            )
            return 0
        kwargs: dict[str, Any] = {"slug": args.slug}
        if args.skip_factcheck:
            kwargs["auto_factcheck"] = False
        pdir, script = expand_from_bank(args.video_ids, **kwargs)
        verified_md = pdir / "03_factcheck" / "verified_script.md"
        out_md = verified_md if (not args.skip_factcheck and verified_md.exists()) else (pdir / "02_script" / "script.md")
        console.print(f"[green]Expanded -> {out_md} ({script.estimated_word_count} words, {len(script.beats)} beats)[/green]")
        return 0
    if args.cmd == "regenerate":
        kwargs = {"model": args.model}
        if args.skip_factcheck:
            kwargs["auto_factcheck"] = False
        pdir, script, reset_info = regenerate_project_script(args.slug, **kwargs)
        verified_md = pdir / "03_factcheck" / "verified_script.md"
        out_md = verified_md if (not args.skip_factcheck and verified_md.exists()) else (pdir / "02_script" / "script.md")
        console.print(
            f"[green]Regenerated -> {out_md} "
            f"({script.estimated_word_count} words, {len(script.beats)} beats)[/green]"
        )
        console.print(
            f"[yellow]Reset downstream stages: factcheck={reset_info['factcheck_reset']}, "
            f"voiceover={reset_info['voiceover_reset']}, visual_prompts={reset_info['visual_prompts_reset']}, "
            f"render={reset_info['render_reset']}[/yellow]"
        )
        return 0
    if args.cmd == "factcheck":
        if args.export_prompt:
            info = build_gemini_web_factcheck_prompt(args.slug)
            console.print(f"[green]Exported Gemini Web fact-check prompt -> {info['prompt_path']}[/green]")
            console.print(f"[cyan]Open Gemini Web: {info['gemini_web_url']}[/cyan]")
            return 0
        if args.import_json:
            raw_json = Path(args.import_json).read_text(encoding="utf-8")
            fc_dir, results, _ = import_gemini_web_factcheck_json(args.slug, raw_json)
            issues = sum(1 for r in results if r.verdict != "VERIFIED")
            fixed = sum(1 for r in results if r.verdict != "VERIFIED" and r.fixed)
            console.print(
                f"[green]Imported Gemini Web fact-check -> {fc_dir / 'factcheck_report.md'} "
                f"({len(results)} claims, {fixed}/{issues} issues fixed)[/green]"
            )
            return 0
        fc_dir, results, _ = run_factcheck(args.slug)
        issues = sum(1 for r in results if r.verdict != "VERIFIED")
        console.print(f"[green]Fact-check complete -> {fc_dir / 'factcheck_report.md'} ({len(results)} claims, {issues} issues fixed)[/green]")
        return 0
    if args.cmd == "tts":
        res = generate_voiceover(
            args.slug,
            provider=args.provider,
            voice=args.voice,
            tts_granularity=args.granularity,
        )
        console.print(f"[green]TTS complete ({res['provider']}) -> {res['total_duration_sec']}s[/green]")
        return 0
    if args.cmd == "flow-pack":
        from .choreography import generate_choreography

        res = generate_choreography(args.slug)
        console.print(res)
        return 0
    if args.cmd == "validate-visuals":
        console.print("[yellow]Legacy flow_pack validation removed; use choreograph + prep-cutouts.[/yellow]")
        return 0
    if args.cmd == "register-asset":
        console.print("[yellow]Legacy flow_pack asset registration removed; place cutouts in 05_visuals/props_cut/.[/yellow]")
        return 0
    if args.cmd == "word-align":
        from .config import project_dir
        from .word_align import align_audio

        pdir = project_dir(args.slug)
        res = align_audio(pdir / "04_audio" / "narration.wav", pdir / "word_timestamps.json")
        console.print({"duration": res["duration"], "words": len(res["words"])})
        return 0
    if args.cmd == "choreograph":
        from .choreography import generate_choreography

        res = generate_choreography(args.slug)
        console.print(res)
        return 0
    if args.cmd == "prep-cutouts":
        from .config import project_dir
        from .prep_cutouts import process_directory

        pdir = project_dir(args.slug)
        outs = process_directory(
            pdir / "05_visuals" / "props_raw",
            pdir / "05_visuals" / "props_cut",
            torn_edge=not bool(args.no_torn_edge),
            border_px=args.border_px,
            force=bool(args.force),
        )
        console.print({"processed": len(outs)})
        return 0
    if args.cmd == "check-assets":
        from .assemble import run_vox_preflight

        pre = run_vox_preflight(args.slug, allow_missing=False)
        for name, ok, detail in pre["checks"]:
            console.print(f"[{'green' if ok else 'red'}][{'PASS' if ok else 'FAIL'}][/] {name}: {detail}")
        return 0 if pre["ok"] else 1
    if args.cmd == "assemble":
        kwargs: dict[str, Any] = {"preview_placeholders": args.preview_placeholders}
        if getattr(args, "allow_missing", False):
            kwargs["allow_missing"] = True
        if getattr(args, "engine", "ffmpeg") != "ffmpeg":
            kwargs["engine"] = args.engine
        if getattr(args, "max_duration", None) is not None:
            kwargs["max_duration_sec"] = args.max_duration
        if getattr(args, "no_captions", False):
            kwargs["captions"] = False
        if getattr(args, "fps", None) is not None:
            kwargs["fps"] = args.fps
        if getattr(args, "workers", None) is not None:
            kwargs["workers"] = args.workers
        if getattr(args, "quality", "standard") != "standard":
            kwargs["quality"] = args.quality
        res = assemble_project(args.slug, **kwargs)
        console.print(res)
        return 0
    if args.cmd == "publish":
        is_dry_run = not bool(getattr(args, "upload", False))
        res = publish_project(
            args.slug,
            dry_run=is_dry_run,
            privacy=args.privacy,
            thumbnail_mode=args.thumbnail_mode,
        )
        console.print(res)
        return 0
    if args.cmd == "short":
        legacy = bool(getattr(args, "legacy_single", False))
        if args.short_cmd == "script":
            if legacy:
                res = generate_short_script(
                    args.slug,
                    target_duration_sec=args.duration,
                    angle=args.angle,
                    use_llm=not args.no_ai,
                )
                console.print(f"[green]Short script ready -> {res['script_json']} ({res['script']['word_count']}w)[/green]")
            else:
                res = generate_short_suite_scripts(args.slug, use_llm=not args.no_ai)
                console.print(f"[green]3-Short suite scripts ready -> {list(res['variants'].keys())}[/green]")
            return 0
        if args.short_cmd == "tts":
            if legacy:
                res = generate_short_voiceover(args.slug, provider=args.provider, voice=args.voice)
                console.print(f"[green]Short TTS complete ({res['provider']}) -> {res['total_duration_sec']}s[/green]")
            else:
                res = generate_short_suite_voiceover(args.slug, provider=args.provider, voice=args.voice)
                console.print(f"[green]3-Short suite TTS complete -> {list(res['variants'].keys())}[/green]")
            return 0
        if args.short_cmd == "flow-pack":
            if legacy:
                res = generate_short_flow_pack(
                    args.slug,
                    theme=args.theme,
                    use_llm=not args.no_ai,
                    model=args.model,
                )
                console.print(f"[green]Short flow-pack compiled ({res['shot_count']} shots, theme={res['theme']})[/green]")
            else:
                res = generate_short_suite_flow_pack(
                    args.slug,
                    theme=args.theme,
                    use_llm=not args.no_ai,
                    model=args.model,
                )
                console.print(f"[green]3-Short suite flow-packs compiled -> {list(res['variants'].keys())}[/green]")
            return 0
        if args.short_cmd == "assemble":
            if legacy:
                res = assemble_short_branch(
                    args.slug,
                    preview_placeholders=args.preview_placeholders,
                    engine=args.engine,
                    captions=not args.no_captions,
                    fps=args.fps,
                    quality=args.quality,
                    mirror_to_main_render=not args.no_mirror,
                )
            else:
                res = assemble_short_suite(
                    args.slug,
                    preview_placeholders=args.preview_placeholders,
                    engine=args.engine,
                    captions=not args.no_captions,
                    fps=args.fps,
                    quality=args.quality,
                    mirror_to_main_render=not args.no_mirror,
                )
            console.print(res)
            return 0
        if args.short_cmd == "run":
            if legacy:
                sc = generate_short_script(args.slug, target_duration_sec=args.duration, angle=args.angle, use_llm=not args.no_ai)
                tts_r = generate_short_voiceover(args.slug, provider=args.provider, voice=args.voice)
                fp = generate_short_flow_pack(args.slug, theme=args.theme, use_llm=not args.no_ai)
                asm = assemble_short_branch(
                    args.slug,
                    preview_placeholders=args.preview_placeholders,
                    engine=args.engine,
                    captions=not args.no_captions,
                    fps=args.fps,
                    quality=args.quality,
                    mirror_to_main_render=True,
                )
                console.print({"script_words": sc["script"]["word_count"], "tts_sec": tts_r["total_duration_sec"], "shots": fp["shot_count"], "render": asm})
            else:
                sc = generate_short_suite_scripts(args.slug, use_llm=not args.no_ai)
                tts_r = generate_short_suite_voiceover(args.slug, provider=args.provider, voice=args.voice)
                fp = generate_short_suite_flow_pack(args.slug, theme=args.theme, use_llm=not args.no_ai)
                asm = assemble_short_suite(
                    args.slug,
                    preview_placeholders=args.preview_placeholders,
                    engine=args.engine,
                    captions=not args.no_captions,
                    fps=args.fps,
                    quality=args.quality,
                    mirror_to_main_render=True,
                )
                console.print({"suite_scripts": list(sc["variants"].keys()), "tts": list(tts_r["variants"].keys()), "flow_pack": list(fp["variants"].keys()), "render": asm})
            return 0
        return 1
    if args.cmd == "status":
        console.print(load_project_state(args.slug))
        return 0
    if args.cmd == "ui":
        import threading
        import webbrowser
        import uvicorn

        url = f"http://{args.host}:{args.port}"
        console.print(f"[green]Starting Paper Philosophy Studio at {url}[/green]")
        if not args.no_browser:
            threading.Timer(1.0, lambda: webbrowser.open(url)).start()
        uvicorn.run("pipeline.web.app:app", host=args.host, port=args.port, reload=args.reload)
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
