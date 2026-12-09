"""Stage 3: Philosophy claim extraction, free public web verification, and targeted beat patches."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from .bank import update_video_status
from .config import (
    MODEL_FACTCHECK_CHAIN,
    MODEL_FAST_CHAIN,
    get_gemini_web_url,
    load_channel_guide,
    project_dir,
)
from .expand import (
    ExpandedScript,
    _extract_json_object,
    _scrub_em_dashes,
    normalize_spoken_text,
    scrub_display_text,
    write_script_outputs,
)
from .gemini_client import generate_structured_with_fallback
from .progress import NOOP_CTX, RunContext
from .state import load_project_state, update_project_state
from .web_sources import gather_claim_evidence

logger = logging.getLogger(__name__)


class ExtractedClaim(BaseModel):
    claim_id: str
    beat_id: str
    claim_text: str
    category: Literal["quote_attribution", "historical_fact", "philosophical_concept", "empirical_study"]


class ClaimExtractionResult(BaseModel):
    claims: list[ExtractedClaim]


class VerifiedClaim(BaseModel):
    claim_id: str
    beat_id: str
    claim_text: str
    verdict: Literal["VERIFIED", "MISATTRIBUTED", "DISPUTED", "UNVERIFIED"]
    explanation: str
    suggested_correction: str = Field(
        default="",
        description="Plain, concise wording fix if MISATTRIBUTED, DISPUTED, or UNVERIFIED; empty if VERIFIED",
    )
    source_urls: list[str] = Field(default_factory=list)
    fixed: bool = Field(
        default=False,
        description="True once the beat narration was patched to resolve a non-VERIFIED verdict",
    )


class FactCheckBatchReport(BaseModel):
    results: list[VerifiedClaim]


class BeatPatch(BaseModel):
    beat_id: str
    revised_narration: str


class BeatPatchList(BaseModel):
    patches: list[BeatPatch]


def run_factcheck(
    slug: str,
    ctx: RunContext | None = None,
) -> tuple[Path, list[VerifiedClaim], ExpandedScript]:
    """Extract verifiable claims, check them via free public APIs, and patch any flagged beats."""
    run_ctx = ctx or NOOP_CTX
    run_ctx.progress(10, "Loading script for claim extraction...")
    pdir = project_dir(slug)
    raw_path = pdir / "02_script" / "script.json"
    verified_path = pdir / "03_factcheck" / "verified_script.json"
    if verified_path.exists() and (
        not raw_path.exists() or verified_path.stat().st_mtime > raw_path.stat().st_mtime
    ):
        script_path = verified_path
    else:
        script_path = raw_path
    if not script_path.exists():
        raise FileNotFoundError(f"Missing expanded script: {raw_path}")

    script = ExpandedScript.model_validate_json(script_path.read_text(encoding="utf-8"))
    fc_dir = pdir / "03_factcheck"
    fc_dir.mkdir(parents=True, exist_ok=True)
    fact_sheet_path = pdir / "01_source" / "fact_sheet.md"
    fact_sheet = (
        fact_sheet_path.read_text(encoding="utf-8").strip()
        if fact_sheet_path.exists()
        else ""
    )

    # Step 3a: Extract concrete verifiable claims (incorporating script VERIFY items + chosen hook claims)
    run_ctx.progress(15, "Extracting verifiable claims, hook facts, books & quote attributions...")
    beats_summary = [
        {
            "beat_id": b.beat_id,
            "chapter": b.chapter_display_title or b.chapter,
            "narration": b.narration or b.display_text,
        }
        for b in script.beats
    ]
    verify_seed = [v.model_dump() for v in getattr(script, "verify_list", [])]
    state = load_project_state(slug)
    state_hook_claims = ((state.get("hook_selection") or {}).get("selected_hook") or {}).get("factual_claims") or []
    hook_claims = list(
        dict.fromkeys(
            str(c).strip()
            for c in ([*(getattr(script, "selected_hook_claims", []) or []), *state_hook_claims])
            if str(c).strip()
        )
    )
    hook_beat_id = script.beats[0].beat_id if script.beats else "B01"
    hook_claims_seed = [{"beat_id": hook_beat_id, "claim": c} for c in hook_claims]

    extracted, _ = generate_structured_with_fallback(
        models=MODEL_FAST_CHAIN,
        system_instruction=(
            "Extract ONLY concrete verifiable factual claims, historical dates/events, philosopher or author "
            "attributions, named books/essays, direct or paraphrased quotes, and psychological/scientific studies "
            "from the script beats. Be sure EVERY item in `hook_claims` (mapped to Beat 1) and every medium/low-confidence "
            "item (plus key high-confidence claims) from `script_verify_list` is represented and mapped to its beat_id. "
            "Return at most 15 high-priority claims."
        ),
        prompt=json.dumps(
            {
                "beats": beats_summary,
                "hook_claims": hook_claims_seed,
                "script_verify_list": verify_seed,
            },
            indent=2,
        ),
        schema_cls=ClaimExtractionResult,
        stage="factcheck",
        ctx=run_ctx,
        progress_pct=15,
    )
    claims = extracted.claims[:15]
    # Ensure every selected hook factual claim is present if room or append up to 15
    existing_claim_lows = {c.claim_text.strip().lower() for c in claims}
    for hc_idx, hc in enumerate(hook_claims, start=1):
        if hc.lower() not in existing_claim_lows and len(claims) < 15:
            claims.append(
                ExtractedClaim(
                    claim_id=f"HK{hc_idx:02d}",
                    beat_id=hook_beat_id,
                    claim_text=hc,
                    category="historical_fact",
                )
            )
            existing_claim_lows.add(hc.lower())

    all_verified: list[VerifiedClaim] = []
    evidence_by_claim: dict[str, list[dict[str, str]]] = {}
    all_citations: list[dict[str, str]] = []

    # Step 3b: Gather free external evidence from Wikipedia, Wikiquote, Open Library & Crossref
    total_claims = len(claims)
    for idx, claim in enumerate(claims, start=1):
        run_ctx.check_cancelled()
        pct = 25 + (40.0 * idx / max(1, total_claims))
        run_ctx.progress(
            pct,
            f"Researching claim {idx}/{total_claims} via Wikipedia/Wikiquote/OpenLibrary...",
        )
        ev = gather_claim_evidence(claim.claim_text, claim.category)
        evidence_by_claim[claim.claim_id] = ev
        for rec in ev:
            all_citations.append(
                {
                    "title": rec.get("title") or rec.get("url", ""),
                    "url": rec.get("url", ""),
                    "source": rec.get("source", "web"),
                }
            )

    # Step 3c: Single lightweight LLM evaluation against the fetched web evidence bundle
    if claims:
        run_ctx.progress(70, "Evaluating claims against gathered public web evidence...")
        allowed_urls = sorted(
            {
                rec["url"]
                for ev_list in evidence_by_claim.values()
                for rec in ev_list
                if rec.get("url")
            }
        )
        evidence_bundle = [
            {
                "claim_id": c.claim_id,
                "beat_id": c.beat_id,
                "category": c.category,
                "claim_text": c.claim_text,
                "evidence": evidence_by_claim.get(c.claim_id, []),
            }
            for c in claims
        ]
        structured_report, _ = generate_structured_with_fallback(
            models=MODEL_FACTCHECK_CHAIN,
            system_instruction=(
                "You are a strict philosophy & history fact-checker. Evaluate each claim using the supplied "
                "FACT SHEET (authoritative user/research notes) and the external Wikipedia, Wikiquote, Open Library, "
                "and Crossref evidence supplied with that claim. Any date, person, or event explicitly confirmed in the "
                "FACT SHEET is VERIFIED. If a Wikiquote hit has has_misattributed_section='true' or the snippet flags a "
                "disputed/misattributed quote, check carefully before marking VERIFIED. "
                "For source_urls, ONLY copy real URLs present in the supplied evidence (never invent URLs). "
                "When verdict is MISATTRIBUTED or DISPUTED, write suggested_correction in plain, conversational Grade 8 "
                "spoken English giving the accurate replacement fact or attribution supported by the FACT SHEET or web evidence. "
                "When verdict is UNVERIFIED, write suggested_correction in plain, conversational Grade 8 spoken English that "
                "either replaces the unverified date/number/quote/study with a verified fact from the FACT SHEET or evidence, "
                "or rewrites the line as a grounded general observation without the unverified specific claim. "
                "NEVER put meta-disclaimers such as 'supplied texts', 'provided evidence', 'no evidence', 'cannot be verified', "
                "or 'cannot confirm' in suggested_correction."
            ),
            prompt=(
                (f"Authoritative FACT SHEET:\n{fact_sheet}\n\n" if fact_sheet else "")
                + f"Claims and gathered public web evidence:\n{json.dumps(evidence_bundle, indent=2)}\n\n"
                + f"Allowed URLs:\n{json.dumps(allowed_urls)}"
            ),
            schema_cls=FactCheckBatchReport,
            stage="factcheck",
            ctx=run_ctx,
            progress_pct=70,
        )
        allowed_set = set(allowed_urls)
        for item in structured_report.results:
            if allowed_set:
                item.source_urls = [u for u in item.source_urls if u in allowed_set]
            if not item.source_urls:
                item.source_urls = [
                    rec["url"] for rec in evidence_by_claim.get(item.claim_id, []) if rec.get("url")
                ][:2]
            lower_corr = item.suggested_correction.lower()
            if any(
                m in lower_corr
                for m in (
                    "supplied text",
                    "provided evidence",
                    "no evidence",
                    "does not mention",
                    "not present in",
                    "cannot be verified",
                    "cannot confirm",
                )
            ):
                item.suggested_correction = ""
            all_verified.append(item)

    # Deduplicate citations cleanly
    unique_citations: list[dict[str, str]] = []
    seen_urls: set[str] = set()
    for c in all_citations:
        url = c.get("url", "")
        if url and url not in seen_urls:
            seen_urls.add(url)
            unique_citations.append(c)

    # Step 3d: Patch ALL non-VERIFIED beats (MISATTRIBUTED, DISPUTED, and UNVERIFIED)
    issues = [r for r in all_verified if r.verdict != "VERIFIED"]
    verified_script = script.model_copy(deep=True)
    patched_beat_ids: set[str] = set()
    if issues:
        flagged_ids = {i.beat_id for i in issues}
        target_beats = [
            {"beat_id": b.beat_id, "narration": b.narration}
            for b in verified_script.beats
            if b.beat_id in flagged_ids
        ]
        if target_beats:
            run_ctx.progress(85, f"Fixing {len(target_beats)} flagged/unverified beat(s)...")
            guide = load_channel_guide()
            correction_payload = [
                {
                    "claim_id": i.claim_id,
                    "beat_id": i.beat_id,
                    "verdict": i.verdict,
                    "claim_text": i.claim_text,
                    "explanation": i.explanation,
                    "suggested_correction": i.suggested_correction,
                    "evidence": evidence_by_claim.get(i.claim_id, [])[:2],
                    "action_required": (
                        "Replace the inaccurate fact/attribution using suggested_correction, FACT SHEET, or evidence."
                        if i.verdict in {"MISATTRIBUTED", "DISPUTED"}
                        else "Remove or replace the unverified date, quote, statistic, or study detail using "
                        "suggested_correction, FACT SHEET, or evidence, or rewrite as a plain general observation "
                        "with no unverified factual claims."
                    ),
                }
                for i in issues
            ]
            patch_res, _ = generate_structured_with_fallback(
                models=MODEL_FAST_CHAIN,
                system_instruction=(
                    "Revise ONLY the narration of the flagged beats below to resolve EVERY MISATTRIBUTED, DISPUTED, "
                    "and UNVERIFIED claim. For MISATTRIBUTED or DISPUTED claims, replace with the verified correction. "
                    "For UNVERIFIED claims, either replace with facts verified in the FACT SHEET/evidence or remove the "
                    "unverified date, number, quote, or study reference and rewrite as a grounded general observation. "
                    "Keep similar word length per beat, preserve exact historical dates and chronology from the FACT SHEET, "
                    "NEVER output meta-disclaimers ('supplied texts', 'provided evidence', 'no evidence', 'cannot confirm'), "
                    "and follow all voice, language, and banned-word rules in the editorial guide:\n\n"
                    f"{guide}"
                ),
                prompt=(
                    (f"Authoritative FACT SHEET:\n{fact_sheet}\n\n" if fact_sheet else "")
                    + f"Flagged beats:\n{json.dumps(target_beats, indent=2)}\n\n"
                    + f"Issues and corrections to apply:\n{json.dumps(correction_payload, indent=2)}"
                ),
                schema_cls=BeatPatchList,
                stage="factcheck",
                ctx=run_ctx,
                progress_pct=85,
            )
            patch_map = {
                p.beat_id: p.revised_narration.strip()
                for p in patch_res.patches
                if p.revised_narration.strip()
            }
            for beat in verified_script.beats:
                if beat.beat_id in patch_map:
                    revised = patch_map[beat.beat_id]
                    beat.spoken_text = normalize_spoken_text(revised)
                    beat.display_text = scrub_display_text(revised)
                    beat.narration = beat.display_text
                    patched_beat_ids.add(beat.beat_id)
            _scrub_em_dashes(verified_script)
            verified_script.estimated_word_count = sum(
                len(b.narration.split()) for b in verified_script.beats
            )
            # Downgrade confidence on any verify_list entry tied to a flagged/patched claim
            flagged_texts = [i.claim_text.lower() for i in issues]
            for v in getattr(verified_script, "verify_list", []):
                vl = v.claim.lower()
                if any(any(w in vl for w in ft.split()[:5] if len(w) >= 4) for ft in flagged_texts):
                    if v.confidence == "high":
                        v.confidence = "medium"

    for r in issues:
        if r.beat_id in patched_beat_ids:
            r.fixed = True

    # Write human-readable & JSON fact-check reports after patching so fix status is recorded
    issues_count = sum(1 for r in all_verified if r.verdict != "VERIFIED")
    fixed_count = sum(1 for r in all_verified if r.verdict != "VERIFIED" and r.fixed)
    unfixed_count = sum(1 for r in all_verified if r.verdict != "VERIFIED" and not r.fixed)
    report_payload: dict[str, Any] = {
        "slug": slug,
        "verification_method": "public_web_apis",
        "sources_used": ["Wikipedia", "Wikiquote", "Open Library", "Crossref"],
        "total_claims": len(all_verified),
        "issues_found": issues_count,
        "issues_fixed": fixed_count,
        "remaining_unfixed": unfixed_count,
        "claims": [r.model_dump() for r in all_verified],
        "citations": unique_citations,
    }
    (fc_dir / "factcheck_report.json").write_text(
        json.dumps(report_payload, indent=2), encoding="utf-8"
    )

    md_lines = [
        f"# Fact-Check Report — {script.working_title}",
        "",
        "- **Verification Method:** Free Public APIs (Wikipedia, Wikiquote, Open Library, Crossref)",
        f"- **Total Claims Checked:** {len(all_verified)}",
        f"- **Issues Requiring Attention:** {issues_count}",
        f"- **Issues Auto-Fixed:** {fixed_count}/{issues_count}",
        "",
        "## Claim-by-Claim Results",
        "",
    ]
    for item in all_verified:
        urls = ", ".join(item.source_urls) if item.source_urls else "None"
        fixed_tag = " *(Auto-Fixed)*" if item.fixed else ""
        md_lines.append(
            f"### {item.claim_id} ({item.beat_id}) — **{item.verdict}**{fixed_tag}\n"
            f"- **Claim:** {item.claim_text}\n"
            f"- **Findings:** {item.explanation}\n"
            + (f"- **Correction:** {item.suggested_correction}\n" if item.suggested_correction else "")
            + f"- **Sources:** {urls}\n"
        )
    (fc_dir / "factcheck_report.md").write_text("\n".join(md_lines), encoding="utf-8")

    write_script_outputs(fc_dir, verified_script, prefix="verified_script")

    for vid in verified_script.source_video_ids:
        try:
            update_video_status(vid, "fact_checked")
        except Exception as exc:
            logger.warning("Could not update video status for '%s': %s", vid, exc)

    update_project_state(
        slug,
        "factcheck",
        "done",
        {
            "verification_method": "public_web_apis",
            "total_claims": len(all_verified),
            "issues_found": issues_count,
            "issues_fixed": fixed_count,
            "remaining_unfixed": unfixed_count,
        },
    )
    run_ctx.progress(
        100,
        f"Fact-check complete ({len(all_verified)} claims via public APIs, {fixed_count}/{issues_count} issues fixed)",
    )
    return fc_dir, all_verified, verified_script


def _load_active_script_for_factcheck(slug: str) -> tuple[Path, Path, ExpandedScript]:
    pdir = project_dir(slug)
    raw_path = pdir / "02_script" / "script.json"
    verified_path = pdir / "03_factcheck" / "verified_script.json"
    if verified_path.exists() and (
        not raw_path.exists() or verified_path.stat().st_mtime > raw_path.stat().st_mtime
    ):
        script_path = verified_path
    else:
        script_path = raw_path
    if not script_path.exists():
        raise FileNotFoundError(f"Missing expanded script: {raw_path}")
    return pdir, pdir / "03_factcheck", ExpandedScript.model_validate_json(script_path.read_text(encoding="utf-8"))


def build_gemini_web_factcheck_prompt(slug: str) -> dict[str, Any]:
    """Build a self-contained Google-Search-grounded fact-check prompt for Gemini Web."""
    pdir, fc_dir, script = _load_active_script_for_factcheck(slug)
    fc_dir.mkdir(parents=True, exist_ok=True)
    fact_sheet_path = pdir / "01_source" / "fact_sheet.md"
    fact_sheet = fact_sheet_path.read_text(encoding="utf-8").strip() if fact_sheet_path.exists() else ""
    guide = load_channel_guide()

    beats_payload = [
        {
            "beat_id": b.beat_id,
            "chapter": b.chapter_display_title or b.chapter,
            "narration": b.narration or b.display_text,
        }
        for b in script.beats
    ]
    verify_seed = [v.model_dump() for v in getattr(script, "verify_list", [])]
    hook_claims = list(getattr(script, "selected_hook_claims", []) or [])

    prompt_text = "\n".join(
        [
            f"# Paper Philosophy — Gemini Web Fact-Check Prompt ({script.working_title})",
            "",
            "Use Google Search to fact-check EVERY factual claim, historical date, quote attribution, study number, and book/author reference in the script beats below.",
            "",
            "## 1. Verification & Patch Rules",
            "- Classify every concrete claim as `VERIFIED`, `MISATTRIBUTED`, `DISPUTED`, or `UNVERIFIED`.",
            "- Provide primary source URLs in `source_urls`.",
            "- For EVERY beat that has a `MISATTRIBUTED`, `DISPUTED`, or `UNVERIFIED` claim, include a `patches` entry with `revised_narration` that fixes or replaces the unverified detail cleanly.",
            "- Keep revised beats roughly the same spoken word length, maintain plain Grade 8 spoken tone, NEVER include meta-disclaimers ('no evidence found', 'provided texts'), and follow the editorial guide:",
            guide.strip(),
            "",
            *(["## 2. Hook Claims & Verify Seed", json.dumps({"selected_hook_claims": hook_claims, "verify_list": verify_seed}, indent=2), ""] if (hook_claims or verify_seed) else []),
            *(["## 3. Authoritative Fact Sheet", fact_sheet, ""] if fact_sheet else []),
            "## 4. Script Beats to Verify",
            "```json",
            json.dumps(beats_payload, indent=2),
            "```",
            "",
            "## 5. Required Output Format",
            "Return **ONLY** a single ```json fenced code block (no prose outside the JSON fence):",
            "```json",
            json.dumps(
                {
                    "claims": [
                        {
                            "claim_id": "C01",
                            "beat_id": "B01",
                            "claim_text": "Exact claim checked",
                            "verdict": "VERIFIED",
                            "explanation": "Concise verification note",
                            "suggested_correction": "",
                            "source_urls": ["https://example.org/source"],
                        }
                    ],
                    "patches": [
                        {
                            "beat_id": "B03",
                            "revised_narration": "Full revised beat narration (only for flagged beats)",
                        }
                    ],
                },
                indent=2,
            ),
            "```",
        ]
    )

    prompt_path = fc_dir / "gemini_web_factcheck_prompt.md"
    prompt_path.write_text(prompt_text, encoding="utf-8")
    return {
        "slug": slug,
        "prompt": prompt_text,
        "prompt_path": str(prompt_path),
        "gemini_web_url": get_gemini_web_url(),
    }


def import_gemini_web_factcheck_json(
    slug: str,
    raw_text: str,
) -> tuple[Path, list[VerifiedClaim], ExpandedScript]:
    """Validate and apply Gemini Web fact-check results + beat patches into verified_script."""
    _, fc_dir, script = _load_active_script_for_factcheck(slug)
    fc_dir.mkdir(parents=True, exist_ok=True)
    payload = _extract_json_object(raw_text)

    raw_claims = payload.get("claims") or payload.get("results") or []
    claims = [VerifiedClaim.model_validate(item) for item in raw_claims]
    patches = [BeatPatch.model_validate(item) for item in (payload.get("patches") or [])]

    verified_script = ExpandedScript.model_validate(script.model_dump())
    patch_map = {
        p.beat_id: p.revised_narration.strip()
        for p in patches
        if p.revised_narration.strip()
    }
    patched_beat_ids: set[str] = set()
    for beat in verified_script.beats:
        if beat.beat_id in patch_map:
            revised = patch_map[beat.beat_id]
            beat.spoken_text = normalize_spoken_text(revised)
            beat.display_text = scrub_display_text(revised)
            beat.narration = beat.display_text
            patched_beat_ids.add(beat.beat_id)

    _scrub_em_dashes(verified_script)
    verified_script.estimated_word_count = sum(
        len(b.narration.split()) for b in verified_script.beats
    )

    unique_citations: list[dict[str, str]] = []
    seen_urls: set[str] = set()
    for c in claims:
        if c.verdict != "VERIFIED" and c.beat_id in patched_beat_ids:
            c.fixed = True
        for url in c.source_urls:
            clean_url = str(url).strip()
            if clean_url and clean_url not in seen_urls:
                seen_urls.add(clean_url)
                unique_citations.append({"title": c.claim_id, "url": clean_url})

    issues_count = sum(1 for r in claims if r.verdict != "VERIFIED")
    fixed_count = sum(1 for r in claims if r.verdict != "VERIFIED" and r.fixed)
    unfixed_count = sum(1 for r in claims if r.verdict != "VERIFIED" and not r.fixed)

    report_payload: dict[str, Any] = {
        "slug": slug,
        "verification_method": "gemini_web",
        "sources_used": ["Gemini Web (Google Search)"],
        "total_claims": len(claims),
        "issues_found": issues_count,
        "issues_fixed": fixed_count,
        "remaining_unfixed": unfixed_count,
        "claims": [r.model_dump() for r in claims],
        "citations": unique_citations,
    }
    (fc_dir / "factcheck_report.json").write_text(
        json.dumps(report_payload, indent=2), encoding="utf-8"
    )

    md_lines = [
        f"# Fact-Check Report — {verified_script.working_title}",
        "",
        "- **Verification Method:** Gemini Web (Google Search Grounded)",
        f"- **Total Claims Checked:** {len(claims)}",
        f"- **Issues Requiring Attention:** {issues_count}",
        f"- **Issues Auto-Fixed:** {fixed_count}/{issues_count}",
        "",
        "## Claim-by-Claim Results",
        "",
    ]
    for item in claims:
        urls = ", ".join(item.source_urls) if item.source_urls else "None"
        fixed_tag = " *(Patched)*" if item.fixed else ""
        md_lines.append(
            f"### {item.claim_id} ({item.beat_id}) — **{item.verdict}**{fixed_tag}\n"
            f"- **Claim:** {item.claim_text}\n"
            f"- **Findings:** {item.explanation}\n"
            + (f"- **Correction:** {item.suggested_correction}\n" if item.suggested_correction else "")
            + f"- **Sources:** {urls}\n"
        )
    (fc_dir / "factcheck_report.md").write_text("\n".join(md_lines), encoding="utf-8")

    write_script_outputs(fc_dir, verified_script, prefix="verified_script")

    for vid in verified_script.source_video_ids:
        try:
            update_video_status(vid, "fact_checked")
        except Exception as exc:
            logger.warning("Could not update video status for '%s': %s", vid, exc)

    update_project_state(
        slug,
        "factcheck",
        "done",
        {
            "verification_method": "gemini_web",
            "total_claims": len(claims),
            "issues_found": issues_count,
            "issues_fixed": fixed_count,
            "remaining_unfixed": unfixed_count,
        },
    )
    return fc_dir, claims, verified_script
