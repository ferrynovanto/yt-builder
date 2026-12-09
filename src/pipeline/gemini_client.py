"""Thin wrapper around the official google-genai SDK with polite rate pacing and 503 fallback."""

from __future__ import annotations

import base64
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence, Type, TypeVar

from google import genai
from google.genai import types
from pydantic import BaseModel

from .config import MODEL_EMBED, MODEL_MIN_INTERVAL_SEC, MODEL_TRANSCRIBE, get_api_key, use_vertex_ai
from .progress import NOOP_CTX, RunContext

T = TypeVar("T", bound=BaseModel)

_LAST_CALL_TS: dict[str, float] = {}
_UNAVAILABLE_UNTIL: dict[str, float] = {}
_QUOTA_UNAVAILABLE_UNTIL: dict[str, float] = {}
COOLDOWN_SEC = 300.0
COOLDOWN_503_SEC = 25.0


def _pace(model: str, ctx: RunContext | None = None) -> None:
    """Sleep if needed to stay politely under RPM quota limits."""
    run_ctx = ctx or NOOP_CTX
    run_ctx.check_cancelled()
    min_gap = MODEL_MIN_INTERVAL_SEC.get(model, 1.0)
    last = _LAST_CALL_TS.get(model)
    if last is not None:
        elapsed = time.monotonic() - last
        if elapsed < min_gap:
            run_ctx.sleep(min_gap - elapsed)
    _LAST_CALL_TS[model] = time.monotonic()


def _is_quota_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    markers = ("429", "resource_exhausted", "too_many_requests", "quota", "rate limit")
    return any(m in msg for m in markers)


def _is_capacity_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    markers = (
        "503",
        "service_unavailable",
        "high demand",
        "overloaded",
        "429",
        "resource_exhausted",
        "too_many_requests",
        "quota",
        "rate limit",
        "temporarily unavailable",
    )
    return any(m in msg for m in markers)


def _is_transient_capacity_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return _is_capacity_error(exc) or "timeout" in msg or "timed out" in msg


def _select_candidate_models(models: Sequence[str]) -> list[str]:
    now = time.monotonic()
    active = [m for m in models if _UNAVAILABLE_UNTIL.get(m, 0.0) <= now]
    if active:
        return active
    # If all models are in cooldown, try them in order anyway
    return list(models)


def make_client(
    stage: str = "default",
    api_version: str | None = None,
    timeout_ms: int = 180000,
) -> genai.Client:
    """Create a google-genai client with bounded timeout and single-attempt fast failover."""
    api_key = get_api_key(stage)
    if not api_key:
        raise RuntimeError(
            "Missing GEMINI_API_KEY in environment/.env. Please configure your API key."
        )
    http_opts: dict[str, Any] = {
        "timeout": timeout_ms,
        "retry_options": {"attempts": 1},
    }
    if api_version:
        http_opts["api_version"] = api_version
    kwargs: dict[str, Any] = {"api_key": api_key, "http_options": http_opts}
    if use_vertex_ai():
        kwargs["vertexai"] = True
    return genai.Client(**kwargs)


@dataclass
class Citation:
    title: str
    url: str


@dataclass
class GroundedResult:
    text: str
    citations: list[Citation]
    search_queries: list[str]


_STRIP_SCHEMA_KEYS = {
    "minItems",
    "maxItems",
    "minimum",
    "maximum",
    "exclusiveMinimum",
    "exclusiveMaximum",
    "multipleOf",
    "minLength",
    "maxLength",
    "pattern",
    "format",
    "title",
    "default",
}


def _simplify_json_schema(obj: Any) -> Any:
    """Strip FSM-exploding JSON Schema bounds (minItems, maxItems, min/max, title, etc.)."""
    if isinstance(obj, list):
        return [_simplify_json_schema(item) for item in obj]
    if isinstance(obj, dict):
        cleaned: dict[str, Any] = {}
        for k, v in obj.items():
            if k in _STRIP_SCHEMA_KEYS:
                continue
            # Keep properties map keys intact even if a field happens to share a name
            if k == "properties" and isinstance(v, dict):
                cleaned[k] = {prop_name: _simplify_json_schema(prop_val) for prop_name, prop_val in v.items()}
            else:
                cleaned[k] = _simplify_json_schema(v)
        return cleaned
    return obj


def generate_structured(
    model: str,
    system_instruction: str,
    prompt: str,
    schema_cls: Type[T],
    stage: str = "default",
    ctx: RunContext | None = None,
    temperature: float | None = None,
) -> T:
    """Call Interactions API with strict Pydantic JSON schema output."""
    _pace(model, ctx=ctx)
    client = make_client(stage=stage, timeout_ms=180000)
    simplified_schema = _simplify_json_schema(schema_cls.model_json_schema())
    create_kwargs: dict[str, Any] = {
        "model": model,
        "system_instruction": system_instruction,
        "input": prompt,
        "response_format": {
            "type": "text",
            "mime_type": "application/json",
            "schema": simplified_schema,
        },
        "store": False,
    }
    if temperature is not None:
        create_kwargs["generation_config"] = {"temperature": float(temperature)}
    interaction = client.interactions.create(**create_kwargs)
    if not interaction.output_text:
        raise RuntimeError(f"Model {model} returned empty structured output.")
    return schema_cls.model_validate_json(interaction.output_text)


def _call_with_fallback(
    models: Sequence[str],
    invoke_fn: Any,
    ctx: RunContext | None = None,
    progress_pct: int | None = None,
    max_rounds: int = 4,
) -> tuple[Any, str]:
    """Try ordered models across up to max_rounds, caching 503/429 cooldowns."""
    run_ctx = ctx or NOOP_CTX
    last_exc: Exception | None = None

    for round_idx in range(1, max_rounds + 1):
        now = time.monotonic()
        if round_idx == 1:
            candidates = _select_candidate_models(models)
        else:
            candidates = [m for m in models if _QUOTA_UNAVAILABLE_UNTIL.get(m, 0.0) <= now] or list(models)
        for idx, model in enumerate(candidates):
            run_ctx.check_cancelled()
            try:
                return invoke_fn(model), model
            except Exception as exc:
                last_exc = exc
                if _is_transient_capacity_error(exc):
                    if _is_capacity_error(exc):
                        if _is_quota_error(exc):
                            until = time.monotonic() + COOLDOWN_SEC
                            _UNAVAILABLE_UNTIL[model] = until
                            _QUOTA_UNAVAILABLE_UNTIL[model] = until
                        else:
                            _UNAVAILABLE_UNTIL[model] = time.monotonic() + COOLDOWN_503_SEC
                    if idx < len(candidates) - 1:
                        next_model = candidates[idx + 1]
                        if progress_pct is not None:
                            run_ctx.progress(
                                progress_pct,
                                f"{model} busy/timed out — switching to {next_model}...",
                            )
                        continue
                    # End of candidates for this round
                    if round_idx < max_rounds:
                        wait_sec = min(30.0, 6.0 * (2 ** (round_idx - 1)))
                        if progress_pct is not None:
                            run_ctx.progress(
                                progress_pct,
                                f"All models experiencing high traffic — retrying in {int(wait_sec)}s (round {round_idx + 1}/{max_rounds})...",
                            )
                        run_ctx.sleep(wait_sec)
                        break
                    raise
                raise
    if last_exc:
        raise last_exc
    raise RuntimeError("No candidate models configured.")


def generate_structured_with_fallback(
    models: Sequence[str],
    system_instruction: str,
    prompt: str,
    schema_cls: Type[T],
    stage: str = "default",
    ctx: RunContext | None = None,
    progress_pct: int | None = None,
    max_rounds: int = 4,
    temperature: float | None = None,
) -> tuple[T, str]:
    """Try ordered models, caching 503/429 cooldowns and falling back immediately."""
    run_ctx = ctx or NOOP_CTX
    def _invoke(m: str) -> T:
        kwargs: dict[str, Any] = {
            "model": m,
            "system_instruction": system_instruction,
            "prompt": prompt,
            "schema_cls": schema_cls,
            "stage": stage,
            "ctx": run_ctx,
        }
        if temperature is not None:
            kwargs["temperature"] = temperature
        return generate_structured(**kwargs)

    return _call_with_fallback(
        models=models,
        invoke_fn=_invoke,
        ctx=run_ctx,
        progress_pct=progress_pct,
        max_rounds=max_rounds,
    )


def generate_grounded(
    model: str,
    system_instruction: str,
    prompt: str,
    stage: str = "factcheck",
    ctx: RunContext | None = None,
) -> GroundedResult:
    """Call Interactions API with Google Search grounding enabled."""
    _pace(model, ctx=ctx)
    client = make_client(stage=stage, timeout_ms=180000)
    interaction = client.interactions.create(
        model=model,
        system_instruction=system_instruction,
        input=prompt,
        tools=[{"type": "google_search"}],
        store=False,
    )
    text = interaction.output_text or ""
    citations: list[Citation] = []
    search_queries: list[str] = []

    seen_urls: set[str] = set()
    for step in getattr(interaction, "steps", None) or []:
        step_type = getattr(step, "type", None)
        if step_type == "google_search_call":
            args = getattr(step, "arguments", None)
            queries = getattr(args, "queries", None) or []
            search_queries.extend(str(q) for q in queries)
        elif step_type == "model_output":
            for part in getattr(step, "content", None) or []:
                for ann in getattr(part, "annotations", None) or []:
                    if getattr(ann, "type", None) == "url_citation":
                        url = getattr(ann, "url", "") or ""
                        title = getattr(ann, "title", "") or url
                        if url and url not in seen_urls:
                            seen_urls.add(url)
                            citations.append(Citation(title=title, url=url))

    return GroundedResult(text=text, citations=citations, search_queries=search_queries)


def generate_grounded_with_fallback(
    models: Sequence[str],
    system_instruction: str,
    prompt: str,
    stage: str = "factcheck",
    ctx: RunContext | None = None,
    progress_pct: int | None = None,
    max_rounds: int = 4,
) -> tuple[GroundedResult, str]:
    """Grounded Google Search generation with 503/429 cooldown and fallback."""
    run_ctx = ctx or NOOP_CTX
    return _call_with_fallback(
        models=models,
        invoke_fn=lambda m: generate_grounded(
            model=m,
            system_instruction=system_instruction,
            prompt=prompt,
            stage=stage,
            ctx=run_ctx,
        ),
        ctx=run_ctx,
        progress_pct=progress_pct,
        max_rounds=max_rounds,
    )


def synthesize_tts(
    text: str,
    style: str = "calm, warm, reflective philosophical documentary narrator",
    voice: str = "Charon",
    model: str = "gemini-3.8-flash-tts",
    stage: str = "tts",
    ctx: RunContext | None = None,
) -> bytes:
    """Synthesize WAV audio bytes via Gemini 3.8 TTS on v1beta."""
    _pace(model, ctx=ctx)
    client = make_client(stage=stage, api_version="v1beta")
    interaction = client.interactions.create(
        model=model,
        input=[
            {
                "type": "user_input",
                "content": [
                    {
                        "type": "text",
                        "text": text,
                        "annotations": [
                            {
                                "type": "speech_metadata",
                                "style": style,
                            }
                        ],
                    }
                ],
            }
        ],
        response_format={
            "type": "audio",
            "mime_type": "audio/wav",
            "sample_rate": 24000,
        },
        generation_config={
            "speech_config": [
                {"voice": voice},
            ]
        },
        store=False,
    )
    audio = getattr(interaction, "output_audio", None)
    if not audio or not getattr(audio, "data", None):
        raise RuntimeError(f"TTS model {model} returned no audio payload.")
    raw = audio.data
    if isinstance(raw, bytes):
        return raw
    return base64.b64decode(raw)


def transcribe_audio(
    audio_path: Path,
    stage: str = "default",
    ctx: RunContext | None = None,
) -> str:
    """Transcribe an audio file via Gemini 3.5 Transcribe."""
    _pace(MODEL_TRANSCRIBE, ctx=ctx)
    client = make_client(stage=stage, api_version="v1beta")
    uploaded = client.files.upload(file=str(audio_path))
    interaction = client.interactions.create(
        model=MODEL_TRANSCRIBE,
        input=[uploaded],
        store=False,
    )
    return (interaction.output_text or "").strip()


def embed_text(text: str, stage: str = "default", ctx: RunContext | None = None) -> list[float]:
    """Generate a semantic embedding vector using gemini-embedding-2."""
    _pace(MODEL_EMBED, ctx=ctx)
    client = make_client(stage=stage)
    result = client.models.embed_content(
        model=MODEL_EMBED,
        contents=text,
        config=types.EmbedContentConfig(output_dimensionality=768),
    )
    if not result.embeddings:
        raise RuntimeError("No embedding returned from gemini-embedding-2.")
    return list(result.embeddings[0].values)


def ping_api(model: str = "gemini-3.5-flash-lite", stage: str = "default") -> str:
    """Quick connectivity check returning a short reply."""
    _pace(model)
    client = make_client(stage=stage, timeout_ms=30000)
    interaction = client.interactions.create(
        model=model,
        input="Reply with exactly: OK",
        store=False,
    )
    return (interaction.output_text or "").strip()
