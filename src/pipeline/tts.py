"""Stage 4: TTS voiceover synthesis, Whisper word alignment, click-free padding, and FFmpeg studio polish."""

from __future__ import annotations

import asyncio
import difflib
import json
import logging
import math
import re
import time
import wave
from collections import OrderedDict
from pathlib import Path
from typing import Any

import edge_tts
import numpy as np

from .config import get_tts_granularity, get_tts_model_chain, project_dir
from .expand import ExpandedScript
from .gemini_client import synthesize_tts
from .media import probe_duration, run_ffmpeg, run_ffmpeg_capture
from .progress import NOOP_CTX, JobCancelled, RunContext
from .state import update_project_section, update_project_state

logger = logging.getLogger(__name__)

DEFAULT_GEMINI_VOICE = "Charon"
DEFAULT_EDGE_VOICE = "en-US-AndrewNeural"

INTER_SCENE_SILENCE_MS = 400.0
CHAPTER_CARD_SILENCE_MS = 800.0
ENERGY_SNAP_WINDOW_MS = 80.0
EDGE_FADE_MS = 18.0
MIN_WHISPER_COVERAGE = 0.95
MIN_ALIGNMENT_CONFIDENCE = 0.50
SEAM_RMS_WARN_DELTA_DB = 3.0

VOICE_STYLE_PREFIXES: dict[str, str] = {
    "hook": "quietly urgent, intrigued philosophical documentary narrator",
    "story": "steady documentary narrator, warm and measured",
    "stats": "slower, deliberate, analytical documentary narrator",
    "habit": "grounded, direct, practical documentary narrator",
}

_STUDIO_EQ_COMP_FILTER = (
    "aformat=sample_fmts=fltp,"
    "highpass=f=80,"
    "equalizer=f=180:width_type=o:width=1.2:g=2.5,"
    "equalizer=f=3200:width_type=o:width=1.5:g=1.5,"
    "equalizer=f=7500:width_type=o:width=1.0:g=-2.0,"
    "acompressor=threshold=0.125:ratio=2.5:attack=10:release=120:makeup=1.26"
)


def _load_active_script(slug: str) -> ExpandedScript:
    pdir = project_dir(slug)
    verified = pdir / "03_factcheck" / "verified_script.json"
    raw = pdir / "02_script" / "script.json"
    target = verified if verified.exists() else raw
    if not target.exists():
        raise FileNotFoundError(f"No script found for project '{slug}'. Run expand first.")
    return ExpandedScript.model_validate_json(target.read_text(encoding="utf-8"))


def _beat_spoken_text(beat: Any) -> str:
    spoken = (getattr(beat, "spoken_text", "") or "").strip()
    if spoken:
        return spoken
    return (getattr(beat, "narration", "") or "").strip()


def _beat_display_text(beat: Any) -> str:
    display = (getattr(beat, "display_text", "") or "").strip()
    if display:
        return display
    raw = (getattr(beat, "narration", "") or "").strip()
    txt = re.sub(r"\s*[—–]\s*", ", ", raw)
    txt = re.sub(r"\s*--\s*", ", ", txt)
    return re.sub(r"\s{2,}", " ", txt).strip()


def _beat_chapter_key(beat: Any) -> str:
    disp = (getattr(beat, "chapter_display_title", "") or "").strip()
    if disp:
        return disp
    return (getattr(beat, "chapter", "") or "Main").strip()


def resolve_voice_style(beat: Any) -> tuple[str, str]:
    """Resolve voice_style key and TTS style prefix for a beat or chapter."""
    explicit = (getattr(beat, "voice_style", "") or "").strip().lower()
    if explicit in VOICE_STYLE_PREFIXES:
        return explicit, VOICE_STYLE_PREFIXES[explicit]

    role = (getattr(beat, "beat_role", "") or "").strip().lower()
    chapter = (getattr(beat, "chapter", "") or "").strip().lower()
    text = _beat_spoken_text(beat).lower()

    if role == "hook" or "hook" in chapter:
        key = "hook"
    elif role in {"tool", "habit"} or any(k in chapter for k in ("tool", "habit")):
        key = "habit"
    elif any(k in chapter for k in ("stat", "experiment", "study", "data")) or len(re.findall(r"\b\d+(?:\.\d+)?%?", text)) >= 2:
        key = "stats"
    else:
        key = "story"
    return key, VOICE_STYLE_PREFIXES[key]


def estimate_tts_requests(
    script: ExpandedScript,
    granularity: str = "chapter",
    short_count: int = 3,
) -> dict[str, Any]:
    """Estimate total TTS API requests before synthesis (long chapters/scenes + Shorts)."""
    gran = "scene" if str(granularity).strip().lower() == "scene" else "chapter"
    if gran == "scene":
        long_calls = len(script.beats)
    else:
        chapters = OrderedDict()
        for b in script.beats:
            chapters.setdefault(_beat_chapter_key(b), []).append(b)
        long_calls = len(chapters)
    s_calls = max(0, int(short_count))
    return {
        "granularity": gran,
        "long_calls": long_calls,
        "short_calls": s_calls,
        "total_calls": long_calls + s_calls,
    }


async def _edge_tts_to_file(text: str, voice: str, out_mp3: Path) -> None:
    communicate = edge_tts.Communicate(text=text, voice=voice)
    await communicate.save(str(out_mp3))


def synthesize_edge_clip(text: str, out_wav: Path, voice: str = DEFAULT_EDGE_VOICE) -> float:
    """Synthesize a single clip with edge-tts and convert to 24kHz mono WAV."""
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    tmp_mp3 = out_wav.with_suffix(".mp3")
    asyncio.run(_edge_tts_to_file(text, voice, tmp_mp3))
    run_ffmpeg(["-i", str(tmp_mp3), "-ar", "24000", "-ac", "1", "-c:a", "pcm_s16le", str(out_wav)])
    tmp_mp3.unlink(missing_ok=True)
    return probe_duration(out_wav)


_TTS_QUOTA_UNTIL: dict[str, float] = {}
_TTS_QUOTA_COOLDOWN_SEC = 600.0
_WHISPER_MODEL: Any = None


def _is_tts_quota_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return any(m in msg for m in ("429", "too_many_requests", "resource_exhausted", "rate limit", "quota"))


def _synthesize_gemini_with_chain(
    text: str,
    style: str,
    voice: str,
    ctx: RunContext | None = None,
) -> tuple[bytes, str, list[str]]:
    """Call Gemini TTS degrading cleanly across the configured model chain."""
    models = get_tts_model_chain()
    now = time.monotonic()
    candidates = [m for m in models if _TTS_QUOTA_UNTIL.get(m, 0.0) <= now] or list(models)
    degraded: list[str] = []
    last_exc: Exception | None = None
    for idx, model_id in enumerate(candidates):
        try:
            wav_bytes = synthesize_tts(
                text=text,
                style=style,
                voice=voice,
                model=model_id,
                ctx=ctx,
            )
            return wav_bytes, model_id, degraded
        except JobCancelled:
            raise
        except Exception as exc:
            last_exc = exc
            degraded.append(f"{model_id}: {exc}")
            if _is_tts_quota_error(exc):
                _TTS_QUOTA_UNTIL[model_id] = time.monotonic() + _TTS_QUOTA_COOLDOWN_SEC
            if idx < len(candidates) - 1:
                logger.warning("TTS model '%s' failed (%s); degrading to '%s'.", model_id, exc, candidates[idx + 1])
    if last_exc:
        raise last_exc
    raise RuntimeError("No TTS models configured.")


def _read_wav_pcm16(path: Path) -> tuple[np.ndarray, int]:
    """Read a WAV file (converting via FFmpeg if non-PCM16/multi-channel) as mono float64 in [-1, 1]."""
    try:
        with wave.open(str(path), "rb") as wf:
            nch = wf.getnchannels()
            sw = wf.getsampwidth()
            sr = wf.getframerate()
            nframes = wf.getnframes()
            raw = wf.readframes(nframes)
        if sw == 2 and nch == 1:
            arr = np.frombuffer(raw, dtype=np.int16).astype(np.float64) / 32768.0
            return arr, sr
    except Exception:
        pass

    norm_tmp = path.with_suffix(".tmp_pcm.wav")
    run_ffmpeg(["-i", str(path), "-ar", "24000", "-ac", "1", "-c:a", "pcm_s16le", str(norm_tmp)])
    with wave.open(str(norm_tmp), "rb") as wf:
        sr = wf.getframerate()
        raw = wf.readframes(wf.getnframes())
    norm_tmp.unlink(missing_ok=True)
    arr = np.frombuffer(raw, dtype=np.int16).astype(np.float64) / 32768.0
    return arr, sr


def _write_wav_pcm16(path: Path, samples: np.ndarray, sample_rate: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    clipped = np.clip(samples, -1.0, 1.0)
    pcm = (clipped * 32767.0).round().astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(pcm.tobytes())


def find_lowest_energy_sample(
    samples: np.ndarray,
    target_idx: int,
    sample_rate: int,
    window_ms: float = ENERGY_SNAP_WINDOW_MS,
) -> int:
    """Snap a cut index to the lowest-RMS-energy 10 ms frame within +/- window_ms."""
    n = len(samples)
    if n <= 0:
        return 0
    clamped = max(0, min(n, int(target_idx)))
    win = int(round((window_ms / 1000.0) * sample_rate))
    frame_len = max(1, int(round(0.010 * sample_rate)))
    lo = max(0, clamped - win)
    hi = min(n, clamped + win)
    if hi - lo <= frame_len:
        return clamped

    best_idx = clamped
    best_energy = float("inf")
    step = max(1, frame_len // 2)
    for pos in range(lo, hi - frame_len + 1, step):
        seg = samples[pos : pos + frame_len]
        energy = float(np.mean(seg * seg))
        if energy < best_energy:
            best_energy = energy
            best_idx = pos + frame_len // 2
    return best_idx


def apply_edge_fades(
    samples: np.ndarray,
    sample_rate: int,
    fade_ms: float = EDGE_FADE_MS,
    fade_in: bool = True,
    fade_out: bool = True,
) -> np.ndarray:
    """Apply smooth 15-20 ms linear edge fades to prevent clicks at edit seams."""
    out = np.array(samples, dtype=np.float64, copy=True)
    n = len(out)
    if n == 0:
        return out
    fade_n = min(n // 2, max(1, int(round((fade_ms / 1000.0) * sample_rate))))
    if fade_n <= 0:
        return out
    if fade_in:
        out[:fade_n] *= np.linspace(0.0, 1.0, fade_n, dtype=np.float64)
    if fade_out:
        out[-fade_n:] *= np.linspace(1.0, 0.0, fade_n, dtype=np.float64)
    return out


def _trim_leading_silence(samples: np.ndarray, sample_rate: int, threshold_db: float = -45.0) -> np.ndarray:
    """Trim leading near-silence (used for Shorts to guarantee frame-1 speech with zero leading silence)."""
    if len(samples) == 0:
        return samples
    thresh = 10.0 ** (threshold_db / 20.0)
    idx = np.flatnonzero(np.abs(samples) > thresh)
    if len(idx) == 0:
        return samples
    start = max(0, int(idx[0]) - int(0.005 * sample_rate))
    return samples[start:]


def _norm_tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9']+", (text or "").lower())


def _load_wav_16k_float32(wav_path: Path) -> np.ndarray:
    """Decode WAV as 16 kHz mono float32 directly via wave/NumPy (bypasses PyAV open() metadata_errors bug)."""
    samples, sr = _read_wav_pcm16(wav_path)
    if len(samples) == 0:
        return np.zeros(0, dtype=np.float32)
    if sr != 16000 and len(samples) > 1:
        target_len = max(1, int(round(len(samples) * 16000.0 / float(sr))))
        x_old = np.linspace(0.0, 1.0, num=len(samples), endpoint=False)
        x_new = np.linspace(0.0, 1.0, num=target_len, endpoint=False)
        samples = np.interp(x_new, x_old, samples)
    return samples.astype(np.float32, copy=False)


def _transcribe_chapter_words(wav_path: Path) -> list[dict[str, Any]] | None:
    """Run local faster-whisper word-level transcription; return None cleanly if unavailable or failing."""
    global _WHISPER_MODEL
    try:
        from faster_whisper import WhisperModel  # type: ignore[import-not-found]
    except Exception:
        return None

    try:
        if _WHISPER_MODEL is None:
            _WHISPER_MODEL = WhisperModel("base", device="cpu", compute_type="int8")
        audio_16k = _load_wav_16k_float32(wav_path)
        segments, _ = _WHISPER_MODEL.transcribe(audio_16k, word_timestamps=True, vad_filter=False)
        words: list[dict[str, Any]] = []
        for seg in segments:
            for w in getattr(seg, "words", None) or []:
                tok = (getattr(w, "word", "") or "").strip()
                if not tok:
                    continue
                words.append(
                    {
                        "word": tok,
                        "start": float(getattr(w, "start", 0.0) or 0.0),
                        "end": float(getattr(w, "end", 0.0) or 0.0),
                        "prob": float(getattr(w, "probability", 0.9) or 0.9),
                    }
                )
        return words
    except Exception as exc:
        logger.warning("faster-whisper alignment failed on %s: %s", wav_path.name, exc)
        return None


def align_chapter_words_to_beats(
    whisper_words: list[dict[str, Any]],
    beats: list[Any],
    chapter_duration: float,
) -> dict[str, Any]:
    """Fuzzy-align Whisper words to beat spoken_text tokens and map back to display_text."""
    expected_tokens: list[str] = []
    beat_token_ranges: list[tuple[int, int]] = []
    for b in beats:
        toks = _norm_tokens(_beat_spoken_text(b))
        start_i = len(expected_tokens)
        expected_tokens.extend(toks)
        beat_token_ranges.append((start_i, len(expected_tokens)))

    whisper_tokens = [_norm_tokens(w.get("word", "")) for w in whisper_words]
    flat_w_tokens: list[str] = []
    flat_w_meta: list[dict[str, Any]] = []
    for w_meta, toks in zip(whisper_words, whisper_tokens):
        for t in toks:
            flat_w_tokens.append(t)
            flat_w_meta.append(w_meta)

    expected_count = max(1, len(expected_tokens))
    coverage = len(flat_w_tokens) / expected_count

    if not flat_w_tokens or not expected_tokens:
        return {
            "coverage": 0.0,
            "confidence": 0.0,
            "beats": [],
        }

    sm = difflib.SequenceMatcher(None, expected_tokens, flat_w_tokens, autojunk=False)
    exp_to_w: dict[int, int] = {}
    for block in sm.get_matching_blocks():
        for offset in range(block.size):
            exp_to_w[block.a + offset] = block.b + offset

    aligned_beats: list[dict[str, Any]] = []
    cursor = 0.0
    conf_scores: list[float] = []
    for b_idx, (b, (lo, hi)) in enumerate(zip(beats, beat_token_ranges)):
        span_len = max(1, hi - lo)
        matched_w_indices = [exp_to_w[i] for i in range(lo, hi) if i in exp_to_w]
        match_ratio = len(matched_w_indices) / span_len

        if matched_w_indices:
            w_first = flat_w_meta[min(matched_w_indices)]
            w_last = flat_w_meta[max(matched_w_indices)]
            b_start = max(cursor, float(w_first.get("start", cursor)))
            b_end = max(b_start + 0.05, float(w_last.get("end", b_start + 0.2)))
            avg_prob = sum(float(flat_w_meta[wi].get("prob", 0.85)) for wi in matched_w_indices) / len(matched_w_indices)
            b_conf = round(0.65 * match_ratio + 0.35 * avg_prob, 3)
        else:
            # Interpolate missing span proportionally inside remaining duration
            rem_beats = len(beats) - b_idx
            rem_dur = max(0.1, chapter_duration - cursor)
            b_start = cursor
            b_end = cursor + (rem_dur / max(1, rem_beats))
            b_conf = 0.0

        b_end = min(chapter_duration, b_end)
        if b_idx == len(beats) - 1:
            b_end = max(b_end, chapter_duration)
        cursor = b_end
        conf_scores.append(b_conf)

        disp_tokens = _beat_display_text(b).split()
        aligned_beats.append(
            {
                "beat_id": b.beat_id,
                "raw_start_sec": round(b_start, 4),
                "raw_end_sec": round(b_end, 4),
                "confidence": b_conf,
                "match_ratio": round(match_ratio, 3),
                "display_token_count": len(disp_tokens),
            }
        )

    overall_conf = round(sum(conf_scores) / max(1, len(conf_scores)), 3)
    return {
        "coverage": round(coverage, 4),
        "confidence": overall_conf,
        "beats": aligned_beats,
    }


def _proportional_beat_spans(beats: list[Any], chapter_duration: float) -> list[dict[str, Any]]:
    total_words = sum(max(1, len(_beat_spoken_text(b).split())) for b in beats)
    cursor = 0.0
    spans: list[dict[str, Any]] = []
    for idx, b in enumerate(beats):
        w = max(1, len(_beat_spoken_text(b).split()))
        dur = chapter_duration * (w / total_words)
        end = chapter_duration if idx == len(beats) - 1 else cursor + dur
        spans.append(
            {
                "beat_id": b.beat_id,
                "raw_start_sec": round(cursor, 4),
                "raw_end_sec": round(end, 4),
                "confidence": 0.0,
                "match_ratio": 0.0,
                "display_token_count": len(_beat_display_text(b).split()),
            }
        )
        cursor = end
    return spans


def slice_and_pad_chapter_audio(
    samples: np.ndarray,
    sample_rate: int,
    beat_spans: list[dict[str, Any]],
    inter_scene_ms: float = INTER_SCENE_SILENCE_MS,
) -> tuple[np.ndarray, list[dict[str, float]]]:
    """Split a chapter WAV at lowest-energy +-80 ms points, apply 18 ms fades, and insert 400 ms inter-scene silence."""
    if len(beat_spans) <= 1:
        faded = apply_edge_fades(samples, sample_rate, fade_ms=EDGE_FADE_MS)
        dur = len(faded) / float(sample_rate)
        return faded, [{"start_sec": 0.0, "end_sec": dur, "duration_sec": dur}]

    cut_indices: list[int] = [0]
    for span in beat_spans[:-1]:
        target = int(round(float(span["raw_end_sec"]) * sample_rate))
        target = max(cut_indices[-1] + int(0.05 * sample_rate), min(len(samples) - int(0.05 * sample_rate), target))
        snapped = find_lowest_energy_sample(samples, target, sample_rate, window_ms=ENERGY_SNAP_WINDOW_MS)
        snapped = max(cut_indices[-1] + 1, min(len(samples) - 1, snapped))
        cut_indices.append(snapped)
    cut_indices.append(len(samples))

    silence = np.zeros(int(round((inter_scene_ms / 1000.0) * sample_rate)), dtype=np.float64)
    pieces: list[np.ndarray] = []
    rel_timings: list[dict[str, float]] = []
    sample_cursor = 0

    for idx in range(len(beat_spans)):
        seg = samples[cut_indices[idx] : cut_indices[idx + 1]]
        seg_faded = apply_edge_fades(seg, sample_rate, fade_ms=EDGE_FADE_MS, fade_in=True, fade_out=True)
        seg_dur = len(seg_faded) / float(sample_rate)
        s_sec = sample_cursor / float(sample_rate)
        e_sec = s_sec + seg_dur
        pieces.append(seg_faded)
        rel_timings.append({"start_sec": s_sec, "end_sec": e_sec, "duration_sec": seg_dur})
        sample_cursor += len(seg_faded)
        if idx < len(beat_spans) - 1 and len(silence) > 0:
            pieces.append(silence)
            sample_cursor += len(silence)

    combined = np.concatenate(pieces) if pieces else samples
    return combined, rel_timings


def match_segment_gains_and_check_seams(
    wav_paths: list[Path],
    rms_delta_warn_db: float = SEAM_RMS_WARN_DELTA_DB,
) -> dict[str, Any]:
    """Measure per-segment RMS, warn on large adjacent RMS deltas, and gently gain-match seams."""
    if not wav_paths:
        return {"rms_db": [], "warnings": [], "gain_adjustments_db": []}

    arrays: list[np.ndarray] = []
    rates: list[int] = []
    rms_dbs: list[float] = []
    for p in wav_paths:
        arr, sr = _read_wav_pcm16(p)
        arrays.append(arr)
        rates.append(sr)
        rms = float(np.sqrt(np.mean(arr * arr))) if len(arr) else 0.0
        db = 20.0 * math.log10(max(rms, 1e-6))
        rms_dbs.append(round(db, 2))

    warnings: list[str] = []
    for idx in range(1, len(rms_dbs)):
        delta = abs(rms_dbs[idx] - rms_dbs[idx - 1])
        if delta > rms_delta_warn_db:
            msg = (
                f"Seam RMS delta {delta:.2f} dB between {wav_paths[idx - 1].name} ({rms_dbs[idx - 1]:.2f} dBFS) "
                f"and {wav_paths[idx].name} ({rms_dbs[idx]:.2f} dBFS) exceeds {rms_delta_warn_db:.1f} dB."
            )
            logger.warning(msg)
            warnings.append(msg)

    target_db = float(np.median(rms_dbs))
    adjustments: list[float] = []
    for p, arr, sr, db in zip(wav_paths, arrays, rates, rms_dbs):
        delta_db = max(-3.0, min(3.0, target_db - db))
        adjustments.append(round(delta_db, 2))
        if abs(delta_db) >= 0.25 and len(arr) > 0:
            gain = 10.0 ** (delta_db / 20.0)
            matched = np.clip(arr * gain, -0.99, 0.99)
            _write_wav_pcm16(p, matched, sr)

    return {
        "rms_db": rms_dbs,
        "warnings": warnings,
        "gain_adjustments_db": adjustments,
    }


def _parse_loudnorm_stats(stderr: str) -> dict[str, str]:
    """Extract measured loudnorm JSON block from FFmpeg stderr."""
    matches = re.findall(r"\{[^{}]*\"input_i\"[^{}]*\}", stderr, flags=re.DOTALL)
    if not matches:
        raise RuntimeError("Could not parse FFmpeg loudnorm measurement JSON from stderr.")
    data = json.loads(matches[-1])
    return {k: str(v) for k, v in data.items()}


def polish_narration_audio(
    in_wav: Path,
    out_wav: Path,
    ctx: RunContext | None = None,
) -> dict[str, Any]:
    """Apply studio EQ/compression + two-pass loudnorm (-14 LUFS, linear=true) at 48 kHz."""
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    pass1_filter = f"{_STUDIO_EQ_COMP_FILTER},loudnorm=I=-14:TP=-1.5:LRA=9:print_format=json"
    _, stderr1 = run_ffmpeg_capture(
        ["-nostats", "-i", str(in_wav), "-af", pass1_filter, "-f", "null", "-"],
        ctx=ctx,
        loglevel="info",
    )
    measured = _parse_loudnorm_stats(stderr1)

    tmp_out = out_wav.with_suffix(".polish_tmp.wav")
    try:
        finite_input = math.isfinite(float(measured["input_i"]))
    except Exception:
        finite_input = False

    if finite_input:
        pass2_filter = (
            f"{_STUDIO_EQ_COMP_FILTER},"
            "loudnorm=I=-14:TP=-1.5:LRA=9:"
            f"measured_I={measured['input_i']}:"
            f"measured_LRA={measured['input_lra']}:"
            f"measured_TP={measured['input_tp']}:"
            f"measured_thresh={measured['input_thresh']}:"
            f"offset={measured['target_offset']}:"
            "linear=true"
        )
        run_ffmpeg(
            ["-i", str(in_wav), "-af", pass2_filter, "-ar", "48000", "-ac", "1", "-c:a", "pcm_s16le", str(tmp_out)],
            ctx=ctx,
        )
    else:
        # All-zero/silent test fixture: resample cleanly to 48 kHz without failing loudnorm pass 2
        run_ffmpeg(
            ["-i", str(in_wav), "-ar", "48000", "-ac", "1", "-c:a", "pcm_s16le", str(tmp_out)],
            ctx=ctx,
        )
    tmp_out.replace(out_wav)
    return {
        "sample_rate": 48000,
        "target_i": -14.0,
        "target_tp": -1.5,
        "target_lra": 9.0,
        "linear": finite_input,
        "measured_input_i": measured["input_i"],
        "measured_input_tp": measured["input_tp"],
        "measured_input_lra": measured["input_lra"],
        "target_offset": measured["target_offset"],
    }


def _concat_wavs(wav_paths: list[Path], out_wav: Path) -> float:
    list_file = out_wav.parent / "_concat_list.txt"
    lines = [f"file '{p.resolve().as_posix()}'" for p in wav_paths]
    list_file.write_text("\n".join(lines), encoding="utf-8")
    run_ffmpeg(
        [
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(list_file),
            "-ar",
            "24000",
            "-ac",
            "1",
            "-c:a",
            "pcm_s16le",
            str(out_wav),
        ]
    )
    list_file.unlink(missing_ok=True)
    return probe_duration(out_wav)


def _format_srt_ts(seconds: float) -> str:
    ms_total = max(0, int(round(seconds * 1000)))
    hrs, rem = divmod(ms_total, 3600_000)
    mins, rem = divmod(rem, 60_000)
    secs, ms = divmod(rem, 1000)
    return f"{hrs:02d}:{mins:02d}:{secs:02d},{ms:03d}"


def _write_srt(entries: list[tuple[float, float, str]], out_path: Path) -> None:
    lines: list[str] = []
    for _idx, (start, end, text) in enumerate(entries, start=1):
        words = text.split()
        if not words:
            continue
        chunks = [" ".join(words[i : i + 12]) for i in range(0, len(words), 12)]
        dur = max(0.2, end - start)
        step = dur / len(chunks)
        for c_idx, chunk in enumerate(chunks):
            c_start = start + c_idx * step
            c_end = start + (c_idx + 1) * step
            lines.append(f"{len(lines) // 4 + 1}")
            lines.append(f"{_format_srt_ts(c_start)} --> {_format_srt_ts(c_end)}")
            lines.append(chunk)
            lines.append("")
    numbered: list[str] = []
    n = 1
    for i in range(0, len(lines), 4):
        numbered.extend([str(n), lines[i + 1], lines[i + 2], ""])
        n += 1
    out_path.write_text("\n".join(numbered), encoding="utf-8")


def generate_voiceover(
    slug: str,
    provider: str = "gemini",
    voice: str | None = None,
    tts_granularity: str | None = None,
    is_short: bool = False,
    polish_audio: bool = True,
    ctx: RunContext | None = None,
) -> dict[str, Any]:
    """Generate TTS audio, Whisper-aligned beat_timings.json, click-free padding, studio polish, and SRT files."""
    run_ctx = ctx or NOOP_CTX
    run_ctx.progress(5, "Loading script for voiceover synthesis...")
    script = _load_active_script(slug)
    granularity = get_tts_granularity(tts_granularity)
    quota_est = estimate_tts_requests(script, granularity=granularity, short_count=0 if is_short else 3)
    print(
        f"[TTS] Estimated requests ({granularity}): "
        f"{quota_est['long_calls']} long + {quota_est['short_calls']} Short = {quota_est['total_calls']} total"
    )

    audio_dir = project_dir(slug) / "04_audio"
    chunks_dir = audio_dir / "chunks"
    chunks_dir.mkdir(parents=True, exist_ok=True)

    used_provider = provider
    chosen_voice = (voice or DEFAULT_GEMINI_VOICE) if provider == "gemini" else (voice if (voice and "-" in voice) else DEFAULT_EDGE_VOICE)
    beat_timings: list[dict[str, Any]] = []
    chunk_wavs: list[Path] = []
    tts_log: dict[str, Any] = {
        "granularity": granularity,
        "estimated_requests": quota_est,
        "coverage_retries": [],
        "model_degradations": [],
        "alignment_fallbacks": [],
    }
    alignment_modes_used: list[str] = []

    if provider == "gemini":
        chapters: OrderedDict[str, list[Any]] = OrderedDict()
        if granularity == "scene":
            for b in script.beats:
                chapters[f"{b.beat_id} · {_beat_chapter_key(b)}"] = [b]
        else:
            for b in script.beats:
                chapters.setdefault(_beat_chapter_key(b), []).append(b)

        try:
            cursor = 0.0
            total_ch = max(1, len(chapters))
            for ch_idx, (chapter_name, beats) in enumerate(chapters.items(), start=1):
                run_ctx.check_cancelled()
                pct = 10 + (65.0 * (ch_idx - 1) / total_ch)
                run_ctx.progress(pct, f"Synthesizing Gemini TTS unit {ch_idx}/{total_ch}...")
                chapter_spoken = " ".join(_beat_spoken_text(b) for b in beats)
                style_key, style_prefix = resolve_voice_style(beats[0])
                wav_path = chunks_dir / f"chapter_{ch_idx:02d}.wav"

                wav_bytes, model_used, degraded = _synthesize_gemini_with_chain(
                    text=chapter_spoken,
                    style=style_prefix,
                    voice=chosen_voice,
                    ctx=run_ctx,
                )
                if degraded:
                    tts_log["model_degradations"].extend(degraded)
                wav_path.write_bytes(wav_bytes)
                samples, sr = _read_wav_pcm16(wav_path)
                if is_short and ch_idx == 1:
                    samples = _trim_leading_silence(samples, sr)
                _write_wav_pcm16(wav_path, samples, sr)

                ch_dur = len(samples) / float(sr)
                whisper_words = _transcribe_chapter_words(wav_path)
                align_res: dict[str, Any] | None = None
                if whisper_words is not None:
                    align_res = align_chapter_words_to_beats(whisper_words, beats, ch_dur)
                    if align_res["coverage"] < MIN_WHISPER_COVERAGE:
                        initial_cov = align_res["coverage"]
                        retry_bytes, retry_model, retry_deg = _synthesize_gemini_with_chain(
                            text=chapter_spoken,
                            style=style_prefix,
                            voice=chosen_voice,
                            ctx=run_ctx,
                        )
                        if retry_deg:
                            tts_log["model_degradations"].extend(retry_deg)
                        wav_path.write_bytes(retry_bytes)
                        samples, sr = _read_wav_pcm16(wav_path)
                        if is_short and ch_idx == 1:
                            samples = _trim_leading_silence(samples, sr)
                        _write_wav_pcm16(wav_path, samples, sr)
                        ch_dur = len(samples) / float(sr)
                        whisper_words_retry = _transcribe_chapter_words(wav_path)
                        retry_cov = 0.0
                        if whisper_words_retry is not None:
                            align_res = align_chapter_words_to_beats(whisper_words_retry, beats, ch_dur)
                            retry_cov = align_res["coverage"]
                        tts_log["coverage_retries"].append(
                            {
                                "unit": chapter_name,
                                "model": retry_model,
                                "initial_coverage": initial_cov,
                                "retry_coverage": retry_cov,
                            }
                        )

                fallback_reason: str | None = None
                if whisper_words is None:
                    fallback_reason = "faster_whisper_unavailable"
                elif align_res is None or align_res["confidence"] < MIN_ALIGNMENT_CONFIDENCE:
                    fallback_reason = (
                        f"low_alignment_confidence ({align_res['confidence'] if align_res else 0.0:.3f} < {MIN_ALIGNMENT_CONFIDENCE})"
                    )

                if fallback_reason is None and align_res is not None:
                    spans = align_res["beats"]
                    unit_mode = "whisper_aligned"
                else:
                    spans = _proportional_beat_spans(beats, ch_dur)
                    unit_mode = "proportional_fallback"
                    tts_log["alignment_fallbacks"].append({"unit": chapter_name, "reason": fallback_reason})
                alignment_modes_used.append(unit_mode)

                padded_samples, rel_timings = slice_and_pad_chapter_audio(
                    samples,
                    sr,
                    spans,
                    inter_scene_ms=INTER_SCENE_SILENCE_MS,
                )

                # Prepend 800 ms padding before chapter cards (chapters 2..N), NEVER for Shorts
                leading_pad_sec = 0.0
                if not is_short and ch_idx > 1:
                    prev_ch_key = _beat_chapter_key(chapters[list(chapters.keys())[ch_idx - 2]][0])
                    curr_ch_key = _beat_chapter_key(beats[0])
                    if curr_ch_key != prev_ch_key:
                        pad_n = int(round((CHAPTER_CARD_SILENCE_MS / 1000.0) * sr))
                        padded_samples = np.concatenate([np.zeros(pad_n, dtype=np.float64), padded_samples])
                        leading_pad_sec = pad_n / float(sr)

                _write_wav_pcm16(wav_path, padded_samples, sr)
                chunk_wavs.append(wav_path)

                for b, span, rel in zip(beats, spans, rel_timings):
                    b_start = cursor + leading_pad_sec + rel["start_sec"]
                    b_end = cursor + leading_pad_sec + rel["end_sec"]
                    b_dur = rel["duration_sec"]
                    disp_txt = _beat_display_text(b)
                    beat_timings.append(
                        {
                            "beat_id": b.beat_id,
                            "chapter": _beat_chapter_key(b),
                            "voice_style": style_key,
                            "model_used": model_used,
                            "start_sec": round(b_start, 3),
                            "end_sec": round(b_end, 3),
                            "duration_sec": round(b_dur, 3),
                            "asset_type": b.asset_type,
                            "is_short_highlight": b.is_short_highlight,
                            "narration": disp_txt,
                            "spoken_text": _beat_spoken_text(b),
                            "display_text": disp_txt,
                            "alignment_mode": unit_mode,
                            "alignment_confidence": span.get("confidence", 0.0),
                            "fallback_reason": fallback_reason,
                        }
                    )
                cursor += len(padded_samples) / float(sr)
        except JobCancelled:
            raise
        except Exception as exc:
            logger.warning("Gemini TTS failed across chain (%s) — falling back to Edge TTS.", exc)
            run_ctx.progress(15, "Gemini TTS unavailable — switching to free Edge TTS...")
            used_provider = "edge"
            tts_log["model_degradations"].append(f"edge_fallback: {exc}")
            beat_timings.clear()
            chunk_wavs.clear()
            alignment_modes_used.clear()

    if used_provider == "edge":
        chosen_voice = voice if (voice and "-" in voice) else DEFAULT_EDGE_VOICE
        cursor = 0.0
        total_b = max(1, len(script.beats))
        prev_ch = ""
        for idx, b in enumerate(script.beats, start=1):
            run_ctx.check_cancelled()
            pct = 15 + (65.0 * (idx - 1) / total_b)
            run_ctx.progress(pct, f"Synthesizing Edge TTS beat {idx}/{total_b} ({b.beat_id})...")
            wav_path = chunks_dir / f"{b.beat_id}.wav"
            spoken = _beat_spoken_text(b)
            synthesize_edge_clip(spoken, wav_path, voice=chosen_voice)
            samples, sr = _read_wav_pcm16(wav_path)
            if is_short and idx == 1:
                samples = _trim_leading_silence(samples, sr)
            samples = apply_edge_fades(samples, sr, fade_ms=EDGE_FADE_MS)
            ch_key = _beat_chapter_key(b)
            lead_pad_sec = 0.0
            if not is_short and idx > 1:
                pad_ms = CHAPTER_CARD_SILENCE_MS if ch_key != prev_ch else INTER_SCENE_SILENCE_MS
                pad_n = int(round((pad_ms / 1000.0) * sr))
                samples = np.concatenate([np.zeros(pad_n, dtype=np.float64), samples])
                lead_pad_sec = pad_n / float(sr)
            prev_ch = ch_key
            _write_wav_pcm16(wav_path, samples, sr)
            dur = len(samples) / float(sr)
            spoken_dur = max(0.05, dur - lead_pad_sec)
            chunk_wavs.append(wav_path)
            disp_txt = _beat_display_text(b)
            style_key, _ = resolve_voice_style(b)
            beat_timings.append(
                {
                    "beat_id": b.beat_id,
                    "chapter": ch_key,
                    "voice_style": style_key,
                    "start_sec": round(cursor + lead_pad_sec, 3),
                    "end_sec": round(cursor + dur, 3),
                    "duration_sec": round(spoken_dur, 3),
                    "asset_type": b.asset_type,
                    "is_short_highlight": b.is_short_highlight,
                    "narration": disp_txt,
                    "spoken_text": spoken,
                    "display_text": disp_txt,
                    "alignment_mode": "edge_per_beat",
                    "alignment_confidence": 1.0,
                    "fallback_reason": None,
                }
            )
            cursor += dur
            alignment_modes_used.append("edge_per_beat")

    run_ctx.progress(82, "Checking seam RMS levels & stitching master WAV...")
    seam_report = match_segment_gains_and_check_seams(chunk_wavs)
    tts_log["seam_report"] = seam_report

    narration_wav = audio_dir / "narration.wav"
    raw_master_wav = audio_dir / "narration_raw.wav"
    total_duration = _concat_wavs(chunk_wavs, raw_master_wav)

    polish_stats: dict[str, Any] = {}
    if polish_audio:
        run_ctx.progress(90, "Applying FFmpeg EQ, compression, and two-pass -14 LUFS loudnorm (48 kHz)...")
        polish_stats = polish_narration_audio(raw_master_wav, narration_wav, ctx=run_ctx)
        raw_master_wav.unlink(missing_ok=True)
        total_duration = probe_duration(narration_wav)
    else:
        raw_master_wav.replace(narration_wav)

    overall_align_mode = (
        "whisper_aligned"
        if alignment_modes_used and all(m == "whisper_aligned" for m in alignment_modes_used)
        else (alignment_modes_used[0] if len(set(alignment_modes_used)) == 1 else "mixed")
    )

    timings_payload = {
        "slug": slug,
        "provider": used_provider,
        "voice": chosen_voice,
        "tts_granularity": granularity,
        "alignment_mode": overall_align_mode,
        "alignment_fallbacks": tts_log["alignment_fallbacks"],
        "coverage_retries": tts_log["coverage_retries"],
        "seam_warnings": seam_report.get("warnings", []),
        "polish": polish_stats,
        "total_duration_sec": round(total_duration, 3),
        "beats": beat_timings,
    }
    (audio_dir / "beat_timings.json").write_text(
        json.dumps(timings_payload, indent=2), encoding="utf-8"
    )

    _write_srt(
        [(b["start_sec"], b["end_sec"], b["display_text"]) for b in beat_timings],
        audio_dir / "subtitles.srt",
    )

    short_beats = [b for b in beat_timings if b["is_short_highlight"]]
    if not short_beats:
        short_beats = beat_timings[:4]
    short_entries: list[tuple[float, float, str]] = []
    s_cursor = 0.0
    for b in short_beats:
        d = b["duration_sec"]
        short_entries.append((s_cursor, s_cursor + d, b["display_text"]))
        s_cursor += d
    _write_srt(short_entries, audio_dir / "short_subtitles.srt")

    tts_log["polish"] = polish_stats
    tts_log["alignment_mode"] = overall_align_mode
    update_project_section(slug, "tts_log", tts_log)
    update_project_state(
        slug,
        "tts",
        "done",
        {
            "provider": used_provider,
            "voice": chosen_voice,
            "tts_granularity": granularity,
            "alignment_mode": overall_align_mode,
            "total_duration_sec": round(total_duration, 3),
        },
    )
    run_ctx.progress(100, f"Voiceover complete ({used_provider}, {round(total_duration, 1)}s)")
    return timings_payload
