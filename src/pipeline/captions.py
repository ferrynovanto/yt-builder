"""TikTok-style word-level captions: word timings (ASR-aligned or estimated) grouped into short pop-in pages."""

from __future__ import annotations

import difflib
import json
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

_PUNCT_END = re.compile(r"[.!?]$")
_PUNCT_SOFT = re.compile(r"[,;:]$")


def _norm_token(tok: str) -> str:
    return re.sub(r"[^a-z0-9']", "", tok.lower())


def _syllables(word: str) -> int:
    w = re.sub(r"[^a-z]", "", word.lower())
    if not w:
        return 1
    groups = re.findall(r"[aeiouy]+", w)
    n = len(groups)
    if w.endswith("e") and n > 1 and not w.endswith(("le", "ee")):
        n -= 1
    return max(1, n)


def estimate_word_timings(beats: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Deterministic fallback: spread each beat's words by syllable weight plus punctuation pauses."""
    out: list[dict[str, Any]] = []
    for b in beats:
        words = (b.get("narration") or "").split()
        if not words:
            continue
        start = float(b["start_sec"])
        dur = max(0.2, float(b["duration_sec"]))
        weights: list[float] = []
        for w in words:
            wt = 0.55 + _syllables(w)
            if _PUNCT_END.search(w):
                wt += 1.6
            elif _PUNCT_SOFT.search(w):
                wt += 0.7
            weights.append(wt)
        total = sum(weights)
        cur = start
        for w, wt in zip(words, weights):
            span = dur * (wt / total)
            out.append({"text": w, "start": round(cur, 3), "end": round(cur + span, 3)})
            cur += span
    return out


def align_script_words_to_asr(
    script_words: list[str],
    asr_words: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Map script words (correct spelling/punctuation) onto ASR word timestamps via sequence matching."""
    n = len(script_words)
    if n == 0:
        return []
    s_norm = [_norm_token(w) for w in script_words]
    a_norm = [_norm_token(str(a.get("text", ""))) for a in asr_words]
    starts: list[float | None] = [None] * n
    ends: list[float | None] = [None] * n
    sm = difflib.SequenceMatcher(a=s_norm, b=a_norm, autojunk=False)
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            for k in range(i2 - i1):
                starts[i1 + k] = float(asr_words[j1 + k]["start"])
                ends[i1 + k] = float(asr_words[j1 + k]["end"])
        elif tag == "replace" and (i2 - i1) == (j2 - j1):
            for k in range(i2 - i1):
                starts[i1 + k] = float(asr_words[j1 + k]["start"])
                ends[i1 + k] = float(asr_words[j1 + k]["end"])

    # Interpolate any unmatched stretches between known anchors
    last_known_end = float(asr_words[0]["start"]) if asr_words else 0.0
    i = 0
    while i < n:
        if starts[i] is not None:
            last_known_end = float(ends[i])  # type: ignore[arg-type]
            i += 1
            continue
        j = i
        while j < n and starts[j] is None:
            j += 1
        next_start = float(starts[j]) if j < n else (float(asr_words[-1]["end"]) if asr_words else last_known_end + 0.3 * (j - i))
        gap = max(0.05 * (j - i), next_start - last_known_end)
        step = gap / (j - i)
        for k in range(i, j):
            starts[k] = last_known_end + (k - i) * step
            ends[k] = last_known_end + (k - i + 1) * step
        last_known_end = float(ends[j - 1])  # type: ignore[arg-type]
        i = j

    return [
        {"text": script_words[k], "start": round(float(starts[k]), 3), "end": round(float(ends[k]), 3)}  # type: ignore[arg-type]
        for k in range(n)
    ]


def group_tiktok_pages(
    words: list[dict[str, Any]],
    max_words: int = 3,
    max_chars: int = 20,
    max_page_sec: float = 1.6,
) -> list[dict[str, Any]]:
    """Group words into punchy 1-3 word pages (break on sentence/clause punctuation and long pauses)."""
    pages: list[dict[str, Any]] = []
    cur: list[dict[str, Any]] = []

    def flush() -> None:
        nonlocal cur
        if cur:
            pages.append(
                {
                    "start": cur[0]["start"],
                    "end": cur[-1]["end"],
                    "words": [dict(w) for w in cur],
                }
            )
            cur = []

    for w in words:
        if cur:
            joined_len = len(" ".join(x["text"] for x in cur)) + 1 + len(w["text"])
            pause = w["start"] - cur[-1]["end"]
            if (
                len(cur) >= max_words
                or joined_len > max_chars
                or pause > 0.45
                or (w["end"] - cur[0]["start"]) > max_page_sec
                or _PUNCT_END.search(cur[-1]["text"])
                or _PUNCT_SOFT.search(cur[-1]["text"])
            ):
                flush()
        cur.append(w)
    flush()

    # Bridge small gaps so a page stays visible until the next page appears (no flicker)
    for idx in range(len(pages) - 1):
        gap = pages[idx + 1]["start"] - pages[idx]["end"]
        if 0 < gap <= 0.35:
            pages[idx]["end"] = round(pages[idx]["end"] + gap, 3)
    return pages


def slice_pages(
    pages: list[dict[str, Any]],
    window_start: float,
    window_dur: float,
) -> list[dict[str, Any]]:
    """Return pages overlapping [window_start, window_start+window_dur], re-based to window time 0."""
    win_end = window_start + window_dur
    out: list[dict[str, Any]] = []
    for p in pages:
        if p["end"] <= window_start or p["start"] >= win_end:
            continue
        out.append(
            {
                "start": round(max(0.0, p["start"] - window_start), 3),
                "end": round(min(window_dur, p["end"] - window_start), 3),
                "words": [
                    {
                        "text": w["text"],
                        "start": round(w["start"] - window_start, 3),
                        "end": round(w["end"] - window_start, 3),
                    }
                    for w in p["words"]
                ],
            }
        )
    return out


def transcribe_narration_words(narration_wav: Path, out_json: Path, timeout_sec: int = 1800) -> list[dict[str, Any]]:
    """Run local on-device Parakeet via HyperFrames to get word-level timestamps (0 tokens, 0 credits)."""
    npx = shutil.which("npx") or shutil.which("npx.cmd") or "npx"
    res = subprocess.run(
        [npx, "--yes", "hyperframes", "transcribe", str(narration_wav), "--engine", "parakeet", "--json"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout_sec,
        check=False,
    )
    if res.returncode != 0:
        tail = "\n".join((res.stdout + "\n" + res.stderr).splitlines()[-15:])
        raise RuntimeError(f"hyperframes transcribe failed (code {res.returncode}):\n{tail}")
    words = _extract_words_from_cli_json(res.stdout)
    side_transcript = narration_wav.parent / "transcript.json"
    if side_transcript.exists() and side_transcript.resolve() != out_json.resolve():
        side_transcript.unlink(missing_ok=True)
    if not words:
        raise RuntimeError("hyperframes transcribe returned no word timestamps.")
    out_json.write_text(json.dumps({"engine": "parakeet", "words": words}, indent=2), encoding="utf-8")
    return words


def _extract_words_from_cli_json(stdout: str) -> list[dict[str, Any]]:
    """Parse HyperFrames NDJSON progress+words stream or standalone JSON/file into [{text, start, end}]."""
    raw_items: list[Any] = []
    transcript_path: str | None = None

    for line in stdout.splitlines():
        s = line.strip()
        if not (s.startswith("{") or s.startswith("[")):
            continue
        try:
            obj = json.loads(s)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            if obj.get("type") == "words" and isinstance(obj.get("words"), list):
                raw_items.extend(obj["words"])
            elif isinstance(obj.get("words"), list):
                raw_items.extend(obj["words"])
            elif isinstance(obj.get("segments"), list):
                for seg in obj["segments"]:
                    if isinstance(seg, dict) and isinstance(seg.get("words"), list):
                        raw_items.extend(seg["words"])
            if obj.get("transcriptPath"):
                transcript_path = str(obj["transcriptPath"])
        elif isinstance(obj, list):
            raw_items.extend(obj)

    if not raw_items and transcript_path and Path(transcript_path).exists():
        try:
            file_data = json.loads(Path(transcript_path).read_text(encoding="utf-8"))
            if isinstance(file_data, dict):
                raw_items.extend(file_data.get("words") or [])
            elif isinstance(file_data, list):
                raw_items.extend(file_data)
        except Exception:
            pass

    if not raw_items:
        start = stdout.find("{")
        start_arr = stdout.find("[")
        if start < 0 or (0 <= start_arr < start):
            start = start_arr
        if start >= 0:
            end = max(stdout.rfind("}"), stdout.rfind("]"))
            try:
                data = json.loads(stdout[start : end + 1])
                if isinstance(data, dict):
                    raw_items = data.get("words") or data.get("segments") or data.get("transcript") or []
                    if raw_items and isinstance(raw_items[0], dict) and "words" in raw_items[0]:
                        raw_items = [w for seg in raw_items for w in seg.get("words", [])]
                elif isinstance(data, list):
                    raw_items = data
            except json.JSONDecodeError:
                raw_items = []

    words: list[dict[str, Any]] = []
    for w in raw_items:
        if not isinstance(w, dict):
            continue
        text = str(w.get("text") or w.get("word") or "").strip()
        s = w.get("start", w.get("start_time"))
        e = w.get("end", w.get("end_time"))
        if text and s is not None and e is not None:
            words.append({"text": text, "start": float(s), "end": float(e)})
    return words


def load_caption_pages(
    audio_dir: Path,
    beats: list[dict[str, Any]],
    max_words: int = 3,
    auto_transcribe: bool = False,
    wav_filename: str = "narration.wav",
) -> list[dict[str, Any]]:
    """Return TikTok-style caption pages using cached or freshly transcribed ASR timings, else estimates."""
    script_words_by_beat = [(b, (b.get("narration") or "").split()) for b in beats]
    all_script_words = [w for _, ws in script_words_by_beat for w in ws]
    cache = audio_dir / "word_timings.json"
    wav_path = audio_dir / wav_filename
    if not cache.exists() and auto_transcribe and wav_path.exists():
        try:
            transcribe_narration_words(wav_path, cache)
        except Exception:
            pass
    if cache.exists():
        try:
            asr = json.loads(cache.read_text(encoding="utf-8")).get("words") or []
        except json.JSONDecodeError:
            asr = []
        if asr:
            aligned = align_script_words_to_asr(all_script_words, asr)
            return group_tiktok_pages(aligned, max_words=max_words)
    return group_tiktok_pages(estimate_word_timings(beats), max_words=max_words)


def _hex_to_ass_color(hex_color: str, fallback: str) -> str:
    h = (hex_color or "").strip().lstrip("#")
    if len(h) == 6 and all(c in "0123456789abcdefABCDEF" for c in h):
        r, g, b = h[0:2], h[2:4], h[4:6]
        return f"&H00{b.upper()}{g.upper()}{r.upper()}"
    return fallback


def _fmt_ass_time(seconds: float) -> str:
    cs_total = max(0, int(round(seconds * 100)))
    h, rem = divmod(cs_total, 360000)
    m, rem = divmod(rem, 6000)
    s, cs = divmod(rem, 100)
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def build_tiktok_ass(
    pages: list[dict[str, Any]],
    width: int,
    height: int,
    palette: dict[str, str] | None = None,
) -> str:
    """Build an ASS v4.00+ subtitle script with centered wrapping words and active-word highlight."""
    pal = palette or {}
    cream_ass = _hex_to_ass_color(pal.get("cream_paper", ""), "&H00E6EFF5")
    mustard_ass = _hex_to_ass_color(pal.get("mustard_gold", ""), "&H0041A4D9")
    charcoal_ass = _hex_to_ass_color(pal.get("charcoal_ink", ""), "&H00232323")

    if height > width:
        font_px, outline_px, shadow_px = 76, 8, 3
        margin_lr, margin_v = 64, 280
    else:
        font_px, outline_px, shadow_px = 70, 6, 3
        margin_lr, margin_v = 140, 74

    lines = [
        "[Script Info]",
        "ScriptType: v4.00+",
        f"PlayResX: {width}",
        f"PlayResY: {height}",
        "WrapStyle: 1",
        "ScaledBorderAndShadow: yes",
        "",
        "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding",
        f"Style: Default,Impact,{font_px},{cream_ass},{mustard_ass},{charcoal_ass},{charcoal_ass},-1,0,0,0,100,100,1,0,1,{outline_px},{shadow_px},2,{margin_lr},{margin_lr},{margin_v},1",
        "",
        "[Events]",
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
    ]

    for page in pages:
        words = page.get("words") or []
        if not words:
            continue
        p_start = float(page.get("start", words[0]["start"]))
        p_end = float(page.get("end", words[-1]["end"]))
        tokens = [re.sub(r"[{}]", "", str(w.get("text") or "").strip().upper()) for w in words]
        if not any(tokens):
            continue
        for wi, w in enumerate(words):
            st = p_start if wi == 0 else max(p_start, float(w["start"]))
            en = float(words[wi + 1]["start"]) if wi + 1 < len(words) else p_end
            if en <= st:
                en = max(st + 0.04, float(w.get("end", st + 0.1)))
            styled_words = [
                f"{{\\c{mustard_ass}&}}{tok}{{\\c{cream_ass}&}}" if idx == wi else tok
                for idx, tok in enumerate(tokens)
                if tok
            ]
            if not styled_words:
                continue
            lines.append(
                f"Dialogue: 0,{_fmt_ass_time(st)},{_fmt_ass_time(en)},Default,,0,0,0,,{' '.join(styled_words)}"
            )

    return "\n".join(lines) + "\n"

