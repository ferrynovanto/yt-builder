"""Generate word-level timestamps from a voiceover audio file using faster-whisper."""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
from faster_whisper import WhisperModel


def _select_device_and_compute() -> tuple[str, str]:
    """Select CUDA + float16 when available, otherwise CPU + int8."""
    try:
        import torch  # type: ignore

        if torch.cuda.is_available():
            return "cuda", "float16"
    except Exception:
        pass
    try:
        import ctranslate2  # type: ignore

        if ctranslate2.get_cuda_device_count() > 0:
            return "cuda", "float16"
    except Exception:
        pass
    return "cpu", "int8"


def _load_audio_16k_mono(audio_path: Path) -> np.ndarray:
    """Decode audio to 16 kHz mono float32 numpy array via ffmpeg (avoids PyAV metadata_errors bug)."""
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-threads",
        "0",
        "-i",
        str(audio_path),
        "-f",
        "s16le",
        "-ac",
        "1",
        "-acodec",
        "pcm_s16le",
        "-ar",
        "16000",
        "-",
    ]
    res = subprocess.run(cmd, capture_output=True, check=True)
    return np.frombuffer(res.stdout, np.int16).flatten().astype(np.float32) / 32768.0


def align_audio(
    audio_path: Path,
    output_path: Path,
    model_size: str = "small.en",
    download_root: str = r"D:\hf-cache\whisper",
) -> dict[str, Any]:
    """Transcribe audio with word-level timestamps and write clean JSON."""
    device, compute_type = _select_device_and_compute()
    Path(download_root).mkdir(parents=True, exist_ok=True)
    model = WhisperModel(
        model_size,
        device=device,
        compute_type=compute_type,
        download_root=download_root,
    )
    audio_arr = _load_audio_16k_mono(audio_path)
    segments, info = model.transcribe(audio_arr, word_timestamps=True)
    words: list[dict[str, Any]] = []
    for seg in segments:
        for w in getattr(seg, "words", None) or []:
            text = (w.word or "").strip()
            if not text:
                continue
            words.append(
                {
                    "word": text,
                    "start": round(float(w.start), 3),
                    "end": round(float(w.end), 3),
                }
            )
    duration = round(float(getattr(info, "duration", 0.0) or 0.0), 3)
    if duration <= 0.0 and words:
        duration = words[-1]["end"]

    payload = {"duration": duration, "words": words}
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract word-level timestamps from voiceover audio via faster-whisper."
    )
    parser.add_argument(
        "--audio",
        type=Path,
        required=True,
        help="Path to voiceover .wav or .mp3 file.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Path to output word_timestamps.json.",
    )
    args = parser.parse_args()
    payload = align_audio(audio_path=args.audio, output_path=args.output)
    print(f"Aligned {len(payload['words'])} words ({payload['duration']}s) -> {args.output}")


if __name__ == "__main__":
    main()
