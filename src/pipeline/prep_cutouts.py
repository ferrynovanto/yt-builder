"""Prepare isolated prop cutouts as transparent torn-paper sticker PNGs."""

from __future__ import annotations

import argparse
import os
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageFilter
from rembg import new_session, remove

_IMAGE_EXTS = {".jpg", ".jpeg", ".png"}
_PAPER_COLOR = (250, 246, 238)  # #FAF6EE


def _create_rembg_session(model_name: str = "bria-rmbg") -> Any:
    """Initialize rembg session once, falling back cleanly to CPUExecutionProvider if CUDA fails."""
    os.environ.setdefault("U2NET_HOME", r"D:\hf-cache\u2net")
    try:
        import onnxruntime as ort

        avail = ort.get_available_providers()
        if "CUDAExecutionProvider" in avail:
            try:
                return new_session(model_name, providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
            except Exception:
                pass
    except Exception:
        pass
    return new_session(model_name, providers=["CPUExecutionProvider"])


def _trim_transparent(img: Image.Image, pad: int = 2) -> Image.Image:
    """Trim excess transparent whitespace around the non-zero alpha bounding box."""
    rgba = img.convert("RGBA")
    bbox = rgba.getbbox()
    if bbox is None:
        return rgba
    x0 = max(0, bbox[0] - pad)
    y0 = max(0, bbox[1] - pad)
    x1 = min(rgba.width, bbox[2] + pad)
    y1 = min(rgba.height, bbox[3] + pad)
    return rgba.crop((x0, y0, x1, y1))


def _add_torn_paper_border(
    rgba: Image.Image,
    border_px: int = 14,
    seed: int = 42,
) -> Image.Image:
    """Add an organic, slightly jagged #FAF6EE paper-tear border around the silhouette."""
    if border_px <= 0:
        return rgba

    pad = border_px + 8
    canvas_w = rgba.width + pad * 2
    canvas_h = rgba.height + pad * 2

    padded = Image.new("RGBA", (canvas_w, canvas_h), (0, 0, 0, 0))
    padded.paste(rgba, (pad, pad), rgba)

    alpha = padded.split()[3]
    ksize = max(3, int(border_px) * 2 + 1)
    if ksize % 2 == 0:
        ksize += 1
    dilated = alpha.filter(ImageFilter.MaxFilter(ksize))
    soft = dilated.filter(ImageFilter.GaussianBlur(radius=1.5))

    arr = np.array(soft, dtype=np.float32)
    rng = np.random.default_rng(seed)

    ys, xs = np.mgrid[0:canvas_h, 0:canvas_w]
    wave = (
        np.sin(xs * 0.17 + ys * 0.11) * 14.0
        + np.cos(xs * 0.07 - ys * 0.19) * 12.0
        + rng.normal(0.0, 10.0, size=(canvas_h, canvas_w))
    )
    edge_band = (arr > 8.0) & (arr < 248.0)
    perturbed = np.where(edge_band, np.clip(arr + wave, 0.0, 255.0), arr)
    paper_alpha = np.where(perturbed >= 120.0, 255, 0).astype(np.uint8)

    paper_rgba = np.zeros((canvas_h, canvas_w, 4), dtype=np.uint8)
    paper_rgba[..., 0] = _PAPER_COLOR[0]
    paper_rgba[..., 1] = _PAPER_COLOR[1]
    paper_rgba[..., 2] = _PAPER_COLOR[2]
    paper_rgba[..., 3] = paper_alpha

    paper_img = Image.fromarray(paper_rgba, mode="RGBA")
    paper_img.paste(padded, (0, 0), padded)
    return _trim_transparent(paper_img, pad=2)


def process_directory(
    input_dir: Path,
    output_dir: Path,
    torn_edge: bool = True,
    border_px: int = 14,
    force: bool = False,
) -> list[Path]:
    """Remove backgrounds and optionally add torn-paper borders, skipping up-to-date PNGs unless force=True."""
    os.environ.setdefault("U2NET_HOME", r"D:\hf-cache\u2net")
    output_dir.mkdir(parents=True, exist_ok=True)

    files = sorted(
        p for p in input_dir.iterdir()
        if p.is_file() and p.suffix.lower() in _IMAGE_EXTS
    )
    if not files:
        return []

    to_process: list[Path] = []
    outputs: list[Path] = []
    for src in files:
        out_path = output_dir / f"{src.stem}.png"
        if not force and out_path.exists() and out_path.stat().st_mtime >= src.stat().st_mtime:
            outputs.append(out_path)
        else:
            to_process.append(src)

    if not to_process:
        return outputs

    session = _create_rembg_session()
    for idx, src in enumerate(to_process):
        raw_bytes = src.read_bytes()
        cut_bytes = remove(raw_bytes, session=session)
        cut_img = Image.open(BytesIO(cut_bytes)).convert("RGBA")
        trimmed = _trim_transparent(cut_img, pad=2)
        if torn_edge:
            final_img = _add_torn_paper_border(trimmed, border_px=border_px, seed=42 + idx)
        else:
            final_img = trimmed
        out_path = output_dir / f"{src.stem}.png"
        final_img.save(out_path, format="PNG")
        outputs.append(out_path)
    return sorted(outputs)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert isolated prop images into transparent torn-paper sticker PNGs."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path("05_visuals/props_raw"),
        help="Input directory containing .jpg/.jpeg/.png prop images.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("05_visuals/props_cut"),
        help="Output directory for transparent .png stickers.",
    )
    parser.add_argument(
        "--torn-edge",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Add an organic #FAF6EE torn-paper border around each cutout.",
    )
    parser.add_argument(
        "--border-px",
        type=int,
        default=14,
        help="Width of the torn-paper border in pixels (default: 14).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-process all files even if output PNG is newer than source.",
    )
    args = parser.parse_args()

    outputs = process_directory(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        torn_edge=args.torn_edge,
        border_px=args.border_px,
        force=args.force,
    )
    print(f"Processed {len(outputs)} cutout(s) -> {args.output_dir}")


if __name__ == "__main__":
    main()
