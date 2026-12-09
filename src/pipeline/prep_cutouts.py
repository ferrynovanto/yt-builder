"""Prepare isolated prop cutouts as transparent torn-paper sticker PNGs."""

from __future__ import annotations

import argparse
import logging
import os
import threading
import time
from io import BytesIO
from pathlib import Path
from typing import Any, Literal

import numpy as np
from PIL import Image, ImageFilter
from rembg import new_session, remove
from scipy import ndimage

from .config import SHARED_PROPS_CUT_DIR, SHARED_PROPS_RAW_DIR

logger = logging.getLogger(__name__)

_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}
_PAPER_COLOR = (250, 246, 238)  # #FAF6EE
_MAX_INFER_EDGE = 1280

_SESSION_LOCK = threading.Lock()
_SHARED_SESSION: Any = None


def _create_rembg_session(model_name: str = "isnet-general-use") -> Any:
    """Initialize rembg session once with GPU provider priority (DML/CUDA -> CPU)."""
    os.environ.setdefault("U2NET_HOME", r"D:\hf-cache\u2net")
    providers: list[str] = ["CPUExecutionProvider"]
    try:
        import onnxruntime as ort

        avail = ort.get_available_providers()
        preferred = [p for p in ("DmlExecutionProvider", "CUDAExecutionProvider") if p in avail]
        if preferred:
            providers = [*preferred, "CPUExecutionProvider"]
    except Exception:
        pass

    try:
        return new_session(model_name, providers=providers)
    except Exception:
        return new_session(model_name, providers=["CPUExecutionProvider"])


def get_shared_rembg_session(model_name: str = "isnet-general-use") -> Any:
    """Return lazily-initialized process-wide rembg session."""
    global _SHARED_SESSION
    with _SESSION_LOCK:
        if _SHARED_SESSION is None:
            _SHARED_SESSION = _create_rembg_session(model_name)
        return _SHARED_SESSION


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


def _has_white_perimeter(orig_rgb: np.ndarray) -> bool:
    """Return True if >= 85% of outer perimeter pixels are clean studio white (R,G,B >= 242)."""
    top = orig_rgb[0, :, :]
    bottom = orig_rgb[-1, :, :]
    left = orig_rgb[:, 0, :]
    right = orig_rgb[:, -1, :]
    border = np.concatenate([top, bottom, left, right], axis=0)
    is_white = (border[:, 0] >= 242) & (border[:, 1] >= 242) & (border[:, 2] >= 242)
    return float(is_white.mean()) >= 0.85


def _border_only_cutout(orig_rgb: np.ndarray) -> tuple[np.ndarray, int]:
    """Flood-fill near-white exterior touching image edges; trim 1px bright anti-alias fringe."""
    near_white = (orig_rgb[..., 0] >= 245) & (orig_rgb[..., 1] >= 245) & (orig_rgb[..., 2] >= 245)
    labeled, _ = ndimage.label(near_white)

    edge_labels = np.unique(
        np.concatenate([labeled[0, :], labeled[-1, :], labeled[:, 0], labeled[:, -1]])
    )
    edge_labels = edge_labels[edge_labels > 0]
    ext_bg = np.isin(labeled, edge_labels) if edge_labels.size > 0 else np.zeros_like(near_white)

    # Trim 1px bright anti-alias fringe touching exterior background
    fringe = ndimage.binary_dilation(ext_bg, iterations=1) & ~ext_bg & (orig_rgb.min(axis=2) >= 225)
    ext_bg = ext_bg | fringe

    rgba = np.zeros((orig_rgb.shape[0], orig_rgb.shape[1], 4), dtype=np.uint8)
    rgba[..., :3] = orig_rgb
    rgba[..., 3] = np.where(ext_bg, 0, 255).astype(np.uint8)
    fg_area = int((~ext_bg).sum())
    return rgba, fg_area


def _fill_enclosed_paper_holes(cut_rgba: np.ndarray, orig_rgb: np.ndarray) -> np.ndarray:
    """Restore enclosed interior holes unless they are pure flat studio-white backdrop."""
    fg = cut_rgba[..., 3] >= 220
    filled = ndimage.binary_fill_holes(fg)
    holes = filled & ~fg
    if not holes.any():
        return cut_rgba

    labeled, num_holes = ndimage.label(holes)
    out = cut_rgba.copy()
    for h_id in range(1, num_holes + 1):
        region = labeled == h_id
        pixels = orig_rgb[region]
        if pixels.size == 0:
            continue
        if float(pixels.mean()) >= 248.0 and float(pixels.std()) < 6.0:
            continue  # Pure studio-white opening (e.g. padlock shackle / handle loop)
        out[region, :3] = orig_rgb[region]
        out[region, 3] = 255
    return out


def cut_single_prop(
    src_path: Path,
    dst_path: Path,
    *,
    force: bool = False,
    mode: Literal["auto", "isnet", "border_only"] = "auto",
    torn_edge: bool = True,
    border_px: int = 14,
    seed: int = 42,
    session: Any = None,
) -> dict[str, Any]:
    """Cut a single prop image with hole-filling & white-border fallback, returning metadata."""
    os.environ.setdefault("U2NET_HOME", r"D:\hf-cache\u2net")
    dst_path.parent.mkdir(parents=True, exist_ok=True)

    if not force and dst_path.exists() and dst_path.stat().st_mtime >= src_path.stat().st_mtime:
        with Image.open(dst_path) as existing:
            w, h = existing.size
        return {
            "status": "skipped",
            "method": "skipped",
            "elapsed_sec": 0.0,
            "width": w,
            "height": h,
            "output": str(dst_path),
        }

    t0 = time.perf_counter()
    with Image.open(src_path) as im:
        orig_pil = im.convert("RGB")
        if max(orig_pil.size) > _MAX_INFER_EDGE:
            orig_pil.thumbnail((_MAX_INFER_EDGE, _MAX_INFER_EDGE), Image.Resampling.LANCZOS)

    orig_rgb = np.array(orig_pil, dtype=np.uint8)
    method: str

    if mode == "border_only":
        cut_rgba, _ = _border_only_cutout(orig_rgb)
        method = "border_only"
    else:
        sess = session if session is not None else get_shared_rembg_session()
        raw_result = remove(orig_pil, session=sess, alpha_matting=False)
        if isinstance(raw_result, (bytes, bytearray)):
            cut_img = Image.open(BytesIO(raw_result)).convert("RGBA")
        else:
            cut_img = raw_result.convert("RGBA")
        if cut_img.size != orig_pil.size:
            cut_img = cut_img.resize(orig_pil.size, Image.Resampling.LANCZOS)

        cut_rgba = np.array(cut_img, dtype=np.uint8)
        cut_rgba = _fill_enclosed_paper_holes(cut_rgba, orig_rgb)
        method = "isnet"

        if mode == "auto" and _has_white_perimeter(orig_rgb):
            border_rgba, nonwhite_area = _border_only_cutout(orig_rgb)
            rembg_fg_area = int((cut_rgba[..., 3] >= 128).sum())
            if nonwhite_area > 0 and rembg_fg_area < 0.60 * nonwhite_area:
                cut_rgba = border_rgba
                method = "border_only"

    trimmed = _trim_transparent(Image.fromarray(cut_rgba, mode="RGBA"), pad=2)
    final_img = _add_torn_paper_border(trimmed, border_px=border_px, seed=seed) if torn_edge else trimmed
    final_img.save(dst_path, format="PNG")
    elapsed = round(time.perf_counter() - t0, 3)

    logger.info("cut_single_prop %s -> %s (%s, %.3fs, %dx%d)", src_path.name, dst_path.name, method, elapsed, final_img.width, final_img.height)
    return {
        "status": method,
        "method": method,
        "elapsed_sec": elapsed,
        "width": final_img.width,
        "height": final_img.height,
        "output": str(dst_path),
    }


def process_directory(
    input_dir: Path | None = None,
    output_dir: Path | None = None,
    torn_edge: bool = True,
    border_px: int = 14,
    force: bool = False,
    mode: Literal["auto", "isnet", "border_only"] = "auto",
) -> list[Path]:
    """Batch-cut all images in input_dir -> output_dir using one shared lazy rembg session."""
    os.environ.setdefault("U2NET_HOME", r"D:\hf-cache\u2net")
    in_dir = input_dir or SHARED_PROPS_RAW_DIR
    out_dir = output_dir or SHARED_PROPS_CUT_DIR
    in_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    files = sorted(
        p for p in in_dir.iterdir()
        if p.is_file() and p.suffix.lower() in _IMAGE_EXTS
    )
    if not files:
        return []

    outputs: list[Path] = []
    sess: Any = None
    for idx, src in enumerate(files):
        out_path = out_dir / f"{src.stem}.png"
        if not force and out_path.exists() and out_path.stat().st_mtime >= src.stat().st_mtime:
            outputs.append(out_path)
            continue
        if sess is None and mode != "border_only":
            sess = get_shared_rembg_session()
        cut_single_prop(
            src,
            out_path,
            force=force,
            mode=mode,
            torn_edge=torn_edge,
            border_px=border_px,
            seed=42 + idx,
            session=sess,
        )
        outputs.append(out_path)
    return sorted(outputs)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert isolated prop images into transparent torn-paper sticker PNGs."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=SHARED_PROPS_RAW_DIR,
        help="Input directory containing .jpg/.jpeg/.png prop images.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=SHARED_PROPS_CUT_DIR,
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
    parser.add_argument(
        "--mode",
        choices=["auto", "isnet", "border_only"],
        default="auto",
        help="Cutout mode (auto, isnet, or border_only).",
    )
    args = parser.parse_args()

    outputs = process_directory(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        torn_edge=args.torn_edge,
        border_px=args.border_px,
        force=args.force,
        mode=args.mode,
    )
    print(f"Processed {len(outputs)} cutout(s) -> {args.output_dir}")


if __name__ == "__main__":
    main()
