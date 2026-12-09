"""Procedural brand overlay & placeholder card generators."""

from __future__ import annotations

from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .config import BRAND_DIR


def ensure_paper_grain_overlay(
    output_path: Path | None = None,
    width: int = 1920,
    height: int = 1080,
    seed: int = 42,
) -> Path:
    """Create a subtle seamless RGBA handmade paper grain overlay PNG."""
    target = output_path or (BRAND_DIR / "overlays" / "paper_grain.png")
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        return target

    rng = np.random.default_rng(seed)
    # Fine fiber + warm speckle texture
    base_noise = rng.normal(loc=215.0, scale=22.0, size=(height, width)).clip(140, 255)
    # Subtle horizontal + vertical paper fiber streaks
    h_fibers = rng.normal(loc=0.0, scale=7.0, size=(height, 1))
    v_fibers = rng.normal(loc=0.0, scale=5.0, size=(1, width))
    lum = (base_noise + h_fibers + v_fibers).clip(120, 255).astype(np.uint8)

    # Slight warm cream tint with translucent alpha so 8% blend adds uniform craft texture
    r = lum
    g = np.clip(lum.astype(np.int16) - 4, 0, 255).astype(np.uint8)
    b = np.clip(lum.astype(np.int16) - 12, 0, 255).astype(np.uint8)
    alpha = np.full((height, width), 28, dtype=np.uint8)

    rgba = np.stack([r, g, b, alpha], axis=-1)
    img = Image.fromarray(rgba, mode="RGBA")
    img.save(target, format="PNG", optimize=True)
    return target


def render_placeholder_card(
    output_path: Path,
    beat_id: str,
    chapter: str,
    subject: str,
    asset_type: str,
    width: int = 1920,
    height: int = 1080,
) -> Path:
    """Render a styled paper cut-out preview card when Flow visuals are not yet dropped in."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", (width, height), "#F5EFE6")
    draw = ImageDraw.Draw(img)

    # Layered torn-paper style rectangles in brand palette
    draw.rectangle([48, 48, width - 48, height - 48], fill="#EFE6D8", outline="#232323", width=4)
    draw.rectangle([84, 84, width - 84, 190], fill="#C85A32")
    draw.rectangle([84, height - 210, width - 84, height - 84], fill="#6B8E78")

    # Small mustard badge
    draw.rectangle([width - 380, 98, width - 108, 176], fill="#D9A441", outline="#232323", width=3)

    font_lg = _load_font(54)
    font_md = _load_font(36)
    font_sm = _load_font(28)

    draw.text((112, 112), f"{beat_id}  |  {chapter[:46]}", fill="#F5EFE6", font=font_lg)
    draw.text((width - 355, 118), asset_type.upper(), fill="#232323", font=font_md)

    wrapped = _wrap_text(subject, max_chars=56)
    y = 300
    for line in wrapped[:8]:
        draw.text((120, y), line, fill="#232323", font=font_lg)
        y += 72

    draw.text(
        (112, height - 165),
        "PREVIEW PLACEHOLDER - Replace with Google Flow paper cut-out asset",
        fill="#F5EFE6",
        font=font_sm,
    )
    img.save(output_path, format="PNG")
    return output_path


def _load_bold_font(size: int) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    for candidate in (
        "C:/Windows/Fonts/georgiab.ttf",
        "C:/Windows/Fonts/arialbd.ttf",
        "DejaVuSerif-Bold.ttf",
    ):
        try:
            return ImageFont.truetype(candidate, size=size)
        except OSError:
            continue
    return _load_font(size)


def _hex_to_rgb(hex_color: str, fallback: tuple[int, int, int]) -> tuple[int, int, int]:
    h = (hex_color or "").strip().lstrip("#")
    if len(h) == 6 and all(c in "0123456789abcdefABCDEF" for c in h):
        return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))
    return fallback


def ensure_editorial_mat_16x9(
    output_path: Path | None = None,
    palette: dict[str, str] | None = None,
) -> Path:
    """Create a 1920x1080 RGBA overlay with cream paper mat border, hairline frame, corner vignette, and paper grain."""
    target = output_path or (BRAND_DIR / "overlays" / "editorial_mat_16x9.png")
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        return target

    w, h = 1920, 1080
    mx, my = 34, 28
    pal = palette or {}
    cream = _hex_to_rgb(pal.get("cream_paper", ""), (245, 239, 230))
    charcoal = _hex_to_rgb(pal.get("charcoal_ink", ""), (35, 35, 35))

    rng = np.random.default_rng(42)
    noise = rng.normal(loc=215.0, scale=22.0, size=(h, w)).clip(140, 255)
    h_fib = rng.normal(loc=0.0, scale=6.0, size=(h, 1))
    v_fib = rng.normal(loc=0.0, scale=4.0, size=(1, w))
    lum = (noise + h_fib + v_fib).clip(120, 255).astype(np.uint8)

    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    rgba[..., 0] = lum
    rgba[..., 1] = np.clip(lum.astype(np.int16) - 4, 0, 255).astype(np.uint8)
    rgba[..., 2] = np.clip(lum.astype(np.int16) - 12, 0, 255).astype(np.uint8)
    rgba[..., 3] = 24  # subtle grain alpha inside window

    # Subtle radial corner vignette across the interior window
    yy, xx = np.mgrid[0:h, 0:w]
    dist = np.sqrt(((xx - w / 2.0) / (w * 0.5)) ** 2 + ((yy - h / 2.0) / (h * 0.5)) ** 2)
    vig_alpha = np.clip((dist - 0.62) / 0.55, 0.0, 1.0) * 32.0
    vig_mask = vig_alpha > 1.0
    # Blend dark vignette over grain alpha in outer edges of interior
    blend_a = vig_alpha[vig_mask].astype(np.float32) / 255.0
    orig_a = rgba[vig_mask, 3].astype(np.float32) / 255.0
    out_a = blend_a + orig_a * (1.0 - blend_a)
    rgba[vig_mask, 0] = charcoal[0]
    rgba[vig_mask, 1] = charcoal[1]
    rgba[vig_mask, 2] = charcoal[2]
    rgba[vig_mask, 3] = np.clip(out_a * 255.0, 0, 255).astype(np.uint8)

    # Solid cream paper mat border outside (mx, my, w-mx, h-my)
    rgba[:my, :, :3] = cream
    rgba[:my, :, 3] = 255
    rgba[h - my :, :, :3] = cream
    rgba[h - my :, :, 3] = 255
    rgba[:, :mx, :3] = cream
    rgba[:, :mx, 3] = 255
    rgba[:, w - mx :, :3] = cream
    rgba[:, w - mx :, 3] = 255

    img = Image.fromarray(rgba, mode="RGBA")
    draw = ImageDraw.Draw(img)
    draw.rectangle([mx, my, w - mx - 1, h - my - 1], outline=(*charcoal, 42), width=2)
    img.save(target, format="PNG", optimize=True)
    return target


def render_editorial_short_frame(
    output_path: Path,
    short_title: str,
    palette: dict[str, str] | None = None,
) -> Path:
    """Create a 1080x1920 Paper Philosophy Short editorial frame with header, square card border, and grain."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    w, h = 1080, 1920
    cx0, cy0, cx1, cy1 = 44, 436, 1036, 1428  # 992x992 square card window
    pal = palette or {}
    cream = _hex_to_rgb(pal.get("cream_paper", ""), (245, 239, 230))
    charcoal = _hex_to_rgb(pal.get("charcoal_ink", ""), (35, 35, 35))
    terracotta = _hex_to_rgb(pal.get("terracotta", ""), (200, 90, 50))

    rng = np.random.default_rng(77)
    noise = rng.normal(loc=215.0, scale=22.0, size=(h, w)).clip(140, 255)
    lum = noise.astype(np.uint8)

    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    # Entire canvas cream opaque, except transparent card window
    rgba[..., :3] = cream
    rgba[..., 3] = 255
    rgba[cy0:cy1, cx0:cx1, 0] = lum[cy0:cy1, cx0:cx1]
    rgba[cy0:cy1, cx0:cx1, 1] = np.clip(lum[cy0:cy1, cx0:cx1].astype(np.int16) - 4, 0, 255).astype(np.uint8)
    rgba[cy0:cy1, cx0:cx1, 2] = np.clip(lum[cy0:cy1, cx0:cx1].astype(np.int16) - 12, 0, 255).astype(np.uint8)
    rgba[cy0:cy1, cx0:cx1, 3] = 24

    # Soft bottom dark gradient behind caption zone (y >= 1620)
    grad_y = np.linspace(0.0, 125.0, h - 1620)[:, None]
    rgba[1620:, :, 0] = np.clip(cream[0] * (1.0 - grad_y / 255.0), 0, 255).astype(np.uint8)
    rgba[1620:, :, 1] = np.clip(cream[1] * (1.0 - grad_y / 255.0), 0, 255).astype(np.uint8)
    rgba[1620:, :, 2] = np.clip(cream[2] * (1.0 - grad_y / 255.0), 0, 255).astype(np.uint8)

    img = Image.fromarray(rgba, mode="RGBA")
    draw = ImageDraw.Draw(img)

    # Soft drop shadow under the card window
    for off in range(1, 18):
        a = max(2, int(34 * (1.0 - off / 18.0)))
        draw.line([(cx0 + 4, cy1 + off), (cx1 - 4, cy1 + off)], fill=(*charcoal, a), width=1)
    draw.rectangle([cx0, cy0, cx1 - 1, cy1 - 1], outline=(*charcoal, 55), width=2)

    kicker_font = _load_bold_font(22)
    title_font = _load_bold_font(42)
    draw.text((w // 2, 136), "P A P E R   P H I L O S O P H Y", fill=(*terracotta, 255), font=kicker_font, anchor="mm")

    lines = _wrap_text((short_title or "").strip(), max_chars=30)[:2]
    y = 212 if len(lines) == 1 else 196
    for ln in lines:
        draw.text((w // 2, y), ln, fill=(*charcoal, 255), font=title_font, anchor="mm")
        y += 54

    img.save(output_path, format="PNG", optimize=True)
    return output_path


def render_editorial_title_card_16x9(
    output_path: Path,
    working_title: str,
    palette: dict[str, str] | None = None,
) -> Path:
    """Render a transparent 1920x1080 RGBA overlay containing the Paper Philosophy opening title card."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pal = palette or {}
    cream = _hex_to_rgb(pal.get("cream_paper", ""), (245, 239, 230))
    charcoal = _hex_to_rgb(pal.get("charcoal_ink", ""), (35, 35, 35))
    terracotta = _hex_to_rgb(pal.get("terracotta", ""), (200, 90, 50))

    img = Image.new("RGBA", (1920, 1080), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    kicker_font = _load_bold_font(16)
    title_font = _load_bold_font(38)

    lines = _wrap_text((working_title or "Untitled Essay").strip(), max_chars=38)[:2]
    x0, y0 = 72, 58
    text_widths = [draw.textbbox((0, 0), ln, font=title_font)[2] for ln in lines] or [320]
    kicker_w = draw.textbbox((0, 0), "PAPER PHILOSOPHY ESSAY", font=kicker_font)[2]
    box_w = min(980, max(360, max([kicker_w, *text_widths]) + 78))
    box_h = 74 + len(lines) * 48

    draw.rectangle([x0 + 6, y0 + 8, x0 + box_w + 6, y0 + box_h + 8], fill=(*charcoal, 36))
    draw.rectangle([x0, y0, x0 + box_w, y0 + box_h], fill=(*cream, 244), outline=(*charcoal, 60), width=2)
    draw.rectangle([x0, y0, x0 + 8, y0 + box_h], fill=(*terracotta, 255))

    draw.text((x0 + 34, y0 + 24), "PAPER PHILOSOPHY ESSAY", fill=(*terracotta, 255), font=kicker_font)
    ty = y0 + 54
    for ln in lines:
        draw.text((x0 + 34, ty), ln, fill=(*charcoal, 255), font=title_font)
        ty += 48

    img.save(output_path, format="PNG")
    return output_path


def render_editorial_chapter_card_16x9(
    output_path: Path,
    kicker: str,
    title: str,
    accent_hex: str = "#C85A32",
    palette: dict[str, str] | None = None,
) -> Path:
    """Render a transparent 1920x1080 RGBA overlay containing a Paper Philosophy chapter card."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pal = palette or {}
    cream = _hex_to_rgb(pal.get("cream_paper", ""), (245, 239, 230))
    charcoal = _hex_to_rgb(pal.get("charcoal_ink", ""), (35, 35, 35))
    accent = _hex_to_rgb(accent_hex, (200, 90, 50))

    img = Image.new("RGBA", (1920, 1080), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    kicker_font = _load_bold_font(14)
    title_font = _load_bold_font(26)

    k_txt = (kicker or "CHAPTER").strip().upper()[:40]
    t_txt = (title or kicker or "Section").strip()[:56]
    kw = draw.textbbox((0, 0), k_txt, font=kicker_font)[2]
    tw = draw.textbbox((0, 0), t_txt, font=title_font)[2]
    x0, y0 = 68, 58
    box_w = min(860, max(240, max(kw, tw) + 64))
    box_h = 84

    draw.rectangle([x0 + 4, y0 + 6, x0 + box_w + 4, y0 + box_h + 6], fill=(*charcoal, 32))
    draw.rectangle([x0, y0, x0 + box_w, y0 + box_h], fill=(*cream, 242), outline=(*charcoal, 55), width=2)
    draw.rectangle([x0, y0, x0 + 8, y0 + box_h], fill=(*accent, 255))

    draw.text((x0 + 28, y0 + 16), k_txt, fill=(*charcoal, 185), font=kicker_font)
    draw.text((x0 + 28, y0 + 38), t_txt, fill=(*charcoal, 255), font=title_font)

    img.save(output_path, format="PNG")
    return output_path


def _load_font(size: int) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    for candidate in (
        "C:/Windows/Fonts/georgia.ttf",
        "C:/Windows/Fonts/arial.ttf",
        "DejaVuSerif.ttf",
    ):
        try:
            return ImageFont.truetype(candidate, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def _wrap_text(text: str, max_chars: int = 56) -> list[str]:
    words = text.split()
    lines: list[str] = []
    cur: list[str] = []
    for word in words:
        if sum(len(w) for w in cur) + len(cur) + len(word) > max_chars:
            lines.append(" ".join(cur))
            cur = [word]
        else:
            cur.append(word)
    if cur:
        lines.append(" ".join(cur))
    return lines


if __name__ == "__main__":
    path = ensure_paper_grain_overlay()
    print(f"Generated overlay: {path}")
