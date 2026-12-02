"""Lens-Grade In-Place AR Translation Overlay Renderer.

Replaces detected Meetei Mayek text regions (single lines or multi-line paragraphs)
in-place with translated English, Hindi, or Bengali-script Manipuri text using local
background sampling, Telea inpainting, WCAG auto-contrast selection, and word-wrapped
box-fitted typography.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

Box = Tuple[int, int, int, int]  # (x0, y0, x1, y1)


@dataclass
class OverlayBox:
    box: Box
    source_text: str
    translated_text: str
    confidence: float = 1.0


@dataclass
class OverlayBlock:
    union_box: Box
    line_boxes: List[Box]
    source_text: str
    translated_text: str
    confidence: float = 1.0


def _find_font(target_lang: str, size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates: List[str] = []
    if target_lang == "mni_Beng":
        candidates = [
            "/usr/share/fonts/truetype/noto/NotoSansBengali-Regular.ttf",
            "/usr/share/fonts/truetype/lohit-bengali/Lohit-Bengali.ttf",
            "/usr/share/fonts/truetype/freefont/FreeSans.ttf",
        ]
    elif target_lang == "hin_Deva":
        candidates = [
            "/usr/share/fonts/truetype/noto/NotoSansDevanagari-Regular.ttf",
            "/usr/share/fonts/truetype/lohit-devanagari/Lohit-Devanagari.ttf",
            "/usr/share/fonts/truetype/freefont/FreeSans.ttf",
        ]
    else:
        candidates = [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
            "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
            "C:/Windows/Fonts/segoeui.ttf",
            "C:/Windows/Fonts/arial.ttf",
        ]
    for path in candidates:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def _sample_border_color(img_rgb: np.ndarray, x0: int, y0: int, x1: int, y1: int) -> Tuple[int, int, int]:
    h, w = img_rgb.shape[:2]
    px0, py0 = max(0, x0 - 4), max(0, y0 - 4)
    px1, py1 = min(w - 1, x1 + 4), min(h - 1, y1 + 4)
    strips = [
        img_rgb[py0 : min(py0 + 3, h), px0:px1].reshape(-1, 3),
        img_rgb[max(0, py1 - 3) : py1, px0:px1].reshape(-1, 3),
        img_rgb[py0:py1, px0 : min(px0 + 3, w)].reshape(-1, 3),
        img_rgb[py0:py1, max(0, px1 - 3) : px1].reshape(-1, 3),
    ]
    non_empty = [s for s in strips if s.size > 0]
    if not non_empty:
        return (245, 245, 245)
    med = np.median(np.concatenate(non_empty, axis=0), axis=0)
    return (int(med[0]), int(med[1]), int(med[2]))


def _wcag_contrast_ink(bg_rgb: Tuple[int, int, int]) -> Tuple[int, int, int]:
    lum = 0.299 * bg_rgb[0] + 0.587 * bg_rgb[1] + 0.114 * bg_rgb[2]
    return (16, 18, 22) if lum > 138 else (248, 250, 252)


def _wrap_text_to_width(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    max_w: int,
) -> List[str]:
    words = text.split()
    if not words:
        return []
    lines: List[str] = []
    cur = words[0]
    for word in words[1:]:
        cand = f"{cur} {word}"
        bbox = draw.textbbox((0, 0), cand, font=font)
        if (bbox[2] - bbox[0]) <= max_w:
            cur = cand
        else:
            lines.append(cur)
            cur = word
    lines.append(cur)
    return lines


def _fit_wrapped_paragraph(
    draw: ImageDraw.ImageDraw,
    text: str,
    max_w: int,
    max_h: int,
    target_lang: str,
    max_font_size: int,
) -> Tuple[ImageFont.FreeTypeFont | ImageFont.ImageFont, List[str], int]:
    hi = max(11, min(56, max_font_size))
    lo = 10
    best_font = _find_font(target_lang, lo)
    best_lines = _wrap_text_to_width(draw, text, best_font, max_w)
    best_step = max(12, int(lo * 1.32))

    for size in range(hi, lo - 1, -2):
        font = _find_font(target_lang, size)
        lines = _wrap_text_to_width(draw, text, font, max_w)
        if not lines:
            continue
        sample_bb = draw.textbbox((0, 0), "Ag", font=font)
        line_h = max(10, sample_bb[3] - sample_bb[1])
        step = max(line_h + 4, int(size * 1.32))
        total_h = step * (len(lines) - 1) + line_h
        max_line_w = max(
            (draw.textbbox((0, 0), ln, font=font)[2] - draw.textbbox((0, 0), ln, font=font)[0])
            for ln in lines
        )
        if total_h <= max_h * 0.96 and max_line_w <= max_w * 1.02:
            return font, lines, step
        best_font, best_lines, best_step = font, lines, step
    return best_font, best_lines, best_step


def render_paragraph_overlay(
    image_rgb: np.ndarray,
    blocks: Sequence[OverlayBlock],
    target_lang: str = "eng_Latn",
    draw_subtle_frame: bool = True,
) -> np.ndarray:
    """Erase paragraph text lines via Telea inpainting + surface blend, then paint wrapped translation."""
    if not blocks:
        return image_rgb.copy()

    h, w = image_rgb.shape[:2]
    bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    mask = np.zeros((h, w), dtype=np.uint8)

    valid_blocks: List[OverlayBlock] = []
    for blk in blocks:
        if not blk.translated_text.strip():
            continue
        ux0, uy0, ux1, uy1 = blk.union_box
        ux0, uy0 = max(0, int(ux0)), max(0, int(uy0))
        ux1, uy1 = min(w, int(ux1)), min(h, int(uy1))
        if ux1 - ux0 < 8 or uy1 - uy0 < 8:
            continue
        clamped_lines: List[Box] = []
        for lx0, ly0, lx1, ly1 in blk.line_boxes:
            cx0, cy0 = max(0, int(lx0)), max(0, int(ly0))
            cx1, cy1 = min(w, int(lx1)), min(h, int(ly1))
            if cx1 - cx0 >= 6 and cy1 - cy0 >= 6:
                clamped_lines.append((cx0, cy0, cx1, cy1))
                cv2.rectangle(mask, (cx0, cy0), (cx1, cy1), 255, thickness=-1)
        if not clamped_lines:
            clamped_lines = [(ux0, uy0, ux1, uy1)]
            cv2.rectangle(mask, (ux0, uy0), (ux1, uy1), 255, thickness=-1)
        valid_blocks.append(
            OverlayBlock(
                union_box=(ux0, uy0, ux1, uy1),
                line_boxes=clamped_lines,
                source_text=blk.source_text,
                translated_text=blk.translated_text,
                confidence=blk.confidence,
            )
        )

    if not valid_blocks:
        return image_rgb.copy()

    inpainted_bgr = cv2.inpaint(bgr, mask, inpaintRadius=5, flags=cv2.INPAINT_TELEA)
    canvas_rgb = cv2.cvtColor(inpainted_bgr, cv2.COLOR_BGR2RGB)

    # Blend clean uniform surface tint across each paragraph block so ghosts disappear naturally
    for blk in valid_blocks:
        x0, y0, x1, y1 = blk.union_box
        bg_col = _sample_border_color(image_rgb, x0, y0, x1, y1)
        patch = canvas_rgb[y0:y1, x0:x1].astype(np.float32)
        tint = np.full_like(patch, bg_col, dtype=np.float32)
        canvas_rgb[y0:y1, x0:x1] = np.clip(0.24 * patch + 0.76 * tint, 0, 255).astype(np.uint8)

    pil_img = Image.fromarray(canvas_rgb)
    draw = ImageDraw.Draw(pil_img)

    for blk in valid_blocks:
        x0, y0, x1, y1 = blk.union_box
        bw, bh = x1 - x0, y1 - y0
        bg_col = _sample_border_color(image_rgb, x0, y0, x1, y1)
        fg_col = _wcag_contrast_ink(bg_col)

        if draw_subtle_frame:
            accent = (45, 212, 191) if sum(bg_col) < 380 else (13, 148, 136)
            draw.rounded_rectangle([x0, y0, x1, y1], radius=6, outline=accent, width=1)

        avg_line_h = sum(b[3] - b[1] for b in blk.line_boxes) / max(len(blk.line_boxes), 1)
        pad_x = max(6, min(14, int(bw * 0.03)))
        pad_y = max(4, min(10, int(bh * 0.04)))
        max_fs = int(avg_line_h * 0.78) if len(blk.line_boxes) == 1 else int(avg_line_h * 0.68)

        font, wrapped, step = _fit_wrapped_paragraph(
            draw,
            blk.translated_text,
            max_w=max(24, bw - 2 * pad_x),
            max_h=max(16, bh - 2 * pad_y),
            target_lang=target_lang,
            max_font_size=max_fs,
        )
        if not wrapped:
            continue

        sample_bb = draw.textbbox((0, 0), "Ag", font=font)
        line_h = max(10, sample_bb[3] - sample_bb[1])
        total_h = step * (len(wrapped) - 1) + line_h
        cur_y = y0 + max(pad_y, (bh - total_h) // 2)

        for ln in wrapped:
            bb = draw.textbbox((0, 0), ln, font=font)
            lw = bb[2] - bb[0]
            if len(wrapped) == 1:
                tx = x0 + max(pad_x, (bw - lw) // 2) - bb[0]
            else:
                tx = x0 + pad_x - bb[0]
            draw.text((tx, cur_y - bb[1]), ln, font=font, fill=fg_col)
            cur_y += step

    return np.array(pil_img)


def render_detection_boxes_overlay(
    image_rgb: np.ndarray,
    boxes: Sequence[Box],
    draw_subtle_frame: bool = True,
) -> np.ndarray:
    """Render clean translucent bounding-box highlights on the upright image for OCR-only mode."""
    if not boxes or not draw_subtle_frame:
        return image_rgb.copy()

    h, w = image_rgb.shape[:2]
    base = Image.fromarray(image_rgb).convert("RGBA")
    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    for bx0, by0, bx1, by1 in boxes:
        x0, y0 = max(0, int(bx0)), max(0, int(by0))
        x1, y1 = min(w, int(bx1)), min(h, int(by1))
        if x1 - x0 < 6 or y1 - y0 < 6:
            continue
        bg_col = _sample_border_color(image_rgb, x0, y0, x1, y1)
        accent = (45, 212, 191, 220) if sum(bg_col) < 380 else (13, 148, 136, 220)
        fill = (45, 212, 191, 28) if sum(bg_col) < 380 else (13, 148, 136, 24)
        draw.rounded_rectangle([x0, y0, x1, y1], radius=6, fill=fill, outline=accent, width=2)

    composited = Image.alpha_composite(base, overlay).convert("RGB")
    return np.array(composited)


def render_ar_overlay(
    image_rgb: np.ndarray,
    boxes: Sequence[OverlayBox],
    target_lang: str = "eng_Latn",
    draw_subtle_frame: bool = True,
) -> np.ndarray:
    """Backwards-compatible single-box AR overlay wrapper over render_paragraph_overlay."""
    blocks = [
        OverlayBlock(
            union_box=ob.box,
            line_boxes=[ob.box],
            source_text=ob.source_text,
            translated_text=ob.translated_text,
            confidence=ob.confidence,
        )
        for ob in boxes
    ]
    return render_paragraph_overlay(
        image_rgb,
        blocks,
        target_lang=target_lang,
        draw_subtle_frame=draw_subtle_frame,
    )
