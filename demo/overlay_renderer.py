"""Lens-Grade In-Place AR Translation Overlay Renderer.

Replaces detected Meetei Mayek text regions in-place with translated English, Hindi, or
Bengali-script Manipuri text using local background sampling, Telea inpainting, WCAG
auto-contrast selection, and box-fitted typography.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


@dataclass
class OverlayBox:
    box: Tuple[int, int, int, int]  # (x0, y0, x1, y1)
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


def _fit_font_size(
    draw: ImageDraw.ImageDraw,
    text: str,
    max_w: int,
    max_h: int,
    target_lang: str,
) -> Tuple[ImageFont.FreeTypeFont | ImageFont.ImageFont, Tuple[int, int, int, int]]:
    hi = max(12, min(64, int(max_h * 0.82)))
    lo = 10
    best_font = _find_font(target_lang, lo)
    best_bbox = draw.textbbox((0, 0), text, font=best_font)

    for size in range(hi, lo - 1, -2):
        font = _find_font(target_lang, size)
        bbox = draw.textbbox((0, 0), text, font=font)
        tw = bbox[2] - bbox[0]
        th = bbox[3] - bbox[1]
        if tw <= max_w * 0.96 and th <= max_h * 0.92:
            return font, bbox
        best_font, best_bbox = font, bbox
    return best_font, best_bbox


def render_ar_overlay(
    image_rgb: np.ndarray,
    boxes: Sequence[OverlayBox],
    target_lang: str = "eng_Latn",
    draw_subtle_frame: bool = True,
) -> np.ndarray:
    """Erase detected source text via Telea inpainting + border blend, then paint fitted translation."""
    if not boxes:
        return image_rgb.copy()

    h, w = image_rgb.shape[:2]
    bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    mask = np.zeros((h, w), dtype=np.uint8)

    valid_boxes: List[OverlayBox] = []
    for ob in boxes:
        x0, y0, x1, y1 = ob.box
        x0, y0 = max(0, int(x0)), max(0, int(y0))
        x1, y1 = min(w, int(x1)), min(h, int(y1))
        if x1 - x0 < 8 or y1 - y0 < 8 or not ob.translated_text.strip():
            continue
        valid_boxes.append(OverlayBox((x0, y0, x1, y1), ob.source_text, ob.translated_text, ob.confidence))
        cv2.rectangle(mask, (x0, y0), (x1, y1), 255, thickness=-1)

    if not valid_boxes:
        return image_rgb.copy()

    # Smooth surface reconstruction so source Meetei Mayek disappears naturally
    inpainted_bgr = cv2.inpaint(bgr, mask, inpaintRadius=5, flags=cv2.INPAINT_TELEA)
    canvas_rgb = cv2.cvtColor(inpainted_bgr, cv2.COLOR_BGR2RGB)

    # Blend subtle uniform surface tint inside each box to eliminate ghost stroke remnants
    for ob in valid_boxes:
        x0, y0, x1, y1 = ob.box
        bg_col = _sample_border_color(image_rgb, x0, y0, x1, y1)
        patch = canvas_rgb[y0:y1, x0:x1].astype(np.float32)
        tint = np.full_like(patch, bg_col, dtype=np.float32)
        canvas_rgb[y0:y1, x0:x1] = np.clip(0.32 * patch + 0.68 * tint, 0, 255).astype(np.uint8)

    pil_img = Image.fromarray(canvas_rgb)
    draw = ImageDraw.Draw(pil_img)

    for ob in valid_boxes:
        x0, y0, x1, y1 = ob.box
        bw, bh = x1 - x0, y1 - y0
        bg_col = _sample_border_color(image_rgb, x0, y0, x1, y1)
        fg_col = _wcag_contrast_ink(bg_col)

        if draw_subtle_frame:
            accent = (16, 185, 129) if sum(bg_col) < 380 else (15, 118, 110)
            draw.rounded_rectangle([x0, y0, x1, y1], radius=4, outline=accent, width=1)

        font, bbox = _fit_font_size(draw, ob.translated_text, bw - 6, bh - 4, target_lang)
        tw = bbox[2] - bbox[0]
        th = bbox[3] - bbox[1]
        tx = x0 + max(3, (bw - tw) // 2) - bbox[0]
        ty = y0 + max(2, (bh - th) // 2) - bbox[1]
        draw.text((tx, ty), ob.translated_text, font=font, fill=fg_col)

    return np.array(pil_img)
