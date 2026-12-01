"""Automated 56-Char ArUco Handwriting Sheet Rectifier & Glyph Bank Extractor.

Runs on Colab Pro (or any environment with OpenCV + NumPy + Pillow):
1. Detects the 4 corner ArUco DICT_4X4_50 markers (IDs 0..3) in a phone photo.
2. Computes homography to canonical 300-DPI A4 coordinates (2480 x 3508).
3. Slices all 56 writing boxes using exact geometry from `sheet_layout.py`.
4. Strips coral-red base-letter guides cleanly via dual-mode removal:
   - Color mode: coral channel separation (preserves BLACK ink, BLUE ballpoint ink, and graphite).
   - B&W-print fallback: exact coordinate mask along the dashed guide perimeter + faint-stroke suppression.
5. Saves individual 128x128 normalized glyph PNGs + a clean 7x8 QA contact sheet.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from mayek_ocr.data.sheet_layout import (
    CANONICAL_DPI,
    CANONICAL_H_PX,
    CANONICAL_W_PX,
    GRID_COLS,
    GRID_ROWS,
    aruco_centers_px,
    build_cell_specs,
    mm_to_px,
)


@dataclass
class SheetExtractionResult:
    rectified_a4: np.ndarray                 # BGR rectified A4 image
    glyphs: Dict[str, np.ndarray]            # codepoint (e.g. 'U+ABC0') -> binary/grayscale glyph (128x128)
    contact_sheet: np.ndarray                # RGB 7x8 QA visualization
    markers_found: int
    filled_count: int


def detect_and_rectify_a4(image_bgr: np.ndarray, dpi: int = CANONICAL_DPI) -> Tuple[np.ndarray, int]:
    """Detect 4 corner ArUco DICT_4X4_50 markers and warp photo into canonical A4 pixels."""
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    params = cv2.aruco.DetectorParameters()
    params.adaptiveThreshWinSizeMin = 5
    params.adaptiveThreshWinSizeMax = 45
    params.adaptiveThreshWinSizeStep = 10

    detector = cv2.aruco.ArucoDetector(aruco_dict, params)
    corners, ids, _ = detector.detectMarkers(gray)
    if ids is None:
        raise ValueError("No ArUco markers detected. Ensure all 4 corner markers are visible and in focus.")

    detected_centers: Dict[int, np.ndarray] = {}
    for c, mid in zip(corners, ids.flatten()):
        mid_int = int(mid)
        if mid_int in (0, 1, 2, 3):
            detected_centers[mid_int] = c[0].mean(axis=0)

    if len(detected_centers) < 4:
        missing = sorted({0, 1, 2, 3} - set(detected_centers.keys()))
        raise ValueError(f"Detected {len(detected_centers)}/4 ArUco markers (missing IDs: {missing}).")

    canonical_centers = aruco_centers_px(dpi=dpi)
    src_pts = np.array([detected_centers[i] for i in range(4)], dtype=np.float32)
    dst_pts = np.array([canonical_centers[i] for i in range(4)], dtype=np.float32)

    H, _ = cv2.findHomography(src_pts, dst_pts, method=cv2.RANSAC, ransacReprojThreshold=5.0)
    out_w = int(round(CANONICAL_W_PX * dpi / CANONICAL_DPI))
    out_h = int(round(CANONICAL_H_PX * dpi / CANONICAL_DPI))
    rectified = cv2.warpPerspective(
        image_bgr,
        H,
        (out_w, out_h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(255, 255, 255),
    )
    return rectified, 4


def _remove_coral_and_bw_guide(
    crop_bgr: np.ndarray,
    guide_rel_px: Tuple[int, int, int, int],
    is_combining: bool,
) -> np.ndarray:
    """Cleanly extract dark ink (black/blue/pencil) while removing coral-red or B&W faint guide boxes."""
    b, g, r = cv2.split(crop_bgr)
    # 1. Suppress coral-red pixels (high R relative to G & B, moderate-high brightness)
    #    Blue ballpoint has B > R; black/graphite has R ~= G ~= B -> both are 100% preserved!
    coral_mask = ((r.astype(np.int16) - np.maximum(g, b).astype(np.int16)) > 22) & (r > 130)

    cleaned = crop_bgr.copy()
    cleaned[coral_mask] = (255, 255, 255)

    gray = cv2.cvtColor(cleaned, cv2.COLOR_BGR2GRAY)
    # Illumination flattening (handles phone shadows across the page)
    bg = cv2.medianBlur(gray, 31)
    norm = np.clip((gray.astype(np.float32) / (bg.astype(np.float32) + 1e-5)) * 255.0, 0, 255).astype(np.uint8)

    # Adaptive ink binarization (ink = 255 foreground on 0 background)
    ink = cv2.adaptiveThreshold(
        norm,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        blockSize=25,
        C=14,
    )

    # 2. B&W printer safety: gently suppress very faint light-gray pixels ONLY along the exact
    #    known dashed guide-box perimeter & 'base' label if dark pen ink isn't present there.
    if is_combining:
        gx0, gy0, gx1, gy1 = guide_rel_px
        h, w = ink.shape
        gx0, gy0 = max(0, gx0), max(0, gy0)
        gx1, gy1 = min(w - 1, gx1), min(h - 1, gy1)
        perim_mask = np.zeros_like(ink, dtype=np.uint8)
        cv2.rectangle(perim_mask, (gx0, gy0), (gx1, gy1), 255, thickness=5)
        # Also cover tiny 'base' label near bottom-left inside guide square
        cv2.rectangle(perim_mask, (gx0 + 2, max(gy0, gy1 - 24)), (min(gx1, gx0 + 52), gy1 - 2), 255, thickness=-1)
        # Only erase faint gray (< 195 normalized lightness isn't faint; real pen strokes are darker)
        faint_guide = (perim_mask > 0) & (norm > 165)
        ink[faint_guide] = 0

    # Strip tiny dust speckles via connected components
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    clean_ink = np.zeros_like(ink)
    for lbl in range(1, num_labels):
        if stats[lbl, cv2.CC_STAT_AREA] >= 12:
            clean_ink[labels == lbl] = 255

    # Return dark-ink-on-white (255 = paper, 0 = ink)
    return 255 - clean_ink


def _center_pad_glyph(glyph_gray: np.ndarray, out_size: int = 128, pad: int = 14) -> Tuple[np.ndarray, bool]:
    """Crop tightly around ink (if present) and center inside an out_size x out_size white canvas."""
    ink_mask = glyph_gray < 200
    if int(ink_mask.sum()) < 25:
        return np.full((out_size, out_size), 255, dtype=np.uint8), False

    ys, xs = np.where(ink_mask)
    y0, y1 = max(0, int(ys.min()) - 2), min(glyph_gray.shape[0], int(ys.max()) + 3)
    x0, x1 = max(0, int(xs.min()) - 2), min(glyph_gray.shape[1], int(xs.max()) + 3)
    tight = glyph_gray[y0:y1, x0:x1]

    th, tw = tight.shape
    max_side = out_size - 2 * pad
    scale = min(max_side / max(th, 1), max_side / max(tw, 1))
    nh, nw = max(1, int(round(th * scale))), max(1, int(round(tw * scale)))
    resized = cv2.resize(tight, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)

    canvas = np.full((out_size, out_size), 255, dtype=np.uint8)
    oy = (out_size - nh) // 2
    ox = (out_size - nw) // 2
    canvas[oy : oy + nh, ox : ox + nw] = resized
    return canvas, True


def extract_sheet_glyphs(
    image_bgr: np.ndarray,
    out_dir: Optional[Path] = None,
    dpi: int = CANONICAL_DPI,
    glyph_size: int = 128,
) -> SheetExtractionResult:
    """Full end-to-end extraction: phone photo -> rectified A4 -> 56 clean glyphs + 7x8 contact sheet."""
    rectified, markers_found = detect_and_rectify_a4(image_bgr, dpi=dpi)
    specs = build_cell_specs()

    glyphs: Dict[str, np.ndarray] = {}
    filled_count = 0

    tile = glyph_size + 26
    sheet_h = GRID_ROWS * tile + 16
    sheet_w = GRID_COLS * tile + 16
    contact = np.full((sheet_h, sheet_w, 3), 248, dtype=np.uint8)

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)

    for cell in specs:
        wx0, wy0, wx1, wy1 = [int(round(mm_to_px(v, dpi))) for v in cell.write_rect_mm]
        gx0, gy0, gx1, gy1 = [int(round(mm_to_px(v, dpi))) for v in cell.guide_box_mm]
        crop = rectified[wy0:wy1, wx0:wx1]
        guide_rel = (gx0 - wx0, gy0 - wy0, gx1 - wx0, gy1 - wy0)

        cleaned = _remove_coral_and_bw_guide(crop, guide_rel, is_combining=cell.is_combining)
        # Preserve spatial position relative to guide box for combining marks in raw glyph bank,
        # while centering nicely for visual QA contact sheet
        norm_glyph, has_ink = _center_pad_glyph(cleaned, out_size=glyph_size)
        if has_ink:
            filled_count += 1
        glyphs[cell.codepoint] = norm_glyph

        if out_dir is not None:
            cv2.imwrite(str(out_dir / f"{cell.codepoint.replace('+', '_')}.png"), norm_glyph)

        # Paint into 7x8 contact sheet
        ty = 8 + cell.row * tile
        tx = 8 + cell.col * tile
        tile_rgb = cv2.cvtColor(norm_glyph, cv2.COLOR_GRAY2RGB)
        contact[ty + 20 : ty + 20 + glyph_size, tx + 6 : tx + 6 + glyph_size] = tile_rgb
        border_col = (46, 125, 50) if has_ink else (210, 214, 220)
        cv2.rectangle(contact, (tx + 5, ty + 19), (tx + 6 + glyph_size, ty + 20 + glyph_size), border_col, 1)
        label = f"{cell.codepoint} {cell.name[:10]}"
        cv2.putText(contact, label, (tx + 6, ty + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (40, 44, 52), 1, cv2.LINE_AA)

    if out_dir is not None:
        cv2.imwrite(str(out_dir / "contact_sheet_56.png"), cv2.cvtColor(contact, cv2.COLOR_RGB2BGR))

    return SheetExtractionResult(
        rectified_a4=rectified,
        glyphs=glyphs,
        contact_sheet=contact,
        markers_found=markers_found,
        filled_count=filled_count,
    )
