"""Single-source-of-truth millimeter geometry for the 56-Char A4 ArUco Handwriting Sheet.

Shared by both `scripts/generate_font_sheet.py` (vector PDF generator) and
`src/mayek_ocr/data/sheet_to_font.py` (ArUco homography extractor) so pixel coordinates
match with sub-millimeter precision on both color and B&W printouts.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

from mayek_ocr.unicode_grammar import COMBINING_MARK_SET, NATIVE_56_SPECS

# A4 portrait dimensions in millimeters
A4_W_MM = 210.0
A4_H_MM = 297.0
MM_TO_PT = 72.0 / 25.4
CANONICAL_DPI = 300
CANONICAL_W_PX = int(round(A4_W_MM / 25.4 * CANONICAL_DPI))  # 2480
CANONICAL_H_PX = int(round(A4_H_MM / 25.4 * CANONICAL_DPI))  # 3508

# 4 Corner ArUco DICT_4X4_50 markers (IDs 0=TL, 1=TR, 2=BR, 3=BL)
ARUCO_SIZE_MM = 14.0
ARUCO_MARGIN_MM = 10.0

# Exact OpenCV DICT_4X4_1000_BYTES (IDs 0..3, 0-deg rotation)
# Verified against opencv/4.x predefined_dictionaries.hpp
ARUCO_4X4_50_BYTES: Dict[int, Tuple[int, int]] = {
    0: (181, 50),  # Top-Left
    1: (15, 154),  # Top-Right
    2: (51, 45),   # Bottom-Right
    3: (153, 70),  # Bottom-Left
}

# Marker top-left positions in mm
ARUCO_RECTS_MM: Dict[int, Tuple[float, float, float, float]] = {
    0: (ARUCO_MARGIN_MM, ARUCO_MARGIN_MM, ARUCO_MARGIN_MM + ARUCO_SIZE_MM, ARUCO_MARGIN_MM + ARUCO_SIZE_MM),
    1: (A4_W_MM - ARUCO_MARGIN_MM - ARUCO_SIZE_MM, ARUCO_MARGIN_MM, A4_W_MM - ARUCO_MARGIN_MM, ARUCO_MARGIN_MM + ARUCO_SIZE_MM),
    2: (A4_W_MM - ARUCO_MARGIN_MM - ARUCO_SIZE_MM, A4_H_MM - ARUCO_MARGIN_MM - ARUCO_SIZE_MM, A4_W_MM - ARUCO_MARGIN_MM, A4_H_MM - ARUCO_MARGIN_MM),
    3: (ARUCO_MARGIN_MM, A4_H_MM - ARUCO_MARGIN_MM - ARUCO_SIZE_MM, ARUCO_MARGIN_MM + ARUCO_SIZE_MM, A4_H_MM - ARUCO_MARGIN_MM),
}

# 7 columns x 8 rows = 56 cells
GRID_COLS = 7
GRID_ROWS = 8
GRID_LEFT_MM = 14.0
GRID_TOP_MM = 32.0
GRID_RIGHT_MM = A4_W_MM - 14.0   # 196.0 -> width 182.0 mm (26.0 mm/col)
GRID_BOTTOM_MM = A4_H_MM - 28.0  # 269.0 -> height 237.0 mm (~29.625 mm/row)

CELL_W_MM = (GRID_RIGHT_MM - GRID_LEFT_MM) / GRID_COLS
CELL_H_MM = (GRID_BOTTOM_MM - GRID_TOP_MM) / GRID_ROWS
CELL_HEADER_H_MM = 7.2           # Reference glyph + name bar at top of each cell
CELL_INNER_PAD_MM = 1.6          # Safety margin inside writing box to avoid border bleed

# Coral-red guide color (RGB 0..1) — maximally separated from black/blue ballpoint & graphite
GUIDE_COLOR_RGB = (0.95, 0.64, 0.61)  # #F2A29B


@dataclass(frozen=True)
class CellSpec:
    index: int
    row: int
    col: int
    char: str
    name: str
    category: str
    codepoint: str
    is_combining: bool
    cell_rect_mm: Tuple[float, float, float, float]      # (x0, y0, x1, y1) full cell
    write_rect_mm: Tuple[float, float, float, float]     # (x0, y0, x1, y1) inner ink box
    guide_box_mm: Tuple[float, float, float, float]      # Base-letter reference square (used for combining marks)


def mm_to_pt(mm: float) -> float:
    return mm * MM_TO_PT


def mm_to_px(mm: float, dpi: int = CANONICAL_DPI) -> float:
    return mm / 25.4 * dpi


def aruco_bits_6x6(marker_id: int) -> List[List[int]]:
    """Return 6x6 binary grid (0=black, 1=white) matching cv2.aruco.DICT_4X4_50."""
    b0, b1 = ARUCO_4X4_50_BYTES[marker_id]
    bits16 = f"{b0:08b}{b1:08b}"
    grid = [[0] * 6 for _ in range(6)]
    for r in range(4):
        for c in range(4):
            grid[r + 1][c + 1] = int(bits16[r * 4 + c])
    return grid


def aruco_centers_px(dpi: int = CANONICAL_DPI) -> Dict[int, Tuple[float, float]]:
    """Canonical center coordinates (x, y) in pixels of the 4 corner ArUco markers."""
    centers: Dict[int, Tuple[float, float]] = {}
    for mid, (x0, y0, x1, y1) in ARUCO_RECTS_MM.items():
        centers[mid] = (mm_to_px((x0 + x1) * 0.5, dpi), mm_to_px((y0 + y1) * 0.5, dpi))
    return centers


def build_cell_specs() -> List[CellSpec]:
    """Compute exact coordinates for all 56 native Meetei Mayek handwriting cells."""
    specs: List[CellSpec] = []
    for idx, (ch, name, cat) in enumerate(NATIVE_56_SPECS):
        row = idx // GRID_COLS
        col = idx % GRID_COLS
        x0 = GRID_LEFT_MM + col * CELL_W_MM
        y0 = GRID_TOP_MM + row * CELL_H_MM
        x1 = x0 + CELL_W_MM
        y1 = y0 + CELL_H_MM

        wx0 = x0 + CELL_INNER_PAD_MM
        wy0 = y0 + CELL_HEADER_H_MM + CELL_INNER_PAD_MM
        wx1 = x1 - CELL_INNER_PAD_MM
        wy1 = y1 - CELL_INNER_PAD_MM

        # Dotted base-letter square centered inside the writing box (for combining marks)
        w_box = wx1 - wx0
        h_box = wy1 - wy0
        g_size = min(w_box, h_box) * 0.44
        gx0 = wx0 + (w_box - g_size) * 0.42  # Slightly left-of-center to leave room for post-base Cheitap
        gy0 = wy0 + (h_box - g_size) * 0.50
        guide_box = (gx0, gy0, gx0 + g_size, gy0 + g_size)

        specs.append(
            CellSpec(
                index=idx,
                row=row,
                col=col,
                char=ch,
                name=name,
                category=cat,
                codepoint=f"U+{ord(ch):04X}",
                is_combining=ch in COMBINING_MARK_SET,
                cell_rect_mm=(x0, y0, x1, y1),
                write_rect_mm=(wx0, wy0, wx1, wy1),
                guide_box_mm=guide_box,
            )
        )
    return specs
