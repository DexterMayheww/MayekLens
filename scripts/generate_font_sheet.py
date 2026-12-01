"""Generate a print-ready 300-DPI A4 56-Character Meetei Mayek ArUco Handwriting Sheet.

Features:
- Pure vector PDF via PyMuPDF (`fitz`) — zero heavy local dependencies.
- 4 OpenCV-exact `DICT_4X4_50` corner ArUco markers (IDs 0..3) for 1-click phone photo rectification.
- Coral-red (`#F2A29B`) faint dashed base-letter guides inside combining-mark cells:
  safe for BLACK pen, BLUE ballpoint pen, pencil, AND B&W college printouts.

Usage:
    python scripts/generate_font_sheet.py --out assets/MayekLens_56Char_Handwriting_Sheet_A4.pdf
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import urllib.request

import pymupdf as fitz  # PyMuPDF

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from mayek_ocr.data.sheet_layout import (
    A4_H_MM,
    A4_W_MM,
    ARUCO_RECTS_MM,
    CELL_HEADER_H_MM,
    GUIDE_COLOR_RGB,
    aruco_bits_6x6,
    build_cell_specs,
    mm_to_pt,
)
from mayek_ocr.unicode_grammar import MAPI_MAYEK

NOTO_MTEI_URL = (
    "https://raw.githubusercontent.com/notofonts/noto-fonts/main/"
    "hinted/ttf/NotoSansMeeteiMayek/NotoSansMeeteiMayek-Regular.ttf"
)
DEFAULT_FONT_PATH = REPO_ROOT / "assets" / "fonts" / "NotoSansMeeteiMayek-Regular.ttf"
DEFAULT_OUT_PDF = REPO_ROOT / "assets" / "MayekLens_56Char_Handwriting_Sheet_A4.pdf"


def ensure_noto_font(font_path: Path) -> Path:
    """Download the tiny 17 KB Noto Sans Meetei Mayek font if not already cached."""
    if font_path.exists() and font_path.stat().st_size > 10_000:
        return font_path
    font_path.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(NOTO_MTEI_URL, str(font_path))
    return font_path


def draw_aruco_marker(page: fitz.Page, marker_id: int, rect_mm: tuple[float, float, float, float]) -> None:
    x0, y0, x1, y1 = rect_mm
    grid = aruco_bits_6x6(marker_id)
    cell_mm = (x1 - x0) / 6.0

    # Crisp white quiet zone around marker
    qz = 1.5
    page.draw_rect(
        fitz.Rect(mm_to_pt(x0 - qz), mm_to_pt(y0 - qz), mm_to_pt(x1 + qz), mm_to_pt(y1 + qz)),
        color=None,
        fill=(1, 1, 1),
    )
    for r in range(6):
        for c in range(6):
            if grid[r][c] == 0:
                rx0 = mm_to_pt(x0 + c * cell_mm)
                ry0 = mm_to_pt(y0 + r * cell_mm)
                rx1 = mm_to_pt(x0 + (c + 1) * cell_mm)
                ry1 = mm_to_pt(y0 + (r + 1) * cell_mm)
                page.draw_rect(fitz.Rect(rx0, ry0, rx1, ry1), color=None, fill=(0, 0, 0))


def generate_sheet(out_pdf: Path, font_path: Path, also_png: bool = False) -> Path:
    font_path = ensure_noto_font(font_path)
    out_pdf.parent.mkdir(parents=True, exist_ok=True)

    doc = fitz.open()
    page = doc.new_page(width=mm_to_pt(A4_W_MM), height=mm_to_pt(A4_H_MM))

    # Register embedded Meetei Mayek font cleanly
    page.insert_font(fontname="NotoMtei", fontfile=str(font_path))

    # 1. Four Corner ArUco Markers
    for mid, rect_mm in ARUCO_RECTS_MM.items():
        draw_aruco_marker(page, mid, rect_mm)

    # 2. Minimalist Editorial Header (between Top-Left & Top-Right ArUco markers)
    title_x = mm_to_pt(29.0)
    page.insert_text(
        fitz.Point(title_x, mm_to_pt(15.0)),
        "MAYEKLENS  |  56-CHAR MEETEI MAYEK HANDWRITING SHEET",
        fontname="helv",
        fontsize=11.5,
        color=(0.08, 0.09, 0.11),
    )
    page.insert_text(
        fitz.Point(title_x, mm_to_pt(20.2)),
        "NIELIT Imphal R&D  •  Use BLACK or DARK BLUE pen (avoid red). Write naturally inside each box.",
        fontname="helv",
        fontsize=7.6,
        color=(0.32, 0.35, 0.40),
    )
    page.insert_text(
        fitz.Point(title_x, mm_to_pt(25.2)),
        "Writer ID: ______________    Pen: [ ] Ballpoint  [ ] Gel  [ ] Pencil    Date: ____/____/202_",
        fontname="helv",
        fontsize=7.6,
        color=(0.18, 0.20, 0.24),
    )

    # 3. 7x8 = 56 Character Cells
    kok_char = MAPI_MAYEK[0][0]  # ꯀ used as visual anchor in header preview for combining marks
    specs = build_cell_specs()

    for cell in specs:
        x0, y0, x1, y1 = cell.cell_rect_mm
        rect = fitz.Rect(mm_to_pt(x0), mm_to_pt(y0), mm_to_pt(x1), mm_to_pt(y1))
        header_bottom_pt = mm_to_pt(y0 + CELL_HEADER_H_MM)

        # Subtle header bar fill
        hdr_fill = (0.965, 0.968, 0.975) if not cell.is_combining else (0.992, 0.958, 0.955)
        page.draw_rect(
            fitz.Rect(mm_to_pt(x0), mm_to_pt(y0), mm_to_pt(x1), header_bottom_pt),
            color=None,
            fill=hdr_fill,
        )

        # Outer cell border & header divider
        page.draw_rect(rect, color=(0.72, 0.75, 0.79), width=0.55)
        page.draw_line(
            fitz.Point(mm_to_pt(x0), header_bottom_pt),
            fitz.Point(mm_to_pt(x1), header_bottom_pt),
            color=(0.82, 0.84, 0.88),
            width=0.45,
        )

        # Printed reference glyph in header left (combining marks shown attached to ꯀ for clarity)
        preview = (kok_char + cell.char) if cell.is_combining else cell.char
        page.insert_text(
            fitz.Point(mm_to_pt(x0 + 1.8), mm_to_pt(y0 + 5.2)),
            preview,
            fontname="NotoMtei",
            fontsize=11.0,
            color=(0.06, 0.07, 0.09),
        )

        # Name + Unicode codepoint in header right
        short_name = cell.name.replace(" Lonsum", " (L)")
        page.insert_text(
            fitz.Point(mm_to_pt(x0 + 9.2), mm_to_pt(y0 + 3.2)),
            short_name,
            fontname="helv",
            fontsize=5.6,
            color=(0.15, 0.17, 0.21),
        )
        page.insert_text(
            fitz.Point(mm_to_pt(x0 + 9.2), mm_to_pt(y0 + 6.0)),
            cell.codepoint,
            fontname="helv",
            fontsize=4.9,
            color=(0.45, 0.48, 0.54),
        )

        # Faint coral-red dashed base-letter square inside combining-mark writing boxes
        if cell.is_combining:
            gx0, gy0, gx1, gy1 = cell.guide_box_mm
            page.draw_rect(
                fitz.Rect(mm_to_pt(gx0), mm_to_pt(gy0), mm_to_pt(gx1), mm_to_pt(gy1)),
                color=GUIDE_COLOR_RGB,
                width=0.65,
                dashes="[2 2] 0",
            )
            # Tiny baseline tick so writer draws mark in natural position relative to base square
            page.insert_text(
                fitz.Point(mm_to_pt(gx0 + 1.6), mm_to_pt(gy1 - 2.3)),
                "base",
                fontname="helv",
                fontsize=4.4,
                color=GUIDE_COLOR_RGB,
            )

    # 4. Crisp Footer (between Bottom-Left & Bottom-Right ArUco markers)
    page.insert_text(
        fitz.Point(mm_to_pt(29.0), mm_to_pt(A4_H_MM - 17.5)),
        "Combining-mark cells (pink header): draw ONLY the vowel/tone/Apun mark around the faint dashed 'base' box.",
        fontname="helv",
        fontsize=6.8,
        color=(0.40, 0.42, 0.48),
    )
    page.insert_text(
        fitz.Point(mm_to_pt(29.0), mm_to_pt(A4_H_MM - 12.5)),
        "Auto-Rectification Sheet v2.0  •  ArUco DICT_4X4_50 (IDs 0-3)  •  B&W & Color Printer Compatible",
        fontname="helv",
        fontsize=6.4,
        color=(0.52, 0.55, 0.60),
    )

    doc.save(str(out_pdf), deflate=True)

    if also_png:
        png_path = out_pdf.with_suffix(".png")
        pix = page.get_pixmap(dpi=150)
        pix.save(str(png_path))

    doc.close()
    return out_pdf


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate 56-Char Meetei Mayek ArUco A4 Sheet PDF.")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_PDF)
    parser.add_argument("--font", type=Path, default=DEFAULT_FONT_PATH)
    parser.add_argument("--png", action="store_true", help="Also export a 150-DPI preview PNG.")
    args = parser.parse_args()
    out = generate_sheet(args.out, args.font, also_png=args.png)
    print(f"Generated A4 handwriting sheet: {out} ({out.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
