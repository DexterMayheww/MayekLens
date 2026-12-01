"""Tests for 56-Char A4 ArUco sheet geometry, PDF generation, and perspective-warp extraction round-trip."""

from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mayek_ocr.data.sheet_layout import A4_H_MM, A4_W_MM, aruco_bits_6x6, build_cell_specs
from mayek_ocr.data.corpus_builder import generate_rare_orthographic_drills
from mayek_ocr.training.decode import compute_ocr_metrics
from mayek_ocr.unicode_grammar import MeeteiMayekVocab


def test_sheet_layout_has_56_non_overlapping_cells():
    specs = build_cell_specs()
    assert len(specs) == 56
    combining_count = sum(1 for c in specs if c.is_combining)
    # 8 Cheitap + 1 Lum + 1 Apun = 10 combining marks with coral-red base guides
    assert combining_count == 10
    for c in specs:
        x0, y0, x1, y1 = c.cell_rect_mm
        assert 0 < x0 < x1 < A4_W_MM
        assert 0 < y0 < y1 < A4_H_MM
        wx0, wy0, wx1, wy1 = c.write_rect_mm
        assert x0 < wx0 < wx1 < x1
        assert y0 < wy0 < wy1 < y1


def test_aruco_6x6_has_black_outer_border():
    for mid in range(4):
        grid = aruco_bits_6x6(mid)
        assert len(grid) == 6 and all(len(row) == 6 for row in grid)
        # Outer 1-cell border must be all black (0)
        assert all(grid[0][c] == 0 for c in range(6))
        assert all(grid[5][c] == 0 for c in range(6))
        assert all(grid[r][0] == 0 and grid[r][5] == 0 for r in range(6))


def test_rare_drills_are_orthotactically_valid():
    vocab = MeeteiMayekVocab()
    drills = generate_rare_orthographic_drills(vocab, count=100, seed=7)
    assert len(drills) >= 95
    for line in drills:
        ok, err = vocab.validate_orthotactics(line)
        assert ok, f"Invalid drill {line!r}: {err}"


def test_ocr_metrics_diacritic_error_rate():
    m = compute_ocr_metrics(["ꯃꯤꯇꯩ", "ꯀꯥꯪ"], ["ꯃꯤꯇꯩ", "ꯀꯥ"])
    assert 0.0 < m["cer"] < 0.25
    assert m["diacritic_er"] > 0.0


def test_aruco_extraction_roundtrip_on_rendered_pdf(tmp_path: Path):
    """Full end-to-end test on Colab/env with OpenCV + PyMuPDF: render PDF -> draw blue/black ink -> tilt -> extract."""
    cv2 = pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")
    pymupdf = pytest.importorskip("pymupdf")

    from mayek_ocr.data.sheet_layout import mm_to_px
    from mayek_ocr.data.sheet_to_font import extract_sheet_glyphs

    pdf_path = Path(__file__).resolve().parents[1] / "assets" / "MayekLens_56Char_Handwriting_Sheet_A4.pdf"
    if not pdf_path.exists():
        pytest.skip("Run scripts/generate_font_sheet.py first to generate A4 PDF.")

    doc = pymupdf.open(str(pdf_path))
    pix = doc[0].get_pixmap(dpi=200)
    img_rgb = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)[:, :, :3].copy()
    doc.close()

    img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)

    # Simulate a student writing with BLUE ballpoint pen in cells 0 (Kok) and 35 (Onap combining cell)
    specs = build_cell_specs()
    blue_pen_bgr = (180, 75, 25)
    for idx in (0, 35, 45):
        wx0, wy0, wx1, wy1 = [int(round(mm_to_px(v, dpi=200))) for v in specs[idx].write_rect_mm]
        cx, cy = (wx0 + wx1) // 2, (wy0 + wy1) // 2
        cv2.circle(img_bgr, (cx, cy), 18, blue_pen_bgr, thickness=4)

    # Apply mild perspective tilt simulating a handheld phone photo
    h, w = img_bgr.shape[:2]
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst = np.float32([[35, 25], [w - 20, 45], [w - 40, h - 20], [15, h - 35]])
    tilted = cv2.warpPerspective(img_bgr, cv2.getPerspectiveTransform(src, dst), (w, h), borderValue=(220, 220, 220))

    res = extract_sheet_glyphs(tilted, out_dir=tmp_path, dpi=200, glyph_size=96)
    assert res.markers_found == 4
    # Must detect our 3 blue-pen strokes while suppressing empty coral-red combining guide boxes!
    assert res.filled_count == 3, f"Expected 3 filled cells (coral guides stripped), got {res.filled_count}"
    assert (tmp_path / "contact_sheet_56.png").exists()
