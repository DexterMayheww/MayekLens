"""Unit tests for the Phase 2.1 mobile OCR pipeline mirror (`scripts/verify_mobile_pipeline.py`)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from verify_mobile_pipeline import (  # noqa: E402
    TextBox,
    apply_meetei_headroom,
    carve_gutters_in_fg,
    compute_local_ink_map,
    detect_vertical_gutters,
    merge_boxes_into_lines,
    segment_columns_and_merge_lines,
    should_invert_dark_mode,
)
from mayek_ocr.postprocess import group_lines_to_paragraphs_and_sentences  # noqa: E402


def test_merge_boxes_into_lines_merges_fragments_and_absorbs_islands() -> None:
    raw = [
        # Line 1 split into 3 overlapping/adjacent word boxes + 1 tiny sub-glyph island
        TextBox(40, 42, 206, 78),
        TextBox(183, 42, 431, 81),
        TextBox(423, 44, 673, 79),
        TextBox(188, 50, 205, 70),  # tiny island inside line 1
        # Line 2 with isolated bottom diacritic island
        TextBox(38, 140, 460, 178),
        TextBox(260, 165, 282, 185),  # overlapping diacritic dot
    ]
    merged = merge_boxes_into_lines(raw)
    assert len(merged) == 2
    assert merged[0].x0 == 40 and merged[0].x1 == 673
    assert merged[1].x0 == 38 and merged[1].x1 == 460
    assert merged[1].y1 == 185


def test_merge_boxes_preserves_two_columns() -> None:
    raw = [
        TextBox(20, 40, 220, 74),
        TextBox(340, 41, 560, 75),  # gap = 120 > 1.85 * 34 (62.9) -> separate column
    ]
    merged = merge_boxes_into_lines(raw)
    assert len(merged) == 2


def test_apply_meetei_headroom_clamps_tight_neighbors() -> None:
    boxes = [
        TextBox(40, 40, 400, 72),
        TextBox(40, 78, 400, 110),  # tight 6px gap between lines
    ]
    padded = apply_meetei_headroom(boxes, orig_w=500, orig_h=200)
    assert len(padded) == 2
    # Top line gets full top headroom; bottom edge clamped near midpoint (75 + 2 = 77)
    assert padded[0].y0 < 40
    assert padded[0].y1 <= 77
    assert padded[1].y0 >= 73
    assert padded[1].y1 > 110


def test_should_invert_dark_mode_rules() -> None:
    # 1. Pure black dark-mode UI with crisp white interior strokes -> True
    dark_ui = np.zeros((64, 240, 3), dtype=np.float32)
    dark_ui[18:46, 20:220, :] = 245.0
    assert should_invert_dark_mode(dark_ui) is True

    # 2. Light mode white background with black text -> False
    light_ui = np.full((64, 240, 3), 250.0, dtype=np.float32)
    light_ui[18:46, 20:220, :] = 15.0
    assert should_invert_dark_mode(light_ui) is False

    # 3. Yellow MV subtitle on dark scene -> False (high foreground chroma)
    mv_yellow = np.full((64, 240, 3), [18.0, 22.0, 28.0], dtype=np.float32)
    mv_yellow[18:46, 20:220, :] = [255.0, 220.0, 40.0]
    assert should_invert_dark_mode(mv_yellow) is False

    # 4. White MV subtitle on warm brown blurred background -> False (high border chroma)
    mv_brown = np.full((64, 240, 3), [88.0, 48.0, 24.0], dtype=np.float32)
    mv_brown[18:46, 20:220, :] = 250.0
    assert should_invert_dark_mode(mv_brown) is False


def test_detect_vertical_gutters_3col_with_banner_vs_1col() -> None:
    # Build synthetic 3-column newspaper grayscale image (600x400) with 2-line full-width banner at top
    page = np.full((400, 600), 225.0, dtype=np.float32)
    # 2 banner lines spanning x=40..560
    page[18:44, 40:560] = 30.0
    page[56:82, 40:560] = 30.0
    # 3 body columns: [20..185], [210..385], [410..580] with 25px pure white gutters
    for y in range(110, 380, 28):
        page[y : y + 14, 20:185] = 35.0
        page[y : y + 14, 210:385] = 35.0
        page[y : y + 14, 410:580] = 35.0

    ink = compute_local_ink_map(page)
    gutters = detect_vertical_gutters(ink)
    assert len(gutters) == 2
    assert 180 <= gutters[0][0] <= 195 and 200 <= gutters[0][1] <= 215
    assert 380 <= gutters[1][0] <= 395 and 400 <= gutters[1][1] <= 415

    # Carving fg should keep banner intact while separating body columns
    fg = np.zeros((400, 600), dtype=bool)
    fg[18:44, 40:560] = True
    fg[110:124, 20:580] = True  # Simulated DBNet cross-column merge on body row 1
    carved = carve_gutters_in_fg(fg, ink, gutters)
    assert carved[30, 198]  # Banner stays uncut across gutter 0
    assert not carved[116, 198]  # Body row 1 IS cut cleanly at gutter 0
    assert not carved[116, 398]  # Body row 1 IS cut cleanly at gutter 1

    # Single-column page must return zero gutters
    page1 = np.full((400, 320), 225.0, dtype=np.float32)
    for y in range(30, 370, 28):
        page1[y : y + 14, 20:300] = 35.0
    assert detect_vertical_gutters(compute_local_ink_map(page1)) == []


def test_segment_columns_reading_order_and_postprocess() -> None:
    raw = [
        TextBox(40, 16, 560, 46),   # Banner
        TextBox(20, 110, 180, 134), # Col 0 L1
        TextBox(215, 110, 380, 134),# Col 1 L1
        TextBox(20, 150, 180, 174), # Col 0 L2
        TextBox(215, 150, 380, 174),# Col 1 L2
        TextBox(20, 190, 180, 214), # Col 0 L3
        TextBox(215, 190, 380, 214),# Col 1 L3
    ]
    seg = segment_columns_and_merge_lines(raw, orig_w=600, orig_h=400, gutters_orig=[(188, 208)])
    assert [b.column_id for b in seg] == [-1, 0, 0, 0, 1, 1, 1]
    assert seg[1].y0 < seg[2].y0 < seg[3].y0
    assert seg[4].y0 < seg[5].y0 < seg[6].y0

    # Postprocessor: banner is separate paragraph; mid-sentence Col 0 -> Col 1 flows cleanly
    boxes = [(b.x0, b.y0, b.x1, b.y1) for b in seg]
    texts = ["ꯍꯦꯗꯂꯥꯏꯟ", "ꯃꯅꯤꯄꯨꯔꯒꯤ", "ꯂꯩꯉꯥꯛꯅ", "ꯉꯁꯤ", "ꯑꯅꯧꯕ", "ꯄꯥꯎ", "ꯐꯣꯡꯗꯣꯛꯈ꯭ꯔꯦ꯫"]
    confs = [0.99] * 7
    cids = [b.column_id for b in seg]
    paras, sents = group_lines_to_paragraphs_and_sentences(boxes, texts, confs, column_ids=cids)
    assert len(paras) == 2
    assert paras[0].source_text == "ꯍꯦꯗꯂꯥꯏꯟ"
    assert paras[1].source_text == "ꯃꯅꯤꯄꯨꯔꯒꯤ ꯂꯩꯉꯥꯛꯅ ꯉꯁꯤ ꯑꯅꯧꯕ ꯄꯥꯎ ꯐꯣꯡꯗꯣꯛꯈ꯭ꯔꯦ꯫"
