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
    merge_boxes_into_lines,
    should_invert_dark_mode,
)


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
