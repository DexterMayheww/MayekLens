"""Exact Python mirror of the MayekLens Android ONNX pipeline for pre-APK verification.

Mirrors the Phase 2.1 Kotlin implementations 1:1:
1. `DbNetDetector.kt`: BGR ImageNet normalization, optional 2x2 dilation, 4-connected BFS,
   symmetric unclip expansion, pre-recognition horizontal line merging (`mergeBoxesIntoLines`),
   and neighbor-safe Meetei Mayek diacritic headroom padding.
2. `MayekFormerRecognizer.kt`: aspect-preserving H=64 resize, safe dark-mode auto-polarity
   inversion (strictly grayscale/uniform dark UI, leaving colorful MV subtitles untouched),
   median-edge right-padding (`dataset.py:89`), and dynamic width alignment.
3. `MeeteiVocab.kt`: greedy CTC collapse + canonical orthotactic repair matching
   `unicode_grammar.py` (including Lum after Lonsum, Nung+Lum order, and dangling Apun strip).

Usage (on Colab):
    python scripts/verify_mobile_pipeline.py \
        --models-dir /content/drive/MyDrive/MayekLens/releases/mobile_onnx \
        --fonts-dir /content/MayekLens/fonts \
        --clippings-dir /content/work/clippings
"""

from __future__ import annotations

import argparse
from collections import deque
from dataclasses import dataclass
import json
import math
from pathlib import Path
from statistics import median
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import onnxruntime as ort

from mayek_ocr.postprocess import OCRLine, filter_meetei_noise_lines, group_lines_to_paragraphs_and_sentences
from mayek_ocr.training.decode import compute_ocr_metrics
from mayek_ocr.unicode_grammar import (
    BLANK_ID,
    BOS_ID,
    EOS_ID,
    MASK_ID,
    PAD_ID,
    MeeteiMayekVocab,
)

SPECIAL_IDS = {BLANK_ID, PAD_ID, BOS_ID, EOS_ID, MASK_ID}


@dataclass(frozen=True)
class TextBox:
    x0: int
    y0: int
    x1: int
    y1: int
    column_id: int = 0

    @property
    def width(self) -> int:
        return max(1, self.x1 - self.x0)

    @property
    def height(self) -> int:
        return max(1, self.y1 - self.y0)

    @property
    def y_center(self) -> float:
        return 0.5 * (self.y0 + self.y1)

    @property
    def area(self) -> int:
        return self.width * self.height


# ---------------------------------------------------------------------------
# 1. Exact Mirror of DbNetDetector.kt (v2.1.0 buggy vs v2.1.1 fixed)
# ---------------------------------------------------------------------------


def merge_boxes_into_lines(
    raw_boxes: Sequence[TextBox],
    max_padded_aspect: float = 17.0,
    max_gap_ratio: float = 1.85,
) -> List[TextBox]:
    """Merge horizontally adjacent / overlapping word fragments on the same visual row
    and absorb tiny sub-glyph / diacritic islands contained inside larger line boxes.

    Mirrors `DbNetDetector.mergeBoxesIntoLines()` BEFORE diacritic headroom padding & cropping.
    """
    if len(raw_boxes) <= 1:
        return list(raw_boxes)

    # Step 1: Cluster boxes into visual rows (tallest/widest first so tiny diacritic islands don't anchor rows)
    ordered = sorted(raw_boxes, key=lambda b: (-b.height, b.y_center, b.x0))
    rows: List[List[TextBox]] = []
    for box in ordered:
        best_row: Optional[List[TextBox]] = None
        best_dist = float("inf")
        for row in rows:
            ref_y = sum(r.y_center for r in row) / len(row)
            ref_h = float(median([r.height for r in row]))
            min_h = min(ref_h, float(box.height))
            max_h = max(ref_h, float(box.height))
            if max_h > 2.1 * max(1.0, min_h):
                continue
            dy = abs(box.y_center - ref_y)
            if dy <= 0.55 * max(ref_h, float(box.height)) and dy < best_dist:
                best_dist = dy
                best_row = row
        if best_row is not None:
            best_row.append(box)
        else:
            rows.append([box])

    rows.sort(key=lambda r: sum(b.y_center for b in r) / len(r))
    merged: List[TextBox] = []
    for row in rows:
        row.sort(key=lambda b: b.x0)
        cur = row[0]
        for nxt in row[1:]:
            gap_x = nxt.x0 - cur.x1
            ref_h = min(cur.height, nxt.height)
            u_x0 = min(cur.x0, nxt.x0)
            u_y0 = min(cur.y0, nxt.y0)
            u_x1 = max(cur.x1, nxt.x1)
            u_y1 = max(cur.y1, nxt.y1)
            u_h = max(1, u_y1 - u_y0)
            est_padded_h = u_h + max(7, int(u_h * 0.25)) + max(6, int(u_h * 0.22))
            padded_aspect = max(1, u_x1 - u_x0) / float(est_padded_h)
            is_overlapping = gap_x <= 0.30 * ref_h
            if is_overlapping or (gap_x <= max_gap_ratio * ref_h and padded_aspect <= max_padded_aspect):
                cur = TextBox(u_x0, u_y0, u_x1, u_y1)
            else:
                merged.append(cur)
                cur = nxt
        merged.append(cur)

    # Step 2: Absorb tiny diacritic / single-glyph islands overlapping >= 45% with a larger line box
    by_area = sorted(merged, key=lambda b: b.area, reverse=True)
    kept: List[TextBox] = []
    for box in by_area:
        absorbed = False
        for i, big in enumerate(kept):
            ix0 = max(box.x0, big.x0)
            iy0 = max(box.y0, big.y0)
            ix1 = min(box.x1, big.x1)
            iy1 = min(box.y1, big.y1)
            inter = max(0, ix1 - ix0) * max(0, iy1 - iy0)
            if inter >= 0.45 * box.area:
                # Expand big box vertically if this was an isolated top/bottom diacritic belonging to it
                if box.height <= 0.85 * big.height and (max(box.y1, big.y1) - min(box.y0, big.y0)) <= 1.55 * big.height:
                    kept[i] = TextBox(
                        min(big.x0, box.x0),
                        min(big.y0, box.y0),
                        max(big.x1, box.x1),
                        max(big.y1, box.y1),
                    )
                absorbed = True
                break
        if not absorbed:
            kept.append(box)

    kept.sort(key=lambda b: (b.y_center, b.x0))
    return kept


def apply_meetei_headroom(
    boxes: Sequence[TextBox],
    orig_w: int,
    orig_h: int,
    *,
    col_bounds: Optional[Tuple[int, int]] = None,
) -> List[TextBox]:
    """Apply generous Meetei Mayek diacritic headroom (`Nung` ꯪ + `Unap` ꯨ + `Apun` ꯭)
    while preventing vertical bleed into tightly stacked adjacent lines."""
    if not boxes:
        return []

    min_x_bound = col_bounds[0] if col_bounds is not None else 0
    max_x_bound = col_bounds[1] if col_bounds is not None else orig_w

    padded: List[List[int]] = []
    for b in boxes:
        line_h = max(1, b.height)
        pad_top = max(7, int(line_h * 0.24))
        pad_bot = max(7, int(line_h * 0.28))
        pad_side = max(6, int(line_h * 0.16))
        padded.append([
            max(min_x_bound, b.x0 - pad_side),
            max(0, b.y0 - pad_top),
            min(max_x_bound, b.x1 + pad_side),
            min(orig_h, b.y1 + pad_bot),
        ])

    # Neighbor-safe vertical clamping: never cut into core box [y0, y1] and prevent bleed into tight neighbors
    n = len(boxes)
    for i in range(n):
        for j in range(i + 1, n):
            a, b = boxes[i], boxes[j]
            h_inter = min(a.x1, b.x1) - max(a.x0, b.x0)
            if h_inter < 0.25 * min(a.width, b.width):
                continue
            if a.y_center <= b.y_center:
                upper_i, lower_i = i, j
                upper_raw, lower_raw = a, b
            else:
                upper_i, lower_i = j, i
                upper_raw, lower_raw = b, a
            if lower_raw.y_center <= upper_raw.y_center + 0.45 * min(upper_raw.height, lower_raw.height):
                continue
            if lower_raw.y0 >= upper_raw.y1:
                mid_y = int(round(upper_raw.y1 * 0.45 + lower_raw.y0 * 0.55))
                padded[upper_i][3] = max(upper_raw.y1, min(padded[upper_i][3], mid_y + 2))
                padded[lower_i][1] = min(lower_raw.y0, max(padded[lower_i][1], mid_y - 2))
            else:
                # Tightly stacked / slightly overlapping DBNet unclip boxes: cap extra padding to prevent neighbor bleed
                u_cap = min(orig_h, upper_raw.y1 + max(4, int(upper_raw.height * 0.12)))
                l_cap = max(0, lower_raw.y0 - max(4, int(lower_raw.height * 0.08)))
                padded[upper_i][3] = min(padded[upper_i][3], u_cap)
                padded[lower_i][1] = max(padded[lower_i][1], l_cap)

    out: List[TextBox] = []
    for src, (x0, y0, x1, y1) in zip(boxes, padded):
        if x1 - x0 >= 10 and y1 - y0 >= 10:
            out.append(TextBox(x0, y0, x1, y1, column_id=src.column_id))
    return out


def compute_local_ink_map(gray: np.ndarray) -> np.ndarray:
    """Compute binary ink mask via O(H*W) 2D integral-image box-mean subtraction (zero OpenCV!).

    Works identically on light newsprint (dark ink on warm paper) and dark-mode UI (light text on black).
    """
    h, w = gray.shape
    radius = max(10, int(round(min(h, w) * 0.045)))
    # 2D integral image (padded with 1 top row and 1 left col of zeros)
    integ = np.zeros((h + 1, w + 1), dtype=np.float64)
    integ[1:, 1:] = np.cumsum(np.cumsum(gray.astype(np.float64), axis=0), axis=1)

    ys = np.arange(h)
    xs = np.arange(w)
    y0 = np.maximum(0, ys - radius)
    y1 = np.minimum(h, ys + radius + 1)
    x0 = np.maximum(0, xs - radius)
    x1 = np.minimum(w, xs + radius + 1)

    box_sum = (
        integ[y1[:, None], x1[None, :]]
        - integ[y0[:, None], x1[None, :]]
        - integ[y1[:, None], x0[None, :]]
        + integ[y0[:, None], x0[None, :]]
    )
    areas = ((y1 - y0)[:, None] * (x1 - x0)[None, :]).astype(np.float64)
    bg = (box_sum / np.maximum(1.0, areas)).astype(np.float32)

    diff = np.abs(gray - bg)
    p95 = float(np.percentile(diff[::2, ::2], 95)) if (h >= 8 and w >= 8) else float(np.percentile(diff, 95))
    thresh = max(20.0, min(42.0, p95 * 0.32))
    return diff >= thresh


def detect_vertical_gutters(
    ink: np.ndarray,
    fg_mask: Optional[np.ndarray] = None,
) -> List[Tuple[int, int]]:
    """Detect pure-background vertical column gutters in multi-column newspaper layouts.

    Returns list of `(gx0, gx1)` intervals in `ink` coordinates (empty for 1-column layouts).
    """
    map_h, map_w = ink.shape
    if map_h < 32 or map_w < 64:
        return []

    if fg_mask is not None:
        ys_fg = np.where(fg_mask.any(axis=1))[0]
        if len(ys_fg) < 20:
            return []
        y0_all, y1_all = int(ys_fg[0]), int(ys_fg[-1]) + 1
    else:
        y0_all, y1_all = 0, map_h

    span_y = y1_all - y0_all
    if span_y < 30:
        return []

    def _find_in_band(by0: int, by1: int) -> List[Tuple[int, int]]:
        if by1 - by0 < 30:
            return []
        col_d = ink[by0:by1, :].mean(axis=0)
        act = np.where(col_d > 0.03)[0]
        if len(act) < 30:
            return []
        cx0, cx1 = int(act[0]), int(act[-1])
        cspan = cx1 - cx0
        if cspan < 40:
            return []
        min_gw = max(11, int(round(cspan * 0.014)))
        sx0 = cx0 + int(0.14 * cspan)
        sx1 = cx1 - int(0.14 * cspan)

        valleys: List[Tuple[int, int]] = []
        in_v = False
        vs = 0
        for x in range(sx0, sx1):
            if col_d[x] <= 0.018:
                if not in_v:
                    in_v = True
                    vs = x
            else:
                if in_v:
                    in_v = False
                    if x - vs >= min_gw:
                        valleys.append((vs, x))
        if in_v and (sx1 - vs) >= min_gw:
            valleys.append((vs, sx1))

        # Verify each column has real multi-row vertical coverage (rejects ragged-right 1-column tail spaces!)
        band_ink = ink[by0:by1, :]
        active_y = band_ink[:, cx0:cx1].any(axis=1)
        total_active_y = int(active_y.sum())
        if total_active_y < 24:
            return []

        def _col_valid(x_start: int, x_end: int) -> bool:
            if (x_end - x_start) < 0.16 * cspan:
                return False
            if float(col_d[x_start:x_end].mean()) <= 0.035:
                return False
            col_active_y = int((band_ink[:, x_start:x_end].any(axis=1) & active_y).sum())
            return (col_active_y / float(total_active_y)) >= 0.45

        res: List[Tuple[int, int]] = []
        prev_x = cx0
        for vx0, vx1 in valleys:
            if _col_valid(prev_x, vx0):
                res.append((vx0, vx1))
                prev_x = vx1
        if res and not _col_valid(res[-1][1], cx1):
            res.pop()
        return res

    best: List[Tuple[int, int]] = []
    for by0, by1 in (
        (y0_all, y1_all),
        (y0_all + int(0.24 * span_y), y1_all),
        (y0_all + int(0.24 * span_y), y1_all - int(0.16 * span_y)),
    ):
        cand = _find_in_band(by0, by1)
        if len(cand) > len(best):
            best = cand
    return best


def carve_gutters_in_fg(
    fg: np.ndarray,
    ink: np.ndarray,
    gutters_map: Sequence[Tuple[int, int]],
) -> np.ndarray:
    """Zero out verified white column gutters inside DBNet's foreground mask BEFORE BFS,
    while preserving full-width headlines/banners whose ink crosses the gutter."""
    if not gutters_map:
        return fg
    out = fg.copy()
    win = np.ones(11, dtype=np.float32) / 11.0
    for gx0, gx1 in gutters_map:
        row_ink = ink[:, gx0:gx1].mean(axis=1).astype(np.float32)
        smooth_ink = np.convolve(row_ink, win, mode="same")
        clear_rows = smooth_ink <= 0.09
        out[clear_rows, gx0:gx1] = False
    return out


def segment_columns_and_merge_lines(
    raw_boxes: Sequence[TextBox],
    orig_w: int,
    orig_h: int,
    gutters_orig: Sequence[Tuple[int, int]] = (),
) -> List[TextBox]:
    """Partition raw boxes into [Top Banners (-1)] -> [Col 0..K-1] -> [Bottom Footers (100)],
    merging lines and applying headroom strictly within each column zone."""
    if not raw_boxes:
        return []
    if not gutters_orig:
        merged = merge_boxes_into_lines(raw_boxes)
        return apply_meetei_headroom(merged, orig_w, orig_h)

    gutters_with_mid = [(g0, g1, (g0 + g1) // 2) for g0, g1 in gutters_orig]
    n_cols = len(gutters_with_mid) + 1
    col_bounds: List[Tuple[int, int]] = []
    prev_x = 0
    for _, _, gmid in gutters_with_mid:
        col_bounds.append((prev_x, gmid))
        prev_x = gmid
    col_bounds.append((prev_x, orig_w))

    banner_boxes: List[TextBox] = []
    col_raw: List[List[TextBox]] = [[] for _ in range(n_cols)]
    for b in raw_boxes:
        er = int(b.height * 0.15)
        bx0_core, bx1_core = b.x0 + er, b.x1 - er
        crosses = any(bx0_core < gx0 and bx1_core > gx1 for gx0, gx1, _ in gutters_with_mid)
        if crosses:
            banner_boxes.append(b)
        else:
            cx = 0.5 * (b.x0 + b.x1)
            cid = 0
            for i, (c0, c1) in enumerate(col_bounds):
                if c0 <= cx <= c1:
                    cid = i
                    break
            c0, c1 = col_bounds[cid]
            cb = TextBox(max(b.x0, c0), b.y0, min(b.x1, c1), b.y1, column_id=cid)
            if cb.width >= 10:
                col_raw[cid].append(cb)

    all_body_ys = [b.y_center for cl in col_raw for b in cl]
    body_mid_y = float(median(all_body_ys)) if all_body_ys else orig_h * 0.5
    top_banners = [TextBox(b.x0, b.y0, b.x1, b.y1, column_id=-1) for b in banner_boxes if b.y_center < body_mid_y]
    bot_banners = [TextBox(b.x0, b.y0, b.x1, b.y1, column_id=100) for b in banner_boxes if b.y_center >= body_mid_y]

    merged_cols: List[List[TextBox]] = []
    for cid in range(n_cols):
        if col_raw[cid]:
            m = [TextBox(b.x0, b.y0, b.x1, b.y1, column_id=cid) for b in merge_boxes_into_lines(col_raw[cid])]
            merged_cols.append(apply_meetei_headroom(m, orig_w, orig_h, col_bounds=col_bounds[cid]))
        else:
            merged_cols.append([])

    # Guard against accidental false multi-column split: require >= 3 lines in at least 2 body columns
    populated_cols = sum(1 for mc in merged_cols if len(mc) >= 3)
    if populated_cols < 2:
        merged = merge_boxes_into_lines(raw_boxes)
        return apply_meetei_headroom(merged, orig_w, orig_h)

    result: List[TextBox] = []
    if top_banners:
        m = [TextBox(b.x0, b.y0, b.x1, b.y1, column_id=-1) for b in merge_boxes_into_lines(top_banners)]
        result.extend(apply_meetei_headroom(m, orig_w, orig_h))
    for mc in merged_cols:
        result.extend(mc)
    if bot_banners:
        m = [TextBox(b.x0, b.y0, b.x1, b.y1, column_id=100) for b in merge_boxes_into_lines(bot_banners)]
        result.extend(apply_meetei_headroom(m, orig_w, orig_h))
    return result


class DbNetDetectorMirror:
    def __init__(self, onnx_path: Path) -> None:
        self.sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        self.in_name = self.sess.get_inputs()[0].name

    def detect_boxes(
        self,
        img: Image.Image,
        *,
        use_bgr: bool = True,
        use_dilation: bool = True,
        merge_lines: bool = True,
        max_side: int = 960,
        prob_thresh: float = 0.28,
        box_thresh: float = 0.45,
    ) -> List[TextBox]:
        rgb = img.convert("RGB")
        orig_w, orig_h = rgb.size
        if orig_w < 8 or orig_h < 8:
            return []

        scale = max_side / float(max(orig_w, orig_h)) if max(orig_w, orig_h) > max_side else 1.0
        dst_w = max(32, int(math.ceil((orig_w * scale) / 32.0) * 32))
        dst_h = max(32, int(math.ceil((orig_h * scale) / 32.0) * 32))
        resized = rgb if (dst_w == orig_w and dst_h == orig_h) else rgb.resize((dst_w, dst_h), Image.Resampling.BILINEAR)

        arr_rgb = np.asarray(resized, dtype=np.float32)  # [H, W, 3] RGB
        arr = arr_rgb / 255.0
        if use_bgr:
            arr = arr[:, :, ::-1]  # BGR matching RapidOCR / PaddleOCR
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        norm = ((arr - mean) / std).transpose(2, 0, 1)[None, ...].astype(np.float32)

        prob_map = self.sess.run(None, {self.in_name: norm})[0]
        prob_map = prob_map.reshape(prob_map.shape[-2], prob_map.shape[-1])
        map_h, map_w = prob_map.shape

        fg = prob_map >= prob_thresh
        if use_dilation:
            # Pure-array 2x2 morphological dilation matching RapidOCR `use_dilation=True`
            dil = fg.copy()
            dil[:-1, :] |= fg[1:, :]
            dil[:, :-1] |= fg[:, 1:]
            dil[:-1, :-1] |= fg[1:, 1:]
            fg = dil

        sx = orig_w / float(map_w)
        sy = orig_h / float(map_h)

        gutters_orig: List[Tuple[int, int]] = []
        if merge_lines:
            gray = 0.299 * arr_rgb[:, :, 0] + 0.587 * arr_rgb[:, :, 1] + 0.114 * arr_rgb[:, :, 2]
            if gray.shape != (map_h, map_w):
                gray = np.asarray(
                    Image.fromarray(gray.astype(np.uint8)).resize((map_w, map_h), Image.Resampling.BILINEAR),
                    dtype=np.float32,
                )
            ink = compute_local_ink_map(gray)
            gutters_map = detect_vertical_gutters(ink, fg_mask=fg)
            if gutters_map:
                fg = carve_gutters_in_fg(fg, ink, gutters_map)
                gutters_orig = [(int(round(g0 * sx)), int(round(g1 * sx))) for g0, g1 in gutters_map]

        visited = np.zeros((map_h, map_w), dtype=bool)

        raw_boxes: List[TextBox] = []
        ys, xs = np.where(fg)
        for y0, x0 in zip(ys.tolist(), xs.tolist()):
            if visited[y0, x0]:
                continue
            q = deque([(y0, x0)])
            visited[y0, x0] = True
            min_x = max_x = x0
            min_y = max_y = y0
            score_sum = 0.0
            cnt = 0
            while q:
                cy, cx = q.popleft()
                score_sum += float(prob_map[cy, cx])
                cnt += 1
                if cx < min_x:
                    min_x = cx
                if cx > max_x:
                    max_x = cx
                if cy < min_y:
                    min_y = cy
                if cy > max_y:
                    max_y = cy
                for ny, nx in ((cy, cx - 1), (cy, cx + 1), (cy - 1, cx), (cy + 1, cx)):
                    if 0 <= ny < map_h and 0 <= nx < map_w and not visited[ny, nx] and fg[ny, nx]:
                        visited[ny, nx] = True
                        q.append((ny, nx))

            if cnt < 12:
                continue
            if (score_sum / cnt) < box_thresh:
                continue

            bw = float(max_x - min_x + 1)
            bh = float(max_y - min_y + 1)
            if bw < 3.0 or bh < 3.0:
                continue
            expand = (bw * bh * 1.55) / (2.0 * (bw + bh))
            if merge_lines:
                ox0 = max(0, int(round((min_x - expand * 0.95) * sx)))
                ox1 = min(orig_w, int(round((max_x + 1 + expand * 0.95) * sx)))
                oy0 = max(0, int(round((min_y - expand * 1.05) * sy)))
                oy1 = min(orig_h, int(round((max_y + 1 + expand * 1.05) * sy)))
                if ox1 - ox0 >= 8 and oy1 - oy0 >= 8:
                    raw_boxes.append(TextBox(ox0, oy0, ox1, oy1))
            else:
                # Legacy v2.1.0 buggy behavior (for A/B comparison)
                ox0 = int(round((min_x - expand * 0.85) * sx))
                ox1 = int(round((max_x + 1 + expand * 0.85) * sx))
                oy0 = int(round((min_y - expand * 0.70) * sy))
                oy1 = int(round((max_y + 1 + expand * 0.70) * sy))
                lh = max(1, oy1 - oy0)
                ox0 = max(0, ox0 - max(4, int(lh * 0.16)))
                ox1 = min(orig_w, ox1 + max(4, int(lh * 0.16)))
                oy0 = max(0, oy0 - max(7, int(lh * 0.26)))
                oy1 = min(orig_h, oy1 + max(4, int(lh * 0.14)))
                if ox1 - ox0 >= 10 and oy1 - oy0 >= 10:
                    raw_boxes.append(TextBox(ox0, oy0, ox1, oy1))

        if not raw_boxes and orig_w >= 24 and orig_h >= 16:
            return [TextBox(0, 0, orig_w, orig_h)]

        if merge_lines:
            return segment_columns_and_merge_lines(raw_boxes, orig_w, orig_h, gutters_orig=gutters_orig)
        raw_boxes.sort(key=lambda b: (b.y0 // 24, b.x0))
        return raw_boxes


# ---------------------------------------------------------------------------
# 2. Exact Mirror of MayekFormerRecognizer.kt (median-edge + safe dark-mode invert)
# ---------------------------------------------------------------------------


def should_invert_dark_mode(arr_rgb: np.ndarray) -> bool:
    """Detect grayscale dark-mode UI screenshots (light text on uniform dark background).

    Strictly rejects colorful MV subtitles (yellow text, vivid scenes, noisy backgrounds).
    """
    h, w, _ = arr_rgb.shape
    if h < 12 or w < 12:
        return False

    # 2px outer border
    top = arr_rgb[:2, :, :].reshape(-1, 3)
    bot = arr_rgb[-2:, :, :].reshape(-1, 3)
    left = arr_rgb[2:-2, :2, :].reshape(-1, 3)
    right = arr_rgb[2:-2, -2:, :].reshape(-1, 3)
    border = np.concatenate([top, bot, left, right], axis=0)

    b_lum = 0.299 * border[:, 0] + 0.587 * border[:, 1] + 0.114 * border[:, 2]
    b_chroma = border.max(axis=1) - border.min(axis=1)
    border_lum = float(np.median(b_lum))
    border_spread = float(np.percentile(b_lum, 85) - np.percentile(b_lum, 15))
    border_chroma = float(np.median(b_chroma))

    if border_lum >= 75.0 or border_chroma >= 24.0 or border_spread >= 35.0:
        return False

    # Interior region
    iy0, iy1 = min(6, h // 4), max(h - 6, 3 * h // 4)
    ix0, ix1 = min(4, w // 4), max(w - 4, 3 * w // 4)
    interior = arr_rgb[iy0:iy1, ix0:ix1, :].reshape(-1, 3)
    if interior.size == 0:
        return False

    i_lum = 0.299 * interior[:, 0] + 0.587 * interior[:, 1] + 0.114 * interior[:, 2]
    p92 = float(np.percentile(i_lum, 92))
    if p92 <= border_lum + 70.0:
        return False

    bright = interior[i_lum >= border_lum + 60.0]
    if bright.shape[0] < 8:
        return False
    fg_chroma = float(np.median(bright.max(axis=1) - bright.min(axis=1)))
    return fg_chroma < 30.0


class MayekFormerMirror:
    BUCKETS = (128, 256, 384, 512, 768)

    def __init__(self, onnx_path: Path, vocab: MeeteiMayekVocab) -> None:
        self.sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        self.vocab = vocab

    def recognize(
        self,
        crop: Image.Image,
        *,
        median_pad: bool = True,
        auto_dark_invert: bool = True,
        dynamic_w32: bool = True,
    ) -> Tuple[str, float, bool, int]:
        rgb = crop.convert("RGB")
        scale = 64.0 / max(rgb.height, 1)
        nw = min(768, max(16, int(round(rgb.width * scale))))
        if dynamic_w32:
            # Give +16px right margin for CTC trailing blank stability while still saving ~18% compute
            bw = min(768, max(96, ((nw + 16 + 31) // 32) * 32))
        else:
            bw = next((b for b in self.BUCKETS if nw <= b), self.BUCKETS[-1])

        resized = rgb.resize((nw, 64), Image.Resampling.BILINEAR)
        r_arr = np.asarray(resized, dtype=np.float32)

        inverted = False
        if auto_dark_invert and should_invert_dark_mode(r_arr):
            r_arr = 255.0 - r_arr
            inverted = True

        if median_pad:
            edge = np.median(r_arr[:, -min(4, nw) :, :], axis=(0, 1))
            canvas = np.broadcast_to(edge[None, None, :], (64, bw, 3)).copy()
        else:
            canvas = np.full((64, bw, 3), 255.0, dtype=np.float32)
        canvas[:, :nw, :] = r_arr

        x = ((canvas / 255.0 - 0.5) / 0.5).transpose(2, 0, 1)[None, ...].astype(np.float32)
        logits = self.sess.run(None, {"images": x})[0][0]  # [W', V]

        m = logits.max(axis=-1, keepdims=True)
        e = np.exp(logits - m)
        probs = e / e.sum(axis=-1, keepdims=True)
        ids = probs.argmax(axis=-1).tolist()
        confs = probs.max(axis=-1).tolist()

        seq: List[int] = []
        tok_confs: List[float] = []
        prev = -1
        for tid, c in zip(ids, confs):
            if tid != prev and tid not in SPECIAL_IDS:
                seq.append(tid)
                tok_confs.append(c)
            elif tid == prev and seq and tid not in SPECIAL_IDS:
                tok_confs[-1] = max(tok_confs[-1], c)
            prev = tid

        text = self.vocab.repair_orthotactics(self.vocab.decode(seq))
        mean_conf = float(sum(tok_confs) / len(tok_confs)) if tok_confs else 0.0
        return text, mean_conf, inverted, bw


# ---------------------------------------------------------------------------
# 3. Synthetic Dark-Mode / Light-Mode / MV Verification Benchmarks
# ---------------------------------------------------------------------------


SAMPLE_PARAGRAPH_LINES = [
    "ꯃꯤꯇꯩ ꯃꯌꯦꯛ ꯑꯁꯤ ꯃꯅꯤꯄꯨꯔꯒꯤ ꯑꯔꯤꯕ ꯃꯌꯦꯛꯅꯤ꯫",
    "ꯏꯪꯂꯤꯁ ꯑꯃꯁꯨꯡ ꯃꯤꯇꯩꯂꯣꯟ ꯑꯅꯤꯃꯛ ꯇꯝꯕ ꯃꯊꯧ ꯇꯥꯏ꯫",
    "ꯃꯍꯥꯛꯅ ꯂꯥꯏꯔꯤꯛ ꯄꯥꯔꯤ ꯑꯃꯁꯨꯡ ꯏꯔꯤ꯫",
    "ꯀꯪꯂꯩꯄꯥꯛ ꯃꯅꯤꯄꯨꯔꯒꯤ ꯄꯨꯋꯥꯔꯤ ꯌꯥꯝꯅ ꯂꯤꯔꯦ꯫",
    "ꯂꯣꯟꯁꯨꯝ ꯑꯃꯁꯨꯡ ꯆꯩꯇꯞ ꯃꯌꯦꯛꯁꯤꯡ ꯅꯤꯡꯊꯤꯅ ꯈꯪꯒꯗꯕꯅꯤ꯫",
    "ꯉꯁꯤꯒꯤ ꯄꯥꯎꯆꯦꯗ ꯑꯅꯧꯕ ꯄꯥꯎ ꯀꯌꯥ ꯌꯥꯎꯔꯤ꯫",
]


def render_paragraph_image(
    lines: Sequence[str],
    font_path: Path,
    bg_rgb: Tuple[int, int, int],
    fg_rgb: Tuple[int, int, int],
    font_size: int = 34,
    line_spacing: int = 18,
    pad: int = 44,
    stroke_width: int = 0,
    stroke_rgb: Tuple[int, int, int] = (0, 0, 0),
) -> Image.Image:
    font = ImageFont.truetype(str(font_path), font_size, layout_engine=ImageFont.Layout.RAQM)
    tmp = Image.new("RGB", (1400, 1200), bg_rgb)
    draw = ImageDraw.Draw(tmp)

    max_w = 0
    y = pad
    for ln in lines:
        bbox = draw.textbbox((pad, y), ln, font=font, stroke_width=stroke_width)
        max_w = max(max_w, bbox[2] + pad)
        y = bbox[3] + line_spacing

    img = Image.new("RGB", (max(480, max_w), y + pad), bg_rgb)
    draw = ImageDraw.Draw(img)
    y = pad
    for ln in lines:
        bbox = draw.textbbox((pad, y), ln, font=font, stroke_width=stroke_width)
        draw.text(
            (pad, y),
            ln,
            font=font,
            fill=fg_rgb,
            stroke_width=stroke_width,
            stroke_fill=stroke_rgb if stroke_width > 0 else None,
        )
        y = bbox[3] + line_spacing
    return img


def run_end_to_end(
    img: Image.Image,
    detector: DbNetDetectorMirror,
    recognizer: MayekFormerMirror,
    *,
    legacy_buggy: bool = False,
    dynamic_w32: bool = True,
) -> Dict[str, object]:
    t0 = time.perf_counter()
    boxes = detector.detect_boxes(
        img,
        use_bgr=not legacy_buggy,
        use_dilation=not legacy_buggy,
        merge_lines=not legacy_buggy,
    )
    t_det = (time.perf_counter() - t0) * 1000.0

    texts: List[str] = []
    confs: List[float] = []
    inverts = 0
    widths: List[int] = []
    for b in boxes:
        crop = img.crop((b.x0, b.y0, b.x1, b.y1))
        txt, conf, inv, bw = recognizer.recognize(
            crop,
            median_pad=not legacy_buggy,
            auto_dark_invert=not legacy_buggy,
            dynamic_w32=(dynamic_w32 and not legacy_buggy),
        )
        texts.append(txt)
        confs.append(conf)
        widths.append(bw)
        if inv:
            inverts += 1

    raw_tuples = [(b.x0, b.y0, b.x1, b.y1) for b in boxes]
    box_col_map = {t: b.column_id for t, b in zip(raw_tuples, boxes)}
    kb, kt, kc = filter_meetei_noise_lines(raw_tuples, texts, confs, enabled=True)
    kcids = [box_col_map.get(t, 0) for t in kb]
    _, sentences = group_lines_to_paragraphs_and_sentences(kb, kt, kc, column_ids=kcids)
    total_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "n_boxes": len(boxes),
        "n_kept": len(kb),
        "n_inverted": inverts,
        "det_ms": round(t_det, 1),
        "total_ms": round(total_ms, 1),
        "mean_conf": round(sum(kc) / max(1, len(kc)), 4) if kc else 0.0,
        "widths": widths,
        "lines": kt,
        "joined": " ".join(s.text for s in sentences),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify Phase 2.1 mobile OCR pipeline parity.")
    parser.add_argument("--models-dir", type=Path, required=True)
    parser.add_argument("--fonts-dir", type=Path, default=Path("fonts"))
    parser.add_argument("--clippings-dir", type=Path, default=None)
    parser.add_argument("--fixed-buckets", action="store_true", help="Disable dynamic mult-of-32 width rounding")
    args = parser.parse_args()

    vocab = MeeteiMayekVocab()
    detector = DbNetDetectorMirror(args.models_dir / "dbnet_ppocrv4_int8.onnx")
    recognizer = MayekFormerMirror(args.models_dir / "mayekformer_ctc_int8.onnx", vocab)

    noto_font = next(
        (p for p in [args.fonts_dir / "NotoSansMeeteiMayek-Regular.ttf", Path("/usr/share/fonts/truetype/noto/NotoSansMeeteiMayek-Regular.ttf")] if p.exists()),
        None,
    )
    if noto_font is None:
        raise FileNotFoundError(f"NotoSansMeeteiMayek-Regular.ttf not found in {args.fonts_dir}")

    gt_full = " ".join(SAMPLE_PARAGRAPH_LINES)
    scenarios = [
        ("Dark Mode #000000 (Pure Black)", (0, 0, 0), (255, 255, 255), 0, (0, 0, 0), True),
        ("Dark Mode #121212 (Material UI)", (18, 18, 18), (232, 232, 232), 0, (0, 0, 0), True),
        ("Light Mode #FFFFFF (Clean Print)", (255, 255, 255), (15, 15, 15), 0, (0, 0, 0), False),
        ("MV Yellow Subtitle on Dark Scene", (24, 38, 62), (255, 224, 48), 2, (0, 0, 0), False),
    ]

    print("=== A/B Verification: Legacy v2.1.0 (Buggy) vs Phase 2.1 (Fixed) ===\n")
    for title, bg, fg, sw, sc, expect_invert in scenarios:
        img = render_paragraph_image(SAMPLE_PARAGRAPH_LINES, noto_font, bg, fg, stroke_width=sw, stroke_rgb=sc)
        old_res = run_end_to_end(img, detector, recognizer, legacy_buggy=True)
        new_res = run_end_to_end(img, detector, recognizer, legacy_buggy=False, dynamic_w32=not args.fixed_buckets)

        m_old = compute_ocr_metrics([str(old_res["joined"])], [gt_full])
        m_new = compute_ocr_metrics([str(new_res["joined"])], [gt_full])

        print(f"[{title}]")
        print(
            f"  OLD v2.1.0 : boxes={old_res['n_boxes']:2d} | CharAcc={m_old['char_acc']*100:6.2f}% | "
            f"DiacER={m_old['diacritic_er']*100:5.2f}% | conf={old_res['mean_conf']:.3f} | {old_res['total_ms']:.0f} ms"
        )
        print(
            f"  NEW v2.1.1 : boxes={new_res['n_boxes']:2d} | CharAcc={m_new['char_acc']*100:6.2f}% | "
            f"DiacER={m_new['diacritic_er']*100:5.2f}% | conf={new_res['mean_conf']:.3f} | "
            f"inv={new_res['n_inverted']}/{new_res['n_boxes']} | {new_res['total_ms']:.0f} ms"
        )
        if expect_invert and new_res["n_inverted"] == 0:
            print("  WARNING: Expected dark-mode auto-inversion did NOT trigger!")
        if not expect_invert and new_res["n_inverted"] > 0:
            print("  WARNING: Auto-inversion falsely triggered on non-dark-UI scenario!")
        if m_new["char_acc"] < 0.96:
            print("  PREDICTED LINES:", new_res["lines"])
        print()

    if args.clippings_dir and args.clippings_dir.exists():
        print(f"=== Real Clippings Evaluation ({args.clippings_dir}) ===\n")
        for img_path in sorted(args.clippings_dir.iterdir()):
            if img_path.suffix.lower() not in (".png", ".jpg", ".jpeg", ".webp"):
                continue
            im = Image.open(img_path).convert("RGB")
            res = run_end_to_end(im, detector, recognizer, legacy_buggy=False, dynamic_w32=not args.fixed_buckets)
            print(
                f"  {img_path.name:<18} | boxes={res['n_boxes']:2d} (kept={res['n_kept']:2d}, inv={res['n_inverted']:2d}) | "
                f"conf={res['mean_conf']:.3f} | {res['total_ms']:.0f} ms"
            )
            for idx, ln in enumerate(res["lines"][:8]):
                print(f"      [{idx+1}] {ln}")
            if len(res["lines"]) > 8:
                print(f"      ... (+{len(res['lines'])-8} more lines)")


if __name__ == "__main__":
    main()
