"""Spatial paragraph clustering and Meiteilon sentence segmentation for multi-line OCR.

Merges same-row CRAFT fragments, clusters lines into spatial paragraphs (based on vertical
paragraph gaps, column splits, and font-size changes), and splits text into complete
sentences ONLY at natural Meiteilon / mixed-script sentence terminators:
  - Cheikhei (U+ABEB `॥`)
  - Devanagari danda / double danda (`।`, `॥`)
  - Question mark (`?`, `？`)
  - Exclamation mark (`!`, `！`)
  - Sentence-ending period (`.`, excluding decimals like `3.5` and initials like `U.S.`)
"""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from statistics import median
from typing import List, Sequence, Tuple

Box = Tuple[int, int, int, int]  # (x0, y0, x1, y1)

# Sentence-ending punctuation: Cheikhei (U+ABEB), Devanagari danda/double-danda, ?, !, or non-decimal period.
_SENTENCE_SPLIT_RE = re.compile(
    r"(?:[\uABEB\u0964\u0965?!\uFF1F\uFF01]+|(?<!\d)(?<![A-Za-z]\.[A-Za-z])\.(?!\d|\.[A-Za-z]))"
)
_ENDS_WITH_TERM_RE = re.compile(r"[\uABEB\u0964\u0965?!\uFF1F\uFF01.]\s*$")


@dataclass
class OCRLine:
    box: Box
    text: str
    confidence: float = 1.0
    column_id: int = 0

    @property
    def width(self) -> int:
        return max(1, self.box[2] - self.box[0])

    @property
    def height(self) -> int:
        return max(1, self.box[3] - self.box[1])

    @property
    def y_center(self) -> float:
        return 0.5 * (self.box[1] + self.box[3])


@dataclass
class SentenceGroup:
    text: str
    line_boxes: List[Box]
    paragraph_id: int
    confidence: float
    translated_text: str = ""


@dataclass
class ParagraphBlock:
    paragraph_id: int
    line_boxes: List[Box]
    sentences: List[SentenceGroup] = field(default_factory=list)

    @property
    def union_box(self) -> Box:
        x0 = min(b[0] for b in self.line_boxes)
        y0 = min(b[1] for b in self.line_boxes)
        x1 = max(b[2] for b in self.line_boxes)
        y1 = max(b[3] for b in self.line_boxes)
        return (x0, y0, x1, y1)

    @property
    def source_text(self) -> str:
        return " ".join(s.text for s in self.sentences if s.text.strip())

    @property
    def translated_text(self) -> str:
        return " ".join(s.translated_text for s in self.sentences if s.translated_text.strip())


def _union_boxes(boxes: Sequence[Box]) -> Box:
    return (
        min(b[0] for b in boxes),
        min(b[1] for b in boxes),
        max(b[2] for b in boxes),
        max(b[3] for b in boxes),
    )


def filter_meetei_noise_lines(
    boxes: Sequence[Box],
    texts: Sequence[str],
    confs: Sequence[float],
    enabled: bool = True,
) -> Tuple[List[Box], List[str], List[float]]:
    """Drop non-Meetei UI/background hallucinations (e.g. browser toolbars, icon bars, random digits).

    Preserves genuine Meetei Mayek lines (including short words and mixed numbers like `3.5 ꯂꯨꯄꯥꯅꯤ॥`),
    and falls back to keeping all lines if every detected line would otherwise be dropped.
    """
    b_list, t_list, c_list = list(boxes), list(texts), list(confs)
    if not enabled or len(b_list) <= 1:
        return b_list, t_list, c_list

    kept_b: List[Box] = []
    kept_t: List[str] = []
    kept_c: List[float] = []

    for box, text, conf in zip(b_list, t_list, c_list):
        cleaned = (text or "").strip()
        if not cleaned:
            continue
        non_space = [ch for ch in cleaned if not ch.isspace()]
        if not non_space:
            continue
        # Meetei Mayek letters + vowel signs + punctuation (U+ABC0..U+ABEF, excluding digits U+ABF0..U+ABF9)
        m_letters = sum(1 for ch in non_space if "\uABC0" <= ch <= "\uABEF")
        letter_ratio = m_letters / len(non_space)
        digit_punct = sum(
            1
            for ch in non_space
            if ch.isdigit() or ("\uABF0" <= ch <= "\uABF9") or ch in "!@#$%^&*()-_=+[]{};:'\",.<>/?\\|`~"
        )
        noise_ratio = digit_punct / len(non_space)

        is_valid = (
            (m_letters >= 2 and letter_ratio >= 0.30 and (conf >= 0.60 or letter_ratio >= 0.55))
            or (m_letters >= 1 and conf >= 0.88 and noise_ratio < 0.55)
        )
        if is_valid:
            kept_b.append(box)
            kept_t.append(cleaned)
            kept_c.append(conf)

    if not kept_b:
        return b_list, t_list, c_list
    return kept_b, kept_t, kept_c


def merge_same_row_lines(lines: Sequence[OCRLine]) -> List[OCRLine]:
    """Merge horizontal fragments on the same visual line strictly within each column zone."""
    valid = [ln for ln in lines if ln.text.strip()]
    if len(valid) <= 1:
        return list(valid)

    # Preserve column reading order: Top Banners (-1) -> Body Cols (0..K-1) -> Bottom Footers (>=100)
    by_col: dict[int, List[OCRLine]] = {}
    for ln in valid:
        by_col.setdefault(ln.column_id, []).append(ln)

    merged: List[OCRLine] = []
    for col_id in sorted(by_col.keys()):
        col_lines = by_col[col_id]
        ordered = sorted(col_lines, key=lambda ln: (ln.y_center, ln.box[0]))
        rows: List[List[OCRLine]] = []
        for ln in ordered:
            placed = False
            for row in rows:
                ref_y = sum(r.y_center for r in row) / len(row)
                ref_h = median([r.height for r in row])
                if abs(ln.y_center - ref_y) <= 0.48 * min(ref_h, ln.height):
                    row.append(ln)
                    placed = True
                    break
            if not placed:
                rows.append([ln])

        for row in sorted(rows, key=lambda r: sum(x.y_center for x in r) / len(r)):
            row.sort(key=lambda ln: ln.box[0])
            cur = row[0]
            for nxt in row[1:]:
                gap_x = nxt.box[0] - cur.box[2]
                ref_h = min(cur.height, nxt.height)
                # Merge if close horizontally; otherwise keep separate
                if gap_x <= 2.6 * ref_h:
                    w1, w2 = max(len(cur.text), 1), max(len(nxt.text), 1)
                    comb_conf = (cur.confidence * w1 + nxt.confidence * w2) / (w1 + w2)
                    cur = OCRLine(
                        box=_union_boxes([cur.box, nxt.box]),
                        text=f"{cur.text.strip()} {nxt.text.strip()}",
                        confidence=comb_conf,
                        column_id=col_id,
                    )
                else:
                    merged.append(cur)
                    cur = nxt
            merged.append(cur)
    return merged


def _horizontal_overlap_ratio(a: Box, b: Box) -> float:
    inter = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    denom = max(1, min(a[2] - a[0], b[2] - b[0]))
    return inter / denom


def cluster_lines_into_paragraphs(lines: Sequence[OCRLine]) -> List[List[OCRLine]]:
    """Group reading-order visual lines into spatial paragraphs, respecting multi-column boundaries."""
    ordered = merge_same_row_lines(lines)
    if len(ordered) <= 1:
        return [ordered] if ordered else []

    heights = [ln.height for ln in ordered]
    h_med = float(median(heights))

    # Estimate typical inter-line vertical gap strictly within the same column
    pos_gaps = sorted(
        ordered[i].box[1] - ordered[i - 1].box[3]
        for i in range(1, len(ordered))
        if ordered[i].column_id == ordered[i - 1].column_id
        and ordered[i].box[1] >= ordered[i - 1].box[3] - 0.25 * h_med
    )
    if pos_gaps:
        p35_idx = min(len(pos_gaps) - 1, max(0, int(len(pos_gaps) * 0.35)))
        typical_gap = max(0.0, float(pos_gaps[p35_idx]))
    else:
        typical_gap = 0.3 * h_med

    # Paragraph break threshold: significantly larger than normal line leading AND >= 0.80 * line height
    para_gap_thresh = max(0.80 * h_med, typical_gap * 1.85 + 0.18 * h_med)

    paragraphs: List[List[OCRLine]] = [[ordered[0]]]
    for ln in ordered[1:]:
        cur_para = paragraphs[-1]
        prev = cur_para[-1]

        if ln.column_id != prev.column_id:
            # Always break between banners/footers and body columns; between consecutive body
            # columns, flow seamlessly if the previous column ended mid-sentence (no terminator).
            is_zone_banner = (
                prev.column_id < 0 or ln.column_id < 0 or prev.column_id >= 100 or ln.column_id >= 100
            )
            prev_terminated = bool(_ENDS_WITH_TERM_RE.search(prev.text))
            if is_zone_banner or prev_terminated:
                paragraphs.append([ln])
            else:
                cur_para.append(ln)
            continue

        gap_y = ln.box[1] - prev.box[3]
        h_ratio = max(prev.height, ln.height) / max(1, min(prev.height, ln.height))
        h_ov = _horizontal_overlap_ratio(prev.box, ln.box)

        same_col_para = [x for x in cur_para if x.column_id == ln.column_id]
        para_x0 = min(x.box[0] for x in same_col_para) if same_col_para else prev.box[0]
        para_x1 = max(x.box[2] for x in same_col_para) if same_col_para else prev.box[2]
        para_w = max(1, para_x1 - para_x0)
        prev_ended_short = (
            len(same_col_para) >= 2
            and (prev.box[2] < para_x1 - 0.32 * para_w)
            and bool(_ENDS_WITH_TERM_RE.search(prev.text))
        )

        is_new_para = (
            gap_y > para_gap_thresh
            or h_ratio > 1.65
            or (h_ov < 0.05 and gap_y < -0.2 * h_med)
            or prev_ended_short
        )
        if is_new_para:
            paragraphs.append([ln])
        else:
            cur_para.append(ln)

    return paragraphs


def split_line_into_segments(text: str) -> List[Tuple[str, bool]]:
    """Split a single OCR line at sentence terminators, returning `(segment, ends_sentence)` pairs."""
    cleaned = re.sub(r"\s+", " ", text).strip()
    if not cleaned:
        return []

    segments: List[Tuple[str, bool]] = []
    pos = 0
    for match in _SENTENCE_SPLIT_RE.finditer(cleaned):
        end = match.end()
        seg = cleaned[pos:end].strip()
        if seg:
            segments.append((seg, True))
        pos = end

    tail = cleaned[pos:].strip()
    if tail:
        segments.append((tail, False))
    return segments


def group_lines_to_paragraphs_and_sentences(
    boxes: Sequence[Box],
    texts: Sequence[str],
    confs: Sequence[float],
    column_ids: Sequence[int] | None = None,
) -> Tuple[List[ParagraphBlock], List[SentenceGroup]]:
    """Group raw CRAFT+OCR line predictions into spatial paragraphs and complete Meiteilon sentences."""
    cids = list(column_ids) if column_ids is not None else [0] * len(boxes)
    raw_lines = [
        OCRLine(box=b, text=t, confidence=c, column_id=cid)
        for b, t, c, cid in zip(boxes, texts, confs, cids)
        if t and t.strip()
    ]
    if not raw_lines:
        return [], []

    para_lists = cluster_lines_into_paragraphs(raw_lines)
    paragraphs: List[ParagraphBlock] = []
    all_sentences: List[SentenceGroup] = []

    for pid, para_lines in enumerate(para_lists):
        p_block = ParagraphBlock(
            paragraph_id=pid,
            line_boxes=[ln.box for ln in para_lines],
        )

        buf_parts: List[str] = []
        buf_boxes: List[Box] = []
        buf_conf_sum = 0.0
        buf_char_sum = 0

        def _flush() -> None:
            nonlocal buf_parts, buf_boxes, buf_conf_sum, buf_char_sum
            joined = re.sub(r"\s+", " ", " ".join(buf_parts)).strip()
            if joined:
                avg_conf = buf_conf_sum / max(buf_char_sum, 1)
                sg = SentenceGroup(
                    text=joined,
                    line_boxes=list(buf_boxes),
                    paragraph_id=pid,
                    confidence=avg_conf,
                )
                p_block.sentences.append(sg)
                all_sentences.append(sg)
            buf_parts = []
            buf_boxes = []
            buf_conf_sum = 0.0
            buf_char_sum = 0

        for ln in para_lines:
            segs = split_line_into_segments(ln.text)
            for seg_text, is_term in segs:
                buf_parts.append(seg_text)
                if not buf_boxes or buf_boxes[-1] != ln.box:
                    buf_boxes.append(ln.box)
                w = max(len(seg_text), 1)
                buf_conf_sum += ln.confidence * w
                buf_char_sum += w
                if is_term:
                    _flush()

        # Flush any trailing unterminated sentence at paragraph end (e.g., signboard / heading)
        _flush()
        if p_block.sentences:
            paragraphs.append(p_block)

    return paragraphs, all_sentences
