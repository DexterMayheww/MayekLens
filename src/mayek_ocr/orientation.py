"""Visual orientation / rotation detection (0° / 90° / 180° / 270°) for Meetei Mayek OCR.

Handles both landscape and portrait photos / live camera streams (including missing EXIF
rotation tags, sideways books/signboards, and rotated mobile WebRTC feeds) using a
two-stage fast strategy:
  1. Geometric aspect-ratio check on CRAFT text boxes (horizontal vs. vertical lines).
  2. Lightweight Fast-CTC Meetei Mayek recognition confidence & Unicode character scoring
     on up to the top-3 largest crops, with early exit when upright text is already locked.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from statistics import median
from typing import Callable, List, Optional, Sequence, Tuple

import cv2
import numpy as np

Box = Tuple[int, int, int, int]  # (x0, y0, x1, y1)
VALID_ANGLES = (0, 90, 180, 270)


@dataclass
class OrientationResult:
    image_rgb: np.ndarray
    boxes: List[Box]
    angle_deg: int
    score: float
    mean_confidence: float
    meetei_chars: int


def count_meetei_chars(text: str) -> int:
    """Count Unicode Meetei Mayek characters (U+ABC0..U+ABFF)."""
    return sum(1 for ch in text if "\uABC0" <= ch <= "\uABFF")


def normalize_angle(angle_deg: int) -> int:
    """Snap any integer degree value to {0, 90, 180, 270} clockwise."""
    snapped = int(round(angle_deg / 90.0) * 90) % 360
    return snapped if snapped in VALID_ANGLES else 0


def parse_orientation_mode(mode: str) -> Optional[int]:
    """Parse UI orientation mode string into fixed clockwise angle or None for 'auto'."""
    m = (mode or "auto").strip().lower()
    if m in ("auto", ""):
        return None
    digits = "".join(ch for ch in m if ch.isdigit())
    if digits:
        return normalize_angle(int(digits))
    return None


def rotate_image_cw(image_rgb: np.ndarray, angle_deg: int) -> np.ndarray:
    """Rotate an RGB image clockwise by 0, 90, 180, or 270 degrees."""
    ang = normalize_angle(angle_deg)
    if ang == 0:
        return image_rgb
    if ang == 90:
        return cv2.rotate(image_rgb, cv2.ROTATE_90_CLOCKWISE)
    if ang == 180:
        return cv2.rotate(image_rgb, cv2.ROTATE_180)
    return cv2.rotate(image_rgb, cv2.ROTATE_90_COUNTERCLOCKWISE)


def median_box_aspect(boxes: Sequence[Box]) -> float:
    """Return median width/height aspect ratio of detected boxes (horizontal > 1.0, vertical < 1.0)."""
    if not boxes:
        return 1.0
    ratios = [max(1, b[2] - b[0]) / float(max(1, b[3] - b[1])) for b in boxes]
    return float(median(ratios))


def select_probe_boxes(boxes: Sequence[Box], max_crops: int = 3) -> List[Box]:
    """Select up to `max_crops` largest boxes by area for fast orientation scoring."""
    if len(boxes) <= max_crops:
        return list(boxes)
    ranked = sorted(
        boxes,
        key=lambda b: max(1, b[2] - b[0]) * max(1, b[3] - b[1]),
        reverse=True,
    )
    return ranked[:max_crops]


def score_ocr_orientation(
    texts: Sequence[str],
    confs: Sequence[float],
    boxes: Sequence[Box],
) -> Tuple[float, float, int]:
    """Score how likely an image orientation contains upright Meetei Mayek text.

    Returns `(score, weighted_mean_confidence, meetei_char_count)`.
    """
    if not texts or not confs:
        return 0.0, 0.0, 0

    meetei_chars = 0
    total_weight = 0
    conf_sum = 0.0
    for text, conf in zip(texts, confs):
        cleaned = (text or "").strip()
        if not cleaned:
            continue
        m_cnt = count_meetei_chars(cleaned)
        meetei_chars += m_cnt
        w = max(m_cnt, 1)
        conf_sum += float(conf) * w
        total_weight += w

    if total_weight == 0:
        return 0.0, 0.0, 0

    mean_conf = conf_sum / total_weight
    aspect = median_box_aspect(boxes)
    # Strongly prefer horizontal line layouts over tall vertical rotated strips
    horiz_factor = 1.0 if aspect >= 0.95 else (0.72 if aspect >= 0.70 else 0.45)

    # Give Meetei Mayek characters primary weight; keep small tie-break for mixed Latin/digits
    if meetei_chars > 0:
        score = (max(mean_conf, 0.0) ** 1.5) * math.log1p(meetei_chars) * horiz_factor
    else:
        non_empty_chars = sum(len((t or "").strip()) for t in texts)
        score = 0.15 * (max(mean_conf, 0.0) ** 1.5) * math.log1p(non_empty_chars) * horiz_factor
    return float(score), float(mean_conf), int(meetei_chars)


def detect_and_orient_image(
    image_rgb: np.ndarray,
    detect_fn: Callable[[np.ndarray], List[Box]],
    score_crops_fn: Callable[[np.ndarray, List[Box]], Tuple[List[str], List[float]]],
    mode: str = "auto",
    single_line_mode: bool = False,
    hint_angle: Optional[int] = None,
    probe_when_empty: bool = True,
) -> OrientationResult:
    """Orient an image upright (0°/90°/180°/270° CW) and return detected boxes at that angle.

    Args:
        image_rgb: Input HxWx3 RGB numpy array.
        detect_fn: Line detector returning list of (x0, y0, x1, y1) boxes (empty if none).
        score_crops_fn: Fast recognizer taking `(img_rgb, probe_boxes)` -> `(texts, confs)`.
        mode: `"auto"` or explicit clockwise angle (`"0"`, `"90"`, `"180"`, `"270"`).
        single_line_mode: If True, treats the whole frame as one cropped line.
        hint_angle: Optional previously-locked angle (e.g., from Live AR state) to check first.
        probe_when_empty: Whether to still test rotated angles if the primary angle finds 0 boxes.
    """
    fixed_angle = parse_orientation_mode(mode)
    if fixed_angle is not None:
        rot = rotate_image_cw(image_rgb, fixed_angle)
        if single_line_mode:
            h, w = rot.shape[:2]
            boxes = [(0, 0, w, h)]
        else:
            boxes = detect_fn(rot)
        return OrientationResult(
            image_rgb=rot,
            boxes=boxes,
            angle_deg=fixed_angle,
            score=0.0,
            mean_confidence=0.0,
            meetei_chars=0,
        )

    primary = normalize_angle(hint_angle) if hint_angle in VALID_ANGLES else 0

    def _eval_angle(angle: int) -> OrientationResult:
        rot = rotate_image_cw(image_rgb, angle)
        if single_line_mode:
            h, w = rot.shape[:2]
            boxes = [(0, 0, w, h)]
        else:
            boxes = detect_fn(rot)
        if not boxes:
            return OrientationResult(
                image_rgb=rot,
                boxes=[],
                angle_deg=angle,
                score=0.0,
                mean_confidence=0.0,
                meetei_chars=0,
            )
        probe = select_probe_boxes(boxes, max_crops=3)
        texts, confs = score_crops_fn(rot, probe)
        sc, mc, m_cnt = score_ocr_orientation(texts, confs, boxes)
        return OrientationResult(
            image_rgb=rot,
            boxes=boxes,
            angle_deg=angle,
            score=sc,
            mean_confidence=mc,
            meetei_chars=m_cnt,
        )

    best = _eval_angle(primary)
    primary_aspect = median_box_aspect(best.boxes)

    # Fast-path early exit: upright text already detected cleanly -> zero extra CRAFT passes
    if best.boxes and primary_aspect >= 0.95 and best.meetei_chars >= 3 and best.mean_confidence >= 0.84:
        return best

    # In Live AR, if a blank wall has 0 CRAFT boxes at primary=0°, avoid burning 3x CRAFT passes
    if not best.boxes and not probe_when_empty:
        if primary != 0:
            # Reset hint to 0° if locked angle lost text
            zero_res = _eval_angle(0)
            return zero_res
        return best

    # Order remaining candidate angles based on detected box geometry
    if best.boxes and primary_aspect < 0.90:
        # Vertical boxes strongly indicate a 90° or 270° rotation relative to primary
        candidates = [
            (primary + 90) % 360,
            (primary + 270) % 360,
            (primary + 180) % 360,
        ]
    elif single_line_mode:
        # For a single cropped line, check aspect ratio of the crop itself
        h, w = image_rgb.shape[:2]
        if h > w * 1.15:
            candidates = [(primary + 90) % 360, (primary + 270) % 360, (primary + 180) % 360]
        else:
            candidates = [(primary + 180) % 360, (primary + 90) % 360, (primary + 270) % 360]
    else:
        candidates = [
            (primary + 180) % 360,
            (primary + 90) % 360,
            (primary + 270) % 360,
        ]

    for ang in candidates:
        cand = _eval_angle(ang)
        if cand.score > best.score + 0.05:
            best = cand
        # Stop probing immediately once a strongly confident upright orientation is found
        if (
            cand.boxes
            and median_box_aspect(cand.boxes) >= 0.95
            and cand.meetei_chars >= 4
            and cand.mean_confidence >= 0.88
            and cand.score >= best.score
        ):
            return cand

    # If no angle produced valid text, return unrotated 0° frame rather than spinning arbitrarily
    if best.score <= 0.0 and best.angle_deg != 0:
        return OrientationResult(
            image_rgb=image_rgb,
            boxes=best.boxes if primary == 0 else [],
            angle_deg=0,
            score=0.0,
            mean_confidence=0.0,
            meetei_chars=0,
        )

    return best
