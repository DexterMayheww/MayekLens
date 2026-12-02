"""Visual orientation / rotation detection (0° / 90° / 180° / 270°) for Meetei Mayek OCR.

Handles both landscape and portrait photos / live camera streams (including missing EXIF
rotation tags, sideways books/signboards, and rotated mobile WebRTC feeds) using a
two-stage fast strategy:
  1. Geometric aspect-ratio check on CRAFT text boxes (horizontal vs. vertical lines).
  2. Lightweight Fast-CTC Meetei Mayek recognition confidence + script-letter ratio scoring
     on up to the top-3 largest crops, using zero-CRAFT 180° box mirroring to disambiguate
     upright vs. upside-down (0° vs. 180°, and 90° vs. 270°) in ~20 ms.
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
    """Count all Unicode Meetei Mayek characters (U+ABC0..U+ABFF)."""
    return sum(1 for ch in text if "\uABC0" <= ch <= "\uABFF")


def count_meetei_letters(text: str) -> int:
    """Count Meetei Mayek letters, vowel signs, and punctuation (U+ABC0..U+ABEF, excluding digits U+ABF0..U+ABF9)."""
    return sum(1 for ch in text if "\uABC0" <= ch <= "\uABEF")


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


def rotate_boxes_180(boxes: Sequence[Box], img_w: int, img_h: int) -> List[Box]:
    """Mirror bounding boxes for a 180° rotated image without re-running CRAFT."""
    mirrored: List[Box] = []
    for x0, y0, x1, y1 in boxes:
        nx0 = max(0, img_w - x1)
        ny0 = max(0, img_h - y1)
        nx1 = min(img_w, img_w - x0)
        ny1 = min(img_h, img_h - y0)
        if nx1 > nx0 and ny1 > ny0:
            mirrored.append((nx0, ny0, nx1, ny1))
    mirrored.sort(key=lambda b: (b[1] // 24, b[0]))
    return mirrored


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
) -> Tuple[float, float, int, float]:
    """Score how likely an image orientation contains upright Meetei Mayek text.

    Returns `(score, weighted_mean_confidence, meetei_char_count, meetei_letter_ratio)`.
    """
    if not texts or not confs:
        return 0.0, 0.0, 0, 0.0

    meetei_chars = 0
    meetei_letters = 0
    non_space_chars = 0
    total_weight = 0
    conf_sum = 0.0
    for text, conf in zip(texts, confs):
        cleaned = (text or "").strip()
        if not cleaned:
            continue
        m_cnt = count_meetei_chars(cleaned)
        l_cnt = count_meetei_letters(cleaned)
        ns_cnt = sum(1 for ch in cleaned if not ch.isspace())
        meetei_chars += m_cnt
        meetei_letters += l_cnt
        non_space_chars += ns_cnt
        w = max(m_cnt, 1)
        conf_sum += float(conf) * w
        total_weight += w

    if total_weight == 0:
        return 0.0, 0.0, 0, 0.0

    mean_conf = conf_sum / total_weight
    letter_ratio = meetei_letters / max(non_space_chars, 1)
    aspect = median_box_aspect(boxes)
    # Strongly prefer horizontal line layouts over tall vertical rotated strips
    horiz_factor = 1.0 if aspect >= 0.95 else (0.72 if aspect >= 0.70 else 0.45)

    # Upside-down Meetei Mayek frequently hallucinates ASCII/Meetei digits (0-9, U+ABF0..ABF9);
    # reward genuine Meetei letter/diacritic purity while still tolerating occasional numbers.
    purity_factor = 0.45 + 0.55 * letter_ratio

    if meetei_chars > 0:
        score = (max(mean_conf, 0.0) ** 2.0) * math.log1p(meetei_letters + 0.35 * (meetei_chars - meetei_letters)) * horiz_factor * purity_factor
    else:
        score = 0.12 * (max(mean_conf, 0.0) ** 2.0) * math.log1p(non_space_chars) * horiz_factor
    return float(score), float(mean_conf), int(meetei_chars), float(letter_ratio)


def detect_and_orient_image(
    image_rgb: np.ndarray,
    detect_fn: Callable[[np.ndarray], List[Box]],
    score_crops_fn: Callable[[np.ndarray, List[Box]], Tuple[List[str], List[float]]],
    mode: str = "auto",
    single_line_mode: bool = False,
    hint_angle: Optional[int] = None,
    probe_when_empty: bool = True,
) -> OrientationResult:
    """Orient an image upright (0°/90°/180°/270° CW) and return detected boxes at that angle."""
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

    def _score_with_boxes(rot_img: np.ndarray, angle: int, boxes: List[Box]) -> Tuple[OrientationResult, float]:
        if not boxes:
            return (
                OrientationResult(
                    image_rgb=rot_img,
                    boxes=[],
                    angle_deg=angle,
                    score=0.0,
                    mean_confidence=0.0,
                    meetei_chars=0,
                ),
                0.0,
            )
        probe = select_probe_boxes(boxes, max_crops=3)
        texts, confs = score_crops_fn(rot_img, probe)
        sc, mc, m_cnt, l_ratio = score_ocr_orientation(texts, confs, boxes)
        return (
            OrientationResult(
                image_rgb=rot_img,
                boxes=boxes,
                angle_deg=angle,
                score=sc,
                mean_confidence=mc,
                meetei_chars=m_cnt,
            ),
            l_ratio,
        )

    def _eval_axis_pair(base_angle: int) -> Tuple[OrientationResult, float]:
        """Run CRAFT once at `base_angle`, and check its 180° mirror for free if needed."""
        rot0 = rotate_image_cw(image_rgb, base_angle)
        if single_line_mode:
            h0, w0 = rot0.shape[:2]
            boxes0 = [(0, 0, w0, h0)]
        else:
            boxes0 = detect_fn(rot0)

        res0, l_ratio0 = _score_with_boxes(rot0, base_angle, boxes0)
        if not boxes0:
            return res0, l_ratio0

        # If already horizontal with ultra-clean confidence & Meetei letter purity, skip 180° check
        aspect0 = median_box_aspect(boxes0)
        if aspect0 >= 0.95 and res0.meetei_chars >= 4 and res0.mean_confidence >= 0.96 and l_ratio0 >= 0.85:
            return res0, l_ratio0

        # If boxes are vertical (< 0.90), skip 180° on the wrong axis — caller will probe the 90°/270° axis
        if not single_line_mode and aspect0 < 0.90:
            return res0, l_ratio0

        # Zero-CRAFT 180° check: flip image 180° and mirror existing boxes (~20 ms fast_ctc only!)
        opp_angle = (base_angle + 180) % 360
        h0, w0 = rot0.shape[:2]
        rot180 = cv2.rotate(rot0, cv2.ROTATE_180)
        boxes180 = [(0, 0, w0, h0)] if single_line_mode else rotate_boxes_180(boxes0, w0, h0)
        res180, l_ratio180 = _score_with_boxes(rot180, opp_angle, boxes180)

        if res180.score > res0.score + 0.04:
            return res180, l_ratio180
        return res0, l_ratio0

    best, best_l_ratio = _eval_axis_pair(primary)
    primary_aspect = median_box_aspect(best.boxes)

    # Fast-path early exit when primary axis (0° or 180°) already locked clean horizontal Meetei Mayek
    if best.boxes and primary_aspect >= 0.95 and best.meetei_chars >= 3 and best.mean_confidence >= 0.88 and best_l_ratio >= 0.75:
        return best

    # In Live AR, if a blank wall has 0 CRAFT boxes at primary=0°, avoid extra CRAFT passes
    if not best.boxes and not probe_when_empty:
        if primary != 0:
            zero_res, _ = _eval_axis_pair(0)
            return zero_res
        return best

    # Probe the orthogonal axis (90° & 270° relative to primary) with only ONE extra CRAFT pass
    ortho_angle = (primary + 90) % 360
    ortho_res, _ = _eval_axis_pair(ortho_angle)
    if ortho_res.score > best.score + 0.05:
        best = ortho_res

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
