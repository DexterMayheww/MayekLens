"""Unit tests for automatic 0°/90°/180°/270° orientation detection."""

import numpy as np

from mayek_ocr.orientation import (
    detect_and_orient_image,
    median_box_aspect,
    parse_orientation_mode,
    rotate_image_cw,
    score_ocr_orientation,
)


def _make_tagged_image(true_angle_cw_needed: int) -> np.ndarray:
    """Create a synthetic image tagged in corner [0, 0, 0] with the clockwise angle needed to make it upright."""
    img = np.zeros((120, 240, 3), dtype=np.uint8)
    # Place a bright marker in the TOP-LEFT corner of the UPRIGHT image, then rotate it backwards
    img[0:10, 0:20, 0] = 255
    # Inverse rotation so rotating by `true_angle_cw_needed` puts marker back at top-left (0:10, 0:20)
    inv = (360 - true_angle_cw_needed) % 360
    return rotate_image_cw(img, inv)


def _is_upright(img: np.ndarray) -> bool:
    return img.shape[0] == 120 and img.shape[1] == 240 and int(img[2, 5, 0]) == 255


def test_rotate_image_cw_full_cycle():
    img = np.arange(2 * 3 * 3, dtype=np.uint8).reshape(2, 3, 3)
    r90 = rotate_image_cw(img, 90)
    assert r90.shape == (3, 2, 3)
    r180 = rotate_image_cw(img, 180)
    assert r180.shape == (2, 3, 3)
    r270 = rotate_image_cw(img, 270)
    assert r270.shape == (3, 2, 3)
    back = rotate_image_cw(r90, 270)
    assert np.array_equal(back, img)


def test_parse_orientation_mode():
    assert parse_orientation_mode("auto") is None
    assert parse_orientation_mode("Auto") is None
    assert parse_orientation_mode("0") == 0
    assert parse_orientation_mode("90") == 90
    assert parse_orientation_mode("180°") == 180
    assert parse_orientation_mode("270 CW") == 270


def test_detect_and_orient_finds_all_four_angles():
    def fake_detect(img: np.ndarray):
        h, w = img.shape[:2]
        # Horizontal layout when landscape (w > h), vertical boxes when portrait (h > w)
        if w > h:
            return [(10, 20, 220, 50), (10, 65, 210, 95)]
        return [(20, 10, 50, 220), (65, 10, 95, 210)]

    def fake_score(img: np.ndarray, boxes):
        if _is_upright(img):
            return ["ꯑꯩꯈꯣꯏꯒꯤ ꯏꯃꯥ ꯂꯣꯟ॥", "ꯏꯪꯂꯤꯁ ꯂꯣꯟꯒ ꯂꯣꯏꯅꯅ"], [0.97, 0.95]
        # Upside down or sideways returns low-confidence noise
        return ["ꯀ", "ꯂ"], [0.42, 0.38]

    for needed_angle in (0, 90, 180, 270):
        raw = _make_tagged_image(needed_angle)
        res = detect_and_orient_image(raw, fake_detect, fake_score, mode="auto")
        assert res.angle_deg == needed_angle, f"Expected {needed_angle}, got {res.angle_deg}"
        assert _is_upright(res.image_rgb)
        assert res.meetei_chars >= 10
        assert res.mean_confidence >= 0.90


def test_detect_and_orient_uses_fast_path_with_hint():
    calls = {"detect": 0, "score": 0}

    def fake_detect(img: np.ndarray):
        calls["detect"] += 1
        h, w = img.shape[:2]
        return [(10, 20, 220, 50)] if w > h else [(20, 10, 50, 220)]

    def fake_score(img: np.ndarray, boxes):
        calls["score"] += 1
        if _is_upright(img):
            return ["ꯃꯅꯤꯄꯨꯔ ꯂꯩꯉꯥꯛ"], [0.98]
        return ["ꯀ83 ꯷꯲"], [0.80]

    raw = _make_tagged_image(90)
    res = detect_and_orient_image(raw, fake_detect, fake_score, mode="auto", hint_angle=90)
    assert res.angle_deg == 90
    # Hint matched cleanly on first pass -> zero extra CRAFT or score passes
    assert calls["detect"] == 1
    assert calls["score"] == 1


def test_detect_and_orient_180_uses_single_craft_pass_against_digit_soup():
    calls = {"detect": 0}

    def fake_detect(img: np.ndarray):
        calls["detect"] += 1
        return [(10, 20, 220, 50), (10, 65, 210, 95)]

    def fake_score(img: np.ndarray, boxes):
        if _is_upright(img):
            return ["ꯑꯩꯈꯣꯏꯒꯤ ꯏꯃꯥ ꯂꯣꯟ", "ꯏꯪꯂꯤꯁ ꯂꯣꯟꯒ ꯂꯣꯏꯅꯅ"], [0.99, 0.98]
        # Realistic upside-down CTC hallucination (high confidence digit-mixed soup)
        return ["ꯀ꯷8꯲ 32ꯉ꯴ 22ꯂꯥ8", "ꯀ83 4ꯂꯥ ꯷ꯉꯂꯥꯠ꯷"], [0.92, 0.91]

    raw = _make_tagged_image(180)
    res = detect_and_orient_image(raw, fake_detect, fake_score, mode="auto")
    assert res.angle_deg == 180
    assert _is_upright(res.image_rgb)
    # Only ONE CRAFT pass was needed because 180° used mirrored boxes
    assert calls["detect"] == 1


def test_manual_override_skips_auto_scoring():
    score_called = False

    def fake_detect(img):
        return [(0, 0, img.shape[1], img.shape[0])]

    def fake_score(img, boxes):
        nonlocal score_called
        score_called = True
        return ["ꯃꯅꯤꯄꯨꯔ"], [0.99]

    img = np.zeros((100, 200, 3), dtype=np.uint8)
    res = detect_and_orient_image(img, fake_detect, fake_score, mode="270")
    assert res.angle_deg == 270
    assert res.image_rgb.shape == (200, 100, 3)
    assert not score_called


def test_score_prefers_horizontal_upright_over_vertical():
    h_boxes = [(0, 0, 200, 30)]
    v_boxes = [(0, 0, 30, 200)]
    assert median_box_aspect(h_boxes) > 1.0
    assert median_box_aspect(v_boxes) < 1.0
    s_h, _, _, _ = score_ocr_orientation(["ꯃꯅꯤꯄꯨꯔ ꯂꯩꯉꯥꯛ"], [0.90], h_boxes)
    s_v, _, _, _ = score_ocr_orientation(["ꯃꯅꯤꯄꯨꯔ ꯂꯩꯉꯥꯛ"], [0.90], v_boxes)
    assert s_h > s_v
