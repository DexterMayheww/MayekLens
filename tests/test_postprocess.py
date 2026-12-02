"""Unit tests for spatial paragraph clustering & Meiteilon sentence segmentation."""

from mayek_ocr.postprocess import filter_meetei_noise_lines, group_lines_to_paragraphs_and_sentences


def test_six_line_two_cheikhei_sentences():
    """6 evenly spaced visual lines containing 2 Cheikhei (॥) sentences should become 2 sentences in 1 paragraph."""
    boxes = [
        (40, 20, 620, 62),
        (40, 82, 650, 124),
        (40, 144, 670, 186),
        (40, 206, 640, 248),
        (40, 268, 660, 310),
        (40, 330, 140, 372),
    ]
    texts = [
        "ꯑꯩꯈꯣꯏ ꯍꯧꯖꯤꯛ ꯁ꯭ꯀꯨꯜ/ꯀꯣꯂꯦꯖ",
        "ꯇꯝꯂꯤꯕꯁꯤꯡꯅ ꯍꯧꯔꯤ ꯑꯩꯈꯣꯏꯒꯤ ꯏꯃꯥ",
        "ꯂꯣꯟꯕꯨ ꯅꯤꯡꯊꯤꯅ ꯂꯩꯕ ꯃꯤꯑꯣꯏ ꯑꯣꯏꯅ ꯁꯥꯏ॥",
        "ꯍꯧꯖꯤꯛ ꯃꯇꯝꯗ ꯑꯩꯈꯣꯏꯒꯤ ꯂꯣꯟ ꯑꯁꯤ",
        "ꯏꯪꯂꯤꯁ ꯂꯣꯟꯒ ꯂꯣꯏꯅꯅ ꯇꯝꯅꯕ ꯍꯣꯠꯅ",
        "ꯂꯩꯔꯤ॥",
    ]
    confs = [0.99] * 6

    paragraphs, sentences = group_lines_to_paragraphs_and_sentences(boxes, texts, confs)
    assert len(paragraphs) == 1
    assert len(sentences) == 2
    assert sentences[0].text.endswith("॥")
    assert len(sentences[0].line_boxes) == 3
    assert sentences[1].text.endswith("॥")
    assert len(sentences[1].line_boxes) == 3


def test_paragraph_gap_splits_even_without_punctuation():
    """A large vertical gap (e.g. signboard header + body) starts a new paragraph and sentence."""
    boxes = [
        (50, 20, 400, 60),
        (50, 75, 420, 115),
        # Big paragraph gap (115 -> 220 = 105px >> 40px line height)
        (50, 220, 440, 260),
    ]
    texts = ["ꯃꯅꯤꯄꯨꯔ ꯂꯩꯉꯥꯛ", "ꯏꯝꯐꯥꯜ ꯃꯌꯣꯜꯂꯝ", "ꯇꯔꯥꯝꯅ ꯑꯣꯛꯆꯔꯤ"]
    confs = [0.98, 0.97, 0.99]

    paragraphs, sentences = group_lines_to_paragraphs_and_sentences(boxes, texts, confs)
    assert len(paragraphs) == 2
    assert len(sentences) == 2
    assert sentences[0].text == "ꯃꯅꯤꯄꯨꯔ ꯂꯩꯉꯥꯛ ꯏꯝꯐꯥꯜ ꯃꯌꯣꯜꯂꯝ"
    assert sentences[1].text == "ꯇꯔꯥꯝꯅ ꯑꯣꯛꯆꯔꯤ"


def test_midline_question_mark_and_cheikhei_splits():
    """Mid-line question mark and Cheikhei should split accurately without breaking decimals."""
    boxes = [
        (20, 10, 500, 50),
        (20, 65, 500, 105),
    ]
    texts = [
        "ꯅꯪ ꯀꯔꯤ ꯇꯧꯔꯤ? ꯃꯃꯜ 3.5 ꯂꯨꯄꯥꯅꯤ॥ ꯑꯃꯁꯨꯡ",
        "ꯃꯁꯤ ꯐꯖꯩ!",
    ]
    confs = [0.95, 0.96]

    paragraphs, sentences = group_lines_to_paragraphs_and_sentences(boxes, texts, confs)
    assert len(paragraphs) == 1
    assert [s.text for s in sentences] == [
        "ꯅꯪ ꯀꯔꯤ ꯇꯧꯔꯤ?",
        "ꯃꯃꯜ 3.5 ꯂꯨꯄꯥꯅꯤ॥",
        "ꯑꯃꯁꯨꯡ ꯃꯁꯤ ꯐꯖꯩ!",
    ]


def test_filter_meetei_noise_drops_browser_toolbar_hallucinations():
    """Hallucinated digit/punctuation lines from Chrome bookmarks bar & icons must be filtered out."""
    boxes = [
        (10, 5, 180, 28),
        (200, 5, 420, 28),
        (600, 35, 800, 75),
        (20, 120, 760, 175),
        (20, 195, 780, 250),
        (20, 270, 140, 325),
    ]
    texts = [
        "91꯴!",
        "꯸ 6101115)!!",
        "11101019 -4111.11,1119111)1;-1꯹1611.11:!!!",
        "ꯑꯩꯈꯣꯏ ꯍꯧꯖꯤꯛ ꯁ꯭ꯀꯨꯜ/ꯀꯣꯂꯦꯖ",
        "ꯏꯪꯂꯤꯁ ꯂꯣꯟꯒ ꯂꯣꯏꯅꯅ ꯇꯝꯅꯕ ꯍꯣꯠꯅ",
        "ꯂꯩꯔꯤ॥",
    ]
    confs = [0.75, 0.75, 0.75, 0.99, 0.99, 0.98]

    fb, ft, fc = filter_meetei_noise_lines(boxes, texts, confs, enabled=True)
    assert len(ft) == 3
    assert ft == [
        "ꯑꯩꯈꯣꯏ ꯍꯧꯖꯤꯛ ꯁ꯭ꯀꯨꯜ/ꯀꯣꯂꯦꯖ",
        "ꯏꯪꯂꯤꯁ ꯂꯣꯟꯒ ꯂꯣꯏꯅꯅ ꯇꯝꯅꯕ ꯍꯣꯠꯅ",
        "ꯂꯩꯔꯤ॥",
    ]
    assert len(fb) == 3 and len(fc) == 3
