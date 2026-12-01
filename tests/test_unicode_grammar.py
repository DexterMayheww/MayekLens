"""Unit tests for canonical Meetei Mayek Unicode grammar & 3-slot factorization."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mayek_ocr.unicode_grammar import (
    APUN_CHAR,
    CHEITAP_ALL,
    CHEISHING_MAYEK,
    KHUDAM_MAYEK,
    LONSUM_MAYEK,
    LUM_CHAR,
    MAPI_MAYEK,
    NATIVE_56_SPECS,
    NUNG_CHAR,
    MeeteiMayekVocab,
)


def test_native_56_inventory_is_exact():
    assert len(MAPI_MAYEK) == 27
    assert len(LONSUM_MAYEK) == 8
    assert len(CHEITAP_ALL) == 8
    assert len(KHUDAM_MAYEK) == 3
    assert len(CHEISHING_MAYEK) == 10
    assert len(NATIVE_56_SPECS) == 56
    assert len({c for c, _, _ in NATIVE_56_SPECS}) == 56


def test_encode_decode_roundtrip_real_manipuri():
    vocab = MeeteiMayekVocab()
    samples = [
        "ꯃꯤꯇꯩ ꯃꯌꯦꯛ",              # Meetei Mayek
        "ꯏꯝꯐꯥꯜ ꯃꯅꯤꯄꯨꯔ ꯲꯰꯲꯶꯫",     # Imphal Manipur 2026.
        "ꯀꯥꯪ ꯃꯤꯪ ꯀ꯭ꯔꯃ ꯀꯣ꯬",       # Cheitap + Nung, Apun conjunct, Lum tone
        "ꯅꯤꯂꯤꯠ ꯏꯝꯐꯥꯜ (NIELIT) 2026",  # Mixed digits/parens (Latin stripped, digits kept)
    ]
    for s in samples[:3]:
        ids = vocab.encode(s)
        assert vocab.decode(ids) == vocab.normalize(s)
    # Mixed Latin letters are stripped cleanly while preserving digits & punctuation
    norm_mixed = vocab.normalize(samples[3])
    assert "2026" in norm_mixed
    assert "ꯅꯤꯂꯤꯠ" in norm_mixed


def test_lossless_3slot_factorization():
    vocab = MeeteiMayekVocab()
    test_lines = [
        "ꯃꯤꯇꯩ ꯃꯌꯦꯛ ꯏꯝꯐꯥꯜ꯫",
        "ꯀꯥꯪ ꯀꯣꯪ ꯀꯤꯪ",             # Vocalic Cheitap + Nung in same cluster
        "ꯀ꯭ꯔ ꯄ꯭ꯔ ꯁ꯭ꯇ",             # Apun Iyek conjunct clusters
        "ꯀꯣ꯬ ꯀꯥꯪ꯬ ꯛ꯬",             # Lum Iyek tone marks
        "꯰꯱꯲꯳꯴꯵꯶꯷꯸꯹",
    ]
    for line in test_lines:
        base_ids, cheitap_ids, mod_ids = vocab.encode_slots(line)
        reconstructed = vocab.decode_slots(base_ids, cheitap_ids, mod_ids)
        assert reconstructed == vocab.normalize(line), f"Mismatch: {reconstructed!r} != {line!r}"


def test_orthotactic_constraints():
    vocab = MeeteiMayekVocab()

    # Valid Manipuri words/phrases
    valid_cases = [
        "ꯃꯤꯇꯩ ꯃꯌꯦꯛ꯫",
        "ꯀꯥꯪ",          # Mapi + Anap + Nung
        "ꯀ꯭ꯔ",          # Mapi + Apun + Mapi
        "ꯃꯤꯇꯩ꯬",        # Mapi + Cheinap + Lum
        "ꯛ꯬",           # Lonsum + Lum
        "꯲꯰꯲꯶",
    ]
    for text in valid_cases:
        ok, err = vocab.validate_orthotactics(text)
        assert ok, f"Expected valid for {text!r}, got {err}"

    # Illegal orthotactic sequences
    invalid_cases = [
        "ꯣꯀ",           # Leading Cheitap at start of line
        "ꯀ ꯣ",          # Cheitap after space
        "ꯀꯣꯤ",          # Two vocalic Cheitaps in a row
        "ꯛꯣ",           # Vocalic Cheitap on Lonsum
        "꯱ꯣ",           # Vocalic Cheitap on digit
        "ꯀ꯭꯭ꯔ",         # Double Apun
        "ꯀ꯭",           # Dangling Apun at end
        "ꯀ꯭ ꯔ",         # Space directly after Apun
    ]
    for text in invalid_cases:
        ok, _ = vocab.validate_orthotactics(text)
        assert not ok, f"Expected INVALID for {text!r}"

    # Repair drops illegal orphans cleanly
    assert vocab.repair_orthotactics("ꯣꯃꯤꯇꯩ꯭") == "ꯃꯤꯇꯩ"
    assert vocab.repair_orthotactics("ꯀ꯭꯭ꯔ") == "ꯀ꯭ꯔ"


def test_mark_order_normalization():
    vocab = MeeteiMayekVocab()
    # Reversed Lum + Nung should canonicalize to Nung + Lum
    bad = "ꯀ" + LUM_CHAR + NUNG_CHAR
    fixed = vocab.normalize(bad)
    assert fixed == "ꯀ" + NUNG_CHAR + LUM_CHAR
    assert vocab.validate_orthotactics(fixed)[0] is True


def test_ctc_collapse():
    vocab = MeeteiMayekVocab()
    k = vocab.token_to_id["ꯀ"]
    o = vocab.token_to_id["ꯣ"]
    collapsed = vocab.ctc_collapse([0, k, k, 0, o, o, 0])
    assert vocab.decode(collapsed) == "ꯀꯣ"
