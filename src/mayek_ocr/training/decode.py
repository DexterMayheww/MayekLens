"""OCR Evaluation Metrics for Meetei Mayek: CER, Char Accuracy, WER, 1-NED, and Diacritic Error Rate."""

from __future__ import annotations

from typing import Dict, Sequence

from mayek_ocr.unicode_grammar import COMBINING_MARK_SET


def levenshtein(a: Sequence, b: Sequence) -> int:
    """Exact edit distance (uses rapidfuzz if installed, pure Python DP fallback otherwise)."""
    if isinstance(a, str) and isinstance(b, str):
        try:
            from rapidfuzz.distance import Levenshtein  # type: ignore

            return int(Levenshtein.distance(a, b))
        except ImportError:
            pass
    n, m = len(a), len(b)
    if n == 0:
        return m
    if m == 0:
        return n
    prev = list(range(m + 1))
    curr = [0] * (m + 1)
    for i in range(1, n + 1):
        curr[0] = i
        ai = a[i - 1]
        for j in range(1, m + 1):
            cost = 0 if ai == b[j - 1] else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev, curr = curr, prev
    return prev[m]


def compute_ocr_metrics(preds: Sequence[str], targets: Sequence[str]) -> Dict[str, float]:
    """Compute publication-grade OCR metrics including Meetei Mayek diacritic-only error rate."""
    assert len(preds) == len(targets)
    total_char_edits = 0
    total_chars = 0
    total_word_edits = 0
    total_words = 0
    ned_sum = 0.0
    diac_edits = 0
    diac_total = 0

    for pred, tgt in zip(preds, targets):
        c_dist = levenshtein(pred, tgt)
        total_char_edits += c_dist
        total_chars += max(len(tgt), 1)
        ned_sum += 1.0 - (c_dist / max(len(pred), len(tgt), 1))

        pw = pred.split()
        tw = tgt.split()
        total_word_edits += levenshtein(pw, tw)
        total_words += max(len(tw), 1)

        # Diacritic-only stream (Cheitap + Nung + Lum + Apun)
        p_diac = "".join(ch for ch in pred if ch in COMBINING_MARK_SET)
        t_diac = "".join(ch for ch in tgt if ch in COMBINING_MARK_SET)
        if t_diac or p_diac:
            diac_edits += levenshtein(p_diac, t_diac)
            diac_total += max(len(t_diac), 1)

    n = max(len(targets), 1)
    cer = total_char_edits / max(total_chars, 1)
    wer = total_word_edits / max(total_words, 1)
    diac_er = diac_edits / max(diac_total, 1) if diac_total > 0 else 0.0

    return {
        "cer": cer,
        "char_acc": max(0.0, 1.0 - cer),
        "wer": wer,
        "one_minus_ned": ned_sum / n,
        "diacritic_er": diac_er,
    }
