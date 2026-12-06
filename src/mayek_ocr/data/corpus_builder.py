"""Institutional Meetei Mayek Monolingual Corpus Builder (Strictly for OCR Rendering & LM).

Sources (ungated, high-trust native `mni_Mtei` text):
1. `wikimedia/wikipedia` (`20231101.mni`) — native Meetei Mayek Wikipedia (CC-BY-SA).
2. `HuggingFaceFW/fineweb-2` (`mni_Mtei` streaming split) — GlotLID-verified web/news text (ODC-By).
3. Programmatic orthographic drills guaranteeing heavy coverage of all 56 native characters,
   Cheitap+Nung combos, Lum Iyek tones, Apun Iyek (C1+꯭+C2) conjuncts, and Cheishing digits.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import random
import re
from typing import Iterable, List, Set, Tuple

from mayek_ocr.unicode_grammar import (
    APUN_CHAR,
    CHEIKHEI_CHAR,
    CHEISHING_MAYEK,
    CHEITAP_VOCALIC,
    LONSUM_MAYEK,
    LUM_CHAR,
    MAPI_MAYEK,
    NUNG_CHAR,
    MeeteiMayekVocab,
)

# Built-in curated real Manipuri seed phrases (fallback + Imphal signboard vocabulary)
IMPHAL_SEED_LINES: List[str] = [
    "ꯃꯤꯇꯩ ꯃꯌꯦꯛ ꯏꯝꯐꯥꯜ ꯃꯅꯤꯄꯨꯔ꯫",
    "ꯃꯅꯤꯄꯨꯔ ꯂꯩꯉꯥꯛ ꯏꯝꯐꯥꯜ꯫",
    "ꯅꯤꯂꯤꯠ ꯏꯝꯐꯥꯜ ꯑꯀꯥꯝꯄꯥꯠ꯫",
    "ꯃꯍꯩ ꯃꯁꯤꯟ ꯇꯝꯕꯒꯤ ꯂꯥꯏꯔꯤꯛ꯫",
    "ꯃꯤꯇꯩꯂꯣꯟ ꯑꯁꯤ ꯃꯅꯤꯄꯨꯔꯒꯤ ꯂꯣꯟꯅꯤ꯫",
    "ꯀꯪꯂꯩꯄꯥꯛ ꯏꯝꯐꯥꯜ ꯲꯰꯲꯶꯫",
    "ꯁꯤꯡꯖꯃꯩ ꯕꯥꯖꯥꯔ ꯏꯝꯐꯥꯜ ꯋꯦꯁ꯭ꯠ꯫",
    "ꯈ꯭ꯋꯥꯏꯔꯝꯕꯟ ꯀꯩꯊꯦꯜ ꯏꯝꯐꯥꯜ꯫",
    "ꯂꯝꯐꯦꯜꯄꯥꯠ ꯏꯝꯐꯥꯜ ꯷꯹꯵꯰꯰꯴꯫",
    "ꯃꯅꯤꯄꯨꯔ ꯌꯨꯅꯤꯚꯔꯁꯤꯇꯤ ꯀꯥꯟꯆꯤꯄꯨꯔ꯫",
    "ꯃꯤꯇꯩ ꯃꯌꯦꯛ ꯇꯝꯕ ꯂꯥꯏꯔꯤꯛ ꯱꯹꯸꯰-꯲꯰꯲꯶",
    "ꯀꯥꯪꯂꯥ ꯄꯥꯂꯦꯁ ꯏꯝꯐꯥꯜ ꯃꯅꯤꯄꯨꯔ꯫",
    "ꯂꯣꯛꯇꯥꯛ ꯄꯥꯠ ꯃꯣꯏꯔꯥꯪ ꯃꯅꯤꯄꯨꯔ꯫",
    "ꯄ꯭ꯔꯣꯖꯦꯛꯠ ꯃꯌꯦꯛꯂꯦꯟꯁ ꯲꯰꯲꯶",
    "ꯁ꯭ꯀꯨꯜ ꯑꯃꯁꯨꯪ ꯀꯣꯂꯦꯖ ꯂꯥꯏꯔꯤꯛ",
    "ꯁ꯭ꯀꯨꯜ/ꯀꯣꯂꯦꯖ ꯁ꯭ꯀꯨꯜ/ꯃꯍꯩ ꯇꯝꯐꯝꯁꯤꯡꯗ꯫",
    "ꯏꯝꯐꯥꯜ, ꯗꯤꯁꯦꯝꯕꯔ ꯰꯱ (ꯍꯨꯏꯌꯦꯟ): ꯃꯅꯤꯄꯨꯔꯒꯤ ꯇꯤꯝ ꯇꯔꯥꯝꯅ ꯑꯣꯛꯈ꯭ꯔꯦ꯫",
    "ꯂꯦꯍ, ꯅꯣꯚꯦꯝꯕꯔ ꯰꯲ (ꯑꯦꯖꯦꯟꯁꯤ): ꯵.꯵ ꯌꯧꯅ ꯌꯨꯍꯥ ꯍꯥꯈ꯭ꯔꯦ꯫ ꯌꯨꯍꯥ ꯑꯗꯨ ꯉꯁꯤ ꯍꯥꯈꯤꯕꯅꯤ꯫",
    "ꯒꯣꯜꯗ ꯃꯦꯗꯜ ꯲꯷, ꯁꯤꯜꯚꯔ ꯱꯲, ꯕ꯭ꯔꯣꯟꯖ ꯳ ꯐꯪꯂꯦ꯫ ꯃꯤꯡꯆꯠ ꯄꯨꯔꯛꯈꯤꯕꯅꯤ꯫",
    "ꯁꯤꯅꯤꯌꯔ, ꯖꯨꯅꯤꯌꯔ, ꯁꯕ-ꯖꯨꯅꯤꯌꯔ ꯆꯦꯝꯄꯤꯌꯟꯁꯤꯞ ꯲꯰꯲꯶ (ꯑꯦ.ꯑꯩꯆ.ꯑꯦ.)꯫",
    "꯳꯵.꯳꯹꯵ ꯑꯃꯁꯨꯡ ꯷꯶.꯴꯸꯶ ꯗꯤꯒ꯭ꯔꯤꯗ ꯑꯣꯏꯈꯤ꯫ ꯃꯤꯌꯥꯝꯅ ꯆꯦꯛꯁꯤꯟ ꯊꯧꯔꯥꯡ ꯂꯧꯈꯠꯈꯤ꯫",
]

_PARA_SPLIT_RE = re.compile(r"[\n\r\t]+")
UNAP_CHAR = "\uabe8"       # ꯨ
TIL_CHAR = "\uabc7"        # ꯇ
KHOU_CHAR = "\uabc8"       # ꯈ
WAI_CHAR = "\uabcb"        # ꯋ
LAI_LONSUM_CHAR = "\uabdc" # ꯜ

# High-frequency real Manipuri words containing Til (ꯇ), Til+Lai Lonsum (ꯇꯜ), Wai (ꯋ), and Khou (ꯈ)
TIL_LONSUM_REAL_WORDS: Tuple[str, ...] = (
    "ꯇꯥꯏꯇꯜ", "ꯍꯣꯁ꯭ꯄꯤꯇꯜ", "ꯀꯦꯄꯤꯇꯜ", "ꯗꯤꯖꯤꯇꯜ", "ꯇꯣꯇꯜ", "ꯃꯦꯇꯜ", "ꯄꯣꯔꯇꯜ",
    "ꯇꯜ", "ꯇꯜꯂꯤ", "ꯇꯜꯂꯕ", "ꯇꯜꯂꯛꯄ", "ꯇꯜꯂꯦ", "ꯇꯜꯂꯨ", "ꯇꯜꯒꯤ", "ꯇꯜꯗ",
    "ꯇꯝꯕ", "ꯇꯝꯐꯝ", "ꯇꯝꯂꯤ", "ꯇꯟꯕ", "ꯇꯛꯄ", "ꯇꯞꯅ", "ꯇꯠꯄ", "ꯇꯡꯈꯥꯏ",
    "ꯇꯤꯝ", "ꯇꯔꯥ", "ꯇꯔꯨꯛ", "ꯇꯔꯦꯠ", "ꯇꯨꯡꯗ", "ꯇꯧꯕ", "ꯇꯥꯕ", "ꯇꯥꯔꯤ", "ꯇꯥꯈꯤ",
    "ꯑꯣꯚꯔꯑꯣꯜ", "ꯆꯦꯝꯄꯤꯌꯟ", "ꯐꯨꯠꯕꯣꯜ", "ꯍꯧꯈꯤꯕ", "ꯋꯥꯔꯤ", "ꯋꯥꯍꯩ", "ꯋꯥꯈꯜ", "ꯋꯥꯔꯣꯜ",
)

# Direct minimal pairs contrasting `ꯇ`/`ꯇꯜ` vs `ꯋ` (both 2-glyph `ꯇꯜ` and calligraphic `ꯇ` -> `ꯋ`)
TIL_VS_WAI_PAIRS: Tuple[Tuple[str, str], ...] = (
    ("ꯇꯜ", "ꯋ"),
    ("ꯇꯥꯏꯇꯜ", "ꯇꯥꯏꯋ"),
    ("ꯇꯥꯏꯇꯜ", "ꯋꯥꯏꯇꯜ"),
    ("ꯇꯤꯝ", "ꯋꯤꯝ"),
    ("ꯇꯥꯜ", "ꯋꯥꯜ"),
    ("ꯇꯥꯜꯀꯇꯣꯔ", "ꯋꯥꯜꯀꯇꯣꯔ"),
    ("ꯇꯥ", "ꯋꯥ"),
    ("ꯇꯤ", "ꯋꯤ"),
    ("ꯇ꯭ꯔꯦꯅꯤꯡ", "ꯋ꯭ꯔꯦꯅꯤꯡ"),
    ("ꯍꯣꯁ꯭ꯄꯤꯇꯜ", "ꯍꯣꯁ꯭ꯄꯤꯋ"),
    ("ꯀꯦꯄꯤꯇꯜ", "ꯀꯦꯄꯤꯋ"),
    ("ꯗꯤꯖꯤꯇꯜ", "ꯗꯤꯖꯤꯋ"),
    ("ꯇꯣꯇꯜ", "ꯇꯣꯋ"),
    ("ꯃꯦꯇꯜ", "ꯃꯦꯋ"),
    ("ꯇꯜꯂꯤ", "ꯋꯂꯤ"),
    ("ꯇꯜꯂꯕ", "ꯋꯕ"),
    ("ꯃꯇꯜ", "ꯃꯋ"),
    ("ꯑꯇꯜ", "ꯑꯋ"),
    ("ꯀꯇꯜ", "ꯀꯋ"),
    ("ꯁꯇꯜ", "ꯁꯋ"),
    ("ꯂꯇꯜ", "ꯂꯋ"),
    ("ꯄꯇꯜ", "ꯄꯋ"),
    ("ꯅꯇꯜ", "ꯅꯋ"),
    ("ꯍꯇꯜ", "ꯍꯋ"),
    ("ꯇꯜꯗ", "ꯋꯗ"),
    ("ꯇꯜꯒꯤ", "ꯋꯒꯤ"),
    ("ꯇꯜꯅ", "ꯋꯅ"),
)

# Direct minimal pairs contrasting `ꯇ` (Til) vs `ꯈ` (Khou) & `ꯗ` (Dil) across vowels, Lonsums & Apun conjuncts
TIL_VS_KHOU_PAIRS: Tuple[Tuple[str, str], ...] = (
    ("ꯇꯥ", "ꯈꯥ"), ("ꯇꯤ", "ꯈꯤ"), ("ꯇꯨ", "ꯈꯨ"), ("ꯇꯦ", "ꯈꯦ"),
    ("ꯇꯣ", "ꯈꯣ"), ("ꯇꯩ", "ꯈꯩ"), ("ꯇꯧ", "ꯈꯧ"), ("ꯇꯪ", "ꯈꯪ"),
    ("ꯇꯜ", "ꯈꯜ"), ("ꯇꯝ", "ꯈꯝ"), ("ꯇꯟ", "ꯈꯟ"), ("ꯇꯛ", "ꯈꯛ"),
    ("ꯇꯠ", "ꯈꯠ"), ("ꯇꯞ", "ꯈꯞ"), ("ꯇꯡ", "ꯈꯡ"), ("ꯇꯢ", "ꯈꯢ"),
    ("ꯇꯝꯕ", "ꯈꯝꯕ"), ("ꯇꯥꯕ", "ꯈꯥꯕ"), ("ꯇꯧꯕ", "ꯈꯧꯕ"), ("ꯇꯤꯟꯕ", "ꯈꯤꯟꯕ"),
    ("ꯇꯨꯡꯗ", "ꯈꯨꯡꯗ"), ("ꯇꯥꯔꯤ", "ꯈꯥꯔꯤ"), ("ꯇꯥꯈꯤ", "ꯈꯥꯈꯤ"), ("ꯇꯔꯥ", "ꯈꯔꯥ"),
    ("ꯇꯔꯨꯛ", "ꯈꯔꯨꯛ"), ("ꯇꯔꯦꯠ", "ꯈꯔꯦꯠ"), ("ꯇꯤꯝ", "ꯈꯤꯝ"), ("ꯇꯥꯏꯇꯜ", "ꯈꯥꯏꯈꯜ"),
    ("ꯁ꯭ꯇꯦꯗꯤꯌꯝ", "ꯁ꯭ꯈꯦꯗꯤꯌꯝ"), ("ꯁ꯭ꯇꯦ", "ꯁ꯭ꯈꯦ"), ("ꯇꯨꯔꯇꯨꯛ", "ꯈꯨꯔꯇꯨꯛ"),
    ("ꯇꯤꯝ", "ꯗꯤꯝ"), ("ꯇꯤ", "ꯗꯤ"), ("ꯇꯥ", "ꯗꯥ"), ("ꯇꯨ", "ꯗꯨ"),
    ("ꯇꯦ", "ꯗꯦ"), ("ꯇꯣ", "ꯗꯣ"), ("ꯇꯜ", "ꯗꯜ"), ("ꯂꯦꯇꯤꯆ꯭ꯌꯨꯗ", "ꯂꯦꯗꯤꯆ꯭ꯌꯨꯗ"),
)

# High-frequency real Manipuri words containing Unap (ꯨ) & Apun+Unap (꯭+C+ꯨ) for targeted v2.2 drills
UNAP_REAL_WORDS: Tuple[str, ...] = (
    "ꯌꯨꯍꯥ", "ꯑꯗꯨ", "ꯑꯗꯨꯗ", "ꯑꯃꯁꯨꯡ", "ꯃꯅꯤꯄꯨꯔ", "ꯃꯅꯤꯄꯨꯔꯒꯤ", "ꯄꯨꯔꯛꯈ꯭ꯔꯦ",
    "ꯂꯧꯗꯨꯅ", "ꯁꯤꯟꯗꯨꯅ", "ꯇꯨꯡꯗ", "ꯅꯨꯄꯥ", "ꯅꯨꯄꯤ", "ꯍꯨꯝꯅꯤ", "ꯈꯨꯗꯣꯡꯊꯤꯕ",
    "ꯂꯣꯡꯒꯤꯆꯨꯗ", "ꯁꯔꯨꯛ", "ꯃꯨꯏꯑꯦꯊꯥꯏ", "ꯀꯣꯅꯨꯡ", "ꯃꯍꯨꯠ", "ꯍꯨꯛꯇꯨꯅ",
    "ꯈꯨꯠꯁꯤꯟꯅꯔꯛꯈ꯭ꯔꯦ", "ꯖꯨꯅꯤꯌꯔ", "ꯁꯨꯕ", "ꯄꯨꯟꯅ", "ꯊꯨꯡꯂꯕꯗ", "ꯏꯃꯨꯡ",
    "ꯃꯅꯨꯡꯒꯤ", "ꯌꯨꯅꯤꯚꯔꯁꯤꯇꯤ", "ꯍꯨꯏꯌꯦꯟ", "ꯅꯨꯃꯤꯠ", "ꯂꯨꯊꯅ", "ꯊꯨꯔꯗꯨꯛ",
    "ꯄꯨꯛꯅꯤꯡ", "ꯃꯨꯍꯝꯃꯗ", "ꯕꯕꯨꯜ", "ꯍꯤꯗꯨꯔ", "ꯁꯥꯔꯇꯤꯐꯤꯀꯦꯠꯁꯤꯡꯁꯨ",
)

APUN_UNAP_MINIMAL_PAIRS: Tuple[Tuple[str, str], ...] = (
    ("ꯁ꯭ꯀꯨꯜ", "ꯁ꯭ꯀꯜ"),
    ("ꯄ꯭ꯔꯨꯐ", "ꯄ꯭ꯔꯐ"),
    ("ꯒ꯭ꯔꯨꯞ", "ꯒ꯭ꯔꯞ"),
    ("ꯀ꯭ꯔꯨ", "ꯀ꯭ꯔ"),
    ("ꯇ꯭ꯔꯨ", "ꯇ꯭ꯔ"),
    ("ꯕ꯭ꯔꯨ", "ꯕ꯭ꯔ"),
    ("ꯁ꯭ꯇꯨꯗꯦꯟꯠ", "ꯁ꯭ꯇꯗꯦꯟꯠ"),
    ("ꯁ꯭ꯀꯨꯇꯔ", "ꯁ꯭ꯀꯇꯔ"),
    ("ꯅ꯭ꯌꯨ", "ꯅ꯭ꯌ"),
    ("ꯆ꯭ꯌꯨ", "ꯆ꯭ꯌ"),
    ("ꯐ꯭ꯂꯨ", "ꯐ꯭ꯂ"),
    ("ꯕ꯭ꯂꯨ", "ꯕ꯭ꯂ"),
    ("ꯒ꯭ꯂꯨ", "ꯒ꯭ꯂ"),
    ("ꯁ꯭ꯔꯨ", "ꯁ꯭ꯔ"),
    ("ꯈ꯭ꯔꯨ", "ꯈ꯭ꯔ"),
    ("ꯗ꯭ꯔꯨ", "ꯗ꯭ꯔ"),
    ("ꯇ꯭ꯔꯨꯞ", "ꯇ꯭ꯔꯞ"),
    ("ꯄ꯭ꯂꯨꯇꯣ", "ꯄ꯭ꯂꯇꯣ"),
    ("ꯁ꯭ꯀꯨꯜ/ꯀꯣꯂꯦꯖ", "ꯁ꯭ꯀꯜ/ꯀꯣꯂꯦꯖ"),
    ("ꯁ꯭ꯀꯨꯜ/ꯃꯍꯩ", "ꯁ꯭ꯀꯜ/ꯃꯍꯩ"),
)

DATELINE_CITIES: Tuple[str, ...] = (
    "ꯏꯝꯐꯥꯜ", "ꯂꯦꯍ", "ꯅ꯭ꯌꯨ ꯗꯦꯂꯤ", "ꯀꯣꯂꯀꯇꯥ", "ꯒꯨꯋꯥꯍꯥꯇꯤ", "ꯊꯧꯕꯥꯜ", "ꯕꯤꯁ꯭ꯅꯨꯄꯨꯔ", "ꯀꯛꯆꯤꯡ",
)
DATELINE_MONTHS: Tuple[str, ...] = (
    "ꯖꯥꯅꯨꯋꯥꯔꯤ", "ꯐꯦꯕ꯭ꯔꯨꯋꯥꯔꯤ", "ꯃꯥꯔꯆ", "ꯑꯦꯄ꯭ꯔꯤꯜ", "ꯃꯦ", "ꯖꯨꯟ",
    "ꯖꯨꯂꯥꯏ", "ꯑꯣꯒꯁ꯭ꯠ", "ꯁꯦꯞꯇꯦꯝꯕꯔ", "ꯑꯣꯛꯇꯣꯕꯔ", "ꯅꯣꯚꯦꯝꯕꯔ", "ꯗꯤꯁꯦꯝꯕꯔ",
)
DATELINE_AGENCIES: Tuple[str, ...] = (
    "ꯍꯨꯏꯌꯦꯟ", "ꯑꯦꯖꯦꯟꯁꯤ", "ꯑꯩꯆ.ꯑꯦꯟ.ꯑꯦꯁ.", "ꯄꯤ.ꯇꯤ.ꯑꯥꯏ.", "ꯑꯦ.ꯑꯩꯆ.ꯑꯦ.", "ꯑꯦꯝ ꯇꯤ ꯑꯦꯐ ꯑꯥꯏ",
)


def _extract_lines_from_docs(
    texts: Iterable[str],
    vocab: MeeteiMayekVocab,
    min_chars: int = 3,
    max_chars: int = 72,
    max_words: int = 10,
    min_mtei_ratio: float = 0.65,
    limit: int = 40000,
    seed: int = 42,
) -> List[str]:
    """Extract realistic multi-word lines from natural Manipuri docs while PRESERVING `꯫` (Cheikhei)
    both mid-line (sentence boundary inside a newspaper line) and end-of-line."""
    rng = random.Random(seed)
    lines: List[str] = []
    seen: Set[str] = set()

    for doc in texts:
        if len(lines) >= limit:
            break
        if not doc or not isinstance(doc, str):
            continue
        for para in _PARA_SPLIT_RE.split(doc):
            norm = vocab.normalize(para)
            if len(norm) < min_chars or vocab.mtei_ratio(norm) < min_mtei_ratio:
                continue
            # Ensure a clean space after Cheikhei when two sentences touch directly (`...꯫ꯃꯍꯥꯛ...`)
            norm = re.sub(r"꯫(?=[^\s])", "꯫ ", norm)
            words = [w for w in norm.split(" ") if w]
            if not words:
                continue
            # Slide 2..max_words windows directly across the paragraph so ~25-30% naturally contain mid-line `꯫`
            idx = 0
            while idx < len(words) and len(lines) < limit:
                win_len = rng.randint(2, max_words)
                cand = " ".join(words[idx : idx + win_len]).strip()
                idx += max(1, win_len - 1) if len(words) > win_len else win_len
                if min_chars <= len(cand) <= max_chars and cand not in seen:
                    if vocab.mtei_ratio(cand) >= min_mtei_ratio:
                        ok, _ = vocab.validate_orthotactics(cand)
                        if not ok:
                            cand = vocab.repair_orthotactics(cand)
                        if min_chars <= len(cand) <= max_chars and cand not in seen:
                            seen.add(cand)
                            lines.append(cand)
    return lines


def generate_apun_unap_drills(
    vocab: MeeteiMayekVocab,
    count: int = 3000,
    seed: int = 1042,
) -> List[str]:
    """Generate targeted Noto/multi-font minimal-pair drills contrasting `C1+꯭+C2` vs `C1+꯭+C2+ꯨ`
    and `C1+꯭+C2+<cheitap>` (directly addressing the Noto Sans Apun+Unap visual collision)."""
    rng = random.Random(seed)
    mapis = [c for c, _ in MAPI_MAYEK]
    lonsums = [c for c, _ in LONSUM_MAYEK]
    cheitaps = [c for c, _ in CHEITAP_VOCALIC]

    drills: List[str] = []
    for i in range(count):
        words: List[str] = []
        n_words = rng.randint(2, 6)
        mode = i % 4
        for _ in range(n_words):
            if mode == 0:
                # Real Manipuri minimal pairs (`ꯁ꯭ꯀꯨꯜ` vs `ꯁ꯭ꯀꯜ`, `ꯁ꯭ꯀꯨꯜ/ꯀꯣꯂꯦꯖ`, etc.)
                w_unap, w_bare = rng.choice(APUN_UNAP_MINIMAL_PAIRS)
                words.append(w_unap if rng.random() < 0.72 else w_bare)
            elif mode == 1:
                # Direct side-by-side contrastive pair inside the same line
                w_unap, w_bare = rng.choice(APUN_UNAP_MINIMAL_PAIRS)
                if rng.random() < 0.5:
                    words.append(w_unap)
                    words.append(w_bare)
                else:
                    c1, c2 = rng.choice(mapis), rng.choice(mapis)
                    tail = rng.choice(lonsums) if rng.random() < 0.45 else ""
                    words.append(c1 + APUN_CHAR + c2 + UNAP_CHAR + tail)
                    words.append(c1 + APUN_CHAR + c2 + tail)
            elif mode == 2:
                # General synthetic C1 + ꯭ + C2 + ꯨ (heavy coverage across all 27x27 consonant pairs)
                c1, c2 = rng.choice(mapis), rng.choice(mapis)
                w = c1 + APUN_CHAR + c2 + UNAP_CHAR
                if rng.random() < 0.30:
                    w += NUNG_CHAR
                if rng.random() < 0.40:
                    w += rng.choice(lonsums)
                if rng.random() < 0.25:
                    # Add a zero-space `/` compound like `ꯁ꯭ꯀꯨꯜ/ꯀꯣꯂꯦꯖ`
                    w += "/" + rng.choice(UNAP_REAL_WORDS)
                words.append(w)
            else:
                # Contrast C1 + ꯭ + C2 + {all 7 cheitaps} with real Unap words
                if rng.random() < 0.65:
                    c1, c2 = rng.choice(mapis), rng.choice(mapis)
                    ch = UNAP_CHAR if rng.random() < 0.50 else rng.choice(cheitaps)
                    w = c1 + APUN_CHAR + c2 + ch
                    if rng.random() < 0.35:
                        w += rng.choice(lonsums)
                    words.append(w)
                else:
                    words.append(rng.choice(UNAP_REAL_WORDS))

        line = " ".join(words[:7])
        if rng.random() < 0.30:
            line += CHEIKHEI_CHAR
        line = vocab.repair_orthotactics(line)
        if 3 <= len(line) <= 72:
            drills.append(line)
    return drills


def generate_til_confusable_drills(
    vocab: MeeteiMayekVocab,
    count: int = 3500,
    seed: int = 2042,
) -> List[str]:
    """Generate targeted contrastive minimal-pair drills resolving `ꯇꯜ -> ꯋ` and `ꯇ -> ꯈ`
    confusions across condensed RATHA99 newsprint and all Unicode fonts."""
    rng = random.Random(seed)
    mapis = [c for c, _ in MAPI_MAYEK]
    lonsums = [c for c, _ in LONSUM_MAYEK]
    cheitaps = [c for c, _ in CHEITAP_VOCALIC]
    digits = [c for c, _ in CHEISHING_MAYEK]
    til_apun_starts = ("ꯁ꯭ꯇ", "ꯇ꯭ꯔ", "ꯇ꯭ꯂ", "ꯄ꯭ꯇ", "ꯀ꯭ꯇ", "ꯅ꯭ꯇ", "ꯃ꯭ꯇ", "ꯂ꯭ꯇ")
    wai_real = ("ꯋꯥ", "ꯋꯥꯔꯤ", "ꯋꯥꯍꯩ", "ꯋꯥꯈꯜ", "ꯋꯥꯔꯣꯜ", "ꯋꯥꯔꯦꯞ", "ꯑꯋꯥꯕ", "ꯋꯥꯏ", "ꯋꯦꯁ꯭ꯠ")

    drills: List[str] = []
    for i in range(count):
        words: List[str] = []
        mode = i % 4

        if mode == 0:
            # Direct same-line contrastive `ꯇꯜ` vs `ꯋ` minimal pairs + real `ꯇꯜ` words
            for _ in range(rng.randint(2, 3)):
                w_tl, w_w = rng.choice(TIL_VS_WAI_PAIRS)
                if rng.random() < 0.5:
                    words.extend([w_tl, w_w])
                else:
                    words.extend([w_w, w_tl])
            if rng.random() < 0.55:
                words.append(rng.choice(TIL_LONSUM_REAL_WORDS))
        elif mode == 1:
            # Direct same-line contrastive `ꯇ` vs `ꯈ` minimal pairs (same vowel/coda context)
            for _ in range(rng.randint(2, 4)):
                w_t, w_k = rng.choice(TIL_VS_KHOU_PAIRS)
                if rng.random() < 0.5:
                    words.extend([w_t, w_k])
                else:
                    words.extend([w_k, w_t])
        elif mode == 2:
            # Exhaustive `ꯇ` + all 8 Lonsums, all 7 Cheitaps, & Apun conjuncts contrasted with `ꯋ` & `ꯈ`
            for _ in range(rng.randint(3, 6)):
                r = rng.random()
                if r < 0.35:
                    # `ꯇ` + Lonsum (heavily weighting `ꯜ`, plus all 8 Lonsums)
                    lon = LAI_LONSUM_CHAR if rng.random() < 0.45 else rng.choice(lonsums)
                    pref = rng.choice(mapis) if rng.random() < 0.40 else ""
                    w = pref + TIL_CHAR + lon
                    if rng.random() < 0.35:
                        w += rng.choice(("ꯒꯤ", "ꯗ", "ꯅ", "ꯂꯤ", "ꯕ"))
                    words.append(w)
                elif r < 0.60:
                    # `ꯇ` + Cheitap (+ optional Nung/Lonsum)
                    w = TIL_CHAR + rng.choice(cheitaps)
                    if rng.random() < 0.25:
                        w += NUNG_CHAR
                    if rng.random() < 0.45:
                        w += rng.choice(lonsums)
                    words.append(w)
                elif r < 0.75:
                    # Apun conjunct containing `ꯇ`
                    w = rng.choice(til_apun_starts)
                    if rng.random() < 0.65:
                        w += rng.choice(cheitaps)
                    if rng.random() < 0.45:
                        w += rng.choice(lonsums)
                    words.append(w)
                elif r < 0.88:
                    # Contrast with `ꯋ` + Cheitap/real word
                    words.append(rng.choice(wai_real) if rng.random() < 0.6 else (WAI_CHAR + rng.choice(cheitaps)))
                else:
                    # Contrast with `ꯈ` + Cheitap/Lonsum
                    w = KHOU_CHAR + (rng.choice(cheitaps) if rng.random() < 0.6 else "")
                    if rng.random() < 0.5:
                        w += rng.choice(lonsums)
                    words.append(w)
        else:
            # Mode 3: Authentic Manipuri newspaper clauses mixing `ꯇ`, `ꯇꯜ`, `ꯋ`, `ꯈ`, numbers & `꯫`
            num = "".join(rng.choices(digits, k=rng.randint(1, 3)))
            w1 = rng.choice(("ꯇꯥꯏꯇꯜ", "ꯍꯣꯁ꯭ꯄꯤꯇꯜ", "ꯀꯦꯄꯤꯇꯜ", "ꯗꯤꯖꯤꯇꯜ", "ꯇꯣꯇꯜ", "ꯇꯜꯂꯤ", "ꯇꯜꯂꯕ"))
            w2 = rng.choice(TIL_LONSUM_REAL_WORDS)
            w3 = rng.choice(wai_real)
            w4 = rng.choice(("ꯍꯧꯈꯤꯕ", "ꯇꯥꯈꯤ", "ꯈꯪꯂꯤ", "ꯈꯨꯠ", "ꯈ꯭ꯋꯥꯏꯗꯒꯤ", "ꯇꯝꯕ", "ꯇꯤꯝ"))
            templates = [
                f"ꯑꯣꯚꯔꯑꯣꯜ ꯇꯤꯝ ꯆꯦꯝꯄꯤꯌꯟꯒꯤ {w1} {w2} {num}",
                f"{w2}, {w1} ꯑꯃꯁꯨꯡ {w3} {w4}",
                f"{w4} {w1} {num} {w3} {w2}",
                f"{w1} {w4} ({w3}) {w2}",
            ]
            line = rng.choice(templates)
            if rng.random() < 0.45:
                line += CHEIKHEI_CHAR
            line = vocab.repair_orthotactics(line)
            if 3 <= len(line) <= 72:
                drills.append(line)
            continue

        line = " ".join(words[:7])
        if rng.random() < 0.30:
            line += CHEIKHEI_CHAR
        line = vocab.repair_orthotactics(line)
        if 3 <= len(line) <= 72:
            drills.append(line)
    return drills


def generate_rare_orthographic_drills(
    vocab: MeeteiMayekVocab,
    count: int = 3500,
    seed: int = 42,
) -> List[str]:
    """Generate orthotactically legal drill lines oversampling Cheitap/Unap, Apun, Lonsum, Digits,
    real Manipuri newspaper punctuation/datelines, decimals, zero-space slashes, and mid-line `꯫`."""
    rng = random.Random(seed)
    mapis = [c for c, _ in MAPI_MAYEK]
    lonsums = [c for c, _ in LONSUM_MAYEK]
    cheitaps = [c for c, _ in CHEITAP_VOCALIC]
    # Oversample Unap (ꯨ) 2.5x inside Cheitap stress drills
    cheitaps_weighted = cheitaps + [UNAP_CHAR, UNAP_CHAR]
    digits = [c for c, _ in CHEISHING_MAYEK]
    ascii_digits = list("0123456789")

    def _rand_word() -> str:
        if rng.random() < 0.45:
            return rng.choice(UNAP_REAL_WORDS)
        syls = []
        for _ in range(rng.randint(1, 3)):
            s = rng.choice(mapis)
            if rng.random() < 0.78:
                s += rng.choice(cheitaps_weighted)
            if rng.random() < 0.25:
                s += NUNG_CHAR
            syls.append(s)
        if rng.random() < 0.40:
            syls.append(rng.choice(lonsums))
        return "".join(syls)

    drills: List[str] = []
    for i in range(count):
        mode = i % 6
        if mode == 4:
            # Authentic Manipuri newspaper datelines, mid-line `꯫`, parentheticals, quotes, hyphens, commas
            sub = i % 5
            if sub == 0:
                city = rng.choice(DATELINE_CITIES)
                month = rng.choice(DATELINE_MONTHS)
                day = "".join(rng.choices(digits, k=2))
                ag = rng.choice(DATELINE_AGENCIES)
                line = f"{city}, {month} {day} ({ag}): {_rand_word()} {_rand_word()}"
            elif sub == 1:
                # Mid-line Cheikhei (sentence 1 ends with ꯫, sentence 2 starts on the SAME line!)
                p1 = " ".join(_rand_word() for _ in range(rng.randint(2, 3)))
                p2 = " ".join(_rand_word() for _ in range(rng.randint(2, 3)))
                line = f"{p1}{CHEIKHEI_CHAR} {p2}"
                if rng.random() < 0.40:
                    line += CHEIKHEI_CHAR
            elif sub == 2:
                # Commas, hyphens, and parentheses (like `ꯁꯤꯅꯤꯌꯔ, ꯖꯨꯅꯤꯌꯔ, ꯁꯕ-ꯖꯨꯅꯤꯌꯔ (ꯑꯦꯝ ꯇꯤ ꯑꯦ)`)
                w1, w2, w3, w4 = _rand_word(), _rand_word(), _rand_word(), _rand_word()
                ag = rng.choice(DATELINE_AGENCIES)
                line = f"{w1}, {w2}, {w3}-{w4} ({ag})"
            elif sub == 3:
                # Decimal & comma-grouped Meetei numbers in news sentences (`꯵.꯵`, `꯳꯵.꯳꯹꯵`, `꯴꯳,꯴꯹꯶`)
                if rng.random() < 0.65:
                    n_int = "".join(rng.choices(digits, k=rng.randint(1, 2)))
                    n_dec = "".join(rng.choices(digits, k=rng.randint(1, 3)))
                    num = f"{n_int}.{n_dec}"
                else:
                    n_hi = "".join(rng.choices(digits, k=rng.randint(1, 2)))
                    n_lo = "".join(rng.choices(digits, k=3))
                    num = f"{n_hi},{n_lo}"
                line = f"{_rand_word()} {num} {_rand_word()} {_rand_word()}{CHEIKHEI_CHAR if rng.random() < 0.5 else ''}"
            else:
                # Quotes, ?, !, :, ;
                punct = rng.choice(["?", "!", ":", ";"])
                w1, w2, w3 = _rand_word(), _rand_word(), _rand_word()
                if rng.random() < 0.5:
                    line = f'"{w1}" {w2} {w3}{punct}'
                else:
                    line = f"{w1}: {w2}, {w3}{punct}"
            line = vocab.repair_orthotactics(line)
            if 3 <= len(line) <= 72:
                drills.append(line)
            continue

        if mode == 5:
            # Zero-space slash (`/`) compounds + real Unap-dense phrases
            parts: List[str] = []
            for _ in range(rng.randint(2, 4)):
                if rng.random() < 0.55:
                    parts.append(f"{_rand_word()}/{_rand_word()}")
                else:
                    parts.append(rng.choice(UNAP_REAL_WORDS))
            line = " ".join(parts)
            if rng.random() < 0.35:
                line += CHEIKHEI_CHAR
            line = vocab.repair_orthotactics(line)
            if 3 <= len(line) <= 72:
                drills.append(line)
            continue

        words: List[str] = []
        n_words = rng.randint(2, 7)
        for _ in range(n_words):
            if mode == 0:
                # Heavy Cheitap (2.5x Unap) + Nung + Lum drill + real Manipuri Unap words
                if rng.random() < 0.45:
                    words.append(rng.choice(UNAP_REAL_WORDS))
                else:
                    syls = []
                    for _ in range(rng.randint(1, 3)):
                        s = rng.choice(mapis)
                        if rng.random() < 0.80:
                            s += rng.choice(cheitaps_weighted)
                        if rng.random() < 0.30:
                            s += NUNG_CHAR
                        if rng.random() < 0.20:
                            s += LUM_CHAR
                        syls.append(s)
                    if rng.random() < 0.45:
                        syls.append(rng.choice(lonsums))
                    words.append("".join(syls))
            elif mode == 1:
                # Apun Iyek (C1 + ꯭ + C2) conjunct drill (with heavy Unap representation)
                c1, c2 = rng.choice(mapis), rng.choice(mapis)
                w = c1 + APUN_CHAR + c2
                if rng.random() < 0.72:
                    w += rng.choice(cheitaps_weighted)
                if rng.random() < 0.35:
                    w += rng.choice(lonsums)
                words.append(w)
            elif mode == 2:
                # Cheishing native digits, decimals, dates & ASCII digits
                r = rng.random()
                if r < 0.45:
                    words.append("".join(rng.choices(digits, k=rng.randint(2, 6))))
                elif r < 0.72:
                    words.append(
                        f"{''.join(rng.choices(digits, k=rng.randint(1, 2)))}.{''.join(rng.choices(digits, k=rng.randint(1, 3)))}"
                    )
                elif r < 0.86:
                    words.append(
                        f"{''.join(rng.choices(digits, k=2))}-{''.join(rng.choices(digits, k=2))}-{''.join(rng.choices(digits, k=4))}"
                    )
                else:
                    words.append("".join(rng.choices(ascii_digits, k=rng.randint(2, 4))))
            else:
                # Mode 3: Lom Iyek (borrowed consonants U+ABD2..U+ABDA) + Lonsum coda drill
                lom = mapis[18:]
                c = rng.choice(lom)
                if rng.random() < 0.65:
                    c += rng.choice(cheitaps_weighted)
                if rng.random() < 0.50:
                    c += rng.choice(lonsums)
                words.append(c)

        line = " ".join(words)
        if rng.random() < 0.35:
            line += CHEIKHEI_CHAR
        line = vocab.repair_orthotactics(line)
        if 3 <= len(line) <= 72:
            drills.append(line)
    return drills


def _load_hf_texts(source_name: str, config: str, split: str, text_field: str, max_docs: int, streaming: bool) -> List[str]:
    from datasets import load_dataset  # type: ignore

    docs: List[str] = []
    ds = load_dataset(source_name, config, split=split, streaming=streaming)
    for idx, row in enumerate(ds):
        if idx >= max_docs:
            break
        val = row.get(text_field, "")
        if val:
            docs.append(str(val))
    return docs


def build_ocr_corpus(
    out_dir: Path,
    target_train: int = 26000,
    target_val: int = 2000,
    rare_drill_ratio: float = 0.18,
    apun_unap_ratio: float = 0.09,
    til_drill_ratio: float = 0.10,
    use_hf: bool = True,
    seed: int = 42,
) -> Tuple[Path, Path]:
    """Build clean deduplicated train/val Meetei Mayek text line files for synthetic OCR rendering."""
    rng = random.Random(seed)
    vocab = MeeteiMayekVocab()
    out_dir.mkdir(parents=True, exist_ok=True)

    raw_docs: List[str] = list(IMPHAL_SEED_LINES)
    if use_hf:
        hf_sources = [
            ("wikimedia/wikipedia", "20231101.mni", "train", "text", 8000, False),
            ("HuggingFaceFW/fineweb-2", "mni_Mtei", "train", "text", 12000, True),
        ]
        for name, cfg, split, field, max_docs, streaming in hf_sources:
            try:
                print(f"[corpus_builder] Fetching {name} ({cfg})...")
                fetched = _load_hf_texts(name, cfg, split, field, max_docs, streaming)
                print(f"[corpus_builder] Loaded {len(fetched)} docs from {name} ({cfg}).")
                raw_docs.extend(fetched)
            except Exception as exc:
                print(f"[corpus_builder] Warning: skipped {name} ({cfg}) -> {exc}")

    target_total = target_train + target_val
    drill_count = int(target_total * rare_drill_ratio)
    apun_count = int(target_total * apun_unap_ratio)
    til_count = int(target_total * til_drill_ratio)
    natural_limit = max(target_total - drill_count - apun_count - til_count, 500)

    natural_lines = _extract_lines_from_docs(raw_docs, vocab, limit=natural_limit * 2, seed=seed)
    rng.shuffle(natural_lines)

    # Top up with drills if offline or small corpus
    needed_drills = max(drill_count, target_total - len(natural_lines) - apun_count - til_count)
    drills = generate_rare_orthographic_drills(vocab, count=needed_drills, seed=seed)
    apun_drills = generate_apun_unap_drills(vocab, count=apun_count, seed=seed + 1000) if apun_count > 0 else []
    til_drills = generate_til_confusable_drills(vocab, count=til_count, seed=seed + 2000) if til_count > 0 else []

    combined = list(dict.fromkeys(natural_lines[:natural_limit] + drills + apun_drills + til_drills))
    rng.shuffle(combined)

    val_lines = combined[:target_val]
    train_lines = combined[target_val : target_val + target_train]

    train_path = out_dir / "train_lines.txt"
    val_path = out_dir / "val_lines.txt"
    train_path.write_text("\n".join(train_lines), encoding="utf-8")
    val_path.write_text("\n".join(val_lines), encoding="utf-8")
    cheikhei_pct = 100.0 * sum(1 for s in train_lines if CHEIKHEI_CHAR in s) / max(1, len(train_lines))
    apun_unap_pct = 100.0 * sum(1 for s in train_lines if (APUN_CHAR in s and UNAP_CHAR in s)) / max(1, len(train_lines))
    til_lail_pct = 100.0 * sum(1 for s in train_lines if (TIL_CHAR + LAI_LONSUM_CHAR) in s) / max(1, len(train_lines))
    print(
        f"[corpus_builder] Wrote {len(train_lines)} train lines & {len(val_lines)} val lines to {out_dir} "
        f"(Cheikhei={cheikhei_pct:.1f}%, Apun+Unap={apun_unap_pct:.1f}%, Til+LaiL={til_lail_pct:.1f}%)"
    )
    return train_path, val_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Meetei Mayek OCR text line corpus.")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--target-train", type=int, default=26000)
    parser.add_argument("--target-val", type=int, default=2000)
    parser.add_argument("--rare-drill-ratio", type=float, default=0.18)
    parser.add_argument("--apun-unap-ratio", type=float, default=0.09)
    parser.add_argument("--til-drill-ratio", type=float, default=0.10)
    parser.add_argument("--no-hf", action="store_true", help="Offline mode using built-in seeds + drills only.")
    args = parser.parse_args()
    build_ocr_corpus(
        out_dir=args.out_dir,
        target_train=args.target_train,
        target_val=args.target_val,
        rare_drill_ratio=args.rare_drill_ratio,
        apun_unap_ratio=args.apun_unap_ratio,
        til_drill_ratio=args.til_drill_ratio,
        use_hf=not args.no_hf,
    )


if __name__ == "__main__":
    main()
