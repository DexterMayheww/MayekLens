"""Canonical Meetei Mayek (U+ABC0-U+ABFF) Unicode grammar, 3-slot orthographic
factorization, and orthotactic decoding constraints.

Linguistic design notes:
- Mapi Mayek (U+ABC0-U+ABDA): 27 base letters.
- Lonsum Mayek (U+ABDB-U+ABE2): 8 final/coda consonants (no Cheitap, no leading Apun).
- Vocalic Cheitap (U+ABE3-U+ABE9): 7 dependent vowel signs attaching to Mapi Mayek.
- Nung / Anusvara (U+ABEA): nasalization mark; can attach directly to Mapi OR after a vocalic Cheitap (e.g. ꯀꯥꯪ).
- Khudam Mayek: Cheikhei (U+ABEB, full stop), Lum Iyek (U+ABEC, tone mark), Apun Iyek (U+ABED, conjunct underline C1+꯭+C2).
- Cheishing Mayek (U+ABF0-U+ABF9): 10 native digits.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
import unicodedata
from typing import Dict, List, Optional, Sequence, Tuple

# ---------------------------------------------------------------------------
# Canonical Meetei Mayek Character Tables (56 native Unicode characters)
# ---------------------------------------------------------------------------

SPECIAL_TOKENS: Tuple[str, ...] = ("<blank>", "<pad>", "<bos>", "<eos>", "<mask>")
BLANK_ID = 0
PAD_ID = 1
BOS_ID = 2
EOS_ID = 3
MASK_ID = 4

MAPI_MAYEK: Tuple[Tuple[str, str], ...] = (
    ("\uabc0", "Kok"),
    ("\uabc1", "Sam"),
    ("\uabc2", "Lai"),
    ("\uabc3", "Mit"),
    ("\uabc4", "Pa"),
    ("\uabc5", "Na"),
    ("\uabc6", "Chil"),
    ("\uabc7", "Til"),
    ("\uabc8", "Khou"),
    ("\uabc9", "Ngou"),
    ("\uabca", "Thou"),
    ("\uabcb", "Wai"),
    ("\uabcc", "Yang"),
    ("\uabcd", "Huk"),
    ("\uabce", "Un"),
    ("\uabcf", "I"),
    ("\uabd0", "Pham"),
    ("\uabd1", "Atiya"),
    ("\uabd2", "Gok"),
    ("\uabd3", "Jham"),
    ("\uabd4", "Rai"),
    ("\uabd5", "Ba"),
    ("\uabd6", "Jil"),
    ("\uabd7", "Dil"),
    ("\uabd8", "Ghou"),
    ("\uabd9", "Dhou"),
    ("\uabda", "Bham"),
)

LONSUM_MAYEK: Tuple[Tuple[str, str], ...] = (
    ("\uabdb", "Kok Lonsum"),
    ("\uabdc", "Lai Lonsum"),
    ("\uabdd", "Mit Lonsum"),
    ("\uabde", "Pa Lonsum"),
    ("\uabdf", "Na Lonsum"),
    ("\uabe0", "Til Lonsum"),
    ("\uabe1", "Ngou Lonsum"),
    ("\uabe2", "I Lonsum"),
)

CHEITAP_VOCALIC: Tuple[Tuple[str, str], ...] = (
    ("\uabe3", "Onap"),
    ("\uabe4", "Inap"),
    ("\uabe5", "Anap"),
    ("\uabe6", "Yenap"),
    ("\uabe7", "Sounap"),
    ("\uabe8", "Unap"),
    ("\uabe9", "Cheinap"),
)

NUNG_CHAR = "\uabea"       # ꯪ Anusvara / Nung
CHEIKHEI_CHAR = "\uabeb"   # ꯫ Full stop
LUM_CHAR = "\uabec"        # ꯬ Heavy tone mark
APUN_CHAR = "\uabed"       # ꯭ Conjunct killer / underline

CHEITAP_ALL: Tuple[Tuple[str, str], ...] = CHEITAP_VOCALIC + ((NUNG_CHAR, "Nung"),)

KHUDAM_MAYEK: Tuple[Tuple[str, str], ...] = (
    (CHEIKHEI_CHAR, "Cheikhei"),
    (LUM_CHAR, "Lum Iyek"),
    (APUN_CHAR, "Apun Iyek"),
)

CHEISHING_MAYEK: Tuple[Tuple[str, str], ...] = (
    ("\uabf0", "Phun (0)"),
    ("\uabf1", "Ama (1)"),
    ("\uabf2", "Ani (2)"),
    ("\uabf3", "Ahum (3)"),
    ("\uabf4", "Mari (4)"),
    ("\uabf5", "Manga (5)"),
    ("\uabf6", "Taruk (6)"),
    ("\uabf7", "Taret (7)"),
    ("\uabf8", "Nipan (8)"),
    ("\uabf9", "Mapan (9)"),
)

COMMON_SYMBOLS: Tuple[str, ...] = (
    " ", ",", ".", "-", "(", ")", ":", ";", "?", "!", "'", '"', "/",
    "0", "1", "2", "3", "4", "5", "6", "7", "8", "9",
)

# Full ordered 56 native characters (for printable A4 sheet & glyph banks)
NATIVE_56_SPECS: Tuple[Tuple[str, str, str], ...] = (
    tuple((c, n, "mapi") for c, n in MAPI_MAYEK)
    + tuple((c, n, "lonsum") for c, n in LONSUM_MAYEK)
    + tuple((c, n, "cheitap") for c, n in CHEITAP_ALL)
    + tuple((c, n, "khudam") for c, n in KHUDAM_MAYEK)
    + tuple((c, n, "cheishing") for c, n in CHEISHING_MAYEK)
)

MAPI_SET = frozenset(c for c, _ in MAPI_MAYEK)
LONSUM_SET = frozenset(c for c, _ in LONSUM_MAYEK)
CHEITAP_VOCALIC_SET = frozenset(c for c, _ in CHEITAP_VOCALIC)
CHEITAP_ALL_SET = frozenset(c for c, _ in CHEITAP_ALL)
CHEISHING_SET = frozenset(c for c, _ in CHEISHING_MAYEK)
COMBINING_MARK_SET = CHEITAP_ALL_SET | frozenset((LUM_CHAR, APUN_CHAR))
NATIVE_56_SET = frozenset(c for c, _, _ in NATIVE_56_SPECS)

_WHITESPACE_RE = re.compile(r"\s+")


@dataclass(frozen=True)
class GraphemeSlot:
    """Lossless 3-slot orthographic decomposition of one Meetei Mayek cluster."""

    base: str          # Mapi, Lonsum, Digit, Cheikhei, Space, or Punctuation
    cheitap: str = ""  # Optional vocalic Cheitap (U+ABE3..U+ABE9)
    modifier: str = "" # Optional Nung (ꯪ), Lum (꯬), Apun (꯭), or Nung+Lum (ꯪ꯬)

    def to_unicode(self) -> str:
        return f"{self.base}{self.cheitap}{self.modifier}"


class MeeteiMayekVocab:
    """Tokenizer, 3-slot factorizer, and orthotactic validator for Meetei Mayek."""

    def __init__(self, extra_symbols: Sequence[str] = COMMON_SYMBOLS) -> None:
        native_chars = [c for c, _, _ in NATIVE_56_SPECS]
        self.id_to_token: List[str] = list(SPECIAL_TOKENS) + native_chars + list(extra_symbols)
        self.token_to_id: Dict[str, int] = {tok: idx for idx, tok in enumerate(self.id_to_token)}

        # 3-Slot auxiliary vocabularies (index 0 = <blank> / <none>)
        base_tokens = (
            [c for c, _ in MAPI_MAYEK]
            + [c for c, _ in LONSUM_MAYEK]
            + [CHEIKHEI_CHAR]
            + [c for c, _ in CHEISHING_MAYEK]
            + list(extra_symbols)
        )
        self.base_id_to_tok: List[str] = ["<blank>"] + base_tokens
        self.base_tok_to_id: Dict[str, int] = {t: i for i, t in enumerate(self.base_id_to_tok)}

        self.cheitap_id_to_tok: List[str] = ["<none>"] + [c for c, _ in CHEITAP_VOCALIC]
        self.cheitap_tok_to_id: Dict[str, int] = {t: i for i, t in enumerate(self.cheitap_id_to_tok)}

        self.mod_id_to_tok: List[str] = [
            "<none>",
            NUNG_CHAR,
            LUM_CHAR,
            APUN_CHAR,
            NUNG_CHAR + LUM_CHAR,
        ]
        self.mod_tok_to_id: Dict[str, int] = {t: i for i, t in enumerate(self.mod_id_to_tok)}

        # Precompute token-ID subsets for fast orthotactic masking
        self.mapi_ids = frozenset(self.token_to_id[c] for c in MAPI_SET)
        self.lonsum_ids = frozenset(self.token_to_id[c] for c in LONSUM_SET)
        self.cheitap_vocalic_ids = frozenset(self.token_to_id[c] for c in CHEITAP_VOCALIC_SET)
        self.nung_id = self.token_to_id[NUNG_CHAR]
        self.lum_id = self.token_to_id[LUM_CHAR]
        self.apun_id = self.token_to_id[APUN_CHAR]
        self.diacritic_ids = self.cheitap_vocalic_ids | frozenset((self.nung_id, self.lum_id, self.apun_id))

    @classmethod
    def from_yaml(cls, yaml_path: str | Path) -> "MeeteiMayekVocab":
        """Load extra symbols from vocab_mtei.yaml if PyYAML is available."""
        try:
            import yaml  # type: ignore

            with open(yaml_path, "r", encoding="utf-8") as f:
                cfg = yaml.safe_load(f)
            extra = cfg.get("common_symbols", list(COMMON_SYMBOLS))
            return cls(extra_symbols=extra)
        except ImportError:
            return cls()

    @property
    def vocab_size(self) -> int:
        return len(self.id_to_token)

    @property
    def base_vocab_size(self) -> int:
        return len(self.base_id_to_tok)

    @property
    def cheitap_vocab_size(self) -> int:
        return len(self.cheitap_id_to_tok)

    @property
    def mod_vocab_size(self) -> int:
        return len(self.mod_id_to_tok)

    def normalize(self, text: str, keep_unknown: bool = False) -> str:
        """Canonical NFC normalization + Meetei Mayek whitespace & mark-order cleanup."""
        s = unicodedata.normalize("NFC", text)
        # Strip zero-width joiners/invisible noise that break CTC alignment
        s = s.replace("\u200b", "").replace("\u200c", "").replace("\u200d", "").replace("\ufeff", "")
        # Normalize smart quotes/dashes to ASCII equivalents
        s = s.replace("\u2018", "'").replace("\u2019", "'").replace("\u201c", '"').replace("\u201d", '"')
        s = s.replace("\u2013", "-").replace("\u2014", "-")
        # Canonicalize accidental reversed mark order: Lum before Nung -> Nung then Lum
        s = s.replace(LUM_CHAR + NUNG_CHAR, NUNG_CHAR + LUM_CHAR)
        s = _WHITESPACE_RE.sub(" ", s).strip()
        if not keep_unknown:
            s = "".join(ch for ch in s if ch in self.token_to_id)
            s = _WHITESPACE_RE.sub(" ", s).strip()
        return s

    def mtei_ratio(self, text: str) -> float:
        """Fraction of non-space characters belonging to the native Meetei Mayek block."""
        non_space = [ch for ch in text if not ch.isspace()]
        if not non_space:
            return 0.0
        native = sum(1 for ch in non_space if ch in NATIVE_56_SET)
        return native / len(non_space)

    def encode(self, text: str, add_bos_eos: bool = False) -> List[int]:
        norm = self.normalize(text)
        ids = [self.token_to_id[ch] for ch in norm if ch in self.token_to_id]
        if add_bos_eos:
            return [BOS_ID] + ids + [EOS_ID]
        return ids

    def decode(self, ids: Sequence[int], skip_special: bool = True) -> str:
        specials = {BLANK_ID, PAD_ID, BOS_ID, EOS_ID, MASK_ID}
        out: List[str] = []
        for idx in ids:
            if idx < 0 or idx >= len(self.id_to_token):
                continue
            if skip_special and idx in specials:
                continue
            out.append(self.id_to_token[idx])
        return "".join(out)

    def ctc_collapse(self, ids: Sequence[int]) -> List[int]:
        """Standard CTC deduplication + blank removal."""
        collapsed: List[int] = []
        prev = -1
        for idx in ids:
            if idx != prev and idx not in (BLANK_ID, PAD_ID, BOS_ID, EOS_ID, MASK_ID):
                collapsed.append(int(idx))
            prev = int(idx)
        return collapsed

    # ------------------------------------------------------------------
    # Lossless 3-Slot Orthographic Factorization
    # ------------------------------------------------------------------
    def split_graphemes(self, text: str) -> List[GraphemeSlot]:
        """Factorize canonical Meetei Mayek Unicode into lossless 3-slot clusters.

        Examples:
            'ꯀꯥꯪ'   -> [GraphemeSlot('ꯀ', 'ꯥ', 'ꯪ')]
            'ꯀ꯭ꯔ'   -> [GraphemeSlot('ꯀ', '', '꯭'), GraphemeSlot('ꯔ', '', '')]
            'ꯃꯤꯇꯩ꯬' -> [GraphemeSlot('ꯃ', 'ꯤ', ''), GraphemeSlot('ꯇ', 'ꯩ', '꯬')]
        """
        norm = self.normalize(text)
        slots: List[GraphemeSlot] = []
        i = 0
        n = len(norm)
        while i < n:
            ch = norm[i]
            if ch in COMBINING_MARK_SET:
                # Defensive handling for stray/orphan combining mark
                if ch in CHEITAP_VOCALIC_SET:
                    slots.append(GraphemeSlot(base="", cheitap=ch, modifier=""))
                else:
                    slots.append(GraphemeSlot(base="", cheitap="", modifier=ch))
                i += 1
                continue

            base = ch
            cheitap = ""
            mod_parts: List[str] = []
            i += 1

            # Optional vocalic Cheitap (U+ABE3..U+ABE9)
            if i < n and norm[i] in CHEITAP_VOCALIC_SET and base in MAPI_SET:
                cheitap = norm[i]
                i += 1

            # Optional Nung (U+ABEA)
            if i < n and norm[i] == NUNG_CHAR and base in MAPI_SET:
                mod_parts.append(NUNG_CHAR)
                i += 1

            # Optional Lum Iyek (U+ABEC)
            if i < n and norm[i] == LUM_CHAR and (base in MAPI_SET or base in LONSUM_SET):
                mod_parts.append(LUM_CHAR)
                i += 1

            # Optional Apun Iyek (U+ABED) — only when no vowel/tone already attached to Mapi
            if i < n and norm[i] == APUN_CHAR and base in MAPI_SET and not cheitap and not mod_parts:
                mod_parts.append(APUN_CHAR)
                i += 1

            slots.append(GraphemeSlot(base=base, cheitap=cheitap, modifier="".join(mod_parts)))
        return slots

    def encode_slots(self, text: str) -> Tuple[List[int], List[int], List[int]]:
        """Return aligned (base_ids, cheitap_ids, mod_ids) sequences for 3-slot aux CTC loss.

        Note: Only non-zero cheitap/mod targets are kept for sparse aux CTC if caller
        prefers, OR full aligned cluster sequences (len == num_clusters) are returned here.
        """
        slots = self.split_graphemes(text)
        base_ids: List[int] = []
        cheitap_ids: List[int] = []
        mod_ids: List[int] = []
        for sl in slots:
            base_ids.append(self.base_tok_to_id.get(sl.base, 0))
            cheitap_ids.append(self.cheitap_tok_to_id.get(sl.cheitap, 0))
            mod_ids.append(self.mod_tok_to_id.get(sl.modifier, 0))
        return base_ids, cheitap_ids, mod_ids

    def decode_slots(
        self,
        base_ids: Sequence[int],
        cheitap_ids: Sequence[int],
        mod_ids: Sequence[int],
    ) -> str:
        """Reconstruct exact Unicode string from 3-slot IDs."""
        out: List[str] = []
        for b, c, m in zip(base_ids, cheitap_ids, mod_ids):
            if 0 < b < len(self.base_id_to_tok):
                out.append(self.base_id_to_tok[b])
            if 0 < c < len(self.cheitap_id_to_tok):
                out.append(self.cheitap_id_to_tok[c])
            if 0 < m < len(self.mod_id_to_tok):
                out.append(self.mod_id_to_tok[m])
        return "".join(out)

    # ------------------------------------------------------------------
    # Orthotactic Grammar Constraints (For Decoding & Stage-3 EMA Filter)
    # ------------------------------------------------------------------
    def is_valid_next_token(self, prefix_ids: Sequence[int], next_id: int) -> bool:
        """Check whether appending `next_id` after `prefix_ids` satisfies Meetei Mayek orthotactics."""
        if next_id in (BLANK_ID, PAD_ID, BOS_ID, EOS_ID, MASK_ID):
            return True

        prev_id = prefix_ids[-1] if prefix_ids else None

        # 1. Vocalic Cheitap (U+ABE3..U+ABE9) MUST directly follow a Mapi base letter.
        if next_id in self.cheitap_vocalic_ids:
            return prev_id in self.mapi_ids

        # 2. Nung (U+ABEA) can follow a Mapi base letter OR a vocalic Cheitap.
        if next_id == self.nung_id:
            return prev_id in self.mapi_ids or prev_id in self.cheitap_vocalic_ids

        # 3. Lum Iyek (U+ABEC) can follow Mapi, Lonsum, Vocalic Cheitap, or Nung (not doubled).
        if next_id == self.lum_id:
            return (
                prev_id in self.mapi_ids
                or prev_id in self.lonsum_ids
                or prev_id in self.cheitap_vocalic_ids
                or prev_id == self.nung_id
            )

        # 4. Apun Iyek (U+ABED) MUST follow a Mapi letter (never doubled, never after vowel/space/digit).
        if next_id == self.apun_id:
            if prev_id not in self.mapi_ids:
                return False
            # Also block chained triple-Apun (C1+꯭+C2+꯭)
            if len(prefix_ids) >= 2 and prefix_ids[-2] == self.apun_id:
                return False
            return True

        # 5. After Apun Iyek (U+ABED), the next non-special character MUST be a Mapi consonant.
        if prev_id == self.apun_id:
            return next_id in self.mapi_ids

        return True

    def allowed_next_mask(self, prefix_ids: Sequence[int]) -> List[bool]:
        """Boolean mask of length `vocab_size` indicating orthotactically legal next tokens."""
        return [self.is_valid_next_token(prefix_ids, tid) for tid in range(self.vocab_size)]

    def validate_orthotactics(self, text: str) -> Tuple[bool, Optional[str]]:
        """Validate a full Unicode string against Meetei Mayek orthotactic rules."""
        norm = self.normalize(text, keep_unknown=True)
        if not norm:
            return False, "empty_string"
        prefix: List[int] = []
        for idx, ch in enumerate(norm):
            tid = self.token_to_id.get(ch)
            if tid is None:
                return False, f"unknown_char_at_{idx}:{repr(ch)}"
            if not self.is_valid_next_token(prefix, tid):
                return False, f"illegal_transition_at_{idx}:{repr(ch)}"
            prefix.append(tid)
        # Trailing Apun Iyek without a following Mapi letter is illegal
        if prefix and prefix[-1] == self.apun_id:
            return False, "dangling_apun_at_end"
        return True, None

    def repair_orthotactics(self, text: str) -> str:
        """Greedy orthotactic post-filter: drops illegal orphan combining marks/dangling Apun."""
        ids = self.encode(text)
        repaired: List[int] = []
        for tid in ids:
            if self.is_valid_next_token(repaired, tid):
                repaired.append(tid)
        while repaired and repaired[-1] == self.apun_id:
            repaired.pop()
        return self.decode(repaired)
