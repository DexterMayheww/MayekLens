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
]

_SENT_SPLIT_RE = re.compile(r"[꯫\n\r\t]+")


def _extract_lines_from_docs(
    texts: Iterable[str],
    vocab: MeeteiMayekVocab,
    min_chars: int = 3,
    max_chars: int = 72,
    max_words: int = 10,
    min_mtei_ratio: float = 0.65,
    limit: int = 40000,
) -> List[str]:
    lines: List[str] = []
    seen: Set[str] = set()

    for doc in texts:
        if len(lines) >= limit:
            break
        if not doc or not isinstance(doc, str):
            continue
        for chunk in _SENT_SPLIT_RE.split(doc):
            norm = vocab.normalize(chunk)
            if len(norm) < min_chars or vocab.mtei_ratio(norm) < min_mtei_ratio:
                continue
            words = norm.split(" ")
            # Slice long sentences into realistic 1..max_words textbook/signboard line windows
            idx = 0
            while idx < len(words) and len(lines) < limit:
                win_len = random.randint(2, max_words)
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


def generate_rare_orthographic_drills(
    vocab: MeeteiMayekVocab,
    count: int = 3500,
    seed: int = 42,
) -> List[str]:
    """Generate orthotactically legal drill lines oversampling rare Cheitap, Apun, Lonsum & Digits."""
    rng = random.Random(seed)
    mapis = [c for c, _ in MAPI_MAYEK]
    lonsums = [c for c, _ in LONSUM_MAYEK]
    cheitaps = [c for c, _ in CHEITAP_VOCALIC]
    digits = [c for c, _ in CHEISHING_MAYEK]
    ascii_digits = list("0123456789")

    drills: List[str] = []
    for i in range(count):
        mode = i % 5
        words: List[str] = []
        n_words = rng.randint(2, 7)
        for _ in range(n_words):
            if mode == 0:
                # Heavy Cheitap + Nung + Lum drill
                syls = []
                for _ in range(rng.randint(1, 3)):
                    s = rng.choice(mapis)
                    if rng.random() < 0.75:
                        s += rng.choice(cheitaps)
                    if rng.random() < 0.30:
                        s += NUNG_CHAR
                    if rng.random() < 0.20:
                        s += LUM_CHAR
                    syls.append(s)
                if rng.random() < 0.45:
                    syls.append(rng.choice(lonsums))
                words.append("".join(syls))
            elif mode == 1:
                # Apun Iyek (C1 + ꯭ + C2) conjunct drill
                c1, c2 = rng.choice(mapis), rng.choice(mapis)
                w = c1 + APUN_CHAR + c2
                if rng.random() < 0.65:
                    w += rng.choice(cheitaps)
                if rng.random() < 0.35:
                    w += rng.choice(lonsums)
                words.append(w)
            elif mode == 2:
                # Cheishing native digits & dates (e.g. ꯲꯰꯲꯶, ꯱꯵-꯰꯸-꯲꯰꯲꯶)
                if rng.random() < 0.7:
                    words.append("".join(rng.choices(digits, k=rng.randint(2, 6))))
                else:
                    words.append("".join(rng.choices(ascii_digits, k=rng.randint(2, 4))))
            elif mode == 3:
                # Lom Iyek (borrowed consonants U+ABD2..U+ABDA) + Lonsum coda drill
                lom = mapis[18:]
                c = rng.choice(lom)
                if rng.random() < 0.6:
                    c += rng.choice(cheitaps)
                if rng.random() < 0.5:
                    c += rng.choice(lonsums)
                words.append(c)
            else:
                # Mixed punctuation + Cheikhei drill
                c = rng.choice(mapis) + (rng.choice(cheitaps) if rng.random() < 0.6 else "")
                if rng.random() < 0.3:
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
    rare_drill_ratio: float = 0.12,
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
    natural_limit = max(target_total - drill_count, 500)

    natural_lines = _extract_lines_from_docs(raw_docs, vocab, limit=natural_limit * 2)
    rng.shuffle(natural_lines)

    # Top up with drills if offline or small corpus
    needed_drills = max(drill_count, target_total - len(natural_lines))
    drills = generate_rare_orthographic_drills(vocab, count=needed_drills, seed=seed)

    combined = list(dict.fromkeys(natural_lines[:natural_limit] + drills))
    rng.shuffle(combined)

    val_lines = combined[:target_val]
    train_lines = combined[target_val : target_val + target_train]

    train_path = out_dir / "train_lines.txt"
    val_path = out_dir / "val_lines.txt"
    train_path.write_text("\n".join(train_lines), encoding="utf-8")
    val_path.write_text("\n".join(val_lines), encoding="utf-8")
    print(f"[corpus_builder] Wrote {len(train_lines)} train lines & {len(val_lines)} val lines to {out_dir}")
    return train_path, val_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Meetei Mayek OCR text line corpus.")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--target-train", type=int, default=26000)
    parser.add_argument("--target-val", type=int, default=2000)
    parser.add_argument("--no-hf", action="store_true", help="Offline mode using built-in seeds + drills only.")
    args = parser.parse_args()
    build_ocr_corpus(
        out_dir=args.out_dir,
        target_train=args.target_train,
        target_val=args.target_val,
        use_hf=not args.no_hf,
    )


if __name__ == "__main__":
    main()
