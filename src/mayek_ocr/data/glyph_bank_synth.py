"""One-Shot Glyph-Bank Line Synthesizer for Unavailable Newspaper, Music-Video & Handwriting Fonts.

Reuses the 56-glyph naming convention from `sheet_to_font.py` (`U_ABC0.png` .. `U_ABF9.png`)
and the canonical 3-slot Meetei Mayek factorization from `unicode_grammar.py`.

Workflow when a Manipuri newspaper or music-video font `.ttf` cannot be downloaded online:
1. Crop 1+ clean example per glyph from a newspaper scan, MV frame, or filled A4 sheet into:
      `/content/drive/MyDrive/MayekLens/glyph_banks/<style_name>/U_ABC0.png` (or `ABC0.png`)
2. Run this module to synthesize 5,000-20,000 realistic training lines in that exact typeface
   with full `newsprint` / `mv_subtitle` / `textbook_photo` compositing from `synth_printed.py`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import re
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from mayek_ocr.data.synth_printed import (
    DOMAIN_GLYPH_BANK,
    _discover_bg_images,
    _load_font,
    compose_styled_line,
)
from mayek_ocr.unicode_grammar import (
    APUN_CHAR,
    LUM_CHAR,
    NATIVE_56_SET,
    NUNG_CHAR,
    MeeteiMayekVocab,
)

# Canonical Meetei Mayek mark attachment zones relative to base glyph box (x0, y0, x1, y1)
_TOP_MARKS = frozenset(("\uabe6", "\uabe7", NUNG_CHAR))          # Yenap, Sounap, Nung
_BOTTOM_MARKS = frozenset(("\uabe8", LUM_CHAR, APUN_CHAR))       # Unap, Lum, Apun
_RIGHT_MARKS = frozenset(("\uabe3", "\uabe4", "\uabe5", "\uabe9"))  # Onap, Inap, Anap, Cheinap

_CODEPOINT_RE = re.compile(r"^(?:U[+_])?([0-9A-Fa-f]{4})(?:[_-].*)?$")


def _filename_to_char(stem: str) -> Optional[str]:
    """Resolve `U_ABC0`, `U+ABC0`, `ABC0`, `U_ABC0_v2`, or a literal single char to its Unicode character."""
    if len(stem) == 1:
        return stem
    m = _CODEPOINT_RE.match(stem)
    if m:
        cp = int(m.group(1), 16)
        if 0x0020 <= cp <= 0x10FFFF:
            return chr(cp)
    return None


def _extract_tight_ink_mask(img_path: Path) -> Optional[np.ndarray]:
    """Load any glyph crop (white-bg grayscale/RGB or transparent RGBA) into a tight uint8 ink mask (0..255)."""
    im = Image.open(img_path)
    if im.mode == "RGBA":
        alpha = np.array(im.getchannel("A"), dtype=np.uint8)
        # Use alpha directly if image actually uses transparency
        if alpha.min() < 240 and alpha.max() > 20:
            ink = alpha
        else:
            gray = np.array(im.convert("L"), dtype=np.uint8)
            ink = 255 - gray
    else:
        gray = np.array(im.convert("L"), dtype=np.uint8)
        # Handle inverted light-on-dark crops automatically (e.g. cropped straight from an MV subtitle)
        border_med = float(np.median(np.concatenate([gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]])))
        if border_med < 120.0:
            # Light glyph on dark background
            p_lo, p_hi = np.percentile(gray, [15, 98])
            ink = np.clip((gray.astype(np.float32) - p_lo) / max(p_hi - p_lo, 15.0) * 255.0, 0, 255).astype(np.uint8)
        else:
            # Dark glyph on light background (sheet_to_font.py / newspaper scan)
            p_lo, p_hi = np.percentile(gray, [2, 85])
            ink = np.clip((p_hi - gray.astype(np.float32)) / max(p_hi - p_lo, 15.0) * 255.0, 0, 255).astype(np.uint8)

    ink[ink < 32] = 0
    ys, xs = np.where(ink >= 40)
    if len(ys) < 8:
        return None
    y0, y1 = max(0, int(ys.min()) - 1), min(ink.shape[0], int(ys.max()) + 2)
    x0, x1 = max(0, int(xs.min()) - 1), min(ink.shape[1], int(xs.max()) + 2)
    return ink[y0:y1, x0:x1]


def load_glyph_bank(bank_dir: Path) -> Dict[str, List[np.ndarray]]:
    """Load all glyph ink masks from a directory (supports `U_ABC0.png`, `ABC0.png`, or per-glyph subdirs)."""
    bank: Dict[str, List[np.ndarray]] = {}
    if not bank_dir.exists():
        return bank

    candidates: List[Tuple[str, Path]] = []
    for p in sorted(bank_dir.iterdir()):
        if p.is_file() and p.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp"):
            if p.stem.lower().startswith("contact_sheet"):
                continue
            ch = _filename_to_char(p.stem)
            if ch is not None:
                candidates.append((ch, p))
        elif p.is_dir():
            ch = _filename_to_char(p.name)
            if ch is not None:
                for sub in sorted(p.iterdir()):
                    if sub.is_file() and sub.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp"):
                        candidates.append((ch, sub))

    for ch, path in candidates:
        mask = _extract_tight_ink_mask(path)
        if mask is not None:
            bank.setdefault(ch, []).append(mask)
    return bank


def _render_fallback_glyph_mask(ch: str, font: ImageFont.FreeTypeFont) -> Optional[np.ndarray]:
    canvas = Image.new("L", (128, 128), 0)
    draw = ImageDraw.Draw(canvas)
    draw.text((24, 84), ch, font=font, fill=255, anchor="ls")
    arr = np.array(canvas, dtype=np.uint8)
    ys, xs = np.where(arr >= 32)
    if len(ys) < 4:
        return None
    return arr[int(ys.min()) : int(ys.max()) + 1, int(xs.min()) : int(xs.max()) + 1]


def _resize_mask_to_height(mask: np.ndarray, target_h: int) -> np.ndarray:
    h, w = mask.shape[:2]
    scale = target_h / max(h, 1)
    nw = max(2, int(round(w * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
    return cv2.resize(mask, (nw, max(2, target_h)), interpolation=interp)


def _paste_max(canvas: np.ndarray, patch: np.ndarray, x: int, y: int) -> None:
    """Alpha-max composite a glyph mask patch onto canvas, safely clipping to bounds."""
    ch, cw = canvas.shape[:2]
    ph, pw = patch.shape[:2]
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(cw, x + pw), min(ch, y + ph)
    if x1 <= x0 or y1 <= y0:
        return
    px0, py0 = x0 - x, y0 - y
    region = canvas[y0:y1, x0:x1]
    src = patch[py0 : py0 + (y1 - y0), px0 : px0 + (x1 - x0)]
    np.maximum(region, src, out=region)


def compose_glyph_bank_ink_mask(
    text: str,
    glyph_bank: Dict[str, List[np.ndarray]],
    vocab: MeeteiMayekVocab,
    rng: random.Random,
    target_em: int = 40,
    fallback_font: Optional[ImageFont.FreeTypeFont] = None,
    strict: bool = False,
) -> Optional[np.ndarray]:
    """Compose a Meetei Mayek line into a uint8 ink mask using 1-shot cropped glyphs."""
    slots = vocab.split_graphemes(text)
    if not slots:
        return None

    def _get_glyph(ch: str) -> Optional[np.ndarray]:
        if ch in glyph_bank and glyph_bank[ch]:
            return rng.choice(glyph_bank[ch])
        if not strict and fallback_font is not None:
            return _render_fallback_glyph_mask(ch, fallback_font)
        return None

    # Generous working canvas (trimmed cleanly to content bounds at the end)
    canvas_h = int(target_em * 3.0)
    est_w = max(128, int((len(slots) + 4) * target_em * 1.45))
    canvas = np.zeros((canvas_h, est_w), dtype=np.uint8)
    baseline_y = int(target_em * 1.75)
    cursor_x = int(target_em * 0.6)

    def _ensure_width(need_x: int) -> None:
        nonlocal canvas
        if need_x >= canvas.shape[1]:
            extra = max(256, need_x - canvas.shape[1] + 128)
            canvas = np.pad(canvas, ((0, 0), (0, extra)), mode="constant", constant_values=0)

    for slot in slots:
        if slot.base == " ":
            cursor_x += int(round(target_em * rng.uniform(0.38, 0.56)))
            continue

        base_x0 = cursor_x
        base_y0 = baseline_y - target_em
        base_x1 = cursor_x + int(target_em * 0.7)

        if slot.base:
            raw = _get_glyph(slot.base)
            if raw is None:
                if strict or slot.base in NATIVE_56_SET:
                    return None
                continue
            # Slight per-glyph scale/baseline jitter mimics real typesetting & handwriting
            gh = int(round(target_em * rng.uniform(0.92, 1.06)))
            if slot.base in (",", ".", "'", '"', "-"):
                gh = max(6, int(round(target_em * 0.30)))
            glyph = _resize_mask_to_height(raw, gh)
            bh, bw = glyph.shape[:2]
            jy = rng.randint(-1, 2)
            base_x0 = cursor_x
            base_y0 = baseline_y - bh + jy
            base_x1 = base_x0 + bw
            _ensure_width(base_x1 + target_em * 2)
            _paste_max(canvas, glyph, base_x0, base_y0)
            cursor_x = base_x1 + rng.randint(2, max(3, int(target_em * 0.12)))

        # Attach Cheitap & Modifiers (Nung, Lum, Apun) in canonical visual slots
        marks = list(slot.cheitap) + list(slot.modifier)
        for mk in marks:
            raw_m = _get_glyph(mk)
            if raw_m is None:
                if strict:
                    return None
                continue
            if mk in _RIGHT_MARKS:
                mh = int(round(target_em * rng.uniform(0.82, 1.04)))
                mg = _resize_mask_to_height(raw_m, mh)
                mx = base_x1 + rng.randint(0, 3)
                my = baseline_y - mg.shape[0] + rng.randint(-2, 3)
                _ensure_width(mx + mg.shape[1] + target_em)
                _paste_max(canvas, mg, mx, my)
                cursor_x = max(cursor_x, mx + mg.shape[1] + rng.randint(2, 5))
            elif mk in _TOP_MARKS:
                mh = int(round(target_em * (0.34 if mk == NUNG_CHAR else 0.44) * rng.uniform(0.90, 1.12)))
                mg = _resize_mask_to_height(raw_m, max(8, mh))
                if mk == "\uabe6":  # Yenap: above-center / slightly left
                    mx = base_x0 + max(0, (base_x1 - base_x0 - mg.shape[1]) // 3)
                elif mk == NUNG_CHAR:  # Nung: high top-right / top-center
                    mx = base_x0 + int((base_x1 - base_x0) * 0.45) - mg.shape[1] // 4
                else:  # Sounap: top-right
                    mx = base_x1 - mg.shape[1] // 2
                my = base_y0 - mg.shape[0] - rng.randint(2, 6)
                _ensure_width(mx + mg.shape[1] + target_em)
                _paste_max(canvas, mg, mx, my)
                cursor_x = max(cursor_x, mx + mg.shape[1] + 2)
            elif mk in _BOTTOM_MARKS:
                if mk == APUN_CHAR:
                    # Apun Iyek underline spans under C1 and reaches toward C2
                    mh = max(6, int(round(target_em * rng.uniform(0.18, 0.28))))
                    mg = _resize_mask_to_height(raw_m, mh)
                    mw = max(mg.shape[1], int(round((base_x1 - base_x0) * rng.uniform(1.15, 1.55))))
                    mg = cv2.resize(mg, (mw, mh), interpolation=cv2.INTER_LINEAR)
                    mx = base_x0 + rng.randint(0, 4)
                    my = baseline_y + rng.randint(3, 7)
                elif mk == LUM_CHAR:
                    mh = max(8, int(round(target_em * rng.uniform(0.28, 0.40))))
                    mg = _resize_mask_to_height(raw_m, mh)
                    mx = base_x1 - mg.shape[1] // 3
                    my = baseline_y + rng.randint(1, 5)
                else:  # Unap: directly below base
                    mh = max(8, int(round(target_em * rng.uniform(0.32, 0.45))))
                    mg = _resize_mask_to_height(raw_m, mh)
                    mx = base_x0 + (base_x1 - base_x0 - mg.shape[1]) // 2
                    my = baseline_y + rng.randint(2, 6)
                _ensure_width(mx + mg.shape[1] + target_em)
                _paste_max(canvas, mg, mx, my)

    ys, xs = np.where(canvas >= 24)
    if len(ys) < 12:
        return None
    pad_x = rng.randint(14, 24)
    pad_top = rng.randint(14, 22)
    pad_bot = rng.randint(14, 22)
    crop = canvas[int(ys.min()) : int(ys.max()) + 1, int(xs.min()) : int(xs.max()) + 1]
    return np.pad(crop, ((pad_top, pad_bot), (pad_x, pad_x)), mode="constant", constant_values=0)


def discover_glyph_banks(root_or_bank_dir: Path) -> Dict[str, Dict[str, List[np.ndarray]]]:
    """Discover either a single glyph bank directory or a parent directory of `<style_name>/` banks."""
    direct = load_glyph_bank(root_or_bank_dir)
    if len(direct) >= 5:
        return {root_or_bank_dir.name: direct}
    banks: Dict[str, Dict[str, List[np.ndarray]]] = {}
    if root_or_bank_dir.exists():
        for sub in sorted(root_or_bank_dir.iterdir()):
            if sub.is_dir():
                b = load_glyph_bank(sub)
                if len(b) >= 5:
                    banks[sub.name] = b
    return banks


def generate_glyph_bank_dataset(
    lines_file: Path,
    glyph_banks_dir: Path,
    out_dir: Path,
    max_lines: Optional[int] = None,
    profiles: Sequence[str] = ("newsprint", "mv_subtitle", "textbook_photo", "clean_print"),
    profile_weights: Sequence[float] = (0.45, 0.35, 0.15, 0.05),
    fallback_font_path: Optional[Path] = None,
    bg_images_dir: Optional[Path] = None,
    target_height: int = 64,
    max_width: int = 768,
    seed: int = 1337,
    save_qa_sheet: bool = True,
) -> Path:
    """Synthesize a full OCR line dataset from one or more 1-shot glyph banks."""
    banks = discover_glyph_banks(glyph_banks_dir)
    if not banks:
        raise ValueError(f"No valid glyph banks (>=5 glyphs) found under {glyph_banks_dir}")

    rng = random.Random(seed)
    vocab = MeeteiMayekVocab()
    lines = [ln.strip() for ln in lines_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if max_lines is not None and len(lines) > max_lines:
        rng.shuffle(lines)
        lines = lines[:max_lines]

    fallback_font = _load_font(fallback_font_path, 40) if (fallback_font_path and fallback_font_path.exists()) else None
    bg_images = _discover_bg_images(bg_images_dir)

    out_dir.mkdir(parents=True, exist_ok=True)
    img_dir = out_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = out_dir / "manifest.jsonl"
    style_names = list(banks.keys())
    qa_rows: List[Tuple[str, Image.Image]] = []
    written = 0

    with open(manifest_path, "w", encoding="utf-8") as mf:
        for text in lines:
            style = rng.choice(style_names)
            bank = banks[style]
            ink_mask = compose_glyph_bank_ink_mask(
                text=text,
                glyph_bank=bank,
                vocab=vocab,
                rng=rng,
                target_em=rng.choice([34, 38, 42, 46]),
                fallback_font=fallback_font,
                strict=(fallback_font is None),
            )
            if ink_mask is None:
                continue

            prof = rng.choices(profiles, weights=profile_weights, k=1)[0]
            img, domain_id = compose_styled_line(
                ink_mask=ink_mask,
                rng=rng,
                profile=prof,
                target_height=target_height,
                max_width=max_width,
                bg_images=bg_images,
                domain_override=DOMAIN_GLYPH_BANK,
            )
            rel_name = f"images/{written:06d}.jpg"
            img.save(out_dir / rel_name, format="JPEG", quality=92)
            rec = {
                "image": rel_name,
                "text": text,
                "width": img.width,
                "height": img.height,
                "domain_id": domain_id,
                "profile": f"glyph_bank:{style}:{prof}",
            }
            mf.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if save_qa_sheet and len(qa_rows) < 20:
                qa_rows.append((f"{style[:12]}:{prof[:8]}", img.copy()))
            written += 1

    if save_qa_sheet and qa_rows:
        sheet_w = max_width + 180
        row_h = target_height + 14
        sheet = Image.new("RGB", (sheet_w, row_h * len(qa_rows) + 16), (242, 244, 248))
        draw = ImageDraw.Draw(sheet)
        for i, (lbl, im) in enumerate(qa_rows):
            y = 8 + i * row_h
            draw.text((10, y + target_height // 3), lbl, fill=(40, 44, 52))
            sheet.paste(im, (168, y))
        sheet.save(out_dir / "qa_contact_sheet.png")

    print(
        f"[glyph_bank_synth] Composed {written} lines across {len(banks)} banks ({style_names}) -> {manifest_path}"
    )
    return manifest_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Synthesize OCR lines from 1-shot cropped Meetei Mayek glyph banks.")
    parser.add_argument("--lines", type=Path, required=True, help="Text file with 1 canonical Unicode line per row.")
    parser.add_argument("--glyph-banks-dir", type=Path, required=True, help="Single glyph bank dir or parent dir of banks.")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--max-lines", type=int, default=10000)
    parser.add_argument("--fallback-font", type=Path, default=None, help="Optional Unicode TTF for uncropped glyphs.")
    parser.add_argument("--bg-images-dir", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=1337)
    args = parser.parse_args()

    generate_glyph_bank_dataset(
        lines_file=args.lines,
        glyph_banks_dir=args.glyph_banks_dir,
        out_dir=args.out_dir,
        max_lines=args.max_lines,
        fallback_font_path=args.fallback_font,
        bg_images_dir=args.bg_images_dir,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
